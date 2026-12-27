#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合同审查 LoRA 评测：base vs LoRA（默认先 20 条测速，再全量 test 500）。

prompt 由 prompt_utils.build_prompt 构造（与训练逐 token 一致，服务器上用
check_prompt_consistency.py 断言），**不再使用 tokenizer.apply_chat_template**。

指标定义（全部按样本/项目 micro 统计）：
  json_valid_rate          生成可解析为 JSON 对象（dict）的样本比例
  schema_ok_rate           七字段齐全 + 类型合规 + 枚举合法 + risk_items[].evidence 为原文精确子串
  evidence_rate            样本级：该样本所有预测 evidence 均为原文精确子串且至少 1 条
  evidence_rate_conditional 同上，但只在 risk_items 非空的样本上统计
  evidence_exact_rate      item 级：预测 evidence 为原文精确子串的比例
  risk_items lenient F1    命中条件 = clause_id 精确相等（非空）或 evidence 3-gram IoU >= 0.5
  risk_items strict F1     在 lenient 命中基础上，clause_type 与 risk_level 也一致
  clause_id_match_rate     预测项中 clause_id 落在该样本金标 clause_id 集合内的比例
  high_risk_recall         金标 risk_level=高 的项被 lenient 命中且预测为“高”的召回
  overall_risk             三分类准确率 + macro-F1
  missing_clauses          集合 micro P/R/F1 + 完全一致率
  empty_output_rate        risk_items 为空或 JSON 不可解析的样本比例
  speed                    总耗时、样本/秒、token/秒、平均生成长度

用法（服务器）：
  # 1) 先 20 条测速（默认）
  python eval_contract.py --data-dir ./data --split test --model-dir $MODEL_DIR \
      --adapter-dir $OUTPUT_DIR --also-base --limit 20 --batch-size 1 \
      --out-json logs/eval_test20.json
  # 2) 再全量 500（按测速结果决定 max_new_tokens / batch-size）
  python eval_contract.py --data-dir ./data --split test --model-dir $MODEL_DIR \
      --adapter-dir $OUTPUT_DIR --also-base --limit 0 --batch-size 1 \
      --max-new-tokens 2560 --out-json logs/eval_test.json --out-md logs/eval_test.md

test 只做最终一次性评测，不用于调参/选模型。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_utils import INSTRUCTION, build_prompt  # noqa: E402

REQUIRED_FIELDS = [
    "contract_type", "contract_type_secondary", "overall_risk",
    "risk_items", "missing_clauses", "summary", "needs_human_review",
]
RISK_ITEM_REQUIRED_FIELDS = [
    "clause_type", "risk_level", "evidence", "risk_reason", "revision_suggestion",
]
# clause_id 可选：条款无编号时按 instruction 要求省略该键；出现则必须非空
RISK_ITEM_FIELDS = ["clause_id"] + RISK_ITEM_REQUIRED_FIELDS
CONTRACT_TYPES = {"采购", "销售", "服务", "租赁", "劳动与劳务", "保密", "其他"}
CLAUSE_TYPES = {
    "付款与发票", "交付与验收", "违约责任", "赔偿与责任限制", "争议解决",
    "保密", "知识产权", "期限终止与续约", "不可抗力", "其他",
}
# 与 instruction 一致：missing_clauses 元素取自十类条款类型清单
MISSING_TYPES = set(CLAUSE_TYPES)
RISK_LEVELS = ["高", "中", "低"]

EVIDENCE_IOU = 0.5          # evidence 字符 3-gram IoU 命中阈值


# --------------------------------------------------------------------------- #
# 文本 / 结构工具
# --------------------------------------------------------------------------- #
def norm(s: Any) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def ngrams(s: str, n: int = 3) -> set:
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def iou(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_lenient_hit(gold: Dict[str, Any], pred: Dict[str, Any]) -> bool:
    """命中：clause_id 精确相等，或 evidence 字符重叠（IoU）达标。不再用 clause_type 兜底。"""
    gid, pid = norm(gold.get("clause_id")), norm(pred.get("clause_id"))
    if gid and gid == pid:
        return True
    ge, pe = norm(gold.get("evidence")), norm(pred.get("evidence"))
    if ge and pe and iou(ngrams(ge), ngrams(pe)) >= EVIDENCE_IOU:
        return True
    return False


def greedy_match(golds: Sequence[Dict[str, Any]], preds: Sequence[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """一对一贪心匹配：优先 clause_id 精确，其次 evidence IoU 高者。"""
    cands = []
    for i, g in enumerate(golds):
        for j, p in enumerate(preds):
            if not is_lenient_hit(g, p):
                continue
            gid, pid = norm(g.get("clause_id")), norm(p.get("clause_id"))
            prio = 1.0 if (gid and gid == pid) else iou(ngrams(norm(g.get("evidence"))), ngrams(norm(p.get("evidence"))))
            same_meta = (norm(g.get("clause_type")) == norm(p.get("clause_type"))
                         and g.get("risk_level") == p.get("risk_level"))
            cands.append((1 if same_meta else 0, prio, i, j))
    cands.sort(reverse=True)
    used_g, used_p, out = set(), set(), []
    for _, _, i, j in cands:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        out.append((i, j))
    return out


def extract_json(raw: str) -> Optional[Dict[str, Any]]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def schema_check(obj: Optional[Dict[str, Any]], contract_text: str) -> Tuple[bool, List[str]]:
    """严格 schema 校验：字段齐全 + 类型 + 枚举 + evidence 原文子串 + 关键字段非空。"""
    if not isinstance(obj, dict):
        return False, ["输出不是 JSON 对象"]
    problems: List[str] = []
    for f in REQUIRED_FIELDS:
        if f not in obj:
            problems.append(f"缺字段 {f}")

    ct = obj.get("contract_type")
    if not isinstance(ct, str) or ct not in CONTRACT_TYPES:
        problems.append(f"contract_type 非法: {ct!r}")

    sec = obj.get("contract_type_secondary")
    if not isinstance(sec, list) or any((not isinstance(x, str)) or x not in CONTRACT_TYPES for x in sec):
        problems.append("contract_type_secondary 非字符串数组或含非法枚举")

    if obj.get("overall_risk") not in RISK_LEVELS:
        problems.append(f"overall_risk 非法: {obj.get('overall_risk')!r}")

    items = obj.get("risk_items")
    if not isinstance(items, list):
        problems.append("risk_items 不是数组")
    else:
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                problems.append(f"risk_items[{i}] 不是对象")
                continue
            for f in RISK_ITEM_REQUIRED_FIELDS:
                if f not in it:
                    problems.append(f"risk_items[{i}] 缺字段 {f}")
            if "clause_id" in it and (
                not isinstance(it.get("clause_id"), str) or not it.get("clause_id", "").strip()
            ):
                problems.append(f"risk_items[{i}].clause_id 出现但为空/非字符串（无编号应省略该键）")
            if it.get("clause_type") not in CLAUSE_TYPES:
                problems.append(f"risk_items[{i}].clause_type 非法")
            if it.get("risk_level") not in RISK_LEVELS:
                problems.append(f"risk_items[{i}].risk_level 非法")
            ev = it.get("evidence")
            if not isinstance(ev, str) or not ev.strip():
                problems.append(f"risk_items[{i}].evidence 为空/非字符串")
            elif ev not in contract_text:
                problems.append(f"risk_items[{i}].evidence 非原文子串")
            for f in ("risk_reason", "revision_suggestion"):
                if not isinstance(it.get(f), str) or not it.get(f, "").strip():
                    problems.append(f"risk_items[{i}].{f} 为空/非字符串")

    miss = obj.get("missing_clauses")
    if not isinstance(miss, list) or any((not isinstance(x, str)) or x not in MISSING_TYPES for x in miss):
        problems.append("missing_clauses 非字符串数组或含非法枚举")

    if not isinstance(obj.get("summary"), str) or not obj.get("summary", "").strip():
        problems.append("summary 为空/非字符串")
    if not isinstance(obj.get("needs_human_review"), bool):
        problems.append("needs_human_review 非布尔值")

    return (len(problems) == 0), problems[:5]


def prf(tp: int, n_pred: int, n_gold: int) -> Dict[str, Any]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
class Generator:
    def __init__(self, model_dir: str, adapter_dir: str = "", load_4bit: bool = True,
                 max_new_tokens: int = 2560, batch_size: int = 1):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.batch_size = max(1, batch_size)
        self.device_cuda = torch.cuda.is_available()

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if load_4bit and self.device_cuda:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.bfloat16
            kwargs["device_map"] = "auto" if self.device_cuda else None

        self.model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
        self.adapter_dir = adapter_dir or ""
        if self.adapter_dir:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir)
        self.model.eval()

    def generate_batch(self, prompts: List[str]) -> Tuple[List[str], List[int]]:
        torch = self.torch
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True,
                             add_special_tokens=False).to(self.model.device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new_ids = out[:, prompt_len:]
        texts = self.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        pad = self.tokenizer.pad_token_id
        counts = [int((row != pad).sum().item()) for row in new_ids]
        return texts, counts


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #
def evaluate(rows: List[Dict[str, Any]], gen: Generator, limit: int = 0) -> Dict[str, Any]:
    subset = rows[:limit] if limit else rows
    n = max(1, len(subset))

    json_ok = schema_ok_cnt = 0
    ev_sample_ok = ev_sample_cond_ok = ev_sample_cond_n = 0
    ev_item_ok = ev_item_n = 0
    cid_hit = 0
    tp_len = n_pred = n_gold = tp_strict = 0
    high_gold = high_tp = 0
    miss_tp = miss_pred = miss_gold = miss_exact = 0
    overall_correct = 0
    per_class = {lv: {"tp": 0, "n_pred": 0, "n_gold": 0} for lv in RISK_LEVELS}
    empty_output = 0
    schema_problem_samples: List[Dict[str, Any]] = []
    invalid_ids: List[str] = []
    gen_tokens = 0
    records: List[Dict[str, Any]] = []

    t0 = time.time()
    bs = gen.batch_size
    for start in range(0, len(subset), bs):
        chunk = subset[start:start + bs]
        prompts = [build_prompt(instruction=r.get("instruction") or INSTRUCTION,
                               contract_text=r.get("input", "")) for r in chunk]
        t_gen = time.time()
        texts, counts = gen.generate_batch(prompts)
        gen_tokens += sum(counts)
        dt = time.time() - t_gen

        for row, raw in zip(chunk, texts):
            cid = row.get("contract_id")
            text = row.get("input", "")
            gold = json.loads(row["output"])
            parsed = extract_json(raw)
            ok_json = parsed is not None
            ok_schema, problems = schema_check(parsed, text)
            json_ok += int(ok_json)
            schema_ok_cnt += int(ok_schema)
            if not ok_json:
                invalid_ids.append(str(cid))
            elif problems and len(schema_problem_samples) < 20:
                schema_problem_samples.append({"contract_id": cid, "problems": problems})

            pred = parsed if isinstance(parsed, dict) else {}
            p_items = [i for i in pred.get("risk_items", []) if isinstance(i, dict)]
            g_items = [i for i in gold.get("risk_items", []) if isinstance(i, dict)]
            n_pred += len(p_items)
            n_gold += len(g_items)
            empty_output += int((not p_items) or (not ok_json))

            # evidence：item 级 + 样本级
            sample_all_exact = len(p_items) > 0
            for it in p_items:
                ev_item_n += 1
                ev = it.get("evidence")
                good = isinstance(ev, str) and bool(ev.strip()) and ev in text
                ev_item_ok += int(good)
                sample_all_exact = sample_all_exact and good
            ev_sample_ok += int(sample_all_exact)
            if p_items:
                ev_sample_cond_n += 1
                ev_sample_cond_ok += int(sample_all_exact)

            # clause_id 命中率（预测侧）
            gold_ids = {norm(g.get("clause_id")) for g in g_items if norm(g.get("clause_id"))}
            cid_hit += sum(1 for p in p_items if norm(p.get("clause_id")) in gold_ids)

            # 风险项匹配：lenient / strict
            matched = greedy_match(g_items, p_items)
            tp_len += len(matched)
            for gi, pj in matched:
                g, p = g_items[gi], p_items[pj]
                if (norm(g.get("clause_type")) == norm(p.get("clause_type"))
                        and g.get("risk_level") == p.get("risk_level")):
                    tp_strict += 1

            # 高风险召回（lenient 命中且预测为高）
            matched_g = {gi: pj for gi, pj in matched}
            for gi, g in enumerate(g_items):
                if g.get("risk_level") != "高":
                    continue
                high_gold += 1
                pj = matched_g.get(gi)
                if pj is not None and p_items[pj].get("risk_level") == "高":
                    high_tp += 1

            # overall_risk
            g_or, p_or = gold.get("overall_risk"), pred.get("overall_risk")
            if g_or in per_class:
                per_class[g_or]["n_gold"] += 1
            if p_or in per_class:
                per_class[p_or]["n_pred"] += 1
            if g_or == p_or and g_or in per_class:
                overall_correct += 1
                per_class[g_or]["tp"] += 1

            # missing_clauses
            g_set = {norm(x) for x in gold.get("missing_clauses", []) if norm(x)}
            p_set = {norm(x) for x in pred.get("missing_clauses", []) if norm(x)}
            miss_gold += len(g_set)
            miss_pred += len(p_set)
            miss_tp += len(g_set & p_set)
            miss_exact += int(g_set == p_set)

            records.append({
                "contract_id": cid,
                "json_valid": ok_json,
                "schema_ok": ok_schema,
                "pred_overall_risk": p_or,
                "gold_overall_risk": g_or,
                "pred_n_items": len(p_items),
                "gold_n_items": len(g_items),
                "matched_lenient": len(matched),
            })

        done = min(start + bs, len(subset))
        elapsed = time.time() - t0
        print(f"  [eval] {done}/{len(subset)}  本批 {dt:.1f}s  "
              f"累计 {elapsed:.1f}s  ({(gen_tokens / max(elapsed, 1e-6)):.1f} tok/s)", flush=True)

    total_elapsed = time.time() - t0
    macro_f1 = sum(prf(v["tp"], v["n_pred"], v["n_gold"])["f1"] for v in per_class.values()) / len(RISK_LEVELS)

    metrics = {
        "n": len(subset),
        "json_valid_rate": round(json_ok / n, 4),
        "schema_ok_rate": round(schema_ok_cnt / n, 4),
        "evidence_rate": round(ev_sample_ok / n, 4),
        "evidence_rate_conditional": round(ev_sample_cond_ok / max(1, ev_sample_cond_n), 4),
        "evidence_exact_rate": round(ev_item_ok / max(1, ev_item_n), 4),
        "evidence_items": ev_item_n,
        "risk_items_lenient": prf(tp_len, n_pred, n_gold),
        "risk_items_strict": prf(tp_strict, n_pred, n_gold),
        "clause_id_match_rate": round(cid_hit / max(1, n_pred), 4),
        "high_risk_recall": round(high_tp / high_gold, 4) if high_gold else 0.0,
        "high_risk_support": high_gold,
        "overall_risk_accuracy": round(overall_correct / n, 4),
        "overall_risk_macro_f1": round(macro_f1, 4),
        "overall_risk_per_class": {lv: prf(v["tp"], v["n_pred"], v["n_gold"]) for lv, v in per_class.items()},
        "missing_clauses_prf": prf(miss_tp, miss_pred, miss_gold),
        "missing_clauses_exact_match": round(miss_exact / n, 4),
        "empty_output_rate": round(empty_output / n, 4),
        "speed": {
            "elapsed_sec": round(total_elapsed, 1),
            "samples_per_sec": round(len(subset) / max(total_elapsed, 1e-6), 4),
            "sec_per_sample": round(total_elapsed / len(subset), 3) if subset else 0.0,
            "generated_tokens": gen_tokens,
            "tokens_per_sec": round(gen_tokens / max(total_elapsed, 1e-6), 2),
            "avg_tokens_per_sample": round(gen_tokens / max(1, len(subset)), 1),
            "batch_size": bs,
            "max_new_tokens": gen.max_new_tokens,
        },
    }
    return {
        "metrics": metrics,
        "invalid_json_ids": invalid_ids[:50],
        "n_invalid_json": len(invalid_ids),
        "schema_problem_samples": schema_problem_samples,
        "records": records,
    }


def fmt_table(results: Dict[str, Dict[str, Any]]) -> str:
    rows = [
        ("json_valid_rate", "JSON 合法率"),
        ("schema_ok_rate", "schema 合法率"),
        ("evidence_rate", "evidence 原文率(样本)"),
        ("evidence_rate_conditional", "evidence 原文率(条件)"),
        ("evidence_exact_rate", "evidence 精确率(item)"),
        ("risk_items_lenient.f1", "risk F1 (lenient)"),
        ("risk_items_strict.f1", "risk F1 (strict)"),
        ("clause_id_match_rate", "clause_id 命中率"),
        ("high_risk_recall", "高风险召回"),
        ("overall_risk_accuracy", "overall_risk Acc"),
        ("overall_risk_macro_f1", "overall_risk macro-F1"),
        ("missing_clauses_prf.f1", "missing_clauses F1"),
        ("missing_clauses_exact_match", "missing_clauses 完全一致"),
        ("empty_output_rate", "空输出率"),
        ("speed.samples_per_sec", "样本/秒"),
        ("speed.tokens_per_sec", "token/秒"),
    ]
    names = list(results.keys())
    width = max(len(label) for _, label in rows) + 2
    lines = [f"{'指标':<{width}}" + "".join(f"{n:>16}" for n in names)]
    lines.append("-" * (width + 16 * len(names)))
    for key, label in rows:
        cells = []
        for n in names:
            val: Any = results[n]["metrics"]
            for part in key.split("."):
                val = val.get(part) if isinstance(val, dict) else None
            cells.append(f"{val:>16.4f}" if isinstance(val, (int, float)) else f"{'-':>16}")
        lines.append(f"{label:<{width}}" + "".join(cells))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="合同审查 base vs LoRA 评测（先测速再全量）")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    ap.add_argument("--adapter-dir", default="", help="LoRA 适配器目录；留空只评 base")
    ap.add_argument("--also-base", action="store_true", help="先评 base 再评 LoRA，输出对比")
    ap.add_argument("--limit", type=int, default=int(os.environ.get("EVAL_LIMIT", "20")),
                    help="只评测前 N 条（默认 20 条测速）；0 = 全量")
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("EVAL_BATCH_SIZE", "1")))
    ap.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("EVAL_MAX_NEW_TOKENS", "2560")),
                    help="生成长度上限，可 CLI 覆盖（>= 2048）")
    ap.add_argument("--no-4bit", action="store_true", help="不用 4bit 加载（默认 4bit 省显存）")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    if not args.model_dir:
        ap.error("必须提供 --model-dir 或设置 MODEL_DIR")
    data_path = os.path.join(args.data_dir, f"contract_{args.split}.jsonl")
    if not os.path.isfile(data_path):
        ap.error(f"缺少数据文件: {data_path}")

    rows = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    print(f"[info] {data_path}: {len(rows)} 条；本次评测 {args.limit or '全部'} 条；"
          f"batch_size={args.batch_size} max_new_tokens={args.max_new_tokens}")
    if rows and rows[0].get("instruction") != INSTRUCTION:
        print("[warn] 数据中的 instruction 与 prompt_utils 不一致，请重跑数据转换", file=sys.stderr)

    runs: List[Tuple[str, str]] = []
    if args.also_base:
        runs.append(("base", ""))
        if args.adapter_dir:
            runs.append(("lora", args.adapter_dir))
    else:
        runs.append(("lora" if args.adapter_dir else "base", args.adapter_dir))

    results: Dict[str, Dict[str, Any]] = {}
    for name, adapter in runs:
        print(f"\n==== 评测 {name}（adapter={adapter or '<none>'}）====")
        gen = Generator(args.model_dir, adapter, load_4bit=not args.no_4bit,
                        max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        results[name] = evaluate(rows, gen, args.limit)
        m = results[name]["metrics"]
        print(f"[speed] {name}: {m['speed']['sec_per_sample']}s/条，"
              f"{m['speed']['tokens_per_sec']} tok/s，生成 {m['speed']['avg_tokens_per_sample']} token/条")
        del gen
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    table = fmt_table(results)
    print("\n" + table)

    payload = {
        "config": {
            "data_dir": os.path.abspath(args.data_dir),
            "split": args.split,
            "model_dir": os.path.abspath(args.model_dir),
            "adapter_dir": os.path.abspath(args.adapter_dir) if args.adapter_dir else "",
            "limit": args.limit,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "load_4bit": not args.no_4bit,
            "evidence_iou_threshold": EVIDENCE_IOU,
            "prompt_builder": "prompt_utils.build_prompt (alpaca + qwen, incl. Qwen default system)",
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "runs": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in results.items()},
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[ok] 指标已写入 {args.out_json}")

    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(f"# 合同审查评测（{args.split}，n={args.limit or len(rows)}）\n\n")
            f.write("```\n" + table + "\n```\n\n")
            for name, res in results.items():
                f.write(f"## {name}\n\n```json\n")
                f.write(json.dumps(res["metrics"], ensure_ascii=False, indent=2))
                f.write("\n```\n\n")
        print(f"[ok] Markdown 报告已写入 {args.out_md}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
