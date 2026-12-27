#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 Qwen tokenizer + 真实 chat 模板统计训练序列长度，决定 cutoff_len。

与旧版（数纯文本字符）的区别：这里按 LLaMA Factory 的实际编码方式计数——
  prompt  = chat 模板包裹后的 system(Qwen 默认) + user(instruction+input) + assistant 起始符
  target  = response + <|im_end|>\n
  total   = len(tokenize(prompt)) + len(tokenize(target))
其中 prompt 由 prompt_utils.build_prompt 构造，与训练/评测/推理同源（逐 token 一致由
check_prompt_consistency.py 在服务器上断言）。

用法（服务器）：
  python check_token_length.py --data-dir ./data --model-dir $MODEL_DIR \
      --report-json logs/token_length.json

无 transformers / 无 tokenizer 时用字符估算（明确标注 APPROX，仅供预判）：
  python check_token_length.py --data-dir ./data --approx --chars-per-token 1.4
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_utils import (  # noqa: E402
    INSTRUCTION,
    build_prompt,
    build_response_text,
    describe as describe_prompt,
)

CANDIDATE_CUTOFFS = [4096, 6144, 8192, 12288, 16384]


def pctl(sorted_vals: List[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def describe(vals: List[int]) -> Dict[str, int]:
    s = sorted(vals)
    if not s:
        return {"n": 0, "min": 0, "median": 0, "p95": 0, "max": 0}
    return {"n": len(s), "min": s[0], "median": int(statistics.median(s)),
            "p95": pctl(s, 0.95), "max": s[-1]}


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="按 chat 模板统计训练序列 token 长度，决定 cutoff_len")
    ap.add_argument("--data-dir", required=True, help="含 contract_{split}.jsonl 的目录")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""),
                    help="Qwen 模型/tokenizer 目录（可只含 tokenizer 文件）")
    ap.add_argument("--tokenizer", default="", help="tokenizer 路径，默认同 --model-dir")
    ap.add_argument("--approx", action="store_true", help="强制字符估算（不加载 tokenizer）")
    ap.add_argument("--chars-per-token", type=float, default=1.4)
    ap.add_argument("--cutoffs", default=",".join(str(c) for c in CANDIDATE_CUTOFFS))
    ap.add_argument("--report-json", default="")
    args = ap.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    cutoffs = [int(c) for c in args.cutoffs.split(",") if c.strip()]

    tokenizer = None
    mode = "APPROX(chars/%.2f,无模板开销)" % args.chars_per_token
    if not args.approx:
        tok_path = args.tokenizer or args.model_dir
        try:
            from transformers import AutoTokenizer  # 延迟导入，便于本地无依赖运行
            if not tok_path:
                raise FileNotFoundError("未提供 --model-dir/--tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
            mode = "QWEN_CHAT_TEMPLATE(%s)" % getattr(tokenizer, "name_or_path", tok_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 无法加载 Qwen tokenizer（{exc}）；回退到字符估算", file=sys.stderr)

    def n_tokens(text: str) -> int:
        if tokenizer is not None:
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])
        return int(len(text) / args.chars_per_token) + 1

    result: Dict[str, Any] = {
        "mode": mode,
        "cutoffs": cutoffs,
        "prompt_source": describe_prompt(),
        "splits": {},
    }
    print(f"统计模式：{mode}")
    print(f"prompt 来源：{result['prompt_source']['module']} "
          f"(instruction sha256={result['prompt_source']['instruction_sha256'][:16]}…)")
    print("计数方式：prompt = chat 模板(system(Qwen 默认) + user + assistant 起始符)；"
          "total = prompt + response + <|im_end|>\n")

    all_totals: List[int] = []
    header = f"{'split':<6} {'n':>5} {'prompt(min/med/p95/max)':>26} {'total(min/med/p95/max)':>26}"
    print(header)
    print("-" * len(header))

    for split in splits:
        path = os.path.join(args.data_dir, f"contract_{split}.jsonl")
        if not os.path.isfile(path):
            print(f"[warn] 缺少 {path}", file=sys.stderr)
            continue
        rows = load_rows(path)
        prompts, totals = [], []
        for row in rows:
            prompt_text = build_prompt(
                instruction=row.get("instruction") or INSTRUCTION,
                contract_text=row.get("input", ""),
            )
            target_text = build_response_text(row.get("output", ""))
            np_ = n_tokens(prompt_text)
            nt = n_tokens(target_text)
            prompts.append(np_)
            totals.append(np_ + nt)
        all_totals.extend(totals)
        dp, dt = describe(prompts), describe(totals)
        trunc = {c: round(sum(1 for t in totals if t > c) / max(1, len(totals)), 4) for c in cutoffs}
        result["splits"][split] = {
            "n": len(rows), "prompt": dp, "total": dt, "truncation_ratio": trunc,
        }
        print(f"{split:<6} {len(rows):>5} "
              f"{dp['min']:>5}/{dp['median']:<5}/{dp['p95']:<5}/{dp['max']:<5} "
              f"{dt['min']:>5}/{dt['median']:<5}/{dt['p95']:<5}/{dt['max']:<5}")

    if not all_totals:
        print("[error] 没有可统计的样本", file=sys.stderr)
        return 2

    print("\n候选 cutoff_len 下的截断比例（total > cutoff 的样本占比）：")
    print(f"{'cutoff_len':>10} " + " ".join(f"{s:>9}" for s in result["splits"]))
    for c in cutoffs:
        cells = [f"{result['splits'][s]['truncation_ratio'][c] * 100:>8.2f}%" for s in result["splits"]]
        print(f"{c:>10} " + " ".join(cells))

    overall = describe(all_totals)
    recommend = None
    for c in cutoffs:
        if sum(1 for t in all_totals if t > c) / len(all_totals) <= 0.01:
            recommend = c
            break
    if recommend is None:
        recommend = max(cutoffs + [overall["max"]])
    result["overall_total"] = overall
    result["recommended_cutoff_len"] = recommend

    print(f"\n全量 total：min={overall['min']} median={overall['median']} "
          f"p95={overall['p95']} max={overall['max']}")
    print(f"建议 cutoff_len >= {recommend}（覆盖 99% 样本的最小候选值）")
    print("提醒：字符估算模式不含模板开销、偏乐观；以服务器上真实 tokenizer 的结果为准。"
          "当前 train_contract.yaml 为 6144，如实测 max 逼近该值请上调并记录实验笔记。")
    if tokenizer is None:
        print("[note] 本次为字符估算，不能作为最终依据。")

    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[ok] 结果已写入 {args.report_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
