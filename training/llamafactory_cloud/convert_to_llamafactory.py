#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1 合同数据（{contract_id, input.text, output, meta}）→ LLaMA Factory Alpaca 格式。

纯 Python 标准库实现，本地即可运行，不依赖 transformers / torch。

转换规则（只做格式映射，不改数据内容/标签/切分/数量）：
  instruction  : 固定合同审查指令（与 eval_contract.py / infer_contract.py 完全一致）
  input        : 原记录 input.text（整份合同原文，逐字保留）
  output       : json.dumps(原记录 output, ensure_ascii=False) —— 字符串形式的七字段审查报告 JSON
  contract_id  : 原样保留（仅用于回溯/分组评测，不参与训练）

用法：
  python convert_to_llamafactory.py \
      --src-dir /path/to/v1_final \
      --out-dir ./data \
      --report-dir ./reports

输出：
  <out-dir>/contract_{train,val,test}.jsonl
  <report-dir>/conversion_report.md, <report-dir>/conversion_validation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from typing import Any, Dict, Iterable, List, Tuple

REPORT_SCHEMA = "seven_field_contract_review"
# 七字段（顺序即输出顺序）
REQUIRED_OUTPUT_FIELDS = [
    "contract_type",
    "contract_type_secondary",
    "overall_risk",
    "risk_items",
    "missing_clauses",
    "summary",
    "needs_human_review",
]
RISK_ITEM_FIELDS = [
    "clause_id",
    "clause_type",
    "risk_level",
    "evidence",
    "risk_reason",
    "revision_suggestion",
]

# 固定合同审查指令：唯一来源为同目录 prompt_utils.py（训练/评测/推理共用）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_utils import INSTRUCTION, INSTRUCTION_SHA256  # noqa: E402

DEFAULT_EXPECTED = {"train": 2000, "val": 500, "test": 500}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(sorted_vals: List[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def check_output_schema(out: Any) -> List[str]:
    """返回问题列表；空列表表示通过。"""
    problems: List[str] = []
    if not isinstance(out, dict):
        return [f"output 不是 dict（{type(out).__name__}）"]
    missing = [k for k in REQUIRED_OUTPUT_FIELDS if k not in out]
    extra = [k for k in out if k not in REQUIRED_OUTPUT_FIELDS]
    if missing:
        problems.append(f"缺少字段 {missing}")
    if extra:
        problems.append(f"多余字段 {extra}")
    if not isinstance(out.get("contract_type"), str):
        problems.append("contract_type 不是字符串")
    if not isinstance(out.get("contract_type_secondary"), list):
        problems.append("contract_type_secondary 不是数组")
    if out.get("overall_risk") not in ("高", "中", "低"):
        problems.append(f"overall_risk 非法: {out.get('overall_risk')!r}")
    if not isinstance(out.get("risk_items"), list):
        problems.append("risk_items 不是数组")
    else:
        for i, item in enumerate(out["risk_items"]):
            if not isinstance(item, dict):
                problems.append(f"risk_items[{i}] 不是对象")
                continue
            for f in RISK_ITEM_FIELDS:
                if f not in item:
                    problems.append(f"risk_items[{i}] 缺字段 {f}")
            if item.get("risk_level") not in ("高", "中", "低"):
                problems.append(f"risk_items[{i}].risk_level 非法")
    if not isinstance(out.get("missing_clauses"), list):
        problems.append("missing_clauses 不是数组")
    if not isinstance(out.get("summary"), str):
        problems.append("summary 不是字符串")
    if not isinstance(out.get("needs_human_review"), bool):
        problems.append("needs_human_review 不是布尔值")
    return problems


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def convert_split(src_path: str, split: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    stats = {
        "split": split,
        "src": src_path,
        "src_sha256": sha256_file(src_path),
        "records": 0,
        "json_errors": 0,
        "schema_violations": 0,
        "schema_problems": [],
        "evidence_violations": 0,
        "evidence_checked": 0,
        "output_roundtrip_violations": 0,
        "input_chars": [],
        "output_chars": [],
        "skipped": 0,
    }

    with open(src_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                stats["skipped"] += 1
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                stats["json_errors"] += 1
                stats["schema_problems"].append(f"L{lineno}: JSON 解析失败 {exc}")
                continue

            # 原字段读取（只读，不改）
            contract_id = rec.get("contract_id")
            inp = rec.get("input")
            out = rec.get("output")
            if not isinstance(inp, dict) or not isinstance(inp.get("text"), str):
                stats["schema_violations"] += 1
                stats["schema_problems"].append(f"L{lineno}: input.text 缺失或非字符串")
                continue
            text = inp["text"]
            problems = check_output_schema(out)
            if problems:
                stats["schema_violations"] += 1
                if len(stats["schema_problems"]) < 50:
                    stats["schema_problems"].append(f"L{lineno}: " + "; ".join(problems))

            # evidence 必须是原文精确子串（校验，不修改）
            for item in out.get("risk_items", []) if isinstance(out, dict) else []:
                ev = item.get("evidence") if isinstance(item, dict) else None
                if not isinstance(ev, str):
                    continue
                stats["evidence_checked"] += 1
                if ev and ev not in text:
                    stats["evidence_violations"] += 1

            out_str = json.dumps(out, ensure_ascii=False)
            # 回读校验：字符串必须仍是等价的合法 JSON
            if json.loads(out_str) != out:
                stats["output_roundtrip_violations"] += 1

            stats["input_chars"].append(len(text))
            stats["output_chars"].append(len(out_str))
            stats["records"] += 1

            row = {
                "instruction": INSTRUCTION,
                "input": text,
                "output": out_str,
                "contract_id": contract_id,
            }
            rows.append(row)

    ic = sorted(stats.pop("input_chars"))
    oc = sorted(stats.pop("output_chars"))
    stats["input_chars_stats"] = {
        "min": ic[0] if ic else 0,
        "median": int(statistics.median(ic)) if ic else 0,
        "p95": pct(ic, 0.95),
        "max": ic[-1] if ic else 0,
    }
    stats["output_chars_stats"] = {
        "min": oc[0] if oc else 0,
        "median": int(statistics.median(oc)) if oc else 0,
        "p95": pct(oc, 0.95),
        "max": oc[-1] if oc else 0,
    }
    return rows, stats


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V1 合同数据 → LLaMA Factory Alpaca 格式")
    ap.add_argument("--src-dir", default=os.environ.get("CONTRACT_V1_DIR", ""),
                    help="V1 数据目录（含 contracts_{train,val,test}.jsonl），只读")
    ap.add_argument("--out-dir", default="./data", help="输出 jsonl 目录")
    ap.add_argument("--report-dir", default="", help="报告输出目录（默认与 out-dir 相同）")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--expected", default="train=2000,val=500,test=500",
                    help="期望计数，形如 train=2000,val=500,test=500；传空字符串则跳过计数校验")
    ap.add_argument("--samples", type=int, default=2, help="报告中每 split 展示的样例数")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.src_dir:
        ap.error("必须提供 --src-dir 或设置环境变量 CONTRACT_V1_DIR")
    if not os.path.isdir(args.src_dir):
        ap.error(f"源目录不存在: {args.src_dir}")

    out_dir = os.path.abspath(args.out_dir)
    report_dir = os.path.abspath(args.report_dir or args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    expected: Dict[str, int] = {}
    if args.expected.strip():
        for part in args.expected.split(","):
            k, _, v = part.partition("=")
            expected[k.strip()] = int(v)

    report: Dict[str, Any] = {
        "report_schema": REPORT_SCHEMA,
        "src_dir": os.path.abspath(args.src_dir),
        "out_dir": out_dir,
        "instruction_sha256": INSTRUCTION_SHA256,
        "splits": {},
        "samples": {},
        "all_contract_ids": {},
        "checks": {},
        "passed": True,
    }

    all_ids: Dict[str, List[str]] = {}
    for split in splits:
        src = os.path.join(args.src_dir, f"contracts_{split}.jsonl")
        if not os.path.isfile(src):
            print(f"[error] 缺少源文件: {src}", file=sys.stderr)
            return 2
        rows, stats = convert_split(src, split)

        dst = os.path.join(out_dir, f"contract_{split}.jsonl")
        with open(dst, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats["out"] = dst
        stats["out_sha256"] = sha256_file(dst)
        stats["converted"] = len(rows)
        report["splits"][split] = stats
        report["samples"][split] = rows[: max(0, args.samples)]
        all_ids[split] = [r.get("contract_id") for r in rows]
        print(f"[ok] {split}: {len(rows)} 条 -> {dst}")

    # ---- 跨 split 校验 ----
    flat = [(s, cid) for s, ids in all_ids.items() for cid in ids]
    dup_within = {s: len(ids) - len(set(ids)) for s, ids in all_ids.items()}
    seen: Dict[str, str] = {}
    cross: List[str] = []
    for s, cid in flat:
        if cid is None:
            continue
        if cid in seen and seen[cid] != s:
            cross.append(f"{cid}({seen[cid]}↔{s})")
        seen.setdefault(cid, s)
    dup_global = len([c for _, c in flat if c is not None]) - len(set(c for _, c in flat if c is not None))

    checks: Dict[str, Any] = {}
    checks["计数与期望一致"] = all(
        report["splits"][s]["converted"] == expected.get(s, report["splits"][s]["converted"]) for s in splits
    ) if expected else True
    checks["每行 JSON 可解析"] = all(report["splits"][s]["json_errors"] == 0 for s in splits)
    checks["output 结构合法（七字段齐全/类型/枚举）"] = all(
        report["splits"][s]["schema_violations"] == 0 for s in splits
    )
    checks["output 字符串可回读为等价 JSON"] = all(
        report["splits"][s]["output_roundtrip_violations"] == 0 for s in splits
    )
    checks["evidence 均为原文精确子串"] = all(
        report["splits"][s]["evidence_violations"] == 0 for s in splits
    )
    checks["contract_id split 内唯一"] = all(v == 0 for v in dup_within.values())
    checks["contract_id 不跨 split"] = len(cross) == 0

    report["checks"] = checks
    report["counts"] = {s: report["splits"][s]["converted"] for s in splits}
    report["expected_counts"] = expected
    report["duplicate_ids_within_split"] = dup_within
    report["duplicate_ids_global"] = dup_global
    report["cross_split_ids"] = cross[:20]
    report["passed"] = all(bool(v) for v in checks.values())

    json_path = os.path.join(report_dir, "conversion_validation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_path = os.path.join(report_dir, "conversion_report.md")
    write_markdown(md_path, report, splits)

    print(f"[ok] 校验报告: {json_path}")
    print(f"[ok] 转换报告: {md_path}")
    print("\n校验结果:")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"\n计数: {report['counts']}  总体: {'PASS' if report['passed'] else 'FAIL'}")
    return 0 if report["passed"] else 1


def write_markdown(path: str, report: Dict[str, Any], splits: List[str]) -> None:
    lines: List[str] = []
    add = lines.append
    add("# V1 → LLaMA Factory Alpaca 转换报告")
    add("")
    add(f"- 源目录（只读）：`{report['src_dir']}`")
    add(f"- 输出目录：`{report['out_dir']}`")
    add("- 报告结构：七字段（contract_type、contract_type_secondary、overall_risk、risk_items、"
        "missing_clauses、summary、needs_human_review）")
    add(f"- instruction sha256：`{report['instruction_sha256']}`")
    add(f"- 总体结果：**{'PASS' if report['passed'] else 'FAIL'}**")
    add("")
    add("## 1. 计数")
    add("")
    add("| split | 源记录数 | 期望 | 转换后 | 输出文件 |")
    add("| --- | ---: | ---: | ---: | --- |")
    for s in splits:
        st = report["splits"][s]
        exp = report["expected_counts"].get(s, "-")
        add(f"| {s} | {st['records']} | {exp} | {st['converted']} | `{os.path.basename(st['out'])}` |")
    add("")
    add("## 2. 逐 split 校验")
    add("")
    add("| split | JSON 解析失败 | schema 违规 | evidence 违规/检查数 | 回读不一致 | input 字数 min/median/p95/max | output 字数 min/median/p95/max |")
    add("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    for s in splits:
        st = report["splits"][s]
        i, o = st["input_chars_stats"], st["output_chars_stats"]
        add(
            f"| {s} | {st['json_errors']} | {st['schema_violations']} | "
            f"{st['evidence_violations']}/{st['evidence_checked']} | {st['output_roundtrip_violations']} | "
            f"{i['min']}/{i['median']}/{i['p95']}/{i['max']} | {o['min']}/{o['median']}/{o['p95']}/{o['max']} |"
        )
    add("")
    add("## 3. 全局校验")
    add("")
    add("| 检查 | 结果 |")
    add("| --- | --- |")
    for k, v in report["checks"].items():
        add(f"| {k} | {'PASS' if v else 'FAIL'} |")
    add("")
    add(f"- 全局 contract_id 重复数：{report['duplicate_ids_global']}")
    add(f"- 跨 split contract_id：{len(report['cross_split_ids'])}")
    add("")
    add("## 4. 源文件与产物 sha256")
    add("")
    add("| split | 源文件 sha256 | 产物 sha256 |")
    add("| --- | --- | --- |")
    for s in splits:
        st = report["splits"][s]
        add(f"| {s} | `{st['src_sha256']}` | `{st['out_sha256']}` |")
    add("")
    add("## 5. 样例（截断展示）")
    add("")
    for s in splits:
        add(f"### {s}")
        add("")
        if not report["samples"].get(s):
            add("（无）")
            add("")
            continue
        for i, row in enumerate(report["samples"][s], 1):
            add(f"**样例 {i}** · contract_id=`{row.get('contract_id')}`")
            add("")
            add("- instruction：" + short(row["instruction"], 160))
            add("- input：" + short(row["input"], 200))
            add("- output（字符串，前 400 字）：" + short(row["output"], 400))
            add("")
    add("## 6. 转换约定")
    add("")
    add("- `instruction`：固定合同审查指令（三处脚本逐字一致，sha256 见上）。")
    add("- `input`：原 `input.text` 逐字复制（整份合同），未做任何截断/改写。")
    add("- `output`：`json.dumps(原 output, ensure_ascii=False)`，七字段顺序与内容不变。")
    add("- `contract_id`：原样保留，仅用于回溯与分组评测；`meta` 未进入训练数据（保留在只读 V1 源中）。")
    add("- 切分、数量、标签：完全沿用 V1，未做去重/重平衡/重切分。")
    add("- 列名与 `dataset_info.json` 中 `prompt/query/response → instruction/input/output` 映射一致。")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
