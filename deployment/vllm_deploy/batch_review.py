#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量调用 vLLM 审查一组合同，并生成技术汇总与人工复核表。

本脚本不自动计算法律准确率。风险召回、误报和理由质量需要合同审阅者根据原文
填写生成的 manual_review.csv 后再统计。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


MANUAL_COLUMNS = [
    "manual_high_risk_recall_0_1",
    "manual_false_positive_count",
    "manual_evidence_relevance_1_5",
    "manual_reason_quality_1_5",
    "manual_suggestion_quality_1_5",
    "manual_overall_pass_0_1",
    "reviewer",
    "notes",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="批量审查脱敏合同并生成人工复核表")
    parser.add_argument("--input-dir", required=True, help="存放 UTF-8 .txt 合同的目录")
    parser.add_argument("--output-dir", required=True, help="批量结果输出目录")
    parser.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("LORA_NAME", "contract"))
    parser.add_argument("--prompt-utils", default=os.environ.get("PROMPT_UTILS_PATH", ""))
    parser.add_argument("--prompt-mode", choices=["raw", "chat"], default="raw")
    parser.add_argument("--max-tokens", type=int, default=2560)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--review-script",
        default=str(Path(__file__).with_name("review_contract.py")),
        help="review_contract.py 路径",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    review_script = Path(args.review_script).resolve()
    if not input_dir.is_dir():
        parser.error(f"输入目录不存在：{input_dir}")
    if not review_script.is_file():
        parser.error(f"审查脚本不存在：{review_script}")

    files = sorted(input_dir.glob("*.txt"))
    if not files:
        parser.error(f"{input_dir} 中没有 .txt 合同")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    manual_rows: List[Dict[str, Any]] = []
    for index, source in enumerate(files, start=1):
        contract_id = source.stem
        result_path = output_dir / f"{contract_id}.json"
        command = [
            sys.executable,
            str(review_script),
            "--contract-file", str(source),
            "--base-url", args.base_url,
            "--model", args.model,
            "--prompt-mode", args.prompt_mode,
            "--mode", "json_schema",
            "--max-tokens", str(args.max_tokens),
            "--timeout", str(args.timeout),
            "--out-json", str(result_path),
        ]
        if args.prompt_utils:
            command.extend(["--prompt-utils", args.prompt_utils])

        print(f"\n[{index}/{len(files)}] {contract_id}")
        started = time.time()
        proc = subprocess.run(command)
        elapsed = time.time() - started
        payload: Dict[str, Any] = {}
        if result_path.is_file():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}

        report = payload.get("report") if isinstance(payload.get("report"), dict) else {}
        risk_items = report.get("risk_items") if isinstance(report.get("risk_items"), list) else []
        high_count = sum(
            1 for item in risk_items if isinstance(item, dict) and item.get("risk_level") == "高"
        )
        row = {
            "contract_id": contract_id,
            "source_file": str(source),
            "result_file": str(result_path),
            "return_code": proc.returncode,
            "elapsed_sec": round(elapsed, 2),
            "valid": bool(payload.get("valid")),
            "issue_count": len(payload.get("issues") or []),
            "semantic_warning_count": len(payload.get("semantic_warnings") or []),
            "semantic_warnings": payload.get("semantic_warnings") or [],
            "contract_type": report.get("contract_type"),
            "overall_risk": report.get("overall_risk"),
            "risk_item_count": len(risk_items),
            "high_risk_item_count": high_count,
            "missing_clause_count": len(report.get("missing_clauses") or []),
            "needs_human_review": report.get("needs_human_review"),
        }
        rows.append(row)
        manual_rows.append({
            "contract_id": contract_id,
            "result_file": str(result_path),
            "schema_and_evidence_valid": row["valid"],
            "semantic_warning_count": row["semantic_warning_count"],
            "predicted_overall_risk": row["overall_risk"],
            **{column: "" for column in MANUAL_COLUMNS},
        })

    completed = [row for row in rows if row["return_code"] in (0, 1)]
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n": len(rows),
        "request_completed": len(completed),
        "request_failed": len(rows) - len(completed),
        "schema_evidence_valid": sum(1 for row in rows if row["valid"]),
        "with_semantic_warnings": sum(1 for row in rows if row["semantic_warning_count"]),
        "average_risk_items": round(sum(row["risk_item_count"] for row in rows) / len(rows), 3),
        "average_high_risk_items": round(sum(row["high_risk_item_count"] for row in rows) / len(rows), 3),
        "records": rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with (output_dir / "manual_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "contract_id",
                "result_file",
                "schema_and_evidence_valid",
                "semantic_warning_count",
                "predicted_overall_risk",
                *MANUAL_COLUMNS,
            ],
        )
        writer.writeheader()
        writer.writerows(manual_rows)

    print(f"\n完成：{len(rows)} 份合同")
    print(f"技术校验通过：{summary['schema_evidence_valid']}/{len(rows)}")
    print(f"存在语义警告：{summary['with_semantic_warnings']}/{len(rows)}")
    print(f"汇总：{output_dir / 'summary.json'}")
    print(f"人工复核表：{output_dir / 'manual_review.csv'}")
    return 0 if len(completed) == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
