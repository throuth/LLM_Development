"""冒烟集一键产出：生成 20 份合成合同 -> 校验 -> 写报告 -> 校验器自检。

用法：
    python3 data_prep/make_smoke.py

产物：
    data_prep/out/smoke_20.jsonl          20 份样本（信封结构 contract_id/input/output/meta）
    data_prep/out/validation_report.json  校验结果 + 分布统计
    data_prep/out/smoke_manifest.json     可复现清单（seed、版本、sha256、覆盖度断言）
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from generator import generate, write_jsonl  # noqa: E402
from taxonomy import CLAUSE_TYPES, CONTRACT_TYPES, LIMITS, REQUIRED_CLAUSES, SCHEMA_VERSION  # noqa: E402
from validator import (  # noqa: E402
    ValidationResult,
    load_jsonl,
    print_issues,
    report_payload,
    validate_dataset,
    validate_record,
)

SEED = 42
OUT_DIR = HERE / "out"
SMOKE_PATH = OUT_DIR / "smoke_20.jsonl"
REPORT_PATH = OUT_DIR / "validation_report.json"
MANIFEST_PATH = OUT_DIR / "smoke_manifest.json"
# 冒烟集按合同类型分配，确保 7 类全覆盖且每类至少 1 份；全部落入 smoke split
SMOKE_ALLOCATION = {
    "采购": 4,
    "销售": 4,
    "服务": 4,
    "保密": 3,
    "劳动与劳务": 2,
    "租赁": 1,
    "其他": 2,
}


def _mutations() -> list[tuple[str, str, callable]]:
    """构造非法样本，验证校验器真的能拦住（而不是永远 PASS）。"""

    def break_evidence(rec: dict) -> None:
        rec["output"]["risk_items"][0]["evidence"] = "本合同并不存在这一句话。"

    def break_overall(rec: dict) -> None:
        rec["output"]["overall_risk"] = "低" if rec["output"]["overall_risk"] != "低" else "高"

    def break_missing(rec: dict) -> None:
        required = set(REQUIRED_CLAUSES[rec["output"]["contract_type"]])
        outside = next(ct for ct in CLAUSE_TYPES if ct not in required)
        rec["output"]["missing_clauses"] = sorted(set(rec["output"]["missing_clauses"]) | {outside})

    def leak_contract_id(rec: dict) -> None:
        rec["output"]["contract_id"] = rec["contract_id"]

    def break_review_flag(rec: dict) -> None:
        rec["output"]["needs_human_review"] = not rec["output"]["needs_human_review"]

    def break_clause_id(rec: dict) -> None:
        rec["output"]["risk_items"][0]["clause_id"] = "第99条"

    def break_summary(rec: dict) -> None:
        rec["output"]["summary"] = "风" * (LIMITS["summary_max_chars"] + 20)

    return [
        ("evidence 非原文子串", "V1", break_evidence),
        ("overall_risk 与风险项不一致", "V2", break_overall),
        ("missing_clauses 超出该类型必备清单", "V3", break_missing),
        ("output 混入服务端字段 contract_id", "S2", leak_contract_id),
        ("needs_human_review 违反推导规则", "V12", break_review_flag),
        ("clause_id 不存在于原文", "V6", break_clause_id),
        ("summary 超长", "V10", break_summary),
    ]


def self_test(records: list[dict]) -> tuple[bool, list[str]]:
    """校验器自检：每个变异样本必须触发预期规则，否则校验器不可信。"""
    probe = next(r for r in records if r["output"]["risk_items"])
    lines: list[str] = []
    passed = True
    for name, expected_rule, mutate in _mutations():
        sample = copy.deepcopy(probe)
        mutate(sample)
        result = ValidationResult()
        validate_record(sample, result, "[selftest]")
        hit = [i for i in result.issues if i.rule == expected_rule]
        ok = bool(hit)
        passed = passed and ok
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {name} -> 期望 {expected_rule}，命中 {len(hit)} 条")
    return passed, lines


def main() -> None:
    allocation = {ct: {"smoke": n} for ct, n in SMOKE_ALLOCATION.items()}
    records = generate(allocation, SEED, family_size=1)
    write_jsonl(records, SMOKE_PATH)

    loaded = load_jsonl(SMOKE_PATH)
    result = validate_dataset(loaded)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report_payload(result), ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"== 冒烟集：{len(loaded)} 份合同，seed={SEED}，schema v{SCHEMA_VERSION} ==")
    header = f"{'id':<9}{'contract_type':<12}{'title':<9}{'our_side':<7}{'条数':<5}{'风险':<5}{'整体':<5}{'缺失'}"
    print(header)
    print("-" * len(header) + "-" * 20)
    for rec in loaded:
        out, meta = rec["output"], rec["meta"]
        print(
            f"{rec['contract_id']:<9}{out['contract_type']:<12}{meta['title_style']:<9}"
            f"{meta['our_side']:<7}{meta['n_clauses']:<5}{len(out['risk_items']):<5}"
            f"{out['overall_risk']:<5}{'、'.join(out['missing_clauses']) or '无'}"
        )

    stats = result.stats
    print("\n-- 覆盖度断言 --")
    checks = {
        "7 类 contract_type 全覆盖": set(stats["contract_type_distribution"]) == set(CONTRACT_TYPES),
        "中性标题占比 == 30%": stats["neutral_title_ratio"] == 0.30,
        "每份 1~4 个风险项": all(
            LIMITS["risk_items_min"] <= len(r["output"]["risk_items"]) <= LIMITS["risk_items_max"] for r in loaded
        ),
        "每份 10~20 条条款": all(
            LIMITS["clauses_min"] <= r["meta"]["n_clauses"] <= LIMITS["clauses_max"] for r in loaded
        ),
        "每份至少 1 项 missing_clauses": all(bool(r["output"]["missing_clauses"]) for r in loaded),
        "采购 our_side 全为买方": all(
            r["meta"]["our_side"] == "买方" for r in loaded if r["output"]["contract_type"] == "采购"
        ),
        "销售 our_side 全为卖方": all(
            r["meta"]["our_side"] == "卖方" for r in loaded if r["output"]["contract_type"] == "销售"
        ),
        "存在 V4 弱覆盖样本": stats["v4_overlap_records"] > 0,
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    print("\n-- 校验器自检（注入缺陷应被拦截）--")
    selftest_ok, lines = self_test(loaded)
    print("\n".join(lines))

    print("\n-- 校验结果 --")
    print_issues(result)
    print(
        f"\n错误 {len(result.errors)} | 告警 {len(result.warnings)} | "
        f"{'PASS' if result.ok() else 'FAIL'}"
    )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "generator": "generator.py:SMOKE_ALLOCATION",
        "allocation": SMOKE_ALLOCATION,
        "records": len(loaded),
        "sha256": hashlib.sha256(SMOKE_PATH.read_bytes()).hexdigest(),
        "coverage_checks": checks,
        "validator_self_test_passed": selftest_ok,
        "stats": stats,
        "files": {
            "dataset": str(SMOKE_PATH.relative_to(HERE)),
            "report": str(REPORT_PATH.relative_to(HERE)),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n样本: {SMOKE_PATH}")
    print(f"报告: {REPORT_PATH}")
    print(f"清单: {MANIFEST_PATH}")

    all_ok = result.ok() and selftest_ok and all(checks.values())
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
