"""schema v0.2 校验器：字段结构 + 业务规则 V1~V17 + 数据集级 D1/D2/D4。

设计原则：
- 纯标准库实现，不引入 jsonschema 等第三方依赖（团队规则：不引入隐式依赖）
- 规则编号、严重级别、枚举、长度上限全部从 schema_v0_2.json 读取，
  校验器本身不硬编码任何 schema 口径
- 输出 Issue 列表，ERROR 阻断交付、WARN 需人工判断（V4 已按确认降为告警）
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from taxonomy import (
    CLAUSE_TYPES,
    CONTRACT_TYPES,
    CORE_CLAUSES,
    DATASET_ENVELOPE_FIELDS,
    LIMITS,
    META_FIELDS,
    MODEL_OUTPUT_FIELDS,
    OUR_SIDE_CHOICES,
    OUR_SIDE_LOCKED,
    REQUIRED_CLAUSES,
    RISK_ITEM_FIELDS,
    RISK_ITEM_OPTIONAL_FIELDS,
    RISK_LEVELS,
    SCALE_ALLOCATION,
    SCHEMA,
    SPLITS,
    derive_needs_human_review,
    derive_overall_risk,
    risk_item_required_fields,
)

SEVERITY_BY_RULE: dict[str, str] = {r["id"]: r["severity"] for r in SCHEMA["validation_rules"]}


@dataclass
class Issue:
    rule: str
    severity: str
    path: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"rule": self.rule, "severity": self.severity, "path": self.path, "message": self.message}


@dataclass
class ValidationResult:
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add(self, rule: str, path: str, message: str, severity: str | None = None) -> None:
        level = severity or SEVERITY_BY_RULE.get(rule, "error")
        self.issues.append(Issue(rule=rule, severity=level, path=path, message=message))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warn"]

    def ok(self) -> bool:
        return not self.errors


def _find_all(haystack: str, needle: str) -> list[int]:
    positions: list[int] = []
    start = 0
    while True:
        pos = haystack.find(needle, start)
        if pos < 0:
            return positions
        positions.append(pos)
        start = pos + 1


def validate_record(record: dict, result: ValidationResult, where: str) -> None:
    # ---- S1 信封字段 ----
    if set(record) != set(DATASET_ENVELOPE_FIELDS):
        missing = set(DATASET_ENVELOPE_FIELDS) - set(record)
        extra = set(record) - set(DATASET_ENVELOPE_FIELDS)
        result.add("S1", where, f"信封字段不匹配，缺少{sorted(missing)}，多余{sorted(extra)}")
        return

    text = record["input"].get("text", "") if isinstance(record["input"], dict) else ""
    output = record["output"]
    meta = record["meta"]
    cid = record["contract_id"]

    # ---- V16 contract_id ----
    if not (isinstance(cid, str) and cid.startswith("syn-") and cid[4:].isdigit()):
        result.add("V16", f"{where}.contract_id", f"contract_id 格式非法: {cid!r}")

    # ---- S4 JSON 中不得出现 null ----
    def walk_null(node: Any, path: str) -> None:
        if node is None:
            result.add("S4", path, "出现 null 值")
        elif isinstance(node, dict):
            for k, v in node.items():
                walk_null(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk_null(v, f"{path}[{i}]")

    walk_null(record, where)

    # ---- S2 output 字段集合必须精确等于冻结的模型输出字段 ----
    if set(output) != set(MODEL_OUTPUT_FIELDS):
        missing = set(MODEL_OUTPUT_FIELDS) - set(output)
        extra = set(output) - set(MODEL_OUTPUT_FIELDS)
        result.add("S2", f"{where}.output", f"output 字段不匹配，缺少{sorted(missing)}，多余{sorted(extra)}")
        return

    contract_type = output["contract_type"]
    # ---- V13 枚举 ----
    if contract_type not in CONTRACT_TYPES:
        result.add("V13", f"{where}.output.contract_type", f"非法 contract_type: {contract_type!r}")
        return
    if not isinstance(output["contract_type_secondary"], list):
        result.add("V13", f"{where}.output.contract_type_secondary", "必须为数组")
        return
    if output["overall_risk"] not in SCHEMA["enums"]["overall_risk"]:
        result.add("V13", f"{where}.output.overall_risk", f"非法 overall_risk: {output['overall_risk']!r}")

    # ---- V5 secondary 规则 ----
    secondary = output["contract_type_secondary"]
    if len(secondary) > LIMITS["contract_type_secondary_max"]:
        result.add("V5", f"{where}.output.contract_type_secondary", f"长度超过 {LIMITS['contract_type_secondary_max']}")
    if contract_type in secondary:
        result.add("V5", f"{where}.output.contract_type_secondary", "不得包含主类型自身")
    if len(set(secondary)) != len(secondary):
        result.add("V5", f"{where}.output.contract_type_secondary", "存在重复项")
    for item in secondary:
        if item not in CONTRACT_TYPES:
            result.add("V13", f"{where}.output.contract_type_secondary", f"非法类型: {item!r}")

    # ---- V3 missing_clauses 必须属于该 contract_type 的必备清单 ----
    required = set(REQUIRED_CLAUSES[contract_type])
    missing_clauses = output["missing_clauses"]
    if not isinstance(missing_clauses, list):
        result.add("V3", f"{where}.output.missing_clauses", "必须为数组")
        missing_clauses = []
    for item in missing_clauses:
        if item not in CLAUSE_TYPES:
            result.add("V13", f"{where}.output.missing_clauses", f"非法 clause_type: {item!r}")
        elif item not in required:
            result.add(
                "V3",
                f"{where}.output.missing_clauses",
                f"{item!r} 不属于 {contract_type} 的必备条款清单 {sorted(required)}",
            )
    ordered_missing = [ct for ct in CLAUSE_TYPES if ct in set(missing_clauses)]
    if missing_clauses != ordered_missing:
        result.add("V15", f"{where}.output.missing_clauses", "未按 clause_type 固定顺序排列")

    # ---- risk_items 结构 ----
    risk_items = output["risk_items"]
    if not isinstance(risk_items, list):
        result.add("V13", f"{where}.output.risk_items", "必须为数组")
        risk_items = []
    if not (LIMITS["risk_items_min"] <= len(risk_items) <= LIMITS["risk_items_max"]):
        result.add(
            "V7",
            f"{where}.output.risk_items",
            f"风险项条数 {len(risk_items)} 超出 {LIMITS['risk_items_min']}~{LIMITS['risk_items_max']}",
        )

    spans: list[tuple[int, int, str]] = []
    observed_levels: list[str] = []
    for i, item in enumerate(risk_items):
        ipath = f"{where}.output.risk_items[{i}]"
        # ---- S3 risk_item 字段集合 ----
        allowed = set(RISK_ITEM_FIELDS)
        needed = set(risk_item_required_fields())
        keys = set(item)
        if not needed.issubset(keys) or not keys.issubset(allowed):
            result.add("S3", ipath, f"字段集合非法，实际 {sorted(keys)}，必填 {sorted(needed)}")

        clause_type = item.get("clause_type")
        if clause_type not in CLAUSE_TYPES:
            result.add("V13", f"{ipath}.clause_type", f"非法 clause_type: {clause_type!r}")
        level = item.get("risk_level")
        if level not in RISK_LEVELS:
            result.add("V13", f"{ipath}.risk_level", f"非法 risk_level: {level!r}")
        else:
            observed_levels.append(level)

        evidence = item.get("evidence", "")
        # ---- V1 evidence 必须是 text 精确子串 ----
        if not isinstance(evidence, str) or not evidence:
            result.add("V1", f"{ipath}.evidence", "evidence 为空或非字符串")
        else:
            positions = _find_all(text, evidence)
            if not positions:
                result.add("V1", f"{ipath}.evidence", f"evidence 不是合同原文子串: {evidence[:40]!r}...")
            else:
                spans.append((positions[0], positions[0] + len(evidence), evidence))
            # ---- V17 不跨条 ----
            if "\n" in evidence:
                result.add("V17", f"{ipath}.evidence", "evidence 含换行符，跨条款")
            # ---- V14 长度上限 ----
            if len(evidence) > LIMITS["evidence_max_chars"]:
                result.add("V14", f"{ipath}.evidence", f"长度 {len(evidence)} 超过 {LIMITS['evidence_max_chars']}")

        # ---- V6 clause_id 必须在原文出现 ----
        if "clause_id" in item:
            clause_id = item["clause_id"]
            if clause_id not in text:
                result.add("V6", f"{ipath}.clause_id", f"clause_id {clause_id!r} 未在原文中出现")

        for field_name, limit_key in (
            ("risk_reason", "risk_reason_max_chars"),
            ("revision_suggestion", "revision_suggestion_max_chars"),
        ):
            value = item.get(field_name, "")
            if not isinstance(value, str) or not value.strip():
                result.add("V14", f"{ipath}.{field_name}", "为空")
            elif len(value) > LIMITS[limit_key]:
                result.add("V14", f"{ipath}.{field_name}", f"长度 {len(value)} 超过 {LIMITS[limit_key]}")

    # ---- V15 risk_items 按出现位置升序 ----
    if spans:
        starts = [s[0] for s in spans]
        if starts != sorted(starts):
            result.add("V15", f"{where}.output.risk_items", "未按 evidence 在原文中的位置升序排列")

    # ---- V9 evidence 不重叠 ----
    ordered = sorted(spans, key=lambda s: s[0])
    for prev, curr in zip(ordered, ordered[1:]):
        if curr[0] < prev[1]:
            result.add("V9", f"{where}.output.risk_items", f"evidence 区间重叠: {prev[2][:20]!r} / {curr[2][:20]!r}")

    # ---- V2 overall_risk 一致性 ----
    expected_overall = derive_overall_risk(observed_levels)
    if output["overall_risk"] != expected_overall:
        result.add(
            "V2",
            f"{where}.output.overall_risk",
            f"与 risk_items 推演不一致：实际 {output['overall_risk']!r}，应为 {expected_overall!r}",
        )

    # ---- V4 弱覆盖共存（告警，用户已确认允许）----
    overlap = sorted(set(missing_clauses) & {item.get("clause_type") for item in risk_items})
    if overlap:
        result.add("V4", f"{where}.output", f"missing_clauses 与 risk_items 共享 clause_type {overlap}（弱覆盖，允许）")

    # ---- V18 核心条款不得整条缺失：缺失时必须由同类型 risk_item 证明「条款存在但要素不全」----
    risk_clause_types = {item.get("clause_type") for item in risk_items}
    for ct in CORE_CLAUSES[contract_type]:
        if ct in set(missing_clauses) and ct not in risk_clause_types:
            result.add(
                "V18",
                f"{where}.output.missing_clauses",
                f"核心条款 {ct!r} 被判整条缺失，但无同类型风险项佐证，会产出缺少定义性条款的合同",
            )

    # ---- V10 summary ----
    summary = output["summary"]
    if not isinstance(summary, str) or not summary.strip():
        result.add("V10", f"{where}.output.summary", "summary 为空")
    else:
        if len(summary) > LIMITS["summary_max_chars"]:
            result.add("V10", f"{where}.output.summary", f"长度 {len(summary)} 超过 {LIMITS['summary_max_chars']}")
        if output["overall_risk"] not in summary:
            result.add("V10", f"{where}.output.summary", "未包含 overall_risk 字面值，可能与整体判断不一致")

    # ---- V12 needs_human_review ----
    expected_review = derive_needs_human_review(output["overall_risk"], missing_clauses)
    if output["needs_human_review"] is not expected_review:
        result.add(
            "V12",
            f"{where}.output.needs_human_review",
            f"实际 {output['needs_human_review']}，按规则应为 {expected_review}",
        )

    # ---- meta 校验 ----
    if set(meta) != set(META_FIELDS):
        result.add("S1", f"{where}.meta", f"meta 字段不匹配，实际 {sorted(meta)}")
        return
    if meta["schema_version"] != SCHEMA["schema_version"]:
        result.add("V13", f"{where}.meta.schema_version", f"schema_version 应为 {SCHEMA['schema_version']}")
    if meta["split"] not in SPLITS:
        result.add("V13", f"{where}.meta.split", f"非法 split: {meta['split']!r}")
    # ---- V11 our_side ----
    choices = OUR_SIDE_CHOICES[contract_type]
    if meta["our_side"] not in choices:
        result.add("V11", f"{where}.meta.our_side", f"our_side {meta['our_side']!r} 不属于 {choices}")
    if contract_type in OUR_SIDE_LOCKED and meta["our_side"] != OUR_SIDE_LOCKED[contract_type]:
        result.add("V11", f"{where}.meta.our_side", f"{contract_type} 的 our_side 锁定为 {OUR_SIDE_LOCKED[contract_type]}")
    if meta["payer_party"] not in {"甲方", "乙方"} or meta["deliverer_party"] not in {"甲方", "乙方"}:
        result.add("V13", f"{where}.meta", "payer_party / deliverer_party 必须为 甲方 或 乙方")
    if meta["payer_party"] == meta["deliverer_party"]:
        result.add("V13", f"{where}.meta", "payer_party 与 deliverer_party 不得相同")
    # ---- V16 planted_risks ----
    if meta["planted_risks"] != len(risk_items):
        result.add("V16", f"{where}.meta.planted_risks", f"标注 {meta['planted_risks']} != 实际风险项 {len(risk_items)}")
    if not (LIMITS["clauses_min"] <= meta["n_clauses"] <= LIMITS["clauses_max"]):
        result.add("V14", f"{where}.meta.n_clauses", f"条款数 {meta['n_clauses']} 超出 {LIMITS['clauses_min']}~{LIMITS['clauses_max']}")


def validate_dataset(records: list[dict]) -> ValidationResult:
    result = ValidationResult()
    for i, record in enumerate(records):
        validate_record(record, result, f"[{i}]")

    outputs = [r["output"] for r in records if set(r) == set(DATASET_ENVELOPE_FIELDS)]
    metas = [r["meta"] for r in records if set(r) == set(DATASET_ENVELOPE_FIELDS)]
    texts = [r["input"]["text"] for r in records if set(r) == set(DATASET_ENVELOPE_FIELDS)]

    # ---- D1 合同正文不得完全重复 ----
    dup = [t for t, n in Counter(texts).items() if n > 1]
    for t in dup:
        result.add("D1", "dataset", f"存在重复合同正文（长度 {len(t)}）")

    # ---- D2 中性标题占比 ----
    total = len(metas)
    neutral = sum(1 for m in metas if m["title_style"] == "neutral")
    ratio = neutral / total if total else 0.0
    if abs(ratio - 0.30) > 0.05:
        result.add("D2", "dataset", f"中性标题占比 {ratio:.1%}，偏离 30% 目标超过 5pt")

    # ---- D4 template_family 跨 split 泄漏 ----
    family_splits: dict[str, set[str]] = defaultdict(set)
    for m in metas:
        family_splits[m["template_family"]].add(m["split"])
    leaked = {f: s for f, s in family_splits.items() if len(s) > 1}
    for family, splits in leaked.items():
        result.add("D4", "dataset", f"template_family {family} 跨 split: {sorted(splits)}")

    # ---- D5 分层冻结：train/val/test 各 split 内 contract_type 数量必须与计划一致 ----
    present_splits = {m["split"] for m in metas} & {"train", "val", "test"}
    if present_splits and len(outputs) == len(metas):
        counts = Counter((m["split"], o["contract_type"]) for o, m in zip(outputs, metas))
        for ctype, per_split in SCALE_ALLOCATION.items():
            for split in sorted(present_splits):
                expected = per_split.get(split, 0)
                actual = counts.get((split, ctype), 0)
                if actual != expected:
                    result.add("D5", "dataset", f"{split}/{ctype} 实际 {actual} 份，冻结计划 {expected} 份")

    result.stats = {
        "records": total,
        "contract_type_distribution": dict(Counter(o["contract_type"] for o in outputs)),
        "split_distribution": dict(Counter(m["split"] for m in metas)),
        "type_by_split": {
            split: dict(Counter(o["contract_type"] for o, m in zip(outputs, metas) if m["split"] == split))
            for split in sorted({m["split"] for m in metas})
        },
        "overall_risk_distribution": dict(Counter(o["overall_risk"] for o in outputs)),
        "risk_level_distribution": dict(
            Counter(item["risk_level"] for o in outputs for item in o["risk_items"])
        ),
        "risk_items_total": sum(len(o["risk_items"]) for o in outputs),
        "missing_clauses_total": sum(len(o["missing_clauses"]) for o in outputs),
        "neutral_title_ratio": round(ratio, 4),
        "our_side_distribution": dict(Counter(m["our_side"] for m in metas)),
        "mean_clauses": round(sum(m["n_clauses"] for m in metas) / total, 2) if total else 0,
        "secondary_non_empty": sum(1 for o in outputs if o["contract_type_secondary"]),
        "v4_overlap_records": sum(
            1 for o in outputs if set(o["missing_clauses"]) & {i["clause_type"] for i in o["risk_items"]}
        ),
        "needs_human_review_true": sum(1 for o in outputs if o["needs_human_review"]),
    }
    return result


def report_payload(result: ValidationResult) -> dict:
    by_rule = Counter(i.rule for i in result.issues)
    return {
        "schema_version": SCHEMA["schema_version"],
        "summary": {
            "records": result.stats.get("records", 0),
            "errors": len(result.errors),
            "warnings": len(result.warnings),
            "issues_by_rule": dict(sorted(by_rule.items())),
            "passed": result.ok(),
        },
        "stats": result.stats,
        "issues": [i.as_dict() for i in result.issues],
    }


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno} JSON 解析失败: {exc}") from exc
    return records


def print_issues(result: ValidationResult, limit: int = 40) -> None:
    for issue in result.issues[:limit]:
        print(f"[{issue.severity.upper():5}] {issue.rule:4} {issue.path} :: {issue.message}")
    if len(result.issues) > limit:
        print(f"... 其余 {len(result.issues) - limit} 条已省略，见报告文件")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="校验符合 schema v0.2 的合同审查数据集")
    parser.add_argument("--input", required=True, help="输入 JSONL")
    parser.add_argument("--report", default=None, help="输出校验报告 JSON")
    parser.add_argument("--strict-warn", action="store_true", help="WARN 也视为失败")
    args = parser.parse_args()

    path = Path(args.input)
    records = load_jsonl(path)
    result = validate_dataset(records)
    print_issues(result)
    print(
        f"\n样本 {result.stats.get('records', 0)} | 错误 {len(result.errors)} | 告警 {len(result.warnings)}"
        f" | {'PASS' if result.ok() else 'FAIL'}"
    )
    print("类型分布:", result.stats.get("contract_type_distribution"))
    print(f"中性标题占比: {result.stats.get('neutral_title_ratio')}")
    print("V4 弱覆盖样本数:", result.stats.get("v4_overlap_records"))

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report_payload(result), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("报告已写入:", report_path)

    failed = not result.ok() or (args.strict_warn and result.warnings)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
