#!/usr/bin/env python3
"""Audit the raw contract dataset and the LLaMA Factory package.

The script is read-only with respect to both zip files. It writes a JSON report
and a Markdown version under reports/.
"""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import heapq
import json
import re
import ast
import unicodedata
import zipfile
import zlib
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "source" / "contract_dataset_final_v2.zip"
LF_ZIP = ROOT / "deployment" / "llamafactory_cloud_bundle_merged.zip"
REPORT_DIR = ROOT / "reports"

SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 2000, "val": 500, "test": 500}

OUTPUT_KEYS = {
    "contract_type",
    "contract_type_secondary",
    "overall_risk",
    "risk_items",
    "missing_clauses",
    "summary",
    "needs_human_review",
}
RISK_KEYS = {
    "clause_id",
    "clause_type",
    "risk_level",
    "evidence",
    "risk_reason",
    "revision_suggestion",
}
CONTRACT_TYPES = {"采购", "销售", "服务", "租赁", "劳动与劳务", "保密", "其他"}
RISK_LEVELS = {"高", "中", "低"}
CLAUSE_TYPES = {
    "付款与发票",
    "交付与验收",
    "违约责任",
    "赔偿与责任限制",
    "争议解决",
    "保密",
    "知识产权",
    "期限终止与续约",
    "不可抗力",
    "其他",
}

# Names that should never be exposed to the tuned model as part of the task or
# answer. File names from docs/ are included verbatim.
PROJECT_TERMS = {
    "法律合同审查助手",
    "项目开发书",
    "数据准备阶段",
    "生产级踩坑",
    "科研级踩坑",
    "项目总体流程图",
    "contract_dataset_final_v2",
    "contract_dataset_final",
    "contracts_train_2000.jsonl",
    "contracts_final_val.jsonl",
    "contracts_final_test.jsonl",
    "data_card.md",
    "validation_report.json",
    "build_summary.json",
    "distribution.json",
    "conversion_report.md",
    "conversion_validation.json",
    "llamafactory_cloud_bundle",
    "llamafactory_cloud",
    "llamafactory_data",
    "README-server.md",
    "prompt_utils.py",
}

# Internal workflow/version words that are not necessarily invalid in an
# individual contract, but are suspicious in generated task text.
INTERNAL_TERMS = {
    "数据卡": "数据卡",
    "立项书": "立项书",
    "报告规范": "报告规范",
    "开发文档": "开发文档",
    "计划名": "计划名",
    "内部版本": "内部版本",
    "V1数据": "V1数据",
    "V1.0": "V1.0",
    "v0.2": "v0.2",
    "final_v2": "final_v2",
    "rev4": "rev4",
    "20261224": "20261224",
    "2026-12-24": "2026-12-24",
    "contract_data_work": "contract_data_work",
    "train_shards": "train_shards",
    "/home/trae": "/home/trae",
    "schema": "schema",
    "schema_version": "schema_version",
    "placeholder": "placeholder",
    "Alpaca": "Alpaca",
    "LLaMA": "LLaMA",
    "LoRA": "LoRA",
    "Qwen": "Qwen",
}

QUALITY_PATTERNS: dict[str, re.Pattern[str]] = {
    # A bracketed redaction or template value. Ordinary brackets such as [或]
    # are intentionally excluded.
    "bracket_mask": re.compile(
        r"\[(?=[^\]\n]{0,80}\])[^\]\n]*(?:\*{2,}|\.{3,}|--\s*--|已删除|^\s*$|\s{3,})"
    ),
    "asterisk_mask": re.compile(r"\*{3,}|\u2022{3,}|\uff0a{3,}"),
    "dash_placeholder": re.compile(r"(?:--\s*){2,}|----"),
    "percent_mask": re.compile(r"[%％]{4,}"),
    "underscore_mask": re.compile(r"_{4,}"),
    "explicit_todo": re.compile(
        r"(?i)\b(?:TODO|TBD|FIXME)\b|待补充|待填写|待完善|此处省略|占位符"
    ),
}

NONCONTRACT_PHRASES = re.compile(
    r"(?:第\s*\d+\s*条\s*)?(?:合同|协议)(?:全文)?[:：]?\s*$"
)
CLAUSE_HEADER = re.compile(r"(?m)^第(\d+)条\s+")
CLAUSE_ID = re.compile(r"^第(\d+)条$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_for_duplicate(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\W_]+", "", text)


def excerpt(text: str, limit: int = 180) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def read_raw(zf: zipfile.ZipFile) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    prefix = "contract_dataset_final_v2/"
    datasets: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        payload = zf.read(prefix + f"contracts_{split}.jsonl").decode("utf-8")
        datasets[split] = [json.loads(line) for line in payload.splitlines() if line.strip()]
    metadata = {}
    for name in ("manifest.json", "validation_report.json", "data_card.md", "distribution.json"):
        raw = zf.read(prefix + name)
        metadata[name] = raw.decode("utf-8") if name.endswith((".md", ".json")) else raw
    return datasets, metadata


def read_lf(zf: zipfile.ZipFile) -> tuple[dict[str, list[dict[str, Any]]], str]:
    datasets: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        payload = zf.read(f"llamafactory_data/contract_{split}.jsonl").decode("utf-8")
        datasets[split] = [json.loads(line) for line in payload.splitlines() if line.strip()]
    prompt_source = zf.read("llamafactory_cloud/prompt_utils.py").decode("utf-8")
    return datasets, prompt_source


def get_instruction(prompt_source: str) -> str:
    match = re.search(r"INSTRUCTION\s*=\s*\((.*?)\n\)", prompt_source, re.S)
    if not match:
        raise RuntimeError("Cannot locate INSTRUCTION in prompt_utils.py")
    return ast.literal_eval("(" + match.group(1) + ")")


def term_hits(text: str, terms: Iterable[str]) -> list[str]:
    return [term for term in terms if term and term in text]


def add_sample(bucket: dict[str, Any], key: str, split: str, contract_id: str, text: str) -> None:
    entry = bucket.setdefault(key, {"count": 0, "samples": []})
    entry["count"] += 1
    if len(entry["samples"]) < 8:
        entry["samples"].append(
            {"split": split, "contract_id": contract_id, "excerpt": excerpt(text)}
        )


def audit() -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "inputs": {
            str(RAW_ZIP.relative_to(ROOT)): {
                "bytes": RAW_ZIP.stat().st_size,
                "sha256": sha256_bytes(RAW_ZIP.read_bytes()),
            },
            str(LF_ZIP.relative_to(ROOT)): {
                "bytes": LF_ZIP.stat().st_size,
                "sha256": sha256_bytes(LF_ZIP.read_bytes()),
            },
        },
        "counts": {},
        "structural": collections.Counter(),
        "output_consistency": collections.Counter(),
        "content_flags": {},
        "duplicates": {},
        "project_terms": {},
        "internal_terms": {},
        "cross_package": collections.Counter(),
        "quality_suspects": [],
        "duplicate_leaks": {},
        "near_duplicate_inputs": {},
        "review_flag": {},
        "samples": {},
    }
    structural: collections.Counter[str] = report["structural"]
    consistency: collections.Counter[str] = report["output_consistency"]
    content_flags: dict[str, dict[str, Any]] = report["content_flags"]
    project_terms: dict[str, dict[str, Any]] = report["project_terms"]
    internal_terms: dict[str, dict[str, Any]] = report["internal_terms"]
    samples: dict[str, Any] = report["samples"]

    with zipfile.ZipFile(RAW_ZIP) as raw_zf, zipfile.ZipFile(LF_ZIP) as lf_zf:
        raw, raw_metadata = read_raw(raw_zf)
        lf, prompt_source = read_lf(lf_zf)
        instruction = get_instruction(prompt_source)
        report["instruction"] = {
            "sha256": sha256_bytes(instruction.encode("utf-8")),
            "chars": len(instruction),
            "project_term_hits": term_hits(instruction, PROJECT_TERMS),
            "internal_term_hits": {k: v for k, v in INTERNAL_TERMS.items() if k in instruction},
        }
        report["counts"] = {
            "raw": {split: len(rows) for split, rows in raw.items()},
            "llamafactory": {split: len(rows) for split, rows in lf.items()},
            "expected": EXPECTED_COUNTS,
        }

        raw_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
        lf_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
        text_occurrences: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
        raw_id_occurrences: dict[str, list[str]] = collections.defaultdict(list)
        output_occurrences: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
        reason_occurrences: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
        suggestion_occurrences: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)

        for split in SPLITS:
            for position, row in enumerate(raw[split], start=1):
                cid = row.get("contract_id", f"<missing:{split}:{position}>")
                raw_id_occurrences[cid].append(split)
                raw_by_id[cid] = (split, row)
                try:
                    text = row["input"]["text"]
                    output = row["output"]
                    meta = row["meta"]
                except (KeyError, TypeError):
                    structural["raw_missing_required_object"] += 1
                    continue
                if not isinstance(text, str) or not text.strip():
                    structural["raw_empty_input"] += 1
                    continue
                if not isinstance(output, dict):
                    structural["raw_output_not_object"] += 1
                    continue
                if not isinstance(meta, dict):
                    structural["raw_meta_not_object"] += 1
                if not row.get("contract_id"):
                    structural["raw_missing_contract_id"] += 1

                text_occurrences[normalize_for_duplicate(text)].append((split, cid))
                output_occurrences[json.dumps(output, ensure_ascii=False, sort_keys=True)].append(
                    (split, cid)
                )
                flags = quality_flags(text)
                if flags:
                    report["quality_suspects"].append(
                        {
                            "split": split,
                            "contract_id": cid,
                            "source": meta.get("source") if isinstance(meta, dict) else None,
                            "flags": flags,
                            "excerpt": quality_excerpt(text),
                        }
                    )
                if isinstance(output.get("overall_risk"), str) and isinstance(
                    output.get("needs_human_review"), bool
                ):
                    review_key = (
                        f"{output['overall_risk']}|needs_review="
                        f"{str(output['needs_human_review']).lower()}"
                    )
                    report["review_flag"][review_key] = report["review_flag"].get(review_key, 0) + 1
                validate_output(
                    output,
                    text,
                    split,
                    cid,
                    structural,
                    consistency,
                    samples,
                    reason_occurrences,
                    suggestion_occurrences,
                )
                scan_text_fields(
                    text,
                    output,
                    split,
                    cid,
                    content_flags,
                    project_terms,
                    internal_terms,
                    samples,
                )

            for position, row in enumerate(lf[split], start=1):
                cid = row.get("contract_id", f"<missing:{split}:{position}>")
                lf_by_id[cid] = (split, row)
                required = {"instruction", "input", "output", "contract_id"}
                if set(row) != required:
                    structural["lfunexpected_or_missing_keys"] += 1
                if row.get("instruction") != instruction:
                    structural["instruction_mismatch_prompt_utils"] += 1
                if not isinstance(row.get("input"), str) or not row["input"].strip():
                    structural["lf_empty_input"] += 1
                    continue
                try:
                    parsed_output = json.loads(row["output"])
                except (TypeError, json.JSONDecodeError):
                    structural["lf_output_invalid_json_string"] += 1
                    continue
                if not isinstance(parsed_output, dict):
                    structural["lf_output_not_object"] += 1
                    continue
                validate_output(
                    parsed_output,
                    row["input"],
                    split,
                    cid,
                    structural,
                    consistency,
                    samples,
                    collections.defaultdict(list),
                    collections.defaultdict(list),
                    prefix="lf_",
                )
                scan_text_fields(
                    row["input"],
                    parsed_output,
                    split,
                    cid,
                    content_flags,
                    project_terms,
                    internal_terms,
                    samples,
                    instruction=row.get("instruction", ""),
                    prefix="lf_",
                )

                source = raw_by_id.get(cid)
                if source is None:
                    report["cross_package"]["lf_id_missing_in_raw"] += 1
                else:
                    raw_split, raw_row = source
                    if raw_split != split:
                        report["cross_package"]["split_mismatch"] += 1
                    try:
                        if raw_row["input"]["text"] != row["input"]:
                            report["cross_package"]["input_mismatch"] += 1
                        if raw_row["output"] != parsed_output:
                            report["cross_package"]["output_mismatch"] += 1
                    except (KeyError, TypeError):
                        report["cross_package"]["raw_object_unusable"] += 1

        raw_missing = len(raw_by_id.keys() - lf_by_id.keys())
        lf_missing = len(lf_by_id.keys() - raw_by_id.keys())
        if raw_missing:
            report["cross_package"]["raw_ids_missing_in_lf"] = raw_missing
        if lf_missing:
            report["cross_package"]["lf_ids_missing_in_raw"] = lf_missing
        report["duplicates"] = duplicate_summary(
            raw_id_occurrences,
            text_occurrences,
            output_occurrences,
            reason_occurrences,
            suggestion_occurrences,
        )
        report["duplicate_leaks"] = exact_output_leaks(output_occurrences)
        report["near_duplicate_inputs"] = near_duplicate_cross_split(raw)

    report["structural"] = dict(report["structural"])
    report["output_consistency"] = dict(report["output_consistency"])
    report["cross_package"] = dict(report["cross_package"])
    report["passed_core_integrity"] = not report["structural"] and not report["cross_package"]
    report["counts_match"] = all(
        report["counts"][kind][split] == EXPECTED_COUNTS[split]
        for kind in ("raw", "llamafactory")
        for split in SPLITS
    )
    return report


def validate_output(
    output: dict[str, Any],
    text: str,
    split: str,
    cid: str,
    structural: collections.Counter,
    consistency: collections.Counter,
    samples: dict[str, Any],
    reason_occurrences: dict[str, list[tuple[str, str]]],
    suggestion_occurrences: dict[str, list[tuple[str, str]]],
    prefix: str = "raw_",
) -> None:
    if set(output) != OUTPUT_KEYS:
        structural[prefix + "output_keys_not_exact"] += 1
        add_sample(samples, prefix + "output_keys_not_exact", split, cid, repr(output.keys()))

    ctype = output.get("contract_type")
    secondary = output.get("contract_type_secondary")
    overall = output.get("overall_risk")
    risks = output.get("risk_items")
    missing = output.get("missing_clauses")
    summary = output.get("summary")
    needs_review = output.get("needs_human_review")

    if ctype not in CONTRACT_TYPES:
        structural[prefix + "contract_type_invalid"] += 1
    if not isinstance(secondary, list) or any(x not in CONTRACT_TYPES for x in secondary):
        structural[prefix + "secondary_invalid"] += 1
    elif len(secondary) != len(set(secondary)) or ctype in secondary:
        structural[prefix + "secondary_duplicate_or_primary"] += 1
    if overall not in RISK_LEVELS:
        structural[prefix + "overall_risk_invalid"] += 1
    if not isinstance(risks, list):
        structural[prefix + "risk_items_not_list"] += 1
        risks = []
    if not isinstance(missing, list) or any(x not in CLAUSE_TYPES for x in missing):
        structural[prefix + "missing_clauses_invalid"] += 1
    elif len(missing) != len(set(missing)):
        structural[prefix + "missing_clauses_duplicate"] += 1
    if not isinstance(summary, str) or not summary.strip():
        structural[prefix + "summary_empty_or_invalid"] += 1
    if not isinstance(needs_review, bool):
        structural[prefix + "needs_human_review_not_bool"] += 1

    expected_overall = None
    high_count = 0
    clauses = parse_clauses(text)
    seen_risk_evidence: set[str] = set()
    for risk in risks:
        if not isinstance(risk, dict) or set(risk) != RISK_KEYS:
            structural[prefix + "risk_item_schema_invalid"] += 1
            continue
        clause_id = risk["clause_id"]
        clause_type = risk["clause_type"]
        level = risk["risk_level"]
        evidence = risk["evidence"]
        reason = risk["risk_reason"]
        suggestion = risk["revision_suggestion"]
        if not isinstance(clause_id, str):
            structural[prefix + "clause_id_not_string"] += 1
        if clause_type not in CLAUSE_TYPES:
            structural[prefix + "clause_type_invalid"] += 1
        if level not in RISK_LEVELS:
            structural[prefix + "risk_level_invalid"] += 1
            continue
        high_count += level == "高"
        if expected_overall is None:
            expected_overall = level
        elif RISK_ORDER[level] > RISK_ORDER[expected_overall]:
            expected_overall = level
        if not all(isinstance(x, str) and x.strip() for x in (evidence, reason, suggestion)):
            structural[prefix + "risk_text_empty_or_invalid"] += 1
            continue
        if evidence not in text:
            structural[prefix + "evidence_not_exact_substring"] += 1
            add_sample(samples, prefix + "evidence_not_exact_substring", split, cid, evidence)
        else:
            match = CLAUSE_ID.fullmatch(clause_id)
            if match:
                number = int(match.group(1))
                clause_text = clauses.get(number)
                if clause_text is None:
                    structural[prefix + "clause_id_missing_in_contract"] += 1
                    add_sample(samples, prefix + "clause_id_missing_in_contract", split, cid, clause_id + " | " + evidence)
                elif evidence not in clause_text:
                    structural[prefix + "evidence_outside_claimed_clause"] += 1
                    add_sample(samples, prefix + "evidence_outside_claimed_clause", split, cid, clause_id + " | " + evidence)
        if evidence in seen_risk_evidence:
            consistency[prefix + "duplicate_evidence_within_sample"] += 1
        seen_risk_evidence.add(evidence)
        reason_occurrences[reason].append((split, cid))
        suggestion_occurrences[suggestion].append((split, cid))

    if risks and expected_overall and overall in RISK_LEVELS and overall != expected_overall:
        consistency[prefix + "overall_differs_from_max_item_risk"] += 1
        add_sample(samples, prefix + "overall_differs_from_max_item_risk", split, cid, f"{overall=} {expected_overall=}")
    if isinstance(summary, str):
        if len(summary) > 100:
            consistency[prefix + "summary_over_100_chars"] += 1
            add_sample(samples, prefix + "summary_over_100_chars", split, cid, f"len={len(summary)} | {summary}")
        count_match = re.search(r"共识别(\d+)项风险", summary)
        if count_match and int(count_match.group(1)) != len(risks):
            consistency[prefix + "summary_risk_count_mismatch"] += 1
            add_sample(samples, prefix + "summary_risk_count_mismatch", split, cid, f"{summary} | actual={len(risks)}")
        high_match = re.search(r"高风险(\d+)项", summary)
        if high_match and int(high_match.group(1)) != high_count:
            consistency[prefix + "summary_high_count_mismatch"] += 1
            add_sample(samples, prefix + "summary_high_count_mismatch", split, cid, f"{summary} | actual_high={high_count}")


RISK_ORDER = {"低": 1, "中": 2, "高": 3}


def parse_clauses(text: str) -> dict[int, str]:
    matches = list(CLAUSE_HEADER.finditer(text))
    clauses: dict[int, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        clauses[int(match.group(1))] = text[match.start():end].strip()
    return clauses


def scan_text_fields(
    text: str,
    output: dict[str, Any],
    split: str,
    cid: str,
    content_flags: dict[str, dict[str, Any]],
    project_terms: dict[str, dict[str, Any]],
    internal_terms: dict[str, dict[str, Any]],
    samples: dict[str, Any],
    instruction: str = "",
    prefix: str = "raw_",
) -> None:
    answer_strings: list[str] = []
    for risk in output.get("risk_items", []) if isinstance(output.get("risk_items"), list) else []:
        if isinstance(risk, dict):
            answer_strings.extend(
                str(risk.get(key, "")) for key in ("evidence", "risk_reason", "revision_suggestion")
            )
    answer_strings.extend(
        [
            str(output.get("summary", "")),
            *[str(x) for x in output.get("missing_clauses", []) if isinstance(output.get("missing_clauses"), list)],
        ]
    )
    full_answer = "\n".join(answer_strings)

    if "\ufffd" in text or "\ufffd" in full_answer:
        key = prefix + "replacement_character"
        entry = content_flags.setdefault(key, {"count": 0, "samples": []})
        entry["count"] += 1
        if len(entry["samples"]) < 8:
            entry["samples"].append({"split": split, "contract_id": cid, "excerpt": excerpt(text)})
    if any(unicodedata.category(ch) == "Cc" and ch not in "\n\r\t" for ch in text + full_answer):
        content_flags.setdefault(prefix + "control_character", {"count": 0, "samples": []})["count"] += 1

    for term in term_hits(instruction + "\n" + text + "\n" + full_answer, PROJECT_TERMS):
        entry = project_terms.setdefault(prefix + term, {"count": 0, "samples": []})
        entry["count"] += 1
        if len(entry["samples"]) < 8:
            entry["samples"].append({"split": split, "contract_id": cid, "excerpt": excerpt(text)})
    for term, label in INTERNAL_TERMS.items():
        if term in instruction + "\n" + text + "\n" + full_answer:
            entry = internal_terms.setdefault(prefix + label, {"count": 0, "samples": []})
            entry["count"] += 1
            if len(entry["samples"]) < 8:
                entry["samples"].append({"split": split, "contract_id": cid, "excerpt": excerpt(text)})


def quality_flags(text: str) -> list[str]:
    return [name for name, pattern in QUALITY_PATTERNS.items() if pattern.search(text)]


def quality_excerpt(text: str) -> str:
    for pattern in QUALITY_PATTERNS.values():
        match = pattern.search(text)
        if match:
            left = max(0, match.start() - 45)
            right = min(len(text), match.end() + 45)
            return excerpt(text[left:right])
    return excerpt(text)


def duplicate_summary(
    ids: dict[str, list[str]],
    texts: dict[str, list[tuple[str, str]]],
    outputs: dict[str, list[tuple[str, str]]],
    reasons: dict[str, list[tuple[str, str]]],
    suggestions: dict[str, list[tuple[str, str]]],
) -> dict[str, Any]:
    def group_stats(groups: dict[str, list[Any]], separator: str = ",") -> dict[str, Any]:
        dup = {key: vals for key, vals in groups.items() if len(vals) > 1}
        cross = {
            key: vals
            for key, vals in dup.items()
            if len({v[0] for v in vals if isinstance(v, tuple)}) > 1
        }
        samples = []
        for _, vals in list(dup.items())[:10]:
            samples.append(vals[:6])
        return {
            "groups_with_duplicates": len(dup),
            "unique_values": len(groups),
            "duplicate_occurrences": sum(len(v) - 1 for v in dup.values()),
            "cross_split_groups": len(cross),
            "samples": samples,
        }

    reason_stats = group_stats(reasons)
    suggestion_stats = group_stats(suggestions)
    return {
        "contract_id": {
            "unique": len(ids),
            "repeated_values": sum(1 for v in ids.values() if len(v) > 1),
        },
        "normalized_contract_text": group_stats(texts),
        "serialized_output": group_stats(outputs),
        "risk_reason": reason_stats,
        "revision_suggestion": suggestion_stats,
    }


def exact_output_leaks(groups: dict[str, list[tuple[str, str]]]) -> dict[str, Any]:
    duplicate_groups = [values for values in groups.values() if len(values) > 1]
    train_overlap_val: list[str] = []
    train_overlap_test: list[str] = []
    val_overlap_test: list[str] = []
    for values in duplicate_groups:
        by_split: dict[str, list[str]] = collections.defaultdict(list)
        for split, cid in values:
            by_split[split].append(cid)
        if by_split["train"] and by_split["val"]:
            train_overlap_val.extend(by_split["train"])
        if by_split["train"] and by_split["test"]:
            train_overlap_test.extend(by_split["train"])
        if by_split["val"] and by_split["test"]:
            val_overlap_test.extend(by_split["val"])
    train_eval = set(train_overlap_val) | set(train_overlap_test)
    return {
        "duplicate_groups": len(duplicate_groups),
        "duplicate_excess": sum(len(values) - 1 for values in duplicate_groups),
        "records_in_duplicate_groups": sum(len(values) for values in duplicate_groups),
        "train_records_overlapping_val": len(set(train_overlap_val)),
        "train_records_overlapping_test": len(set(train_overlap_test)),
        "train_records_overlapping_eval": len(train_eval),
        "val_records_overlapping_test": len(set(val_overlap_test)),
        "train_overlap_eval_ids": sorted(train_eval),
    }


def near_duplicate_cross_split(raw: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Find cross-split contracts with 5-gram Jaccard >= 0.45.

    A bottom-96 signature and 12 LSH bands produce candidates. Every reported
    pair is then checked against the full 5-gram set.
    """
    rows: list[tuple[str, str, str]] = []
    for split in SPLITS:
        for row in raw[split]:
            cid = str(row.get("contract_id", ""))
            text = row.get("input", {}).get("text", "")
            rows.append((split, cid, text))

    full: list[set[int]] = []
    signatures: list[list[int]] = []
    for _, _, text in rows:
        normalized = "".join(
            ch.lower() for ch in unicodedata.normalize("NFKC", text) if ch.isalnum()
        )
        shingles = {
            zlib.crc32(normalized[i : i + 5].encode("utf-8"))
            for i in range(max(0, len(normalized) - 4))
        }
        full.append(shingles)
        signatures.append(sorted(heapq.nsmallest(96, shingles)))

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = collections.defaultdict(list)
    for index, signature in enumerate(signatures):
        for band in range(12):
            buckets[(band, tuple(signature[band * 8 : (band + 1) * 8]))].append(index)
    candidates: set[tuple[int, int]] = set()
    for indices in buckets.values():
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                x, y = indices[a], indices[b]
                if rows[x][0] != rows[y][0]:
                    candidates.add((min(x, y), max(x, y)))

    pairs = []
    for x, y in candidates:
        intersection = len(full[x] & full[y])
        union = len(full[x] | full[y])
        score = intersection / union if union else 0.0
        if score >= 0.45:
            pairs.append(
                {
                    "jaccard_5gram": round(score, 4),
                    "left": {"split": rows[x][0], "contract_id": rows[x][1]},
                    "right": {"split": rows[y][0], "contract_id": rows[y][1]},
                }
            )
    pairs.sort(key=lambda x: x["jaccard_5gram"], reverse=True)
    return {
        "method": "Unicode NFKC + alphanumeric 5-gram Jaccard; full verification after bottom-96 LSH",
        "pairs_over_0_45": len(pairs),
        "pairs_over_0_50": sum(x["jaccard_5gram"] >= 0.50 for x in pairs),
        "pairs": pairs,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines: list[str] = []
    lines.append("# 项目数据扫描报告")
    lines.append("")
    lines.append(f"- 生成时间：{report['generated_at']}")
    lines.append(f"- 核心结构与跨包一致性：{'PASS' if report['passed_core_integrity'] else 'FAIL'}")
    lines.append(f"- 数量校验：{'PASS' if report['counts_match'] else 'FAIL'}")
    lines.append("")
    lines.append("## 数量")
    lines.append("")
    lines.append("| split | 原始包 | LLaMA Factory 包 | 期望 |")
    lines.append("| --- | ---: | ---: | ---: |")
    for split in SPLITS:
        lines.append(
            f"| {split} | {report['counts']['raw'][split]} | "
            f"{report['counts']['llamafactory'][split]} | {EXPECTED_COUNTS[split]} |"
        )
    lines.append("")
    lines.append("## 核心结构问题")
    lines.append("")
    if report["structural"]:
        for key, value in sorted(report["structural"].items()):
            lines.append(f"- `{key}`：{value}")
    else:
        lines.append("未发现 JSON、字段、枚举、证据引用或跨包对照问题。")
    lines.append("")
    lines.append("## 输出内部一致性")
    lines.append("")
    if report["output_consistency"]:
        for key, value in sorted(report["output_consistency"].items()):
            lines.append(f"- `{key}`：{value}")
    else:
        lines.append("未发现总风险、摘要计数等可由结构规则验证的一致性问题。")
    lines.append("")
    lines.append("## 内容质量标记")
    lines.append("")
    if report["quality_suspects"]:
        flag_counts = collections.Counter(
            flag for row in report["quality_suspects"] for flag in row["flags"]
        )
        lines.append(f"有 {len(report['quality_suspects'])} 条合同正文含明确脱敏、空白填空或模板痕迹。")
        lines.append("")
        for flag, count in sorted(flag_counts.items()):
            lines.append(f"- `{flag}`：{count} 条")
        lines.append("")
        for row in report["quality_suspects"][:8]:
            lines.append(f"- {row['contract_id']}（{row['split']}）：{row['excerpt']}")
    else:
        lines.append("未发现明确脱敏、空白填空或模板痕迹。")
    if report["content_flags"]:
        lines.append("")
        for key, data in sorted(report["content_flags"].items()):
            lines.append(f"- `{key}`：{data['count']} 次")
            for sample in data["samples"][:3]:
                lines.append(f"  - {sample['contract_id']}：{sample['excerpt']}")
    lines.append("")
    lines.append("## 项目文档名与内部开发词")
    lines.append("")
    if report["project_terms"]:
        for key, data in sorted(report["project_terms"].items()):
            lines.append(f"- `{key}`：{data['count']}")
    else:
        lines.append("两个数据包的 instruction、合同正文和审查结果均未命中项目文档名或数据文件名。")
    if report["internal_terms"]:
        lines.append("")
        lines.append("内部流程词或技术词命中（需结合上下文确认）：")
        lines.append("")
        for key, data in sorted(report["internal_terms"].items()):
            lines.append(f"- `{key}`：{data['count']}")
    lines.append("")
    lines.append("## 重复情况")
    lines.append("")
    duplicates = report["duplicates"]
    for key in ("normalized_contract_text", "serialized_output", "risk_reason", "revision_suggestion"):
        data = duplicates[key]
        lines.append(
            f"- `{key}`：重复值组 {data['groups_with_duplicates']}，"
            f"多余出现 {data['duplicate_occurrences']}，跨 split 重复组 {data['cross_split_groups']}"
        )
    leaks = report["duplicate_leaks"]
    lines.append("")
    lines.append(
        f"- 完整审查结果与验证集/测试集完全相同的训练记录：{leaks['train_records_overlapping_eval']} 条"
        f"（验证集方向 {leaks['train_records_overlapping_val']}，测试集方向 {leaks['train_records_overlapping_test']}）"
    )
    lines.append(f"- 验证集与测试集完整审查结果完全相同的验证记录：{leaks['val_records_overlapping_test']} 条")
    near = report["near_duplicate_inputs"]
    lines.append(
        f"- 合同全文 5-gram Jaccard ≥ 0.50 的跨 split 样本对：{near['pairs_over_0_50']} 对"
        f"（≥ 0.45：{near['pairs_over_0_45']} 对）"
    )
    for pair in near["pairs"][:8]:
        left, right = pair["left"], pair["right"]
        lines.append(
            f"  - {pair['jaccard_5gram']:.3f}：{left['split']}/{left['contract_id']} ↔ "
            f"{right['split']}/{right['contract_id']}"
        )
    lines.append("")
    lines.append("## 判断口径")
    lines.append("")
    lines.append(
        "结构、字段、枚举、证据、跨包对照属于硬错误。占位符、乱码、精确重复和内部词命中"
        "需要按上下文处理；其中极高频的相同风险原因或修改建议说明输出模板化程度高，不能仅凭这一项判定整条样本无效。"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_quarantine(report: dict[str, Any], path: Path) -> int:
    """Write a review list without modifying either source package."""
    priority = {"train": 0, "val": 1, "test": 2}
    issues: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    metadata: dict[str, dict[str, Any]] = {}

    for row in report["quality_suspects"]:
        cid = row["contract_id"]
        metadata[cid] = {"split": row["split"], "source": row.get("source")}
        issues[cid].append(
            {
                "type": "contract_text_mask_or_placeholder",
                "flags": row["flags"],
                "excerpt": row["excerpt"],
                "action": "quarantine_review",
            }
        )

    output_groups: dict[str, list[tuple[str, str, int]]] = collections.defaultdict(list)
    with zipfile.ZipFile(RAW_ZIP) as zf:
        raw, _ = read_raw(zf)
    for split in SPLITS:
        for position, row in enumerate(raw[split], start=1):
            cid = row["contract_id"]
            metadata[cid] = {"split": split, "source": row.get("meta", {}).get("source")}
            key = json.dumps(row["output"], ensure_ascii=False, sort_keys=True)
            output_groups[key].append((split, cid, position))
    for values in output_groups.values():
        if len(values) < 2:
            continue
        ordered = sorted(values, key=lambda x: (-priority[x[0]], x[2]))
        canonical = ordered[0]
        splits = sorted({x[0] for x in values})
        has_eval = any(s in {"val", "test"} for s in splits)
        for split, cid, _ in ordered[1:]:
            issues[cid].append(
                {
                    "type": "exact_output_duplicate",
                    "canonical_contract_id": canonical[1],
                    "canonical_split": canonical[0],
                    "splits_in_group": splits,
                    "action": "exclude_duplicate" if has_eval else "exclude_train_duplicate",
                }
            )

    # A train record whose target appears anywhere in eval must not remain in
    # train, even if a different eval record became the dedupe canonical.
    eval_outputs = {
        json.dumps(row["output"], ensure_ascii=False, sort_keys=True)
        for split in ("val", "test")
        for row in raw[split]
    }
    for row in raw["train"]:
        key = json.dumps(row["output"], ensure_ascii=False, sort_keys=True)
        if key in eval_outputs:
            issues[row["contract_id"]].append(
                {"type": "train_output_exactly_matches_eval", "action": "exclude_from_train"}
            )

    for pair in report["near_duplicate_inputs"]["pairs"]:
        if pair["jaccard_5gram"] < 0.50:
            continue
        left, right = pair["left"], pair["right"]
        if priority[left["split"]] < priority[right["split"]]:
            excluded, kept = left, right
        else:
            excluded, kept = right, left
        issues[excluded["contract_id"]].append(
            {
                "type": "cross_split_near_duplicate_input",
                "jaccard_5gram": pair["jaccard_5gram"],
                "kept_contract_id": kept["contract_id"],
                "kept_split": kept["split"],
                "action": "exclude_lower_priority_copy",
            }
        )

    # Only records with an explicit action are written. Use stable ordering by
    # split priority and contract id for easy diffing.
    rows = []
    for cid in sorted(issues, key=lambda x: (-priority[metadata[x]["split"]], x)):
        rows.append(
            {
                "contract_id": cid,
                "split": metadata[cid]["split"],
                "source": metadata[cid].get("source"),
                "issues": issues[cid],
            }
        )
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return len(rows)


def main() -> None:
    report = audit()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "data_audit_report.json"
    md_path = REPORT_DIR / "data_audit_report.md"
    quarantine_path = REPORT_DIR / "quarantine_candidates.jsonl"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, md_path)
    quarantine_count = write_quarantine(report, quarantine_path)
    print(json.dumps({
        "passed_core_integrity": report["passed_core_integrity"],
        "counts_match": report["counts_match"],
        "structural": report["structural"],
        "output_consistency": report["output_consistency"],
        "quality_suspects": len(report["quality_suspects"]),
        "project_terms": {k: v["count"] for k, v in report["project_terms"].items()},
        "internal_terms": {k: v["count"] for k, v in report["internal_terms"].items()},
        "duplicates": report["duplicates"],
        "duplicate_leaks": {k: v for k, v in report["duplicate_leaks"].items() if k != "train_overlap_eval_ids"},
        "near_duplicate_inputs": {k: v for k, v in report["near_duplicate_inputs"].items() if k != "pairs"},
        "quarantine_candidates": quarantine_count,
        "report": str(md_path),
        "quarantine": str(quarantine_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
