"""全量数据集构建：300/50/50，按 contract_type 分层、模板族隔离、split 冻结。

用法：
    python3 data_prep/build_dataset.py            # 默认 seed=42

产物（data_prep/out/dataset_v1/）：
    train.jsonl / val.jsonl / test.jsonl   三个冻结 split
    manifest.json                          可复现清单（seed、族大小、各 split sha256、覆盖断言）
    validation_report.json                 全量校验结果
    distribution.json                      分布统计

冻结口径：
- 每个 template_family 固定 5 份合同，整族落入同一 split（D4）
- 各 split 内 contract_type 数量与 schema.scale_allocation 精确一致（D5）
- 生成后不再重排、不再重抽，改动必须换版本目录
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from generator import generate, write_jsonl  # noqa: E402
from taxonomy import (  # noqa: E402
    CLAUSE_TYPES,
    CONTRACT_TYPES,
    LIMITS,
    RISK_LEVELS,
    SCALE_ALLOCATION,
    SCHEMA_VERSION,
    SPLIT_FAMILY_SIZE,
)
from validator import ValidationResult, print_issues, report_payload, validate_dataset  # noqa: E402

SEED = 42
OUT_DIR = HERE / "out" / "dataset_v1"
SPLITS = ("train", "val", "test")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _distribution(records: list[dict]) -> dict:
    by_split: dict[str, dict] = {}
    for split in SPLITS:
        subset = [r for r in records if r["meta"]["split"] == split]
        outputs = [r["output"] for r in subset]
        metas = [r["meta"] for r in subset]
        clause_counts = [m["n_clauses"] for m in metas]
        by_split[split] = {
            "contracts": len(subset),
            "contract_type": dict(Counter(o["contract_type"] for o in outputs)),
            "overall_risk": dict(Counter(o["overall_risk"] for o in outputs)),
            "risk_level": dict(Counter(i["risk_level"] for o in outputs for i in o["risk_items"])),
            "risk_clause_type": dict(Counter(i["clause_type"] for o in outputs for i in o["risk_items"])),
            "missing_clause_freq": dict(Counter(ct for o in outputs for ct in o["missing_clauses"])),
            "risk_items_total": sum(len(o["risk_items"]) for o in outputs),
            "mean_risk_items": round(sum(len(o["risk_items"]) for o in outputs) / max(1, len(subset)), 3),
            "clauses_min": min(clause_counts) if clause_counts else 0,
            "clauses_max": max(clause_counts) if clause_counts else 0,
            "mean_clauses": round(sum(clause_counts) / max(1, len(subset)), 3),
            "title_style": dict(Counter(m["title_style"] for m in metas)),
            "our_side": dict(Counter(m["our_side"] for m in metas)),
            "template_families": len({m["template_family"] for m in metas}),
            "needs_human_review_true": sum(1 for o in outputs if o["needs_human_review"]),
            "secondary_non_empty": sum(1 for o in outputs if o["contract_type_secondary"]),
        }
    return by_split


def main() -> None:
    records = generate(SCALE_ALLOCATION, SEED, SPLIT_FAMILY_SIZE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for split in SPLITS:
        subset = [r for r in records if r["meta"]["split"] == split]
        path = OUT_DIR / f"{split}.jsonl"
        write_jsonl(subset, path)
        paths[split] = path

    # 全量校验（三个 split 一起看，才能验证 D4 族隔离与 D5 分层）
    result = validate_dataset(records)
    (OUT_DIR / "validation_report.json").write_text(
        json.dumps(report_payload(result), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    distribution = _distribution(records)
    (OUT_DIR / "distribution.json").write_text(
        json.dumps(distribution, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 冻结断言（任一不满足即视为数据集不可用）----
    fam_splits: dict[str, set[str]] = defaultdict(set)
    for r in records:
        fam_splits[r["meta"]["template_family"]].add(r["meta"]["split"])
    family_ok = all(len(splits) == 1 for splits in fam_splits.values())
    n_families = len(fam_splits)
    neutral = sum(1 for r in records if r["meta"]["title_style"] == "neutral") / len(records)

    checks = {
        "总份数 == 400": len(records) == sum(sum(v.values()) for v in SCALE_ALLOCATION.values()),
        "train/val/test == 300/50/50": all(
            distribution[s]["contracts"] == {"train": 300, "val": 50, "test": 50}[s] for s in SPLITS
        ),
        "分层与 scale_allocation 精确一致": all(
            distribution[s]["contract_type"] == {ct: SCALE_ALLOCATION[ct][s] for ct in CONTRACT_TYPES}
            for s in SPLITS
        ),
        "模板族不跨 split": family_ok and not any(i.rule == "D4" for i in result.issues),
        "族大小 == 5": all(
            n == SPLIT_FAMILY_SIZE
            for n in Counter(r["meta"]["template_family"] for r in records).values()
        ),
        "中性标题占比 == 30%": abs(neutral - 0.30) < 1e-9,
        "每份 1~4 个风险项": all(
            LIMITS["risk_items_min"] <= len(r["output"]["risk_items"]) <= LIMITS["risk_items_max"] for r in records
        ),
        "每份 10~20 条条款": all(
            LIMITS["clauses_min"] <= r["meta"]["n_clauses"] <= LIMITS["clauses_max"] for r in records
        ),
        "每份至少 1 项 missing_clauses": all(bool(r["output"]["missing_clauses"]) for r in records),
        "三级 risk_level 均有样本": all(v > 0 for v in distribution["train"]["risk_level"].values())
        and set(distribution["train"]["risk_level"]) == set(RISK_LEVELS),
        "10 类 clause_type 均有风险样本": set(distribution["train"]["risk_clause_type"]) == set(CLAUSE_TYPES),
        "采购 our_side 全为买方": all(
            r["meta"]["our_side"] == "买方" for r in records if r["output"]["contract_type"] == "采购"
        ),
        "销售 our_side 全为卖方": all(
            r["meta"]["our_side"] == "卖方" for r in records if r["output"]["contract_type"] == "销售"
        ),
        "存在 V4 弱覆盖样本": result.stats.get("v4_overlap_records", 0) > 0,
        "校验零错误": result.ok(),
    }

    manifest = {
        "dataset": "contracts_v1",
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "generator": "generator.py:generate(SCALE_ALLOCATION, seed, SPLIT_FAMILY_SIZE)",
        "split_family_size": SPLIT_FAMILY_SIZE,
        "allocation": SCALE_ALLOCATION,
        "records": len(records),
        "template_families": n_families,
        "files": {
            split: {
                "path": f"{split}.jsonl",
                "records": distribution[split]["contracts"],
                "sha256": _sha256(paths[split]),
            }
            for split in SPLITS
        },
        "coverage_checks": checks,
        "validation": {
            "errors": len(result.errors),
            "warnings": len(result.warnings),
            "passed": result.ok(),
        },
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 输出 ----
    print(f"== 全量数据集 v1：{len(records)} 份，{n_families} 个模板族（每族 {SPLIT_FAMILY_SIZE} 份），seed={SEED} ==\n")
    header = f"{'contract_type':<14}" + "".join(f"{s:>8}" for s in SPLITS) + f"{'合计':>8}"
    print(header)
    print("-" * 46)
    for ct in CONTRACT_TYPES:
        row = f"{ct:<14}" + "".join(f"{distribution[s]['contract_type'].get(ct, 0):>8}" for s in SPLITS)
        print(row + f"{sum(SCALE_ALLOCATION[ct].values()):>8}")
    print("-" * 46)
    print(f"{'合计':<14}" + "".join(f"{distribution[s]['contracts']:>8}" for s in SPLITS) + f"{len(records):>8}")

    print("\n-- 各 split 概况 --")
    print(f"{'split':<8}{'风险项':<9}{'均条数':<9}{'整体风险 高/中/低':<22}{'族数':<7}{'中性标题'}")
    for split in SPLITS:
        d = distribution[split]
        dist = d["overall_risk"]
        print(
            f"{split:<8}{d['risk_items_total']:<9}{d['mean_clauses']:<9}"
            f"{dist.get('高', 0)}/{dist.get('中', 0)}/{dist.get('低', 0):<16}"
            f"{d['template_families']:<7}{d['title_style'].get('neutral', 0)}"
        )

    print("\n-- 冻结断言 --")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    print("\n-- 校验结果 --")
    print_issues(result)
    print(f"\n错误 {len(result.errors)} | 告警 {len(result.warnings)} | {'PASS' if result.ok() else 'FAIL'}")
    print(f"\n产出目录: {OUT_DIR}")

    raise SystemExit(0 if (result.ok() and all(checks.values())) else 1)


if __name__ == "__main__":
    main()
