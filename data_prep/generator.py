"""合成合同生成器（按冻结 schema v0.2 构造合同级审查样本）。

生成单位是「模板族（template_family）」而不是单份合同：
- 一个族共用同一副条款骨架（相同的 clause_type 序列 + 相同的 normal 条款范本）
- 族内成员只在风险植入、缺失条款、标题风格、我方立场上不同
- 族的 split 归属唯一，因此「同族样本不跨 split」由生成期直接保证（D4）

单份合同的构造流程：
1. 骨架包含该 contract_type 的全部必备条款，再补 filler 条款至 14~20 条
   （预留 1~2 个必备条款被整条移除的空间，保证成稿后仍落在 10~20 条）
2. 族内成员随机整条移除 1~2 项必备条款 -> 整条缺失型 missing_clauses
   core_clauses（定义性条款）不参与移除，避免出现「没有保密条款的保密协议」
3. 植入 1~4 个风险项；部分样本改用 weak 模板制造「弱覆盖」，即条款存在但缺必备要素，
   使 missing_clauses 与 risk_items 同一 clause_type 合法共存（V4 告警路径）
4. 确定性派生 overall_risk / needs_human_review / summary
5. 组装正文，evidence 取风险句原文，且必须是最终 text 的精确子串

数据集信封：{contract_id, input, output, meta}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import clause_library as lib
from taxonomy import (
    CORE_CLAUSES,
    FILLER_CLAUSE_TYPES,
    LIMITS,
    NEUTRAL_TITLES,
    OUR_SIDE_CHOICES,
    REQUIRED_CLAUSES,
    SCALE_ALLOCATION,
    SCHEMA_VERSION,
    SECONDARY_CANDIDATES,
    TYPED_TITLE,
    compose_summary,
    derive_needs_human_review,
    derive_overall_risk,
    derive_role_binding,
    sort_missing,
)

# 骨架条数下限：14 = clauses_min(10) + 最多可移除 4 条（2 个必备类型 × 2 次出现）
_SKELETON_FLOOR = 14

# 中性标题 30%：全局下标 % 10 ∈ {2,5,9}
_NEUTRAL_PATTERN = (2, 5, 9)
# 弱覆盖样本约 16.7%：全局下标 % 6 == 4
_WEAK_MOD = (6, 4)
# 次要类型约 11.1%：全局下标 % 9 == 2
_SECONDARY_MOD = (9, 2)

_COMPANY_POOL = [
    "华东智造科技有限公司",
    "锦程供应链管理有限公司",
    "云启信息技术有限公司",
    "安泰实业集团有限公司",
    "宏远物流有限公司",
    "恒信数据服务有限公司",
    "瑞和医疗器械有限公司",
    "长风建筑设计有限公司",
]


def _pick_template(
    clause_type: str,
    kind: str,
    rng: random.Random,
    used_ids: set[str],
    contract_type: str,
    duplicate: bool = False,
) -> dict:
    if kind == "normal":
        # 同一 clause_type 的第二个条款只能取「叠加」模板，避免两条约定互相矛盾
        pool = lib.ADDITIVE_BY_TYPE if duplicate else lib.NORMAL_BASE_BY_TYPE
        candidates = pool.get(clause_type) or lib.NORMAL_BY_TYPE[clause_type]
    else:
        pool = {"risk": lib.RISK_BY_TYPE, "weak": lib.WEAK_BY_TYPE}[kind]
        candidates = pool[clause_type]

    # 类型专用模板优先，无专用模板时回退到通用模板
    specific = [t for t in candidates if contract_type in t.get("applies_to", [])]
    if specific:
        candidates = specific
    else:
        candidates = [t for t in candidates if "applies_to" not in t] or candidates

    fresh = [t for t in candidates if t["id"] not in used_ids]
    return rng.choice(fresh or candidates)


def plan_skeleton(contract_type: str, fam_rng: random.Random) -> list[dict]:
    """为一个模板族生成共用条款骨架（含全部必备条款，不含任何风险）。"""
    required = REQUIRED_CLAUSES[contract_type]
    fillers = FILLER_CLAUSE_TYPES[contract_type]
    pool = required + fillers
    ceiling = min(LIMITS["clauses_max"], 2 * len(pool))
    floor = min(_SKELETON_FLOOR, ceiling)

    type_seq: list[str] = list(required)
    counts = {ct: 1 for ct in required}
    target = fam_rng.randint(floor, ceiling)
    while len(type_seq) < target:
        candidates = [ct for ct in pool if counts.get(ct, 0) < 2]
        if not candidates:
            break
        chosen = fam_rng.choice(candidates)
        type_seq.append(chosen)
        counts[chosen] = counts.get(chosen, 0) + 1
    fam_rng.shuffle(type_seq)

    used_ids: set[str] = set()
    seen: set[str] = set()
    skeleton: list[dict] = []
    for ct in type_seq:
        tpl = _pick_template(ct, "normal", fam_rng, used_ids, contract_type, duplicate=ct in seen)
        used_ids.add(tpl["id"])
        seen.add(ct)
        skeleton.append({"clause_type": ct, "tpl": tpl})
    return skeleton


def build_member(
    skeleton: list[dict],
    contract_type: str,
    member_rng: random.Random,
    *,
    idx: int,
    seed: int,
    split: str,
    family_id: str,
) -> dict:
    """在族骨架上产出一份合同的完整样本。"""
    our_side = member_rng.choice(OUR_SIDE_CHOICES[contract_type])
    payer, deliverer = derive_role_binding(contract_type, our_side)

    # 1) 整条缺失：只允许移除非核心的必备条款，且最多 2 项
    droppable = [ct for ct in REQUIRED_CLAUSES[contract_type] if ct not in set(CORE_CLAUSES[contract_type])]
    drop_n = member_rng.randint(1, max(1, min(2, len(droppable))))
    dropped = member_rng.sample(droppable, min(drop_n, len(droppable)))
    clauses = [dict(c) for c in skeleton if c["clause_type"] not in dropped]

    assert not (set(dropped) & set(CORE_CLAUSES[contract_type])), "核心条款不得整条缺失"
    assert LIMITS["clauses_min"] <= len(clauses) <= LIMITS["clauses_max"], (
        f"骨架 {len(skeleton)} 条移除 {drop_n} 类后为 {len(clauses)} 条，超出 10~20"
    )

    # 2) 风险植入：clause_type 尽量不重复，便于人工核对
    weak_target = None
    if idx % _WEAK_MOD[0] == _WEAK_MOD[1]:
        weak_candidates = [
            ct
            for ct in REQUIRED_CLAUSES[contract_type]
            if ct in lib.WEAK_CAPABLE_TYPES and any(c["clause_type"] == ct for c in clauses)
        ]
        if weak_candidates:
            weak_target = member_rng.choice(weak_candidates)

    present_types = list(dict.fromkeys(c["clause_type"] for c in clauses))
    risk_capable = set(lib.RISK_CAPABLE_TYPES)
    risk_types = [ct for ct in present_types if ct in risk_capable]

    order_first = [weak_target] if weak_target else []
    rest_pool = [ct for ct in risk_types if ct not in order_first]
    want = member_rng.randint(LIMITS["risk_items_min"], LIMITS["risk_items_max"])
    need = max(0, want - len(order_first))
    chosen_types = order_first + member_rng.sample(rest_pool, min(need, len(rest_pool)))
    if not chosen_types:
        chosen_types = rest_pool[:1]

    used_risk_ids: set[str] = set()
    weak_missing: str | None = None
    for ct in chosen_types:
        pos = next(i for i, c in enumerate(clauses) if c["clause_type"] == ct)
        if ct == weak_target:
            tpl = _pick_template(ct, "weak", member_rng, used_risk_ids, contract_type)
            clauses[pos]["kind"] = "weak"
            weak_missing = tpl["weak_missing"]
        else:
            tpl = _pick_template(ct, "risk", member_rng, used_risk_ids, contract_type)
            clauses[pos]["kind"] = "risk"
        used_risk_ids.add(tpl["id"])
        clauses[pos]["tpl"] = tpl

    # 3) 组装正文 + risk_items（evidence 必须是最终 text 的精确子串）
    neutral = idx % 10 in _NEUTRAL_PATTERN
    title = member_rng.choice(NEUTRAL_TITLES) if neutral else TYPED_TITLE[contract_type]
    name_a, name_b = member_rng.sample(_COMPANY_POOL, 2)
    header = f"{title}\n\n甲方：{name_a}\n乙方：{name_b}\n"

    parts: list[str] = []
    risk_items: list[dict] = []
    for n, clause in enumerate(clauses, start=1):
        tpl = clause["tpl"]
        clause_id = f"第{n}条"
        kind = clause.get("kind", "normal")

        if kind == "normal":
            body = lib.render(tpl["text"], payer, deliverer)
            parts.append(f"{clause_id} {body}")
            continue

        if kind == "risk":
            sentence = lib.render(tpl["risk_sentence"], payer, deliverer)
            if tpl.get("lead"):
                body = lib.render(tpl["lead"], payer, deliverer) + sentence
                evidence = sentence
            else:
                body = sentence
                evidence = f"{clause_id} {sentence}"
            parts.append(f"{clause_id} {body}")
        else:  # weak：单句条款，evidence 带条款编号
            sentence = lib.render(tpl["text"], payer, deliverer)
            parts.append(f"{clause_id} {sentence}")
            evidence = f"{clause_id} {sentence}"

        risk_items.append(
            {
                "clause_id": clause_id,
                "clause_type": clause["clause_type"],
                "risk_level": tpl["risk_level"],
                "evidence": evidence,
                "risk_reason": lib.render(tpl["risk_reason"], payer, deliverer),
                "revision_suggestion": lib.render(tpl["revision_suggestion"], payer, deliverer),
            }
        )

    text = header + "\n" + "\n\n".join(parts) + "\n\n（以下无正文）"

    missing = sort_missing(list(dropped) + ([weak_missing] if weak_missing else []))
    overall = derive_overall_risk([item["risk_level"] for item in risk_items])

    secondary: list[str] = []
    if idx % _SECONDARY_MOD[0] == _SECONDARY_MOD[1]:
        candidates = SECONDARY_CANDIDATES[contract_type]
        if candidates:
            secondary = [member_rng.choice(candidates)]

    output = {
        "contract_type": contract_type,
        "contract_type_secondary": secondary,
        "overall_risk": overall,
        "risk_items": risk_items,
        "missing_clauses": missing,
        "summary": compose_summary(overall, risk_items, missing),
        "needs_human_review": derive_needs_human_review(overall, missing),
    }

    meta = {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "source": "synthetic",
        "template_family": family_id,
        "title_style": "neutral" if neutral else "typed",
        "our_side": our_side,
        "payer_party": payer,
        "deliverer_party": deliverer,
        "n_clauses": len(clauses),
        "planted_risks": len(risk_items),
        "labeler": "rule_v1",
        "reviewed": False,
        "seed": seed,
    }

    return {
        "contract_id": f"syn-{idx + 1:04d}",
        "input": {"text": text},
        "output": output,
        "meta": meta,
    }


def generate(
    allocation: dict[str, dict[str, int]],
    seed: int,
    family_size: int = 1,
) -> list[dict]:
    """按 {contract_type: {split: 数量}} 生成样本；每个族整族落入同一个 split。"""
    records: list[dict] = []
    idx = 0
    for contract_type in SCALE_ALLOCATION:
        for split in ("train", "val", "test", "smoke"):
            count = allocation.get(contract_type, {}).get(split, 0)
            if not count:
                continue
            if count % family_size != 0:
                raise SystemExit(
                    f"{contract_type}/{split} 的 {count} 份无法按族大小 {family_size} 整除，无法保证族不跨 split"
                )
            n_families = count // family_size
            for f in range(n_families):
                family_id = f"{contract_type}-{split}-tf{f:02d}"
                # 族的 rng 由家族 id 决定，增删其他族不会影响本族内容
                fam_rng = random.Random(f"{seed}|{family_id}")
                skeleton = plan_skeleton(contract_type, fam_rng)
                for m in range(family_size):
                    member_rng = random.Random(f"{seed}|{family_id}|{m}")
                    records.append(
                        build_member(
                            skeleton,
                            contract_type,
                            member_rng,
                            idx=idx,
                            seed=seed,
                            split=split,
                            family_id=family_id,
                        )
                    )
                    idx += 1
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="按冻结 schema v0.2 生成合成合同样本")
    parser.add_argument("--out", default="out/smoke_20.jsonl", help="输出 JSONL 路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allocation",
        default="采购=4,销售=4,服务=4,保密=3,劳动与劳务=2,租赁=1,其他=2",
        help="合同类型分配（全部落入 smoke split），形如 采购=4,销售=4",
    )
    args = parser.parse_args()

    allocation: dict[str, dict[str, int]] = {}
    for chunk in args.allocation.split(","):
        if not chunk.strip():
            continue
        key, _, value = chunk.partition("=")
        key = key.strip()
        if key not in REQUIRED_CLAUSES:
            raise SystemExit(f"未知 contract_type: {key}")
        allocation[key] = {"smoke": int(value)}

    records = generate(allocation, args.seed, family_size=1)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    write_jsonl(records, out_path)

    total_risks = sum(len(r["output"]["risk_items"]) for r in records)
    print(f"生成 {len(records)} 份合同 -> {out_path}")
    print(f"风险项合计 {total_risks} 条，平均 {total_risks / max(1, len(records)):.2f} 条/份")


if __name__ == "__main__":
    main()
