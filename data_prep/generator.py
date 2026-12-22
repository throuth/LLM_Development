"""合成合同生成器（按冻结 schema v0.2 构造合同级审查样本）。

生成流程：
1. 按 contract_type 取必备条款清单 required_clauses[type]
2. 随机丢弃 1..n 项必备条款 -> 整条缺失型 missing_clauses
3. 补齐 filler 条款至 10~20 条，全部使用 normal 模板作为正常干扰
4. 植入 1~4 个风险项（risk 模板），部分样本改用 weak 模板制造「弱覆盖」
   即条款存在但缺必备要素 —— 使 missing_clauses 与 risk_items 同一
   clause_type 合法共存（V4 告警路径，用户 2026-12-22 确认）
5. 确定性派生 overall_risk / needs_human_review / summary
6. 组装正文，evidence 取风险句原文（含条款编号或不含，均为 text 精确子串）

数据集信封：{contract_id, input, output, meta}
- contract_id 由服务端注入（模型不生成），数据集中保留作为唯一键
- output 只含 model_output_fields，训练时直接作为监督目标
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
    SCHEMA_VERSION,
    TYPED_TITLE,
    compose_summary,
    derive_needs_human_review,
    derive_overall_risk,
    derive_role_binding,
    sort_missing,
)

# 冒烟集按合同类型分配，确保 7 类全覆盖且每类至少 1 份
SMOKE_ALLOCATION: dict[str, int] = {
    "采购": 4,
    "销售": 4,
    "服务": 4,
    "保密": 3,
    "劳动与劳务": 2,
    "租赁": 1,
    "其他": 2,
}

# 30% 中性标题：i % 10 in (2, 5, 9)，20 份样本恰好 6 份，比例 30.0%
_NEUTRAL_PATTERN = (2, 5, 9)

# 指定下标使用弱覆盖模板，保证冒烟集中出现 V4 告警路径
_WEAK_INDEXES = (4, 11, 17)
# 指定下标补充 contract_type_secondary，覆盖 V5 校验
_SECONDARY_INDEXES = {2: "服务", 9: "保密"}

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


def _scope(candidates: list[dict], contract_type: str) -> list[dict]:
    """类型专用模板优先；无专用模板时回退到通用模板（未声明 applies_to）。"""
    specific = [t for t in candidates if contract_type in t.get("applies_to", [])]
    if specific:
        return specific
    generic = [t for t in candidates if "applies_to" not in t]
    return generic or candidates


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
    scoped = _scope(candidates, contract_type)
    fresh = [t for t in scoped if t["id"] not in used_ids]
    return rng.choice(fresh or scoped)


def _is_neutral(idx: int) -> bool:
    return idx % 10 in _NEUTRAL_PATTERN


def build_contract(idx: int, contract_type: str, rng: random.Random, seed: int) -> dict:
    our_side = rng.choice(OUR_SIDE_CHOICES[contract_type])
    payer, deliverer = derive_role_binding(contract_type, our_side)
    required = REQUIRED_CLAUSES[contract_type]
    fillers = FILLER_CLAUSE_TYPES[contract_type]

    # 1) 整条缺失：核心条款不得整条丢弃（否则会生成「没有保密条款的保密协议」这类无意义样本），
    #    且保留项必须够撑起 clauses_min 条：每类条款最多出现 2 次，可达上限 = 2 * (present + fillers)
    droppable = [ct for ct in required if ct not in set(CORE_CLAUSES[contract_type])]
    p_min = max(1, (LIMITS["clauses_min"] + 1) // 2 - len(fillers))
    max_drop = max(1, min(len(droppable), len(required) - p_min))
    drop_n = rng.randint(1, max_drop)
    dropped = rng.sample(droppable, min(drop_n, len(droppable)))
    present_required = [ct for ct in required if ct not in dropped]
    assert not (set(dropped) & set(CORE_CLAUSES[contract_type])), "核心条款不得整条缺失"

    # 2) 组装条款类型序列：必备条款 + filler，总数落在 clauses_min~clauses_max
    type_seq: list[str] = list(present_required)
    counts = {ct: 1 for ct in present_required}
    pool = present_required + fillers
    ceiling = 2 * len(pool)
    target = rng.randint(LIMITS["clauses_min"], min(LIMITS["clauses_max"], ceiling))
    while len(type_seq) < target:
        candidates = [ct for ct in pool if counts.get(ct, 0) < 2]
        if not candidates:
            break
        chosen = rng.choice(candidates)
        type_seq.append(chosen)
        counts[chosen] = counts.get(chosen, 0) + 1
    rng.shuffle(type_seq)

    # 3) 先全部铺 normal 模板；同类型第二次出现时只允许使用叠加模板
    used_ids: set[str] = set()
    clauses: list[dict] = []
    seen: set[str] = set()
    for ct in type_seq:
        tpl = _pick_template(ct, "normal", rng, used_ids, contract_type, duplicate=ct in seen)
        used_ids.add(tpl["id"])
        seen.add(ct)
        clauses.append({"clause_type": ct, "tpl": tpl, "kind": "normal"})

    # 4) 风险植入：优先保证 clause_type 不重复，便于人工核对
    weak_target = None
    if idx in _WEAK_INDEXES:
        weak_candidates = [ct for ct in present_required if ct in lib.WEAK_CAPABLE_TYPES]
        if weak_candidates:
            weak_target = rng.choice(weak_candidates)

    present_types = list(dict.fromkeys(c["clause_type"] for c in clauses))
    risk_capable = set(lib.RISK_CAPABLE_TYPES)
    risk_types = [ct for ct in present_types if ct in risk_capable]

    order_first = [weak_target] if weak_target else []
    rest_pool = [ct for ct in risk_types if ct not in order_first]
    want = rng.randint(LIMITS["risk_items_min"], LIMITS["risk_items_max"])
    need = max(0, want - len(order_first))
    chosen_types = order_first + rng.sample(rest_pool, min(need, len(rest_pool)))
    if not chosen_types:
        chosen_types = rest_pool[:1]

    used_risk_ids: set[str] = set()
    weak_missing: str | None = None
    for ct in chosen_types:
        pos = next(i for i, c in enumerate(clauses) if c["clause_type"] == ct)
        if ct == weak_target:
            tpl = _pick_template(ct, "weak", rng, used_risk_ids, contract_type)
            clauses[pos]["kind"] = "weak"
            weak_missing = tpl["weak_missing"]
        else:
            tpl = _pick_template(ct, "risk", rng, used_risk_ids, contract_type)
            clauses[pos]["kind"] = "risk"
        used_risk_ids.add(tpl["id"])
        clauses[pos]["tpl"] = tpl

    # 5) 组装正文 + risk_items（evidence 必须是最终 text 的精确子串）
    title = rng.choice(NEUTRAL_TITLES) if _is_neutral(idx) else TYPED_TITLE[contract_type]
    name_a, name_b = rng.sample(_COMPANY_POOL, 2)
    header = f"{title}\n\n甲方：{name_a}\n乙方：{name_b}\n"

    parts: list[str] = []
    risk_items: list[dict] = []
    for n, clause in enumerate(clauses, start=1):
        tpl = clause["tpl"]
        clause_id = f"第{n}条"
        if clause["kind"] == "normal":
            body = lib.render(tpl["text"], payer, deliverer)
            parts.append(f"{clause_id} {body}")
            continue

        if clause["kind"] == "risk":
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
    if idx in _SECONDARY_INDEXES:
        candidate = _SECONDARY_INDEXES[idx]
        if candidate != contract_type:
            secondary = [candidate]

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
        "split": "smoke",
        "source": "synthetic",
        "template_family": f"{contract_type}-tf{rng.randint(1, 3)}",
        "title_style": "neutral" if _is_neutral(idx) else "typed",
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


def generate(allocation: dict[str, int], seed: int) -> list[dict]:
    rng = random.Random(seed)
    records: list[dict] = []
    idx = 0
    for contract_type, count in allocation.items():
        for _ in range(count):
            records.append(build_contract(idx, contract_type, rng, seed))
            idx += 1
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_allocation(raw: str) -> dict[str, int]:
    allocation: dict[str, int] = {}
    for chunk in raw.split(","):
        if not chunk.strip():
            continue
        key, _, value = chunk.partition("=")
        key = key.strip()
        if key not in REQUIRED_CLAUSES:
            raise SystemExit(f"未知 contract_type: {key}")
        allocation[key] = int(value)
    return allocation


def main() -> None:
    parser = argparse.ArgumentParser(description="按冻结 schema v0.2 生成合成合同样本")
    parser.add_argument("--out", default="out/smoke_20.jsonl", help="输出 JSONL 路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allocation",
        default=",".join(f"{k}={v}" for k, v in SMOKE_ALLOCATION.items()),
        help="合同类型分配，形如 采购=4,销售=4",
    )
    args = parser.parse_args()

    allocation = parse_allocation(args.allocation)
    records = generate(allocation, args.seed)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    write_jsonl(records, out_path)

    total_risks = sum(len(r["output"]["risk_items"]) for r in records)
    print(f"生成 {len(records)} 份合同 -> {out_path}")
    print(f"风险项合计 {total_risks} 条，平均 {total_risks / max(1, len(records)):.2f} 条/份")


if __name__ == "__main__":
    main()
