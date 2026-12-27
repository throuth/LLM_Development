"""冻结版 schema v0.2 的枚举、派生规则与生成期角色绑定。

单一事实来源是同目录下的 schema_v0_2.json，本模块只做加载与派生函数封装，
不在代码中重复定义枚举，避免 schema 冻结后出现代码与文档两套口径。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

SCHEMA_PATH = Path(__file__).with_name("schema_v0_2.json")
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

SCHEMA_VERSION: str = SCHEMA["schema_version"]

CONTRACT_TYPES: list[str] = SCHEMA["enums"]["contract_type"]
CLAUSE_TYPES: list[str] = SCHEMA["enums"]["clause_type"]
RISK_LEVELS: list[str] = SCHEMA["enums"]["risk_level"]
OVERALL_RISKS: list[str] = SCHEMA["enums"]["overall_risk"]
SPLITS: list[str] = SCHEMA["enums"]["split"]

REQUIRED_CLAUSES: dict[str, list[str]] = SCHEMA["required_clauses"]
CORE_CLAUSES: dict[str, list[str]] = SCHEMA["core_clauses"]
SPLIT_FAMILY_SIZE: int = SCHEMA["split_family_size"]
SCALE_ALLOCATION: dict[str, dict[str, int]] = SCHEMA["scale_allocation"]
FILLER_CLAUSE_TYPES: dict[str, list[str]] = SCHEMA["filler_clause_types"]
OUR_SIDE_CHOICES: dict[str, list[str]] = SCHEMA["our_side_choices"]
OUR_SIDE_LOCKED: dict[str, str] = SCHEMA["our_side_locked"]
SECONDARY_CANDIDATES: dict[str, list[str]] = SCHEMA["secondary_candidates"]

LIMITS: dict[str, int] = SCHEMA["limits"]
MODEL_OUTPUT_FIELDS: list[str] = SCHEMA["model_output_fields"]
SERVER_INJECTED_FIELDS: list[str] = SCHEMA["server_injected_fields"]
DATASET_ENVELOPE_FIELDS: list[str] = SCHEMA["dataset_envelope_fields"]
RISK_ITEM_FIELDS: list[str] = SCHEMA["risk_item_fields"]
RISK_ITEM_OPTIONAL_FIELDS: list[str] = SCHEMA["risk_item_optional_fields"]
META_FIELDS: list[str] = SCHEMA["meta_fields"]

# 采购/销售 由「我方立场」裁决（用户 2026-12-22 确认），故按 our_side 反推付款方。
# True 表示付款方为甲方。
_PAYER_IS_PARTY_A: dict[tuple[str, str], bool] = {
    ("采购", "买方"): True,
    ("销售", "卖方"): False,
    ("服务", "委托方"): True,
    ("服务", "受托方"): False,
    ("保密", "披露方"): True,
    ("保密", "接收方"): False,
    ("劳动与劳务", "用工方"): True,
    ("劳动与劳务", "劳动者"): False,
    ("租赁", "出租方"): False,
    ("租赁", "承租方"): True,
    ("其他", "甲方"): True,
    ("其他", "乙方"): False,
}

TYPED_TITLE: dict[str, str] = {
    "采购": "采购合同",
    "销售": "销售合同",
    "服务": "服务合同",
    "保密": "保密协议",
    "劳动与劳务": "劳动合同",
    "租赁": "租赁合同",
    "其他": "协议",
}

# 中性标题：不暴露合同类型，用于检测模型是否靠标题猜类型
NEUTRAL_TITLES: list[str] = ["合同", "协议", "合同（通用版）"]


def derive_role_binding(contract_type: str, our_side: str) -> tuple[str, str]:
    """按合同类型与我们的立场，返回 (payer, deliverer) 对应的甲方/乙方标签。"""
    key = (contract_type, our_side)
    if key not in _PAYER_IS_PARTY_A:
        raise ValueError(f"未定义的角色绑定: contract_type={contract_type} our_side={our_side}")
    payer = "甲方" if _PAYER_IS_PARTY_A[key] else "乙方"
    deliverer = "乙方" if payer == "甲方" else "甲方"
    return payer, deliverer


def derive_overall_risk(levels: Iterable[str]) -> str:
    """V2：含高风险 -> 高；含中风险 -> 中；否则低。"""
    level_set = set(levels)
    if "高" in level_set:
        return "高"
    if "中" in level_set:
        return "中"
    return "低"


def derive_needs_human_review(overall_risk: str, missing_clauses: Sequence[str]) -> bool:
    """V12：高风险或缺失争议解决条款时必须人工复核。"""
    return overall_risk == "高" or "争议解决" in set(missing_clauses)


def sort_missing(missing: Iterable[str]) -> list[str]:
    """missing_clauses 按 clause_type 固定顺序排列，保证可复现。"""
    wanted = set(missing)
    return [ct for ct in CLAUSE_TYPES if ct in wanted]


def compose_summary(overall_risk: str, risk_items: Sequence[dict], missing_clauses: Sequence[str]) -> str:
    """summary 由确定性模板生成（不训练），保证与 overall_risk / risk_items 自洽。"""
    high = sum(1 for item in risk_items if item["risk_level"] == "高")
    missing_text = "、".join(missing_clauses) if missing_clauses else "无"
    text = (
        f"合同整体风险{overall_risk}：共识别{len(risk_items)}项风险"
        f"（其中高风险{high}项），缺少{missing_text}条款。"
    )
    return text


def risk_item_required_fields() -> list[str]:
    return [f for f in RISK_ITEM_FIELDS if f not in RISK_ITEM_OPTIONAL_FIELDS]
