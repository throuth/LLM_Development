#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""调用已部署的 vLLM，对一份合同生成结构化审查报告。

默认使用 /v1/completions + 训练侧 prompt_utils.build_prompt()，与微调输入格式一致；
也支持 --prompt-mode chat，通过 /v1/chat/completions 调用。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


CONTRACT_TYPES = ["采购", "销售", "服务", "租赁", "劳动与劳务", "保密", "其他"]
CLAUSE_TYPES = [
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
]
RISK_LEVELS = ["高", "中", "低"]

SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "contract_type": {"type": "string", "enum": CONTRACT_TYPES},
        "contract_type_secondary": {
            "type": "array",
            "items": {"type": "string", "enum": CONTRACT_TYPES},
        },
        "overall_risk": {"type": "string", "enum": RISK_LEVELS},
        "risk_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "clause_id": {"type": "string", "minLength": 1},
                    "clause_type": {"type": "string", "enum": CLAUSE_TYPES},
                    "risk_level": {"type": "string", "enum": RISK_LEVELS},
                    "evidence": {"type": "string", "minLength": 1},
                    "risk_reason": {"type": "string", "minLength": 1},
                    "revision_suggestion": {"type": "string", "minLength": 1},
                },
                "required": [
                    "clause_type",
                    "risk_level",
                    "evidence",
                    "risk_reason",
                    "revision_suggestion",
                ],
                "additionalProperties": False,
            },
        },
        "missing_clauses": {
            "type": "array",
            "items": {"type": "string", "enum": CLAUSE_TYPES},
        },
        "summary": {"type": "string", "minLength": 1},
        "needs_human_review": {"type": "boolean"},
    },
    "required": [
        "contract_type",
        "contract_type_secondary",
        "overall_risk",
        "risk_items",
        "missing_clauses",
        "summary",
        "needs_human_review",
    ],
    "additionalProperties": False,
}

REQUIRED_FIELDS = SCHEMA["required"]
ITEM_REQUIRED_FIELDS = [
    "clause_type",
    "risk_level",
    "evidence",
    "risk_reason",
    "revision_suggestion",
]


def load_prompt_utils(explicit: str) -> object:
    """定位训练包中的 prompt_utils.py，保持指令只有一个来源。"""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [explicit] if explicit else []
    candidates += [
        os.path.join(here, "prompt_utils.py"),
        os.path.join(os.path.dirname(here), "llamafactory_cloud", "prompt_utils.py"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("prompt_utils", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            print(f"[info] prompt 来源：{path}")
            return module
    sys.exit(
        "[error] 未找到 prompt_utils.py。请使用 --prompt-utils 或设置 PROMPT_UTILS_PATH，"
        "指向训练云包的 prompt_utils.py。"
    )


def load_contract(args: argparse.Namespace) -> Tuple[str, str]:
    if args.contract_file:
        with open(args.contract_file, "r", encoding="utf-8") as handle:
            return os.path.basename(args.contract_file), handle.read()
    if not args.data_dir:
        raise ValueError("需要 --contract-file，或同时提供 --data-dir 与 --index")
    path = os.path.join(args.data_dir, f"contract_{args.split}.jsonl")
    if not os.path.isfile(path):
        raise ValueError(f"缺少数据文件：{path}")
    with open(path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index == args.index:
                row = json.loads(line)
                return str(row.get("contract_id", index)), str(row["input"])
    raise ValueError(f"--index {args.index} 超出 {path}")


def post_json(url: str, payload: Dict[str, Any], api_key: str, timeout: int) -> Dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1200]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接 {url}：{exc.reason}") from exc


def parse_json(content: str) -> Optional[Dict[str, Any]]:
    text = (content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(text[start : end + 1])
                return value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                pass
    return None


def validate(report: Dict[str, Any], contract_text: str) -> List[str]:
    issues: List[str] = []
    for field in REQUIRED_FIELDS:
        if field not in report:
            issues.append(f"缺少字段 {field}")
    if report.get("contract_type") not in CONTRACT_TYPES:
        issues.append("contract_type 非法")
    secondary = report.get("contract_type_secondary")
    if not isinstance(secondary, list) or any(item not in CONTRACT_TYPES for item in secondary):
        issues.append("contract_type_secondary 非法")
    if report.get("overall_risk") not in RISK_LEVELS:
        issues.append("overall_risk 非法")
    items = report.get("risk_items")
    if not isinstance(items, list):
        issues.append("risk_items 不是数组")
        items = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            issues.append(f"risk_items[{index}] 不是对象")
            continue
        for field in ITEM_REQUIRED_FIELDS:
            if field not in item:
                issues.append(f"risk_items[{index}] 缺少 {field}")
        if "clause_id" in item and (
            not isinstance(item["clause_id"], str) or not item["clause_id"].strip()
        ):
            issues.append(f"risk_items[{index}].clause_id 出现但为空")
        for field in ("evidence", "risk_reason", "revision_suggestion"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                issues.append(f"risk_items[{index}].{field} 为空或类型错误")
        if item.get("clause_type") not in CLAUSE_TYPES:
            issues.append(f"risk_items[{index}].clause_type 非法")
        if item.get("risk_level") not in RISK_LEVELS:
            issues.append(f"risk_items[{index}].risk_level 非法")
        evidence = item.get("evidence")
        if isinstance(evidence, str) and evidence and evidence not in contract_text:
            issues.append(f"risk_items[{index}].evidence 不是合同原文子串")
    missing = report.get("missing_clauses")
    if not isinstance(missing, list) or any(item not in CLAUSE_TYPES for item in missing):
        issues.append("missing_clauses 非法")
    summary = report.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        issues.append("summary 为空或类型错误")
    elif len(summary) > 100:
        issues.append(f"summary 超过 100 字（{len(summary)}）")
    if not isinstance(report.get("needs_human_review"), bool):
        issues.append("needs_human_review 不是布尔值")
    return issues


def semantic_warnings(report: Dict[str, Any], contract_text: str) -> List[str]:
    """检查结构校验之外、能够从报告内部或原文直接确认的逻辑矛盾。"""
    warnings: List[str] = []
    items = report.get("risk_items")
    items = items if isinstance(items, list) else []
    missing = report.get("missing_clauses")
    missing = missing if isinstance(missing, list) else []

    risky_types = {
        item.get("clause_type")
        for item in items
        if isinstance(item, dict) and item.get("clause_type") in CLAUSE_TYPES
    }
    overlap = sorted(risky_types.intersection(missing))
    if overlap:
        warnings.append(
            "同一类条款既出现在 risk_items 又被列为 missing_clauses：" + "、".join(overlap)
            + "；条款存在但约定不完整时，应判断为有风险，不宜再认定为完全缺失"
        )

    headers = list(re.finditer(r"(?m)^第([一二三四五六七八九十百零〇\d]+)条", contract_text))
    clauses: Dict[str, str] = {}
    for index, match in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(contract_text)
        clauses["第" + match.group(1) + "条"] = contract_text[match.start() : end]
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        clause_id = item.get("clause_id")
        evidence = item.get("evidence")
        if clause_id in clauses and isinstance(evidence, str) and evidence and evidence not in clauses[clause_id]:
            warnings.append(f"risk_items[{index}] evidence 是原文子串，但不在其声明的 {clause_id} 内")

    order = {"低": 1, "中": 2, "高": 3}
    levels = [item.get("risk_level") for item in items if isinstance(item, dict)]
    levels = [level for level in levels if level in order]
    overall = report.get("overall_risk")
    if levels and overall in order:
        highest = max(levels, key=lambda level: order[level])
        if order[overall] < order[highest]:
            warnings.append(f"overall_risk={overall} 低于分项最高风险={highest}")
    return warnings


def print_report(report: Dict[str, Any], issues: List[str], warnings: List[str]) -> None:
    print("\n========== 合同审查报告 ==========")
    print(f"合同类型：{report.get('contract_type')}")
    secondary = report.get("contract_type_secondary") or []
    if secondary:
        print(f"次要类型：{'、'.join(secondary)}")
    print(f"整体风险：{report.get('overall_risk')}")
    print(f"摘要：{report.get('summary', '')}")
    items = report.get("risk_items") or []
    print(f"\n风险项：{len(items)}")
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        print(f"\n[{index}] {item.get('clause_id', '未编号条款')} | "
              f"{item.get('clause_type', '')} | {item.get('risk_level', '')}风险")
        print(f"风险原因：{item.get('risk_reason', '')}")
        print(f"修改建议：{item.get('revision_suggestion', '')}")
        evidence = str(item.get("evidence", ""))
        if len(evidence) > 220:
            evidence = evidence[:219] + "…"
        print(f"原文依据：{evidence}")
    missing = report.get("missing_clauses") or []
    print(f"\n缺失条款：{'、'.join(missing) if missing else '无'}")
    print(f"需要人工复核：{'是' if report.get('needs_human_review') else '否'}")
    if issues:
        print("\n格式和证据校验未通过：")
        for issue in issues[:20]:
            print(f"- {issue}")
    else:
        print("\n[PASS] 七字段、枚举、非空字段和 evidence 原文校验通过")
    if warnings:
        print("\n[WARN] 语义一致性需要人工复核：")
        for warning in warnings:
            print(f"- {warning}")


def main() -> int:
    parser = argparse.ArgumentParser(description="调用 vLLM 对一份合同进行结构化审查")
    parser.add_argument("--contract-file", default="", help="待审查合同 UTF-8 文本文件")
    parser.add_argument("--data-dir", default="", help="合同 JSONL 所在目录")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("LORA_NAME", "contract"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", os.environ.get("API_KEY", "")))
    parser.add_argument(
        "--prompt-utils",
        default=os.environ.get("PROMPT_UTILS_PATH", ""),
        help="训练包 prompt_utils.py 路径；也可设置 PROMPT_UTILS_PATH",
    )
    parser.add_argument("--prompt-mode", choices=["raw", "chat"], default="raw")
    parser.add_argument("--mode", choices=["json_schema", "none"], default="json_schema")
    parser.add_argument("--max-tokens", type=int, default=2560)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--out-json", default="", help="保存完整结果的 JSON 文件")
    args = parser.parse_args()

    try:
        prompt_utils = load_prompt_utils(args.prompt_utils)
        contract_id, contract_text = load_contract(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    body: Dict[str, Any] = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.mode == "json_schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "contract_review", "schema": SCHEMA, "strict": True},
        }

    if args.prompt_mode == "raw":
        endpoint = args.base_url.rstrip("/") + "/completions"
        body["prompt"] = prompt_utils.build_prompt(contract_text=contract_text)
    else:
        endpoint = args.base_url.rstrip("/") + "/chat/completions"
        body["messages"] = [{
            "role": "user",
            "content": prompt_utils.build_user_content(prompt_utils.INSTRUCTION, contract_text),
        }]

    print(f"[info] contract_id={contract_id} 合同字数={len(contract_text)}")
    print(f"[info] endpoint={endpoint} model={args.model} prompt_mode={args.prompt_mode}")
    started = time.time()
    try:
        response = post_json(endpoint, body, args.api_key, args.timeout)
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    elapsed = time.time() - started

    choices = response.get("choices") or []
    if not choices:
        print(f"[error] 响应缺少 choices：{json.dumps(response, ensure_ascii=False)[:500]}", file=sys.stderr)
        return 2
    choice = choices[0]
    content = (choice.get("message") or {}).get("content") if isinstance(choice.get("message"), dict) else choice.get("text")
    content = content or ""
    usage = response.get("usage") or {}
    print(f"[info] 用时 {elapsed:.1f}s | prompt_tokens={usage.get('prompt_tokens')} "
          f"completion_tokens={usage.get('completion_tokens')} | finish_reason={choice.get('finish_reason')}")

    parsed = parse_json(content)
    if parsed is None:
        print("\n[FAIL] 模型输出不是合法 JSON")
        print(content[:1200])
        issues = ["模型输出不是合法 JSON"]
    else:
        issues = validate(parsed, contract_text)
        warnings = semantic_warnings(parsed, contract_text)
        print_report(parsed, issues, warnings)

    if args.out_json:
        parent = os.path.dirname(os.path.abspath(args.out_json))
        os.makedirs(parent, exist_ok=True)
        payload = {
            "contract_id": contract_id,
            "model": args.model,
            "prompt_mode": args.prompt_mode,
            "endpoint": endpoint,
            "elapsed_sec": round(elapsed, 3),
            "usage": usage,
            "finish_reason": choice.get("finish_reason"),
            "valid": parsed is not None and not issues,
            "issues": issues,
            "semantic_warnings": warnings if parsed is not None else [],
            "needs_semantic_review": bool(warnings) if parsed is not None else True,
            "report": parsed,
            "raw_content": content,
        }
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"[ok] 完整结果已写入 {args.out_json}")

    return 0 if parsed is not None and not issues else 1


if __name__ == "__main__":
    sys.exit(main())
