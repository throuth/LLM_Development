#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vLLM 服务冒烟测试：一条合同 → 结构化 JSON 报告 → 本地校验。

流程：
  1. 等 /health 就绪（--wait 秒）
  2. 用 prompt_utils 的指令 + 合同原文发起请求（默认 /v1/chat/completions）
  3. 用七字段 JSON Schema 约束输出（--mode json_schema 走 response_format；
     --mode guided_json 走 vLLM 的 guided_json 采样参数）
  4. 校验：JSON 可解析、七字段齐全、类型/枚举合法、evidence 为合同原文精确子串

用法：
  python smoke_vllm.py --base-url http://127.0.0.1:8000/v1 --model contract \
      --data-dir /data/llamafactory_cloud/data --split test --index 0
  python smoke_vllm.py --contract-file demo.txt --model qwen2.5-7b-contract
  # 纯文本续写接口（与训练 token 完全对齐，绕开 OpenAI 模板差异）：
  python smoke_vllm.py --raw-prompt --contract-file demo.txt --model contract

说明：/v1/chat/completions 由 vLLM 套用它自己的 Qwen 对话模板（同样会补默认
system 消息 "You are a helpful assistant."），但模板细节（换行/结束符）与训练侧
prompt_utils 未必逐 token 相同；需要严格对齐时用 --raw-prompt（走 /v1/completions，
直接喂 prompt_utils.build_prompt 的结果）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request

CONTRACT_TYPES = ["采购", "销售", "服务", "租赁", "劳动与劳务", "保密", "其他"]
CLAUSE_TYPES = ["付款与发票", "交付与验收", "违约责任", "赔偿与责任限制", "争议解决",
                "保密", "知识产权", "期限终止与续约", "不可抗力", "其他"]
RISK_LEVELS = ["高", "中", "低"]

# 七字段 JSON Schema（用于 guided decoding；与训练指令描述一致）
# clause_id：无编号时按指令要求**省略该键**；一旦出现必须非空（minLength=1）
# evidence / risk_reason / revision_suggestion：必须非空，空字符串一律视为失败
SCHEMA = {
    "type": "object",
    "properties": {
        "contract_type": {"type": "string", "enum": CONTRACT_TYPES},
        "contract_type_secondary": {"type": "array", "items": {"type": "string", "enum": CONTRACT_TYPES}},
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
                "required": ["clause_type", "risk_level",
                             "evidence", "risk_reason", "revision_suggestion"],
                "additionalProperties": False,
            },
        },
        "missing_clauses": {"type": "array", "items": {"type": "string", "enum": CLAUSE_TYPES}},
        "summary": {"type": "string", "minLength": 1},
        "needs_human_review": {"type": "boolean"},
    },
    "required": ["contract_type", "contract_type_secondary", "overall_risk", "risk_items",
                 "missing_clauses", "summary", "needs_human_review"],
    "additionalProperties": False,
}
REQUIRED_FIELDS = SCHEMA["required"]
ITEM_REQUIRED_FIELDS = ["clause_type", "risk_level", "evidence", "risk_reason", "revision_suggestion"]
ITEM_NONEMPTY_FIELDS = ["evidence", "risk_reason", "revision_suggestion"]


def load_prompt_utils(explicit: str) -> object:
    """定位 prompt_utils.py：--prompt-utils > 本目录 > 同级 llamafactory_cloud。"""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [explicit] if explicit else []
    candidates += [os.path.join(here, "prompt_utils.py"),
                   os.path.join(os.path.dirname(here), "llamafactory_cloud", "prompt_utils.py")]
    for path in candidates:
        if path and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("prompt_utils", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            print(f"[info] prompt_utils: {path}")
            return mod
    sys.exit("[error] 未找到 prompt_utils.py：请用 --prompt-utils 指定"
             "（通常在 llamafactory_cloud/prompt_utils.py），避免指令出现两份副本")


def load_contract(args: argparse.Namespace) -> tuple:
    if args.contract_file:
        with open(args.contract_file, "r", encoding="utf-8") as f:
            return os.path.basename(args.contract_file), f.read(), None
    path = os.path.join(args.data_dir, f"contract_{args.split}.jsonl")
    if not os.path.isfile(path):
        sys.exit(f"[error] 缺少数据文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == args.index:
                row = json.loads(line)
                return row.get("contract_id"), row["input"], row.get("output")
    sys.exit(f"[error] --index {args.index} 超出 {path}")


def wait_health(base_url: str, timeout: int) -> bool:
    health = base_url.rstrip("/").replace("/v1", "") + "/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(health, timeout=5) as r:
                if r.status == 200:
                    print(f"[info] /health OK（{time.time() - t0:.1f}s）")
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(2)
    print(f"[warn] {timeout}s 内 /health 未就绪（{health}）：继续尝试请求", file=sys.stderr)
    return False


def post_json(url: str, payload: dict, api_key: str, timeout: int) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:800]
        sys.exit(f"[error] HTTP {exc.code}: {body}")
    except urllib.error.URLError as exc:
        sys.exit(f"[error] 连接失败（{exc}）：服务没起来？先用 serve_contract.sh 启动")


def validate(obj: object, contract_text: str) -> tuple:
    issues = []
    if not isinstance(obj, dict):
        return False, ["输出不是 JSON 对象"]
    for f in REQUIRED_FIELDS:
        if f not in obj:
            issues.append(f"缺字段 {f}")
    if obj.get("contract_type") not in CONTRACT_TYPES:
        issues.append(f"contract_type 非法: {obj.get('contract_type')!r}")
    sec = obj.get("contract_type_secondary")
    if not isinstance(sec, list) or any(x not in CONTRACT_TYPES for x in sec):
        issues.append("contract_type_secondary 非法")
    if obj.get("overall_risk") not in RISK_LEVELS:
        issues.append(f"overall_risk 非法: {obj.get('overall_risk')!r}")
    items = obj.get("risk_items")
    if not isinstance(items, list):
        issues.append("risk_items 不是数组")
        items = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            issues.append(f"risk_items[{i}] 不是对象")
            continue
        for f in ITEM_REQUIRED_FIELDS:
            if f not in it:
                issues.append(f"risk_items[{i}] 缺字段 {f}")
        # clause_id 可选：出现则必须是非空字符串；空串视为失败
        if "clause_id" in it:
            cid = it.get("clause_id")
            if not isinstance(cid, str):
                issues.append(f"risk_items[{i}].clause_id 非字符串")
            elif not cid.strip():
                issues.append(f"risk_items[{i}].clause_id 为空字符串（无编号应省略该键）")
        for f in ITEM_NONEMPTY_FIELDS:
            if f not in it:
                continue
            v = it.get(f)
            if not isinstance(v, str):
                issues.append(f"risk_items[{i}].{f} 非字符串")
            elif not v.strip():
                issues.append(f"risk_items[{i}].{f} 为空字符串")
        if it.get("clause_type") not in CLAUSE_TYPES:
            issues.append(f"risk_items[{i}].clause_type 非法")
        if it.get("risk_level") not in RISK_LEVELS:
            issues.append(f"risk_items[{i}].risk_level 非法")
        ev = it.get("evidence")
        if isinstance(ev, str) and ev.strip() and ev not in contract_text:
            issues.append(f"risk_items[{i}].evidence 不是原文子串")
    miss = obj.get("missing_clauses")
    if not isinstance(miss, list) or any(x not in CLAUSE_TYPES for x in miss):
        issues.append("missing_clauses 非法")
    if not isinstance(obj.get("summary"), str):
        issues.append("summary 非字符串")
    elif not obj.get("summary", "").strip():
        issues.append("summary 为空字符串")
    elif len(obj.get("summary", "")) > 100:
        issues.append(f"summary 超过 100 字（{len(obj['summary'])}）")
    if not isinstance(obj.get("needs_human_review"), bool):
        issues.append("needs_human_review 非布尔值")
    return len(issues) == 0, issues


def main() -> int:
    ap = argparse.ArgumentParser(description="vLLM 结构化输出冒烟测试")
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("LORA_NAME", "contract"),
                    help="请求的 model 名：LoRA 名（contract）或底座 served-name")
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", os.environ.get("API_KEY", "")),
                    help="密钥优先取环境变量 VLLM_API_KEY（与 serve_contract.sh 一致），不会打印明文")
    ap.add_argument("--contract-file", default="")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", ""))
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument(
        "--prompt-utils",
        default=os.environ.get("PROMPT_UTILS_PATH", ""),
        help="prompt_utils.py 路径（优先 --prompt-utils，其次 PROMPT_UTILS_PATH，最后自动查找）",
    )
    ap.add_argument("--mode", default="json_schema", choices=["json_schema", "guided_json", "none"],
                    help="结构化约束方式；none = 不加约束（对照用）")
    ap.add_argument("--raw-prompt", action="store_true",
                    help="改用 /v1/completions 直接喂模板化 prompt（与训练逐 token 对齐）")
    ap.add_argument("--max-tokens", type=int, default=2560)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--wait", type=int, default=60, help="启动后等待 /health 的秒数")
    ap.add_argument("--save-output", default="", help="把模型原始输出写到文件")
    args = ap.parse_args()

    if not args.contract_file and not args.data_dir:
        ap.error("需要 --contract-file 或 --data-dir")

    pu = load_prompt_utils(args.prompt_utils)
    contract_id, text, gold = load_contract(args)
    print(f"[info] contract_id={contract_id} 合同字数={len(text)} model={args.model} mode={args.mode}")

    body = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.raw_prompt:
        url = args.base_url.rstrip("/") + "/completions"
        body["prompt"] = pu.build_prompt(contract_text=text)
        print(f"[info] 使用 /v1/completions（raw prompt，{len(body['prompt'])} 字）")
    else:
        url = args.base_url.rstrip("/") + "/chat/completions"
        # Alpaca 约定：user 内容 = instruction + "\n" + input；由 vLLM 套 Qwen 模板
        body["messages"] = [{"role": "user", "content": pu.build_user_content(pu.INSTRUCTION, text)}]
        print(f"[info] 使用 /v1/chat/completions（user 内容 {len(body['messages'][0]['content'])} 字）")

    if args.mode == "json_schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "contract_review", "schema": SCHEMA, "strict": True},
        }
    elif args.mode == "guided_json":
        body["guided_json"] = SCHEMA

    wait_health(args.base_url, args.wait)

    t0 = time.time()
    resp = post_json(url, body, args.api_key, args.timeout)
    elapsed = time.time() - t0

    if "choices" not in resp:
        sys.exit(f"[error] 响应缺少 choices: {json.dumps(resp, ensure_ascii=False)[:500]}")
    choice = resp["choices"][0]
    content = (choice.get("message") or {}).get("content") if "message" in choice else choice.get("text")
    usage = resp.get("usage", {})
    print(f"[info] 用时 {elapsed:.1f}s | prompt_tokens={usage.get('prompt_tokens')} "
          f"completion_tokens={usage.get('completion_tokens')} | finish_reason={choice.get('finish_reason')}")

    if args.save_output:
        with open(args.save_output, "w", encoding="utf-8") as f:
            f.write(content or "")
        print(f"[ok] 原始输出已写入 {args.save_output}")

    print("\n===== 模型输出（前 800 字）=====")
    print((content or "")[:800])

    parsed = None
    try:
        parsed = json.loads(content)
    except Exception:  # noqa: BLE001
        import re
        m = re.search(r"\{.*\}", content or "", re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:  # noqa: BLE001
                parsed = None

    if parsed is None:
        print("\n[FAIL] 输出不是合法 JSON")
        return 1

    ok, issues = validate(parsed, text)
    print("\n===== 校验 =====")
    print(f"JSON 可解析: PASS | 七字段/枚举/evidence: {'PASS' if ok else 'FAIL'}")
    print(f"risk_items 条数={len(parsed.get('risk_items', []))} "
          f"missing_clauses={parsed.get('missing_clauses')} "
          f"overall_risk={parsed.get('overall_risk')} summary={len(parsed.get('summary', ''))}字")
    for it in issues[:10]:
        print(f"  - {it}")

    if gold is not None:
        g = json.loads(gold) if isinstance(gold, str) else gold
        print(f"\n[参考] 金标 overall_risk={g.get('overall_risk')} risk_items={len(g.get('risk_items', []))}")

    print("\n[PASS] 冒烟通过" if ok else "\n[FAIL] 冒烟未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
