#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合同审查推理 demo：输入一份合同原文，输出七字段结构化审查报告 JSON。

用法（服务器）：
  # 1) 只看 prompt（不加载模型，验证数据/指令拼接是否正确）
  python infer_contract.py --contract-file demo_contract.txt --prompt-only

  # 2) 用 LoRA 适配器推理
  python infer_contract.py --contract-file demo_contract.txt \
      --model-dir $MODEL_DIR --adapter-dir $OUTPUT_DIR

  # 3) 从转换后的 test 集取第 0 条做对比（pred vs gold）
  python infer_contract.py --data-dir ./data --split test --index 0 \
      --model-dir $MODEL_DIR --adapter-dir $OUTPUT_DIR --show-gold
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, Optional

# prompt 唯一来源：同目录 prompt_utils.py（与训练 Alpaca + qwen 模板逐 token 一致）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_utils import INSTRUCTION, build_prompt  # noqa: E402


def extract_json(raw: str) -> Optional[Dict[str, Any]]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def load_contract(args: argparse.Namespace) -> Dict[str, Any]:
    if args.contract_file:
        with open(args.contract_file, "r", encoding="utf-8") as f:
            text = f.read()
        return {"contract_id": os.path.basename(args.contract_file), "text": text, "gold": None}

    path = os.path.join(args.data_dir, f"contract_{args.split}.jsonl")
    if not os.path.isfile(path):
        raise SystemExit(f"缺少数据文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == args.index:
                row = json.loads(line)
                return {
                    "contract_id": row.get("contract_id"),
                    "text": row["input"],
                    "gold": json.loads(row["output"]),
                }
    raise SystemExit(f"--index {args.index} 超出 {path} 范围")


def main() -> int:
    ap = argparse.ArgumentParser(description="合同审查推理 demo")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--contract-file", default="", help="合同原文 .txt")
    src.add_argument("--data-dir", default="", help="Alpaca jsonl 目录（配合 --split/--index）")
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    ap.add_argument("--adapter-dir", default="", help="LoRA 适配器目录；留空用 base 模型")
    ap.add_argument("--max-new-tokens", type=int, default=2560)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--prompt-only", action="store_true", help="只打印 prompt，不加载模型")
    ap.add_argument("--show-gold", action="store_true", help="同时打印金标 output")
    ap.add_argument("--out-json", default="", help="把预测 JSON 写入文件")
    args = ap.parse_args()

    item = load_contract(args)
    prompt = build_prompt(instruction=INSTRUCTION, contract_text=item["text"])
    print(f"[info] contract_id={item['contract_id']} 合同字数={len(item['text'])}")
    print(f"[info] prompt 字数={len(prompt)}（含 chat 模板标记与 Qwen 默认 system）")

    if args.prompt_only:
        print("\n----- prompt（前 600 字）-----")
        print(prompt[:600])
        print("...\n----- prompt 结尾（后 300 字）-----")
        print(prompt[-300:])
        return 0

    if not args.model_dir:
        ap.error("推理需要 --model-dir 或环境变量 MODEL_DIR")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    kwargs: Dict[str, Any] = {"trust_remote_code": True, "device_map": "auto"}
    if not args.no_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, **kwargs)
    if args.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter_dir)
        print(f"[info] 已加载 LoRA 适配器: {args.adapter_dir}")
    else:
        print("[info] 未加载适配器（base 模型推理）")
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    n_in = inputs["input_ids"].shape[1]
    print(f"[info] 输入 token 数={n_in}，max_new_tokens={args.max_new_tokens}")

    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][n_in:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
    elapsed = time.time() - t0
    print(f"[info] 生成 {len(new_tokens)} tokens，用时 {elapsed:.1f}s "
          f"({len(new_tokens) / max(elapsed, 1e-6):.1f} tok/s)")

    parsed = extract_json(raw)
    print("\n===== 原始输出 =====")
    print(raw.strip())
    print("\n===== 解析结果 =====")
    if parsed is None:
        print("[warn] 输出不是合法 JSON 对象")
    else:
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
        # 快速自检：evidence 是否为原文子串
        bad = [it.get("evidence") for it in parsed.get("risk_items", [])
               if isinstance(it, dict) and isinstance(it.get("evidence"), str)
               and it["evidence"] and it["evidence"] not in item["text"]]
        print(f"\n[check] evidence 非原文子串的条数: {len(bad)}")
        for b in bad[:3]:
            print("  -", str(b)[:80])
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(parsed, f, ensure_ascii=False, indent=2)
            print(f"[ok] 预测已写入 {args.out_json}")

    if args.show_gold and item["gold"] is not None:
        print("\n===== 金标 output =====")
        print(json.dumps(item["gold"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
