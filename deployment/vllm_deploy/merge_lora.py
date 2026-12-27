#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 PEFT LoRA 适配器合并进底座权重，产出可独立部署的完整模型目录。

用途（回退路径）：当 vLLM 无法直接热挂载该 LoRA adapter（版本/结构/rank 不兼容）时，
先合并成完整权重，再用 serve_contract.sh（BASE_MODEL_DIR 指向合并输出、ENABLE_LORA=0）启动。

用法：
  python merge_lora.py --base-model "$BASE_MODEL_DIR" --adapter "$ADAPTER_DIR" --out "$MERGED_DIR"
  python merge_lora.py ... --dry-run        # 只校验入参与磁盘，不加载权重

注意：
  - 需要 transformers / peft / torch（在**训练环境**里跑，不要在 vLLM 环境跑，避免依赖互相污染）。
  - --device cpu 走 device_map={"": "cpu"}；--device cuda 要求 torch.cuda.is_available()，
    通过 device_map={"": "cuda"} 加载并在合并后 .to("cuda") 复核，权重确实落到目标设备。
  - 显存/内存：7B bf16 合并峰值约 30GB 内存（CPU 合并），或 --device cuda 约 16GB 显存。
  - 不会修改 --base-model 与 --adapter 目录，只写 --out（要求空目录或不存在）。
  - --overwrite 会先清掉 --out 里旧的 *.safetensors / *.bin / *.index.json，
    避免新分片数量变少时残留旧分片，导致 vLLM 加载到混合权重。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys


def dir_size_gb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1024 ** 3


STALE_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".index.json", ".gguf")


def is_stale_weight(name: str) -> bool:
    """旧权重/索引文件：分片、单文件权重、index.json（safetensors 或 pytorch bin）。"""
    return name.endswith(STALE_WEIGHT_SUFFIXES)


def purge_stale_weights(out_dir: str) -> list:
    """--overwrite 时清理输出目录里的旧权重与索引，返回被删除的文件名。"""
    removed = []
    for name in sorted(os.listdir(out_dir)):
        path = os.path.join(out_dir, name)
        if os.path.isfile(path) and is_stale_weight(name):
            os.remove(path)
            removed.append(name)
    return removed


def check_args(args: argparse.Namespace) -> None:
    if not os.path.isdir(args.base_model):
        sys.exit(f"[error] base-model 不存在: {args.base_model}")
    if not os.path.isfile(os.path.join(args.base_model, "config.json")):
        sys.exit(f"[error] {args.base_model} 缺少 config.json")
    if not os.path.isdir(args.adapter):
        sys.exit(f"[error] adapter 不存在: {args.adapter}")
    if not os.path.isfile(os.path.join(args.adapter, "adapter_config.json")):
        sys.exit(f"[error] {args.adapter} 缺少 adapter_config.json（不是 PEFT 适配器）")

    cfg = json.load(open(os.path.join(args.adapter, "adapter_config.json"), encoding="utf-8"))
    base_in_adapter = cfg.get("base_model_name_or_path", "")
    print(f"[info] adapter: r={cfg.get('r')} alpha={cfg.get('lora_alpha')} "
          f"target_modules={cfg.get('target_modules')}")
    print(f"[info] adapter.base_model_name_or_path={base_in_adapter}")
    if os.path.abspath(args.base_model) != os.path.abspath(str(base_in_adapter)):
        print("[warn] adapter 记录的底座路径与 --base-model 不一致；请确认二者是同一底座的同一版本",
              file=sys.stderr)

    if os.path.isdir(args.out) and os.listdir(args.out):
        if not args.overwrite:
            sys.exit(f"[error] 输出目录非空: {args.out}（确认可覆盖请加 --overwrite）")
    elif os.path.exists(args.out) and not os.path.isdir(args.out):
        sys.exit(f"[error] 输出路径不是目录: {args.out}")

    print(f"[info] base 目录大小: {dir_size_gb(args.base_model):.2f} GB")
    print(f"[info] adapter 目录大小: {dir_size_gb(args.adapter):.2f} GB")
    print(f"[info] 输出目录: {args.out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="PEFT LoRA 合并为完整权重（vLLM 回退方案）")
    ap.add_argument("--base-model", required=True, help="底座权重目录")
    ap.add_argument("--adapter", required=True, help="LoRA 适配器目录（训练输出）")
    ap.add_argument("--out", required=True, help="合并输出目录（独立目录，勿覆盖底座）")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="合并设备；cpu 省显存但吃内存")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-shard-size", default="5GB")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只校验入参，不加载权重")
    args = ap.parse_args()

    check_args(args)
    if args.dry_run:
        if args.overwrite and os.path.isdir(args.out):
            stale = [n for n in sorted(os.listdir(args.out))
                     if os.path.isfile(os.path.join(args.out, n)) and is_stale_weight(n)]
            print(f"[dry-run] --overwrite 将清理 {len(stale)} 个旧权重/索引文件：{stale[:8]}"
                  + (" ..." if len(stale) > 8 else ""))
        print(f"[dry-run] 计划 device={args.device} dtype={args.dtype}（未加载权重、未写文件）")
        return 0

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("[error] --device cuda 但 torch.cuda.is_available()=False：检查驱动/显卡，或改用 --device cpu")

    # --device 必须真正决定加载位置：用 device_map 固定到单设备，避免默认 meta/cpu 或跨卡分散
    device_map = {"": args.device}
    print(f"[info] 加载底座：{args.base_model}（dtype={args.dtype}, device={args.device}, device_map={device_map}）")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, trust_remote_code=True, device_map=device_map
    )
    print("[info] 加载适配器")
    model = PeftModel.from_pretrained(model, args.adapter)
    print("[info] 合并 merge_and_unload()")
    model = model.merge_and_unload()
    # 合并后显式再落一次设备：确保 --device 生效（merge_and_unload 可能返回新模块）
    model = model.to(args.device)
    print(f"[info] 合并后参数设备：{next(model.parameters()).device}")

    os.makedirs(args.out, exist_ok=True)
    if args.overwrite:
        removed = purge_stale_weights(args.out)
        if removed:
            print(f"[info] --overwrite 已清理 {len(removed)} 个旧权重/索引文件：{removed[:8]}"
                  + (" ..." if len(removed) > 8 else ""))
    print(f"[info] 保存到 {args.out}")
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size=args.max_shard_size)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.save_pretrained(args.out)

    # 把底座侧的生成配置等非权重文件一并带上（vLLM 需要 config/generation_config/tokenizer）
    for name in ("generation_config.json", "configuration.json"):
        src = os.path.join(args.base_model, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(args.out, name))

    shards = [f for f in os.listdir(args.out) if f.endswith(".safetensors")]
    print(f"[ok] 合并完成：{len(shards)} 个 safetensors 分片，"
          f"总大小 {dir_size_gb(args.out):.2f} GB")
    print("[next] 用合并目录启动（无需 LoRA）：")
    print(f"  BASE_MODEL_DIR={args.out} ENABLE_LORA=0 bash serve_contract.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
