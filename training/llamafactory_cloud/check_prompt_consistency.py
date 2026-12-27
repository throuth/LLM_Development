#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""断言：评测/推理用的 prompt 与 LLaMA Factory 训练输入「逐 token 一致」。

为什么要这个脚本：prompt 差一个换行、多一个 system、少一个 <|im_start|>，
训练与评测就会错位，指标会莫名其妙失真。人眼核对不可靠，所以用 LLaMA Factory
自己的数据管线 dump 一条样本的 input_ids，与 prompt_utils.build_prompt 的结果比对。

做法：
  1. 复制 dataset_info.json + contract_*.jsonl 到临时目录（不改动原数据目录，避免生成 cache）。
  2. get_train_args(...) → get_template_and_fix_tokenizer → get_dataset(..., stage="sft", tokenizer=tokenizer)。
     当前 main 签名带 tokenizer 参数，必须显式传入；旧版本用 inspect.signature 判定后按位置参数调用。
     返回 DatasetModule 时取 dataset.train_dataset（--split eval 取 eval_dataset）；旧版返回
     DatasetDict 时取 "train" / "eval" 键。
  3. 取第 --index 条样本的 input_ids / labels；labels 里第一个 != -100 的位置即 prompt 长度，
     截出训练实际使用的 prompt token ids。
  4. 与 tokenizer(prompt_utils.build_prompt(...)) 的 token ids 逐位比较，任何差异 → FAIL（退出码 1）。

**本脚本必须在服务器上、装好 LLaMA Factory 之后执行**；本地没有 LLaMA Factory 时只会报 SKIPPED。

退出码：
  0 = PASS（逐 token 一致）
  1 = FAIL（不一致，训练/评测会错位）
  3 = SKIP（未安装 LLaMA Factory / 未安装 transformers 等，**未验证，不能算通过**）

用法：
  python check_prompt_consistency.py --data-dir "$DATA_DIR" --dataset contract_train \
      --model-dir "$MODEL_DIR" --index 0 --dump-json logs/prompt_consistency.json
  # 验证集一侧：
  python check_prompt_consistency.py --split eval --eval-dataset contract_val ...
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_utils import INSTRUCTION, INSTRUCTION_SHA256, build_prompt, describe as describe_prompt  # noqa: E402

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 3


def die(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)


def load_llamafactory():
    """按不同版本尝试导入 LLaMA Factory 的训练数据管线。"""
    try:
        from llamafactory.hparams import get_train_args  # 新版
    except Exception:  # noqa: BLE001
        from llamafactory.hparams.parser import get_train_args  # 旧版路径
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    return get_train_args, get_dataset, get_template_and_fix_tokenizer


def read_source_row(data_dir: str, dataset: str, index: int) -> dict:
    """直接从 Alpaca jsonl 取原始行（用于构造我们自己的 prompt）。"""
    info_path = os.path.join(data_dir, "dataset_info.json")
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    if dataset not in info:
        raise SystemExit(f"[error] dataset_info.json 未注册 {dataset}")
    fname = info[dataset]["file_name"]
    path = fname if os.path.isabs(fname) else os.path.join(data_dir, fname)
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == index:
                return json.loads(line)
    raise SystemExit(f"[error] {path} 不足 {index + 1} 行")


def prepare_dataset_dir(data_dir: str) -> str:
    """复制到临时目录，避免 LLaMA Factory 在只读/正式数据目录写 cache 与污染产物。"""
    tmp = tempfile.mkdtemp(prefix="lfa_prompt_check_")
    shutil.copy2(os.path.join(data_dir, "dataset_info.json"), os.path.join(tmp, "dataset_info.json"))
    info = json.load(open(os.path.join(tmp, "dataset_info.json"), encoding="utf-8"))
    for meta in info.values():
        fname = meta.get("file_name", "")
        if fname and not os.path.isabs(fname):
            src = os.path.join(data_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(tmp, fname))
    return tmp


def first_divergence(a: list, b: list) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


def build_dataset_kwargs(get_dataset, tokenizer):
    """当前 main 的 get_dataset 必须显式传 tokenizer；旧版签名没有该参数（返回 False 提示降级）。"""
    params = inspect.signature(get_dataset).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if "tokenizer" in params or accepts_var_kw:
        return {"stage": "sft", "tokenizer": tokenizer}, True
    return {"stage": "sft"}, False


def pick_split(dataset, want: str):
    """兼容两种返回类型：
      - 新版 main 返回 DatasetModule（dataclass 字段 train_dataset / eval_dataset / predict_dataset）
      - 旧版返回 DatasetDict（键 train / eval）
    """
    preferred = ["train_dataset"] if want == "train" else ["eval_dataset"]
    fallback = ["train", "training_dataset"] if want == "train" else ["eval", "validation_dataset"]

    keys = []
    try:
        keys = list(dataset.keys())  # DatasetDict / 映射类型
    except Exception:  # noqa: BLE001
        keys = []

    for name in preferred + fallback:
        if name in keys:
            return dataset[name], name
    for name in preferred + fallback:            # DatasetModule 走属性访问
        if hasattr(dataset, name):
            return getattr(dataset, name), name
    raise KeyError(f"无法从 {type(dataset).__name__} 取到 {want} 部分（候选键：{keys or '无'}）")


def main() -> int:
    ap = argparse.ArgumentParser(description="断言 eval prompt 与 LLaMA Factory 训练输入逐 token 一致")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "./data"))
    ap.add_argument("--dataset", default="contract_train")
    ap.add_argument("--eval-dataset", default="contract_val", help="仅当 --split eval 时使用")
    ap.add_argument("--split", default="train", choices=["train", "eval"],
                    help="比对训练集（train_dataset）还是验证集（eval_dataset）")
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    ap.add_argument("--template", default="qwen")
    ap.add_argument("--cutoff-len", type=int, default=6144)
    ap.add_argument("--index", type=int, default=0, help="取第几条样本比对")
    ap.add_argument("--dump-json", default="", help="把比对详情写入 JSON")
    ap.add_argument("--allow-skip", action="store_true",
                    help="未安装 LLaMA Factory 时返回 0 并标记 SKIPPED（默认返回 3）")
    args = ap.parse_args()

    print("== prompt 一致性断言 ==")
    print(f"prompt 来源: {json.dumps(describe_prompt(), ensure_ascii=False)}")

    if not args.model_dir:
        die("缺少 --model-dir / MODEL_DIR（需要 tokenizer）")
        return EXIT_FAIL

    try:
        get_train_args, get_dataset, get_template_and_fix_tokenizer = load_llamafactory()
    except Exception as exc:  # noqa: BLE001
        msg = (f"无法导入 LLaMA Factory（{exc}）。本断言只能在装好 LLaMA Factory 的服务器上执行，"
               f"当前未验证，不能视为通过。")
        print(f"[SKIP] {msg}", file=sys.stderr)
        return EXIT_PASS if args.allow_skip else EXIT_SKIP

    try:
        import torch  # noqa: F401  仅为确认运行环境正常
        from transformers import AutoTokenizer
    except Exception as exc:  # noqa: BLE001
        print(f"[SKIP] 缺少推理依赖（{exc}）。请先跑 setup_llamafactory.sh 并激活 venv；未验证不能算通过。",
              file=sys.stderr)
        return EXIT_PASS if args.allow_skip else EXIT_SKIP

    row = read_source_row(args.data_dir, args.dataset, args.index)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    tmp_dir = prepare_dataset_dir(args.data_dir)
    output_dir = tempfile.mkdtemp(prefix="lfa_prompt_check_out_")
    print(f"临时数据目录: {tmp_dir}")

    args_dict = {
        "model_name_or_path": args.model_dir,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "lora",
        "dataset": args.dataset,
        "eval_dataset": args.eval_dataset,
        "dataset_dir": tmp_dir,
        "template": args.template,
        "cutoff_len": args.cutoff_len,
        "output_dir": output_dir,
        "overwrite_cache": True,
        "preprocessing_num_workers": 1,
        "per_device_train_batch_size": 1,
        "max_samples": args.index + 1,
    }
    try:
        parsed = get_train_args(args_dict)
        model_args, data_args, training_args = parsed[0], parsed[1], parsed[2]
    except Exception as exc:  # noqa: BLE001
        die(f"get_train_args 失败（{exc}）；请核对当前 LLaMA Factory 版本的参数名后重试")
        return EXIT_FAIL

    # --- 按当前 main 的签名构造数据集：必须传 tokenizer=tokenizer ---
    # 旧版本 get_dataset 没有 tokenizer 参数，用 inspect.signature 兼容；当前版本必须走 tokenizer 分支。
    try:
        template = get_template_and_fix_tokenizer(tokenizer, data_args)
        ds_kwargs, use_tokenizer_kw = build_dataset_kwargs(get_dataset, tokenizer)
        dataset = get_dataset(template, model_args, data_args, training_args, **ds_kwargs)
        if use_tokenizer_kw:
            print("get_dataset 签名: 当前版本（已传 tokenizer=tokenizer）")
        else:
            print("[warn] get_dataset 签名: 旧版本（无 tokenizer 参数），已按位置参数调用", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        die(f"构造训练数据集失败（{exc}）；请核对当前版本的 get_dataset 签名")
        return EXIT_FAIL

    split_name = args.split
    try:
        dataset_split, resolved_key = pick_split(dataset, split_name)
    except KeyError as exc:
        die(str(exc))
        return EXIT_FAIL
    if dataset_split is None:
        die(f"数据集未提供 {split_name} 部分（当前版本返回的键已解析为 {resolved_key}）；"
            f"如比对验证集请确认 --eval-dataset 与 yaml 的 eval_dataset 一致")
        return EXIT_FAIL
    print(f"取数: {args.split} → {resolved_key}（{type(dataset).__name__}）")

    example = dataset_split[args.index]
    lf_input_ids = list(example["input_ids"])
    labels = list(example.get("labels", []))

    if labels:
        prompt_len = next((i for i, v in enumerate(labels) if v != -100), len(lf_input_ids))
    else:
        prompt_len = len(lf_input_ids)
    lf_prompt_ids = lf_input_ids[:prompt_len]

    our_prompt_text = build_prompt(
        instruction=row.get("instruction") or INSTRUCTION,
        contract_text=row.get("input", ""),
    )
    our_ids = tokenizer(our_prompt_text, add_special_tokens=False)["input_ids"]

    lf_prompt_text = tokenizer.decode(lf_prompt_ids, skip_special_tokens=False)
    div = first_divergence(lf_prompt_ids, our_ids)
    identical = (div == -1)

    print(f"数据集: {args.dataset}[{args.index}]  模板: {args.template}  "
          f"template.default_system="
          f"{getattr(getattr(template, 'template', template), 'default_system', '<n/a>')!r}")
    print(f"训练侧 prompt token 数: {len(lf_prompt_ids)}")
    print(f"评测侧 prompt token 数: {len(our_ids)}")
    print(f"首个差异位置: {'无' if identical else div}")

    if identical:
        print("\n[PASS] 评测 prompt 与 LLaMA Factory 训练输入逐 token 一致")
    else:
        print("\n[FAIL] prompt 不一致，训练/评测会错位。排查顺序：")
        print("  1. Alpaca 拼接是 instruction + '\\n' + input 还是 '\\n\\n'（prompt_utils.USER_JOIN）")
        print("  2. system 消息是否与 LLaMA Factory qwen 模板默认值一致（prompt_utils.SYSTEM）")
        print("  3. 模板是否选对（train yaml 与这里都应为 template: qwen）")
        print("  4. 是否绕过 prompt_utils.build_prompt，导致 system 或换行不同")
        if div >= 0:
            lo = max(0, div - 8)
            print(f"\n训练侧 wa 位置 {lo}~{div + 8}: {lf_prompt_ids[lo:div + 8]}")
            print(f"  → 文本: {tokenizer.decode(lf_prompt_ids[lo:div + 8], skip_special_tokens=False)!r}")
            print(f"评测侧 wa 位置 {lo}~{div + 8}: {our_ids[lo:div + 8]}")
            print(f"  → 文本: {tokenizer.decode(our_ids[lo:div + 8], skip_special_tokens=False)!r}")

    if args.dump_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_json)), exist_ok=True)
        payload = {
            "identical": identical,
            "first_divergence": div,
            "dataset": args.dataset,
            "split": args.split,
            "resolved_split_key": resolved_key,
            "index": args.index,
            "template": args.template,
            "cutoff_len": args.cutoff_len,
            "instruction_sha256": INSTRUCTION_SHA256,
            "prompt_source": describe_prompt(),
            "train_prompt_tokens": len(lf_prompt_ids),
            "eval_prompt_tokens": len(our_ids),
            "train_prompt_text": lf_prompt_text,
            "eval_prompt_text": our_prompt_text,
            "train_input_ids_head": lf_prompt_ids[:64],
            "eval_input_ids_head": list(our_ids)[:64],
            "train_input_ids_tail": lf_prompt_ids[-32:],
            "eval_input_ids_tail": list(our_ids)[-32:],
        }
        with open(args.dump_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[ok] 比对详情已写入 {args.dump_json}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(output_dir, ignore_errors=True)
    return EXIT_PASS if identical else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
