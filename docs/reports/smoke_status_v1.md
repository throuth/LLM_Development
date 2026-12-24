# 训练冒烟状态：BLOCKED（本机无 GPU）

- 日期：2026-12-24；结论：**未训练，不伪造结果**
- 一行 blocker：`本环境无 GPU（无 nvidia-smi / 无 /dev/nvidia* / 无 libcuda / 未安装 torch），7B QLoRA 冒烟无法执行；且仓库 src/llmdev 训练入口尚未落地。`

## 1. GPU 探测证据

| 探测 | 结果 |
| --- | --- |
| `nvidia-smi` | `command not found` |
| `/dev/nvidia*` | 不存在 |
| `/proc/driver/nvidia` | 不存在 |
| `ldconfig -p \| grep libcuda` | 0 条 |
| `python -c "import torch"` | `ModuleNotFoundError: No module named 'torch'`（训练栈未安装） |
| 宿主机规格 | 5 vCPU / 9GB 内存 / 无 CUDA 运行时 |

显存需求参考（架构 §4.2）：7B QLoRA r=32 + 4bit NF4 + gradient checkpointing，`max_seq_length` 6144、`per_device_train_batch_size=1` + `gradient_accumulation_steps=8`，24GB 单卡可跑；本机 0 显存，不具备条件。

## 2. 第二重阻塞：训练入口未落地

仓库当前只有 `configs/`、`docs/`、`pyproject.toml`、`.gitignore`、`.env.example`、`.python-version`、`README.md`，**没有 `src/llmdev/`**，因此 `pyproject.toml` 里声明的 `llmdev` 命令与 `configs/train/qlora_qwen25_7b.yaml` 注释中的 `uv run llmdev train qlora ...` 目前不可执行。等到 `src/llmdev/train/qlora.py` + `collator.py` 落地后才能跑真冒烟。

## 3. 拿到 GPU 后可直接执行的命令

```bash
# 0) 数据落位（V1 文件 → 仓库约定的别名路径，训练配置不用改）
export LLMDEV_DATA_DIR=/workspace/LLM_Development-5mwgc7s3/data
mkdir -p "$LLMDEV_DATA_DIR/processed/sft"
V1=/home/trae/contract_data_work/v1_final
ln -sf "$V1/contracts_train.jsonl" "$LLMDEV_DATA_DIR/processed/sft/train.jsonl"
ln -sf "$V1/contracts_val.jsonl"   "$LLMDEV_DATA_DIR/processed/sft/val.jsonl"
ln -sf "$V1/contracts_test.jsonl"  "$LLMDEV_DATA_DIR/processed/sft/test.jsonl"
sha256sum "$LLMDEV_DATA_DIR/processed/sft/"*.jsonl   # 应等于 pretrain_validation_v1.md §5 的指纹

# 1) 环境（训练栈走 ml extra；flash-attn 编译失败自动回退 sdpa）
cd /workspace/LLM_Development-5mwgc7s3
uv python install 3.11
uv sync --extra ml --group dev

# 2) 20 步冒烟：batch=1 + grad accum=8（有效 batch 8），先验证不 OOM
CUDA_VISIBLE_DEVICES=0 LLMDEV_MODEL_DIR=/path/to/Qwen2.5-7B-Instruct \
uv run llmdev train qlora --config configs/train/qlora_qwen25_7b.yaml \
  --max-steps 20 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8

# 3) 冒烟要看的四件事（缺一不算通过）
#    a. 20 步内无 CUDA OOM；nvidia-smi 峰值显存 < 24GB（记录进 run.json）
#    b. 训练日志 loss 为有限值，且首 20 步 loss 有下降趋势（不是 nan/常数）
#    c. 解码不被截断：对 val 抽 20 条做生成，完成长度 max < max_new_tokens(2048)，无 "达到长度上限" 的样本
#    d. 保存 adapter 后能热加载并跑通 1 条 /v1/review（契约冻结后的联调项）
```

显存不足时的调整顺序（按架构 §4.4）：`max_seq_length` 6144 → 4096（V1 实测 max 2532，退回 4096 仍不截断）→ `per_device_train_batch_size` → `lora.r`，**不要先关 gradient checkpointing**。

## 4. 已执行的替代性冒烟（CPU 数据侧链路，非训练）

`tooling/dataloader_dryrun.py` 用真实 tokenizer 完整走了一遍「样本 → chat template → label mask → 动态 padding」链路（3000 条全量 + 模拟 16 个 batch）：

| 检查 | 结果 |
| --- | --- |
| 3000 条全部可构造序列 | PASS |
| 最长序列 | 2532 token（≤ 6144） |
| 超过 `max_seq_length=6144` 的条数 | 0 |
| assistant 段 token > `max_new_tokens=2048` 的条数 | 0 |
| label mask 与目标 JSON 逐条比对不一致数 | 0（`train_on_inputs=false` 下 loss 只落在 assistant 段） |
| 模拟 batch（2 × 16） | PASS，动态 padding 后总 token 27505 |

这只能证明数据与标签构造不会截断/错位，**不能替代显存与收敛验证**。

## 5. 结论

- 数据侧：已就绪（三项校验全过、token 适配完成、配置已更新）。
- 训练侧：**BLOCKED**，需一台 ≥24GB 单卡机器 + `src/llmdev` 训练代码落地，然后用 §3 的命令跑 20 步冒烟。
