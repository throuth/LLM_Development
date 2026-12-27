# 服务器执行手册（Qwen2.5-7B-Instruct + LoRA/QLoRA SFT）

本目录为**云环境包**：只含脚本与配置。安装依赖、下载权重、训练、评测都在服务器上执行
（产出本包时**未**安装、未下载、未训练）。

所有路径用变量或占位符表示，不依赖任何本机路径。约定：

| 变量 | 含义 | 建议值 |
| --- | --- | --- |
| `WORKDIR` | 本包解压后的工作目录 | `/data/llamafactory_cloud` |
| `VENV_DIR` | Python 虚拟环境 | `$WORKDIR/venv` |
| `LF_REPO_DIR` | LLaMA Factory 源码 | `$WORKDIR/LLaMA-Factory` |
| `MODEL_DIR` | 底座模型目录 | `/data/models/Qwen2.5-7B-Instruct` |
| `DATA_DIR` | 训练用 jsonl + dataset_info.json | `$WORKDIR/data` |
| `OUTPUT_DIR` | LoRA 适配器输出 | `$WORKDIR/saves/qwen2.5-7b/lora/sft` |

顺序总览：**上传 → 安装 → 模型 → 数据 → token 实测 → prompt 一致性断言 → 冒烟 → 正式训练 → 评测（先测速）→ 推理**

## 0. 上传

```bash
scp llamafactory_cloud_bundle.zip <user>@<host>:/data/        # 本地
cd /data && unzip -o llamafactory_cloud_bundle.zip
```

```
llamafactory_cloud/    # 云环境包（本目录）
llamafactory_data/     # Step 1 已转换好的 Alpaca 数据 + 转换报告
```

## 1. 环境安装

前置要求：

- **Python >= 3.11**（推荐 3.11/3.12）。脚本自动按 `python3.12 → python3.11 → python3` 挑选，
  也可用 `PYTHON_BIN` 指定；低于 3.11 直接报错退出，3.13+ 会告警（部分依赖无 wheel）。
- **`LF_REF` 必填**：必须是**已验证的 tag/commit**（如 `v0.9.3` 或 40 位 sha），
  不提供 `main` 之类浮动默认值；为空直接报错退出。这样每次装出的 LLaMA Factory 可复现。
- **复用 Conda 已有 PyTorch**：先 `conda activate <环境>`，在 `.env` 设置
  `REUSE_CONDA_TORCH=1`。脚本会新建带 `--system-site-packages` 的 venv，直接引用
  Conda 的 PyTorch，并自动从 `LF_PIP_TARGET` 移除 `torch` extra，避免重复下载。
  `VENV_DIR` 必须指向一个尚未创建的新目录；不要把现有 Conda 环境路径直接填进去。

```bash
cd /data/llamafactory_cloud
cp env.example .env          # 必改：LF_REF（已验证 tag/commit）、WORKDIR/VENV_DIR/MODEL_DIR/DATA_DIR/OUTPUT_DIR
CHECK_ONLY=1 bash setup_llamafactory.sh    # 预检：只查 GPU/CUDA/Python/磁盘/LF_REF，不建 venv、不安装
bash setup_llamafactory.sh                 # 正式安装（REUSE_CONDA_TORCH=0 时安装独立 torch）
```

脚本：检查 GPU / CUDA / **Python >= 3.11** / 磁盘 / LF_REF → venv → torch（复用 Conda 或 CUDA wheel 源）→
`git fetch --depth 1 origin "$LF_REF"` + `checkout --detach FETCH_HEAD` → 安装 LLaMA Factory
（独立 torch 为 `.[torch,metrics]`，复用 Conda torch 时自动改为 `.[metrics]`）→ bitsandbytes →
验证 `llamafactory-cli version` 与 `llamafactory-cli train -h` → 写 `logs/env_report.txt`
（**LF_REF、git rev-parse HEAD、Python、torch、CUDA**、全部依赖版本、pip freeze）。

失败排查：`torch.cuda.is_available()=False` 改 `TORCH_INDEX_URL`；bitsandbytes 换版本
（`BITSANDBYTES_SPEC=bitsandbytes==0.44.1`）；显存 <16GB 会告警，必要时下调 `cutoff_len`；
`LF_REF` 拉取失败时确认该 tag/commit 存在于 `LF_REPO_URL`。

### Conda PyTorch + NumPy/pyarrow 兼容处理

LLaMA Factory v0.9.3 的依赖要求 `numpy<2.0.0`。新版 `pyarrow` 可能要求 NumPy 2.x，
与共享 Conda 环境中的 NumPy 1.26.4 冲突。脚本默认在安装 LLaMA Factory 后固定为：

```dotenv
NUMPY_SPEC=numpy==1.26.4
PYARROW_SPEC=pyarrow==18.1.0
DATASETS_SPEC=datasets==3.6.0
```

然后用 `venv/bin/python -c "import datasets, numpy, pyarrow"` 做导入检查。已安装环境若出现
`pyarrow requires NumPy 2.0 or newer`，无需删除模型或 PyTorch，直接在该 venv 中运行：

```bash
$VENV_DIR/bin/python -m pip install 'datasets==3.6.0'
$VENV_DIR/bin/python -m pip install --force-reinstall --no-deps \
  'numpy==1.26.4' 'pyarrow==18.1.0'
$VENV_DIR/bin/llamafactory-cli train -h
```

## 2. 下载 / 定位模型

```bash
export MODEL_SOURCE=hf          # 或 modelscope
export MODEL_ID=Qwen/Qwen2.5-7B-Instruct
export MODEL_DIR=/data/llamafactory_cloud/models/Qwen2.5-7B-Instruct
export HF_ENDPOINT=https://hf-mirror.com    # 国内加速
bash download_model.sh --dry-run   # 先看将执行的命令与参数（不下载、不建目录）
bash download_model.sh
```

- `INCLUDE_PATTERNS` 是 bash **数组**（`("*.json" "*.safetensors" ...)`），调用处用
  `"${INCLUDE_PATTERNS[@]}"` 逐项传参，不会被当前目录下的同名文件展开。
- 已就绪目录自动跳过（校验 `config.json` + tokenizer + `*.safetensors`）。
- **模型分支按源区分**：HuggingFace 的 Qwen 仓库用 `main`，ModelScope 的 Qwen 仓库用 `master`。
  `MODEL_REVISION` 留空会自动选；手工设置时，ModelScope 不要写 `main`。

## 3. 数据准备（Step 1 产物，已生成）

```bash
export DATA_DIR=/data/llamafactory_cloud/data
mkdir -p "$DATA_DIR"
cp /data/llamafactory_data/contract_{train,val,test}.jsonl "$DATA_DIR"/
cp dataset_info.json "$DATA_DIR"/
```

`dataset_info.json`：`formatting: alpaca`，列映射 `prompt/query/response → instruction/input/output`；
`instruction` 为固定审查指令（自包含，不含任何内部文档名/版本号），`input` 为整份合同，
`output` 为字符串化的七字段审查报告 JSON。

本轮 instruction 约定：条款本身有编号时输出 `clause_id`；条款无编号时省略该键，不输出空字符串。
评测 schema 按此规则校验，`clause_id` 一旦出现就必须是非空字符串。
转换报告见 `../llamafactory_data/conversion_report.md`（计数 2000/500/500、样例、校验）。

需要在服务器上重转（源数据只读）：

```bash
python convert_to_llamafactory.py --src-dir "$CONTRACT_V1_DIR" \
  --out-dir "$DATA_DIR" --report-dir "$WORKDIR/logs/convert"
```

## 4. token 长度实测（按 chat 模板计数）

```bash
source "$VENV_DIR/bin/activate"
python check_token_length.py --data-dir "$DATA_DIR" --model-dir "$MODEL_DIR" \
  --report-json "$WORKDIR/logs/token_length.json"
```

- 计数口径 = LLaMA Factory 实际编码方式：`prompt`（qwen 模板：默认 system + user + assistant 起始符）
  + `target`（response + `<|im_end|>`），不再是纯文本字符数。
- 输出 min/median/p95/max 与 4096/6144/8192… 下的截断率；默认 `cutoff_len: 6144`，
  若实测 max 逼近该值请上调到 8192 并记录实验笔记。

## 5. prompt 一致性断言（**训练前必跑**）

训练与评测的 prompt 必须逐 token 一致，否则指标无意义。服务器上执行：

```bash
python check_prompt_consistency.py --data-dir "$DATA_DIR" --dataset contract_train \
  --model-dir "$MODEL_DIR" --index 0 --dump-json "$WORKDIR/logs/prompt_consistency.json"
echo "exit=$?"
# 0 = PASS（逐 token 一致）
# 1 = FAIL（训练/评测错位，禁止开训）
# 3 = 未安装 LLaMA Factory（或 transformers 等依赖缺失）→ SKIP，**不算通过**，必须先完成第 1 步安装
```

可选比对验证集一侧（走 `eval_dataset`）：

```bash
python check_prompt_consistency.py --split eval --eval-dataset contract_val \
  --data-dir "$DATA_DIR" --model-dir "$MODEL_DIR" --index 0
```

它用 LLaMA Factory 自己的管线（`get_train_args → get_template_and_fix_tokenizer →
get_dataset(..., stage="sft", tokenizer=tokenizer)`）dump 一条样本的真实训练 `input_ids`，
与 `prompt_utils.build_prompt()` 的结果逐位比对，首个差异位置会打印出来。
当前 main 的 `get_dataset` 需要显式传 `tokenizer`；脚本用 `inspect.signature` 兼容旧版签名，
并在返回 `DatasetModule` 时明确取 `train_dataset`（`--split eval` 取 `eval_dataset`）。
失败时按提示排查：Alpaca 拼接换行、system 是否与 qwen 模板默认值一致、模板是否为 `qwen`、
是否绕过了 `prompt_utils.build_prompt`。

> 打包阶段本地未安装 LLaMA Factory，本脚本的结论只能在服务器上产生；
> 服务器端已于 2026-12-26 完成实测：`prompt_consistency.json` 为 `identical=true`，训练与评测 prompt 均为 1537 tokens。

## 6. 渲染配置 + 冒烟训练

```bash
export MODEL_DIR=/data/llamafactory_cloud/models/Qwen2.5-7B-Instruct
export DATA_DIR=/data/llamafactory_cloud/data
export OUTPUT_DIR=/data/llamafactory_cloud/saves/qwen2.5-7b/lora/sft
mkdir -p "$OUTPUT_DIR" "$WORKDIR/run"

sed -e "s#__MODEL_DIR__#${MODEL_DIR}#g" \
    -e "s#__DATA_DIR__#${DATA_DIR}#g" \
    -e "s#__OUTPUT_DIR__#${OUTPUT_DIR}#g" \
    train_contract.yaml > "$WORKDIR/run/train_contract.local.yaml"

# 冒烟：20 条，确认数据/量化/模板/显存正常
sed -e 's#^max_samples:.*#max_samples: 20#' -e 's#^save_steps:.*#save_steps: 20#' \
    "$WORKDIR/run/train_contract.local.yaml" > "$WORKDIR/run/train_smoke.yaml"
llamafactory-cli train "$WORKDIR/run/train_smoke.yaml" 2>&1 | tee "$WORKDIR/logs/train_smoke.log"
```

冒烟判据：loss 有正常数值、无 OOM、无模板/字段报错、`dev loss` 可打印。

## 7. 正式训练

```bash
export CUDA_VISIBLE_DEVICES=0     # 多卡写 0,1,2,3
llamafactory-cli train "$WORKDIR/run/train_contract.local.yaml" 2>&1 | tee "$WORKDIR/logs/train.log"
```

- 步数：2000 条 ÷（bs 1 × accum 16）= 125 step/epoch，2 epoch ≈ **250 step**；
  `save_steps`/`eval_steps` 均为 **50**（约 5 次保存 + 5 次评估，原来 500 在 250 步内不会触发）。
- 字段名：`eval_strategy` 为新版写法，旧版为 `evaluation_strategy`；
  报 `unexpected keyword argument 'eval_strategy'` 时改用后者（YAML 内已注释说明）。
- 训练 YAML 不含 `max_new_tokens`（训练只算 loss）；生成长度只在评测/推理控制。
- `eval_dataset` 用 val 选模型，test 只在最终一次性评测。

## 8. 评测（先 20 条测速，再全量 500）

完整基础模型评测可直接使用统一入口。它会重新加载 `.env`、激活项目 venv、检查关键路径，
并把结果写入带时间戳的 `logs/base_eval_*` 目录：

```bash
bash run_eval.sh
```

下面的逐条命令用于需要自定义测速条数、batch 或生成长度的场景。

```bash
source "$VENV_DIR/bin/activate"
export MODEL_DIR=/data/llamafactory_cloud/models/Qwen2.5-7B-Instruct
export OUTPUT_DIR=/data/llamafactory_cloud/saves/qwen2.5-7b/lora/sft

# 8.1 测速：20 条（默认 --limit 20），记录 s/条 与 tok/s
python eval_contract.py --data-dir "$DATA_DIR" --split test \
  --model-dir "$MODEL_DIR" --adapter-dir "$OUTPUT_DIR" --also-base \
  --limit 20 --batch-size 1 --max-new-tokens 2560 \
  --out-json "$WORKDIR/logs/eval_test20.json"

# 8.2 按测速结果决定全量参数（示例：显存允许则 batch-size 2，或压 max-new-tokens 到 2048）
python eval_contract.py --data-dir "$DATA_DIR" --split test \
  --model-dir "$MODEL_DIR" --adapter-dir "$OUTPUT_DIR" --also-base \
  --limit 0 --batch-size 1 --max-new-tokens 2560 \
  --out-json "$WORKDIR/logs/eval_test.json" --out-md "$WORKDIR/logs/eval_test.md"
```

指标（定义见脚本 docstring）：

| 指标 | 含义 |
| --- | --- |
| `json_valid_rate` / `schema_ok_rate` | 可解析 JSON / 七字段齐全+类型+枚举+evidence 原文子串 |
| `evidence_rate` / `evidence_rate_conditional` / `evidence_exact_rate` | 样本级全体 / 仅非空预测样本 / item 级精确子串率 |
| `risk_items_lenient.f1` | 命中 = clause_id 精确 **或** evidence 3-gram IoU ≥ 0.5 |
| `risk_items_strict.f1` | lenient 命中且 clause_type、risk_level 都一致 |
| `clause_id_match_rate` | 预测项 clause_id 落在金标集合内的比例 |
| `high_risk_recall` | 金标高风险的召回 |
| `overall_risk_accuracy` / `_macro_f1` | 整体风险三分类 |
| `missing_clauses_prf` / `_exact_match` | 缺失条款集合 P/R/F1 与完全一致率 |
| `empty_output_rate` / `speed.*` | 空输出比例；耗时、样本/秒、token/秒 |

## 9. 单条推理入口

```bash
python infer_contract.py --contract-file /path/to/contract.txt --prompt-only     # 只看 prompt
python infer_contract.py --contract-file /path/to/contract.txt \
  --model-dir "$MODEL_DIR" --adapter-dir "$OUTPUT_DIR" --out-json /tmp/pred.json
python infer_contract.py --data-dir "$DATA_DIR" --split test --index 0 \
  --model-dir "$MODEL_DIR" --adapter-dir "$OUTPUT_DIR" --show-gold
```

## 10. 产物与记录

| 产物 | 位置 |
| --- | --- |
| 环境报告 | `logs/env_report.txt` |
| 转换报告 | `../llamafactory_data/conversion_report.md` |
| token 长度实测 | `logs/token_length.json` |
| prompt 一致性断言 | `logs/prompt_consistency.json` |
| 训练日志 | `logs/train.log` |
| LoRA 适配器 | `$OUTPUT_DIR` |
| 评测指标 | `logs/eval_test20.json` / `logs/eval_test.json` / `logs/eval_test.md` |

复现要求：固定 `seed: 20261224`、`LF_REF` + `git rev-parse HEAD`（见 `env_report.txt`）、数据 sha256
（`conversion_validation.json`）、tokenizer 版本、`cutoff_len` 实测结论、评测耗时。

## 11. 文件清单

| 文件 | 作用 |
| --- | --- |
| `setup_llamafactory.sh` | 环境检查（Python >= 3.11、LF_REF 必填锁定）+ venv + LLaMA Factory + torch/metrics + bitsandbytes + 环境报告 |
| `download_model.sh` | 下载/定位 Qwen2.5-7B-Instruct（HF 或 ModelScope，支持 `--dry-run`） |
| `run_eval.sh` | 自动加载 `.env` 并运行完整基础模型 test 500 评测，结果写入 `logs/base_eval_*` |
| `train_contract.yaml` | QLoRA SFT 配置（r16/a32/all、4bit、cutoff 6144、bs1×ga16、lr2e-4、2ep、save/eval 50） |
| `dataset_info.json` | 注册 contract_train/val/test（alpaca，instruction/input/output） |
| `prompt_utils.py` | **唯一** prompt 构造源（Alpaca + qwen 模板，含模板默认 system） |
| `check_prompt_consistency.py` | 服务器端断言训练输入与 eval prompt 逐 token 一致（0=PASS，1=FAIL，**3=未安装、不算通过**） |
| `convert_to_llamafactory.py` | V1 jsonl → Alpaca（含校验与报告） |
| `check_token_length.py` | 按 chat 模板统计长度，决定 cutoff_len |
| `eval_contract.py` | base vs LoRA 评测（--limit 先测速、batch、耗时、strict/lenient 指标） |
| `infer_contract.py` | 单条合同推理入口 |
| `env.example` | 环境变量样例 |
| `manifest.json` | 文件清单 + sha256 |

## 12. 本地已做 / 服务器端验证

打包阶段本地已做：数据转换（2000/500/500）、`bash -n`、`py_compile`、YAML/JSON 解析、manifest sha256、打包。

服务器端已于 2026-12-26 完成：安装 LLaMA Factory、下载权重、token 实测、prompt 一致性断言、
冒烟训练、正式训练、评测与推理；结果见 `manifest.json` 的 `post_training_verification`。

## 13. 配套：vLLM 部署包（独立环境）

在线推理使用单独的 `vllm_deploy_bundle.zip`，建议解压到同一根目录下，并与本训练包保持环境隔离。
训练依赖仍在 `$VENV_DIR`；vLLM 使用独立 conda env 或 `venv_vllm/`，不得向训练 venv 或 conda base 安装。

默认监听 `127.0.0.1`。对外监听时必须设置 `VLLM_API_KEY`，公网服务还需要反向代理、HTTPS、防火墙、
系统进程守护与日志轮转。训练和推理不要同时占用同一张 GPU。
