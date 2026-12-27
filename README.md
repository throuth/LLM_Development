# 法律合同审查助手（Legal Contract Review Assistant）

基于 **Qwen2.5-7B-Instruct + QLoRA** 的合同级结构化审查项目。

输入一份合同全文，输出固定七字段的 JSON 审查报告：

- `contract_type` / `contract_type_secondary`：合同主类型与次要类型
- `overall_risk`、`risk_items`：整体风险等级与逐条风险项
- 每个风险项必须给出合同原文逐字可检索的 `evidence`、`risk_reason` 与 `revision_suggestion`
- `missing_clauses`：缺失必备条款
- `summary`、`needs_human_review`：摘要与是否需人工复核

输出定位为律师复核前的结构化初稿，不替代律师判断。

> **仓库范围**：本仓库只包含使用手册、训练/评测/推理脚本与配置等源码。
> 训练/验证/测试数据集、模型权重、评测产物、真实合同样例、运行日志及内部文档均不纳入版本库。

## 仓库结构

```text
.
├── README.md                              # 本文件
├── deployment/
│   └── vllm_deploy/                       # 独立 vLLM 推理部署：脚本、配置模板、使用手册
│       ├── README-vllm.md                 # vLLM 部署与调用手册
│       ├── check_vllm_env.sh              # 环境只读体检
│       ├── setup_vllm_env.sh              # 创建独立 vLLM 环境
│       ├── serve_contract.sh              # 启动 OpenAI 兼容服务 + LoRA 热挂载
│       ├── review_contract.py             # 单份合同审查入口
│       ├── batch_review.py                # 批量审查与人工复核表生成
│       ├── smoke_vllm.py                  # 结构化输出冒烟
│       ├── merge_lora.py                  # LoRA 合并回退方案
│       ├── env.example                    # 环境变量样例
│       └── manifest.json                  # 文件清单与校验记录
├── training/
│   ├── llamafactory_cloud/                # 云训练脚本与配置源码（LLaMA Factory）
│   │   ├── README-server.md               # 服务器训练执行手册
│   │   ├── setup_llamafactory.sh          # 环境安装（支持复用 Conda PyTorch）
│   │   ├── download_model.sh              # 模型下载（HuggingFace / ModelScope）
│   │   ├── prompt_utils.py                # prompt 唯一真源
│   │   ├── train_contract.yaml            # QLoRA SFT 训练配置
│   │   ├── dataset_info.json              # LLaMA Factory 数据注册
│   │   ├── convert_to_llamafactory.py     # V1 数据转 Alpaca
│   │   ├── check_token_length.py          # token 长度实测
│   │   ├── check_prompt_consistency.py    # 训练/评测 prompt 一致性断言
│   │   ├── eval_contract.py               # 离线评测脚本
│   │   ├── infer_contract.py              # 单条推理 demo
│   │   ├── run_eval.sh                    # 评测统一入口
│   │   ├── env.example                    # 环境变量样例
│   │   └── manifest.json                  # 文件清单与校验记录
│   └── configs/                           # 冒烟与正式训练 YAML
├── docs/
│   ├── 03-环境依赖踩坑与修复-2026-12-25.md  # 依赖版本组合与修复记录
│   └── 04-基础模型评测手册.md               # 评测口径、流程与排障
└── tools/
    └── audit_project_data.py              # 数据与训练包一致性/泄漏审计（只读）
```

## 使用入口

### 1. 训练（云服务器）

按 [`training/llamafactory_cloud/README-server.md`](training/llamafactory_cloud/README-server.md) 执行：

```text
安装环境 → 下载/定位模型 → 准备数据 → token 实测 → prompt 一致性断言
→ 冒烟训练 → 正式训练 → 评测（先 20 条测速，再全量 500）→ 单条推理
```

要点：

- Python ≥ 3.11；`LF_REF` 必须填写已验证的 LLaMA Factory tag/commit（如 `v0.9.3`）。
- 脚本与模板里的路径均用 `.env` 变量控制，不依赖本机路径；`cp env.example .env` 后按需修改。
- 想复用服务器 Conda 环境已有 PyTorch，可设 `REUSE_CONDA_TORCH=1`。
- `training/configs/` 提供正式训练与冒烟训练 YAML。

### 2. 评测

按 [`docs/04-基础模型评测手册.md`](docs/04-基础模型评测手册.md) 执行。

- 训练、评测、推理共用同一段 instruction 与 qwen 模板拼接方式，prompt 只由 `training/llamafactory_cloud/prompt_utils.py` 生成。
- `test` 集冻结，只用于最终评测；模型选择使用 `val` 集。
- 评测脚本：`training/llamafactory_cloud/eval_contract.py`，统一入口：`run_eval.sh`。

### 3. 推理部署（vLLM）

按 [`deployment/vllm_deploy/README-vllm.md`](deployment/vllm_deploy/README-vllm.md) 执行：

```text
环境体检 → 创建独立 vLLM 环境 → 启动服务（LoRA 热挂载）
→ 健康检查 → 结构化冒烟 → 单份/批量合同审查
```

要点：

- vLLM 环境与训练环境物理隔离，禁止装进训练 venv 或 conda base。
- 默认只监听 `127.0.0.1`；设为 `0.0.0.0` 时必须配置 `VLLM_API_KEY`。
- 支持 `review_contract.py`（单份合同）、`batch_review.py`（批量域外验证）、`smoke_vllm.py`（冒烟）。
- 新版 `review_contract.py` 内置语义一致性警告（如 `risk_items` 与 `missing_clauses` 冲突、evidence 不在声明条款内等）。

### 4. 数据审计

```bash
python tools/audit_project_data.py
```

对原始数据包与训练包的 JSON 结构、字段/枚举、evidence 原文子串、跨包一致性、重复与泄漏进行只读扫描，并在 `reports/` 生成审计报告（报告目录本身不入库）。

## 关键设计

- **Prompt 单源**：`training/llamafactory_cloud/prompt_utils.py` 是训练、评测、推理的唯一 prompt 来源；训练前必须通过 `check_prompt_consistency.py` 的逐 token 一致性断言（退出码 0 = PASS，3 = 依赖缺失不算通过）。
- **QLoRA 4bit SFT**：`lora_rank=16`、`lora_alpha=32`、`target=all`、`cutoff_len=6144`，2 epoch。
- **Evidence 约束**：风险项的 `evidence` 必须是合同原文逐字子串，评测同时检查 `clause_id` 与 evidence 的归属条款。
- **推理隔离**：训练与推理使用独立 Python 环境，共享只读的数据与权重目录。

## 数据与模型

训练/验证/测试数据集、LoRA adapter 权重、评测结果与运行证据不随本仓库提供。

- 训练用数据须按 `training/llamafactory_cloud/dataset_info.json` 与 Alpaca 格式准备；
- 底座模型为公开的 `Qwen/Qwen2.5-7B-Instruct`；
- 评测前请按 `docs/04-基础模型评测手册.md` 校验数据行数与 SHA-256。

## 合规说明

- 合同数据涉及商业秘密与个人信息，禁止提交原始合同或任何含当事人信息的中间产物。
- `.env`、权重、日志与密钥均通过 `.gitignore` 排除；仓库中只保留 `env.example` 等模板。
- 模型输出仅作为律师复核前的辅助初稿，不构成法律意见。
