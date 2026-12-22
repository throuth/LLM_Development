# 工程骨架与依赖规范（v0.1 草案）

> 项目：LLM_Development —— 法律合同审查大模型微调
> 模型路线：Qwen2.5-7B-Instruct + QLoRA（4bit NF4 + LoRA）
> 文档状态：**待评审（Draft）**，评审通过后合入仓库 `docs/architecture/engineering-skeleton.md`
> 归属：架构师维护；算法侧与全栈侧对 §4 数据契约、§5 服务契约、§7 边界有否决权
> 前置事实：仓库当前仅 `README.md` 一个占位文件，无依赖清单、无构建/测试/CI 配置；本文档中的所有技术选择均为**显式决策**，不是仓库既有约定

---

## 1. 范围与非目标

**本文档定义**

1. 仓库目录结构与命名规范（含数据、权重、产物的忽略规则）
2. Python / CUDA / 训练栈的依赖基线与版本策略
3. README 需要补充的运行与复现说明大纲
4. 算法工程师与全栈工程师的文件边界、数据契约、服务契约与变更流程

**非目标（本期不做，避免过度设计）**

- 不做多模型、多任务的插件化抽象；当前只有一个「合同审查」任务
- 不做分布式训练框架封装（单机单卡/单机多卡由 `accelerate` 直接覆盖）
- 不做在线特征库、数据标注平台、前端页面
- 不引入 MLflow/W&B 等平台依赖作为硬依赖（先用本地 + TensorBoard，日志接口留好扩展点）

---

## 2. 目标场景与关键约束

| 维度 | 约束 | 对架构的影响 |
| --- | --- | --- |
| 任务 | 输入合同全文（数千至上万字），输出结构化审查结论（条款定位 + 风险等级 + 问题 + 修改建议 + 依据） | 需要长上下文（≥4096 token）、结构化输出约束、span 对齐 |
| 基座 | Qwen2.5-7B-Instruct，中文能力强、开源可商用许可需法务确认 | 使用官方 chat template，不自造模板 |
| 训练 | QLoRA，单卡 24GB 可跑（r=32，seq=4096） | 4bit 量化加载 + gradient checkpointing + paged optimizer 为默认配置 |
| 数据 | 合同涉及商业秘密与个人信息，**不可入库、不可外传** | 数据目录与权重目录强制 gitignore；仓库只放脱敏样例与 manifest |
| 交付 | 先内测（HF + PEFT 热加载 adapter），再生产（合并权重 + 量化 + vLLM） | 推理与训练解耦，`inference/` 提供稳定门面；服务层不感知量化细节 |
| 合规 | 输出为辅助意见，需可追溯（哪条条款、哪个模型版本） | 响应体必须携带 `model_version` + `finding.span` |

---

## 3. 目录结构规范

### 3.1 目标结构

```
LLM_Development/
├── README.md                      # 项目门面，结构见 §6
├── pyproject.toml                 # 唯一依赖与工具配置入口（见 §4.3 草案）
├── uv.lock                        # ✅ 必须提交，环境可复现的唯一依据
├── .python-version                # 3.11
├── .gitignore                     # 见 §3.4
├── .env.example                   # 环境变量样例（不含真实密钥/路径）
├── configs/                       # 纯声明式配置，禁止写业务代码
│   ├── data/
│   │   └── prepare_contract_sft.yaml
│   ├── train/
│   │   └── qlora_qwen25_7b.yaml
│   ├── eval/
│   │   └── eval_contract.yaml
│   └── serve/
│       └── api.yaml
├── src/llmdev/                    # 唯一 Python 包，命名与仓库同名，避免多任务扩张后改名
│   ├── __init__.py                # 只放 __version__
│   ├── cli.py                     # 所有命令行入口在此注册（console_scripts: llmdev）
│   ├── common/                    # 跨层基础设施，禁止反向依赖业务模块
│   │   ├── config.py              # YAML→pydantic 加载、变量插值、严格校验
│   │   ├── logging.py
│   │   ├── paths.py               # 目录约定常量 + 环境变量覆盖
│   │   └── seed.py                # 统一随机性设置
│   ├── contracts/                 # ★ 唯一真源：请求/响应/数据 schema（双方共享）
│   │   ├── review.py              # ReviewRequest / ReviewResult / ClauseFinding
│   │   ├── dataset.py             # SFTRecord / 标注字段枚举
│   │   └── export_json_schema.py  # 导出 schema 供全栈侧生成 TS 类型
│   ├── data/                      # 【算法】数据管线
│   │   ├── prepare.py             # raw → interim → processed 编排
│   │   ├── normalize.py           # 编码/空白/条款切分归一
│   │   ├── dedup.py
│   │   ├── split.py               # 按合同 id 分组切分，防泄漏
│   │   └── validate.py            # jsonschema 校验 + 统计
│   ├── train/                     # 【算法】训练
│   │   ├── qlora.py               # 主训练脚本（config 驱动）
│   │   ├── collator.py            # chat template + label mask
│   │   └── callbacks.py           # run.json 落盘、显存/吞吐记录
│   ├── eval/                      # 【算法】评测
│   │   ├── run_eval.py
│   │   ├── metrics/               # json_valid_rate / clause_recall / span_iou ...
│   │   └── report.py              # 生成 markdown 报告到 outputs/
│   ├── inference/                 # 【算法】推理门面，被 serve 调用
│   │   ├── engine.py              # ReviewEngine：load / review / stream / health
│   │   ├── prompts/               # 带版本号的 prompt 模板（prompt_version 进响应体）
│   │   └── postprocess.py         # 模型输出 → ReviewResult（含 JSON 修复）
│   └── serve/                     # 【全栈】HTTP 层
│       ├── app.py                 # FastAPI 实例、生命周期、异常处理器
│       ├── routes.py              # /v1/* 路由
│       ├── middleware.py          # request_id、超时、限流、鉴权
│       └── settings.py            # 服务侧配置（读 configs/serve/api.yaml + env）
├── scripts/                       # 薄壳脚本：只做编排与参数传递，不含业务逻辑
│   ├── setup_env.sh
│   ├── prepare_data.sh
│   ├── train_qlora.sh
│   ├── run_eval.sh
│   └── serve.sh
├── tests/
│   ├── conftest.py
│   ├── fixtures/                  # 极小脱敏样例（≤20 条）、mock 模型桩
│   ├── unit/                      # CPU 可跑，无网络、无 GPU、无真实权重
│   └── integration/               # 标记 gpu / slow，默认不执行
├── data/                          # ⛔ 不入库（见 §3.4）
│   ├── samples/                   # ✅ 入库：脱敏样例，≤100 条
│   ├── manifests/                 # ✅ 入库：数据集清单（sha256、条数、版本）
│   ├── raw/                       # 原始合同，按来源与日期分目录
│   ├── interim/                   # 清洗中间态，可重建
│   └── processed/sft/             # train.jsonl / val.jsonl / test.jsonl
├── artifacts/                     # ⛔ 交付物：merged 权重、量化模型、导出的 json schema
├── outputs/                       # ⛔ 实验产物：checkpoint、adapter、日志、评测报告
├── deploy/
│   ├── Dockerfile                 # 服务镜像（不含训练依赖）
│   ├── docker-compose.yml
│   └── k8s/                       # 上线阶段再补
└── docs/
    ├── architecture/
    │   ├── overview.md            # 系统分层与数据流
    │   ├── engineering-skeleton.md  # 本文档
    │   ├── data-contract.md       # 数据契约（算法侧落地）
    │   ├── api-contract.md        # 服务契约（全栈侧落地）
    │   └── adr/ADR-000N-*.md      # 决策记录
    ├── guides/                    # 复现指南、排障手册
    └── reports/                   # 评测报告（可入库的结论，不含数据）
```

### 3.2 落位规则（新增文件时先查这张表）

| 文件类型 | 落位 | 判定标准 |
| --- | --- | --- |
| 可复用的业务逻辑 | `src/llmdev/<层>/` | 被两处以上调用，或需要单测 |
| 一次性数据转换/运维命令 | `scripts/` | 只做 `llmdev xxx` 的参数编排，≤30 行 |
| 超参、路径、开关 | `configs/<stage>/<name>.yaml` | 任何数字都不许写死在 `.py` 里 |
| 样例数据 | `data/samples/` | 已脱敏、≤100 条、体积 <2MB |
| 测试 | `tests/` | 单测不得依赖 GPU/网络/真实权重 |
| 结论性报告 | `docs/reports/` | 不含原始合同文本 |
| 临时试验 | `outputs/scratch/` | 一律不入库 |

### 3.3 命名规范

- **Python**：模块 `snake_case`，类 `PascalCase`，常量 `UPPER_SNAKE`；一个文件一个职责；禁止 `utils.py` 万能垃圾桶，按主题拆分（`normalize.py` / `dedup.py`）。
- **配置**：`<stage>_<任务或模型规模>.yaml`，如 `qlora_qwen25_7b.yaml`；实验名由配置里的 `run.name` 派生，不手工命名产物目录。
- **数据集**：`<domain>_<task>_<split>_v<MAJOR.MINOR.PATCH>.jsonl`，如 `contract_review_sft_train_v1.0.0.jsonl`；`processed/sft/train.jsonl` 作为稳定别名，由 `data/manifests/dataset.json` 指向具体版本。
- **实验目录**：`outputs/<YYYYMMDD-HHMM>_<config 名>_<git 短 sha>/`，内含 `run.json`（配置快照、包版本、数据 sha256、GPU 型号、耗时）。
- **测试**：`tests/unit/test_<模块名>.py`、`tests/integration/test_<场景>.py`。
- **prompt 模板**：`inference/prompts/contract_review_v1.md`，版本号写入响应体，模板改动必须 bump 版本。

配置插值语法统一为两种，由 `common/config.py` 负责解析，其余写法一律拒绝：`${section.key}`（引用同文件其它字段，如 `${run.name}`）、`${oc.env:VAR,default}`（环境变量，缺省值必填）。禁止在 YAML 里写机器绝对路径。

### 3.4 忽略规则（数据与权重不入库）

原则三条：

1. **数据本体与模型权重永不入库**，仓库只保存「如何得到它们」的清单与脚本；
2. **客户合同原文、含当事人信息的任何中间产物**既不入库也不进 issue/PR/日志；
3. **锁文件与 manifest 例外**，必须入库，它们是复现的锚点。

`.gitignore` 关键规则：

```gitignore
# ---- 数据 ----
/data/raw/
/data/interim/
/data/processed/
/data/scratch/
!data/samples/
!data/manifests/
!data/README.md

# ---- 模型权重与训练产物 ----
/outputs/
/artifacts/
*.safetensors
*.bin
*.pt
*.pth
*.ckpt
*.gguf
*.onnx

# ---- 训练/推理运行时 ----
runs/
wandb/
mlruns/
lightning_logs/
*.tfevents.*
*.log

# ---- 环境与密钥 ----
.env
.venv/
*.pem
secrets/
```

权重获取方式：基座模型从 Hugging Face 缓存或内网模型盘读取，路径由环境变量 `LLMDEV_MODEL_DIR`（默认 `./models`，该目录同样忽略）统一提供，禁止在代码里写死绝对路径。生产交付物（merged/量化权重）放对象存储或模型盘，`artifacts/` 仅作本地暂存。

---

## 4. 依赖与环境基线

### 4.1 版本策略（三层）

| 层 | 对象 | 策略 |
| --- | --- | --- |
| 锁定层 | `uv.lock`、torch 小版本、CUDA wheel 变体 | 精确锁死，**禁止手改**，只由 `uv` 生成；换机器必须用同一 lock |
| 区间层 | transformers / peft / bitsandbytes / datasets / accelerate / pydantic | 兼容区间 `>=x,<y`（不含下一个破坏性版本），每季度例行升级并跑冒烟 + 评测回归 |
| 实验层 | flash-attn、vllm、trl、量化工具链 | 放 optional extra 或独立 requirements，失败不得阻塞主训练链路 |

升级规则：任何跨主版本变更（如 transformers 4→5、torch 2→3）必须单独提 ADR 并附评测对比；`transformers>=4.37` 是 Qwen2.5 的硬底线。

### 4.2 环境基线

| 项 | 基线 | 理由 |
| --- | --- | --- |
| Python | **3.11**（`>=3.11,<3.12`） | torch / bnb / vllm 的 wheel 覆盖最完整；3.12 在部分 CUDA 生态仍有缺口 |
| 包管理 | **uv**（`>=0.5`） | 解析快、lock 可复现、支持 PEP 735 dependency-groups；pip 仅作兜底 |
| CUDA | **cu124** wheel，驱动 ≥550（535 可前向兼容） | A100 / L40S / 4090 通用；不使用系统 CUDA toolkit 编译（除 flash-attn） |
| PyTorch | `>=2.5,<2.7`，基线锁 2.5.1+cu124 | QLoRA + bf16 + paged optimizer 稳定组合 |
| 显存 | 单卡 24GB 可跑 7B QLoRA（r=32, seq=4096, bs=2, ga=8）；16GB 需降 seq 或 r | 见 §4.4 配置默认值 |
| 基础镜像 | `nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04`（训练）/ `runtime`（服务） | 训练期 flash-attn 需 nvcc |

安装命令（写进 README 与 `scripts/setup_env.sh`）：

```bash
uv python install 3.11
uv sync --extra ml --extra serve --group dev      # 训练+评测+服务+开发工具
uv sync --extra serve --group dev                 # 仅服务侧开发（不拉 torch 训练栈）
```

### 4.3 依赖基线（`pyproject.toml` 草案见同目录文件）

| 依赖 | 约束 | 归属 | 说明 |
| --- | --- | --- | --- |
| pydantic / pydantic-settings | `>=2.7,<3` | base | schema 与配置校验，contracts 依赖它 |
| pyyaml | `>=6.0,<7` | base | 配置加载 |
| jsonschema | `>=4.22,<5` | base | 数据与输出校验 |
| torch | `>=2.5,<2.7`（cu124 索引） | extra `ml` | 见 §4.2 |
| transformers | `>=4.46,<4.50` | extra `ml` | Qwen2.5 支持 + chat template |
| datasets | `>=3.2,<4` | extra `ml` | 流式加载，避免全量入内存 |
| accelerate | `>=1.0,<2` | extra `ml` | 单机多卡 + 混合精度 |
| peft | `>=0.14,<0.16` | extra `ml` | LoRA / adapter 热加载 |
| bitsandbytes | `>=0.45,<0.47` | extra `ml` | NF4 量化 + paged optimizer |
| trl | `>=0.13,<0.17` | extra `ml` | 阶段二 DPO/偏好优化备用 |
| safetensors / sentencepiece | `>=0.4,<1` / `>=0.2,<1` | extra `ml` | 权重读写、tokenizer |
| fastapi / uvicorn / sse-starlette | `>=0.115` / `>=0.30` / `>=2.1` | extra `serve` | HTTP + SSE 流式 |
| flash-attn | `>=2.6,<3`（Linux） | extra `flash` | 可选加速，编译失败回退 `sdpa` |
| vllm | 独立安装，不入 lock 主链 | extra/独立 | 上线阶段评估，需独立 ADR |
| pytest / pytest-cov / pytest-timeout | `>=8` / `>=5` / `>=2.3` | group `dev` | 单测基线 |
| ruff / mypy / pre-commit | `>=0.7` / `>=1.11` / `>=3.8` | group `dev` | 静态检查 |

### 4.4 训练默认值（与依赖强相关，写死在配置而非代码）

`configs/train/qlora_qwen25_7b.yaml` 的默认组合：4bit NF4 + double quant + bf16 计算、LoRA r=32/alpha=64/dropout=0.05、7 个投影层全覆盖、`gradient_checkpointing=True`、`optim=paged_adamw_8bit`、`bf16=True`、`max_seq_length=4096`、`per_device_train_batch_size=2` + `gradient_accumulation_steps=8`。24GB 卡上 OOM 的调参顺序固定为：降 `max_seq_length` → 降 batch → 降 `lora.r`，**不许**先关 gradient checkpointing。

---

## 5. 接口契约

### 5.1 数据契约（SFT 样本）

文件：JSONL，一行一条，UTF-8。定义在 `src/llmdev/contracts/dataset.py`，由 `data/validate.py` 强校验。

```json
{
  "id": "contract-000123#clause-07",
  "contract_id": "contract-000123",
  "messages": [
    {"role": "system", "content": "你是法律合同审查助手……"},
    {"role": "user", "content": "<合同条款原文或全文>"},
    {"role": "assistant", "content": "{\"findings\":[{\"clause_type\":\"liability\",\"risk_level\":\"high\",\"span\":{\"start\":120,\"end\":268},\"issue\":\"……\",\"suggestion\":\"……\",\"legal_basis\":\"民法典第585条\"}]}"}
  ],
  "meta": {
    "task": "contract_review",
    "lang": "zh",
    "split": "train",
    "prompt_version": "contract_review_v1",
    "source": "internal-redacted",
    "reviewer": "legal-01",
    "created_at": "2026-01-01"
  }
}
```

硬性约束：

- `assistant.content` 必须是**合法 JSON 字符串**（评测第一指标就是 `json_valid_rate`），字段集合由 `contracts/review.py` 的 `ClauseFinding` 决定；
- `span` 是相对 `user.content` 的字符偏移，训练与推理必须用同一套切分逻辑，否则无法对齐；
- `contract_id` 用于分组切分，**同一合同的所有条款只能落在一个 split**，否则评测虚高；
- 任何字段新增都算契约变更（见 §7.3）。

### 5.2 服务契约（全栈 ↔ 算法）

算法侧实现 `src/llmdev/inference/engine.py` 的门面，全栈侧只依赖这个门面与 `contracts/`：

```python
class ReviewEngine:
    def load(self) -> None: ...
    def health(self) -> HealthStatus: ...
    def review(self, req: ReviewRequest) -> ReviewResult: ...
    def stream(self, req: ReviewRequest) -> Iterator[ReviewEvent]: ...
```

HTTP 端点（详细定义落 `docs/architecture/api-contract.md`）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthz` | 存活探针：`{"status":"ok","model_loaded":true,"model_version":"..."}` |
| GET | `/v1/models` | 当前加载的基座 / adapter / prompt 版本 |
| POST | `/v1/review` | 同步审查，超时上限由配置给（默认 60s） |
| POST | `/v1/review:stream` | SSE 流式，事件 `finding` / `summary` / `done` / `error` |
| GET | `/metrics` | Prometheus 指标（QPS、P95 延迟、OOM 次数） |

请求/响应要点：请求含 `contract_id`、`text`、`task`、`options`；响应必须含 `request_id`、`model_version`、`prompt_version`、`findings[]`、`usage{latency_ms, tokens}`。错误码统一：`400 invalid_request`、`413 text_too_long`、`422 schema_violation`、`429 rate_limited`、`503 model_unavailable`、`504 timeout`。

---

## 6. README 需要补充的运行与复现说明大纲

现有 README 只有两行，按下面顺序补，**每节都要能独立跑通**，命令必须真实可执行：

1. **项目简介与能力边界**：做什么（条款风险识别 + 修改建议）、不做什么（不替代律师、不生成法律意见书）；一句话说明当前模型版本与效果区间。
2. **TL;DR 快速开始**：5 行命令走通「装环境 → 下样例数据 → 推理一次」。
3. **环境要求**：Python 3.11、uv 版本、CUDA 驱动 ≥550、单卡显存要求、磁盘占用（基座 ~15GB + 4bit ~6GB）。
4. **安装**：`uv sync` 各 extra 组合的含义与适用人群；纯 CPU 开发者的降级命令；flash-attn 编译失败的兜底说明。
5. **数据准备**：数据放哪（`data/raw/...`）、格式指向 §5.1、`scripts/prepare_data.sh --config configs/data/prepare_contract_sft.yaml` 的用法、脱敏与合规红线、样例文件位置。
6. **训练**：一条命令 + 期望显存/吞吐区间 + 产物落点（`outputs/<run>/adapter`）+ `run.json` 字段说明；中断续训怎么写。
7. **评测**：指标定义（`json_valid_rate`、`clause_type_macro_f1`、`risk_level_acc`、`span_iou@0.5`）+ 报告生成位置 + 与基线模型对比的口径。
8. **推理与服务**：本地单条推理命令、`scripts/serve.sh` 启动 API、`curl` 示例、接口文档指向 `docs/architecture/api-contract.md`。
9. **目录结构**：一张精简树 + 指向本文档。
10. **复现实验**：`uv.lock` + `run.json` + `data/manifests/*.json` 三者如何还原一次实验；随机种子策略；结果允许的波动范围。
11. **常见问题**：OOM、CUDA 版本不匹配、tokenizer padding 告警、chat template 不匹配、SSE 客户端缓冲。
12. **贡献与协作**：分支命名、PR 检查项、文件边界指向 §7。
13. **许可证与合规**：基座与数据的许可状态、合同数据保密要求、模型输出免责声明。

---

## 7. 团队文件边界与接口约定

### 7.1 归属（谁改哪里）

| 路径 | 归属 | 规则 |
| --- | --- | --- |
| `src/llmdev/{data,train,eval,inference}/` | **LLM 算法工程师** | 全栈侧不得直接修改；`inference/engine.py` 的公开方法是冻结接口 |
| `configs/{data,train,eval}/` | **LLM 算法工程师** | 新增字段需同步 `core/config.py` 的 pydantic 模型 |
| `src/llmdev/{serve}/`、`deploy/`、`configs/serve/` | **全栈工程师** | 算法侧不写路由与部署清单 |
| `src/llmdev/contracts/` | **共享，双人 review** | 唯一真源，任何字段变更需双方 approve |
| `pyproject.toml`、`uv.lock`、`.gitignore`、CI | **架构师** | 加依赖走 PR，说明用途与体积影响 |
| `README.md`、`docs/architecture/` | **架构师**（各角色补自己小节） | 结构与大纲由架构师维护 |
| `tests/` | 各层自测 | `unit/` 必须 CPU 可跑；`integration/` 标记 `gpu`/`slow` |

### 7.2 依赖方向（硬约束，评审必查）

```
serve  ──►  inference  ──►  contracts
  │             │              ▲
  └─────────────┴──► common ───┘
train / eval / data ──► contracts, common
```

- 禁止 `serve` import `train`/`data`；禁止 `data` import `inference`/`serve`；
- 禁止 `common` import 任何业务模块；
- 跨层数据只能用 `contracts/` 里的 pydantic 模型传递，不允许传裸 dict 或 transformers 的 BatchEncoding；
- 配置只能通过 `common/config.py` 加载，禁止 `os.environ` 散落读取。

### 7.3 变更流程（避免接口漂移）

1. **改契约字段** → 先改 `contracts/`，跑 `python -m llmdev.contracts.export_json_schema` 导出 schema，附 diff 给全栈侧确认，bump `schema_version`；
2. **改数据格式** → 提升 `dataset_version`（语义化），旧版本保留在 `data/manifests/` 可追溯，不允许原地覆盖 `processed/` 文件；
3. **改 prompt 模板** → 提升 `prompt_version`，评测必须用新版本重跑基线，否则指标不可比；
4. **升级依赖** → 附冒烟测试 + 一次小规模评测对比，跨主版本额外提 ADR；
5. **新增端点/字段** → 只增不改（旧字段保留至少一个版本），路径版本号 `/v1` 在破坏性变更时升为 `/v2`。

### 7.4 联调方式

- 全栈侧无 GPU 时用 `tests/fixtures/mock_engine.py` 提供的假引擎（返回固定 `ReviewResult`）跑通接口，不阻塞算法侧训练；
- 算法侧交付物 = `outputs/<run>/adapter` + `run.json` + 评测报告，全栈侧按 `configs/serve/api.yaml` 中的 `model.adapter_path` 加载，无需改代码；
- 双方以 `docs/architecture/api-contract.md` 为唯一验收依据。

---

## 8. CI 与质量门禁（基线草案）

GitHub Actions，两段式：

- **PR 必跑（CPU，<5 分钟）**：`ruff check` + `ruff format --check` + `mypy src/llmdev`（仅 `contracts/`、`common/` 严格）+ `pytest tests/unit`。
- **手动/标签触发（GPU runner）**：`pytest -m "gpu or slow"`、`scripts/train_qlora.sh --config configs/train/qlora_qwen25_7b.yaml --max-steps 20`（冒烟训练，验证依赖可用）。

```yaml
# .github/workflows/ci.yml（草案）
name: ci
on:
  pull_request:
  push:
    branches: [main]
jobs:
  lint-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true
      - run: uv python install 3.11
      - run: uv sync --extra serve --group dev
      - run: uv run ruff check .
      - run: uv run ruff format --check .
      - run: uv run mypy src/llmdev/contracts src/llmdev/common
      - run: uv run pytest tests/unit -q
```

---

## 9. 决策记录（本文档内嵌 ADR 摘要）

| 编号 | 决策 | 备选 | 理由 |
| --- | --- | --- | --- |
| ADR-0001 | 单包 `src/llmdev` + 分层目录，不拆多包 | 多包 monorepo | 单任务单团队，拆包只增加发布与版本负担 |
| ADR-0002 | uv + `uv.lock` 为唯一环境真源，cu124 固定 wheel | pip + requirements.txt / conda | lock 可复现、解析快；conda 与 vllm/torch 版本易冲突 |
| ADR-0003 | Python 3.11 锁定 | 3.10 / 3.12 | 训练栈 wheel 覆盖最全，3.12 生态缺口 |
| ADR-0004 | 数据结构与权重全部 gitignore，只入库 manifest + 脱敏样例 | git-lfs / DVC | 合同数据合规禁止入库；LFS 仍有泄露风险且拖慢 clone |
| ADR-0005 | 配置驱动（YAML + pydantic 校验），超参不入代码 | argparse 硬编码 | 实验可追溯、可 diff、可被服务侧复用 |
| ADR-0006 | 推理门面 `ReviewEngine` 与 HTTP 层分离，先 HF+PEFT 热加载，后评估 vLLM | 直接上 vLLM | 内测期迭代快；量化+合并权重需单独评测后再切换 |
| ADR-0007 | 结构化输出以 pydantic schema + JSON 校验为准，评测首看 `json_valid_rate` | 自由文本 + 后处理正则 | 合同审查必须可机器消费、可定位 |

后续独立 ADR 落 `docs/architecture/adr/`，编号顺延。

---

## 10. 落地顺序（结构先行）

1. 架构师：提交 `pyproject.toml`、`.gitignore`、`.python-version`、`configs/` 四份配置、本文档，README 按 §6 补到「安装 + 目录结构」两节；
2. 算法工程师：落 `contracts/dataset.py` + `data/manifests/` 样例 + `docs/architecture/data-contract.md`，跑通 `prepare → validate → 20 步冒烟训练`；
3. 全栈工程师：落 `contracts/review.py` 消费 + `serve/` 骨架 + `docs/architecture/api-contract.md`，用 mock 引擎打通 `/v1/review`；
4. 双方联调：真实 adapter 接入服务，冻结 `v1` 契约；
5. 架构师：CI 上线，评审首个训练 PR 是否遵守 §7.2 依赖方向。
