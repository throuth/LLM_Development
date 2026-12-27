# vLLM 部署环境包（合同审查推理服务）

与 `llamafactory_cloud/`（训练环境）**物理隔离**的第二套环境：只做推理服务，不参与训练。
本包只含脚本与文档：不安装、不启动、不下载权重。

```
vllm_deploy/
├── check_vllm_env.sh      只读体检：conda / Python / GPU / CUDA / 磁盘 / 已有 env / 隔离结论
├── setup_vllm_env.sh      创建独立 env，安装精确版本 vllm（VLLM_VERSION 必填且校验一致）
├── serve_contract.sh      vllm serve：OpenAI 兼容服务 + LoRA 热挂载（含 --dry-run、密钥脱敏）
├── review_contract.py     正常合同审查入口：读取合同→调用 API→校验→打印并保存报告
├── merge_lora.py          （可选回退）PEFT 合并 adapter → 完整权重（--device/--overwrite 生效）
├── smoke_vllm.py          /v1/chat/completions 结构化输出冒烟 + 七字段/空串校验
├── env.example            变量样例（cp env.example .env）
├── README-vllm.md         本文档
└── manifest.json          文件清单 + sha256
```

路径统一约定：工作根目录 `/data/llamafactory_cloud`（下文示例均按此写），
训练包与 vLLM 包共用同一根目录，但各自有独立 Python 环境。

## 0. 两套环境的分工

| | 训练环境 | vLLM 环境 |
| --- | --- | --- |
| 位置 | `/data/llamafactory_cloud/venv`（或 conda `llamafactory`） | conda `vllm_contract` 或 `/data/llamafactory_cloud/venv_vllm` |
| 关键依赖 | LLaMA Factory + torch + bitsandbytes + peft | vllm（自带匹配的 torch / CUDA runtime） |
| 用途 | SFT/QLoRA 训练、tokenizer 统计、离线评测 | 在线推理、OpenAI 兼容 API |
| 写入 | 只写自己的 venv 与 `saves/` | 只写自己的 env、`logs/` |

**隔离原则（硬要求）**

1. 绝不 `pip install vllm` 到训练 venv：vLLM 会拉取并覆盖它要求的 torch 版本，训练侧的
   bitsandbytes / flash-attn / LLaMA Factory 会随之失配。
2. 绝不装进 conda `base`：base 里已有 torch 时混装，等于让两套框架共享一份 site-packages。
3. conda 可复用的**边界**：只用 conda 的「创建新 env」能力和它自带的 Python 3.11/3.12；
   不复用 base 的 torch、不复用 base 的 site-packages、不在 base 上 `pip install`。
   无 conda 时退回 `python3.11 -m venv venv_vllm`（仍是独立 site-packages）。
4. 只共享**数据与产物**（只读）：模型权重目录、Alpaca 数据、LoRA 适配器、logs。
5. `setup_vllm_env.sh` 内置护栏：解析目标解释器 `sys.prefix`，若等于训练 venv 的 prefix、
   等于 conda base、或位于训练 venv 路径下，**直接退出**，不安装。
6. `check_vllm_env.sh` 交叉核对 `conda env list` 与 `VLLM_VENV` 两条路径，任一与训练
   venv 重叠即判定失败。
7. 训练与推理都会占满 GPU：**同一张卡不要同时跑**（见第 5 节）。

## 1. 体检（只读）

```bash
# 上传到与训练包相同的根目录后解压（得到 /data/llamafactory_cloud/vllm_deploy/）
cd /data/llamafactory_cloud && unzip -o vllm_deploy_bundle.zip
cd /data/llamafactory_cloud/vllm_deploy
cp env.example .env          # 本目录自己的 env 模板，不要复用训练包的
bash check_vllm_env.sh
```

输出：conda/mamba 是否存在、`conda env list` 中是否已有 `vllm_contract`、可用 Python
（3.11/3.12）、GPU 型号与单卡最小显存、驱动支持的最高 CUDA、磁盘余量、训练 venv 与
vLLM env 是否重叠，以及**建议**（复用哪个解释器、是否新建 env）。

脚本全程只读：**不创建目录、不写 `.env`、不装包、不启动服务**。

退出码：

| 码 | 含义 |
| --- | --- |
| 0 | 通过（无阻塞项） |
| 1 | 用法错误（未知参数） |
| 2 | 失败：无 GPU / 无 3.11-3.12 解释器且无 conda / 训练与 vLLM 环境重叠 |

## 2. 建环境

```bash
cp env.example .env
vim .env                      # 至少确认 VLLM_VERSION、VLLM_ENV、路径
bash setup_vllm_env.sh
```

- `VLLM_VERSION` **必填且必须是精确版本号**（如 `0.36.0`），脚本拒绝 `latest` 与分支名；
  仓库默认 `0.36.0` 已在目标服务器完成安装与运行验证（驱动 / CUDA、GPU 架构、LoRA 挂载、
  `/health` 与 `/v1/completions` 均通过）。旧部署验证过的 `0.6.6` 仅作 legacy 回退对照。
- 有 conda：`conda create -y -n vllm_contract python=3.11` → `pip install vllm==$VLLM_VERSION`
- 无 conda：`python3.11 -m venv venv_vllm` → 同上
- 构建工具链不跟 latest：`PIP_SPEC` / `SETUPTOOLS_SPEC` / `WHEEL_SPEC` 默认精确固定，
  实际版本写入报告。
- 结构化输出需要旧后端时：`INSTALL_GUIDED_DEPS=1 bash setup_vllm_env.sh`，
  安装精确版本 `OUTLINES_SPEC`（默认 `outlines==0.0.46`）；vLLM 新版默认用内置 xgrammar。
- 安装后脚本会：校验 `vllm --version` / `import vllm.__version__` 与目标版本**完全一致**，
  否则退出；再检查 `vllm serve --help=all` 是否支持 `serve_contract.sh` 用到的
  `--max-model-len`、`--max-num-seqs`、`--enable-lora`、`--lora-modules` 等参数。
  若某些版本的 help 输出无法解析，该项降级为警告，由实际 `vllm serve` 启动继续验证；
  最后把 python / vllm / torch / CUDA / GPU / 工具链 / serve 参数支持情况写入
  `logs/vllm_env_report.txt`。

版本选择参考：`vllm` 的 wheel 与驱动 CUDA 版本绑定（cu121/cu124），先看
`check_vllm_env.sh` 输出的驱动 CUDA 上限，再选对应 vllm 版本；不要用 `latest`。

## 3. 显存估算（7B bf16 + LoRA + 6144 上下文）

| 项 | 估算 | 说明 |
| --- | --- | --- |
| 权重 bf16 | ≈ 15.2 GB | Qwen2.5-7B 约 7.6B 参数 × 2 B |
| LoRA adapter | ≈ 0.1–0.3 GB | r=16、target=all，bf16 |
| KV cache | ≈ 56 KB/token → 6144 token ≈ 0.34 GB/序列 | 28 层、4 个 KV head × 128 dim、K+V、bf16 |
| 激活 + CUDA graph / workspace | ≈ 1.5–2.5 GB | 与并发数相关 |
| **合计（单序列）** | **≈ 17–18.5 GB** | 24 GB 卡可跑 |
| 4 并发（默认 `MAX_NUM_SEQS=4`） | ≈ 18.5–19.5 GB | 24 GB 卡留有余量 |
| 8 并发 | ≈ 20–21 GB | 24GB 卡接近上限 |

推荐设置：24 GB 卡用 `GPU_MEM_UTIL=0.88`（≈21 GB 可用）+ `MAX_MODEL_LEN=6144` +
`MAX_NUM_SEQS=4`；若启动 OOM，按序调整：`MAX_NUM_SEQS=2/1` → `MAX_MODEL_LEN=4096` → 换更大卡。
40 GB / 80 GB 卡可提高 `GPU_MEM_UTIL` 与 `MAX_NUM_SEQS`。bf16 需要 Ampere 及以上
（A10/A100/L20/L40/4090 等）。

## 4. 启动 / 健康检查 / 停止

```bash
# 先看命令（不启动；密钥一律脱敏为 ***）
bash serve_contract.sh --dry-run

# 前台启动（Ctrl+C 停止，日志同时写 logs/vllm_serve.log）
bash serve_contract.sh

# 后台启动
nohup bash serve_contract.sh > logs/vllm_serve.out 2>&1 &
echo $! > logs/vllm.pid

# 健康检查
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/models | head -c 400

# 冒烟（一条合同，七字段 schema 约束）
python smoke_vllm.py --base-url http://127.0.0.1:8000/v1 --model contract \
  --data-dir /data/llamafactory_cloud/data --split test --index 0 \
  --prompt-utils /root/LLM_Fine_Tuning/data/llamafactory_cloud/prompt_utils.py

# 停止
kill "$(cat logs/vllm.pid)"       # 后台方式
pkill -f "vllm serve"             # 兜底
```

部署包与训练包不在相邻目录时，也可以把训练包路径写入 `.env`：

```dotenv
PROMPT_UTILS_PATH=/root/LLM_Fine_Tuning/data/llamafactory_cloud/prompt_utils.py
```

`smoke_vllm.py` 优先使用 `--prompt-utils`，其次使用 `PROMPT_UTILS_PATH`，最后才尝试自动查找。

### 正式调用一份合同

`smoke_vllm.py` 只用于部署验收。正常审查合同使用 `review_contract.py`，它会打印中文风险报告，
校验七字段、枚举、非空值和 evidence 原文子串，并可通过 `--out-json` 保存完整结果：

```bash
python review_contract.py \
  --contract-file /root/data/real_technical_service_contract_deidentified.txt \
  --model contract \
  --prompt-utils /root/LLM_Fine_Tuning/data/llamafactory_cloud/prompt_utils.py \
  --out-json /root/data/contract_review_result.json
```

默认使用 `/v1/completions` 和训练侧 `prompt_utils.build_prompt()`。确实需要 OpenAI chat 格式时再使用
`--prompt-mode chat`；训练对齐的常规调用应保留默认的 `raw`。

### 域外真实合同批量验证

把经过人工脱敏、且未出现在训练/验证/测试集中的 `.txt` 合同放入一个目录，然后运行：

```bash
python batch_review.py \
  --input-dir /root/data/external_contracts \
  --output-dir /root/data/external_eval_run1 \
  --model contract \
  --prompt-utils /root/LLM_Fine_Tuning/data/llamafactory_cloud/prompt_utils.py
```

输出包括每份合同报告、`summary.json` 和技术统计。脚本同时生成 `manual_review.csv`；
`batch_review.py` 不自动伪造法律准确率，风险召回、误报数量、理由质量和修改建议质量需要
审阅者填写。建议首轮准备 20～50 份不同来源、不同类型、不同长度的脱敏真实合同，冻结清单后
统一运行；这一集合不得用于 prompt 调优或训练。

**监听地址与密钥（安全默认）**

- `VLLM_HOST` 默认 `127.0.0.1`：只有本机能访问，自用不需要密钥。
- 只有显式 `VLLM_HOST=0.0.0.0` 才对外监听；此时 `VLLM_API_KEY` **必须非空**，
  否则 `serve_contract.sh` 直接退出。
- 密钥只通过环境变量 `VLLM_API_KEY` 传给 vLLM，**不用 `--api-key` 命令行**，
  因此不会出现在 `ps`、shell history 或本脚本日志里；脚本所有打印（含 `--dry-run`）
  都脱敏为 `***（已设置，长度 N）`。
- 请求侧同样用环境变量：`VLLM_API_KEY=... python smoke_vllm.py ...`
  （`smoke_vllm.py` 会作为 `Authorization: Bearer` 头发送，不打印明文）。

日志：`logs/vllm_serve.log`（服务输出）、`logs/setup_vllm_env.log`（安装过程）、
`logs/vllm_env_report.txt`（环境快照）。

关键参数（见 `env.example`）：`BASE_MODEL_DIR`、`ADAPTER_DIR`、`VLLM_HOST`、`VLLM_PORT`、
`VLLM_API_KEY`、`MAX_MODEL_LEN=6144`、`MAX_NUM_SEQS=4`、`GPU_MEM_UTIL=0.88`、
`DTYPE=bfloat16`、`LORA_NAME=contract`。

请求时 `model` 字段填 LoRA 名（默认 `contract`）即走适配器；填底座 `SERVED_NAME` 则走原始模型——
这样同一进程内就能做 base vs LoRA 在线对比。

### LoRA 挂载不兼容时的回退

vLLM 报 adapter 版本/rank/target module 不兼容时，不要硬调参数，改为合并权重：

```bash
# 在**训练环境**里跑（需要与训练一致的 peft/transformers）
source /data/llamafactory_cloud/venv/bin/activate
python merge_lora.py --base-model "$BASE_MODEL_DIR" --adapter "$ADAPTER_DIR" \
  --out /data/llamafactory_cloud/models/Qwen2.5-7B-Instruct-contract-merged --device cpu

# 用合并后的完整权重启动（不再挂 LoRA）
BASE_MODEL_DIR=/data/llamafactory_cloud/models/Qwen2.5-7B-Instruct-contract-merged \
  ENABLE_LORA=0 bash serve_contract.sh
```

- `--device cpu|cuda` 会真正决定加载位置（`device_map` + 合并后 `.to()` 复核），
  `--device cuda` 时若 `torch.cuda.is_available()` 为假会直接报错。
- 重复使用同一输出目录时要加 `--overwrite`：它会先清理旧的 `*.safetensors` /
  `*.bin` / `*.index.json`，避免分片数量变化后残留旧分片被一起加载。
- 合并会复制一份完整 7B 权重（约 15 GB），属于独立目录，不覆盖原底座。

### prompt 一致性（训练侧 vs 推理侧）

- 训练数据的 prompt 来自 `llamafactory_cloud/prompt_utils.py` 的固定指令，
  由 LLaMA Factory 的 `qwen` 模板渲染；数据没有 `system` 列，模板会补
  **Qwen 默认 system**（`You are a helpful assistant.`）——即**训练 prompt 是含 system 的**，
  不是「训练时无 system」。`prompt_utils.SYSTEM` 与该默认值保持一致。
- 是否真的逐 token 一致，以服务器上 `llamafactory_cloud/check_prompt_consistency.py`
  的实测结论为准（退出码 3 = 未安装，不算通过）。
- `/v1/chat/completions` 由 vLLM 套它自己的 Qwen 模板（同样补默认 system），
  但换行/结束符细节未必与训练侧完全相同；需要严格对齐时用
  `smoke_vllm.py --raw-prompt`（走 `/v1/completions`，直接喂 `prompt_utils.build_prompt`），
  或给 vLLM 指定与训练等价的 `--chat-template`。

## 5. 训练与推理不能同时抢 GPU

- 训练（7B QLoRA）约占 12–18 GB，vLLM（bf16）约占 17–21 GB，**同一张卡同时启动必然 OOM**。
- 正确顺序：训练/评测结束 → 停掉训练进程并确认显存释放 → 启动 vLLM → 推理/压测 → 停服务 → 再训练。
- 显存确认：`nvidia-smi`（看 `MiB` 占用与进程表），或 `nvidia-smi --query-gpu=memory.used --format=csv`。
- 多卡机器才可用 `CUDA_VISIBLE_DEVICES` 把训练与推理分到不同卡；单卡机器只能串行。
- 训练脚本与 serve 脚本都会打印这条提醒。

## 6. 公网部署缺口（默认配置不是生产可用）

`serve_contract.sh` 只解决「把服务跑起来」，**默认配置不等于可上公网**。上公网前至少补齐：

| 缺口 | 现状 | 需要补 |
| --- | --- | --- |
| 反向代理 | 无，直连 `:8000` | Nginx/Caddy 统一入口，隐藏内部端口 |
| HTTPS | 无，明文 HTTP | TLS 证书（Let's Encrypt 等），只暴露 443 |
| 防火墙 | 无 | 只放行 443（及运维网段 SSH），禁 8000 对外 |
| 进程守护 | 前台/nohup | systemd 或容器编排，崩溃自动重启 |
| 日志轮转 | 单文件追加 | logrotate / journald 上限，避免写满磁盘 |
| 鉴权范围 | `VLLM_API_KEY` 只保护 vLLM 的部分接口 | 网关层统一鉴权、限流、审计 |
| 资源隔离 | 单进程吃满 GPU | 并发上限（`MAX_NUM_SEQS`）、超时、请求体大小限制 |

**API key 不是万能的**：vLLM 的 `VLLM_API_KEY` 主要约束 `/v1/*` 等推理接口，
健康检查、指标、静态资源等路径的行为随版本不同，鉴权/限流/审计应放在反向代理层。

以下模板**仅供参考，不是生产即用**，变量需按实际路径/域名替换后再评估：

`/etc/systemd/system/vllm-contract.service`（示例）

```ini
[Unit]
Description=vLLM contract review service
After=network-online.target

[Service]
Type=simple
User=llm
WorkingDirectory=/data/llamafactory_cloud/vllm_deploy
# .env 里放 VLLM_API_KEY 等变量；密钥不要写在 ExecStart 命令行
EnvironmentFile=/data/llamafactory_cloud/vllm_deploy/.env
ExecStart=/bin/bash /data/llamafactory_cloud/vllm_deploy/serve_contract.sh
Restart=on-failure
RestartSec=10
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
```

`/etc/nginx/conf.d/vllm-contract.conf`（示例）

```nginx
server {
    listen 443 ssl;
    server_name llm.example.com;

    ssl_certificate     /etc/letsencrypt/live/llm.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/llm.example.com/privkey.pem;

    client_max_body_size 8m;

    location /v1/ {
        # 鉴权/限流建议在这一层做；上游仍只监听 127.0.0.1:8000
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_read_timeout 600s;
        proxy_buffering off;
    }
}
```

配套要点：vLLM 保持 `VLLM_HOST=127.0.0.1`（只让 Nginx 访问），由 Nginx 终止 TLS；
`logrotate` 限制 `logs/vllm_serve.log` 与 journald 体积；systemd 的 `EnvironmentFile`
权限设为 `600`。

## 7. 推荐执行顺序

```bash
bash check_vllm_env.sh                     # 1 体检（只读；退出码 0 才继续）
cp env.example .env && vim .env            # 2 填精确 VLLM_VERSION 与路径
bash setup_vllm_env.sh                     # 3 建独立 env + 安装 + 版本/serve 参数校验 + 环境报告
bash serve_contract.sh --dry-run           # 4 看启动命令（密钥脱敏）与健康检查地址
bash serve_contract.sh                     # 5 启动
python smoke_vllm.py --base-url ... --model contract --data-dir ... --split test --index 0
                                           # 6 冒烟：JSON 可解析 / 七字段 / 非空串 / evidence 原文
```

## 8. 常见问题

| 现象 | 处理 |
| --- | --- |
| `vllm: command not found` | 未激活 vLLM env；`conda activate vllm_contract` 或 `source venv_vllm/bin/activate` |
| 启动报「对外监听但 VLLM_API_KEY 为空」 | 设置 `VLLM_API_KEY`，或把 `VLLM_HOST` 改回 `127.0.0.1` |
| 启动 OOM | 降 `MAX_NUM_SEQS` → 降 `MAX_MODEL_LEN` → 换更大卡（降 `GPU_MEM_UTIL` 只会更小） |
| `ValueError: LoRA adapter ... unsupported` | 用 `merge_lora.py` 合并权重后 `ENABLE_LORA=0` |
| 合并后仍加载到奇怪权重 | 加 `--overwrite` 清理旧分片与 index 再合并 |
| guided decoding 报后端缺失 | `INSTALL_GUIDED_DEPS=1` 重跑（安装固定版 outlines），或 `--mode none` 先验证模型本身 |
| 输出不是合法 JSON / 字段为空串 | 用 `--mode json_schema`（或 `guided_json`）约束；`evidence`/`risk_reason`/`revision_suggestion` 空串一律 FAIL |
| `check_vllm_env.sh` 退出码 2 | 看结论区：无 GPU、无 3.11/3.12 解释器且无 conda、或训练/vLLM 环境重叠 |
| 端口占用 | `VLLM_PORT=8001 bash serve_contract.sh` |
