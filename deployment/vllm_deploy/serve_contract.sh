#!/usr/bin/env bash
# =============================================================================
# 启动 vLLM OpenAI 兼容服务（base 模型 + LoRA 适配器热挂载）
#
# 用法：
#   bash serve_contract.sh --dry-run    # 只打印将执行的命令（密钥脱敏）与健康检查
#   bash serve_contract.sh              # 前台启动（Ctrl+C 停止），日志同时落 logs/vllm_serve.log
#
# 关键变量（见 env.example）：
#   BASE_MODEL_DIR  底座权重目录
#   ADAPTER_DIR     LoRA 适配器目录（train_contract.yaml 的 output_dir）
#   VLLM_HOST       监听地址：默认 127.0.0.1（仅本机）；显式设 0.0.0.0 才对外监听
#   VLLM_PORT       服务端口（默认 8000）
#   VLLM_API_KEY    可选鉴权密钥；**只通过环境变量传给 vLLM**，不走 --api-key 命令行
#   MAX_MODEL_LEN   上下文长度（默认 6144，与训练 cutoff_len 一致）
#   MAX_NUM_SEQS    最大并发序列数（默认 4；显存吃紧往下调，富余可上调）
#   GPU_MEM_UTIL    显存占用比例（默认 0.88）
#   SERVED_NAME     底座模型对外名称（默认 qwen2.5-7b-contract）
#   LORA_NAME       LoRA 对外名称（默认 contract，请求时 model="contract"）
#
# 网络安全约定（重要）：
#   1. 默认只监听 127.0.0.1，外部机器访问不到，无需密钥即可自用。
#   2. 只有显式 VLLM_HOST=0.0.0.0 时才对所有网卡监听；此时 VLLM_API_KEY 必须非空，
#      否则脚本直接退出（避免把无鉴权的推理服务暴露到网络上）。
#   3. 密钥只经环境变量 VLLM_API_KEY 传给子进程：不出现在命令行，因此不会进入
#      ps / history / 本脚本日志；本脚本所有打印一律脱敏为 ***。
#      注意 API key 只保护 vLLM 的部分接口（如 /v1/*），公网部署仍需反向代理 +
#      HTTPS + 防火墙 + 限流，见 README-vllm.md 第 6 节。
#
# LoRA 不兼容时的回退（重要）：
#   若 vLLM 报 adapter 版本/rank/target module 不兼容（例如训练侧 peft 版本较新、
#   vLLM 侧不支持该 adapter 结构），不要硬改参数：改用
#       python merge_lora.py --base-model "$BASE_MODEL_DIR" --adapter "$ADAPTER_DIR" --out "$MERGED_DIR"
#   然后把 BASE_MODEL_DIR 指向 $MERGED_DIR、ADAPTER_DIR 置空（ENABLE_LORA=0）启动。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.env"
  set +a
fi

WORKDIR="${WORKDIR:-$(dirname "${SCRIPT_DIR}")}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-${WORKDIR}/models/Qwen2.5-7B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-${WORKDIR}/saves/qwen2.5-7b/lora/sft}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-6144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
DTYPE="${DTYPE:-bfloat16}"
SERVED_NAME="${SERVED_NAME:-qwen2.5-7b-contract}"
LORA_NAME="${LORA_NAME:-contract}"
ENABLE_LORA="${ENABLE_LORA:-1}"
TP_SIZE="${TP_SIZE:-1}"
LOG_DIR="${LOG_DIR:-${WORKDIR}/logs}"
# 密钥只认环境变量：VLLM_API_KEY 优先；API_KEY 仅为旧变量名兼容
API_KEY="${VLLM_API_KEY:-${API_KEY:-}}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
DRY_RUN=0

for a in "$@"; do
  case "${a}" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,35p' "$0"; exit 0 ;;
    *) 
      if [[ "${a}" == VLLM_API_KEY=* || "${a}" == API_KEY=* ]]; then
        echo "[warn] 忽略未知参数: ${a%%=*}=***（不要把密钥当命令行参数传，请写进 .env）" >&2
      else
        echo "[warn] 忽略未知参数: ${a}" >&2
      fi
      ;;
  esac
done

say()  { printf '\n==== %s ====\n' "$*"; }
info() { printf '[info] %s\n' "$*"; }
warn() { printf '[warn] %s\n' "$*" >&2; }
die()  { printf '[error] %s\n' "$*" >&2; exit 1; }

# 任何打印密钥的地方都走这里：绝不输出明文
mask_secret() {
  local v="${1:-}"
  if [[ -z "${v}" ]]; then
    printf '<未设置>'
  else
    printf '***（已设置，长度 %d）' "${#v}"
  fi
}

mkdir -p "${LOG_DIR}"

# ---------------------------- 前置校验 --------------------------------------
say "前置校验"
[[ -d "${BASE_MODEL_DIR}" ]] || die "BASE_MODEL_DIR 不存在：${BASE_MODEL_DIR}（先跑 download_model.sh）"
[[ -f "${BASE_MODEL_DIR}/config.json" ]] || die "缺少 ${BASE_MODEL_DIR}/config.json（权重目录不完整）"
info "BASE_MODEL_DIR=${BASE_MODEL_DIR}"

# 监听地址与密钥联动：0.0.0.0 视为对外监听，必须带密钥
case "${VLLM_HOST}" in
  127.0.0.1|localhost|::1)
    info "VLLM_HOST=${VLLM_HOST}（仅本机可访问）"
    ;;
  0.0.0.0)
    if [[ -z "${API_KEY}" ]]; then
      die "VLLM_HOST=0.0.0.0 表示对外监听，但 VLLM_API_KEY 为空：拒绝启动无鉴权服务。请先设置 VLLM_API_KEY（或改回 VLLM_HOST=127.0.0.1）"
    fi
    warn "VLLM_HOST=0.0.0.0：已对外监听，API key 已启用（$(mask_secret "${API_KEY}")）"
    warn "API key 只保护 vLLM 的部分接口；公网暴露还需反向代理 + HTTPS + 防火墙 + 限流（见 README-vllm.md 第 6 节）"
    ;;
  *)
    warn "VLLM_HOST=${VLLM_HOST}（非回环地址）：请确认防火墙策略与来源可信；建议前面套反向代理"
    ;;
esac
info "VLLM_API_KEY=$(mask_secret "${API_KEY}")  MAX_NUM_SEQS=${MAX_NUM_SEQS}  MAX_MODEL_LEN=${MAX_MODEL_LEN}"

# vllm CLI 定位：优先当前环境的 vllm，其次 VLLM_ENV 的 prefix
VLLM_CLI="$(command -v vllm || true)"
if [[ -z "${VLLM_CLI}" ]]; then
  for cand in "${WORKDIR}/venv_vllm/bin/vllm" "$(conda info --base 2>/dev/null || true)/envs/${VLLM_ENV:-vllm_contract}/bin/vllm"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then VLLM_CLI="${cand}"; break; fi
  done
fi
[[ -n "${VLLM_CLI}" && -x "${VLLM_CLI}" ]] || die "未找到 vllm 可执行文件：先 source 对应环境（conda activate ${VLLM_ENV:-vllm_contract} / source venv_vllm/bin/activate）或跑 setup_vllm_env.sh"
info "vllm CLI=${VLLM_CLI}"
PYBIN="${VLLM_CLI%/vllm}/python"
[[ -x "${PYBIN}" ]] || PYBIN="$(command -v python3 || echo python3)"

USE_LORA=0
LORA_RANK=16
if [[ "${ENABLE_LORA}" == "1" && -n "${ADAPTER_DIR}" ]]; then
  [[ -d "${ADAPTER_DIR}" ]] || die "ADAPTER_DIR 不存在：${ADAPTER_DIR}（先完成训练，或用 merge_lora.py 合并后关闭 LoRA）"
  [[ -f "${ADAPTER_DIR}/adapter_config.json" ]] || die "缺少 ${ADAPTER_DIR}/adapter_config.json（不是 PEFT 适配器目录）"
  USE_LORA=1
  LORA_RANK="$("${PYBIN}" - "${ADAPTER_DIR}" <<'PY'
import json, os, sys
cfg = json.load(open(os.path.join(sys.argv[1], "adapter_config.json"), encoding="utf-8"))
print(int(cfg.get("r") or cfg.get("lora_rank") or 16))
PY
)" || die "解析 adapter_config.json 失败"
  info "ADAPTER_DIR=${ADAPTER_DIR}（LoRA r=${LORA_RANK}）"
else
  warn "ENABLE_LORA=${ENABLE_LORA} 或 ADAPTER_DIR 为空：将以纯底座模型提供服务"
fi

# ---------------------------- 组装参数 --------------------------------------
# 注意：这里**不放** --api-key。密钥通过子进程环境变量 VLLM_API_KEY 传入，
# 这样命令行（ps）与日志里都不会出现明文。
ARGS=(
  serve "${BASE_MODEL_DIR}"
  --served-model-name "${SERVED_NAME}"
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --dtype "${DTYPE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --tensor-parallel-size "${TP_SIZE}"
)
if [[ "${USE_LORA}" == "1" ]]; then
  ARGS+=(
    --enable-lora
    --lora-modules "${LORA_NAME}=${ADAPTER_DIR}"
    --max-lora-rank "${LORA_RANK}"
    --max-loras 1
  )
fi
if [[ "${TRUST_REMOTE_CODE}" == "1" ]]; then
  ARGS+=(--trust-remote-code)
fi

if [[ "${VLLM_HOST}" == "0.0.0.0" ]]; then
  HEALTH_HOST="127.0.0.1"
else
  HEALTH_HOST="${VLLM_HOST}"
fi
HEALTH_URL="http://${HEALTH_HOST}:${VLLM_PORT}/health"
MODELS_URL="http://${HEALTH_HOST}:${VLLM_PORT}/v1/models"

say "启动命令（密钥已脱敏）"
printf 'CUDA_VISIBLE_DEVICES=%s ' "${CUDA_VISIBLE_DEVICES:-<all>}"
printf 'VLLM_API_KEY=%s ' "$(mask_secret "${API_KEY}")"
printf '%q ' "${VLLM_CLI}" "${ARGS[@]}"
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
  say "DRY-RUN：未启动服务"
  cat <<EOF
健康检查：
  curl -sS ${HEALTH_URL}
  curl -sS ${MODELS_URL} | head -c 400
冒烟（有密钥时带 Authorization 头）：
  VLLM_API_KEY='***' python ${SCRIPT_DIR}/smoke_vllm.py \\
      --base-url http://${HEALTH_HOST}:${VLLM_PORT}/v1 --model ${LORA_NAME}
停止：前台 Ctrl+C；若用 nohup/后台，见 README-vllm.md 的 pkill/pid 文件清理方式
EOF
  exit 0
fi

# ---------------------------- 启动 ------------------------------------------
say "启动 vLLM（前台运行，日志同时写入 ${LOG_DIR}/vllm_serve.log）"
info "MAX_MODEL_LEN=${MAX_MODEL_LEN} MAX_NUM_SEQS=${MAX_NUM_SEQS} GPU_MEM_UTIL=${GPU_MEM_UTIL} DTYPE=${DTYPE} TP=${TP_SIZE}"
warn "vLLM 与训练会同时抢 GPU：训练/评测期间不要启动本服务，反之亦然"
echo "启动后健康检查：curl -sS ${HEALTH_URL}"

# 密钥只经环境变量传递（vLLM 启动时读取 VLLM_API_KEY）；为空则显式清空，避免继承到脏值
if [[ -n "${API_KEY}" ]]; then
  export VLLM_API_KEY="${API_KEY}"
else
  unset VLLM_API_KEY
fi

# shellcheck disable=SC2086
"${VLLM_CLI}" "${ARGS[@]}" 2>&1 | tee -a "${LOG_DIR}/vllm_serve.log"
