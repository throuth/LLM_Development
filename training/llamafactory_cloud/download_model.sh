#!/usr/bin/env bash
# =============================================================================
# 下载 / 定位 Qwen2.5-7B-Instruct（支持 HuggingFace 或 ModelScope）
#
# 用法：
#   cp env.example .env   # 配置 MODEL_SOURCE / MODEL_ID / MODEL_DIR / HF_ENDPOINT
#   bash download_model.sh
#   bash download_model.sh --dry-run     # 只打印将要执行的命令与参数，不下载
#
# 说明：
#   - 只做权重获取，不安装依赖、不训练。
#   - 路径全部来自变量，无个人硬编码路径、无 token。
#   - 国内机器建议 HF_ENDPOINT=https://hf-mirror.com 或 MODEL_SOURCE=modelscope。
#   - 分支名按源区分：HuggingFace 的 Qwen 仓库用 main；ModelScope 的 Qwen 仓库用 master。
#   - 已存在的完整目录会跳过下载（SKIP_DOWNLOAD=1 可强制只看不下载）。
#   - INCLUDE_PATTERNS 是 bash 数组：调用时用 "${INCLUDE_PATTERNS[@]}" 逐个传参，
#     绝不会被当前目录下的同名文件（如 *.json / *.py / *.md）展开。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.env"
  set +a
fi

MODEL_SOURCE="${MODEL_SOURCE:-hf}"                                  # hf | modelscope
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/models/Qwen2.5-7B-Instruct}"
MODEL_REVISION="${MODEL_REVISION:-}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
VENV_DIR="${VENV_DIR:-${SCRIPT_DIR}/venv}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
DRY_RUN="${DRY_RUN:-0}"

# 只拉取必要文件，不拉 .bin/.pth 等冗余权重。
# 数组默认值：逐项加引号，避免被 shell 通配符展开成当前目录下的文件。
if [[ -z "${INCLUDE_PATTERNS+x}" ]]; then
  INCLUDE_PATTERNS=("*.json" "*.safetensors" "*.py" "*.txt" "*.md")
fi

for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "[warn] 忽略未知参数: ${arg}" >&2 ;;
  esac
done

say()  { printf '\n==== %s ====\n' "$*"; }
info() { printf '[info] %s\n' "$*"; }
warn() { printf '[warn] %s\n' "$*" >&2; }
die()  { printf '[error] %s\n' "$*" >&2; exit 1; }

# 分支名按模型源选默认：HuggingFace=main，ModelScope=master。
# 如果 .env 里显式把 ModelScope 的分支写成 main，直接给出明确错误，避免下载时找不到仓库。
if [[ -z "${MODEL_REVISION}" ]]; then
  if [[ "${MODEL_SOURCE}" == "modelscope" ]]; then
    MODEL_REVISION="master"
  else
    MODEL_REVISION="main"
  fi
fi
if [[ "${MODEL_SOURCE}" == "modelscope" && "${MODEL_REVISION}" == "main" ]]; then
  die "ModelScope 上 Qwen 仓库的分支是 master，不是 main；请把 MODEL_REVISION 设为 master，或留空自动选择。"
fi

# 选择可用的 python（优先 venv，其次系统 python3）
if [[ -x "${VENV_DIR}/bin/python" ]]; then
  PY="${VENV_DIR}/bin/python"
  export PATH="${VENV_DIR}/bin:${PATH}"
else
  PY="$(command -v python3 || true)"
fi
[[ -n "${PY}" ]] || die "未找到 python3"

export HF_ENDPOINT
info "MODEL_SOURCE=${MODEL_SOURCE} MODEL_ID=${MODEL_ID} MODEL_REVISION=${MODEL_REVISION}"
info "MODEL_DIR=${MODEL_DIR}"
info "HF_ENDPOINT=${HF_ENDPOINT}"
info "INCLUDE_PATTERNS 共 ${#INCLUDE_PATTERNS[@]} 项: ${INCLUDE_PATTERNS[*]}"

# ---------------------------- 完整性检查函数 ---------------------------------
is_model_ready() {
  local d="$1"
  [[ -f "${d}/config.json" ]] || return 1
  [[ -f "${d}/tokenizer_config.json" || -f "${d}/tokenizer.json" ]] || return 1
  compgen -G "${d}/*.safetensors" >/dev/null || return 1
  return 0
}

if [[ "${DRY_RUN}" == "1" ]]; then
  say "DRY-RUN：只打印命令，不创建目录、不下载"
  case "${MODEL_SOURCE}" in
    hf)
      printf '[dry-run] hf download %q --revision %q --local-dir %q --include' \
        "${MODEL_ID}" "${MODEL_REVISION}" "${MODEL_DIR}"
      printf ' %q' "${INCLUDE_PATTERNS[@]}"
      printf '\n'
      ;;
    modelscope)
      printf '[dry-run] modelscope download --model %q --local_dir %q\n' \
        "${MODEL_ID}" "${MODEL_DIR}"
      ;;
    *)
      die "未知 MODEL_SOURCE=${MODEL_SOURCE}（可选 hf | modelscope）"
      ;;
  esac
  echo
  echo "[dry-run] 参数个数检查（--include 之后应有 ${#INCLUDE_PATTERNS[@]} 个独立参数）："
  i=0
  for p in "${INCLUDE_PATTERNS[@]}"; do
    i=$((i + 1))
    printf '  [%d] %s\n' "${i}" "${p}"
  done
  exit 0
fi

mkdir -p "$(dirname "${MODEL_DIR}")"

if is_model_ready "${MODEL_DIR}" && [[ "${SKIP_DOWNLOAD}" != "1" ]]; then
  info "检测到已就绪的模型目录，跳过下载：${MODEL_DIR}"
elif [[ "${SKIP_DOWNLOAD}" == "1" ]]; then
  info "SKIP_DOWNLOAD=1，仅检查不下载"
else
  case "${MODEL_SOURCE}" in
    hf)
      say "使用 HuggingFace hub 下载"
      if command -v hf >/dev/null 2>&1; then
        DL=(hf download)
      elif command -v huggingface-cli >/dev/null 2>&1; then
        DL=(huggingface-cli download)
      else
        die "未找到 hf / huggingface-cli，请先 source ${VENV_DIR}/bin/activate（huggingface_hub 随 LLaMA Factory 安装）"
      fi
      "${DL[@]}" "${MODEL_ID}" \
        --revision "${MODEL_REVISION}" \
        --local-dir "${MODEL_DIR}" \
        --include "${INCLUDE_PATTERNS[@]}" \
        || die "HuggingFace 下载失败：可尝试 HF_ENDPOINT=https://hf-mirror.com 或改用 MODEL_SOURCE=modelscope"
      ;;
    modelscope)
      say "使用 ModelScope 下载"
      "${PY}" -m pip show modelscope >/dev/null 2>&1 || die "未安装 modelscope，请先执行：${PY} -m pip install modelscope"
      if "${PY}" -c "import modelscope; from modelscope.hub.snapshot_download import snapshot_download" 2>/dev/null; then
        "${PY}" - <<PY
from modelscope.hub.snapshot_download import snapshot_download
p = snapshot_download("${MODEL_ID}", revision="${MODEL_REVISION}", local_dir="${MODEL_DIR}")
print("[info] snapshot_download ->", p)
PY
      else
        command -v modelscope >/dev/null 2>&1 || die "modelscope 不可用：请升级 modelscope（${PY} -m pip install -U modelscope）"
        modelscope download --model "${MODEL_ID}" --local_dir "${MODEL_DIR}" \
          || die "ModelScope 下载失败"
      fi
      ;;
    *)
      die "未知 MODEL_SOURCE=${MODEL_SOURCE}（可选 hf | modelscope）"
      ;;
  esac
fi

# ---------------------------- 校验 ------------------------------------------
say "校验模型目录"
is_model_ready "${MODEL_DIR}" || die "模型目录不完整（缺 config.json / tokenizer / *.safetensors）：${MODEL_DIR}"

"${PY}" - "${MODEL_DIR}" <<'PY'
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
print(f"[info] architectures: {cfg.get('architectures')}")
print(f"[info] model_type: {cfg.get('model_type')} | hidden_layers: {cfg.get('num_hidden_layers')}")
total = 0
shards = []
for fn in sorted(os.listdir(d)):
    p = os.path.join(d, fn)
    if os.path.isfile(p):
        total += os.path.getsize(p)
        if fn.endswith(".safetensors"):
            shards.append(fn)
print(f"[info] safetensors 分片: {len(shards)} 个")
print(f"[info] 目录总大小: {total/1024**3:.2f} GB")
for f in ["config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"]:
    print(f"[info] {f}: {'OK' if os.path.exists(os.path.join(d, f)) else 'MISSING'}")
PY

say "完成"
cat <<EOF
模型目录：${MODEL_DIR}
后续把 env 里的 MODEL_DIR 指向该目录，并在 train_contract.yaml 中渲染 __MODEL_DIR__。
EOF
