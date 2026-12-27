#!/usr/bin/env bash
# =============================================================================
# 创建**独立**的 vLLM 环境（与 LLaMA Factory 训练环境完全分离）
#
# 用法：
#   cp env.example .env && vim .env     # 必填 VLLM_VERSION
#   bash setup_vllm_env.sh              # 有 conda → conda create -n vllm_contract python=3.11
#                                       # 无 conda → python3.11 -m venv $VLLM_VENV
#   INSTALL_GUIDED_DEPS=1 bash setup_vllm_env.sh   # 额外安装 outlines（旧版 guided_json 后端）
#
# 铁律：
#   - 绝不 pip install 到训练 venv（LLaMA Factory 的 venv）或 conda base；
#     脚本开头会解析目标解释器的 sys.prefix，与训练 venv / base 相同则直接退出。
#   - 不复用 base 的 torch 混装：vLLM 自带与其匹配的 torch 版本，只装在本 env 里。
#   - 版本必须固定：VLLM_VERSION 必填且必须是精确版本号（拒绝 latest），
#     安装后强制校验 `vllm --version` 与之一致，避免被依赖悄悄换版本。
#   - pip / setuptools / wheel 不用 latest：由 PIP_SPEC / SETUPTOOLS_SPEC / WHEEL_SPEC
#     固定并在报告里记录实际版本；outlines 用精确版本 OUTLINES_SPEC。
# 输出：logs/vllm_env_report.txt（python / vllm / torch / CUDA / GPU / 依赖快照 /
#       工具链版本 / serve 关键参数支持情况 / 隔离证据）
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
VLLM_ENV="${VLLM_ENV:-vllm_contract}"
VLLM_VERSION="${VLLM_VERSION:-}"
VLLM_PY="${VLLM_PY:-3.11}"                  # conda create 的 python 版本
VLLM_VENV="${VLLM_VENV:-${WORKDIR}/venv_vllm}"
TRAIN_VENV="${TRAIN_VENV:-${WORKDIR}/llamafactory_cloud/venv}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"      # 无 conda 时的 fallback 解释器
INSTALL_GUIDED_DEPS="${INSTALL_GUIDED_DEPS:-0}"
PIP_INDEX_URL_OPT="${PIP_INDEX_URL_OPT:-}"
# 构建工具链固定版本（不跟 latest；可用环境变量覆盖，但必须带 == 版本）
PIP_SPEC="${PIP_SPEC:-pip==24.3.1}"
SETUPTOOLS_SPEC="${SETUPTOOLS_SPEC:-setuptools==75.6.0}"
WHEEL_SPEC="${WHEEL_SPEC:-wheel==0.45.1}"
# outlines 精确版本（旧版 guided_json 后端；新版 vLLM 默认用内置 xgrammar）
OUTLINES_SPEC="${OUTLINES_SPEC:-outlines==0.0.46}"
LOG_DIR="${LOG_DIR:-${WORKDIR}/logs}"
REPORT="${LOG_DIR}/vllm_env_report.txt"
SETUP_LOG="${LOG_DIR}/setup_vllm_env.log"

say()  { printf '\n==== %s ====\n' "$*"; }
info() { printf '[info] %s\n' "$*"; }
warn() { printf '[warn] %s\n' "$*" >&2; }
die()  { printf '[error] %s\n' "$*" >&2; exit 1; }

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${SETUP_LOG}") 2>&1

# ----------------------------- 1. 参数校验 ----------------------------------
say "1/6 参数与前置检查"
[[ -n "${VLLM_VERSION}" ]] || die "VLLM_VERSION 未设置：请填写**已验证的精确版本**（如 VLLM_VERSION=0.36.0），脚本不装 latest"
[[ "${VLLM_VERSION}" != "latest" ]] || die "VLLM_VERSION 不允许为 latest：请填写具体版本号以保证可复现"
# 精确版本：必须形如 0.36.0 / 0.6.6 / 0.8.0rc1，不接受分支名、latest、>= 之类写法
if [[ ! "${VLLM_VERSION}" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?([a-zA-Z0-9.+_-]*)$ ]]; then
  die "VLLM_VERSION 必须是精确版本号（形如 0.36.0），当前值：${VLLM_VERSION}"
fi
for spec in "${PIP_SPEC}" "${SETUPTOOLS_SPEC}" "${WHEEL_SPEC}" "${OUTLINES_SPEC}"; do
  [[ "${spec}" == *"=="* ]] || die "工具链版本必须精确固定（形如 pip==24.3.1），当前：${spec}"
done
info "VLLM_ENV=${VLLM_ENV} VLLM_VERSION=${VLLM_VERSION} VLLM_PY=${VLLM_PY}"
info "固定工具链：${PIP_SPEC} / ${SETUPTOOLS_SPEC} / ${WHEEL_SPEC}"
info "outlines（仅 INSTALL_GUIDED_DEPS=1 时安装）：${OUTLINES_SPEC}"
info "VLLM_VENV(仅无 conda 时使用)=${VLLM_VENV}"
info "训练 venv（禁止写入）=${TRAIN_VENV}"

command -v nvidia-smi >/dev/null 2>&1 || warn "未检测到 nvidia-smi：仍可安装，但 vLLM 无法启动 GPU 推理"

# ----------------------------- 2. 选择/创建环境 ------------------------------
say "2/6 选择或创建独立环境"
CONDA_BIN=""
for c in conda mamba micromamba; do
  if command -v "${c}" >/dev/null 2>&1; then CONDA_BIN="$(command -v "${c}")"; break; fi
done

PYBIN=""
MODE=""

if [[ -n "${CONDA_BIN}" ]]; then
  info "使用 conda: ${CONDA_BIN}"
  if "${CONDA_BIN}" env list 2>/dev/null | awk '{print $1}' | grep -qx "${VLLM_ENV}"; then
    info "env「${VLLM_ENV}」已存在，复用（不重装 python）"
  else
    info "创建 conda env：conda create -n ${VLLM_ENV} python=${VLLM_PY} -y"
    "${CONDA_BIN}" create -y -n "${VLLM_ENV}" "python=${VLLM_PY}" || die "conda create 失败"
  fi
  PYBIN="$("${CONDA_BIN}" run -n "${VLLM_ENV}" python -c 'import sys;print(sys.executable)')" \
    || die "无法取得 env「${VLLM_ENV}」的 python 解释器"
  MODE="conda:${VLLM_ENV}"
else
  warn "未找到 conda：走 fallback python -m venv"
  command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "fallback 需要 ${PYTHON_BIN}（请安装 python3.11 + python3.11-venv，或改用 conda）"
  if [[ -x "${VLLM_VENV}/bin/python" ]]; then
    info "venv 已存在，复用：${VLLM_VENV}"
  else
    "${PYTHON_BIN}" -m venv "${VLLM_VENV}" || die "创建 venv 失败"
    info "已创建 venv：${VLLM_VENV}"
  fi
  PYBIN="${VLLM_VENV}/bin/python"
  MODE="venv:${VLLM_VENV}"
fi
info "目标解释器：${PYBIN}（模式 ${MODE}）"

# ----------------------------- 3. 隔离护栏 ----------------------------------
say "3/6 隔离护栏（防止污染训练环境）"
TARGET_PREFIX="$("${PYBIN}" -c 'import sys;print(sys.prefix)')"
TARGET_EXE="$("${PYBIN}" -c 'import sys;print(sys.executable)')"
info "目标 sys.prefix=${TARGET_PREFIX}"
info "目标 sys.executable=${TARGET_EXE}"

if [[ -x "${TRAIN_VENV}/bin/python" ]]; then
  TRAIN_PREFIX="$("${TRAIN_VENV}/bin/python" -c 'import sys;print(sys.prefix)')"
  info "训练 env sys.prefix=${TRAIN_PREFIX}"
  if [[ "${TARGET_PREFIX}" == "${TRAIN_PREFIX}" ]]; then
    die "目标解释器与训练 venv 是同一个环境（${TARGET_PREFIX}）：拒绝安装。请设置 VLLM_ENV/VLLM_VENV 指向独立环境"
  fi
else
  warn "训练 venv 不存在（${TRAIN_VENV}）：跳过同环境比对"
fi

if [[ -n "${CONDA_BIN}" ]]; then
  CONDA_BASE="$("${CONDA_BIN}" info --base 2>/dev/null || echo "")"
  if [[ -n "${CONDA_BASE}" && "${TARGET_PREFIX}" == "${CONDA_BASE}" ]]; then
    die "目标是 conda base（${TARGET_PREFIX}）：拒绝安装。vLLM 必须装进独立 env「${VLLM_ENV}」"
  fi
  info "conda base=${CONDA_BASE:-未知}（不会写入）"
fi

case "${TARGET_EXE}" in
  *"/llamafactory_cloud/venv/"*|*"/venv_llamafactory/"*)
    die "目标解释器位于训练 venv 路径下（${TARGET_EXE}）：拒绝安装"
    ;;
esac
info "隔离护栏通过：安装只会落在 ${TARGET_PREFIX}"

# ----------------------------- 4. 安装 --------------------------------------
say "4/6 安装依赖（仅在本 env）"
PIP_ARGS=()
if [[ -n "${PIP_INDEX_URL_OPT}" ]]; then
  PIP_ARGS+=(--index-url "${PIP_INDEX_URL_OPT}")
fi

info "安装固定版构建工具链：${PIP_SPEC} ${SETUPTOOLS_SPEC} ${WHEEL_SPEC}（不使用 latest）"
"${PYBIN}" -m pip install "${PIP_ARGS[@]}" "${PIP_SPEC}" "${SETUPTOOLS_SPEC}" "${WHEEL_SPEC}" \
  || die "构建工具链安装失败：请检查 PIP_INDEX_URL_OPT 与网络"
info "工具链实际版本：$("${PYBIN}" -m pip --version 2>/dev/null || echo 'pip 未知') | setuptools=$("${PYBIN}" -c 'import setuptools;print(setuptools.__version__)' 2>/dev/null || echo '未安装') | wheel=$("${PYBIN}" -c 'import wheel;print(wheel.__version__)' 2>/dev/null || echo '未安装')"

info "安装 vllm==${VLLM_VERSION}（会带入与之匹配的 torch，不复用 base/训练环境 torch）"
"${PYBIN}" -m pip install "${PIP_ARGS[@]}" "vllm==${VLLM_VERSION}" \
  || die "vllm 安装失败：请确认该版本存在且与 CUDA/驱动匹配"

if [[ "${INSTALL_GUIDED_DEPS}" == "1" ]]; then
  info "INSTALL_GUIDED_DEPS=1：安装 ${OUTLINES_SPEC}（精确版本，不用 latest）"
  "${PYBIN}" -m pip install "${PIP_ARGS[@]}" "${OUTLINES_SPEC}" \
    || die "${OUTLINES_SPEC} 安装失败：可改用 vLLM 内置 xgrammar（INSTALL_GUIDED_DEPS=0）"
fi

# ----------------------------- 5. 验证 --------------------------------------
say "5/6 验证"
VLLM_CLI="${TARGET_PREFIX}/bin/vllm"
[[ -x "${VLLM_CLI}" ]] || die "未找到 ${VLLM_CLI}（安装未完成）"
"${VLLM_CLI}" --version || die "vllm --version 执行失败"
INSTALLED_VLLM="$("${PYBIN}" -c 'import vllm;print(vllm.__version__)' 2>/dev/null || true)"
[[ -n "${INSTALLED_VLLM}" ]] || die "import vllm 失败"
info "import vllm ok: ${INSTALLED_VLLM}"
# 版本必须与目标完全一致：避免 pip 解析把 vllm 换成别的版本却仍报安装成功
if [[ "${INSTALLED_VLLM}" != "${VLLM_VERSION}" ]]; then
  die "安装的 vllm 版本为 ${INSTALLED_VLLM}，与目标 ${VLLM_VERSION} 不一致：拒绝继续（请检查依赖冲突或索引源）"
fi
info "vllm 版本校验通过：${INSTALLED_VLLM} == ${VLLM_VERSION}"

# serve 关键参数支持性检查：确保 serve_contract.sh 用的参数在本版本存在
# vLLM 0.36+ 的 `serve --help` 只显示简版提示；完整参数列表使用 --help=all。
SERVE_HELP="$("${VLLM_CLI}" serve --help=all 2>&1 || true)"
MISSING_FLAGS=()
for flag in --host --port --served-model-name --dtype --max-model-len --max-num-seqs \
            --gpu-memory-utilization --tensor-parallel-size --enable-lora --lora-modules; do
  if grep -q -- "${flag}" <<< "${SERVE_HELP}"; then
    continue
  fi
  MISSING_FLAGS+=("${flag}")
done
if (( ${#MISSING_FLAGS[@]} > 0 )); then
  warn "未能从 help 文本确认这些参数：${MISSING_FLAGS[*]}；不同 vLLM 版本的 help 格式可能不含完整旗标。继续安装，由实际 vllm serve 启动验证最终兼容性。"
  SERVE_FLAGS_STATUS="未从 help 自动确认：${MISSING_FLAGS[*]}（由实际启动继续验证）"
else
  SERVE_FLAGS_STATUS="全部支持（--host/--port/--served-model-name/--dtype/--max-model-len/--max-num-seqs/--gpu-memory-utilization/--tensor-parallel-size/--enable-lora/--lora-modules）"
fi
info "serve 参数支持性：${SERVE_FLAGS_STATUS}"

"${PYBIN}" - <<'PY'
import torch
print(f"[info] torch {torch.__version__} | cuda_available={torch.cuda.is_available()} | torch_cuda={torch.version.cuda}")
try:
    import xgrammar  # noqa: F401
    print("[info] xgrammar 可用：guided_json / response_format 结构化输出后端就绪")
except Exception as exc:  # noqa: BLE001
    print(f"[warn] xgrammar 不可用（{exc}）：结构化输出可能不可用")
PY

# ----------------------------- 6. 报告 --------------------------------------
say "6/6 写环境报告 ${REPORT}"
{
  echo "# vLLM 部署环境报告"
  echo "generated_at: $(date -Is)"
  echo "mode: ${MODE}"
  echo "vllm_env: ${VLLM_ENV}"
  echo "vllm_version_requested: ${VLLM_VERSION}"
  echo "vllm_version_installed: ${INSTALLED_VLLM}"
  echo "vllm_version_match: PASS（${INSTALLED_VLLM} == ${VLLM_VERSION}）"
  echo "toolchain_pinned: ${PIP_SPEC} / ${SETUPTOOLS_SPEC} / ${WHEEL_SPEC}"
  echo "outlines_spec: ${OUTLINES_SPEC}（INSTALL_GUIDED_DEPS=${INSTALL_GUIDED_DEPS}）"
  echo "serve_args_supported: ${SERVE_FLAGS_STATUS}"
  echo "vllm_venv_fallback: ${VLLM_VENV}"
  echo "venv_prefix: ${TARGET_PREFIX}"
  echo "python_executable: ${TARGET_EXE}"
  echo "train_venv_forbidden: ${TRAIN_VENV}"
  echo "isolation: setup 时已校验 sys.prefix 与训练 venv / conda base 不同"
  echo
  echo "## Python"
  "${PYBIN}" -V
  echo
  echo "## vLLM"
  "${VLLM_CLI}" --version
  "${PYBIN}" -c 'import vllm;print("import vllm ok:", vllm.__version__)'
  echo
  echo "## torch / CUDA"
  "${PYBIN}" - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"gpu{i}: {p.name} {p.total_memory/1024**3:.1f}GB cc{p.major}.{p.minor}")
PY
  echo
  echo "## NVIDIA 驱动"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
    nvidia-smi | grep -o 'CUDA Version: [0-9.]*' || true
  else
    echo "nvidia-smi not found"
  fi
  echo
  echo "## 关键依赖"
  for p in vllm torch transformers peft xgrammar outlines accelerate; do
    v="$("${PYBIN}" -m pip show "${p}" 2>/dev/null | awk -F': ' '/^Version/{print $2}')"
    printf '  %-14s %s\n' "${p}" "${v:-<not installed>}"
  done
  echo
  echo "## pip freeze"
  "${PYBIN}" -m pip freeze
} > "${REPORT}" 2>&1

cat <<EOF

完成（未启动服务、未下载权重）。
  环境：${MODE}  →  ${TARGET_PREFIX}
  报告：${REPORT}
下一步：
  bash serve_contract.sh
  python smoke_vllm.py --base-url http://127.0.0.1:\${VLLM_PORT:-8000}/v1
EOF
