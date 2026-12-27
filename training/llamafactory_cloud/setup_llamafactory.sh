#!/usr/bin/env bash
# =============================================================================
# LLaMA Factory 云服务器环境安装脚本（Linux / NVIDIA GPU / QLoRA 微调）
#
# 用法：
#   cp env.example .env && vim .env      # 按需修改；变量都可用 shell export 覆盖
#   bash setup_llamafactory.sh
#
# 前置要求：
#   - Python >= 3.11（推荐 3.11/3.12；自动挑选 python3.12 → python3.11 → python3）
#   - LF_REF 必填：设为**已验证的 tag/commit**（如 v0.9.3 或 40 位 sha），不允许浮动分支
#
# 说明：
#   - 只做环境准备：venv + LLaMA Factory + torch/metrics + bitsandbytes + 环境报告。
#   - 支持 REUSE_CONDA_TORCH=1：创建 --system-site-packages venv，复用 Conda 现有 PyTorch。
#   - 不下载模型权重（见 download_model.sh），不训练，不评测。
#   - 不写死个人路径、不含 token/密钥；所有路径来自环境变量，默认值相对脚本目录。
#   - 失败即退出（set -euo pipefail），每步都有可读的日志。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 可选加载同目录 .env（其中同名变量会覆盖外部 export 的值）
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.env"
  set +a
  echo "[info] 已加载 ${SCRIPT_DIR}/.env"
fi

# ----------------------------- 可配置变量 ------------------------------------
WORKDIR="${WORKDIR:-${SCRIPT_DIR}}"
VENV_DIR="${VENV_DIR:-${WORKDIR}/venv}"
LF_REPO_DIR="${LF_REPO_DIR:-${WORKDIR}/LLaMA-Factory}"
LF_REPO_URL="${LF_REPO_URL:-https://github.com/hiyouga/LLaMA-Factory.git}"
# LLaMA Factory 版本必须固定到已验证的 tag/commit（不允许跟随 main 漂移）；为空直接报错
LF_REF="${LF_REF:-}"
LF_PIP_TARGET="${LF_PIP_TARGET:-.[torch,metrics]}"
# 留空则自动挑选 python3.12 / python3.11 / python3；LLaMA Factory 要求 >= 3.11
PYTHON_BIN="${PYTHON_BIN:-}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
BITSANDBYTES_SPEC="${BITSANDBYTES_SPEC:-bitsandbytes>=0.43.0}"
LOG_DIR="${LOG_DIR:-${WORKDIR}/logs}"
ENV_REPORT="${ENV_REPORT:-${LOG_DIR}/env_report.txt}"
MIN_DISK_GB="${MIN_DISK_GB:-60}"          # 依赖 + 模型 + 输出目录建议的可用空间
MIN_GPU_MEM_GB="${MIN_GPU_MEM_GB:-16}"    # 7B QLoRA 的最低显存（4bit 权重约 5GB + 激活/优化器）
PIP_INDEX_URL_OPT="${PIP_INDEX_URL_OPT:-}" # 可选：内网/镜像 pip 源
CHECK_ONLY="${CHECK_ONLY:-0}"             # 1 = 只做环境检查后退出（不建 venv、不安装），便于验证脚本
REUSE_CONDA_TORCH="${REUSE_CONDA_TORCH:-0}" # 1 = 复用当前 Conda 环境已有的 PyTorch，不重复下载
SKIP_TORCH="${SKIP_TORCH:-0}"             # 1 = 不执行单独的 torch 安装步骤，但仍验证已有 torch/CUDA
# LLaMA Factory v0.9.3 要求 numpy<2；pyarrow 18.1.0 仍支持 NumPy 1.26。
NUMPY_SPEC="${NUMPY_SPEC:-numpy==1.26.4}"
PYARROW_SPEC="${PYARROW_SPEC:-pyarrow==18.1.0}"
DATASETS_SPEC="${DATASETS_SPEC:-datasets==3.6.0}"
# ----------------------------------------------------------------------------

LOG_FILE="${LOG_DIR}/setup_llamafactory.log"
mkdir -p "${LOG_DIR}" "${WORKDIR}"

say()  { printf '\n==== %s ====\n' "$*"; }
info() { printf '[info] %s\n' "$*"; }
warn() { printf '[warn] %s\n' "$*" >&2; }
die()  { printf '[error] %s\n' "$*" >&2; exit 1; }

case "${REUSE_CONDA_TORCH}" in
  0|1) ;;
  *) die "REUSE_CONDA_TORCH 只能是 0 或 1，当前: ${REUSE_CONDA_TORCH}" ;;
esac
case "${SKIP_TORCH}" in
  0|1) ;;
  *) die "SKIP_TORCH 只能是 0 或 1，当前: ${SKIP_TORCH}" ;;
esac

if [[ "${REUSE_CONDA_TORCH}" == "1" ]]; then
  if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
      PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    else
      die "REUSE_CONDA_TORCH=1 需要先执行 conda activate <环境>，或在 .env 中把 PYTHON_BIN 设为该 Conda 环境的 bin/python 绝对路径"
    fi
  fi
  SKIP_TORCH=1
  info "REUSE_CONDA_TORCH=1：将复用 Conda 环境中的 PyTorch，不重复下载"
fi

strip_torch_extra() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import sys

target = sys.argv[1]
if "[" in target and target.endswith("]"):
    base, extras_text = target.rsplit("[", 1)
    extras = [item.strip() for item in extras_text[:-1].split(",") if item.strip()]
    extras = [item for item in extras if item not in {"torch", "torchvision"}]
    target = base if not extras else f"{base}[{','.join(extras)}]"
print(target)
PY
}

# 同时写日志：所有输出 tee 到日志文件
exec > >(tee -a "${LOG_FILE}") 2>&1
info "日志文件：${LOG_FILE}"

# ----------------------------- 1. 环境检查 -----------------------------------
say "1/6 环境检查"

info "OS: $(uname -srm)"
if [[ -f /etc/os-release ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  info "发行版: ${PRETTY_NAME:-unknown}"
fi

# GPU
command -v nvidia-smi >/dev/null 2>&1 || die "未找到 nvidia-smi：请确认是 NVIDIA GPU 云主机并已安装驱动"
GPU_NAMES="$(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ';')"
GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1 | tr -d ' ')"
GPU_MEM_GB=$(( GPU_MEM_MB / 1024 ))
info "GPU: ${GPU_COUNT} 张 -> ${GPU_NAMES}"
info "单卡最小显存: ${GPU_MEM_GB} GB"
if (( GPU_MEM_GB < MIN_GPU_MEM_GB )); then
  warn "显存 ${GPU_MEM_GB}GB < 建议 ${MIN_GPU_MEM_GB}GB：Qwen2.5-7B 4bit QLoRA 可能 OOM，需调小 cutoff_len / 换更大显卡"
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv || true

# CUDA toolkit（可选，torch 自带 runtime CUDA）
if command -v nvcc >/dev/null 2>&1; then
  info "nvcc: $(nvcc --version | grep -o 'release [0-9.]*' | head -1)"
else
  warn "未找到 nvcc（系统 CUDA toolkit）：若用预编译 torch wheel 可忽略，编译 flash-attn 时需要"
fi

# Python：优先 3.12 / 3.11（LLaMA Factory 要求 >= 3.11）
if [[ -z "${PYTHON_BIN}" ]]; then
  for cand in python3.12 python3.11 python3; do
    if command -v "${cand}" >/dev/null 2>&1; then
      PYTHON_BIN="${cand}"
      break
    fi
  done
fi
[[ -n "${PYTHON_BIN}" ]] || die "未找到 Python 解释器：需要 Python >= 3.11（推荐 3.11/3.12），可用 PYTHON_BIN 指定"
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "未找到 Python 解释器: ${PYTHON_BIN}"
PY_VER="$("${PYTHON_BIN}" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
PY_MAJOR="$("${PYTHON_BIN}" -c 'import sys; print(sys.version_info[0])')"
PY_MINOR="$("${PYTHON_BIN}" -c 'import sys; print(sys.version_info[1])')"
info "Python: ${PY_VER} (${PYTHON_BIN})"
if (( PY_MAJOR != 3 || PY_MINOR < 11 )); then
  die "LLaMA Factory 要求 Python >= 3.11（推荐 3.11/3.12），当前 ${PY_VER}（${PYTHON_BIN}）。请安装 python3.11/3.12 后用 PYTHON_BIN 指定，如 PYTHON_BIN=python3.11 bash setup_llamafactory.sh"
fi
if (( PY_MINOR >= 13 )); then
  warn "Python ${PY_VER} 偏新：部分依赖（torch/bitsandbytes 等）可能尚无对应 wheel，推荐 3.11/3.12"
fi
"${PYTHON_BIN}" -c 'import venv' 2>/dev/null || die "当前 Python 缺少 venv 模块，请安装 python3-venv（Debian/Ubuntu: apt install python3.11-venv）"
command -v git >/dev/null 2>&1 || die "未找到 git"

if [[ "${REUSE_CONDA_TORCH}" == "1" ]]; then
  "${PYTHON_BIN}" - <<'PY' || die "Conda Python 找不到可用 CUDA PyTorch；请先在该 Conda 环境修复 torch，或设 REUSE_CONDA_TORCH=0"
import torch
print(f"[info] 复用源 torch {torch.__version__} | cuda_available={torch.cuda.is_available()} | "
      f"torch_cuda={torch.version.cuda} | device_count={torch.cuda.device_count()}")
if not torch.cuda.is_available():
    raise SystemExit("torch 检测不到 CUDA")
PY
fi

# 磁盘
FREE_GB="$(df -Pk "${WORKDIR}" | awk 'NR==2 {printf "%d", $4/1024/1024}')"
info "工作目录 ${WORKDIR} 可用空间: ${FREE_GB} GB（建议 >= ${MIN_DISK_GB} GB：依赖约 15GB + 7B 权重约 15GB + 输出）"
if (( FREE_GB < MIN_DISK_GB )); then
  warn "可用空间不足 ${MIN_DISK_GB}GB，可能装不下依赖与模型权重"
fi

# CUDA_VISIBLE_DEVICES 只是提示，实际由后续命令继承
info "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<未设置，使用全部 GPU>}"

# LLaMA Factory 版本必须锁定（提前检查，避免装到一半才失败）
if [[ -z "${LF_REF}" ]]; then
  die "LF_REF 未设置：请把 env 里的 LF_REF 设为**已验证的 tag/commit**（例如 LF_REF=v0.9.3 或 40 位 commit sha），不要使用 main 之类的浮动分支"
fi
info "LLaMA Factory 目标版本 LF_REF=${LF_REF}"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  say "CHECK_ONLY=1：环境检查通过，退出（未创建 venv、未安装任何依赖）"
  exit 0
fi

if [[ "${SKIP_TORCH}" == "1" ]]; then
  ORIGINAL_LF_PIP_TARGET="${LF_PIP_TARGET}"
  LF_PIP_TARGET="$(strip_torch_extra "${LF_PIP_TARGET}")"
  if [[ "${LF_PIP_TARGET}" != "${ORIGINAL_LF_PIP_TARGET}" ]]; then
    info "已从 LF_PIP_TARGET 移除 torch extra：${ORIGINAL_LF_PIP_TARGET} -> ${LF_PIP_TARGET}"
  fi
fi

# ----------------------------- 2. venv --------------------------------------
say "2/6 创建/复用 venv：${VENV_DIR}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  VENV_CREATE_ARGS=()
  if [[ "${REUSE_CONDA_TORCH}" == "1" ]]; then
    VENV_CREATE_ARGS+=(--system-site-packages)
  fi
  "${PYTHON_BIN}" -m venv "${VENV_CREATE_ARGS[@]}" "${VENV_DIR}"
  info "venv 已创建"
else
  info "venv 已存在，直接复用"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
VENV_PY="${VENV_DIR}/bin/python"
info "venv python: $("${VENV_PY}" -V 2>&1)"
if [[ "${REUSE_CONDA_TORCH}" == "1" ]]; then
  "${VENV_PY}" -c 'import torch; assert torch.cuda.is_available(), "CUDA 不可用"' \
    || die "VENV_DIR 无法读取 Conda 的 CUDA PyTorch。请把 VENV_DIR 指向一个新建目录后重跑，或改用 REUSE_CONDA_TORCH=0"
  info "venv 已成功继承 Conda PyTorch，未复制到 venv 目录"
fi

PIP_FLAGS=(--upgrade)
if [[ -n "${PIP_INDEX_URL_OPT}" ]]; then
  PIP_FLAGS+=(--index-url "${PIP_INDEX_URL_OPT}")
  info "使用自定义 pip 源: ${PIP_INDEX_URL_OPT}"
fi

say "2.1/6 升级 pip/setuptools/wheel"
"${VENV_PY}" -m pip install "${PIP_FLAGS[@]}" pip setuptools wheel

# ----------------------------- 3. torch -------------------------------------
say "3/6 安装 torch（CUDA wheel 源：${TORCH_INDEX_URL}）"
# 官方 README 的 .[torch] extra 会装默认 CUDA 版本；这里显式指定 CUDA 源，
# 以便控制 cu121/cu124 与驱动匹配。REUSE_CONDA_TORCH=1 或 SKIP_TORCH=1 均跳过安装。
if [[ "${SKIP_TORCH}" == "1" ]]; then
  info "SKIP_TORCH=1，跳过 torch 安装，复用当前 venv 可见的 torch"
else
  "${VENV_PY}" -m pip install torch --index-url "${TORCH_INDEX_URL}"
fi
"${VENV_PY}" - <<'PY'
import torch
print(f"[info] torch {torch.__version__} | cuda_available={torch.cuda.is_available()} | "
      f"torch_cuda={torch.version.cuda} | device_count={torch.cuda.device_count()}")
if not torch.cuda.is_available():
    raise SystemExit("[error] torch 检测不到 CUDA：请检查驱动/wheel 的 CUDA 版本是否匹配")
PY

# ----------------------------- 4. LLaMA Factory ------------------------------
say "4/6 获取并安装 LLaMA Factory 源码：${LF_REPO_DIR}"
# LF_REF 必填：必须锁定到已验证的 tag 或 commit，保证环境可复现
if [[ -z "${LF_REF}" ]]; then
  die "LF_REF 未设置：请把 env 里的 LF_REF 设为**已验证的 tag/commit**（例如 LF_REF=v0.9.3 或 40 位 commit sha），不要使用 main 之类的浮动分支"
fi
info "LLaMA Factory 目标版本 LF_REF=${LF_REF}"

if [[ ! -d "${LF_REPO_DIR}/.git" ]]; then
  mkdir -p "${LF_REPO_DIR}"
  git -C "${LF_REPO_DIR}" init -q
  git -C "${LF_REPO_DIR}" remote add origin "${LF_REPO_URL}" 2>/dev/null \
    || git -C "${LF_REPO_DIR}" remote set-url origin "${LF_REPO_URL}"
else
  info "源码仓库已存在，按 LF_REF 重新检出"
fi
# 只取目标 ref（tag 或 commit 都可用），避免整仓克隆
git -C "${LF_REPO_DIR}" fetch --depth 1 origin "${LF_REF}" \
  || die "拉取 LF_REF=${LF_REF} 失败：请确认该 tag/commit 存在于 ${LF_REPO_URL}"
git -C "${LF_REPO_DIR}" checkout -q --detach FETCH_HEAD \
  || die "检出 LF_REF=${LF_REF} 失败"

LF_COMMIT="$(git -C "${LF_REPO_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)"
LF_DESC="$(git -C "${LF_REPO_DIR}" describe --tags --always 2>/dev/null || echo unknown)"
info "LLaMA Factory LF_REF=${LF_REF} commit=${LF_COMMIT} describe=${LF_DESC}"
# 若 LF_REF 本身就是完整 sha，则必须与检出结果一致
if [[ "${LF_REF}" =~ ^[0-9a-f]{40}$ && "${LF_REF}" != "${LF_COMMIT}" ]]; then
  die "检出的 commit (${LF_COMMIT}) 与 LF_REF (${LF_REF}) 不一致"
fi

say "4.1/6 安装 LLaMA Factory（${LF_PIP_TARGET}）"
if [[ -n "${PIP_INDEX_URL_OPT}" ]]; then
  ( cd "${LF_REPO_DIR}" && "${VENV_PY}" -m pip install -e "${LF_PIP_TARGET}" --index-url "${PIP_INDEX_URL_OPT}" )
else
  ( cd "${LF_REPO_DIR}" && "${VENV_PY}" -m pip install -e "${LF_PIP_TARGET}" )
fi

say "4.2/6 固定 NumPy / pyarrow / datasets 兼容版本"
# datasets 的 pyarrow 只有下限约束，pip 可能选中要求 NumPy 2.x 的新版 pyarrow。
# LLaMA Factory v0.9.3 明确要求 numpy<2，因此先固定 datasets，再强制安装兼容组合。
if [[ -n "${PIP_INDEX_URL_OPT}" ]]; then
  "${VENV_PY}" -m pip install "${DATASETS_SPEC}" --index-url "${PIP_INDEX_URL_OPT}"
  "${VENV_PY}" -m pip install --force-reinstall --no-deps "${NUMPY_SPEC}" "${PYARROW_SPEC}" \
    --index-url "${PIP_INDEX_URL_OPT}"
else
  "${VENV_PY}" -m pip install "${DATASETS_SPEC}"
  "${VENV_PY}" -m pip install --force-reinstall --no-deps "${NUMPY_SPEC}" "${PYARROW_SPEC}"
fi
"${VENV_PY}" - <<'PY' || die "NumPy/pyarrow/datasets 依赖仍不兼容，请检查上方 pip 输出"
import datasets
import numpy as np
import pyarrow

print(
    f"[info] numpy {np.__version__} | pyarrow {pyarrow.__version__} | "
    f"datasets {datasets.__version__}"
)
PY

# ----------------------------- 5. bitsandbytes ------------------------------
say "5/6 安装 bitsandbytes（QLoRA 4bit 量化必需）：${BITSANDBYTES_SPEC}"
if [[ -n "${PIP_INDEX_URL_OPT}" ]]; then
  "${VENV_PY}" -m pip install "${BITSANDBYTES_SPEC}" --index-url "${PIP_INDEX_URL_OPT}" \
    || die "bitsandbytes 安装失败：QLoRA 需要它，请检查网络/CUDA 版本（可尝试指定版本，如 bitsandbytes==0.44.1）"
else
  "${VENV_PY}" -m pip install "${BITSANDBYTES_SPEC}" \
    || die "bitsandbytes 安装失败：QLoRA 需要它，请检查网络/CUDA 版本（可尝试指定版本，如 bitsandbytes==0.44.1）"
fi
"${VENV_PY}" - <<'PY' || warn "bitsandbytes 导入/4bit 自检未通过，训练前请再确认（部分容器缺少 libnvJitLink 等系统库）"
try:
    import bitsandbytes as bnb
    print(f"[info] bitsandbytes {getattr(bnb, '__version__', 'unknown')}")
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"[warn] import bitsandbytes 失败: {exc}")
PY

# ----------------------------- 6. 验证 + 环境报告 ----------------------------
say "6/6 验证 llamafactory-cli 并生成环境报告"
CLI_BIN="${VENV_DIR}/bin/llamafactory-cli"
[[ -x "${CLI_BIN}" ]] || die "未找到 ${CLI_BIN}，安装可能未完成"
"${CLI_BIN}" version >/dev/null || die "llamafactory-cli version 执行失败"
"${CLI_BIN}" train -h >/dev/null || die "llamafactory-cli train -h 执行失败"
"${CLI_BIN}" version
"${CLI_BIN}" train -h | head -n 40
info "llamafactory-cli version 与 train -h 验证通过"

# pip show 输出（版本 / 安装位置）
PKGS="llamafactory torch transformers peft trl accelerate datasets pyarrow numpy bitsandbytes deepspeed"
show_versions() {
  for p in ${PKGS}; do
    line="$("${VENV_PY}" -m pip show "${p}" 2>/dev/null | awk -F': ' '/^Version/{print $2}')"
    printf '  %-16s %s\n' "${p}" "${line:-<not installed>}"
  done
}

{
  echo "# LLaMA Factory 云环境安装报告"
  echo "generated_at: $(date -Is)"
  echo "host_kernel: $(uname -srm)"
  echo "workdir: ${WORKDIR}"
  echo "venv_dir: ${VENV_DIR}"
  echo "lf_repo_dir: ${LF_REPO_DIR}"
  echo "lf_repo_url: ${LF_REPO_URL}"
  echo "lf_ref: ${LF_REF}"
  echo "lf_commit: ${LF_COMMIT}"
  echo "lf_describe: ${LF_DESC}"
  echo "lf_pip_target: ${LF_PIP_TARGET}"
  echo "reuse_conda_torch: ${REUSE_CONDA_TORCH}"
  echo "skip_torch: ${SKIP_TORCH}"
  echo "numpy_spec: ${NUMPY_SPEC}"
  echo "pyarrow_spec: ${PYARROW_SPEC}"
  echo "datasets_spec: ${DATASETS_SPEC}"
  echo "hf_endpoint: ${HF_ENDPOINT:-<default https://huggingface.co>}"
  echo "cuda_visible_devices: ${CUDA_VISIBLE_DEVICES:-<all>}"
  echo
  echo "## GPU"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
  echo
  echo "## CUDA"
  if command -v nvcc >/dev/null 2>&1; then nvcc --version | tail -n 2; else echo "nvcc: not found (torch 自带 runtime CUDA)"; fi
  echo
  echo "## Python / torch"
  echo "python_bin: ${PYTHON_BIN} ($(command -v "${PYTHON_BIN}"))"
  echo "python_version: ${PY_VER}"
  echo "venv_python: $("${VENV_PY}" -V 2>&1) ($(command -v "${VENV_PY}"))"
  "${VENV_PY}" - <<'PY'
import torch
print(f"torch: {torch.__version__}")
print(f"torch.version.cuda: {torch.version.cuda}")
print(f"cuda_available: {torch.cuda.is_available()}")
print(f"device_count: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name} {p.total_memory/1024**3:.1f}GB cc{p.major}.{p.minor}")
PY
  echo
  echo "## 关键依赖版本"
  show_versions
  echo
  echo "## pip freeze（完整依赖快照）"
  "${VENV_PY}" -m pip freeze
} > "${ENV_REPORT}" 2>&1

info "环境报告已写入：${ENV_REPORT}"
say "完成"
cat <<EOF
下一步（按 README-server.md 顺序）：
  1) 下载模型：      bash download_model.sh
  2) 准备数据：      转换为 Alpaca、放入 dataset_dir、跑 check_token_length.py
  3) 冒烟训练：      llamafactory-cli train <渲染后的 yaml>（可先 max_samples 调小）
  4) 正式训练：      llamafactory-cli train <渲染后的 yaml>
  5) 评测/推理：     python eval_contract.py / python infer_contract.py
激活环境：source ${VENV_DIR}/bin/activate
EOF
