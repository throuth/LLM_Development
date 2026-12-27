#!/usr/bin/env bash
# =============================================================================
# vLLM 部署环境体检（**只读**：不建目录、不改环境、不安装、不启动）
#
# 目的：在动手建环境之前，先看清这台机器能怎么建 vLLM 环境，并确认它与
# LLaMA Factory 训练环境是**物理隔离**的两套 Python / torch / CUDA 依赖。
#
# 用法：
#   bash check_vllm_env.sh                 # 只输出检查结果与建议
#   cp env.example .env && bash check_vllm_env.sh
#
# 检查项：conda / 可用 Python(3.11/3.12) / GPU 驱动与 CUDA / GPU 型号显存 /
#         磁盘 / 已有 env（conda env list 与 venv 双查）/ 训练 env 与 vLLM env 的隔离关系
# 退出码：0 = 通过（无阻塞项）
#         1 = 用法错误（未知参数）
#         2 = 失败：无 GPU、无可用 Python（且无 conda）、或训练/vLLM 环境重叠
# =============================================================================
set -euo pipefail

usage() { sed -n '2,20p' "$0"; }

for a in "$@"; do
  case "${a}" in
    -h|--help) usage; exit 0 ;;
    *) printf '[error] 未知参数：%s\n' "${a}" >&2; usage >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.env"
  set +a
fi

WORKDIR="${WORKDIR:-$(dirname "${SCRIPT_DIR}")}"
VLLM_ENV="${VLLM_ENV:-vllm_contract}"
VLLM_VENV="${VLLM_VENV:-${WORKDIR}/venv_vllm}"
TRAIN_VENV="${TRAIN_VENV:-${WORKDIR}/llamafactory_cloud/venv}"
MIN_DISK_GB="${MIN_DISK_GB:-40}"
PY_CANDIDATES="${PY_CANDIDATES:-python3.12 python3.11 python3}"

say()  { printf '\n==== %s ====\n' "$*"; }
ok()   { printf '[ ok ] %s\n' "$*"; }
warn() { printf '[warn] %s\n' "$*"; }
bad()  { printf '[bad ] %s\n' "$*"; }
rec()  { printf '[建议] %s\n' "$*"; }

echo "vLLM 部署环境体检（只读，不改任何环境）"
echo "WORKDIR=${WORKDIR}"
echo "目标 conda env=${VLLM_ENV} | 目标 venv=${VLLM_VENV}"
echo "训练 venv（用于隔离比对）=${TRAIN_VENV}"

NO_GPU=0
NO_PY=0

# ----------------------------- 1. GPU / CUDA --------------------------------
say "1/6 GPU 与驱动"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_CSV="$(nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true)"
  if [[ -z "${GPU_CSV}" ]]; then
    bad "nvidia-smi 存在但读不到 GPU（驱动未加载？容器未透传 GPU？）"
    NO_GPU=1
  else
    ok "检测到 GPU："
    echo "${GPU_CSV}" | sed 's/^/       /'
    GPU_COUNT="$(printf '%s\n' "${GPU_CSV}" | wc -l | tr -d ' ')"
    MIN_MEM_MB="$(printf '%s\n' "${GPU_CSV}" | awk -F', ' '{gsub(/ MiB/,"",$3); print $3}' | sort -n | head -1)"
    ok "GPU 数=${GPU_COUNT} 单卡最小显存=$(( ${MIN_MEM_MB:-0} / 1024 ))GB"
    if (( ${MIN_MEM_MB:-0} < 20000 )); then
      warn "显存 < 20GB：7B bf16 权重约 15.2GB + KV/激活，可能放不下 6144 上下文；建议 MAX_MODEL_LEN 降到 4096 或改用 4bit/更大卡"
    fi
  fi
  CUDA_DRV="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | head -1 | awk '{print $3}')"
  [[ -n "${CUDA_DRV}" ]] && ok "驱动支持的最高 CUDA 版本：${CUDA_DRV}" || warn "无法从 nvidia-smi 解析 CUDA 版本"
else
  bad "未找到 nvidia-smi：该机器无法运行 vLLM（GPU 推理必需）"
  NO_GPU=1
fi
if command -v nvcc >/dev/null 2>&1; then
  ok "nvcc: $(nvcc --version | grep -o 'release [0-9.]*' | head -1)"
else
  warn "未找到 nvcc（多数情况不需要：vLLM 用预编译 CUDA wheel）"
fi

# ----------------------------- 2. conda -------------------------------------
say "2/6 conda / mamba"
CONDA_KIND=""
CONDA_BIN=""
for c in conda mamba micromamba; do
  if command -v "${c}" >/dev/null 2>&1; then
    CONDA_KIND="${c}"
    CONDA_BIN="$(command -v "${c}")"
    break
  fi
done
CONDA_ENV_EXISTS=0
CONDA_ENV_PREFIX=""
if [[ -n "${CONDA_KIND}" ]]; then
  ok "找到 ${CONDA_KIND}: ${CONDA_BIN}"
  "${CONDA_BIN}" --version 2>/dev/null | sed 's/^/       /' || true
  ok "已有 env 列表："
  "${CONDA_BIN}" env list 2>/dev/null | sed 's/^/       /' || warn "conda env list 执行失败"
  # conda 模式下必须按 `conda env list` 判定目标 env 是否存在（不能只看 VLLM_VENV 路径）
  CONDA_ENV_PREFIX="$("${CONDA_BIN}" env list 2>/dev/null | awk -v n="${VLLM_ENV}" '$1 == n {print $NF}' | head -1 || true)"
  if [[ -n "${CONDA_ENV_PREFIX}" ]]; then
    CONDA_ENV_EXISTS=1
    ok "conda env list 中已存在「${VLLM_ENV}」→ ${CONDA_ENV_PREFIX}"
    if [[ -x "${CONDA_ENV_PREFIX}/bin/python" ]]; then
      info_ver="$("${CONDA_ENV_PREFIX}/bin/python" -V 2>&1 || true)"
      info_vllm="$("${CONDA_ENV_PREFIX}/bin/python" -c 'import vllm;print(vllm.__version__)' 2>/dev/null || echo "未安装")"
      ok "该 env：${info_ver} | vllm=${info_vllm}"
    else
      warn "conda env 目录存在但没有 bin/python（env 可能损坏）"
    fi
  else
    rec "conda env list 中没有「${VLLM_ENV}」：setup_vllm_env.sh 会执行 conda create -n ${VLLM_ENV} python=3.11"
  fi
else
  warn "未找到 conda/mamba/micromamba"
  rec "将走 fallback：python3.11 -m venv ${VLLM_VENV}（需要系统已安装 python3.11 与 python3.11-venv）"
fi

# ----------------------------- 3. Python ------------------------------------
say "3/6 可用 Python（vLLM 需要 3.9~3.12，推荐 3.11/3.12）"
FOUND_PY=""
for cand in ${PY_CANDIDATES}; do
  if command -v "${cand}" >/dev/null 2>&1; then
    ver="$("${cand}" -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])' 2>/dev/null || echo "?")"
    pfx="$("${cand}" -c 'import sys;print(sys.prefix)' 2>/dev/null || echo "?")"
    ok "${cand} -> ${ver} (prefix=${pfx})"
    major="${ver%%.*}"; rest="${ver#*.}"; minor="${rest%%.*}"
    if [[ "${major}" == "3" && ( "${minor}" == "11" || "${minor}" == "12" ) && -z "${FOUND_PY}" ]]; then
      FOUND_PY="${cand}"
    fi
  fi
done
if [[ -n "${CONDA_KIND}" ]]; then
  BASE_PREFIX="$("${CONDA_BIN}" info --base 2>/dev/null || true)"
  if [[ -n "${BASE_PREFIX}" && -x "${BASE_PREFIX}/bin/python" ]]; then
    bver="$("${BASE_PREFIX}/bin/python" -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])' 2>/dev/null || echo "?")"
    ok "conda base python -> ${bver} (${BASE_PREFIX}/bin/python)"
    btorch="$("${BASE_PREFIX}/bin/python" -c 'import torch;print(torch.__version__)' 2>/dev/null || echo "未安装")"
    echo "       base torch: ${btorch}"
    if [[ "${btorch}" != "未安装" ]]; then
      warn "conda base 里已有 torch：**不要**在 base 上直接 pip install vllm 混装，应新建独立 env"
    fi
    bminor="$("${BASE_PREFIX}/bin/python" -c 'import sys;print(sys.version_info[1])' 2>/dev/null || echo 0)"
    if [[ "${bminor}" == "11" || "${bminor}" == "12" ]]; then
      ok "conda base Python ${bver} 可作为 conda create 的克隆源/参考解释器（仍建议新建 env，不装进 base）"
    fi
  fi
fi
if [[ -z "${FOUND_PY}" ]]; then
  bad "未找到 3.11/3.12 解释器"
  NO_PY=1
  rec "conda 可用时：conda create -n ${VLLM_ENV} python=3.11（conda 会自带解释器，不依赖系统 Python）"
  rec "无 conda 时：先安装 python3.11 + python3.11-venv，再跑 setup_vllm_env.sh"
else
  rec "可复用解释器：${FOUND_PY}（新建 venv 用 --copies 隔离，不共享 site-packages）"
fi

# ----------------------------- 4. 磁盘 --------------------------------------
say "4/6 磁盘"
# 只读：WORKDIR 不存在也不创建，退到最近的已存在父目录做 df
PROBE="${WORKDIR}"
while [[ ! -d "${PROBE}" && "${PROBE}" != "/" ]]; do
  PROBE="$(dirname "${PROBE}")"
done
[[ "${PROBE}" == "${WORKDIR}" ]] || rec "WORKDIR=${WORKDIR} 尚不存在（本脚本不创建）；改测最近的已存在目录 ${PROBE}"
if FREE_GB="$(df -Pk "${PROBE}" 2>/dev/null | awk 'NR==2 {printf "%d", $4/1024/1024}')"; then
  ok "${PROBE} 可用 ${FREE_GB}GB（vLLM 依赖约 6~8GB + 模型 15GB + LoRA/输出）"
  (( FREE_GB < MIN_DISK_GB )) && warn "可用空间 < ${MIN_DISK_GB}GB，可能不够" || true
else
  warn "无法读取磁盘信息"
fi

# ----------------------------- 5. 已有环境 ----------------------------------
say "5/6 已有环境盘点"
TRAIN_PY="${TRAIN_VENV}/bin/python"
TRAIN_PREFIX=""
if [[ -x "${TRAIN_PY}" ]]; then
  TVER="$("${TRAIN_PY}" -V 2>&1)"
  TTORCH="$("${TRAIN_PY}" -c 'import torch;print(torch.__version__)' 2>/dev/null || echo "未安装")"
  TRAIN_PREFIX="$("${TRAIN_PY}" -c 'import sys;print(sys.prefix)' 2>/dev/null || echo "")"
  ok "训练 venv 存在：${TRAIN_VENV} | ${TVER} | torch=${TTORCH} | prefix=${TRAIN_PREFIX}"
  if [[ -f "${TRAIN_VENV}/pyvenv.cfg" ]]; then
    ok "训练 venv 是独立 venv（有 pyvenv.cfg）"
  fi
else
  warn "未找到训练 venv：${TRAIN_VENV}（若训练环境还没建，先跑 llamafactory_cloud/setup_llamafactory.sh）"
fi
if [[ -x "${VLLM_VENV}/bin/python" ]]; then
  VVER="$("${VLLM_VENV}/bin/python" -V 2>&1)"
  VVLLM="$("${VLLM_VENV}/bin/python" -c 'import vllm;print(vllm.__version__)' 2>/dev/null || echo "未安装")"
  ok "vLLM venv 已存在：${VLLM_VENV} | ${VVER} | vllm=${VVLLM}"
  if [[ "${VVLLM}" != "未安装" ]]; then
    rec "可直接复用；如需升级：VLLM_VERSION=<精确版本> bash setup_vllm_env.sh"
  fi
else
  rec "vLLM venv 尚不存在：${VLLM_VENV}（conda 模式请看上面的 env list 检查结果）"
fi

# ----------------------------- 6. 隔离结论 ----------------------------------
say "6/6 训练环境 / vLLM 环境隔离检查"
ISOLATED=1
VLLM_PREFIX=""
if [[ "${CONDA_ENV_EXISTS}" == "1" && -n "${CONDA_ENV_PREFIX}" ]]; then
  VLLM_PREFIX="${CONDA_ENV_PREFIX}"
elif [[ -x "${VLLM_VENV}/bin/python" ]]; then
  VLLM_PREFIX="$("${VLLM_VENV}/bin/python" -c 'import sys;print(sys.prefix)' 2>/dev/null || echo "")"
fi

if [[ -n "${VLLM_PREFIX}" && -n "${TRAIN_PREFIX}" ]]; then
  if [[ "${VLLM_PREFIX}" == "${TRAIN_PREFIX}" ]]; then
    bad "vLLM 环境与训练环境的 sys.prefix 相同（${VLLM_PREFIX}）：不是隔离环境"
    ISOLATED=0
  else
    ok "sys.prefix 不同：vllm=${VLLM_PREFIX} / train=${TRAIN_PREFIX}"
  fi
  if [[ -x "${VLLM_PREFIX}/bin/python" ]]; then
    AT="$("${VLLM_PREFIX}/bin/python" -c 'import torch;print(torch.__version__)' 2>/dev/null || echo "未安装")"
    BT="$("${TRAIN_PY}" -c 'import torch;print(torch.__version__)' 2>/dev/null || echo "未安装")"
    ok "torch 版本：vllm 环境=${AT} / 训练环境=${BT}（各自独立，允许不同；不要跨环境复用）"
    if [[ "${AT}" != "未安装" && "${AT}" == "${BT}" ]]; then
      warn "两者 torch 版本恰好相同：仍应保持两个 env 各自安装，避免 site-packages 混用"
    fi
  fi
elif [[ -n "${VLLM_PREFIX}" ]]; then
  ok "vLLM 环境独立存在（${VLLM_PREFIX}；训练 venv 尚未建立，无法比对；建好后请重跑本脚本）"
else
  rec "尚未创建 vLLM env，当前无混装风险；请在独立 env 中安装 vllm（勿装进训练 venv / conda base）"
fi

# 路径层面的重叠：VLLM_VENV 是否就是训练 venv（符号链接也查）
if [[ -d "${VLLM_VENV}" && -d "${TRAIN_VENV}" ]]; then
  RV="$(readlink -f "${VLLM_VENV}" 2>/dev/null || echo "")"
  RT="$(readlink -f "${TRAIN_VENV}" 2>/dev/null || echo "")"
  if [[ -n "${RV}" && "${RV}" == "${RT}" ]]; then
    bad "VLLM_VENV 与 TRAIN_VENV 指向同一目录：请修改 VLLM_VENV"
    ISOLATED=0
  fi
fi
# VLLM_VENV 落在训练 venv 内部同样视为重叠
if [[ -n "${VLLM_VENV}" && -n "${TRAIN_VENV}" ]]; then
  case "$(readlink -f "${VLLM_VENV}" 2>/dev/null || echo "${VLLM_VENV}")" in
    "$(readlink -f "${TRAIN_VENV}" 2>/dev/null || echo "${TRAIN_VENV}")"/*)
      bad "VLLM_VENV 位于训练 venv 目录内：请改到独立目录"
      ISOLATED=0
      ;;
  esac
fi

say "结论"
RC=0
if (( NO_GPU == 1 )); then
  bad "无可用 GPU：vLLM 无法运行，先解决 GPU/驱动再继续"
  RC=2
fi
if (( NO_PY == 1 )) && [[ -z "${CONDA_KIND}" ]]; then
  bad "既无 conda 也无 3.11/3.12 解释器：先安装 python3.11（含 venv）"
  RC=2
fi
if (( ISOLATED == 1 )); then
  ok "隔离结论：vLLM 环境与训练环境相互独立（若尚未创建，则当前无混装）"
else
  bad "隔离结论：检测到环境重叠，必须先修正再部署"
  RC=2
fi

cat <<EOF

退出码：0=通过 / 1=用法错误 / 2=失败（无 GPU、无可用 Python、或环境重叠）；本次 = ${RC}

下一步（本脚本未做任何修改）：
  1) 填写 env.example → .env（VLLM_ENV / VLLM_VERSION / VLLM_HOST / VLLM_PORT / BASE_MODEL_DIR / ADAPTER_DIR）
  2) bash setup_vllm_env.sh        # conda create -n ${VLLM_ENV} python=3.11 或 python3.11 -m venv
  3) bash serve_contract.sh        # 启动 OpenAI 兼容服务（LoRA 热挂载）
  4) python smoke_vllm.py --base-url http://127.0.0.1:\${VLLM_PORT:-8000}/v1

注意：vLLM 服务与训练都会占满 GPU，二者不要同时跑。
EOF

exit "${RC}"
