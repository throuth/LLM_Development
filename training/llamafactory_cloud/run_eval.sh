#!/usr/bin/env bash
# 统一的基础模型评测入口：自动加载 .env、激活项目 venv 并归档结果。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 每次执行都重新读取同目录 .env，并导出其中变量供 Python 读取。
set -a
source "${SCRIPT_DIR}/.env"
set +a

# 防止变量为空时把输出路径展开成 /base_test.json 之类的错误位置。
: "${VENV_DIR:?VENV_DIR 未设置}"
: "${MODEL_DIR:?MODEL_DIR 未设置}"
: "${DATA_DIR:?DATA_DIR 未设置}"
: "${WORKDIR:?WORKDIR 未设置}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

BASE_RUN="${WORKDIR}/logs/base_eval_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${BASE_RUN}" "${WORKDIR}/logs"
echo "${BASE_RUN}" > "${WORKDIR}/logs/LATEST_BASE_EVAL_DIR"

echo "输出目录：${BASE_RUN}"

python "${SCRIPT_DIR}/eval_contract.py" \
  --data-dir "${DATA_DIR}" \
  --model-dir "${MODEL_DIR}" \
  --split test \
  --limit 0 \
  --batch-size 1 \
  --max-new-tokens 2560 \
  --out-json "${BASE_RUN}/base_test.json" \
  --out-md "${BASE_RUN}/base_test.md"
