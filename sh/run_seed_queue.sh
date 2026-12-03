#!/usr/bin/env bash
# PraNet 同一数据集多随机种子串行调度，沿用 EMCAD 的 dataset-key + seeds 调用格式。
# 默认后台运行；真正等待每个训练/测试进程退出的逻辑在 utils/seed_queue.py，
# 不复制训练、模型、损失、数据加载代码，也不会改变现有单次入口的行为。
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
# 两项 Conda 配置继承通用训练/测试入口默认值。可按服务器路径直接修改，也可在命令前覆盖。
# CONDA_BASE 指 Conda 安装根，不是环境路径；空值表示从 PATH 查询现有 Conda。
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
if [[ -z "${CONDA_BASE}" ]]; then
  command -v conda >/dev/null || { echo "Conda not found" >&2; exit 2; }
  CONDA_BASE="$(conda info --base)"
fi
# 指定绝对环境路径或环境名，训练和测试子进程将自动 source 并 activate；不能默默使用系统环境。
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE}/envs/pranet}"
[[ -n "${CONDA_ENV_PREFIX}" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]] || { echo "Invalid Conda configuration" >&2; exit 2; }
export CONDA_BASE CONDA_ENV_PREFIX
# 队列只使用 Python 标准库，默认使用已安装 Conda base 的解释器；训练仍使用目标虚拟环境。
QUEUE_PYTHON="${QUEUE_PYTHON:-${CONDA_BASE}/bin/python}"
command -v "${QUEUE_PYTHON}" >/dev/null || { echo "Queue Python not found" >&2; exit 2; }
# 与单次入口一致，默认 ColonDB；通过 DATASET_NAME 选择真实存在且已准备 train/val/test 的息肉数据集。
export DATASET_NAME="${DATASET_NAME:-ColonDB}"
# train：只连续训练；train_test：全部训练完成后，再用各自验证最优 best.pth 逐个测试。
export QUEUE_MODE="${QUEUE_MODE:-train}"
# 0 默认失败即停止；1 允许一个已确认退出的失败任务之后继续，最终仍报告非零退出码。
export CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
# 日志记录实验目的；不会传入网络或改变损失。CUDA_DEVICE、IMG_SIZE、BATCH_SIZE、MAX_EPOCHS、
# BASE_LR、NUM_WORKERS、DATA_ROOT、PRETRAINED_WEIGHT、OUTPUT_ROOT 等变量原样继承。
export RUN_PURPOSE="${RUN_PURPOSE:-未填写}"
# 启动前验证所有参数，避免半途才发现 seed 非法或数据集类型错误；允许重复 seed，按输入顺序独立运行。
"${QUEUE_PYTHON}" utils/seed_queue.py --check "$@"
# 每次队列单独保存日志、队列 PID、退出码、逐任务结果，绝不扫描或覆盖旧实验。
mkdir -p "${PROJECT_DIR}/logs"
QUEUE_DIR="$(mktemp -d "${PROJECT_DIR}/logs/seed_queue_${DATASET_NAME}_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
nohup "${QUEUE_PYTHON}" -u utils/seed_queue.py --run-dir "${QUEUE_DIR}" "$@" > "${QUEUE_DIR}/queue.log" 2>&1 < /dev/null &
QUEUE_PID=$!
printf '%s\n' "${QUEUE_PID}" > "${QUEUE_DIR}/queue.pid"
printf '[QUEUE] PID=%s\n[QUEUE] QUEUE_DIR=%s\n[QUEUE] LOG_FILE=%s/queue.log\n[QUEUE] EXIT_CODE_FILE=%s/exit_code\n' "${QUEUE_PID}" "${QUEUE_DIR}" "${QUEUE_DIR}" "${QUEUE_DIR}"
printf '查看进度：tail -f "%s/queue.log"\n' "${QUEUE_DIR}"
