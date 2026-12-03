#!/usr/bin/env bash
# 严格执行模式：变量未赋值、命令返回非零或管道中间阶段失败均中止；训练失败时不得把退出状态当成成功。
set -euo pipefail
# 从脚本自身定位仓库根目录，而非依赖执行 bash 时的当前路径；数据及预训练路径始终基于这个根目录向上四级。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
# 可显式传入 Conda 根路径与环境路径；不默认修改现有 EMCAD 环境。若二者都未传入则使用当前已激活环境。
CONDA_BASE="${CONDA_BASE:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
if [[ -n "${CONDA_BASE}" || -n "${CONDA_ENV_PREFIX}" ]]; then
  [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" && -n "${CONDA_ENV_PREFIX}" ]] || { echo "Invalid Conda configuration" >&2; exit 2; }
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV_PREFIX}"
fi
# 当前环境的 Python 解释器；可以传入独立虚拟环境的绝对路径，避免混用解释器。
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "${PYTHON_BIN}" >/dev/null
# 选择物理 GPU；CUDA_VISIBLE_DEVICES 只暴露选定设备，PyTorch 内部 cuda:0 是可见设备的逻辑编号。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
# 数据集目录名必须与公共数据目录实际名称一致，例如 ColonDB、ClinicDB、Kvasir；不要为每个模型重新划分。
DATASET_NAME="${DATASET_NAME:-ColonDB}"
# EMCAD 真实参考路径为项目根向上四级/data/polyp/target；每个数据集下应存在 train/val/test/images 与 masks。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/polyp/target}"
# 正式训练默认要求 CUDA；只有调试时才显式传 DEVICE=cpu，不能把 CPU 测试结果解释为 GPU 验收。
DEVICE="${DEVICE:-cuda}"
# 必须指定完整分割 checkpoint；测试不需要额外的 ImageNet 编码器权重，模型配置由 checkpoint 恢复。
CKPT="${CKPT:-}"
[[ -n "${CKPT}" && -f "${CKPT}" ]] || { echo "Specify existing CKPT" >&2; exit 2; }
# SPLIT=val 执行验证；默认 test 只用于已固定权重的最终评价，禁止反复测试 TopN 后选最佳。
SPLIT="${SPLIT:-test}"
case "${SPLIT}" in val|test) ;; *) exit 2;; esac
# 概率图以 float32 NPY 无损保存；磁盘紧张默认0。掩膜、原图和误差图始终按实际预测保存。
SAVE_PROBABILITY="${SAVE_PROBABILITY:-0}"
EXTRA=()
case "${SAVE_PROBABILITY}" in 1) EXTRA+=(--save-probability);; 0) ;; *) exit 2;; esac
# 校验数据集名与测试目录；训练配置、数据指纹及 rank1 权重检查由 Python 入口执行。
[[ "${DATASET_NAME}" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid DATASET_NAME" >&2; exit 2; }
for kind in images masks; do
  [[ -d "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/${kind}" ]] || { echo "Missing directory: ${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/${kind}" >&2; exit 2; }
done
# 统一绝对 checkpoint 路径，使测试日志与实际权重保持同一实验目录。
CKPT="$(realpath -- "${CKPT}")"
RUN_ID="$(date +%Y%m%d%H%M%S)_$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')"
RUN_DIR="$(dirname "${CKPT}")/test_results/${SPLIT}_${RUN_ID}"
mkdir -p "$(dirname "${RUN_DIR}")"
# 原子创建测试目录，既捕获初始化错误，也防止误覆盖已经存在的测试结果。
mkdir "${RUN_DIR}"
LOG_FILE="${RUN_DIR}/test.log"
PID_FILE="${RUN_DIR}/python.pid"
STATUS_FILE="${RUN_DIR}/exit_code"
SUPERVISOR_FILE="${RUN_DIR}/supervisor.pid"
(set -o noclobber; : > "${LOG_FILE}")
printf "[INFO] RUN_ID=%s\n" "${RUN_ID}" >> "${LOG_FILE}"
printf 'split=%s checkpoint=%s dataset=%s data=%s device=%s save_probability=%s\n' "${SPLIT}" "${CKPT}" "${DATASET_NAME}" "${DATA_ROOT}" "${DEVICE}" "${SAVE_PROBABILITY}" | tee -a "${LOG_FILE}"
# nohup 监护进程负责等待真实 Python 进程并记录退出码；关闭 SSH 后仍能继续执行（前提是服务器未主动清理会话进程）。
# Python PID 与监护 PID 分开记录，停止任务时应向 Python PID 发送 TERM；exit_code=0 才表示程序正常退出。
nohup env PRANET_RUN_ID="${RUN_ID}" PRANET_LAUNCH_LOG="${LOG_FILE}" bash -c '
  pid_file=$1; status_file=$2; shift 2
  "$@" &
  child=$!
  printf "%s\n" "$child" > "${pid_file}.tmp"
  mv -f -- "${pid_file}.tmp" "$pid_file"
  # wait 返回真实 Python 的退出码；不启用 errexit，保证失败时也能写状态文件。
  wait "$child"
  rc=$?
  printf "%s\n" "$rc" > "${status_file}.tmp"
  mv -f -- "${status_file}.tmp" "$status_file"
  printf "[INFO] Python exit_code=%s at %s\n" "$rc" "$(date "+%F %T")"
  exit "$rc"
' pranet-worker "${PID_FILE}" "${STATUS_FILE}" "${PYTHON_BIN}" -u run_polyp.py "${SPLIT}" --dataset "${DATASET_NAME}" --data-root "${DATA_ROOT}" --checkpoint "${CKPT}" --device "${DEVICE}" "${EXTRA[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &
SUPERVISOR_PID=$!
printf "%s\n" "${SUPERVISOR_PID}" > "${SUPERVISOR_FILE}"
# 等待短暂的 PID 握手，而不是等待训练完成；启动成功不代表训练或测试已经通过。
for ((i=0; i<100; i++)); do
  [[ -s "${PID_FILE}" || -s "${STATUS_FILE}" ]] && break
  kill -0 "${SUPERVISOR_PID}" 2>/dev/null || break
  sleep 0.05
done
echo "[INFO] RUN_ID=${RUN_ID}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] SUPERVISOR_PID=${SUPERVISOR_PID}"
echo "[INFO] EXIT_CODE_FILE=${STATUS_FILE}"
if [[ -s "${PID_FILE}" ]]; then echo "[INFO] PID=$(cat "${PID_FILE}")"; fi
if [[ -s "${STATUS_FILE}" ]]; then
  rc=$(cat "${STATUS_FILE}")
  echo "[INFO] Process already exited: ${rc}"
  exit "${rc}"
fi
if [[ ! -s "${PID_FILE}" ]] || ! kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "[ERROR] Background Python startup not confirmed; inspect ${LOG_FILE}" >&2
  exit 1
fi
echo "[INFO] Background process started; follow: tail -f \"${LOG_FILE}\""
