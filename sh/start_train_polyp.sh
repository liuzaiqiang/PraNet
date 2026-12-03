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
# 训练阶段必须加载官方 Res2Net-50 26w 4s ImageNet 权重；目录名 res2net 为新增约定，实际目录不同可覆盖，不自动下载。
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-${PROJECT_DIR}/../../../../pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth}"
# PPD 与三级 RA 使用固定倍率，输入边长需要是32的倍数；352是原论文配置，不套用 EMCAD 的其它数据集尺寸。
IMG_SIZE="${IMG_SIZE:-352}"
# 原论文每个 batch 为16；每批执行三个尺度的独立优化器更新，显存应按最大尺度和真实 batch 实测。
BATCH_SIZE="${BATCH_SIZE:-16}"
# 原论文20轮；不套用 EMCAD 的200轮。冒烟模式只执行一轮中的前两个 batch。
MAX_EPOCHS="${MAX_EPOCHS:-20}"
# 作者 Adam 初始学习率 1e-4，统一入口默认固定学习率；原代码50轮才衰减，超出默认20轮的扩展策略须另行记录。
BASE_LR="${BASE_LR:-1e-4}"
# DataLoader 子进程数量；内存受限可设置0，在 Linux 上使用多进程前应验证文件读取和共享内存。
NUM_WORKERS="${NUM_WORKERS:-4}"
# 随机种子记录于配置和输出路径；不同 seed 的结果独立保存，不能按测试成绩选 seed。
SEED="${SEED:-2222}"
# 仅按独立验证集 Dice 保留 N 个候选；同分优先较早 epoch，不在测试阶段重新筛选。
TOP_N="${TOP_N:-3}"
# 训练权重目录包含数据集、编码器、图像尺寸、batch、epoch、学习率、seed 及唯一时间戳。
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
# MODE=smoke 与正式 train 隔离；冒烟权重不能用于正式测试，避免无意混入论文指标。
MODE="${MODE:-train}"
case "${MODE}" in train|smoke) ;; *) echo "Invalid MODE" >&2; exit 2;; esac
# 可选执行原作者 THOP 统计；该工具可能漏计自定义算子，不应无说明与其它复杂度口径比较。
PROFILE="${PROFILE:-0}"
EXTRA=()
case "${PROFILE}" in 1) EXTRA+=(--profile);; 0) ;; *) exit 2;; esac
[[ -f "${PRETRAINED_WEIGHT}" ]] || { echo "Missing weight: ${PRETRAINED_WEIGHT}" >&2; exit 2; }
# 检查数据目录与数据集名，避免将明显无效的任务放入后台；实际样本、权重内容和 GPU 仍由 Python 严格校验。
[[ "${DATASET_NAME}" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid DATASET_NAME" >&2; exit 2; }
for split in train val test; do
  for kind in images masks; do
    [[ -d "${DATA_ROOT}/${DATASET_NAME}/${split}/${kind}" ]] || { echo "Missing directory: ${DATA_ROOT}/${DATASET_NAME}/${split}/${kind}" >&2; exit 2; }
  done
done
# 保留 EMCAD 风格：训练日志集中于项目根 logs，不埋在超参数目录最深层；唯一时间戳和随机后缀防止覆盖。
RUN_ID="$(date +%Y%m%d%H%M%S)_$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${DATASET_NAME}_${MODE}__imgSize${IMG_SIZE}_batchSize${BATCH_SIZE}_lr${BASE_LR}_epo${MAX_EPOCHS}_seed${SEED}_${RUN_ID}.log"
PID_FILE="${LOG_FILE%.log}.pid"
STATUS_FILE="${LOG_FILE%.log}.exit_code"
SUPERVISOR_FILE="${LOG_FILE%.log}.supervisor.pid"
# 以 noclobber 创建新日志，绝不覆盖旧任务日志；配置与随后 stdout/stderr 写入同一文件。
(set -o noclobber; : > "${LOG_FILE}")
printf "[INFO] RUN_ID=%s\n" "${RUN_ID}" >> "${LOG_FILE}"
printf 'mode=%s dataset=%s data=%s weight=%s device=%s img=%s batch=%s epochs=%s lr=%s seed=%s workers=%s top_n=%s output=%s\n' "${MODE}" "${DATASET_NAME}" "${DATA_ROOT}" "${PRETRAINED_WEIGHT}" "${DEVICE}" "${IMG_SIZE}" "${BATCH_SIZE}" "${MAX_EPOCHS}" "${BASE_LR}" "${SEED}" "${NUM_WORKERS}" "${TOP_N}" "${OUTPUT_ROOT}" | tee -a "${LOG_FILE}"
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
' pranet-worker "${PID_FILE}" "${STATUS_FILE}" "${PYTHON_BIN}" -u run_polyp.py "${MODE}" --dataset "${DATASET_NAME}" --data-root "${DATA_ROOT}" --pretrained "${PRETRAINED_WEIGHT}" --img-size "${IMG_SIZE}" --batch-size "${BATCH_SIZE}" --epochs "${MAX_EPOCHS}" --lr "${BASE_LR}" --workers "${NUM_WORKERS}" --seed "${SEED}" --top-n "${TOP_N}" --output-root "${OUTPUT_ROOT}" --device "${DEVICE}" "${EXTRA[@]}" \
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
