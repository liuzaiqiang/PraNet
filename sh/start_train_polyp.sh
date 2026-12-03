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
printf 'mode=%s dataset=%s data=%s weight=%s device=%s img=%s batch=%s epochs=%s lr=%s seed=%s workers=%s top_n=%s output=%s\n' "${MODE}" "${DATASET_NAME}" "${DATA_ROOT}" "${PRETRAINED_WEIGHT}" "${DEVICE}" "${IMG_SIZE}" "${BATCH_SIZE}" "${MAX_EPOCHS}" "${BASE_LR}" "${SEED}" "${NUM_WORKERS}" "${TOP_N}" "${OUTPUT_ROOT}"
# 前台 exec 保留退出状态；如需后台，调用者可用 nohup 并记录 PID。本入口不默认启动额外进程。
exec "${PYTHON_BIN}" -u run_polyp.py "${MODE}" --dataset "${DATASET_NAME}" --data-root "${DATA_ROOT}" --pretrained "${PRETRAINED_WEIGHT}" --img-size "${IMG_SIZE}" --batch-size "${BATCH_SIZE}" --epochs "${MAX_EPOCHS}" --lr "${BASE_LR}" --workers "${NUM_WORKERS}" --seed "${SEED}" --top-n "${TOP_N}" --output-root "${OUTPUT_ROOT}" --device "${DEVICE}" "${EXTRA[@]}"
