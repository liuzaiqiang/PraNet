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
printf 'split=%s checkpoint=%s dataset=%s data=%s device=%s save_probability=%s\n' "${SPLIT}" "${CKPT}" "${DATASET_NAME}" "${DATA_ROOT}" "${DEVICE}" "${SAVE_PROBABILITY}"
# 测试输出独立存放于 checkpoint 同级 test_results 下，每次生成唯一目录，避免覆盖既有预测。
exec "${PYTHON_BIN}" -u run_polyp.py "${SPLIT}" --dataset "${DATASET_NAME}" --data-root "${DATA_ROOT}" --checkpoint "${CKPT}" --device "${DEVICE}" "${EXTRA[@]}"
