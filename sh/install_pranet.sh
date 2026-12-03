#!/usr/bin/env bash
# 原作者 Python3.6/PyTorch1.1 早于 Ampere；独立环境采用较早的 CUDA11.3 构建，不修改 base 或 EMCAD。
set -Eeuo pipefail
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
# 安装日志采用 EMCAD 的独立任务目录，保留每次失败证据。
LOG_ROOT="${INSTALL_LOG_ROOT:-${PROJECT_DIR}/sh/logs}"
# 已安装的 Conda 根目录；默认自动查询，无需再安装 Miniconda。
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
if [[ -z "${CONDA_BASE}" ]]; then
  command -v conda >/dev/null || { echo "找不到 conda，请先激活 base 或设置 CONDA_BASE" >&2; exit 2; }
  CONDA_BASE="$(conda info --base)"
fi
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE}/envs/pranet}"
[[ -n "${CONDA_ENV_PREFIX}" ]] || { echo "Empty CONDA_ENV_PREFIX" >&2; exit 2; }
# 安装到与训练启动器一致的路径。名称也可以显式指定；不允许把依赖装入 base。
if [[ "${CONDA_ENV_PREFIX}" == */* ]]; then
  CONDA_ENV_PREFIX="$(realpath -m -- "${CONDA_ENV_PREFIX}")"
  [[ "${CONDA_ENV_PREFIX}" != "$(realpath -- "${CONDA_BASE}")" ]] || { echo "Refusing to install into base" >&2; exit 2; }
else
  [[ "${CONDA_ENV_PREFIX}" != base ]] || { echo "Refusing to install into base" >&2; exit 2; }
fi
export CONDA_BASE CONDA_ENV_PREFIX
[[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]] || exit 2
# 默认 nohup 后台执行，内部 --foreground 分支只运行一次真正安装。
if [[ "${1:-}" != "--foreground" ]]; then
  mkdir -p "${LOG_ROOT}"
  RUN_LOG_DIR="$(mktemp -d "${LOG_ROOT}/install_pranet_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
  RUN_LOG_DIR="$(realpath "${RUN_LOG_DIR}")"
  nohup env RUN_LOG_DIR="${RUN_LOG_DIR}" bash "${SCRIPT_PATH}" --foreground > "${RUN_LOG_DIR}/install.log" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "${RUN_LOG_DIR}/installer.pid"
  printf '[STARTED] PID=%s\nLOG_FILE=%s/install.log\nEXIT_CODE_FILE=%s/exit_code\n' "$!" "${RUN_LOG_DIR}" "${RUN_LOG_DIR}"
  printf '查看进度：tail -f "%s/install.log"\n' "${RUN_LOG_DIR}"
  exit 0
fi
shift
: "${RUN_LOG_DIR:?请通过正常安装入口启动}"
trap 'rc=$?; printf "%s\n" "$rc" > "${RUN_LOG_DIR}/exit_code"; echo "[EXIT] code=$rc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# 分阶段记录日志；pipefail 确保任何安装命令失败均停止，不掩盖错误。
step() {
  local key="$1"; shift
  echo "[STEP START] ${key} $(date '+%F %T')"
  "$@" 2>&1 | tee "${RUN_LOG_DIR}/${key}.log"
  echo "[STEP COMPLETE] ${key}"
}
# 独立环境默认 pranet 路径，也支持自定义环境名称或绝对路径，发现已存在则拒绝覆盖。
ENV_NAME="${CONDA_ENV_PREFIX}"
# 官方 CUDA 11.3 wheel 索引，镜像必须提供同名同版本二进制包。
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu113}"
# 普通 Python 包镜像，可通过环境变量覆盖，不更改全局配置。
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
# Conda 软件源，仅影响本次创建。
CONDA_CHANNEL="${CONDA_CHANNEL:-conda-forge}"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "仅支持 Linux x86_64 NVIDIA 服务器" >&2; exit 2; }
source "${CONDA_BASE}/etc/profile.d/conda.sh"
command -v nvidia-smi >/dev/null || { echo "未发现 NVIDIA 驱动工具" >&2; exit 2; }
step 01_gpu nvidia-smi --query-gpu=name,driver_version --format=csv
ENV_JSON="$(conda env list --json)"
if "${CONDA_BASE}/bin/python" -c 'import json,sys,pathlib; target=sys.argv[2]; paths=[pathlib.Path(p) for p in json.loads(sys.argv[1])["envs"]]; sys.exit(0 if any(p.resolve()==pathlib.Path(target).resolve() if "/" in target else p.name==target for p in paths) else 1)' "${ENV_JSON}" "${ENV_NAME}"; then
  echo "目标环境已存在；不覆盖，请先人工检查。"
  exit 2
fi
if [[ "${ENV_NAME}" == */* ]]; then
  [[ ! -e "${ENV_NAME}" ]] || { echo "目标路径已存在，拒绝覆盖" >&2; exit 2; }
  ENV_ARGS=(--prefix "${ENV_NAME}")
else
  ENV_ARGS=(--name "${ENV_NAME}")
fi
# Python3.9 和 PyTorch1.11 支持新入口所需 inference_mode/assert_close；比直接使用2.x更接近原环境。
step 02_conda_create conda create -y "${ENV_ARGS[@]}" --override-channels -c "${CONDA_CHANNEL}" python=3.9 pip
conda activate "${ENV_NAME}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="${PIP_INDEX}" MPLBACKEND=Agg
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT
step 03_pip_tools python -m pip install --retries 4 pip==24.3.1 setuptools==69.5.1 wheel==0.43.0
# NumPy 1.x 避免旧 torch 与 NumPy2 ABI 冲突；MedPy 0.5.2 需要较新的科学计算依赖。
step 04_numeric python -m pip install --retries 4 numpy==1.24.4 scipy==1.10.1 Pillow==9.5.0 SimpleITK==2.3.1
step 05_torch python -m pip install --retries 4 --extra-index-url "${TORCH_INDEX}" 'torch==1.11.0+cu113' 'torchvision==0.12.0+cu113'
step 06_project python -m pip install --retries 4 MedPy==0.5.2 thop==0.1.1.post2209072238
step 07_pip_check python -m pip check
cd "${PROJECT_DIR}"
# 合成 CUDA 数据：核查四头输出、有限梯度、参数更新，不访问真实数据和预训练文件，不启动正式训练。
python - <<'PY' 2>&1 | tee "${RUN_LOG_DIR}/08_gpu_runtime.log"
import torch, torchvision, numpy, scipy, PIL, medpy, thop
from lib.PraNet_Res2Net import PraNet
from run_polyp import structure_loss, check_heads
assert torch.__version__ == "1.11.0+cu113", torch.__version__
assert torchvision.__version__ == "0.12.0+cu113", torchvision.__version__
assert torch.version.cuda == "11.3", torch.version.cuda
assert torch.cuda.is_available(), "CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("CUDA arch:", torch.cuda.get_arch_list())
device = torch.device("cuda:0")
model = PraNet(pretrained=False).to(device).train()
x = torch.randn(2,3,64,64,device=device)
y = (torch.rand(2,1,64,64,device=device) > .7).float()
optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
before = model.agg1.conv5.weight.detach().clone()
optimizer.zero_grad()
heads = model(x)
check_heads(heads,x)
loss = sum(structure_loss(z,y) for z in heads)
assert torch.isfinite(loss)
loss.backward()
for p in (model.agg1.conv5.weight,model.ra4_conv5.conv.weight,model.ra3_conv4.conv.weight,model.ra2_conv4.conv.weight):
    assert p.grad is not None and torch.isfinite(p.grad).all()
optimizer.step()
torch.cuda.synchronize()
assert not torch.equal(before,model.agg1.conv5.weight.detach())
print("GPU synthetic train step passed; real dataset smoke remains required.")
PY
step 09_python_syntax python -m compileall -q lib utils run_polyp.py MyTrain.py MyTest.py tests
for script in sh/*.sh; do bash -n "${script}"; done
step 10_synthetic_tests env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -p "test_*.py" -v
python -m pip freeze > "${RUN_LOG_DIR}/pip-freeze.txt"
conda list --explicit > "${RUN_LOG_DIR}/conda-explicit.txt"
echo "[SUCCESS] ${CONDA_PREFIX}; conda activate ${CONDA_ENV_PREFIX}"
echo "安装及合成测试通过不等于真实数据/GPU正式batch验收通过。"
