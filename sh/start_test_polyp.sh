#!/usr/bin/env bash
# 严格执行模式：变量未赋值、命令返回非零或管道中间阶段失败均中止；训练失败时不得把退出状态当成成功。
set -euo pipefail
# 从脚本自身定位仓库根目录，而非依赖执行 bash 时的当前路径；数据及预训练路径始终基于这个根目录向上四级。
# 该变量记录当前 PraNet 仓库根目录而不是脚本所在的 sh 子目录，也不是用户打开终端时的当前目录。先根据 BASH_SOURCE 获取脚本的真实位置，再进入父目录并使用 
# pwd 生成绝对路径，因此从服务器任意目录执行 bash 都能定位同一份项目。后续所有公共数据、预训练权重、日志及模型输出均以这个位置作为相对路径起点。需要特别注意，项目目录层
# 级发生变化时，上四级所指向的共享目录也会变化；此时应先用 realpath 检查，再通过 DATA_ROOT 或 PRETRAINED_WEIGHT 显式覆盖。不要仅为了某个模
# 型训练而把整个数据集复制进仓库。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
# 默认使用指定服务器的 Conda base 与 pranet 环境；启动前必定激活，失败立即退出。
# 该参数表示 Conda 自身安装根目录，例如 miniconda3 所在位置，而非某个虚拟环境的目录。脚本优先读取用户显式设置的 CONDA_BASE，显式留空才通过 conda i
# nfo --base 自动识别已经存在的 Conda 安装。后续 source 其 etc/profile.d/conda.sh，目的在于向非交互 Shell 注册 conda
#  activate 所依赖的函数。只改变本次脚本进程环境，不安装新的 Conda，不编辑服务器全局配置，也不修改 EMCAD 环境。如果命令找不到或文件不存在，启动器会在正式训
# 练前停止并说明原因，避免悄悄使用系统 Python 导致依赖或 CUDA 版本混乱。
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
# 服务器环境路径可填写完整绝对路径，或填写 Conda 环境名；默认是本模型 pranet，不沿用 transunet。
# Bash 的 ${VAR-default} 仅在变量未设置时使用默认值；显式传 CONDA_BASE= 可要求自动发现当前 base。
# 如果服务器路径不一样，直接修改以下两行默认值，或在命令前传入环境变量，无须更改任何 Python 代码。
if [[ -z "${CONDA_BASE}" ]]; then
  command -v conda >/dev/null || { echo "Conda not found; activate base or set CONDA_BASE" >&2; exit 2; }
  CONDA_BASE="$(conda info --base)"
fi
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE}/envs/pranet}"
[[ -n "${CONDA_ENV_PREFIX}" ]] || { echo "Empty CONDA_ENV_PREFIX" >&2; exit 2; }
[[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]] || { echo "Invalid CONDA_BASE: ${CONDA_BASE}" >&2; exit 2; }
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"
# 将有效 Conda 路径传入 Python，写入 config 和 checkpoint；不改变激活方式。
export CONDA_BASE CONDA_ENV_PREFIX
# 当前环境的 Python 解释器；可以传入独立虚拟环境的绝对路径，避免混用解释器。
# 该参数是最终运行 run_polyp.py 的 Python 解释器命令，默认 python，正常情况下它由前面已激活的 Conda 环境提供。也可以明确传入某个虚拟环境下的 
# Python 绝对路径进行可控调试。使用 command -v 验证命令是否存在，可以提前排除拼写错误或环境未激活的问题，但这只能证明可执行文件存在，不能证明 PyTorch、
# Pillow、MedPy 等依赖版本都正确。启动器用 -u 选项关闭标准输出缓冲，使训练日志能够尽快被 tail -f 观察。切换解释器会影响库版本和二进制兼容性，实验配置、日
# 志及依赖清单应记录所使用的实际路径。
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "${PYTHON_BIN}" >/dev/null
printf '[ENV] CONDA_BASE=%s CONDA_ENV_PREFIX=%s ACTIVE=%s PYTHON=%s\n' "${CONDA_BASE}" "${CONDA_ENV_PREFIX}" "${CONDA_PREFIX:-}" "$(command -v "${PYTHON_BIN}")"
# 选择物理 GPU；CUDA_VISIBLE_DEVICES 只暴露选定设备，PyTorch 内部 cuda:0 是可见设备的逻辑编号。
# CUDA_VISIBLE_DEVICES决定PyTorch进程能看到哪些物理GPU，默认取CUDA_DEVICE=0。指定1时物理第二张卡通常在程序内部映射为cuda:0
# ，不能混用物理与逻辑编号。它不会改变显卡功率，也不代表启用了多卡训练。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
# 将Python标准输出和错误尽可能及时写入nohup日志，方便使用tail -f跟踪当前epoch及异常。缓冲设置影响日志可见性，不改变模型训练、随机种子或GPU计算语义
# 。
export PYTHONUNBUFFERED=1
# 禁止Python自动加入用户级site-packages，减少系统环境或其他工程依赖污染pranet独立环境的风险。它不安装或删除软件，也不保证所有依赖版本正确。
export PYTHONNOUSERSITE=1
# 数据集目录名必须与公共数据目录实际名称一致，例如 ColonDB、ClinicDB、Kvasir；不要为每个模型重新划分。
# 这是共享 Polyp 根目录下具体数据集的文件夹名称，默认 ColonDB，与 EMCAD 参考工程采用的内部划分组织方式对应。它不是数据集下载链接，也不是任意可替换的实验标签
# ：程序会在 DATA_ROOT 下拼接这个值，并检查 train、val、test 对应的 images 和 masks。对于 Kvasir、ClinicDB 等数据集，应填写
# 共享目录中真实存在的名称，大小写在 Linux 上必须一致。当前 PraNet V1 仅支持二分类息肉任务，不得将此参数设为 Synapse 就声称支持九类别器官分割。这个值还
# 参与模型输出目录、日志文件名以及 checkpoint 数据划分一致性检查。
DATASET_NAME="${DATASET_NAME:-ColonDB}"
# EMCAD 真实参考路径为项目根向上四级/data/polyp/target；每个数据集下应存在 train/val/test/images 与 masks。
# 该变量表示所有目标息肉数据集的公共根目录，而不是 ColonDB 自己的 train 或 images 目录。默认值从当前 PraNet 项目根向上四级，再拼接 data/po
# lyp/target；这个路径来自指定 EMCAD 参考分支的启动代码，不是随意猜测的布局。训练与测试会在它的下一级追加 DATASET_NAME 和相应划分名称，保持多模型共
# 享同一份样本。若共享目录不在标准层级，可以调用脚本时显式设置 DATA_ROOT。不要在模型项目内重复复制数据，也不要用本模型程序删除、移动、随机重划分公共原始数据。路径存在仅
# 代表目录结构正确，文件配对、标签合法性、重复图像和病例级泄漏仍需进一步检查。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/polyp/target}"
# 正式训练默认要求 CUDA；只有调试时才显式传 DEVICE=cpu，不能把 CPU 测试结果解释为 GPU 验收。
# 此变量用于告诉 PyTorch 使用 CUDA 还是 CPU，默认 cuda，因为正式训练目标是 NVIDIA GPU 服务器。它与 CUDA_VISIBLE_DEVICES 
# 作用不同，后者限制进程能看见哪些物理显卡，而 DEVICE 决定模型及张量真正迁移到哪种计算设备。比如选择 CUDA_DEVICE=1 后，程序通常只看见一张卡，此时 DEVI
# CE=cuda 或 cuda:0 指的是被映射后的逻辑设备。CPU 只适用于小规模调试，不应据此报告 GPU 推理速度或显存验收结果。指定 cuda 而环境中无法访问 NVID
# IA GPU 时，Python 入口会明确报错，而不是静默退回 CPU 使数小时训练失去预期性能。
DEVICE="${DEVICE:-cuda}"
# 必须指定完整分割 checkpoint；测试不需要额外的 ImageNet 编码器权重，模型配置由 checkpoint 恢复。
# 该变量是验证或测试阶段需要加载的完整分割模型文件，必须由调用者明确提供。它不同于四级共享目录下的 ImageNet 编码器权重，通常来自本项目自己的 model_pth 超参数
# 实验目录。程序会从 checkpoint 恢复模型配置、输入尺寸及相关数据指纹，并严格检查参数名称和形状。正式测试只能使用独立验证集确定的 best.pth；不自动搜索共享目录
# 、最新文件或测试指标最高的候选，因为这些方式可能选错模型或引入测试选择偏差。可以显式提供绝对路径，也可以使用相对项目根的路径；脚本最终解析为绝对路径，便于生成和该权重对应的独立
# 测试输出目录。
CKPT="${CKPT:-}"
# 无效 checkpoint 无法创建其旁边的 test_results；失败信息单独持久化到项目根 logs。
if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
  mkdir -p "${PROJECT_DIR}/logs"
  FAILURE_LOG="$(mktemp "${PROJECT_DIR}/logs/test_load_failed_$(date +%Y%m%d_%H%M%S)_XXXXXXXX.log")"
  printf '[LOAD_FAILED] role=segmentation_checkpoint path=%s error=missing or unspecified checkpoint\n' "${CKPT}" | tee -a "${FAILURE_LOG}" >&2
  echo "[INFO] Failure log: ${FAILURE_LOG}" >&2
  exit 2
fi
# SPLIT=val 执行验证；默认 test 只用于已固定权重的最终评价，训练期间不进行测试集推理。
# 此变量选择当前评估使用的数据划分，只接受 val 或 test。val 是独立验证集，允许用于训练过程中的模型选择和预定规则检查；test 是正式留出的评价集，不应参与选择超参
# 数、最佳轮次或预测阈值。统一 PraNet 入口针对 ColonDB 等内部划分实验保留这一约束，不能把其他数据集作为同一内部验证集使用。专用 start_val 脚本会明确设
# 置 val，专用 start_test_colondb 脚本设置 test。变量会传入 Python 并决定实际读取哪个数据目录，也会影响评估结果子目录名称。若原作者外部泛化协
# 议不同，应单独标注，不能将其与此内部划分的指标混为同一实验。
SPLIT="${SPLIT:-test}"
case "${SPLIT}" in val|test) ;; *) exit 2;; esac
# 概率图以 float32 NPY 无损保存；磁盘紧张默认0。掩膜、原图和误差图始终按实际预测保存。
# 该开关控制是否额外保存用于当前二值化预测的浮点概率图，默认0以减少磁盘占用。设置1时程序保存原图尺寸的 float32 NPY 数组，方便后续在不重新推理的情况下分析置信度分布
# 或生成高质量展示图；它不是严格意义上经过校准的临床概率，因为原作者后处理还包含逐图 min-max 归一化。无论是否开启此项，参与评价的二值 Prediction、GT、原图、
# Overlay 和 FP/FN 误差图都会保存。禁止用导出的概率图在正式测试集上反复调整阈值再报告最佳结果。浮点数组占用约为原图高乘宽乘四字节，批量保存前应结合实际样本数评估空
# 间。
SAVE_PROBABILITY="${SAVE_PROBABILITY:-0}"
# 该数组保存根据显式开关生成的额外Python命令行选项，使用双引号数组展开能保留各元素边界，避免空格分割或未启用选项时传入空字符串。训练PROFILE和测试SAVE_PR
# OBABILITY分别在对应入口追加选项。
EXTRA=()
case "${SAVE_PROBABILITY}" in 1) EXTRA+=(--save-probability);; 0) ;; *) exit 2;; esac
# 校验数据集名与测试目录；训练配置、数据指纹及 best.pth 与 best_validation.json 一致性检查由 Python 入口执行。
[[ "${DATASET_NAME}" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid DATASET_NAME" >&2; exit 2; }
CKPT="$(realpath -- "${CKPT}")"
# 以当前时间戳和随机字节组合产生本次任务唯一标识，供Python生成同一实验路径并写入配置。它不是超参数，也不作为模型筛选依据；重复运行相同配置时仍应得到独立结果。
RUN_ID="$(date +%Y%m%d%H%M%S)_$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')"
# 验证或测试目录跟随明确指定的完整分割checkpoint，目录名包含划分及Run ID。每次创建新目录，保存完整日志、指标和真实预测，不覆盖历史运行。
RUN_DIR="$(dirname "${CKPT}")/test_results/${SPLIT}_${RUN_ID}"
mkdir -p "$(dirname "${RUN_DIR}")"
# 原子创建测试目录，既捕获初始化错误，也防止误覆盖已经存在的测试结果。
mkdir "${RUN_DIR}"
# 这是本次任务唯一的完整日志文件。训练日志名含主要超参数和Run ID；测试日志位于具体权重对应的独立评估目录。nohup接管标准输出和标准错误，Python在后台使用St
# reamHandler，不对同一文件重复写日志。
LOG_FILE="${RUN_DIR}/test.log"
# 记录真实Python工作进程PID，而非仅记录启动器Shell进程。查看或停止任务前先读取文件并核对ps命令行，防止操作系统重用PID后误操作其他进程。PID文件存在不意
# 味着模型运行成功。
PID_FILE="${RUN_DIR}/python.pid"
# 用于保存Python最终退出码。0表示进程正常退出，其他数值表示异常或信号中断；没有退出码文件时可能仍在执行，也可能监护进程被外部清理。正式科研验收还必须检查具体报告及数
# 据，不可只看退出码。
STATUS_FILE="${RUN_DIR}/exit_code"
# 记录nohup监护Shell的PID，监护进程等待真实Python并写退出码。它与Python工作PID分离，便于排查后台任务生命周期。通常停止训练应操作确认过身份的Py
# thon进程，而不是随意终止监护进程。
SUPERVISOR_FILE="${RUN_DIR}/supervisor.pid"
(set -o noclobber; : > "${LOG_FILE}")
printf "[INFO] RUN_ID=%s\n" "${RUN_ID}" >> "${LOG_FILE}"
printf '[ENV] CONDA_BASE=%s CONDA_ENV_PREFIX=%s ACTIVE=%s PYTHON=%s\n' "${CONDA_BASE}" "${CONDA_ENV_PREFIX}" "${CONDA_PREFIX:-}" "$(command -v "${PYTHON_BIN}")" >> "${LOG_FILE}"
printf 'split=%s checkpoint=%s dataset=%s data=%s device=%s save_probability=%s\n' "${SPLIT}" "${CKPT}" "${DATASET_NAME}" "${DATA_ROOT}" "${DEVICE}" "${SAVE_PROBABILITY}" | tee -a "${LOG_FILE}"
printf '[STARTUP] time=%s CUDA_VISIBLE_DEVICES=%s RUN_PURPOSE=%s\n' "$(date '+%F %T %z')" "${CUDA_VISIBLE_DEVICES}" "${RUN_PURPOSE:-}" | tee -a "${LOG_FILE}"
for kind in images masks; do
  [[ -d "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/${kind}" ]] || { echo "[LOAD_FAILED] role=dataset_directory path=${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/${kind} error=missing directory" | tee -a "${LOG_FILE}" >&2; exit 2; }
done
# 统一绝对 checkpoint 路径，使测试日志与实际权重保持同一实验目录。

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
# $!读取最近一次后台启动的nohup监护进程PID。真实Python在监护Shell内另行启动并写入PID_FILE，因此不能将两个编号混用。启动器短暂等待PID握手后返
# 回，不阻塞到训练完成。
SUPERVISOR_PID=$!
printf "%s\n" "${SUPERVISOR_PID}" > "${SUPERVISOR_FILE}"
# 队列内部专用：外层队列本身已在后台，此处等待真实监护子进程完成，不能只等待启动器返回。
# 单次 bash 启动默认不进入该分支，原有 nohup、PID、日志和快速返回行为保持不变。
# 等待返回值与监护进程写入的退出码必须一致；缺少退出文件时视为失败，禁止队列误启动下一 seed。
if [[ "${PRANET_QUEUE_WAIT:-0}" == "1" ]]; then
  echo "[INFO] RUN_ID=${RUN_ID}"
  echo "[INFO] LOG_FILE=${LOG_FILE}"
  echo "[INFO] PID_FILE=${PID_FILE}"
  echo "[INFO] SUPERVISOR_PID=${SUPERVISOR_PID}"
  echo "[INFO] EXIT_CODE_FILE=${STATUS_FILE}"
  rc=0
  wait "${SUPERVISOR_PID}" || rc=$?
  if [[ ! -s "${STATUS_FILE}" ]] || [[ "$(cat "${STATUS_FILE}")" != "${rc}" ]]; then
    echo "[ERROR] Supervisor exit status missing or inconsistent" >&2
    exit 3
  fi
  exit "${rc}"
fi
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
