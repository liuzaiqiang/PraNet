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
# 训练阶段必须加载官方 Res2Net-50 26w 4s ImageNet 权重；目录名 res2net 为新增约定，实际目录不同可覆盖，不自动下载。
# 此变量指定 Res2Net-50-v1b-26w-4s 的 ImageNet 初始化权重，默认位于项目根向上四级的 pretrained_pth/res2net/res2net
# 50_v1b_26w_4s-3cf99910.pth。它是编码器初始权重，与已经完成息肉分割训练的完整 PraNet checkpoint 不同。训练必须先确认文件来源、哈希及
# 结构对应关系；本脚本不会自动下载文件，也不会在文件不存在时擅自采用随机初始化。模型加载使用 strict=True，使层名或形状不匹配成为明确错误。测试完整分割模型不再重复读取
#  ImageNet 文件。若服务器实际权重子目录不同，可以显式覆盖此参数，但不能为了绕开报错而用其他 ResNet 或其他 Res2Net 变体的文件替代。
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-${PROJECT_DIR}/../../../../pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth}"
# PPD 与三级 RA 使用固定倍率，输入边长需要是32的倍数；352是原论文配置，不套用 EMCAD 的其它数据集尺寸。
# 该变量控制输入网络的正方形边长，默认352像素，来自 PraNet 原论文和官方代码，而不是直接复用 EMCAD 的 Synapse 分辨率。原模型编码器总下采样倍率为32，P
# PD 和各级反向注意力依赖固定倍率插值，因此这里要求合理的32倍数。原始图像经缩放和 ImageNet 归一化后输入模型，预测 logits 在评价阶段重新缩放至原始尺寸再计算
# 指标。作者采用0.75、1、1.25三个训练尺度，默认352实际对应256、352、448；因此显存预检不能只测试352。修改此值会影响空间信息、计算复杂度、训练资源及最终指标
# ，并作为核心超参数保存在输出路径和配置中。
IMG_SIZE="${IMG_SIZE:-352}"
# 原论文每个 batch 为16；每批执行三个尺度的独立优化器更新，显存应按最大尺度和真实 batch 实测。
# 该变量设置 DataLoader 每批读取的图像数量，原作者默认16。应区别一个 DataLoader batch 与一次优化器更新，因为 PraNet 原训练机制对每个批次的
# 三个尺度分别执行前向、损失计算、反向传播与 optimizer.step，因此一个批次通常产生三次实际更新。增大批大小通常提高显存需求，并可能改变 BatchNorm 统计和梯
# 度估计；减小批大小即便能够避免 OOM，也属于会影响实验结果的配置变更，必须记录，而不能静默修改。正式使用 RTX 3090 Ti 时建议先执行同样 batch 与最大尺度44
# 8的真实冒烟测试。末尾不足16张的批次不应被无依据地丢弃，输出路径记录的是配置的批大小而非每一步实际样本数。
BATCH_SIZE="${BATCH_SIZE:-16}"
# 原论文20轮；不套用 EMCAD 的200轮。冒烟模式只执行一轮中的前两个 batch。
# 这是完整训练计划的轮数，默认20，依据原作者论文及训练参数。原始代码 range(1,opt.epoch) 实际只循环19轮，当前分支已显式记录并修正为20轮。一个 epoch
#  指 DataLoader 完整遍历一次训练划分，不等于一次前向或一次 optimizer.step；由于多尺度训练，每轮的实际更新次数通常约为批次数的三倍。若改变轮数，需要同
# 时考虑原作者的学习率衰减机制及实验预算，不能只根据当前测试结果临时延长训练。冒烟模式独立限制为一轮内两个批次，不将其配置或输出混入正式实验。该参数会进入权重目录及日志名称，使历
# 史模型能够追溯到计划训练轮数。
MAX_EPOCHS="${MAX_EPOCHS:-20}"
# 作者 Adam 初始学习率 1e-4，统一入口默认固定学习率；原代码50轮才衰减，超出默认20轮的扩展策略须另行记录。
# 初始学习率控制 Adam 优化器每次根据梯度与动量估计进行参数调整的步长，默认1e-4，与原作者设置一致。它不是每轮损失的下降比例，也不应随意和其他模型的最优学习率统一。当前统
# 一入口在默认20轮内采用固定学习率，与原作者默认50轮才进行衰减的阶段一致；如果延长超过默认衰减周期，则需要明确另行定义并记录调度规则。过大学习率可能导致训练不稳定，过小则可能
# 收敛缓慢，但具体影响需使用独立验证实验分析。学习率会进入实验路径、启动日志和训练配置，比较不同种子时应确保其他设定一致，不得通过测试结果选择学习率。
BASE_LR="${BASE_LR:-1e-4}"
# DataLoader 子进程数量；内存受限可设置0，在 Linux 上使用多进程前应验证文件读取和共享内存。
# 此参数决定 PyTorch DataLoader 使用多少个独立子进程读取和处理数据，默认4，沿用原作者数据加载器的默认值。它主要影响数据供给效率、主机内存和共享内存压力，并不
# 直接增加网络层数或模型参数。若服务器容器共享内存很小、数据存放于网络磁盘或出现 worker exited 错误，可明确设置0进行定位，此时由主进程串行加载。不同 worker
#  数量也可能影响随机数据增强的行为，因此应保存配置并核对可复现性。不能把 GPU 利用率较低直接归因于 worker 数量；还需观察数据读取、预处理、训练计算和磁盘写入耗时。启
# 动器会把该值传递给 Python，不是仅供展示。
NUM_WORKERS="${NUM_WORKERS:-4}"
# 随机种子记录于配置和输出路径；不同 seed 的结果独立保存，不能按测试成绩选 seed。
# 该参数为实验随机种子，默认2222是当前工程约定，不是原论文明确报告的统一种子。它用于初始化 Python、NumPy 和 PyTorch 随机状态，从而控制模型随机初始化、样
# 本打乱等过程，并写入权重路径及配置。相同种子在不同 CUDA、cuDNN、硬件或 PyTorch 版本上仍不保证每个数值完全相同，因此不能用种子代替环境记录和真实实验验收。对于
# 多个独立种子，应预先确定种子列表，分别保存权重与结果，并按计划报告均值和标准差，不得在测试完成后只选择表现最好的种子。修改此变量不会改变模型拓扑，但可能显著影响训练轨迹和最终实
# 验数值。
SEED="${SEED:-2222}"
# 仅按独立验证集 Dice 保留 N 个候选；同分优先较早 epoch，不在测试阶段重新筛选。
# 该参数指定最多保留多少个由独立验证集 Dice 排名选出的候选权重，默认3。每次验证后按 Dice 从高到低排序，相同指标优先保留较早轮次，以使选择规则在训练前确定。该机制仅在
# 当前实验新建目录中维护候选文件，不清理其他实验或历史模型结果；另有 latest 保存当前训练状态。正式测试入口要求使用 topn.json 的第一名，不允许把多个候选依次放到
# 测试集上再选择最有利结果。较大的 N 会增加磁盘占用，尤其当前完整 checkpoint 还包含 Adam 优化器状态。TOP_N 不等价于多模型集成，也不会在推理时自动平均多
# 个预测。
# 动态 TopN 开关：1 表示按验证 Dice 维护动态前 N，入榜后默认完整测试；0 表示只维护验证最优 best.pth。
# 关闭时不执行训练期间的在线测试，保留独立正式测试入口。此开关不会改变网络、损失或优化器更新。
TOP_N_ENABLED="${TOP_N_ENABLED:-1}"
TOP_N="${TOP_N:-3}"
# 入榜门槛，单位是百分数而不是0~1小数。默认0.0，即不设实际门槛；例如85.0表示验证Dice至少85%。
# 满榜后还必须严格超过当前榜尾分数，不能以测试集 Dice 决定入榜；同分不替换较早epoch。
TOP_N_DICE_THRESHOLD="${TOP_N_DICE_THRESHOLD:-0.0}"
# 1：每个新入榜候选对整个独立测试集执行只读推理并保存指标文件名；0：关闭在线测试，保留完全独立的最终测试。
# 运行轨迹使用测试集时应在论文如实披露；不能依据测试结果调参或选模型，否则构成测试集信息泄漏风险。
TOP_N_TEST_ENABLED="${TOP_N_TEST_ENABLED:-1}"
[[ "${TOP_N_ENABLED}" =~ ^[01]$ && "${TOP_N_TEST_ENABLED}" =~ ^[01]$ && "${TOP_N}" =~ ^[1-9][0-9]*$ && "${TOP_N_DICE_THRESHOLD}" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "Invalid TopN parameters" >&2; exit 2; }
# 训练权重目录包含数据集、编码器、图像尺寸、batch、epoch、学习率、seed 及唯一时间戳。
# 这是本项目新训练产物的输出根目录，默认项目根下 model_pth，与数据集和预训练权重共享目录的职责不同。程序根据数据集、编码器、输入尺寸、批大小、训练轮数、学习率、随机种子
# 及唯一 Run ID 逐层创建新的实验目录，使不同配置和重复运行的权重不会覆盖。冒烟测试位于 SMOKE_TEST 子树，正式训练位于 Polyp 子树。训练日志仍集中在项目根
#  logs 下，而验证和测试目录跟随具体权重。不要将 OUTPUT_ROOT 指向公共数据集目录，也不要把新训练权重混入原作者预训练文件目录。若磁盘有限，应先测量实际 chec
# kpoint 和预测文件大小再安排输出空间。
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
# MODE=smoke 与正式 train 隔离；冒烟权重不能用于正式测试，避免无意混入论文指标。
# 该变量决定启动正式训练还是有限步骤的 smoke 冒烟测试，默认 train。通用冒烟包装脚本会将其设置为 smoke，随后复用相同的训练入口、模型、损失和数据配置，只限制实际
# 训练批次数及验证样本数，并在单独目录保存结果。冒烟的作用是检查真实文件读取、预训练加载、前后向、梯度、参数更新、验证及权重重载等流程，不用于获得正式论文指标。冒烟退出成功也不证
# 明完整训练一定不会出现后期问题，更不能把其权重送入正式测试。后台启动成功仅表示任务进程创建成功，应等待对应日志和退出码记录，确认具体验收内容后再决定是否启动正式训练。
MODE="${MODE:-train}"
case "${MODE}" in train|smoke) ;; *) echo "Invalid MODE" >&2; exit 2;; esac
# 可选执行原作者 THOP 统计；该工具可能漏计自定义算子，不应无说明与其它复杂度口径比较。
# 这是0或1的开关，默认0，设置1时在训练入口调用原作者的 CalParams 方法，使用 THOP 统计模型参数和前向计算量。它不改变网络的核心计算结构，也不应为了得到更小的复
# 杂度数值而关闭原本参与计算的预测头。统计时输入通常为单张三通道图像，分辨率使用 IMG_SIZE，结果与训练中最大多尺度输入的计算量不同。THOP 对插值、逐元素操作及自定义计
# 算可能统计不完整，原作者称为 FLOPs 的值也不宜擅自乘二后直接对比。若需要正式论文横向比较，还应统一统计口径、输入尺寸与工具版本。开启本选项会增加一次额外的前向及统计开销。
PROFILE="${PROFILE:-0}"
# 该数组保存根据显式开关生成的额外Python命令行选项，使用双引号数组展开能保留各元素边界，避免空格分割或未启用选项时传入空字符串。训练PROFILE和测试SAVE_PR
# OBABILITY分别在对应入口追加选项。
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
# 在拼接日志文件名之前拒绝非法或路径穿越形式的数值。
[[ "${IMG_SIZE}" =~ ^[0-9]+$ && "${BATCH_SIZE}" =~ ^[0-9]+$ && "${MAX_EPOCHS}" =~ ^[0-9]+$ && "${SEED}" =~ ^[0-9]+$ && "${BASE_LR}" =~ ^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]] || { echo "Invalid numeric hyperparameter" >&2; exit 2; }
# 保留 EMCAD 风格：训练日志集中于项目根 logs，不埋在超参数目录最深层；唯一时间戳和随机后缀防止覆盖。
# 以当前时间戳和随机字节组合产生本次任务唯一标识，供Python生成同一实验路径并写入配置。它不是超参数，也不作为模型筛选依据；重复运行相同配置时仍应得到独立结果。
RUN_ID="$(date +%Y%m%d%H%M%S)_$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')"
# 训练日志统一放在项目根logs目录，参考EMCAD训练日志的组织习惯。权重仍进入核心超参数逐层拼接目录，两者通过相同Run ID及config关联，避免定位历史实验时混淆
# 。
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
# 这是本次任务唯一的完整日志文件。训练日志名含主要超参数和Run ID；测试日志位于具体权重对应的独立评估目录。nohup接管标准输出和标准错误，Python在后台使用St
# reamHandler，不对同一文件重复写日志。
LOG_FILE="${LOG_DIR}/train_${DATASET_NAME}_${MODE}__imgSize${IMG_SIZE}_batchSize${BATCH_SIZE}_lr${BASE_LR}_epo${MAX_EPOCHS}_seed${SEED}_${RUN_ID}.log"
# 记录真实Python工作进程PID，而非仅记录启动器Shell进程。查看或停止任务前先读取文件并核对ps命令行，防止操作系统重用PID后误操作其他进程。PID文件存在不意
# 味着模型运行成功。
PID_FILE="${LOG_FILE%.log}.pid"
# 用于保存Python最终退出码。0表示进程正常退出，其他数值表示异常或信号中断；没有退出码文件时可能仍在执行，也可能监护进程被外部清理。正式科研验收还必须检查具体报告及数
# 据，不可只看退出码。
STATUS_FILE="${LOG_FILE%.log}.exit_code"
# 记录nohup监护Shell的PID，监护进程等待真实Python并写退出码。它与Python工作PID分离，便于排查后台任务生命周期。通常停止训练应操作确认过身份的Py
# thon进程，而不是随意终止监护进程。
SUPERVISOR_FILE="${LOG_FILE%.log}.supervisor.pid"
# 以 noclobber 创建新日志，绝不覆盖旧任务日志；配置与随后 stdout/stderr 写入同一文件。
(set -o noclobber; : > "${LOG_FILE}")
printf "[INFO] RUN_ID=%s\n" "${RUN_ID}" >> "${LOG_FILE}"
printf '[ENV] CONDA_BASE=%s CONDA_ENV_PREFIX=%s ACTIVE=%s PYTHON=%s\n' "${CONDA_BASE}" "${CONDA_ENV_PREFIX}" "${CONDA_PREFIX:-}" "$(command -v "${PYTHON_BIN}")" >> "${LOG_FILE}"
printf '[TOPN] enabled=%s n=%s val_dice_threshold_percent=%s online_test=%s\n' "${TOP_N_ENABLED}" "${TOP_N}" "${TOP_N_DICE_THRESHOLD}" "${TOP_N_TEST_ENABLED}" | tee -a "${LOG_FILE}"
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
' pranet-worker "${PID_FILE}" "${STATUS_FILE}" "${PYTHON_BIN}" -u run_polyp.py "${MODE}" --dataset "${DATASET_NAME}" --data-root "${DATA_ROOT}" --pretrained "${PRETRAINED_WEIGHT}" --img-size "${IMG_SIZE}" --batch-size "${BATCH_SIZE}" --epochs "${MAX_EPOCHS}" --lr "${BASE_LR}" --workers "${NUM_WORKERS}" --seed "${SEED}" --top-n "${TOP_N}" --topn-enabled "${TOP_N_ENABLED}" --topn-threshold "${TOP_N_DICE_THRESHOLD}" --topn-test-enabled "${TOP_N_TEST_ENABLED}" --output-root "${OUTPUT_ROOT}" --device "${DEVICE}" "${EXTRA[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &
# $!读取最近一次后台启动的nohup监护进程PID。真实Python在监护Shell内另行启动并写入PID_FILE，因此不能将两个编号混用。启动器短暂等待PID握手后返
# 回，不阻塞到训练完成。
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
