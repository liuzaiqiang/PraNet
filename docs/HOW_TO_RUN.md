# 运行手册
以下命令面向目标服务器，未在本次会话运行。先保存本地未提交文件，不要强制覆盖实验数据。
    git switch codex_deal_1
    git pull --ff-only origin codex_deal_1
    git rev-parse HEAD
    bash sh/install_pranet.sh
等待安装任务自行结束，检查启动输出给出的 exit_code 和 install.log；确认0且实际 CUDA/合成检查通过后执行：
    conda activate pranet
    python -c "import torch, PIL, medpy, thop; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
    nvidia-smi
    python -m compileall -q lib utils run_polyp.py MyTrain.py MyTest.py tests
    for f in sh/*.sh; do bash -n "$f" || exit 1; done
    python -m unittest discover -s tests -p test_reproduction.py -v
检查共享目录和权重：
    realpath ../../../../data/polyp/target
    realpath ../../../../pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth
    ls ../../../../data/polyp/target/ColonDB/{train,val,test}/{images,masks}
    sha256sum ../../../../pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth
若路径不同显式设置 DATA_ROOT、PRETRAINED_WEIGHT；不要复制数据集。
先小规模预检（默认 batch16、三尺度；如果OOM，单独记录调试batch后重新以正式配置预检）：
    DATASET_NAME=ColonDB bash sh/start_smoke_polyp.sh
    DATASET_NAME=Kvasir bash sh/start_smoke_polyp.sh
    DATASET_NAME=ClinicDB bash sh/start_smoke_polyp.sh
通过前述验收后才执行训练：
    bash sh/start_train_colondb.sh
    DATASET_NAME=Kvasir bash sh/start_train_polyp.sh
    DATASET_NAME=ClinicDB bash sh/start_train_polyp.sh
    DATASET_NAME=ETIS bash sh/start_train_polyp.sh
    DATASET_NAME=CVC-300 bash sh/start_train_polyp.sh
ETIS/CVC-300 仅当已有内部统一train/val/test时才允许，名字按真实目录配置；它们在原论文主要是测试数据。七个启动器默认后台运行，直接执行 bash 即可，无需手动追加 nohup 或 &。启动输出中的 PID、LOG_FILE、PID_FILE、EXIT_CODE_FILE 对应同一次任务。
    CUDA_DEVICE=0 PROFILE=1 bash sh/start_smoke_polyp.sh
使用独立验证集选定的最佳权重，以下 RUN 为实际输出目录：
    RUN=/absolute/path/to/actual/run
    CKPT="$RUN/best.pth"
    CKPT="$CKPT" bash sh/start_val_colondb.sh
    CKPT="$CKPT" bash sh/start_test_colondb.sh
其他数据集：
    DATASET_NAME=Kvasir CKPT="$CKPT" bash sh/start_val_polyp.sh
    DATASET_NAME=Kvasir CKPT="$CKPT" bash sh/start_test_polyp.sh
务必使用对应数据集权重，不能拿ColonDB的CKPT替代Kvasir。ClinicDB/ETIS/CVC-300同理。
    SAVE_PROBABILITY=1 CKPT="$CKPT" bash sh/start_test_colondb.sh
测试结果：对应 run/test_results/test_唯一ID/ 下 metrics.csv、summary.json、config.json、test.log、predictions/样本ID。每个样本保留原图、GT、预测、叠加图、FP/FN、error；可选 float32 NPY 概率图。当前没有跨模型论文组合工具，不能声称已经支持。完整恢复训练CLI未实现，latest包含模型和优化器及部分随机状态但不能宣称可精确续训。多seed汇总、原论文外部泛化模式需另外完善。

## 后台运行与进程管理
训练和 smoke 的日志集中到项目根 logs/，文件名包含数据集、模式、输入尺寸、batch、学习率、epoch、seed、Run ID；同名 .pid 存储真实 Python PID，.supervisor.pid 存储 nohup 监护进程 PID，.exit_code 记录真实 Python 退出码。验证和测试在对应 checkpoint 同级 test_results/val_或test_RunID/ 内保存 test.log、python.pid、supervisor.pid、exit_code。启动日志与 Python 日志使用同一文件，避免重复记录。
启动器输出实际路径，以下变量按输出替换：
    tail -f "$LOG_FILE"
    ps -p "$(cat "$PID_FILE")" -o pid,stat,etime,cmd
    cat "$EXIT_CODE_FILE"
退出码文件不存在不等于成功：任务可能仍运行，也可能监护进程被外部终止。退出码0表示 Python 正常退出，不代表指标或正式科研验收已通过。非0时检查完整日志。停止前先核对 ps 命令行，避免 PID 被系统复用后误杀其他任务：
    kill -TERM "$(cat "$PID_FILE")"
关闭 Xshell/SSH 通常不影响 nohup 任务，但服务器重启、会话级 cgroup 清理、调度器终止或 GPU 故障仍会中断运行。不要因冒烟测试启动器已返回就立即开始正式训练，应检查 exit_code 和实际报告。

## 环境安装与作者历史权重
    bash sh/install_pranet.sh
若 conda 不在 PATH，显式设置服务器真实 base：
    CONDA_BASE=/absolute/path/to/miniconda3 bash sh/install_pranet.sh
安装器默认后台，终端输出日志与PID；环境名 pranet，已有同名环境则退出，不覆盖。若安装失败，保留日志，人工处理后再决定是否重建。
统一入口自动激活 CONDA_ENV_PREFIX 指定环境；PYTHON_BIN 可指定解释器，但不会绕过 Conda 激活。公开 Res2Net 文件来源是 https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net50_v1b_26w_4s-3cf99910.pth ，下载到上四级 pretrained_pth/res2net 后核对可信来源及SHA256。
作者旧协议（与统一内部协议不同，非正式验收入口）：
    python MyTrain.py
    python MyTest.py --pth_path /absolute/path/to/author_state_dict.pth
默认作者裸权重为上四级 pretrained_pth/pranet/PraNet-19.pth，默认作者历史数据目录为上四级 data/polyp/TrainDataset 和 TestDataset。新旧 checkpoint 格式不同；旧 MyTest 输出根 results/author_runs/唯一ID，MATLAB 评价若使用新结果请设置 AUTHOR_RESULT_ROOT 为该次运行根。备用ResNet与Jittor/MATLAB未在目标环境验收，不建议混入统一实验。


## 最佳验证权重与独立测试（当前有效协议）
PraNet V1 为二维二分类息肉分割模型，不扩展 Synapse、ACDC 或其他不受原作者支持的数据集。按最新要求，动态 TopN 仅适用于支持 Synapse 的模型，本分支已移除此前误加入 Polyp 的动态榜单、参数、入榜在线测试及相应专用测试文件。训练每轮只进行独立 val 推理，以验证 Dice 严格刷新历史最优为条件保存 best.pth；同分保留较早轮次。best_validation.json 记录最佳 epoch、验证 Dice/IoU。latest.pth 仅保存当前训练状态，不参与模型筛选。history.csv 和逐轮 val CSV 保留。独立 test 入口要求 best.pth 与 best_validation.json 一致，拒绝冒烟权重；训练期间不进行 test 模型推理，预检仍检查数据清单及跨划分重复，不计算测试指标。验证及正式测试保留 eval、inference_mode、完整 state_dict 哈希校验及 RNG 恢复。历史实验产物不删除、不迁移，旧榜单权重不自动视为新协议的 best.pth。EMCAD 参考分支保持只读。

## 多服务器 Conda 配置
训练、验证、测试共用两个通用入口，包装脚本继承它们的配置。安装脚本也接受相同参数。CONDA_BASE 默认 /home/mlf/anaconda3；CONDA_ENV_PREFIX 默认由实际 base 拼接 /envs/pranet，也可指定环境名或任意已有环境绝对路径。显式 CONDA_BASE= 时自动查询 PATH 中 conda 的 base；空 CONDA_ENV_PREFIX 报错。脚本在 nohup 前 source conda.sh 并 activate，失败即退出，不再允许通过 PYTHON_BIN 跳过激活。环境与实际解释器写入日志。安装器拒绝覆盖现有环境或安装到 base，支持按名称或 prefix 创建。
示例（在相应服务器用其实际路径）：
    CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/pranet bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet bash sh/install_pranet.sh
所有启动器仍为后台执行。

## 同一模型多随机种子串行队列（EMCAD 模式）
新增 sh/run_seed_queue.sh 和 utils/seed_queue.py。参考 EMCAD 261129_DySampledtscy_PointRendkndxh 的 sh/run_seed_queue.sh：复用单次训练启动器，依次传入 SEED，等待真正退出才继续。PraNet 单次启动器采用独立 nohup 监护进程，不能直接 source 或 wait 非子进程，因此只增加内部 PRANET_QUEUE_WAIT=1 合约：队列调用时等待监护进程，核对实际退出码；普通单次调用不改变后台行为。外部队列本身默认 nohup 后台运行。

```bash
# 同一数据集仅串行训练三次（默认模式）
DATASET_NAME=ColonDB CUDA_DEVICE=0 bash sh/run_seed_queue.sh polyp 2222 3407 5678

# Kvasir 数据集，统一指定不同服务器的虚拟环境
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet \
DATASET_NAME=Kvasir CUDA_DEVICE=1 bash sh/run_seed_queue.sh polyp 2222 3407 5678

# 可选：所有种子训练结束后，才按顺序测试各自的验证最优 best.pth
QUEUE_MODE=train_test DATASET_NAME=ColonDB bash sh/run_seed_queue.sh polyp 2222 3407 5678

# 可选：某个已确认退出的任务失败后继续其他种子，队列最终仍返回非零
CONTINUE_ON_ERROR=1 bash sh/run_seed_queue.sh polyp 2222 3407 5678
```

- 参数：polyp 为通用启动器键，colondb 为 ColonDB 专用别名；DATASET_NAME 与现有单次入口一致。仅使用本模型既有二分类息肉数据，不扩展 Synapse、ACDC，不引入动态 TopN。种子为 0 到 4294967295 的非负整数，允许重复，按输入顺序运行；每次独立初始化、独立 Run ID。默认 QUEUE_MODE=train，CONTINUE_ON_ERROR=0，RUN_PURPOSE 可记录实验目的。
- CUDA_DEVICE、CONDA_BASE、CONDA_ENV_PREFIX、IMG_SIZE、BATCH_SIZE、MAX_EPOCHS、BASE_LR、NUM_WORKERS、DATA_ROOT、PRETRAINED_WEIGHT、OUTPUT_ROOT 等配置由队列传递至原单次启动器。每个 seed 独立创建模型及优化器，重新加载同一预训练权重，不接续上一 seed。超参数目录结构仍由 run_polyp.py 原逻辑生成。不要在队列运行时修改代码、数据或启动脚本。
- QUEUE_PYTHON 默认 Conda base/bin/python，只用于标准库调度；每个训练/测试启动器仍激活 CONDA_ENV_PREFIX。同一队列严格串行；新增本机同一 Linux 用户、同一 GPU 编号的 PraNet 队列排他锁（/tmp/pranet-seed-queue-UID/gpu_N.lock），不同克隆目录也共享。重复队列立即拒绝启动训练，队列日志及 exit_code 记录失败；锁由控制器和后台子进程继承，最后持有者退出后自动释放，不需要删除锁文件。CUDA_DEVICE 必须为单个非负 GPU 编号；不同 GPU 编号可并行执行独立队列。该锁不覆盖其他用户、其他模型、直接运行 Python 或单次训练入口，不能当作服务器全局 GPU 资源调度器。请保持 GPU 编号映射一致。
- 队列日志在项目根 logs/seed_queue_数据集_时间戳_唯一ID/，包含 queue.log、queue.pid、exit_code、queue_summary.json、train_seed_SEED_YYYYMMDD_HHMMSS.log（启动器输出）及可选 test_seed_SEED_YYYYMMDD_HHMMSS.log。每次训练/测试的详细日志及权重仍按原规则存放；summary 保存实际日志路径、任务退出码、真实 run_dir、best.pth、验证最优指标及可选测试汇总。测试根据同次训练输出的确切目录和 config.json/Run ID/seed 核对权重，不搜索最新目录。只有队列结束且 exit_code 为0才表示所有计划任务成功；非零必须检查日志。队列没有自动断点恢复功能。
- 停止队列：先核对 queue.pid 对应进程确为本队列，再 kill -TERM 该 PID。调度器停止当前独立子进程组并不再启动下一任务。强制 kill -9 调度器无法执行清理逻辑，应避免。若启动器异常留下同组子进程，或任务成功但输出身份核验失败，即使允许继续普通失败也会停止整条队列。
- train_test 模式不在训练期间推理 test；不根据测试指标选模型、调参或重新排序。默认只训练，不访问测试推理。测试结果不用于筛选种子；统计论文结果需预先确定种子列表并如实报告失败运行。

重复种子示例：

```bash
QUEUE_MODE=train_test bash sh/run_seed_queue.sh polyp 2222 2222 3407 2222
```

每个任务启动时独立获取服务器本地秒级时间戳 YYYYMMDD_HHMMSS，队列日志按 seed 和启动时间命名；仅在同秒文件确实存在时追加数字后缀，防止覆盖。task_index 仅用于内部训练/测试关联和汇总，不再作为常规文件名的一部分。同 seed 权重仍位于不同 Run ID 子目录，日志和结果不覆盖。相同 seed 的重复实验可以用于检验复现稳定性，但不得当作不同随机种子统计。

## 实验配置与权重溯源
训练启动时输出 [START]、TRAIN_START，完成数据预检、模型和优化器创建后输出 TRAIN_EFFECTIVE_CONFIG。项目根 logs/ 下原训练日志保留；权重目录 config.json 在预检前先保存初始配置，并随实际配置完善而原子更新；best.pth、latest.pth 内部的 config 字段保存完整最终训练配置。已有 manifest 逐文件 SHA256 完整持久化，但日志只打印各划分数量，避免重复输出大量样本指纹。
新增 runtime：本机启动时间及UTC偏移、hostname、操作系统、Python解释器与版本、命令行 argv、工作目录、PID、Conda路径、CUDA_VISIBLE_DEVICES、GPU型号/显存/计算能力、PyTorch/CUDA/cuDNN、依赖版本、Git commit/branch/已跟踪文件变更状态。只记录实验相关环境变量，不记录全部环境；Git 状态不包含未跟踪文件，不能证明完整工作区可复现。
新增实际配置：网络名称、编码器、输出头、结构损失、梯度裁剪、归一化、实际多尺度尺寸、smoke 实际轮数/批次数限制、参数数量、Adam defaults/param_groups（不含参数张量）、DataLoader 实际样本数/批次数等。均为记录，不调整训练参数。
验证/测试目录新增 evaluation_config.json，单独记录本次运行的设备、运行环境、划分、checkpoint绝对路径及SHA256、训练Run ID/seed/epoch、实际输入尺寸、概率图开关；config.json 保持原训练配置格式。日志分别输出 EVALUATION_START、CHECKPOINT_TRAINING_CONFIG、EVALUATION_EFFECTIVE_CONFIG。测试权重哈希需额外读取一次文件，属于溯源开销。
如需仅查看可信的本项目权重所对应的配置，不必启动训练：
```python
import torch
import json
ckpt = torch.load("/实际路径/best.pth", map_location="cpu")
print("epoch:", ckpt["epoch"])
print(json.dumps(ckpt["config"], ensure_ascii=False, indent=2, default=str))
print("best_validation:", ckpt["best_validation"])
```
不要加载来源不可信的 pickle checkpoint。旧权重不会被改写，也无法自动补回从前未记录的环境信息。

## 文件加载状态日志
统一训练、验证、测试入口记录 [LOAD_START]、[LOAD_SUCCESS]、[LOAD_FAILED] 和必要的 [LOAD_SKIP]。预训练权重只有 torch.load 与 load_state_dict(strict=True) 均成功后才报告 encoder_pretrained 成功；SHA256 单独标明只是文件哈希，不代表模型加载完成。正式评估分别记录 checkpoint_deserialize、best_validation_metadata 校验和 segmentation_checkpoint 严格加载成功，明确跳过不需要的 ImageNet 初始化。冒烟重载同样记录。每次实验首次预检逐样本记录实际解码及校验成功（图像和掩膜路径在同一条样本记录），并记录各划分总数；之后 DataLoader 多轮读取成功不刷屏，解码失败仍输出路径、异常类型和原因。成功提示按进程/角色/文件去重，不缓存文件、不改变加载内容，失败原样抛出。Shell 启动阶段发现缺失权重或数据目录时也将失败写入日志；测试权重缺失且无法创建对应目录时写项目根 logs/test_load_failed_*.log。原作者历史直接调用入口的权重成功提示输出至 stdout；使用 nohup 重定向可持久化。Jittor/MATLAB 历史入口本次未修改。
