# 运行手册
以下命令面向目标服务器，未在本次会话运行。先保存本地未提交文件，不要强制覆盖实验数据。
    git switch codex_deal_1
    git pull --ff-only origin codex_deal_1
    git rev-parse HEAD
    conda create -n sld_pranet python=3.10
    conda activate sld_pranet
按实际 NVIDIA 驱动和 CUDA 情况从 PyTorch 官网选择对应 torch、torchvision 安装命令，不要盲目覆盖 EMCAD 环境。
    python -m pip install numpy pillow scipy medpy thop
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
用 TopN 文件第一名定位固定权重，以下 RUN 为实际输出目录：
    RUN=/absolute/path/to/actual/run
    CKPT="$RUN/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))[0]["file"])' "$RUN/topn.json")"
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
