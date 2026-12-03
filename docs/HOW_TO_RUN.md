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
ETIS/CVC-300 仅当已有内部统一train/val/test时才允许，名字按真实目录配置；它们在原论文主要是测试数据。所有启动器前台运行；若自行 nohup，保留 PID 和退出状态。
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
