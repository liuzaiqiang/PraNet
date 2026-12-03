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


## 动态 TopN 与在线测试轨迹（2026-12-04）
参考只读 EMCAD 261129_DySampledtscy_PointRendkndxh 的 trainer.py、train_synapse.py、utils/synapse_candidate_selection.py 及 test_topn_port.py：Synapse 每轮用 test_vol 的 Dice 作为验证排序，符合门槛且未满榜或严格超过榜尾才计算全指标；满榜同分不替换较早轮次。该分支的 train_polyp.py 实际只按独立 val Dice 刷新 best.pth。PraNet 主入口 run_polyp.py 移植动态规则并适配独立 train/val/test。
- TOP_N_ENABLED=1 默认动态榜单；0 仅保留验证最优 best.pth，不进行在线 test。另有 latest.pth，不计入榜单 N。
- TOP_N=3 默认容量，可改成任意正整数。TOP_N_DICE_THRESHOLD=0.0 默认门槛，单位为百分数（85.0 表示验证 Dice 至少85%）；若无候选达标，榜单为空，不能猜选正式测试权重。
- TOP_N_TEST_ENABLED=1 默认在每次真正入榜时完整推理 test（全部样本，非抽样）；0 关闭在线测试，保存 epoch_NNN.pth。smoke 不进行在线测试，仍隔离保存。
- 每轮先只读验证，计算 Dice/IoU 等重叠指标，不计算 HD95/ASSD；验证 CSV 中表面指标空值表示未计算。仅入榜候选计算完整 test Dice、HD95、IoU、ASSD 等。测试 Dice 为百分数写入 epoch_NNN_dice_XX.XXXX_hd95_YY.YYYY.pth，HD95 为原图像素，全部无有效表面距离时文件名明确为 nan；不伪造0。
- 排名字段 dice/val_dice 始终是验证 Dice 小数，test_dice 是另外的观察指标。topn.json 是当前榜单；topn_history.csv 保留所有曾入榜候选，包括已淘汰者；history.csv 保留每轮轨迹；topn_test/epoch_NNN/metrics.csv、summary.json 保留所有入榜完整测试的逐样本结果和汇总（不批量导出图片）。先保存候选及原子发布榜单，再删除本次实验被淘汰的权重；不删除别的实验目录或历史指标。关闭 TopN 时 best.pth 被当前更优验证候选覆盖。
- evaluate_readonly 以 model.eval、torch.inference_mode 执行，接口不接收 optimizer，无 backward/step；评估前后比较完整 state_dict SHA256（含 BN 缓冲区），发生变化立即拒绝保存并中止；恢复 Python/NumPy/torch 随机状态。每个新训练轮次恢复 model.train。测试指标不参与梯度、学习率、训练停止条件或榜单。
- 注意：反复观察 test 并据此人工调参或选模型仍属于测试信息泄漏，即使没有梯度更新。正式盲测建议 TOP_N_TEST_ENABLED=0，固定验证榜首后再运行 test；已在线观察的 test 不可再宣称是未接触的独立盲测集。独立 test 入口仍只接受验证榜首；历史 MyTrain.py 为原作者联合训练外测协议，不是本统一 TopN 训练入口。
- Synapse/ACDC 在 PraNet V1 中明确拒绝；不存在12病例训练评估代码。参考 EMCAD Synapse 评估使用 eval 与 no_grad，不执行 backward 或 optimizer.step，12病例参与权重选择，语义为验证而非独立盲测。EMCAD 分支未修改。

## 多服务器 Conda 配置
训练、验证、测试共用两个通用入口，包装脚本继承它们的配置。安装脚本也接受相同参数。CONDA_BASE 默认 /home/mlf/anaconda3；CONDA_ENV_PREFIX 默认由实际 base 拼接 /envs/pranet，也可指定环境名或任意已有环境绝对路径。显式 CONDA_BASE= 时自动查询 PATH 中 conda 的 base；空 CONDA_ENV_PREFIX 报错。脚本在 nohup 前 source conda.sh 并 activate，失败即退出，不再允许通过 PYTHON_BIN 跳过激活。环境与实际解释器写入日志。安装器拒绝覆盖现有环境或安装到 base，支持按名称或 prefix 创建。
示例（在相应服务器用其实际路径）：
    CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/pranet TOP_N=10 TOP_N_DICE_THRESHOLD=85.0 bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet TOP_N=5 TOP_N_TEST_ENABLED=0 bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet bash sh/install_pranet.sh
所有启动器仍为后台执行。
