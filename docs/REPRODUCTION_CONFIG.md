# 复现配置
默认新入口：run_polyp.py；旧 MyTrain/MyTest 保留作历史协议核对，不作为统一论文实验入口。
输入352×352 RGB、ImageNet mean/std、Res2Net50-v1b-26w-4s、四个单通道 logits、Adam lr=0.0001、batch=16、epochs=20、worker=4、seed=2222。
作者多尺度：0.75/1/1.25，每个尺度分别优化一次；352 实际缩放为256/352/448（Python round 规则）。训练标签沿用原作者双线性软监督；原始评价标签严格二值。
加权 BCE 和加权 IoU 对四个输出等权求和。梯度裁剪逐元素[-0.5,0.5]。不默认增加 AMP、增强、weight decay、暖启动、学习率搜索。统一入口固定LR；默认20轮内与作者50轮衰减间隔一致，超过50轮则不等价，需另行决定。
独立验证每轮，以 mDice 严格刷新最高值为准保存 best.pth，同分保留较早 epoch。训练期间不执行 test 推理；正式 test 入口只接受与 best_validation.json 匹配的 best.pth，拒绝 SMOKE checkpoint。
评估：最后一个 RA2 logits 恢复原图尺寸后 sigmoid、逐图 minmax、>=0.5。两空 Dice/IoU=1，HD95/ASSD=0；单空 HD95/ASSD=NaN，不参与有限值均值并报告 defined 数量。表面距离为像素，非毫米；MedPy 默认连通性。标准差为总体标准差 ddof=0。
预训练：上四级 pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth。真实文件来源及哈希需由目标机确认；训练严格加载完整分类骨干，测试不加载该文件。
独立环境候选 pranet：Python 3.9、PyTorch 1.11.0+cu113、torchvision 0.12.0+cu113、NumPy 1.24.4、SciPy 1.10.1、Pillow 9.5.0、SimpleITK 2.3.1、MedPy 0.5.2、THOP 0.1.1.post2209072238。由 sh/install_pranet.sh 后台安装，未在目标机运行。需记录 pip freeze、nvidia-smi、conda list。作者旧 Jittor/MATLAB 入口未统一适配。

新增默认路径集中管理及超参数输出层级，作者旧入口也使用 AuthorPolyp/dataset_TrainDataset/encoder_res2net50/img_352/batch_16/epochs_20/lr_0.0001/seed_2222/RunID。正式统一checkpoint必须显式指定，不能用作者裸权重替代。Synapse 原作者18/12划分约束不适用于 V1；Polyp 独立验证规则保持。


## 最佳验证权重与独立测试（当前有效协议）
PraNet V1 为二维二分类息肉分割模型，不扩展 Synapse、ACDC 或其他不受原作者支持的数据集。按最新要求，动态 TopN 仅适用于支持 Synapse 的模型，本分支已移除此前误加入 Polyp 的动态榜单、参数、入榜在线测试及相应专用测试文件。训练每轮只进行独立 val 推理，以验证 Dice 严格刷新历史最优为条件保存 best.pth；同分保留较早轮次。best_validation.json 记录最佳 epoch、验证 Dice/IoU。latest.pth 仅保存当前训练状态，不参与模型筛选。history.csv 和逐轮 val CSV 保留。独立 test 入口要求 best.pth 与 best_validation.json 一致，拒绝冒烟权重；训练期间不进行 test 模型推理，预检仍检查数据清单及跨划分重复，不计算测试指标。验证及正式测试保留 eval、inference_mode、完整 state_dict 哈希校验及 RNG 恢复。历史实验产物不删除、不迁移，旧榜单权重不自动视为新协议的 best.pth。EMCAD 参考分支保持只读。

## 多服务器 Conda 配置
训练、验证、测试共用两个通用入口，包装脚本继承它们的配置。安装脚本也接受相同参数。CONDA_BASE 默认 /home/mlf/anaconda3；CONDA_ENV_PREFIX 默认由实际 base 拼接 /envs/pranet，也可指定环境名或任意已有环境绝对路径。显式 CONDA_BASE= 时自动查询 PATH 中 conda 的 base；空 CONDA_ENV_PREFIX 报错。脚本在 nohup 前 source conda.sh 并 activate，失败即退出，不再允许通过 PYTHON_BIN 跳过激活。环境与实际解释器写入日志。安装器拒绝覆盖现有环境或安装到 base，支持按名称或 prefix 创建。
示例（在相应服务器用其实际路径）：
    CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/pranet bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet bash sh/install_pranet.sh
所有启动器仍为后台执行。

多种子：使用 sh/run_seed_queue.sh polyp 2222 3407 5678，默认只训练，QUEUE_MODE=train_test 可在所有训练结束后依次测试各自 best.pth。其他参数沿用单次启动器，失败默认停止。每个种子独立初始化，原数据划分及验证最优选择保持不变；不扩展 Synapse/ACDC、不添加 TopN。详情见 HOW_TO_RUN.md。

队列安全补充：同一 Linux 主机、用户及 GPU 编号的 PraNet 队列使用 flock 排他锁；第二个队列不启动训练。退出码缺失或不一致视为调度故障，即使 CONTINUE_ON_ERROR=1 也停止。锁不影响单次入口及其他模型；不是全局 GPU 资源管理。

允许队列重复 seed，保留输入顺序与每次运行；task_index 区分每个任务，独立 Run ID 区分权重，测试与对应训练 checkpoint 绑定。

每个队列任务启动时读取服务器本地秒级时间戳，日志按 stage_seed_SEED_YYYYMMDD_HHMMSS.log 命名；同秒实际冲突才追加后缀。task_index 仅用于内部关联，模型权重路径不变。

训练配置溯源：config.json 与 checkpoint.config 持久化实际启动参数、运行环境、Git tracked 状态、数据/预训练指纹、实际 Adam 和 DataLoader 配置；启动及预检完成后打印简明配置。验证/测试另存 evaluation_config.json（含 checkpoint SHA256），原训练 config.json 格式保留。详见 HOW_TO_RUN.md。
