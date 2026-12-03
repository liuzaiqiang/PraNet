# 改造记录（阶段性）
仅修改 liuzaiqiang/PraNet/codex_deal_1。EMCAD 未写入。原始提交 95f12bd4e32ec954b5069654abae7de9473fd1f5 保留在 Git 历史。
| 文件/定位 | 原行为 → 新行为 | 理由 | 验证 |
|---|---|---|---|
| lib/PraNet_Res2Net.py PraNet.__init__ | 强制预训练 → 显式 pretrained/pretrained_path | 测试不重复依赖骨干文件；不改变模块参数形状 | NOT RUN |
| lib/Res2Net_v1b.py res2net50_v1b_26w_4s | 私有绝对路径 → 公共四级路径/显式覆盖，严格加载 | 服务器可移植 | NOT RUN |
| MyTrain.py structure_loss / main | reduce='none'→reduction='none'；19→20轮；默认共享数据目录 | 修正数学语义与轮数 | NOT RUN |
| utils/utils.py adjust_lr | 当前LR累计乘→初始LR计算 | 避免重复衰减 | NOT RUN |
| utils/dataloader.py paired_files | 排序/跳过→严格stem与尺寸校验 | 防错配，0/1或255二值转换 | NOT RUN |
| MyTest.py | 强制预训练/旧SciPy→strict、no_grad、Pillow、显式分割权重 | 兼容现代依赖 | NOT RUN |
| run_polyp.py | 新入口 | 内部分割协议、数据指纹、独立val、best.pth、日志、原图输出、SMOKE | NOT RUN |
| sh/ 七个入口 | 新增 | 参数集中、中文说明、nohup 后台执行 | NOT RUN |
| tests/test_reproduction.py | 新增 | 合成前后向、重载、指标/数据负例 | NOT RUN |
新入口不改动原网络 forward、RA、RFB、PPD及编码器拓扑。训练/评估协议适配确实可能影响指标，不得称与原论文实验数字等价。
best.pth 仅在本次独立验证 Dice 刷新历史最优时更新；latest 仅更新当前 run；不清理其他历史运行。
待完成：恢复训练CLI及完整随机状态、完整外部泛化协议、统一定性对比绘图、跨seed汇总、详细性能预热测试、全项目200字逐行注释、实际GPU/真实数据验收。

## 后台启动更新
两个通用启动器使用 nohup 监护进程等待真实 Python 并写入 PID/退出码；其余五个包装脚本复用该机制。训练日志位于项目根 logs，测试日志位于 checkpoint 对应 test_results 目录。run_polyp.py 共享启动器生成的唯一 Run ID，避免重复日志或输出路径不一致。未改变模型结构、超参数、数据目录与模型选择策略。服务器真实运行仍未验收。

## 2026-12-04 补充适配：公共路径、旧版 CUDA 环境和日志

本分支原作者代码与统一入口分别保留。默认共享输入均基于仓库根目录（不是 sh/，不是调用者的任意 cwd）向上四级：统一内部划分 data/polyp/target；作者历史 TrainDataset、TestDataset 位于 data/polyp 下；ImageNet Res2Net 预训练位于 pretrained_pth/res2net，作者完整 PraNet 裸权重位于 pretrained_pth/pranet。新增 lib/project_paths.py 管理这些路径；其他 Res2Net 深度、备用 ResNet 变体和 Jittor 遗留入口也改为本地公共文件，不再自动下载权重。MATLAB 评价入口读取 AUTHOR_TEST_ROOT 和 AUTHOR_RESULT_ROOT，原始预测文件不再被 resize 后覆盖。旧 TIFF 转换工具要求显式指定源目录，且禁止写入共享 data；用 python -m utils.format_conversion 调用，不作为训练入口。

完整统一训练 checkpoint 必须按实际训练实验显式指定 CKPT（不能自动猜选最佳权重）；旧 MyTest.py 默认读取作者 PraNet-19.pth 裸 state_dict，适用于历史外测数据布局，与新统一 checkpoint 格式不同。新训练输出默认保存在本项目 model_pth，不写入共享 data 或 pretrained_pth。lib/experiment_paths.py 管理 Polyp、SMOKE_TEST、AuthorPolyp 三种目录，实际参数顺序 dataset/encoder/img/batch/epochs/lr/seed/RunID，旧作者 MyTrain.py 也改用这一层级。旧 MyTest.py 与 Jittor 测试结果新增独立运行目录，避免覆盖既有图片。

官方 README：Python 3.6、PyTorch 1.1；RTX 3090 Ti 为 Ampere sm_86，故新增 sh/install_pranet.sh，选择兼容性候选 Python 3.9、PyTorch 1.11.0+cu113、torchvision 0.12.0+cu113、NumPy 1.24.4、SciPy 1.10.1、Pillow 9.5.0、SimpleITK 2.3.1、MedPy 0.5.2、THOP 0.1.1.post2209072238。参考 EMCAD 安装脚本的阶段日志、后台执行、PID 与依赖清单；不覆盖已有 pranet 环境，不安装进 base，不改变 EMCAD。默认启动器自动激活 pranet；可通过 CONDA_BASE、CONDA_ENV_PREFIX 或 PYTHON_BIN 覆盖。官方历史版本链接：https://pytorch.org/get-started/previous-versions/ ，NVIDIA GPU 计算能力：https://developer.nvidia.com/cuda-gpus 。此组合仍须在真实服务器安装和执行 CUDA 测试；不代表已经安装成功。

所有七个原有启动器和新增安装器默认后台运行。环境安装日志在 sh/logs/install_pranet_唯一ID/，训练日志仍在项目根 logs/，测试日志跟随对应 checkpoint。安装结束需查看 exit_code、install.log 和 GPU 合成检查；完整训练仍须通过真实 smoke。禁止将安装完成、脚本启动或合成测试通过等同于科研实验验收。

Synapse 补充协议：原作者使用18训练病例和12评估病例时不擅自再拆；原作者明确独立验证时保持其划分。若12个病例参与最佳权重选择，则不能称为独立无偏测试。PraNet V1 原生为单前景息肉分割，不适配 Synapse、ACDC，此条不改变当前 Polyp 独立验证机制。

注释更新：七个原有 shell 参数增加详细中文说明，核心 PraNet/Res2Net 文件新增逐语句说明（部分复用必要的结构背景）；统一训练、历史训练/测试、数据加载和工具函数补充关键语句注释。全项目每个物理代码行至少200汉字尚未全部达到，尤其历史 Jittor、MATLAB、备用ResNet及工程入口部分。不能宣称已完成该验收项。


## 最佳验证权重与独立测试（当前有效协议）
PraNet V1 为二维二分类息肉分割模型，不扩展 Synapse、ACDC 或其他不受原作者支持的数据集。按最新要求，动态 TopN 仅适用于支持 Synapse 的模型，本分支已移除此前误加入 Polyp 的动态榜单、参数、入榜在线测试及相应专用测试文件。训练每轮只进行独立 val 推理，以验证 Dice 严格刷新历史最优为条件保存 best.pth；同分保留较早轮次。best_validation.json 记录最佳 epoch、验证 Dice/IoU。latest.pth 仅保存当前训练状态，不参与模型筛选。history.csv 和逐轮 val CSV 保留。独立 test 入口要求 best.pth 与 best_validation.json 一致，拒绝冒烟权重；训练期间不进行 test 模型推理，预检仍检查数据清单及跨划分重复，不计算测试指标。验证及正式测试保留 eval、inference_mode、完整 state_dict 哈希校验及 RNG 恢复。历史实验产物不删除、不迁移，旧榜单权重不自动视为新协议的 best.pth。EMCAD 参考分支保持只读。

## 多服务器 Conda 配置
训练、验证、测试共用两个通用入口，包装脚本继承它们的配置。安装脚本也接受相同参数。CONDA_BASE 默认 /home/mlf/anaconda3；CONDA_ENV_PREFIX 默认由实际 base 拼接 /envs/pranet，也可指定环境名或任意已有环境绝对路径。显式 CONDA_BASE= 时自动查询 PATH 中 conda 的 base；空 CONDA_ENV_PREFIX 报错。脚本在 nohup 前 source conda.sh 并 activate，失败即退出，不再允许通过 PYTHON_BIN 跳过激活。环境与实际解释器写入日志。安装器拒绝覆盖现有环境或安装到 base，支持按名称或 prefix 创建。
示例（在相应服务器用其实际路径）：
    CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/pranet bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet bash sh/start_train_colondb.sh
    CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/pranet bash sh/install_pranet.sh
所有启动器仍为后台执行。

新增串行多种子队列：sh/run_seed_queue.sh、utils/seed_queue.py、tests/test_seed_queue.py；训练/测试通用启动器仅增加队列内部等待监护进程并核对退出码的分支。普通单次 nohup、模型、损失、训练参数、数据路径、best.pth 协议均不变。默认只训练，显式 train_test 时全部训练完成后测试。EMCAD 参考分支只读。

队列复核补充：新增 utils/queue_lock.py，同一主机/用户/GPU 编号的 PraNet 队列互斥，锁 FD 传入后台启动器，避免控制器意外退出时提前释放；退出状态不一致时不继续。补充重复队列与单次快速返回集成测试。没有修改模型、训练参数、单次入口或 Synapse-only TopN 约束。

取消队列种子去重检查；任务以 task_index 标识，日志加入任务序号，重复 seed 的训练/测试仍独立，新增重复种子回归测试。模型、超参数、单次启动器及 GPU 队列锁不变。

队列日志命名简化：每次训练/测试启动时获取独立秒级时间戳，常规文件名不再使用任务序号；仅实际同秒重名时追加后缀。内部任务序号、权重 Run ID 及所有调度行为保持不变。

增强实验启动配置溯源：run_polyp.py 仅新增元数据采集、打印及 JSON 保存，预检前先保存启动配置；评估独立保存 evaluation_config.json。两个 Shell 仅补充时间、GPU 映射、实验目的及 Conda 环境变量传递。模型、训练超参数、指标、权重选择、队列、日志目录不改动。

新增 lib/load_logging.py：统一入口、Res2Net 工厂及旧 PyTorch 权重入口记录文件加载成功/失败；重复成功去重，失败不吞异常。统一数据预检记录实际样本读取及校验，后续解码仅失败时输出。Shell 缺失输入检查持久化。未改模型、优化器、队列机制、数据内容或 TopN 约束。
