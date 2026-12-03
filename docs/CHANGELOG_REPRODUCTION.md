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
| run_polyp.py | 新入口 | 内部分割协议、数据指纹、独立val、TopN、日志、原图输出、SMOKE | NOT RUN |
| sh/ 七个入口 | 新增 | 参数集中、中文说明、nohup 后台执行 | NOT RUN |
| tests/test_reproduction.py | 新增 | 合成前后向、重载、指标/数据负例 | NOT RUN |
新入口不改动原网络 forward、RA、RFB、PPD及编码器拓扑。训练/评估协议适配确实可能影响指标，不得称与原论文实验数字等价。
TopN 仅清理本次新建目录中跌出候选的文件；不清理其他历史运行。latest 仅更新当前 run。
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
