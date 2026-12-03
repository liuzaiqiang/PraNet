# 复现配置
默认新入口：run_polyp.py；旧 MyTrain/MyTest 保留作历史协议核对，不作为统一论文实验入口。
输入352×352 RGB、ImageNet mean/std、Res2Net50-v1b-26w-4s、四个单通道 logits、Adam lr=0.0001、batch=16、epochs=20、worker=4、seed=2222。
作者多尺度：0.75/1/1.25，每个尺度分别优化一次；352 实际缩放为256/352/448（Python round 规则）。训练标签沿用原作者双线性软监督；原始评价标签严格二值。
加权 BCE 和加权 IoU 对四个输出等权求和。梯度裁剪逐元素[-0.5,0.5]。不默认增加 AMP、增强、weight decay、暖启动、学习率搜索。统一入口固定LR；默认20轮内与作者50轮衰减间隔一致，超过50轮则不等价，需另行决定。
独立验证每轮，以 mDice 最大、较早epoch优先同分为准，TopN 默认3且可配置。默认入榜后在线完整 test，仅观察轨迹，不以 test 排名。单独正式 test 入口仅接受验证 rank1 权重，拒绝 SMOKE checkpoint；严格盲测应关闭在线 test。
评估：最后一个 RA2 logits 恢复原图尺寸后 sigmoid、逐图 minmax、>=0.5。两空 Dice/IoU=1，HD95/ASSD=0；单空 HD95/ASSD=NaN，不参与有限值均值并报告 defined 数量。表面距离为像素，非毫米；MedPy 默认连通性。标准差为总体标准差 ddof=0。
预训练：上四级 pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth。真实文件来源及哈希需由目标机确认；训练严格加载完整分类骨干，测试不加载该文件。
独立环境候选 pranet：Python 3.9、PyTorch 1.11.0+cu113、torchvision 0.12.0+cu113、NumPy 1.24.4、SciPy 1.10.1、Pillow 9.5.0、SimpleITK 2.3.1、MedPy 0.5.2、THOP 0.1.1.post2209072238。由 sh/install_pranet.sh 后台安装，未在目标机运行。需记录 pip freeze、nvidia-smi、conda list。作者旧 Jittor/MATLAB 入口未统一适配。

新增默认路径集中管理及超参数输出层级，作者旧入口也使用 AuthorPolyp/dataset_TrainDataset/encoder_res2net50/img_352/batch_16/epochs_20/lr_0.0001/seed_2222/RunID。正式统一checkpoint必须显式指定，不能用作者裸权重替代。Synapse 原作者18/12划分约束不适用于 V1；Polyp 独立验证规则保持。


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
