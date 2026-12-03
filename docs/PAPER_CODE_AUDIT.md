# PraNet V1 论文与代码审计（阶段性）
状态：已审阅核心 PyTorch 网络、原始训练/测试、加载器及工具函数；非完整仓库逐行审计，未执行运行时验证。
原始目标版本：95f12bd4e32ec954b5069654abae7de9473fd1f5。
EMCAD 只读参考：49ad12e699e2b0366a2be9d3d490ed4f9c1f3885，分支 261129_DySampledtscy_PointRendkndxh。
正式论文：Fan 等，MICCAI 2020，263–273，DOI 10.1007/978-3-030-59725-2_26。
https://link.springer.com/chapter/10.1007/978-3-030-59725-2_26
公开稿：https://arxiv.org/pdf/2006.11392 （第3页图1、第4页2.1/2.2节、第5页2.3与3.1节）。
原作者代码：https://github.com/DengPingFan/PraNet 。正式出版社页面只取得摘要；未单独取得补充材料。未声称公开稿与正式全文逐字相同。

| 项目 | 论文 | 原实现定位（初始提交） | 新入口 | 结论 |
|---|---|---|---|---|
| 编码器 | Res2Net | lib/PraNet_Res2Net.py PraNet.__init__；lib/Res2Net_v1b.py res2net50_v1b_26w_4s | 同一类 | 保留 |
| 高层并行聚合 | §2.1 PPD | RFB_modified、aggregation、PraNet.forward | 同一 forward | 保留 |
| 反向注意力 | §2.2 | RA4、RA3、RA2 | 同一 forward | 保留 |
| 最终图 | §2.3 S3 | MyTest.py res2 | outputs[3] | 一致 |
| 四图监督 | §2.3 | MyTrain.py structure_loss、train | 四图等权 | 保留，修正 BCE reduction |
| 优化 | §2.3 Adam 1e-4 | MyTrain.py 默认值 | Adam 1e-4 | 一致 |
| 输入/尺度 | §2.3 352、0.75/1/1.25 | MyTrain.py train | 四舍五入到32倍数 | 一致 |
| Batch | 16 | MyTrain.py --batchsize | 16 | 一致 |
| Epoch | 20 | range(1,opt.epoch) 实际19 | 20 | 修正差一错误 |
| 梯度裁剪 | 公开稿未指定 | utils/utils.py clip_gradient 默认0.5 | 同一逐元素裁剪 | 保留 |
| LR衰减 | 未明确 | adjust_lr 乘当前lr；默认50轮 | 新入口固定LR（默认20轮等效） | 原入口修正，长周期新入口非原策略 |
| 验证 | §3.1 提到独立验证 | 公开训练入口无验证 | 独立val选择单个best.pth | 协议适配 |
| 后处理 | 最终 sigmoid | MyTest.py sigmoid、逐图minmax | 同样处理、阈值0.5 | 与EMCAD参考对应 |
| 数据集 | 五个息肉基准 | MyTrain.py TrainDataset、MyTest.py TestDataset | EMCAD 内部划分 | 非原作者泛化协议，不能冒充原论文复现 |
| 复杂度 | 论文报告效率 | utils/utils.py CalParams | 可选原方法 | 未测量 |

## 已定位风险
P0：作者机器权重路径、排序错配、静默丢弃不等尺寸样本、SciPy 已移除 imsave。
P1：十九轮、缺少独立验证、长周期LR重复衰减、测试重复加载编码器。
P2：推理梯度未禁用、权重目录、公共数据路径、BCE旧参数（实际会影响数学语义，严重性取决于版本，应优先修复）。
以上为初步发现分组，非完整问题总数；均已有针对性代码改动，但运行时验收未完成。额外风险见 SMOKE_TEST_REPORT。
Synapse/ACDC：V1 的单通道前景门控不是多分类机制，按用户最终要求不适配。不得把 PraNet V2 或多分类改造结果标作 V1 原论文结果。
