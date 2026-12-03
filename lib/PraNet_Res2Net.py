import torch
import torch.nn as nn
import torch.nn.functional as F
from .Res2Net_v1b import res2net50_v1b_26w_4s


# 基础卷积单元：构造阶段注册卷积、批归一化及ReLU对象；实际 forward 只调用卷积和BN。阅读原模型时应区分模块注册与真实计算，不能因为 self.relu 被定义就擅自执行它。卷积不使用 bias，因为随后BN含仿射参数。卷积核、步幅、padding及dilation由调用者指定，分别控制感受野、空间下采样、边界填充和空洞采样。该层输出仍可包含负值，外层RFB或RA会按作者定义在指定位置显式激活。
class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


# 多分支感受野模块：三个骨干高层特征分别建立独立实例，以不同输入通道映射到统一宽度32。四条分支对应不同局部卷积尺度；非对称卷积及空洞卷积扩大上下文采样范围，同时用恰当padding保持网格尺寸。分支拼接之后再通过卷积降维，并加入输入投影残差。RFB本身不改变各级分辨率，也不负责最后分割概率转换。
class RFB_modified(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(RFB_modified, self).__init__()
        self.relu = nn.ReLU(True)
        # 分支0是最短路径，仅用1×1卷积整合通道，不扩展空间采样范围；为较复杂的感受野分支保留一个较直接的局部特征参考。
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        # 分支1通过1×3和3×1非对称卷积，再使用dilation=3的3×3卷积，最后一层等效覆盖7×7网格；仍需注意等效范围不代表所有网格都被密集采样。
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        # 分支2将非对称核改为1×5、5×1，并使用膨胀率5的空洞卷积，引入更宽上下文；padding与膨胀率配套保持特征图尺寸。
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        # 分支3采用1×7、7×1以及膨胀率7的3×3卷积，最后一层等效核宽15；四支同时提供不同范围的响应，不能直接把输出当作概率。
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2d(4*out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        # 在通道维1拼接四条分支，通道数暂时增至4C；conv_cat随后将其压回C。空间维保持一致，不能将这里的拼接写成逐元素相加，否则卷积输入通道和融合机制都会改变。
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))

        # 原输入通过conv_res投影到C通道，与融合结果按元素相加，再执行ReLU；该残差路径有利于传递原始特征与梯度，并非单独的分类预测。
        x = self.relu(x_cat + self.conv_res(x))
        return x


# 并行部分解码器：调用位置 agg1(x4_rfb,x3_rfb,x2_rfb) 表明此类的局部x1、x2、x3分别是最深、次深与较细特征，不是骨干全局同名变量。对于352输入，这三个张量分别是B×32×11×11、B×32×22×22、B×32×44×44。通过双线性上采样、卷积、逐元素乘法和通道拼接形成44×44单通道全局粗logits。它是后续三个反向注意力阶段的共同初始预测。
class aggregation(nn.Module):
    # dense aggregation, it can be replaced by other aggregation previous, such as DSS, amulet, and so on.
    # used after MSF
    def __init__(self, channel):
        super(aggregation, self).__init__()
        self.relu = nn.ReLU(True)

        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_upsample1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample4 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample5 = BasicConv2d(2*channel, 2*channel, 3, padding=1)

        self.conv_concat2 = BasicConv2d(2*channel, 2*channel, 3, padding=1)
        self.conv_concat3 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv4 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv5 = nn.Conv2d(3*channel, 1, 1)

    def forward(self, x1, x2, x3):
        x1_1 = x1
        # 将最粗11×11特征放大至22×22，并通过卷积与次深特征相乘；这里要求空间及通道维相同。乘法表达相互调制，不是单独的sigmoid概率门控。
        x2_1 = self.conv_upsample1(self.upsample(x1)) * x2
        # 将最深特征放大四倍、次深特征放大两倍，和最细的RFB输出在44×44网格相乘。下一行是Python续行，不应在反斜杠后添加行内注释。
        x3_1 = self.conv_upsample2(self.upsample(self.upsample(x1))) \
               * self.conv_upsample3(self.upsample(x2)) * x3

        # 将乘法融合结果和最深特征另一条卷积上采样路径连接为64通道，保留不完全受乘法调制的信息，随后进行同尺度卷积。
        x2_2 = torch.cat((x2_1, self.conv_upsample4(self.upsample(x1_1))), 1)
        x2_2 = self.conv_concat2(x2_2)

        # 上一层64通道融合特征放大至44×44，与当前32通道结果拼接为96通道，供最终全局预测卷积处理。
        x3_2 = torch.cat((x3_1, self.conv_upsample5(self.upsample(x2_2))), 1)
        x3_2 = self.conv_concat3(x3_2)

        x = self.conv4(x3_2)
        # 使用1×1卷积输出单通道全局logits；未做sigmoid，训练BCEWithLogits和后续RA需要原始logits。
        x = self.conv5(x)

        return x


# 完整PraNet V1二维二分类模型。骨干选择Res2Net-50-v1b-26w-4s，保留RFB与PPD结构及RA4、RA3、RA2三级逐步细化。构造器中的pretrained选项只改变初始化与文件加载行为，不改变网络拓扑；训练必须使用指定ImageNet权重，完整分割checkpoint测试无需再次加载。四个输出均为单通道logits，不可直接套用Synapse九分类任务。
class PraNet(nn.Module):
    # res2net based encoder decoder
    def __init__(self, channel=32, pretrained=True, pretrained_path=None):
        super(PraNet, self).__init__()
        # ---- ResNet Backbone ----
        # 训练显式加载本地 ImageNet 权重；完整分割 checkpoint 测试无需重复加载编码器。
        self.resnet = res2net50_v1b_26w_4s(pretrained=pretrained, pretrained_path=pretrained_path)
        # ---- Receptive Field Block like module ----
        self.rfb2_1 = RFB_modified(512, channel)
        self.rfb3_1 = RFB_modified(1024, channel)
        self.rfb4_1 = RFB_modified(2048, channel)
        # ---- Partial Decoder ----
        self.agg1 = aggregation(channel)
        # ---- reverse attention branch 4 ----
        self.ra4_conv1 = BasicConv2d(2048, 256, kernel_size=1)
        self.ra4_conv2 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv3 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv4 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv5 = BasicConv2d(256, 1, kernel_size=1)
        # ---- reverse attention branch 3 ----
        self.ra3_conv1 = BasicConv2d(1024, 64, kernel_size=1)
        self.ra3_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra3_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra3_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1)
        # ---- reverse attention branch 2 ----
        self.ra2_conv1 = BasicConv2d(512, 64, kernel_size=1)
        self.ra2_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra2_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra2_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)      # bs, 64, 88, 88
        # ---- low-level features ----
        # 以352输入为例，layer1输出B×256×88×88；虽然未直接传入PPD或RA，它仍是后续stage的输入，不能理解成无用层。
        x1 = self.resnet.layer1(x)      # bs, 256, 88, 88
        # layer2形成B×512×44×44特征；同一特征分别供RFB多尺度压缩和最末一级RA2原始特征门控使用。
        x2 = self.resnet.layer2(x1)     # bs, 512, 44, 44

        # layer3形成B×1024×22×22特征；后续同时作为RFB输入和RA3原始高维语义特征。
        x3 = self.resnet.layer3(x2)     # bs, 1024, 22, 22
        # layer4形成B×2048×11×11最深特征；RFB降维之后参与PPD，同时原始2048通道特征进入最深反向注意力分支。
        x4 = self.resnet.layer4(x3)     # bs, 2048, 11, 11
        x2_rfb = self.rfb2_1(x2)        # channel -> 32
        x3_rfb = self.rfb3_1(x3)        # channel -> 32
        x4_rfb = self.rfb4_1(x4)        # channel -> 32

        # 按最深到最细顺序输入三个RFB输出，生成B×1×44×44全局预测logits；这不是最终结果，而是后续RA的初始引导。
        ra5_feat = self.agg1(x4_rfb, x3_rfb, x2_rfb)
        lateral_map_5 = F.interpolate(ra5_feat, scale_factor=8, mode='bilinear')    # NOTES: Sup-1 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_4 ----
        # 将全局44×44粗预测缩小为11×11，以匹配x4。此处不是裁剪ROI，而是按固定比例调整空间尺寸。作者插值行为保留。
        crop_4 = F.interpolate(ra5_feat, scale_factor=0.25, mode='bilinear')
        # 反向注意力公式A=1-sigmoid(S)：上一阶段前景概率较高的位置门控值较低，较低概率位置门控值较高；注意它不直接反转最终掩膜。通过连续可微的sigmoid和乘法，后级监督可以传回前级预测。
        x = -1*(torch.sigmoid(crop_4)) + 1
        # 把单通道门控广播到2048个通道并逐元素乘原始深层特征；expand本身不是一个可学习卷积或2048套独立注意力参数。
        x = x.expand(-1, 2048, -1, -1).mul(x4)
        x = self.ra4_conv1(x)
        x = F.relu(self.ra4_conv2(x))
        x = F.relu(self.ra4_conv3(x))
        x = F.relu(self.ra4_conv4(x))
        ra4_feat = self.ra4_conv5(x)
        # 学习出的单通道残差与粗预测logits相加，保留上一阶段定位并提供可正可负的修正；下一层RA继续使用这一累计结果。
        x = ra4_feat + crop_4
        lateral_map_4 = F.interpolate(x, scale_factor=32, mode='bilinear')  # NOTES: Sup-2 (bs, 1, 11, 11) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_3 ----
        # 把RA4的11×11累计logits上采样到22×22，以匹配layer3特征。这个跨级依赖使RA3不是独立于RA4的预测头。
        crop_3 = F.interpolate(x, scale_factor=2, mode='bilinear')
        # 在中间层重新计算反向权重，依据RA4已经修正的概率而非最初粗预测；因此每一级门控随前级学习而更新。
        x = -1*(torch.sigmoid(crop_3)) + 1
        # 将22×22门控广播到1024通道，与x3原始特征相乘，再通过RA3卷积头估计残差。
        x = x.expand(-1, 1024, -1, -1).mul(x3)
        x = self.ra3_conv1(x)
        x = F.relu(self.ra3_conv2(x))
        x = F.relu(self.ra3_conv3(x))
        ra3_feat = self.ra3_conv4(x)
        # 将中层细化残差叠加到之前上采样预测，获得下一层继续使用的累计logits。
        x = ra3_feat + crop_3
        lateral_map_3 = F.interpolate(x, scale_factor=16, mode='bilinear')  # NOTES: Sup-3 (bs, 1, 22, 22) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_2 ----
        # 把RA3结果从22×22放大到44×44，准备与layer2较细空间特征对齐。
        crop_2 = F.interpolate(x, scale_factor=2, mode='bilinear')
        # 计算末级反向注意力门控；使用上一步累计logits得到补充特征关注区域，仍然保持连续可微。
        x = -1*(torch.sigmoid(crop_2)) + 1
        # 在44×44网格对512通道骨干特征施加单通道门控。原模型只建模一个前景，因此不能直接用9个类别的logits做这个expand。
        x = x.expand(-1, 512, -1, -1).mul(x2)
        x = self.ra2_conv1(x)
        x = F.relu(self.ra2_conv2(x))
        x = F.relu(self.ra2_conv3(x))
        ra2_feat = self.ra2_conv4(x)
        # 把最后一级残差加到上一阶段预测上，形成最终细化logits；上采样到输入尺寸后提供最终预测头。
        x = ra2_feat + crop_2
        lateral_map_2 = F.interpolate(x, scale_factor=8, mode='bilinear')   # NOTES: Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        # 固定四头输出顺序：全局粗预测、RA4、RA3、RA2。训练时对四张图各自计算结构损失并求和；测试时使用明确的lateral_map_2，不能将四头随意平均或对全部先sigmoid再传入BCEWithLogits。
        return lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2


if __name__ == '__main__':
    ras = PraNet().cuda()
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    out = ras(input_tensor)