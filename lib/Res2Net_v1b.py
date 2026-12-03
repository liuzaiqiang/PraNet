# 引入当前文件所需的依赖接口：import torch.nn as nn。骨干计算需要PyTorch模块、数学计算和本地路径解析；导入仅建立命名空间，不应自动开始训练或下载权重。若出
# 现ImportError，应先确认Python解释器及依赖版本，而非随意复制另一个环境的模块。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用ste
# m及四个残差stage而不执行分类头。源码还保留不同深度的构造函数；这些变体不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
import torch.nn as nn
# 引入当前文件所需的依赖接口：import math。骨干计算需要PyTorch模块、数学计算和本地路径解析；导入仅建立命名空间，不应自动开始训练或下载权重。若出现ImportErr
# or，应先确认Python解释器及依赖版本，而非随意复制另一个环境的模块。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差stag
# e而不执行分类头。源码还保留不同深度的构造函数；这些变体不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
import math
# 引入当前文件所需的依赖接口：from pathlib import Path。骨干计算需要PyTorch模块、数学计算和本地路径解析；导入仅建立命名空间，不应自动开始训练或下载权重
# 。若出现ImportError，应先确认Python解释器及依赖版本，而非随意复制另一个环境的模块。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用
# stem及四个残差stage而不执行分类头。源码还保留不同深度的构造函数；这些变体不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
from pathlib import Path
# 引入当前文件所需的依赖接口：import os。骨干计算需要PyTorch模块、数学计算和本地路径解析；导入仅建立命名空间，不应自动开始训练或下载权重。若出现ImportError
# ，应先确认Python解释器及依赖版本，而非随意复制另一个环境的模块。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差stage而
# 不执行分类头。源码还保留不同深度的构造函数；这些变体不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
import os
# 引入当前文件所需的依赖接口：from lib.project_paths import DEFAULT_PRETRAINED_DIR, DEFAULT_RES2NET, requi
# re_weight。骨干计算需要PyTorch模块、数学计算和本地路径解析；导入仅建立命名空间，不应自动开始训练或下载权重。若出现ImportError，应先确认Python解释器
# 及依赖版本，而非随意复制另一个环境的模块。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差stage而不执行分类头。源码还保留不同
# 深度的构造函数；这些变体不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
from lib.project_paths import DEFAULT_PRETRAINED_DIR, DEFAULT_RES2NET, require_weight
from lib.load_logging import load_strict_weights, load_event
# 引入当前文件所需的依赖接口：import torch。骨干计算需要PyTorch模块、数学计算和本地路径解析；导入仅建立命名空间，不应自动开始训练或下载权重。若出现ImportEr
# ror，应先确认Python解释器及依赖版本，而非随意复制另一个环境的模块。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差sta
# ge而不执行分类头。源码还保留不同深度的构造函数；这些变体不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
import torch
# 引入当前文件所需的依赖接口：import torch.nn.functional as F。骨干计算需要PyTorch模块、数学计算和本地路径解析；导入仅建立命名空间，不应自动开始
# 训练或下载权重。若出现ImportError，应先确认Python解释器及依赖版本，而非随意复制另一个环境的模块。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际
# 息肉网络仅调用stem及四个残差stage而不执行分类头。源码还保留不同深度的构造函数；这些变体不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配
# 。
import torch.nn.functional as F

# 声明通配导入时公开的骨干对象名称。它不会改变类的内部计算，也不会保证所有列出的变体都被PraNet实际调用。主要训练入口使用明确的50层26w4s构造函数，避免名称冲突或误加载其他
# 骨干。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差stage而不执行分类头。源码还保留不同深度的构造函数；这些变体不是默认论文
# 配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
__all__ = ['Res2Net', 'res2net50_v1b', 'res2net101_v1b', 'res2net50_v1b_26w_4s']

# 保留原作者公开的预训练权重来源信息，供下载文件时追溯对应模型及文件名。工程适配后构造函数不再根据URL自动联网或写入用户缓存，而是检查本地四级公共预训练目录。URL存在不代表文件已
# 下载或哈希已核对。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差stage而不执行分类头。源码还保留不同深度的构造函数；这些变体
# 不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
model_urls = {
    # 保留原作者公开的预训练权重来源信息，供下载文件时追溯对应模型及文件名。工程适配后构造函数不再根据URL自动联网或写入用户缓存，而是检查本地四级公共预训练目录。URL存在不代表文件已
    # 下载或哈希已核对。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差stage而不执行分类头。源码还保留不同深度的构造函数；这些变体
    # 不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
    'res2net50_v1b_26w_4s': 'https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net50_v1b_26w_4s-3cf99910.pth',
    # 保留原作者公开的预训练权重来源信息，供下载文件时追溯对应模型及文件名。工程适配后构造函数不再根据URL自动联网或写入用户缓存，而是检查本地四级公共预训练目录。URL存在不代表文件已
    # 下载或哈希已核对。 该文件是作者随PraNet发布的Res2Net分类骨干实现，实际息肉网络仅调用stem及四个残差stage而不执行分类头。源码还保留不同深度的构造函数；这些变体
    # 不是默认论文配置。不要依据名称相近而混用权重，复现时应核对结构、预训练来源及参数匹配。
    'res2net101_v1b_26w_4s': 'https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net101_v1b_26w_4s-0812c246.pth',
}


# 声明一个PyTorch神经网络类，继承Module以管理可训练参数、缓冲区和子模块。骨干有内部瓶颈与整体网络两个层级，构造阶段负责登记计算组件，实际forward决定输入张量如何流
# 动。不能把已注册但未调用的分类组件计为分割路径中的有效计算。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=2
# 6、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导
# 尺寸，不能机械复制正常块。
class Bottle2neck(nn.Module):
    # 规定瓶颈输出通道数是内部基准planes的四倍。例如stage1的planes=64，输出256通道。这个类属性用于主支路最后一乘一卷积和残差投影形状计算。它不等于scale=4，
    # 后者描述内部多尺度分组。两者虽然恰好取相同数值，语义和改变后的影响完全不同。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认bas
    # eWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride
    # 和stype推导尺寸，不能机械复制正常块。
    expansion = 4

    # 定义构造接口，接收层数、通道基准、分组尺度、步幅或残差投影等结构参数。这些参数决定实例中的权重张量形状与计算路径，在构造时确定；若与预训练配置不同，即使模型可以运行，也可能无法严格
    # 加载作者权重或不再对应所引用的论文。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，
    # 先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块
    # 。
    def __init__(self, inplanes, planes, stride=1, downsample=None, baseWidth=26, scale=4, stype='normal'):
        """ Constructor
        Args:
            inplanes: input channel dimensionality
            planes: output channel dimensionality
            stride: conv stride. Replaces pooling layer.
            downsample: None when stride = 1
            baseWidth: basic width of conv3x3
            scale: number of scale.
            type: 'normal': normal set. 'stage': first block of a new stage.
        """
        # 执行父类nn.Module初始化，建立参数、缓冲区和子模块管理机制。后续将卷积和BN赋给self属性时才能被自动注册，供优化器、设备迁移、保存和加载使用。这一行不执行图像计算，也不
        # 是一种残差连接。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，
        # 再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        super(Bottle2neck, self).__init__()

        # 使用基准planes、baseWidth与64的比值计算每个内部组的实际宽度，并向下取整为整数。planes=64、baseWidth=26时得到26，scale=4时首个卷积输出
        # 104通道。后续torch.split按此宽度切分，因此它决定分组卷积参数形状及预训练权重兼容性。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一
        # 路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻
        # 辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        width = int(math.floor(planes * (baseWidth / 64.0)))
        # 构造或配置二维卷积，当前参数表达式为 self.conv1 = nn.Conv2d(inplanes, width * scale, kernel_size=1, bias=Fal
        # se)。卷积权重维度由输入和输出通道及卷积核确定；stride控制空间降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在for
        # ward中调用，才会产生实际特征与梯度。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为
        # 例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正
        # 常块。
        self.conv1 = nn.Conv2d(inplanes, width * scale, kernel_size=1, bias=False)
        # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
        # 对应参数及缓冲区。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征
        # ，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        self.bn1 = nn.BatchNorm2d(width * scale)

        # 处理只包含一个尺度的特殊情况；若scale为1，不应令需要执行的卷积数scale减一后变成0。默认模型scale=4，不进入这个分支。该条件决定后续ModuleList的长度和是否
        # 存在保留的末组，并非按训练数据动态选择网络分支。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scal
        # e=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机
        # 械复制正常块。
        if scale == 1:
            # 在单尺度模式下保留一个卷积分支，使特征处理仍能执行；默认多尺度模型不会用这个数值。后续for循环依赖self.nums访问self.convs和self.bns，因此修改它需要同步
            # 考虑通道拼接关系，不能只为了减少计算量随意改成0。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、sca
            # le=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能
            # 机械复制正常块。
            self.nums = 1
        # 这是前一条件不满足时的互斥路径。应回到对应if条件判断它在默认scale=4、普通块或stage首块中是否执行，不能仅根据此处缩进就认定分支始终运行。两条路径在汇合处需要保证后续操
        # 作所要求的形状一致。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特
        # 征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        else:
            # 多尺度模式只对前scale减一组构造显式卷积，最后一组作为直接传递或经池化的通路。scale=4时nums=3，正好有三个卷积及BN组，末组通过拼接重新加入。这样输出总宽度仍为wi
            # dth×scale，与最后一乘一卷积预期匹配。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale
            # =4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械
            # 复制正常块。
            self.nums = scale - 1
        # 区分新stage的首个瓶颈与普通瓶颈。首块可能包含步幅2及通道扩展，分组之间不能直接将已降采样的上一组与尚未降采样的当前组相加。这里准备额外池化，用于将最后未卷积组调整至同一空间网
        # 格。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中
        # 建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        if stype == 'stage':
            # 构造或配置二维卷积，当前参数表达式为 self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)。卷积权重维
            # 度由输入和输出通道及卷积核确定；stride控制空间降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才
            # 会产生实际特征与梯度。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组
            # 特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)
        # 创建临时Python列表，后续每次循环向其中加入一个独立的三乘三卷积实例。列表本身不注册网络参数，只有随后包装为nn.ModuleList，PyTorch才会递归管理这些子层。不要
        # 在forward里动态构造卷积，否则权重不会持续训练并破坏checkpoint兼容性。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以
        # 默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合s
        # tride和stype推导尺寸，不能机械复制正常块。
        convs = []
        # 创建与分组卷积一一对应的批归一化层临时列表，每个卷积分支拥有自己的统计与仿射参数。后续与卷积列表通过相同索引访问，不能把一个BN对象随意复用于全部分组，否则各分支统计发生耦合，不再
        # 是原作者结构。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再
        # 在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        bns = []
        # 此循环依照构造器中的数量逐次执行：for i in range(self.nums):。在组尺度处理时索引与卷积、BN列表一一匹配，在stage构造时索引决定实际块数量。循环次数是
        # 结构配置的一部分，改变它将影响网络深度、参数量以及权重键的匹配。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth
        # =26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype
        # 推导尺寸，不能机械复制正常块。
        for i in range(self.nums):
            # 构造或配置二维卷积，当前参数表达式为 convs.append(nn.Conv2d(width, width, kernel_size=3, stride=stride, padd
            # ing=1, bias=False))。卷积权重维度由输入和输出通道及卷积核确定；stride控制空间降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参
            # 数配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseW
            # idth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和s
            # type推导尺寸，不能机械复制正常块。
            convs.append(nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1, bias=False))
            # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
            # 对应参数及缓冲区。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征
            # ，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            bns.append(nn.BatchNorm2d(width))
        # 将普通列表中的卷积实例转换为正式注册的模块列表。ModuleList本身没有自动forward顺序，实际执行由后续索引调用决定；它确保优化器、model.to、state_dict
        # 及train/eval模式可以遍历全部卷积。用普通list替代会导致参数未注册及设备迁移异常。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径
        # 瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；
        # 应结合stride和stype推导尺寸，不能机械复制正常块。
        self.convs = nn.ModuleList(convs)
        # 正式注册每个分组对应的BN实例，使其可学习系数与running_mean、running_var等缓冲区被保存。后续卷积和BN通过同一个i配对执行，保证每条尺度路径具备独立统计。模
        # 块列表本身不执行计算，forward中的调用顺序才决定真实数据流。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidt
        # h=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和styp
        # e推导尺寸，不能机械复制正常块。
        self.bns = nn.ModuleList(bns)

        # 构造或配置二维卷积，当前参数表达式为 self.conv3 = nn.Conv2d(width * scale, planes * self.expansion, kernel_s
        # ize=1, bias=False)。卷积权重维度由输入和输出通道及卷积核确定；stride控制空间降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数
        # 配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWi
        # dth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和st
        # ype推导尺寸，不能机械复制正常块。
        self.conv3 = nn.Conv2d(width * scale, planes * self.expansion, kernel_size=1, bias=False)
        # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
        # 对应参数及缓冲区。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征
        # ，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        # 创建ReLU非线性激活。inplace参数表示在允许的情况下原地修改张量存储，可以减少部分临时分配；实际非线性作用仍取决于forward的调用位置。保持作者原有激活顺序，避免改变特
        # 征分布和梯度路径。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征
        # ，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        self.relu = nn.ReLU(inplace=True)
        # 将配置或模块绑定到实例属性：self.downsample = downsample。整数及字符串属性在forward中控制尺度、分组或空间对齐逻辑，nn.Module属性则由框架
        # 注册并参与参数管理。注意保存模型权重不自动保存所有普通Python配置，复现实验还需要记录实际结构参数。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet
        # 的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间
        # 对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        self.downsample = downsample
        # 将配置或模块绑定到实例属性：self.stype = stype。整数及字符串属性在forward中控制尺度、分组或空间对齐逻辑，nn.Module属性则由框架注册并参与参数管理。
        # 注意保存模型权重不自动保存所有普通Python配置，复现实验还需要记录实际结构参数。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默
        # 认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合st
        # ride和stype推导尺寸，不能机械复制正常块。
        self.stype = stype
        # 将配置或模块绑定到实例属性：self.scale = scale。整数及字符串属性在forward中控制尺度、分组或空间对齐逻辑，nn.Module属性则由框架注册并参与参数管理。
        # 注意保存模型权重不自动保存所有普通Python配置，复现实验还需要记录实际结构参数。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默
        # 认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合st
        # ride和stype推导尺寸，不能机械复制正常块。
        self.scale = scale
        # 将配置或模块绑定到实例属性：self.width = width。整数及字符串属性在forward中控制尺度、分组或空间对齐逻辑，nn.Module属性则由框架注册并参与参数管理。
        # 注意保存模型权重不自动保存所有普通Python配置，复现实验还需要记录实际结构参数。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默
        # 认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合st
        # ride和stype推导尺寸，不能机械复制正常块。
        self.width = width

    # 定义本模块真正处理输入张量的计算过程；调用module(...)会执行该方法，并触发框架的hook等机制。训练时卷积、归一化、分组、相加和拼接等运算建立梯度依赖；推理时应使用eva
    # l及禁用梯度，避免修改BN状态。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投
    # 影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
    def forward(self, x):
        # 保留原始输入张量引用作为残差支路的初始值。它没有clone或detach，反向传播可沿残差路径流回输入。若主支路改变空间或通道，后续会用downsample映射这一路；只有两个分支
        # 尺寸一致，才允许逐元素相加。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得
        # 到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        residual = x

        # 执行当前前向中的张量变换：out = self.conv1(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定
        # 当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWi
        # dth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和st
        # ype推导尺寸，不能机械复制正常块。
        out = self.conv1(x)
        # 执行当前前向中的张量变换：out = self.bn1(out)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定
        # 当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWi
        # dth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和st
        # ype推导尺寸，不能机械复制正常块。
        out = self.bn1(out)
        # 执行当前前向中的张量变换：out = self.relu(out)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑
        # 定当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseW
        # idth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和s
        # type推导尺寸，不能机械复制正常块。
        out = self.relu(out)

        # 沿通道维1以self.width为每组宽度切分首个投影卷积输出。默认四组都拥有相同通道数及空间尺寸；返回的是若干张量组成的序列，并不直接修改空间分辨率。随后逐组处理和拼接体现Res
        # 2Net的细粒度尺度建模。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到
        # 四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        spx = torch.split(out, self.width, 1)
        # 此循环依照构造器中的数量逐次执行：for i in range(self.nums):。在组尺度处理时索引与卷积、BN列表一一匹配，在stage构造时索引决定实际块数量。循环次数是
        # 结构配置的一部分，改变它将影响网络深度、参数量以及权重键的匹配。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth
        # =26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype
        # 推导尺寸，不能机械复制正常块。
        for i in range(self.nums):
            # 首组没有前一组卷积结果可以相加，而新stage首块可能有步幅变化，故这两种情况直接选用当前分组作为卷积输入。普通块从第二个可卷积分组起才会形成逐组相加的依赖关系。该条件保证空间尺寸
            # 匹配，并保留原作者的尺度拓扑。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影
            # 得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            if i == 0 or self.stype == 'stage':
                # 取第i个通道分组作为本次卷积输入。对于首组和新stage首块，各组分别处理，以避免不同分辨率张量错误相加。此赋值没有复制数据，也不阻断梯度；它只是为后续卷积指定输入张量。 这一步属
                # 于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，
                # 最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
                sp = spx[i]
            # 这是前一条件不满足时的互斥路径。应回到对应if条件判断它在默认scale=4、普通块或stage首块中是否执行，不能仅根据此处缩进就认定分支始终运行。两条路径在汇合处需要保证后续操
            # 作所要求的形状一致。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特
            # 征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            else:
                # 普通瓶颈中将上一组已处理的特征与当前原始组逐元素相加，再把结果交给当前组卷积。这样第二、第三组具有不同的有效路径深度和上下文范围。相加要求形状相同，故不能直接用于有下采样的stag
                # e首块。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通
                # 块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
                sp = sp + spx[i]
            # 执行第i组独立的三乘三卷积。卷积参数由构造阶段ModuleList注册，每组输入和输出宽度相同。普通块中该输入含前一组信息，stage首块中输入为直接分组，因此相同形式的卷积在两类
            # 块中具有不同依赖关系。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组
            # 特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            sp = self.convs[i](sp)
            # 先执行第i个批归一化再进行ReLU，得到当前尺度的非线性特征。BN通道数与组宽一致，ReLU使特征融合不只是线性叠加。结果一方面用于拼接，另一方面可能进入普通块下一组的递进计算。 
            # 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐
            # 组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            sp = self.relu(self.bns[i](sp))
            # 区分第一条尺度结果与后续结果的累积方式。第一次直接把sp作为out，之后才能在通道维拼接已有out和新sp。这样避免将初始投影的完整通道误拼入多尺度特征，使最终总宽度保持构造器所预
            # 期的值。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通
            # 块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            if i == 0:
                # 用第一个已处理分组初始化待拼接的输出张量。此时通道仅为width，随着其他分组加入逐步增大；不会在这里预先分配四倍宽度的空张量，也不会把原始投影完整复制一份。后续cat保持各组的独
                # 立通道信息。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在
                # 普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
                out = sp
            # 这是前一条件不满足时的互斥路径。应回到对应if条件判断它在默认scale=4、普通块或stage首块中是否执行，不能仅根据此处缩进就认定分支始终运行。两条路径在汇合处需要保证后续操
            # 作所要求的形状一致。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特
            # 征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            else:
                # 沿通道维追加当前处理后的尺度特征。每次拼接将通道数增加width，空间维和batch维必须一致。与逐元素相加相比，cat保留不同尺度的响应供末端一乘一卷积学习融合；不能把它替换为求
                # 和而仍宣称原模型未改。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组
                # 特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
                out = torch.cat((out, sp), 1)
        # 普通多尺度块的最后一组未经过分组卷积，但空间尺寸与其他组相同，可以直接参与通道拼接。scale=1时没有额外末组；stage首块则需单独处理池化。条件避免重复加入不存在的分组或产生
        # 尺寸不匹配。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在
        # 普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        if self.scale != 1 and self.stype == 'normal':
            # 把最后一组未经显式三乘三卷积的原始投影特征拼到普通块输出中。该路径保留较直接的局部响应，与经过不同深度卷积的其他组形成尺度差异。拼接后总通道恢复为width×scale，供后续一乘
            # 一融合。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通
            # 块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            out = torch.cat((out, spx[self.nums]), 1)
        # 新stage首块的末组没有经过前面分支的步幅卷积，需要通过专门池化匹配主分支空间尺寸。这里不能直接使用普通块的末组拼接，否则stride=2时可能出现高宽不相同。它属于原骨干结构，
        # 而非额外的医学分割模块。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四
        # 组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        elif self.scale != 1 and self.stype == 'stage':
            # 先将最后一个未卷积的分组送入平均池化，再沿通道维与其他已经处理的分组连接。池化按stage步幅调整空间网格，同时保留末组通道数，最终输出宽度仍为width×scale。这样保证主支
            # 路所有组的形状一致。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特
            # 征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            out = torch.cat((out, self.pool(spx[self.nums])), 1)

        # 执行当前前向中的张量变换：out = self.conv3(out)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新
        # 绑定当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认base
        # Width=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和
        # stype推导尺寸，不能机械复制正常块。
        out = self.conv3(out)
        # 执行当前前向中的张量变换：out = self.bn3(out)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定
        # 当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWi
        # dth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和st
        # ype推导尺寸，不能机械复制正常块。
        out = self.bn3(out)

        # 检查或执行残差支路的可选投影。只有构造时发现stride或输出通道变化才需要该投影，否则保留原输入恒等映射。投影后的残差必须与卷积主支路具有相同形状，才能完成最后逐元素相加。 这一
        # 步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依
        # 赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
        if self.downsample is not None:
            # 检查或执行残差支路的可选投影。只有构造时发现stride或输出通道变化才需要该投影，否则保留原输入恒等映射。投影后的残差必须与卷积主支路具有相同形状，才能完成最后逐元素相加。 这一
            # 步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依
            # 赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块。
            residual = self.downsample(x)

        # 把经过最后一乘一投影和BN的主支路与残差支路逐元素相加。两者必须具有相同batch、通道和空间尺寸，若不一致则应检查downsample而非任意广播。残差连接提供相对直接的信息和梯
        # 度通路，原地加法保持作者的实现习惯。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、scale=4为例，
        # 先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能机械复制正常块
        # 。
        out += residual
        # 执行当前前向中的张量变换：out = self.relu(out)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑
        # 定当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseW
        # idth=26、scale=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和s
        # type推导尺寸，不能机械复制正常块。
        out = self.relu(out)

        # 返回当前计算或构造的对象：return out。在前向方法中，它携带前序运算的数据依赖，外部训练损失可据此回传梯度；工厂函数返回完整骨干实例，以供PraNet注册为编码器。应根据具
        # 体调用方理解其语义，而非一概将返回值当成分割概率。 这一步属于Res2Net的Bottle2neck瓶颈，而非普通ResNet的单一路径瓶颈。以默认baseWidth=26、sca
        # le=4为例，先投影得到四组特征，再在普通块中建立逐组依赖，最后拼接并恢复到planes×4通道。新stage首块有不同的空间对齐逻辑；应结合stride和stype推导尺寸，不能
        # 机械复制正常块。
        return out


# 声明一个PyTorch神经网络类，继承Module以管理可训练参数、缓冲区和子模块。骨干有内部瓶颈与整体网络两个层级，构造阶段负责登记计算组件，实际forward决定输入张量如何流
# 动。不能把已注册但未调用的分类组件计为分割路径中的有效计算。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88
# 、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
class Res2Net(nn.Module):

    # 定义构造接口，接收层数、通道基准、分组尺度、步幅或残差投影等结构参数。这些参数决定实例中的权重张量形状与计算路径，在构造时确定；若与预训练配置不同，即使模型可以运行，也可能无法严格
    # 加载作者权重或不再对应所引用的论文。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道
    # 数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
    def __init__(self, block, layers, baseWidth=26, scale=4, num_classes=1000):
        # 初始化骨干构造时追踪的当前输入通道数。stem最终输出64通道，第一残差stage由这一数值创建首块；每次_make_layer完成首块后都会更新该状态。它是构造时的整数而不是张量
        # ，不会被优化器学习。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、51
        # 2、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.inplanes = 64
        # 执行父类nn.Module初始化，建立参数、缓冲区和子模块管理机制。后续将卷积和BN赋给self属性时才能被自动注册，供优化器、设备迁移、保存和加载使用。这一行不执行图像计算，也不
        # 是一种残差连接。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、
        # 1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        super(Res2Net, self).__init__()
        # 将配置或模块绑定到实例属性：self.baseWidth = baseWidth。整数及字符串属性在forward中控制尺度、分组或空间对齐逻辑，nn.Module属性则由框架注册
        # 并参与参数管理。注意保存模型权重不自动保存所有普通Python配置，复现实验还需要记录实际结构参数。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、
        # 3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征
        # ，因此分类头虽被注册但不用于分割预测。
        self.baseWidth = baseWidth
        # 将配置或模块绑定到实例属性：self.scale = scale。整数及字符串属性在forward中控制尺度、分组或空间对齐逻辑，nn.Module属性则由框架注册并参与参数管理。
        # 注意保存模型权重不自动保存所有普通Python配置，复现实验还需要记录实际结构参数。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时
        # stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被
        # 注册但不用于分割预测。
        self.scale = scale
        # Res2Net v1b使用三层三乘三卷积组成stem，而不是原始ResNet中常见的单层七乘七卷积。首个卷积以stride=2将输入空间缩小一半，后续两个卷积保持当前网格并将通道扩
        # 展到64，中间的BN与ReLU按顺序执行。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11
        # ，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.conv1 = nn.Sequential(
            # 构造或配置二维卷积，当前参数表达式为 nn.Conv2d(3, 32, 3, 2, 1, bias=False),。卷积权重维度由输入和输出通道及卷积核确定；stride控制空间降
            # 采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步位于骨干构造或分类for
            # ward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forw
            # ard的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
            # 对应参数及缓冲区。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
            # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            nn.BatchNorm2d(32),
            # 创建ReLU非线性激活。inplace参数表示在允许的情况下原地修改张量存储，可以减少部分临时分配；实际非线性作用仍取决于forward的调用位置。保持作者原有激活顺序，避免改变特
            # 征分布和梯度路径。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
            # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            nn.ReLU(inplace=True),
            # 构造或配置二维卷积，当前参数表达式为 nn.Conv2d(32, 32, 3, 1, 1, bias=False),。卷积权重维度由输入和输出通道及卷积核确定；stride控制空间
            # 降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步位于骨干构造或分类fo
            # rward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类for
            # ward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
            # 对应参数及缓冲区。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
            # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            nn.BatchNorm2d(32),
            # 创建ReLU非线性激活。inplace参数表示在允许的情况下原地修改张量存储，可以减少部分临时分配；实际非线性作用仍取决于forward的调用位置。保持作者原有激活顺序，避免改变特
            # 征分布和梯度路径。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
            # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            nn.ReLU(inplace=True),
            # 构造或配置二维卷积，当前参数表达式为 nn.Conv2d(32, 64, 3, 1, 1, bias=False)。卷积权重维度由输入和输出通道及卷积核确定；stride控制空间降
            # 采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步位于骨干构造或分类for
            # ward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forw
            # ard的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            nn.Conv2d(32, 64, 3, 1, 1, bias=False)
        )
        # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
        # 对应参数及缓冲区。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
        # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.bn1 = nn.BatchNorm2d(64)
        # 创建ReLU非线性激活。inplace参数表示在允许的情况下原地修改张量存储，可以减少部分临时分配；实际非线性作用仍取决于forward的调用位置。保持作者原有激活顺序，避免改变特
        # 征分布和梯度路径。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
        # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.relu = nn.ReLU()
        # 构造或配置二维卷积，当前参数表达式为 self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)。卷积权重维度由
        # 输入和输出通道及卷积核确定；stride控制空间降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才会产
        # 生实际特征与梯度。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
        # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # 根据当前planes、块数和stride建立一个残差stage，实际调用为 self.layer1 = self._make_layer(block, 64, layers[0])
        # 。首块承担可能的通道扩展和空间降采样，后续块在相同分辨率继续提取特征。对于352输入，四级stage的空间尺度逐步为88、44、22、11，分别对应四种语义层级。 这一步位于骨干构
        # 造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕
        # 过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.layer1 = self._make_layer(block, 64, layers[0])
        # 根据当前planes、块数和stride建立一个残差stage，实际调用为 self.layer2 = self._make_layer(block, 128, layers[1]
        # , stride=2)。首块承担可能的通道扩展和空间降采样，后续块在相同分辨率继续提取特征。对于352输入，四级stage的空间尺度逐步为88、44、22、11，分别对应四种语义层
        # 级。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2
        # 048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        # 根据当前planes、块数和stride建立一个残差stage，实际调用为 self.layer3 = self._make_layer(block, 256, layers[2]
        # , stride=2)。首块承担可能的通道扩展和空间降采样，后续块在相同分辨率继续提取特征。对于352输入，四级stage的空间尺度逐步为88、44、22、11，分别对应四种语义层
        # 级。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2
        # 048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        # 根据当前planes、块数和stride建立一个残差stage，实际调用为 self.layer4 = self._make_layer(block, 512, layers[3]
        # , stride=2)。首块承担可能的通道扩展和空间降采样，后续块在相同分辨率继续提取特征。对于352输入，四级stage的空间尺度逐步为88、44、22、11，分别对应四种语义层
        # 级。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2
        # 048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        # 将分类forward中的最终空间特征平均到1×1，使全连接分类器接收固定长度向量。这是原ImageNet分类骨干的组成部分，PraNet分割forward并不调用该层。保留它有助于
        # 完整加载分类预训练权重，但不应把分类输出当作分割预测。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44
        # 、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        # 登记分类全连接层，将末stage的2048维池化向量映射到默认1000个ImageNet类别。PraNet手动调用骨干stage而跳过这个分类头，所以它虽在state_dict和总
        # 注册参数量中出现，分割前向不消耗该分类器的运算，也通常不产生它的梯度。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出
        # 网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分
        # 割预测。
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 遍历并初始化已注册的卷积和批归一化模块。卷积使用适配ReLU的Kaiming初始化，BN仿射缩放初始为1、偏移为0。初始化仅为尚未加载预训练参数的实例提供起点；后续严格加载会覆盖对
        # 应参数，不能将随机初始化误称为ImageNet预训练。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44
        # 、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        for m in self.modules():
            # 遍历并初始化已注册的卷积和批归一化模块。卷积使用适配ReLU的Kaiming初始化，BN仿射缩放初始为1、偏移为0。初始化仅为尚未加载预训练参数的实例提供起点；后续严格加载会覆盖对
            # 应参数，不能将随机初始化误称为ImageNet预训练。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44
            # 、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            if isinstance(m, nn.Conv2d):
                # 遍历并初始化已注册的卷积和批归一化模块。卷积使用适配ReLU的Kaiming初始化，BN仿射缩放初始为1、偏移为0。初始化仅为尚未加载预训练参数的实例提供起点；后续严格加载会覆盖对
                # 应参数，不能将随机初始化误称为ImageNet预训练。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44
                # 、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
            # 对应参数及缓冲区。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
            # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            elif isinstance(m, nn.BatchNorm2d):
                # 遍历并初始化已注册的卷积和批归一化模块。卷积使用适配ReLU的Kaiming初始化，BN仿射缩放初始为1、偏移为0。初始化仅为尚未加载预训练参数的实例提供起点；后续严格加载会覆盖对
                # 应参数，不能将随机初始化误称为ImageNet预训练。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44
                # 、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
                nn.init.constant_(m.weight, 1)
                # 遍历并初始化已注册的卷积和批归一化模块。卷积使用适配ReLU的Kaiming初始化，BN仿射缩放初始为1、偏移为0。初始化仅为尚未加载预训练参数的实例提供起点；后续严格加载会覆盖对
                # 应参数，不能将随机初始化误称为ImageNet预训练。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44
                # 、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
                nn.init.constant_(m.bias, 0)

    # 内部stage构造辅助函数，按块类型、内部planes、层数与首块步幅生成若干瓶颈层。它统一处理残差投影与通道状态更新，确保各stage首块和普通块参数关系正确。实际执行发生在相应
    # stage的forward调用时。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数
    # 为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
    def _make_layer(self, block, planes, blocks, stride=1):
        # 初始化可选残差投影为None，表示若输入与目标通道和空间一致，可以直接使用恒等残差。之后条件会在stride或通道数发生改变时创建具体投影层。该变量是结构选择而非动态计算，根据st
        # age构造参数在初始化时确定。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为2
        # 56、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        downsample = None
        # 当stride非1导致空间分辨率变化，或当前输入通道数与目标输出通道数不同，恒等残差将不能与主支路相加。此时创建下采样投影，使两侧形状匹配。使用条件判断而非所有残差都加投影，可以保
        # 留普通块中的恒等通路。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、5
        # 12、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        if stride != 1 or self.inplanes != planes * block.expansion:
            # 以顺序容器组织本次构造的子层，运行时按定义顺序依次执行。容器中的卷积、BN和激活参数会被PyTorch递归注册，迁移设备及保存权重时保持一致。实际输入输出由成员层的参数决定，而不是
            # 由容器名称决定。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、
            # 1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            downsample = nn.Sequential(
                # 构造或配置二维卷积，当前参数表达式为 nn.AvgPool2d(kernel_size=stride, stride=stride,。卷积权重维度由输入和输出通道及卷积核确定；st
                # ride控制空间降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步位于骨
                # 干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNe
                # t绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
                nn.AvgPool2d(kernel_size=stride, stride=stride,
                             ceil_mode=True, count_include_pad=False),
                # 构造或配置二维卷积，当前参数表达式为 nn.Conv2d(self.inplanes, planes * block.expansion,。卷积权重维度由输入和输出通道及卷积核确定
                # ；stride控制空间降采样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步
                # 位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。Pr
                # aNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          # 构造或配置二维卷积，当前参数表达式为 kernel_size=1, stride=1, bias=False),。卷积权重维度由输入和输出通道及卷积核确定；stride控制空间降采
                          # 样，padding用于对齐网格，bias=False通常与随后的BN仿射参数配合。该层被注册后仍需在forward中调用，才会产生实际特征与梯度。 这一步位于骨干构造或分类forw
                          # ard中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forwa
                          # rd的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
                          kernel_size=1, stride=1, bias=False),
                # 登记对应通道数的批归一化层。训练时按batch及空间维计算通道统计，并更新运行均值和方差；评价时使用已保存的统计量。每个分支有独立BN，完整预训练与分割checkpoint都应包含
                # 对应参数及缓冲区。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512
                # 、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
                nn.BatchNorm2d(planes * block.expansion),
            )

        # 维护stage内的瓶颈模块序列。首先加入带stage类型及可能残差投影的首块，之后依照块数添加普通瓶颈；每个block具有独立参数。列表最终由Sequential注册，不能将所有块
        # 错误地复用同一个对象。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、5
        # 12、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        layers = []
        # 维护stage内的瓶颈模块序列。首先加入带stage类型及可能残差投影的首块，之后依照块数添加普通瓶颈；每个block具有独立参数。列表最终由Sequential注册，不能将所有块
        # 错误地复用同一个对象。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、5
        # 12、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        layers.append(block(self.inplanes, planes, stride, downsample=downsample,
                            stype='stage', baseWidth=self.baseWidth, scale=self.scale))
        # 完成stage首块构造后更新记录的当前通道数为该块输出宽度。后续普通块以这一宽度作为输入，确保构造器为每层提供正确通道参数。对于expansion=4的瓶颈，planes=128时
        # 更新为512。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、512、1
        # 024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        self.inplanes = planes * block.expansion
        # 此循环依照构造器中的数量逐次执行：for i in range(1, blocks):。在组尺度处理时索引与卷积、BN列表一一匹配，在stage构造时索引决定实际块数量。循环次数是
        # 结构配置的一部分，改变它将影响网络深度、参数量以及权重键的匹配。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约
        # 88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测
        # 。
        for i in range(1, blocks):
            # 维护stage内的瓶颈模块序列。首先加入带stage类型及可能残差投影的首块，之后依照块数添加普通瓶颈；每个block具有独立参数。列表最终由Sequential注册，不能将所有块
            # 错误地复用同一个对象。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、5
            # 12、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
            layers.append(block(self.inplanes, planes, baseWidth=self.baseWidth, scale=self.scale))

        # 将临时层列表展开为顺序容器，注册整个stage内所有瓶颈块。调用该stage时首块先执行可能的降采样，随后普通块在同一空间尺度上继续特征提炼。层数由工厂函数给定，例如50层骨干第二
        # stage包含4个块。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为256、5
        # 12、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        return nn.Sequential(*layers)

    # 定义本模块真正处理输入张量的计算过程；调用module(...)会执行该方法，并触发框架的hook等机制。训练时卷积、归一化、分组、相加和拼接等运算建立梯度依赖；推理时应使用eva
    # l及禁用梯度，避免修改BN状态。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数为
    # 256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
    def forward(self, x):
        # 执行当前前向中的张量变换：x = self.conv1(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当前
        # 变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格
        # 约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预
        # 测。
        x = self.conv1(x)
        # 执行当前前向中的张量变换：x = self.bn1(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当前变量
        # ，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约8
        # 8、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        x = self.bn1(x)
        # 执行当前前向中的张量变换：x = self.relu(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当前变
        # 量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约
        # 88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测
        # 。
        x = self.relu(x)
        # 执行当前前向中的张量变换：x = self.maxpool(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定
        # 当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出
        # 网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分
        # 割预测。
        x = self.maxpool(x)

        # 执行当前前向中的张量变换：x = self.layer1(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当
        # 前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网
        # 格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割
        # 预测。
        x = self.layer1(x)
        # 执行当前前向中的张量变换：x = self.layer2(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当
        # 前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网
        # 格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割
        # 预测。
        x = self.layer2(x)
        # 执行当前前向中的张量变换：x = self.layer3(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当
        # 前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网
        # 格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割
        # 预测。
        x = self.layer3(x)
        # 执行当前前向中的张量变换：x = self.layer4(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当
        # 前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网
        # 格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割
        # 预测。
        x = self.layer4(x)

        # 执行当前前向中的张量变换：x = self.avgpool(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定
        # 当前变量，梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出
        # 网格约88、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分
        # 割预测。
        x = self.avgpool(x)
        # 将分类骨干池化后的四维张量转换为保留batch维的二维特征向量，-1表示自动推断其余元素数。它不增加参数，也不改变元素总数。PraNet实际分割forward不调用此分类路径，保留
        # 该行是为了维持原骨干独立分类接口。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、11，通道数
        # 为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        x = x.view(x.size(0), -1)
        # 执行当前前向中的张量变换：x = self.fc(x)。请对应构造阶段查阅所调用卷积、BN、激活、池化或投影的参数；该运算在既定stage内逐步形成特征。赋值只是重新绑定当前变量，
        # 梯度依赖由实际运算建立；不要根据变量名判断是否发生原地修改。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88
        # 、44、22、11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        x = self.fc(x)

        # 返回当前计算或构造的对象：return x。在前向方法中，它携带前序运算的数据依赖，外部训练损失可据此回传梯度；工厂函数返回完整骨干实例，以供PraNet注册为编码器。应根据具体调
        # 用方理解其语义，而非一概将返回值当成分割概率。 这一步位于骨干构造或分类forward中。默认四个stage块数为3、4、6、3，输入352时stage输出网格约88、44、22、
        # 11，通道数为256、512、1024、2048。PraNet绕过分类forward的池化和全连接部分，直接读取这四级卷积特征，因此分类头虽被注册但不用于分割预测。
        return x


# 定义特定深度Res2Net工厂入口：def res2net50_v1b(pretrained=False, pretrained_path=None, **kwargs):。调用时
# pretrained控制是否从本地加载分类预训练，pretrained_path提供显式文件覆盖，其余kwargs传给骨干构造器。不同深度stage块数不同，不能混用权重或用较深版
# 本的结果冒充默认论文模型。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageN
# et权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
def res2net50_v1b(pretrained=False, pretrained_path=None, **kwargs):
    """Constructs a Res2Net-50_v1b lib.
    Res2Net-50 refers to the Res2Net-50_v1b_26w_4s.
    Args:
        pretrained (bool): If True, returns a lib pre-trained on ImageNet
    """
    # 实例化具体骨干：model = Res2Net(Bottle2neck, [3, 4, 6, 3], baseWidth=26, scale=4, **kwargs)。Bottle
    # 2neck是内部尺度分组瓶颈，列表为四个stage的块数，26和4对应宽度基准及尺度数。这些实参决定最终网络结构，预训练权重必须来自相同变体。 这些工厂函数决定骨干深度、分组宽度、
    # 初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公
    # 共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    model = Res2Net(Bottle2neck, [3, 4, 6, 3], baseWidth=26, scale=4, **kwargs)
    # 仅在明确要求ImageNet预训练的情况下进入加载分支。完整分割checkpoint测试应构建相同网络但关闭此开关，随后严格加载分割权重；训练则必须在指定文件不存在时失败，不能无提
    # 示随机初始化。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测
    # 试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    if pretrained:
        # 配置或加载本地分类骨干权重：model.load_state_dict(torch.load(str(require_weight(pretrained_path, "PRETRA
        # INED_WEIGHT", DEFAULT_RES2NET)), map_location="cpu"), strict=True)。公共目录由仓库根向上四级计算，显式路径优先，缺
        # 失文件立即报错。读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应
        # 关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pre
        # trained_pth，文件缺失或形状错误必须显式失败。
        load_strict_weights(model, require_weight(pretrained_path, "PRETRAINED_WEIGHT", DEFAULT_RES2NET), "encoder_pretrained")
    # 返回当前计算或构造的对象：return model。在前向方法中，它携带前序运算的数据依赖，外部训练损失可据此回传梯度；工厂函数返回完整骨干实例，以供PraNet注册为编码器。应根
    # 据具体调用方理解其语义，而非一概将返回值当成分割概率。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始
    # 化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    return model


# 定义特定深度Res2Net工厂入口：def res2net101_v1b(pretrained=False, pretrained_path=None, **kwargs):。调用
# 时pretrained控制是否从本地加载分类预训练，pretrained_path提供显式文件覆盖，其余kwargs传给骨干构造器。不同深度stage块数不同，不能混用权重或用较深
# 版本的结果冒充默认论文模型。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取Image
# Net权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
def res2net101_v1b(pretrained=False, pretrained_path=None, **kwargs):
    """Constructs a Res2Net-50_v1b_26w_4s lib.
    Args:
        pretrained (bool): If True, returns a lib pre-trained on ImageNet
    """
    # 实例化具体骨干：model = Res2Net(Bottle2neck, [3, 4, 23, 3], baseWidth=26, scale=4, **kwargs)。Bottl
    # e2neck是内部尺度分组瓶颈，列表为四个stage的块数，26和4对应宽度基准及尺度数。这些实参决定最终网络结构，预训练权重必须来自相同变体。 这些工厂函数决定骨干深度、分组宽度
    # 、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。
    # 公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    model = Res2Net(Bottle2neck, [3, 4, 23, 3], baseWidth=26, scale=4, **kwargs)
    # 仅在明确要求ImageNet预训练的情况下进入加载分支。完整分割checkpoint测试应构建相同网络但关闭此开关，随后严格加载分割权重；训练则必须在指定文件不存在时失败，不能无提
    # 示随机初始化。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测
    # 试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    if pretrained:
        # 配置或加载本地分类骨干权重：default = DEFAULT_PRETRAINED_DIR / "res2net" / "res2net101_v1b_26w_4s-0812c2
        # 46.pth"。公共目录由仓库根向上四级计算，显式路径优先，缺失文件立即报错。读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对
        # 。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割c
        # heckpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
        default = DEFAULT_PRETRAINED_DIR / "res2net" / "res2net101_v1b_26w_4s-0812c246.pth"
        # 配置或加载本地分类骨干权重：model.load_state_dict(torch.load(str(require_weight(pretrained_path, "PRETRA
        # INED_WEIGHT", default)), map_location="cpu"), strict=True)。公共目录由仓库根向上四级计算，显式路径优先，缺失文件立即报错。
        # 读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认Pra
        # Net使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_
        # pth，文件缺失或形状错误必须显式失败。
        load_strict_weights(model, require_weight(pretrained_path, "PRETRAINED_WEIGHT", default), "encoder_pretrained")
    # 返回当前计算或构造的对象：return model。在前向方法中，它携带前序运算的数据依赖，外部训练损失可据此回传梯度；工厂函数返回完整骨干实例，以供PraNet注册为编码器。应根
    # 据具体调用方理解其语义，而非一概将返回值当成分割概率。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始
    # 化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    return model


# 定义特定深度Res2Net工厂入口：def res2net50_v1b_26w_4s(pretrained=False, pretrained_path=None, **kwarg
# s):。调用时pretrained控制是否从本地加载分类预训练，pretrained_path提供显式文件覆盖，其余kwargs传给骨干构造器。不同深度stage块数不同，不能混用
# 权重或用较深版本的结果冒充默认论文模型。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读
# 取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
def res2net50_v1b_26w_4s(pretrained=False, pretrained_path=None, **kwargs):
    """Constructs a Res2Net-50_v1b_26w_4s lib.
    Args:
        pretrained (bool): If True, returns a lib pre-trained on ImageNet
    """
    # 实例化具体骨干：model = Res2Net(Bottle2neck, [3, 4, 6, 3], baseWidth=26, scale=4, **kwargs)。Bottle
    # 2neck是内部尺度分组瓶颈，列表为四个stage的块数，26和4对应宽度基准及尺度数。这些实参决定最终网络结构，预训练权重必须来自相同变体。 这些工厂函数决定骨干深度、分组宽度、
    # 初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公
    # 共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    model = Res2Net(Bottle2neck, [3, 4, 6, 3], baseWidth=26, scale=4, **kwargs)
    # 仅在明确要求ImageNet预训练的情况下进入加载分支。完整分割checkpoint测试应构建相同网络但关闭此开关，随后严格加载分割权重；训练则必须在指定文件不存在时失败，不能无提
    # 示随机初始化。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测
    # 试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    if pretrained:
        # 项目根目录向上四级；与 EMCAD 公共 pretrained_pth 根一致。
        # 配置或加载本地分类骨干权重：path = require_weight(pretrained_path, "PRETRAINED_WEIGHT", DEFAULT_RES2NET)
        # 。公共目录由仓库根向上四级计算，显式路径优先，缺失文件立即报错。读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对。 这些工厂函
        # 数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoi
        # nt时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
        path = require_weight(pretrained_path, "PRETRAINED_WEIGHT", DEFAULT_RES2NET)
        # 从已经确认存在的本地权重文件反序列化state_dict，并先映射到CPU以避免初始化时直接占用GPU显存或依赖文件保存设备编号。权重必须来自可信来源，旧PyTorch反序列化不能
        # 安全处理任意不可信文件。读取成功不代表参数形状已经匹配，下一句仍需严格加载。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4
        # s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必
        # 须显式失败。
        with load_event("encoder_pretrained", path, detail="strict=True"):
            model_state = torch.load(str(path), map_location="cpu")
        # 将完整Res2Net分类骨干参数及BN缓冲区加载到当前实例，要求参数键和对应形状匹配；遇到不匹配应明确失败并检查模型变体及权重来源。此处不删除未知参数、不采用任意strict=Fa
        # lse，也不在加载失败时静默退化为随机初始化。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要
        # 求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
            model.load_state_dict(model_state, strict=True)
    # 返回当前计算或构造的对象：return model。在前向方法中，它携带前序运算的数据依赖，外部训练损失可据此回传梯度；工厂函数返回完整骨干实例，以供PraNet注册为编码器。应根
    # 据具体调用方理解其语义，而非一概将返回值当成分割概率。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始
    # 化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    return model


# 定义特定深度Res2Net工厂入口：def res2net101_v1b_26w_4s(pretrained=False, pretrained_path=None, **kwar
# gs):。调用时pretrained控制是否从本地加载分类预训练，pretrained_path提供显式文件覆盖，其余kwargs传给骨干构造器。不同深度stage块数不同，不能混
# 用权重或用较深版本的结果冒充默认论文模型。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时
# 读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
def res2net101_v1b_26w_4s(pretrained=False, pretrained_path=None, **kwargs):
    """Constructs a Res2Net-50_v1b_26w_4s lib.
    Args:
        pretrained (bool): If True, returns a lib pre-trained on ImageNet
    """
    # 实例化具体骨干：model = Res2Net(Bottle2neck, [3, 4, 23, 3], baseWidth=26, scale=4, **kwargs)。Bottl
    # e2neck是内部尺度分组瓶颈，列表为四个stage的块数，26和4对应宽度基准及尺度数。这些实参决定最终网络结构，预训练权重必须来自相同变体。 这些工厂函数决定骨干深度、分组宽度
    # 、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。
    # 公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    model = Res2Net(Bottle2neck, [3, 4, 23, 3], baseWidth=26, scale=4, **kwargs)
    # 仅在明确要求ImageNet预训练的情况下进入加载分支。完整分割checkpoint测试应构建相同网络但关闭此开关，随后严格加载分割权重；训练则必须在指定文件不存在时失败，不能无提
    # 示随机初始化。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测
    # 试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    if pretrained:
        # 配置或加载本地分类骨干权重：default = DEFAULT_PRETRAINED_DIR / "res2net" / "res2net101_v1b_26w_4s-0812c2
        # 46.pth"。公共目录由仓库根向上四级计算，显式路径优先，缺失文件立即报错。读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对
        # 。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割c
        # heckpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
        default = DEFAULT_PRETRAINED_DIR / "res2net" / "res2net101_v1b_26w_4s-0812c246.pth"
        # 配置或加载本地分类骨干权重：model.load_state_dict(torch.load(str(require_weight(pretrained_path, "PRETRA
        # INED_WEIGHT", default)), map_location="cpu"), strict=True)。公共目录由仓库根向上四级计算，显式路径优先，缺失文件立即报错。
        # 读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认Pra
        # Net使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_
        # pth，文件缺失或形状错误必须显式失败。
        load_strict_weights(model, require_weight(pretrained_path, "PRETRAINED_WEIGHT", default), "encoder_pretrained")
    # 返回当前计算或构造的对象：return model。在前向方法中，它携带前序运算的数据依赖，外部训练损失可据此回传梯度；工厂函数返回完整骨干实例，以供PraNet注册为编码器。应根
    # 据具体调用方理解其语义，而非一概将返回值当成分割概率。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始
    # 化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    return model


# 定义特定深度Res2Net工厂入口：def res2net152_v1b_26w_4s(pretrained=False, pretrained_path=None, **kwar
# gs):。调用时pretrained控制是否从本地加载分类预训练，pretrained_path提供显式文件覆盖，其余kwargs传给骨干构造器。不同深度stage块数不同，不能混
# 用权重或用较深版本的结果冒充默认论文模型。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时
# 读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
def res2net152_v1b_26w_4s(pretrained=False, pretrained_path=None, **kwargs):
    """Constructs a Res2Net-50_v1b_26w_4s lib.
    Args:
        pretrained (bool): If True, returns a lib pre-trained on ImageNet
    """
    # 实例化具体骨干：model = Res2Net(Bottle2neck, [3, 8, 36, 3], baseWidth=26, scale=4, **kwargs)。Bottl
    # e2neck是内部尺度分组瓶颈，列表为四个stage的块数，26和4对应宽度基准及尺度数。这些实参决定最终网络结构，预训练权重必须来自相同变体。 这些工厂函数决定骨干深度、分组宽度
    # 、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。
    # 公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    model = Res2Net(Bottle2neck, [3, 8, 36, 3], baseWidth=26, scale=4, **kwargs)
    # 仅在明确要求ImageNet预训练的情况下进入加载分支。完整分割checkpoint测试应构建相同网络但关闭此开关，随后严格加载分割权重；训练则必须在指定文件不存在时失败，不能无提
    # 示随机初始化。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测
    # 试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    if pretrained:
        # 原代码未提供152层官方文件名和链接，不猜测文件来源。
        # 配置或加载本地分类骨干权重：default = DEFAULT_PRETRAINED_DIR / "res2net" / "res2net152_v1b_26w_4s.pth"。公
        # 共目录由仓库根向上四级计算，显式路径优先，缺失文件立即报错。读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对。 这些工厂函数决
        # 定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint
        # 时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
        default = DEFAULT_PRETRAINED_DIR / "res2net" / "res2net152_v1b_26w_4s.pth"
        # 配置或加载本地分类骨干权重：model.load_state_dict(torch.load(str(require_weight(pretrained_path, "PRETRA
        # INED_WEIGHT", default)), map_location="cpu"), strict=True)。公共目录由仓库根向上四级计算，显式路径优先，缺失文件立即报错。
        # 读取后使用严格匹配，既避免错误变体权重进入训练，也避免自动下载和重复存储。文件来源和完整性仍需实际核对。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认Pra
        # Net使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_
        # pth，文件缺失或形状错误必须显式失败。
        load_strict_weights(model, require_weight(pretrained_path, "PRETRAINED_WEIGHT", default), "encoder_pretrained")
    # 返回当前计算或构造的对象：return model。在前向方法中，它携带前序运算的数据依赖，外部训练损失可据此回传梯度；工厂函数返回完整骨干实例，以供PraNet注册为编码器。应根
    # 据具体调用方理解其语义，而非一概将返回值当成分割概率。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始
    # 化明确要求时读取ImageNet权重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    return model


# 判断模块是否被直接执行，仅在独立运行此骨干文件时进入演示流程。被PraNet训练入口导入时不创建随机样本或自动执行训练。应优先使用项目根目录的正式入口，而不是把此演示用作数据集训练
# 。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权重；测试完整分割c
# heckpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
if __name__ == '__main__':
    # 这是作者提供的直接执行演示，用于构造随机输入、迁移模型到CUDA或打印输出尺寸。该操作不代表真实数据加载、分割训练或指标验收通过；运行它仍需要对应GPU环境与预训练文件。正式测试应
    # 使用专门的冒烟入口。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权
    # 重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    images = torch.rand(1, 3, 224, 224).cuda(0)
    model = res2net50_v1b_26w_4s(pretrained=True)
    # 这是作者提供的直接执行演示，用于构造随机输入、迁移模型到CUDA或打印输出尺寸。该操作不代表真实数据加载、分割训练或指标验收通过；运行它仍需要对应GPU环境与预训练文件。正式测试应
    # 使用专门的冒烟入口。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权
    # 重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    model = model.cuda(0)
    # 这是作者提供的直接执行演示，用于构造随机输入、迁移模型到CUDA或打印输出尺寸。该操作不代表真实数据加载、分割训练或指标验收通过；运行它仍需要对应GPU环境与预训练文件。正式测试应
    # 使用专门的冒烟入口。 这些工厂函数决定骨干深度、分组宽度、初始化与预训练权重对应关系。默认PraNet使用50层、26w、4s的版本。只有训练初始化明确要求时读取ImageNet权
    # 重；测试完整分割checkpoint时应关闭骨干预训练。公共路径默认上四级pretrained_pth，文件缺失或形状错误必须显式失败。
    print(model(images).size())
