import torch
import numpy as np
from thop import profile
from thop import clever_format


# 按作者实现逐元素限制梯度，而不是全局梯度范数裁剪。应在loss.backward之后和optimizer.step之前调用，确保本轮更新使用裁剪后的梯度。无梯度参数应保留
# None，不能为未参与forward的参数伪造梯度。
def clip_gradient(optimizer, grad_clip):
    """
    For calibrating misalignment gradient via cliping gradient technique
    :param optimizer:
    :param grad_clip:
    :return:
    """
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


# 根据初始学习率、训练轮次和预设衰减间隔计算当前学习率。原代码将当前学习率反复乘衰减因子会导致超出周期后过度衰减，现已以初始学习率计算。默认20轮短于50轮衰减间隔，正常不
# 触发衰减。
def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = init_lr * decay


# 为训练日志维护最近若干次损失及样本加权平均。需要区分全局平均、最近窗口平均及最后一次值；原作者show返回最近窗口的张量均值，并非整个epoch的全局测试指标。统计日志不
# 是新的优化目标。
class AvgMeter(object):
    def __init__(self, num=40):
        self.num = num
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.losses = []

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(val)

    def show(self):
        return torch.mean(torch.stack(self.losses[np.maximum(len(self.losses)-self.num, 0):]))


# 保留作者使用THOP profile和clever_format的复杂度统计方法。输入张量的形状、通道、精度和设备都会影响统计或性能。THOP称为FLOPs的输出通常对应
# 其乘加计数口径，不擅自乘二；插值、逐元素计算及自定义算子可能漏计，应另行说明。
def CalParams(model, input_tensor):
    """
    Usage:
        Calculate Params and FLOPs via [THOP](https://github.com/Lyken17/pytorch-OpCounter)
    Necessarity:
        from thop import profile
        from thop import clever_format
    :param model:
    :param input_tensor:
    :return:
    """
    flops, params = profile(model, inputs=(input_tensor,))
    flops, params = clever_format([flops, params], "%.3f")
    print('[Statistics Information]\nFLOPs: {}\nParams: {}'.format(flops, params))