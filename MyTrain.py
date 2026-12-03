import torch
from torch.autograd import Variable
import os
from pathlib import Path
import argparse
from datetime import datetime
import random
import json
import uuid
import numpy as np
from lib.project_paths import DEFAULT_AUTHOR_TRAIN, DEFAULT_RES2NET, PROJECT_ROOT
from lib.experiment_paths import experiment_path
from lib.PraNet_Res2Net import PraNet
from utils.dataloader import get_loader
from utils.utils import clip_gradient, adjust_lr, AvgMeter
import torch.nn.functional as F


# 作者旧入口的结构损失，以局部标签差异作为权重，对逐像素BCE和软交并进行加权。现代PyTorch必须使用reduction='none'获取逐像素BCE。该函数输入的是原
# 始logits，不能提前sigmoid；损失内部的概率转换用于软IoU分支。
def structure_loss(pred, mask):
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask)*weit).sum(dim=(2, 3))
    union = ((pred + mask)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)
    return (wbce + wiou).mean()


# 此为原作者历史训练入口，而非EMCAD内部划分的统一正式入口。每个epoch遍历训练数据并按三个尺度进行独立参数更新，四个头等权结构损失。旧协议保留原作者联合训练与外测方
# 式，输出已改为按超参数组织；不能将其结果与内部验证TopN协议混用。
def train(train_loader, model, optimizer, epoch):
    model.train()
    # ---- multi-scale training ----
    # 三个尺度对应同一个训练batch的三次独立优化器更新。352输入经过32倍数取整得到256、352、448，最大尺寸决定部分GPU资源需求。该配置来自作者，不应因其他模型
    # 采用224输入就擅自改变。
    size_rates = [0.75, 1, 1.25]
    loss_record2, loss_record3, loss_record4, loss_record5 = AvgMeter(), AvgMeter(), AvgMeter(), AvgMeter()
    for i, pack in enumerate(train_loader, start=1):
        for rate in size_rates:
            # 清除上一次更新留下的梯度。原训练在每个尺度单独执行零梯度、前向、四头损失、反向和更新，所以这里不是跨尺度累计梯度后统一更新。改变调用位置会改变实际训练机制。
            optimizer.zero_grad()
            # ---- data prepare ----
            images, gts = pack
            images = Variable(images).cuda()
            gts = Variable(gts).cuda()
            # ---- rescale ----
            # 将当前尺度边长取整到32的倍数，以满足骨干下采样和PPD固定插值对齐关系。应注意Python round对恰好半整数的舍入规则；默认三个实际尺寸为256、352、448。
            trainsize = int(round(opt.trainsize*rate/32)*32)
            if rate != 1:
                images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            # ---- forward ----
            # 按照作者forward返回顺序解包全局粗预测、RA4、RA3与RA2。输出均为单通道logits，训练四张分别监督，测试最终取RA2。不能因其他模型输出列表不同而机械地平
            # 均这些预测。
            lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2 = model(images)
            # ---- loss function ----
            loss5 = structure_loss(lateral_map_5, gts)
            loss4 = structure_loss(lateral_map_4, gts)
            loss3 = structure_loss(lateral_map_3, gts)
            loss2 = structure_loss(lateral_map_2, gts)
            # 原作者四个监督头采用等权损失相加，既直接约束各级预测，也使后级损失通过反向门控依赖传播到前级。这里没有额外权重或新增模块；改变各损失权重应作为独立研究实验记录。
            loss = loss2 + loss3 + loss4 + loss5    # TODO: try different weights for loss
            # ---- backward ----
            # 计算总结构损失关于实际参与当前前向的参数梯度。随后按原作者方式裁剪并更新Adam。运行到这一句不代表所有关键参数都更新，统一新入口会额外核对关键预测头梯度及首次更新前后差
            # 异。
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            # ---- recording loss ----
            if rate == 1:
                loss_record2.update(loss2.data, opt.batchsize)
                loss_record3.update(loss3.data, opt.batchsize)
                loss_record4.update(loss4.data, opt.batchsize)
                loss_record5.update(loss5.data, opt.batchsize)
        # ---- train visualization ----
        if i % 20 == 0 or i == total_step:
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  '[lateral-2: {:.4f}, lateral-3: {:0.4f}, lateral-4: {:0.4f}, lateral-5: {:0.4f}]'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         loss_record2.show(), loss_record3.show(), loss_record4.show(), loss_record5.show()))
    save_path = str(opt.run_dir) + os.sep
    if epoch % 10 == 0 or epoch == opt.epoch:
        torch.save(model.state_dict(), save_path + 'PraNet-%d.pth' % epoch)
        print('[Saving Snapshot:]', save_path + 'PraNet-%d.pth'% epoch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int,
                        default=20, help='epoch number')
    parser.add_argument('--lr', type=float,
                        default=1e-4, help='learning rate')
    parser.add_argument('--batchsize', type=int,
                        default=16, help='training batch size')
    parser.add_argument('--trainsize', type=int,
                        default=352, help='training dataset size')
    parser.add_argument('--clip', type=float,
                        default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float,
                        default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int,
                        default=50, help='every n epochs decay learning rate')
    parser.add_argument('--train_path', type=str,
                        default=str(os.environ.get('AUTHOR_TRAIN_ROOT') or DEFAULT_AUTHOR_TRAIN), help='path to train dataset')
    parser.add_argument('--train_save', type=str,
                        default='PraNet_Res2Net')
    parser.add_argument('--seed', type=int, default=2222)
    parser.add_argument('--pretrained', default=str(os.environ.get('PRETRAINED_WEIGHT') or DEFAULT_RES2NET))
    parser.add_argument('--output_root', type=Path, default=PROJECT_ROOT/'model_pth')
    opt = parser.parse_args()
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed_all(opt.seed)
    # 按实际训练数据目录名、固定骨干、尺寸、batch、epoch、学习率、随机种子和唯一Run ID创建作者协议独立实验路径。旧快照路径已替换为该结构，以便定位权重产生条件并
    # 避免覆盖历史结果。
    opt.run_dir = experiment_path(opt.output_root, 'AuthorPolyp', Path(opt.train_path).resolve().name, 'res2net50', opt.trainsize, opt.batchsize, opt.epoch, opt.lr, opt.seed, datetime.now().strftime('%Y%m%d%H%M%S')+'_'+uuid.uuid4().hex[:8])
    opt.run_dir.mkdir(parents=True, exist_ok=False)
    (opt.run_dir/'config.json').write_text(json.dumps(vars(opt), default=str, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Author protocol output:', opt.run_dir)

    # ---- build models ----
    # torch.cuda.set_device(0)  # set your gpu device
    model = PraNet(pretrained_path=opt.pretrained).cuda()

    # ---- flops and params ----
    # from utils.utils import CalParams
    # x = torch.randn(1, 3, 352, 352).cuda()
    # CalParams(lib, x)

    params = model.parameters()
    optimizer = torch.optim.Adam(params, opt.lr)

    image_root = '{}/images/'.format(opt.train_path)
    gt_root = '{}/masks/'.format(opt.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.trainsize)
    total_step = len(train_loader)

    print("#"*20, "Start Training", "#"*20)

    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        train(train_loader, model, optimizer, epoch)

