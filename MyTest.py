import torch
import torch.nn.functional as F
import numpy as np
import os, argparse
from datetime import datetime
import uuid
from pathlib import Path
from lib.project_paths import DEFAULT_AUTHOR_TEST, DEFAULT_PRETRAINED_DIR, PROJECT_ROOT
from PIL import Image
from lib.PraNet_Res2Net import PraNet
from lib.load_logging import load_strict_weights, emit_load
from utils.dataloader import test_dataset

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=352, help='testing size')
# 旧作者外测入口默认读取上四级公共pretrained_pth/pranet/PraNet-19.pth，也可以通过显式参数或环境变量覆盖。该文件是完整息肉分割权重而非Re
# s2Net ImageNet分类骨干。正式内部统一实验仍应使用run_polyp测试并明确指定验证选定checkpoint。
parser.add_argument('--pth_path', type=str, default=str(os.environ.get('PRANET_AUTHOR_CHECKPOINT') or DEFAULT_PRETRAINED_DIR/'pranet'/'PraNet-19.pth'))
parser.add_argument('--data_root', type=Path, default=Path(os.environ.get('AUTHOR_TEST_ROOT') or DEFAULT_AUTHOR_TEST))
opt = parser.parse_args()
if not Path(opt.pth_path).is_file():
    emit_load(f'[LOAD_FAILED] role=author_checkpoint path={Path(opt.pth_path).resolve()} error=FileNotFoundError', error=True)
    raise FileNotFoundError(opt.pth_path)
run_root = PROJECT_ROOT/'results'/'author_runs'/(datetime.now().strftime('%Y%m%d%H%M%S')+'_'+uuid.uuid4().hex[:8])
run_root.mkdir(parents=True, exist_ok=False)
print('Author prediction root:', run_root)

for _data_name in ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']:
    data_path = str(opt.data_root / _data_name)
    save_path = str(run_root / 'PraNet' / _data_name) + os.sep
    # 构造相同的PraNet V1拓扑，但不加载额外ImageNet权重，因为完整分割checkpoint将恢复骨干及解码器。这样避免测试阶段重复依赖初始化文件、发生参数覆盖或
    # 无意义的网络下载。
    model = PraNet(pretrained=False)
    # 从指定可信本地权重读取完整state_dict，先映射到CPU并严格匹配。不能通过删除不匹配参数或使用strict=False掩盖结构错误。该旧入口接受作者裸state_
    # dict，与新统一入口的完整训练checkpoint格式不同。
    load_strict_weights(model, opt.pth_path, 'author_checkpoint')
    model.cuda()
    model.eval()

    os.makedirs(save_path, exist_ok=True)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    test_loader = test_dataset(image_root, gt_root, opt.testsize)

    for i in range(test_loader.size):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        # 测试不需要计算训练梯度，故使用no_grad包住模型前向，减少显存及计算图保留风险。model.eval另行控制BN行为，二者不能互相替代。输出仍需恢复原图尺寸后执行原作
        # 者后处理。
        with torch.no_grad():
            res5, res4, res3, res2 = model(image)
        # 作者明确选择第四个返回值，即最末RA2细化预测，而不是PPD粗图或多头均值。这是模型原生推理规则；额外融合其他输出可能改变指标与复杂度，不能冒充原作者复现。
        res = res2
        res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        Image.fromarray(np.rint(res * 255).astype(np.uint8)).save(save_path+name)