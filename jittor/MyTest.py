import os, argparse
from datetime import datetime
import uuid
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARED_ROOT = PROJECT_ROOT.joinpath('..','..','..','..').resolve()
import imageio

import jittor as jt
from jittor import nn

from lib.PraNet_Res2Net import PraNet
from utils.dataloader import test_dataset

jt.flags.use_cuda = 1


parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=352, help='testing size')
parser.add_argument('--pth_path', type=str, default=str(SHARED_ROOT/'pretrained_pth'/'pranet'/'PraNet-ori.pth'))
parser.add_argument('--data_root', default=str(SHARED_ROOT/'data'/'polyp'/'TestDataset'))
opt = parser.parse_args()
if not Path(opt.pth_path).is_file():
    raise FileNotFoundError(opt.pth_path)
run_root = PROJECT_ROOT/'results'/'jittor_runs'/(datetime.now().strftime('%Y%m%d%H%M%S')+'_'+uuid.uuid4().hex[:8])
run_root.mkdir(parents=True, exist_ok=False)
print('Jittor prediction root:', run_root)

for _data_name in ['CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir']:
    data_path = str(Path(opt.data_root)/_data_name)
    save_path = str(run_root/'JittorPraNet'/_data_name) + os.sep
    model = PraNet()
    model.load(opt.pth_path)
    model.eval()

    os.makedirs(save_path, exist_ok=True)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    test_loader = test_dataset(image_root, gt_root, opt.testsize) \
        .set_attrs(batch_size=1, shuffle=False)

    for image, gt, name in test_loader:
        gt /= (gt.max() + 1e-08)
        (res5, res4, res3, res2) = model(image)

        res = res2
        c, h, w = gt.shape
        upsample = nn.upsample(res, size=(h, w), mode='bilinear')
        res = upsample.sigmoid().data.squeeze()
        res = ((res - res.min()) / ((res.max() - res.min()) + 1e-08))
        print('> {} - {}'.format(_data_name, name))
        imageio.imwrite((save_path + name[0]), (res * 255).round().astype('uint8'))