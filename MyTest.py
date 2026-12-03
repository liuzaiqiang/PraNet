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
from utils.dataloader import test_dataset

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=352, help='testing size')
parser.add_argument('--pth_path', type=str, default=str(os.environ.get('PRANET_AUTHOR_CHECKPOINT') or DEFAULT_PRETRAINED_DIR/'pranet'/'PraNet-19.pth'))
parser.add_argument('--data_root', type=Path, default=Path(os.environ.get('AUTHOR_TEST_ROOT') or DEFAULT_AUTHOR_TEST))
opt = parser.parse_args()
if not Path(opt.pth_path).is_file():
    raise FileNotFoundError(opt.pth_path)
run_root = PROJECT_ROOT/'results'/'author_runs'/(datetime.now().strftime('%Y%m%d%H%M%S')+'_'+uuid.uuid4().hex[:8])
run_root.mkdir(parents=True, exist_ok=False)
print('Author prediction root:', run_root)

for _data_name in ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']:
    data_path = str(opt.data_root / _data_name)
    save_path = str(run_root / 'PraNet' / _data_name) + os.sep
    model = PraNet(pretrained=False)
    model.load_state_dict(torch.load(opt.pth_path, map_location='cpu'), strict=True)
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

        with torch.no_grad():
            res5, res4, res3, res2 = model(image)
        res = res2
        res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        Image.fromarray(np.rint(res * 255).astype(np.uint8)).save(save_path+name)