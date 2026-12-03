import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms


def paired_files(image_root, gt_root):
    """按唯一 stem 对齐并严格检查尺寸，不再依赖排序或静默删除异常样本。"""
    def index(root):
        result = {}
        for p in sorted(Path(root).iterdir()):
            if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}:
                k = p.stem.casefold()
                if k in result:
                    raise ValueError(f'Duplicate sample ID: {result[k]} and {p}')
                result[k] = p
        if not result:
            raise ValueError(f'Empty image directory: {root}')
        return result
    images, masks = index(image_root), index(gt_root)
    if images.keys() != masks.keys():
        raise ValueError(f'Unpaired samples: {images.keys()-masks.keys()} / {masks.keys()-images.keys()}')
    pairs = [(str(images[k]), str(masks[k])) for k in sorted(images)]
    for ip, mp in pairs:
        with Image.open(ip) as im, Image.open(mp) as gt:
            if im.size != gt.size:
                raise ValueError(f'Image/mask size mismatch: {ip} / {mp}')
    return [p[0] for p in pairs], [p[1] for p in pairs]


class PolypDataset(data.Dataset):
    """
    dataloader for polyp segmentation tasks
    """
    def __init__(self, image_root, gt_root, trainsize):
        self.trainsize = trainsize
        self.images, self.gts = paired_files(image_root, gt_root)
        self.size = len(self.images)
        self.img_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])

    def __getitem__(self, index):
        image = self.rgb_loader(self.images[index])
        gt = self.binary_loader(self.gts[index])
        image = self.img_transform(image)
        gt = self.gt_transform(gt)
        return image, gt

    def filter_files(self):
        # 保留兼容方法；构造函数已严格校验配对与尺寸。
        for ip, mp in zip(self.images, self.gts):
            with Image.open(ip) as im, Image.open(mp) as gt:
                if im.size != gt.size:
                    raise ValueError(f'Image/mask size mismatch: {ip} / {mp}')

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            raw = np.asarray(img.convert('L'))
            if not np.isin(raw, [0, 1, 255]).all():
                raise ValueError(f'Unexpected mask values: {path}')
            return Image.fromarray((raw != 0).astype(np.uint8) * 255)

    def resize(self, img, gt):
        assert img.size == gt.size
        w, h = img.size
        if h < self.trainsize or w < self.trainsize:
            h = max(h, self.trainsize)
            w = max(w, self.trainsize)
            return img.resize((w, h), Image.BILINEAR), gt.resize((w, h), Image.NEAREST)
        else:
            return img, gt

    def __len__(self):
        return self.size


def get_loader(image_root, gt_root, batchsize, trainsize, shuffle=True, num_workers=4, pin_memory=True):

    dataset = PolypDataset(image_root, gt_root, trainsize)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader


class test_dataset:
    def __init__(self, image_root, gt_root, testsize):
        self.testsize = testsize
        self.images, self.gts = paired_files(image_root, gt_root)
        self.transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        image = self.rgb_loader(self.images[self.index])
        image = self.transform(image).unsqueeze(0)
        gt = self.binary_loader(self.gts[self.index])
        name = self.images[self.index].split('/')[-1]
        if name.endswith('.jpg'):
            name = name.split('.jpg')[0] + '.png'
        self.index += 1
        return image, gt, name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
