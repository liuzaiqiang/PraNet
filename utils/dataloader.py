import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms


# 为原作者历史加载器提供严格的图像掩膜配对。根据不区分大小写的stem建立索引，检查重复及两侧键集合，确保原图和GT尺寸一致。异常样本立即报错，不再沿用原作者静默过滤尺寸不
# 匹配样本的行为。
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


# 定义原作者历史息肉训练数据集类。训练读取RGB图像及单通道标签，保持ImageNet归一化及作者训练软标签缩放方式。它与新统一入口Polyp类属于不同使用场景，不能将其直
# 接作为完整独立验证和测试协议。
class PolypDataset(data.Dataset):
    """
    dataloader for polyp segmentation tasks
    """
    def __init__(self, image_root, gt_root, trainsize):
        self.trainsize = trainsize
        # 调用严格配对函数，确保两份列表对应相同样本ID且尺寸一致。数据顺序只用于稳定迭代，不应成为配对依据。若某个标注缺失或尺寸异常，训练启动前应停止并检查数据，而不是悄悄丢弃样
        # 本改变划分。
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

    # 使用二进制文件上下文读取RGB图像，convert操作在文件关闭前产生独立图像内容。这样可避免长时间运行时积累未关闭的文件资源。RGB顺序与预训练编码器ImageNet标
    # 准化一致，不能把BGR输入按相同均值和标准差处理。
    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    # 读取单通道标注并核对二值编码。原始值0表示背景，合法非零值1或255表示前景；转换至0/255后交给训练变换。此规则只适用于息肉二分类，不能对Synapse多类别索引使用
    # 相同的非零合并。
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


# 构造PyTorch DataLoader，使用配置batch、shuffle、worker及pin_memory控制训练数据迭代和传输。DataLoader本身不决定训练
# 损失或模型结构，shuffle只改变当前训练划分内部顺序，不能把验证或测试样本并入训练。
def get_loader(image_root, gt_root, batchsize, trainsize, shuffle=True, num_workers=4, pin_memory=True):

    dataset = PolypDataset(image_root, gt_root, trainsize)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader


# 保留原作者历史测试迭代类，通过内部索引按固定样本列表逐张读取图像与真值。输入图像缩放到测试尺寸并标准化，真值保留原始空间，最终模型输出恢复至该尺寸。正式统一实验还应使用具
# 备清单哈希、独立验证和指标保存的新入口。
class test_dataset:
    def __init__(self, image_root, gt_root, testsize):
        self.testsize = testsize
        # 调用严格配对函数，确保两份列表对应相同样本ID且尺寸一致。数据顺序只用于稳定迭代，不应成为配对依据。若某个标注缺失或尺寸异常，训练启动前应停止并检查数据，而不是悄悄丢弃样
        # 本改变划分。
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

    # 使用二进制文件上下文读取RGB图像，convert操作在文件关闭前产生独立图像内容。这样可避免长时间运行时积累未关闭的文件资源。RGB顺序与预训练编码器ImageNet标
    # 准化一致，不能把BGR输入按相同均值和标准差处理。
    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    # 读取单通道标注并核对二值编码。原始值0表示背景，合法非零值1或255表示前景；转换至0/255后交给训练变换。此规则只适用于息肉二分类，不能对Synapse多类别索引使用
    # 相同的非零合并。
    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
