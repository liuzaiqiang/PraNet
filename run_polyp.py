"""PraNet V1 息肉分割统一协议入口；保留作者网络，不支持多分类。
正式训练前必须在目标机器执行 smoke 并检查报告；本文件提交不等于已验收。
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import os
import platform
import sys
from importlib import metadata
import random
import re
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from medpy.metric import binary as surface
from lib.PraNet_Res2Net import PraNet
from utils.utils import CalParams

from lib.project_paths import PROJECT_ROOT as PROJECT, DEFAULT_POLYP_ROOT as DATA_ROOT, DEFAULT_RES2NET as WEIGHT
from lib.experiment_paths import experiment_path
from lib.load_logging import load_event, emit_load
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SCALES = (0.75, 1.0, 1.25)
RESAMPLE = getattr(Image, "Resampling", Image)
MEAN = np.array([.485,.456,.406], dtype=np.float32)
STD = np.array([.229,.224,.225], dtype=np.float32)


# 文件哈希用于实验溯源：同名文件可能在不同机器、下载批次或预处理版本中包含不同内容。这里按块读取字节并计算SHA256，避免把大权重一次性载入内存。它证明的是文件字节是否一
# 致，而非患者身份、视觉相似性或预训练文件来源可信。正式实验应将哈希和文件清单一起保存，而不能只记录文件名。
def sha(path):
    """按块读取文件计算摘要，避免一次性把大型权重载入内存。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# 本函数将实验配置、最佳验证记录和指标汇总写成标准JSON。NaN与Inf不是标准JSON数值，故先递归转换为null；这样单边空掩膜导致的不可定义表面距离不会被误写成零。
# 临时文件与最终文件处于同一目录，先写完再替换可减少训练异常中断产生半写入配置的风险。
def json_write(path, data):
    """非有限指标用 null 表示；先写临时文件再原子替换，避免半写入配置。"""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)):
            return [clean(x) for x in v]
        if isinstance(v,float) and not math.isfinite(v):
            return None
        return v
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(data),ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def runtime_metadata(device):
    """只采集实验相关环境；不转储全部环境变量，不修改随机种子或训练状态。"""
    packages={}
    for name in ("torch", "torchvision", "numpy", "scipy", "Pillow", "MedPy", "SimpleITK", "thop"):
        try:
            packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name]=None
    git={}
    for key, args in (("commit", ["rev-parse", "HEAD"]),
                      ("branch", ["rev-parse", "--abbrev-ref", "HEAD"]),
                      ("tracked_changes", ["status", "--porcelain", "--untracked-files=no"])):
        try:
            git[key]=subprocess.check_output(["git", *args], cwd=PROJECT, text=True,
                                             stderr=subprocess.STDOUT, timeout=10).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            git[key]=None
            git[key+"_error"]=type(exc).__name__
    info={"started_at":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
          "hostname":platform.node(), "platform":platform.platform(),
          "python_version":platform.python_version(), "python_executable":sys.executable,
          "working_directory":str(Path.cwd()), "project_root":str(PROJECT),
          "argv":list(sys.argv), "pid":os.getpid(), "device":str(device),
          "packages":packages, "git":git, "torch_cuda_version":torch.version.cuda,
          "cudnn_version":torch.backends.cudnn.version(),
          "cudnn_deterministic":torch.backends.cudnn.deterministic,
          "cudnn_benchmark":torch.backends.cudnn.benchmark,
          "environment":{key:os.environ.get(key) for key in
                         ("CONDA_BASE","CONDA_ENV_PREFIX","CONDA_PREFIX","CUDA_VISIBLE_DEVICES",
                          "RUN_PURPOSE","PRANET_RUN_ID","PRANET_LAUNCH_LOG","PRANET_QUEUE_WAIT")}}
    if device.type=="cuda":
        idx=device.index if device.index is not None else torch.cuda.current_device()
        props=torch.cuda.get_device_properties(idx)
        info["gpu"]={"logical_index":idx,"name":props.name,"total_memory_bytes":props.total_memory,
                     "compute_capability":[props.major,props.minor],
                     "visible_device_count":torch.cuda.device_count()}
    return info


def log_config(label, config):
    """打印启动配置但不重复输出几千条数据集指纹；完整 manifest 仍保存在 JSON 和 checkpoint。"""
    compact={k:v for k,v in config.items() if k!="manifest"}
    if "manifest" in config:
        compact["manifest_counts"]={k:len(v) for k,v in config["manifest"].items()}
    logging.info("%s:\n%s",label,json.dumps(compact,ensure_ascii=False,indent=2,default=str))


# 构建确定性的文件stem索引，拒绝同一目录中出现相同stem的不同文件。图像与掩膜随后按键集合精确配对，而不是分别排序后按位置硬配对。大小写归一化能帮助发现潜在冲突，但文
# 件系统本身仍可能区分大小写。目录为空或不存在应直接失败，不能悄悄删除错误样本。
def index(folder):
    """按不区分大小写的 stem 配对；缺目录、空目录、重复 ID 均立即失败。"""
    result = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.stem.casefold()
            if key in result:
                raise ValueError(f"Duplicate ID: {result[key]} and {path}")
            result[key] = path
    if not result:
        raise ValueError(f"No image files: {folder}")
    return result


# 该数据集类读取EMCAD现有的内部train、val、test目录，保持样本划分一致，同时保留PraNet原作者的RGB标准化和训练软掩膜缩放机制。训练返回固定尺寸张量，
# 验证测试额外保留原图尺寸、原始二值GT和唯一ID。它不生成随机划分，也不复制或修改公共数据。
class Polyp(Dataset):
    """读取 EMCAD 已有 split 目录；不重新划分，不更改公共数据。"""
    def __init__(self, root, split, size):
        self.size, self.split = size, split
        # 分别建立图像和掩膜的stem索引。随后比较两个键集合，确保每个样本存在一一对应的标注；仅比较文件数量是不充分的，因为两个目录可能同样长但文件ID不同。排序只用于稳定输出顺
        # 序，而不是决定配对关系。
        images, masks = index(root/split/"images"), index(root/split/"masks")
        # 此条件检查两侧样本键集合是否完全相同。如果缺失图像或标签，立即报错并显示两侧差集。科研实验不能通过忽略异常样本来凑出可运行的数据加载器，否则训练和评价样本数量发生变化，难
        # 以与其他模型公平比较。
        if images.keys() != masks.keys():
            raise ValueError(f"Unpaired {split}: image-only={images.keys()-masks.keys()}, mask-only={masks.keys()-images.keys()}")
        self.items = [(k,images[k],masks[k]) for k in sorted(images)]

    def __len__(self):
        return len(self.items)

    # 根据稳定样本列表读取一个真实图像、标签及ID，明确图像通道和标签编码。训练路径执行作者所需缩放并返回CHW张量及单通道软目标；评估路径保留原图和原始二值GT，从而在恢复原
    # 空间后计算指标。读取时使用上下文管理器，离开with块后关闭图像文件，防止长时间遍历造成文件描述符累积。
    def __getitem__(self,i):
        key,ip,mp = self.items[i]
        # 使用Pillow上下文管理器读取RGB图像，随后复制数组，使后续张量处理不依赖已关闭的文件句柄。convert RGB明确将输入转换为三个颜色通道，避免OpenCV默认B
        # GR与ImageNet均值方差顺序不一致。原始图像尺寸用于标签校验及评价结果空间恢复。
        with load_event("image_decode", ip, report=False):
            with Image.open(ip) as im:
                rgb = np.asarray(im.convert("RGB")).copy()
        # 读取真实标签而不把它当普通彩色图像进行ImageNet归一化。原始数组用于检测非法类别值和多通道不一致；如果先无条件转换或阈值化，可能掩盖数据准备错误。上下文管理器确保读
        # 完及时关闭资源，适合长期运行的训练和批量测试。
        with load_event("mask_decode", mp, report=False):
            with Image.open(mp) as im:
                raw = np.asarray(im).copy()
        if raw.ndim == 3:
            if raw.shape[2] != 3 or not np.array_equal(raw[:,:,0],raw[:,:,1]) or not np.array_equal(raw[:,:,0],raw[:,:,2]):
                raise ValueError(f"Mask is not grayscale binary: {mp}")
            raw = raw[:,:,0]
        if raw.ndim != 2 or raw.shape != rgb.shape[:2]:
            raise ValueError(f"Image/mask shape mismatch: {ip} / {mp}")
        # 严格检查二值标注允许的编码范围。0表示背景，1或255表示前景。其他值可能来自错误的图像压缩、插值或标签编码，不能在没有数据依据的情况下全部阈值化。若此条件触发，需要查看
        # 数据集的标注格式及EMCAD已有解码规则，而不是删除报错样本。
        if not np.isin(raw,[0,1,255]).all():
            raise ValueError(f"Unexpected mask values: {mp}, {np.unique(raw)[:20]}")
        # 在确认原始标签只有0、1、255后，将非零合法值统一转换成前景1。这样原图空间的掩膜是确定的二值离散数据，而训练过程中可按作者方法生成软目标。此操作不改变文件本身，仅在内
        # 存中转换，不能用于多类别器官标签。
        mask = (raw != 0).astype(np.uint8)
        # 将RGB图像缩放至当前网络输入分辨率，并转换为float32及0到1范围。后续才按照ImageNet预训练约定执行逐通道标准化；图像插值与标签插值是两种不同需求。原图数组
        # 继续保留用于评估导出，不能将缩放后的输入当原图保存。
        x = np.asarray(Image.fromarray(rgb).resize((self.size,self.size),RESAMPLE.BILINEAR),dtype=np.float32)/255
        # 对RGB每个通道分别减均值并除标准差，然后从HWC排列转为PyTorch卷积要求的CHW排列。copy保证底层NumPy内存布局可用，from_numpy构建张量。Dat
        # aLoader随后在最前方增加batch维，形成B×3×H×W。
        x = torch.from_numpy(((x-MEAN)/STD).transpose(2,0,1).copy())
        # 训练时才把GT变换到网络输入网格，以便四个logits监督头直接计算结构损失。PraNet作者原始代码使用双线性缩放训练标签形成连续软监督，当前保留这一行为；它并不表示评
        # 估时允许对离散GT进行双线性插值。验证和测试必须保留真实掩膜尺寸与二值编码。
        if self.split == "train":
            # 原作者使用双线性缩放二值目标形成软监督；仅训练如此，评价保留原始二值真值。
            y = np.asarray(Image.fromarray(mask*255).resize((self.size,self.size),RESAMPLE.BILINEAR),dtype=np.float32)/255
            return x, torch.from_numpy(y[None].copy())
        return x, mask, rgb, key

    def manifest(self):
        return [{"id":k,"image":p.name,"mask":m.name,"image_sha256":sha(p),"mask_sha256":sha(m)} for k,p,m in self.items]


# 正式入口在启动模型计算前扫描三个已准备好的划分并建立内容指纹。跨划分同stem及完全相同图像字节会被拒绝，全部样本进行真实解码检查。它无法证明相邻内镜视频帧或患者级不存在
# 泄漏，若有视频或患者元数据还需按组审计。
def preflight(root,size):
    """生成所有划分内容指纹；拒绝同名或完全相同图像跨 split。不能替代患者/视频级审计。"""
    manifests, seen_ids, seen_hash = {}, {}, {}
    for split in ("train","val","test"):
        with load_event("dataset_index", root/split, detail="image/mask pairing"):
            ds = Polyp(root,split,size)
        with load_event("dataset_manifest", root/split, detail=f"samples={len(ds)}; SHA256"):
            rows = ds.manifest()
        # 提前解码所有样本，检查真实尺寸、标签范围及损坏文件；不执行测试模型推理。
        for i, (key, ip, mp) in enumerate(ds.items):
            # 主进程预检已实际解码、缩放并校验标签；后续 worker/epoch 不再重复打印成功。
            with load_event("dataset_sample", ip, detail=f"split={split} id={key} mask={mp.resolve()}"):
                ds[i]
        for row in rows:
            k,h = row["id"],row["image_sha256"]
            if k in seen_ids and seen_ids[k] != split:
                raise ValueError(f"Split ID leakage: {k}")
            if h in seen_hash and seen_hash[h] != split:
                raise ValueError(f"Exact image leakage: {k}")
            seen_ids[k],seen_hash[h] = split,split
        manifests[split] = rows
        emit_load(f"[LOAD_SUCCESS] role=dataset_split path={root/split} samples={len(rows)} images_and_masks_verified=True")
    return manifests


# 原作者的结构损失由加权BCE和加权IoU构成。输入pred是未经激活的单通道logits，mask是对应尺寸的二值或训练插值软目标。局部平均与真值差异形成空间权重，使边界
# 附近误差获得更大权重。该损失四个预测头等权使用，不能把sigmoid概率再次传给BCEWithLogits。
def structure_loss(pred,mask):
    """作者 Weighted BCE + Weighted IoU：BCE 必须保留逐像素值才能施加边界权重。"""
    # 对目标掩膜以31×31窗口进行局部平均，计算与原始目标的绝对差，并以1为基础权重加上5倍差值。靠近前景和背景交界的区域通常具有更强差异，因而获得较高权重；该机制没有引入新
    # 网络参数，也不需要额外人工边界标签。
    w = 1 + 5*(F.avg_pool2d(mask,31,stride=1,padding=15)-mask).abs()
    # 先以reduction=none取得每一个位置独立的BCE误差，再乘空间权重并按H、W求和，除以对应权重和进行归一化。若提前将BCE化成单标量，就无法实现原公式的逐像素加
    # 权。这个修正是恢复原意，不是新损失创新。
    bce = (w*F.binary_cross_entropy_with_logits(pred,mask,reduction="none")).sum((2,3))/w.sum((2,3))
    # 为可微交并计算将logits转换为连续概率。注意这是Weighted IoU分支使用的概率，不是重新输入BCEWithLogits的张量，也不是正式测试阶段逐图min-m
    # ax后的概率。直接使用argmax或二值阈值会切断有意义的梯度。
    p = pred.sigmoid()
    # 计算每个样本与通道的加权软交集，对空间维求和。预测概率与目标值相乘表示重合贡献，权重强调边界区域。这个连续量可用于梯度优化，不等价于测试时基于硬掩膜统计的整数TP。
    inter = (p*mask*w).sum((2,3))
    # 计算加权预测概率和目标的总和；真正的并集还需减去已经重复计入的交集。后续加一平滑项可降低分母接近零时的数值风险。这一损失使用空间加权，而正式评价IoU以二值掩膜及固定统计
    # 规则计算。
    union = ((p+mask)*w).sum((2,3))
    return (bce+1-(inter+1)/(union-inter+1)).mean()


# 检查模型是否返回恰好四个与输入空间一致的单通道输出，并核对数值有限性。这里的检查有助于捕获输出头错位、错误分辨率以及NaN或Inf，但不能单独证明模型结构忠实于论文或所有
# 参数获得梯度；后续训练还需实际反向验证。
def check_heads(outputs,x):
    expected = (x.shape[0],1,*x.shape[-2:])
    if len(outputs)!=4 or any(tuple(y.shape)!=expected or not torch.isfinite(y).all() for y in outputs):
        raise RuntimeError(f"Invalid four-head outputs, expected {expected}")


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


# 在原始图像空间计算统一二分类指标。输入pred和gt是二值掩膜，prob为用于当前预测的归一化连续分数。TP、TN、FP、FN由逐像素逻辑运算得到；重叠指标、查准率、查全
# 率及表面距离采用EMCAD参考约定。不可定义的单边空表面距离记录NaN，汇总时报告有效样本数，不能静默视作完美分割。
def metrics(pred,gt,prob,compute_surface=True):
    """与 EMCAD binary_metrics 的重叠、空掩膜及 MedPy 表面距离规则对应。"""
    p,g = pred.astype(bool),gt.astype(bool)
    # 根据预测与真值的布尔交集分别统计正确前景和正确背景像素数。转为整数后便于CSV和JSON记录。这里不能使用归一化概率直接作为布尔值，否则非零概率可能被当作前景；必须先应用
    # 预先固定的预测阈值。
    tp,tn = int((p&g).sum()),int((~p&~g).sum())
    # 统计假阳性与假阴性：预测前景但真值背景为FP，预测背景但真值前景为FN。两类错误对Dice分母都有影响，但实际形态位置和边界距离可能不同。保存对应错误图可辅助论文定性分析
    # ，不能在正式测试时用GT反向修补预测。
    fp,fn = int((p&~g).sum()),int((~p&g).sum())
    d,u = 2*tp+fp+fn,tp+fp+fn
    hd,assd = float("nan"),float("nan")
    # 只有预测与真值均含前景时，两者表面距离才具有通常的定义。此时使用MedPy的HD95和ASSD实现，默认原图像素单位，不虚构毫米间距。两空与单空应分别处理并记录，否则均值
    # 会被不合理的零值或无穷值污染。
    if compute_surface and p.any() and g.any():
        hd,assd = float(surface.hd95(p,g)),float(surface.assd(p,g))
    elif compute_surface and not p.any() and not g.any():
        hd=assd=0.
    return dict(dice=2*tp/d if d else 1.,iou=tp/u if u else 1.,
        precision=tp/(tp+fp) if tp+fp else float(not g.any()),
        sensitivity=tp/(tp+fn) if tp+fn else float(not p.any()),
        specificity=tn/(tn+fp) if tn+fp else 1.,
        accuracy=(tp+tn)/p.size,mae=float(np.abs(prob-gt).mean()),
        hd95=hd,assd=assd,surface_distance_defined=int(math.isfinite(hd)),tp=tp,tn=tn,fp=fp,fn=fn)


def png(path,arr):
    Image.fromarray(arr.astype(np.uint8)).save(path)


# 保存真实预测的原始图像、GT、Prediction及可视化衍生图。掩膜使用无损PNG，前景255背景0；叠加图仅改变展示颜色和透明度，误差图根据实际FP与FN生成。可选的
# 浮点NPY保存当前后处理概率，便于后续可视化。任何展示输出都不得改变用于指标的真实预测。
def export(folder,rgb,gt,pred,prob,save_prob):
    """保存真实参与评价的掩膜；叠加图仅用于展示，不参与评价。"""
    # 创建本次样本或实验独立目录，明确禁止复用已有同名目录。这样重复运行不会无提示覆盖旧预测和日志；如果出现相同ID，应检查数据索引及Run ID，而不是设置exist_ok=
    # True掩盖冲突。公共数据和预训练目录不用于保存新训练产物。
    folder.mkdir(parents=True,exist_ok=False)
    png(folder/"image.png",rgb)
    for name,mask,color in (("gt",gt,[0,255,0]),("prediction",pred,[255,0,0])):
        png(folder/(name+".png"),mask*255)
        overlay=rgb.copy()
        selected=mask.astype(bool)
        overlay[selected]=(.6*rgb[selected]+.4*np.array(color)).astype(np.uint8)
        png(folder/(name+"_overlay.png"),overlay)
    fp=(pred==1)&(gt==0)
    fn=(pred==0)&(gt==1)
    error=np.zeros_like(rgb)
    error[fp]=[255,0,0]
    error[fn]=[0,0,255]
    png(folder/"fp.png",fp*255)
    png(folder/"fn.png",fn*255)
    png(folder/"error.png",error)
    if save_prob:
        np.save(folder/"probability.npy",prob.astype(np.float32),allow_pickle=False)


def write_rows(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# 装饰整个评估函数，关闭自动微分记录并避免不必要的梯度计算资源。它与model.eval不同：eval控制BN和Dropout等模块运行方式，inference_mode控
# 制张量与梯度记录。两者都需要，以避免测试时更新训练统计或额外保留计算图。
@torch.inference_mode()
# 依次读取验证或测试样本，使用与训练对应的模型及预处理进行预测，恢复到原始图像尺寸并计算逐样本指标。验证可以受smoke限制，正式评估应覆盖固定划分的完整样本。这里的输出文
# 件与行级指标使用同一个ID，避免单纯依赖目录排序导致定性图错配。
def evaluate(model,ds,device,limit=0,folder=None,save_prob=False,compute_surface=True):
    # 将模型切换为评估模式，冻结BN运行统计并关闭训练态随机行为。仅关闭梯度不能替代该操作；若未调用eval，模型仍可能根据验证或测试样本改变BN缓冲区，导致指标不可复现及数据
    # 泄漏。
    model.eval()
    rows=[]
    for i in range(len(ds) if not limit else min(limit,len(ds))):
        x,gt,rgb,key=ds[i]
        x=x[None].to(device)
        sync(device)
        start=time.perf_counter()
        # 执行网络真实前向，返回PPD及三个RA分支的四张logits。调用后需核对四头形状和有限数值；最终预测只取作者明确的RA2，即第四个返回值。其他三头在训练阶段参与深度监督
        # ，不应该在测试时被随意平均为新的结果。
        outputs=model(x)
        sync(device)
        elapsed=time.perf_counter()-start
        check_heads(outputs,x)
        # 原始代码最后一个头是 RA2；先恢复原尺寸 logits，再 sigmoid 和逐图 min-max。
        # 把最终RA2输出的logits双线性恢复至GT对应原图网格。由于原图和标注已在加载阶段检查尺寸一致，这一操作仅恢复空间，不使用GT内容影响预测。原作者先插值再sigmoi
        # d，顺序不同可能带来数值差异，因此保留其推理机制。
        logits=F.interpolate(outputs[3],size=gt.shape,mode="bilinear",align_corners=False)
        prob=logits.sigmoid()[0,0].cpu().numpy()
        # 依据原作者测试代码及EMCAD参考，在每张图内执行min-max归一化。它与直接对sigmoid概率应用0.5阈值不同，并可能在原始概率动态范围很窄时放大差异。必须在实验
        # 前明确这一后处理，不能在测试后改变阈值或选择更有利的归一化方式。
        prob=(prob-prob.min())/(prob.max()-prob.min()+1e-8)
        # 使用预先固定的0.5阈值生成正式二值预测掩膜。这个掩膜同时进入指标计算及可视化保存，避免论文展示图经过未报告的后处理。不得根据测试GT调整阈值，或对FP/FN区域进行人工
        # 形态学修补。
        pred=(prob>=.5).astype(np.uint8)
        row={"id":key,**metrics(pred,gt,prob,compute_surface=compute_surface),"forward_seconds":elapsed}
        if ds.split=="val":
            target=np.asarray(Image.fromarray(gt*255).resize((ds.size,ds.size),RESAMPLE.BILINEAR),dtype=np.float32)/255
            target=torch.from_numpy(target[None,None].copy()).to(device)
            row["val_loss"]=float(sum(structure_loss(z,target) for z in outputs).item())
        rows.append(row)
        if folder is not None:
            export(folder/"predictions"/key,rgb,gt,pred,prob,save_prob)
    stats={}
    for k in rows[0]:
        if k=="id":
            continue
        values=np.array([row[k] for row in rows],dtype=float)
        good=values[np.isfinite(values)]
        stats[k]={"mean":float(good.mean()) if len(good) else None,
                  "std":float(good.std()) if len(good) else None,"defined":int(len(good))}
    return rows,stats


def state_fingerprint(model):
    """逐项哈希完整 state_dict（含 BN 运行统计），检查评估前后模型状态完全相同。"""
    digest=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        value=tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def evaluate_readonly(model,ds,device,**kwargs):
    """只读完整评估：无优化器接口、无 backward；核验参数及缓冲区，恢复训练随机数状态。"""
    before=state_fingerprint(model)
    python_rng=random.getstate()
    numpy_rng=np.random.get_state()
    cuda_devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
            model.eval()
            result=evaluate(model,ds,device,**kwargs)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    if before!=state_fingerprint(model):
        raise RuntimeError("Evaluation mutated model parameters or buffers; refusing checkpoint")
    return result


# 保存完整训练状态而不只是一个网络权重张量字典。checkpoint包括模型参数与缓冲区、Adam优化器状态、epoch、实验配置、最佳验证记录及部分随机状态，便于核对训练来源
# 。当前尚未实现完整精确续训入口，因此不能仅凭这些字段就声称任意断点恢复完全一致。
def save_ckpt(path,model,optimizer,epoch,config,best_validation):
    """在独立实验目录内原子保存完整权重及恢复信息。"""
    tmp=path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
        config=config,best_validation=best_validation,torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),tmp)
    tmp.replace(path)


# 集中定义Python命令行参数，让Shell设置真正传入训练或测试逻辑。默认数据、权重和输出路径由公共管理模块提供；显式参数可覆盖默认配置。重要参数应同时写入配置和日志。
# 模型选择与数据协议不能通过一个未记录的环境变量隐式改变。
def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["train","smoke","val","test"])
    p.add_argument("--dataset",default="ColonDB")
    p.add_argument("--data-root",type=Path,default=Path(os.environ.get("DATA_ROOT") or DATA_ROOT))
    p.add_argument("--pretrained",type=Path,default=Path(os.environ.get("PRETRAINED_WEIGHT") or WEIGHT))
    p.add_argument("--output-root",type=Path,default=PROJECT/"model_pth")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--img-size",type=int,default=352)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=2222)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--device",default="cuda")
    p.add_argument("--save-probability",action="store_true")
    p.add_argument("--profile",action="store_true")
    return p.parse_args()


# 主入口先解析参数并检查设备、数据集名及训练超参数，再根据模式进入训练、验证或测试流程。训练依赖真实公共数据和本地预训练文件；评价恢复完整checkpoint并严格核对数据
# 清单。通过唯一Run ID及独立目录保证各次实验不互相覆盖。
def main():
    a=options()
    if a.dataset.casefold() in ("synapse","acdc"):
        raise ValueError("PraNet V1 supports binary polyp segmentation only, not Synapse/ACDC")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.dataset):
        raise ValueError("Invalid dataset directory name")
    if a.img_size<64 or a.img_size%32 or min(a.batch_size,a.epochs)<1 or a.lr<=0 or a.workers<0:
        raise ValueError("Invalid training configuration")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required but not available")
    root=a.data_root.resolve()/a.dataset
    # Shell 后台启动器与 Python 共享唯一 Run ID；直接调用 Python 时仍生成独立 ID。
    runid=os.environ.get("PRANET_RUN_ID") or time.strftime("%Y%m%d%H%M%S")+"_"+uuid.uuid4().hex[:8]
    if not re.fullmatch(r"[0-9]{14}_[0-9a-f]{8,32}",runid):
        raise ValueError("Invalid PRANET_RUN_ID")
    launch_log=os.environ.get("PRANET_LAUNCH_LOG")
    # 在耗时的数据预检和权重加载之前打印实际命令参数，失败的启动也能在 nohup 日志中追溯。
    print("[START] "+json.dumps({"run_id":runid,"arguments":vars(a)},ensure_ascii=False,default=str),flush=True)
    if a.mode in ("val","test"):
        if a.checkpoint is None or not a.checkpoint.is_file():
            emit_load(f"[LOAD_FAILED] role=segmentation_checkpoint path={a.checkpoint} error=FileNotFoundError", error=True)
            raise FileNotFoundError("Provide an existing --checkpoint")
        folder=a.checkpoint.resolve().parent/"test_results"/(a.mode+"_"+runid)
        # 后台启动器已原子创建本次测试目录并打开 test.log；严禁复用其他历史目录。
        if launch_log:
            if Path(launch_log).resolve() != (folder/"test.log").resolve() or not folder.is_dir() or not Path(launch_log).is_file():
                raise RuntimeError("Background launcher log/run directory mismatch")
            logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",handlers=[logging.StreamHandler()])
        else:
            # 创建本次样本或实验独立目录，明确禁止复用已有同名目录。这样重复运行不会无提示覆盖旧预测和日志；如果出现相同ID，应检查数据索引及Run ID，而不是设置exist_ok=
            # True掩盖冲突。公共数据和预训练目录不用于保存新训练产物。
            folder.mkdir(parents=True,exist_ok=False)
            logging.basicConfig(filename=folder/"test.log",level=logging.INFO,format="%(asctime)s %(message)s")
        eval_config={"run_id":runid,"split":a.mode,"dataset":a.dataset,
                     "checkpoint":str(a.checkpoint.resolve()),"data_root":str(root),
                     "save_probability":a.save_probability,"runtime":runtime_metadata(device)}
        json_write(folder/"evaluation_config.json",eval_config)
        log_config("EVALUATION_START",eval_config)
        with load_event("checkpoint_deserialize", a.checkpoint, detail="map_location=cpu"):
            ck=torch.load(a.checkpoint,map_location="cpu")
        config=ck["config"]
        if config["dataset"]!=a.dataset:
            raise ValueError("Dataset differs from checkpoint; this entry supports internal split only")
        if config["mode"]=="smoke" and a.mode=="test":
            raise ValueError("SMOKE checkpoint cannot be used for formal test")
        size=config["img_size"]
        # 区分权重生成配置与本次评估配置；config.json 保持训练配置格式，兼容既有工具。
        eval_config.update(img_size=size,checkpoint_epoch=ck["epoch"],
                           training_run_id=config.get("run_id"),training_seed=config.get("seed"),
                           best_validation=ck.get("best_validation"),
                           checkpoint_sha256=sha(a.checkpoint))
        json_write(folder/"evaluation_config.json",eval_config)
        json_write(folder/"config.json",config)
        log_config("CHECKPOINT_TRAINING_CONFIG",config)
        log_config("EVALUATION_EFFECTIVE_CONFIG",eval_config)
        actual=preflight(root,size)
        if actual!=config["manifest"]:
            raise ValueError("Current data manifest differs from training checkpoint")
        if a.mode=="test":
            # 正式测试只接受独立验证集选定的 best.pth；不依据测试结果筛选权重。
            best_path=a.checkpoint.resolve().parent/"best_validation.json"
            with load_event("best_validation_metadata", best_path, detail="checkpoint identity checked"):
                best=json.loads(best_path.read_text(encoding="utf-8"))
                if a.checkpoint.name!="best.pth" or ck["epoch"]!=best["epoch"] or ck.get("best_validation")!=best:
                    raise ValueError("Formal test requires the validation-selected best.pth and matching best_validation.json")
        logging.info("[LOAD_SKIP] role=encoder_pretrained reason=full segmentation checkpoint restores model")
        model=PraNet(pretrained=False)
        # 将完整分割checkpoint载入同结构PraNet，要求所有参数键、缓冲区及形状正确匹配。此时编码器和解码器均已在训练中保存，不能再读取ImageNet文件覆盖其中部分
        # 参数。严格加载可捕获模型变体或版本错误，但还需要在相同输入与eval状态下比较预测一致性。
        with load_event("segmentation_checkpoint", a.checkpoint, detail=f"strict=True epoch={ck['epoch']}"):
            model.load_state_dict(ck["model"],strict=True)
        model.to(device)
        logging.info("checkpoint=%s epoch=%s; dataset manifest verified",a.checkpoint,ck["epoch"])
        ds=Polyp(root,a.mode,size)
        rows,stats=evaluate_readonly(model,ds,device,folder=folder,save_prob=a.save_probability)
        write_rows(folder/"metrics.csv",rows)
        json_write(folder/"summary.json",stats)
        logging.info("summary=%s",stats)
        print(folder,stats)
        return
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    if not a.pretrained.is_file():
        emit_load(f"[LOAD_FAILED] role=encoder_pretrained path={a.pretrained.resolve()} error=FileNotFoundError", error=True)
        raise FileNotFoundError(a.pretrained)
    config=vars(a).copy()
    config.update(run_id=runid,launcher_log=launch_log,
        runtime=runtime_metadata(device),
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,scales=SCALES,
        threshold=.5,postprocess="sigmoid then per-image minmax",selection="strictly improved validation Dice; earlier epoch tie",
        test_inference_during_training=False,
        model="PraNet V1",encoder="Res2Net50-v1b-26w-4s",prediction_heads=4,
        loss="sum of four equally weighted structure losses (weighted BCE + weighted IoU)",
        gradient_clip_value=.5,normalization_mean=MEAN.tolist(),normalization_std=STD.tolist(),
        actual_scale_sizes=[int(round(a.img_size*rate/32)*32) for rate in SCALES],
        effective_epochs=1 if a.mode=="smoke" else a.epochs,
        effective_batch_limit=2 if a.mode=="smoke" else None,
        data_preflight_completed=False)
    for k,v in list(config.items()):
        if isinstance(v,Path):
            config[k]=str(v.resolve())
    # 根据真实配置和唯一Run ID生成EMCAD风格的超参数层级。数据集、编码器、输入尺寸、batch、epochs、lr、seed逐级拼接；SMOKE_TEST与正式Pol
    # yp分开。目录构造函数本身不创建权重，后续使用独占创建来避免覆盖历史运行。
    folder=experiment_path(a.output_root,"SMOKE_TEST" if a.mode=="smoke" else "Polyp",
                           a.dataset,"res2net50",a.img_size,a.batch_size,a.epochs,a.lr,a.seed,runid)
    # 创建本次样本或实验独立目录，明确禁止复用已有同名目录。这样重复运行不会无提示覆盖旧预测和日志；如果出现相同ID，应检查数据索引及Run ID，而不是设置exist_ok=
    # True掩盖冲突。公共数据和预训练目录不用于保存新训练产物。
    folder.mkdir(parents=True,exist_ok=False)
    (PROJECT/"logs").mkdir(exist_ok=True)
    # nohup 已重定向标准输出及错误；只用 StreamHandler，避免同一日志重复写入。
    handlers=[logging.StreamHandler()]
    if not launch_log:
        handlers.insert(0,logging.FileHandler(PROJECT/"logs"/("train_"+a.dataset+"_"+a.mode+"_"+runid+".log")))
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",handlers=handlers)
    json_write(folder/"config.json",config)
    log_config("TRAIN_START",config)
    logging.info("output=%s; starting data and pretrained weight preflight",folder)
    manifests=preflight(root,a.img_size)
    with load_event("pretrained_file_sha256", a.pretrained, detail="file hash only; not model loading"):
        weight_digest=sha(a.pretrained)
    config.update(manifest=manifests,weight_sha256=weight_digest,data_preflight_completed=True)
    json_write(folder/"config.json",config)
    logging.info("preflight completed; train/val/test counts=%s pretrained_sha256=%s",
                 {k:len(v) for k,v in manifests.items()},config["weight_sha256"])
    model=PraNet(pretrained=True,pretrained_path=a.pretrained).to(device)
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    complexity={"registered_params":total,"trainable_params":trainable,"frozen_params":total-trainable}
    json_write(folder/"complexity.json",complexity)
    config["complexity"]=complexity
    logging.info("model complexity=%s",complexity)
    if a.profile:
        from contextlib import redirect_stdout
        # 将模型切换为评估模式，冻结BN运行统计并关闭训练态随机行为。仅关闭梯度不能替代该操作；若未调用eval，模型仍可能根据验证或测试样本改变BN缓冲区，导致指标不可复现及数据
        # 泄漏。
        model.eval()
        # 调用作者原有 CalParams；仅统计模型前向，不把 MACs 擅自乘二。
        with (folder/"author_complexity.txt").open("w",encoding="utf-8") as stream, redirect_stdout(stream), torch.no_grad():
            CalParams(model,torch.randn(1,3,a.img_size,a.img_size,device=device))
    # 使用原作者Adam优化器和预设学习率。默认训练不增加AdamW、额外权重衰减或不明训练技巧。优化器接收模型注册参数，但只有实际获得梯度的参数会被更新，例如未进入分割for
    # ward的分类头通常不产生梯度。
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr)
    train=DataLoader(Polyp(root,"train",a.img_size),batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=device.type=="cuda")
    val=Polyp(root,"val",a.img_size)
    config["optimizer"]={"class":type(optimizer).__name__,"defaults":optimizer.defaults,
                         "param_groups":[{k:v for k,v in group.items() if k!="params"} for group in optimizer.param_groups]}
    config["loader"]={"train_batches_per_epoch":len(train),"train_samples":len(train.dataset),
                      "val_samples":len(val),"shuffle_train":True,"drop_last":train.drop_last,
                      "pin_memory":train.pin_memory,"workers":train.num_workers}
    json_write(folder/"config.json",config)
    log_config("TRAIN_EFFECTIVE_CONFIG",config)
    best_dice=float("-inf")
    best_validation=None
    history=[]
    # 训练阶段只对 train/val 进行模型计算；test 仅在单独测试入口推理。
    for epoch in range(1,(1 if a.mode=="smoke" else a.epochs)+1):
        model.train()
        start=time.perf_counter()
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        loss_sum=0.
        train_dice=[]
        steps=0
        for batch,(images,targets) in enumerate(train,1):
            images,targets=images.to(device),targets.to(device)
            # 每个DataLoader批次分别经过0.75、1、1.25三个训练尺度，并各自进行一次完整的优化器更新。默认352边长按32倍数取整后为256、352、448。不能将该循
            # 环误解为多尺度预测融合或梯度累积；实际计算预算和显存峰值都需要考虑最大尺度。
            for rate in SCALES:
                size=int(round(a.img_size*rate/32)*32)
                x,y=images,targets
                if size!=a.img_size:
                    x=F.interpolate(x,size=(size,size),mode="bilinear",align_corners=True)
                    y=F.interpolate(y,size=(size,size),mode="bilinear",align_corners=True)
                # 清除上一次优化器更新遗留的梯度，避免无意跨batch或跨尺度累积。set_to_none使无梯度状态更易识别，也可能减少清零操作。此处在每个尺度单独调用，忠实反映作者每个
                # 尺度更新一次参数的训练机制。
                optimizer.zero_grad(set_to_none=True)
                # 首次更新核对关键预测头真实参与梯度计算且参数确实变化。
                key_params=[model.agg1.conv5.weight,model.ra4_conv5.conv.weight,model.ra3_conv4.conv.weight,model.ra2_conv4.conv.weight]
                before=[p.detach().clone() for p in key_params] if epoch==1 and steps==0 else None
                out=model(x)
                check_heads(out,x)
                # 对四张预测logits分别计算结构损失。每个输出头都接收对应真值的直接监督，不是先融合四头再计算一次损失。应保留原作者等权求和，分析日志时各头损失和总损失不能与只有单头的
                # 模型直接等量比较。
                losses=[structure_loss(z,y) for z in out]
                loss=sum(losses)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                # 依据总损失沿当前计算图执行反向传播，为实际参与计算的模型参数生成梯度。若某个关键预测头没有梯度，应检查detach、分支调用及损失监督。完整梯度检查还需注意分类骨干中未被
                # 分割forward使用的参数不一定有梯度，不能将所有None都视为同一类错误。
                loss.backward()
                # 作者采用逐元素裁剪；不是梯度范数裁剪。
                for p in model.parameters():
                    if p.grad is not None:
                        if not torch.isfinite(p.grad).all():
                            raise FloatingPointError("Non-finite gradient")
                        # 按作者定义执行逐元素梯度裁剪，将每个梯度值限制到正负0.5，而非对全模型梯度范数进行归一化。两种裁剪方法会产生不同参数更新，不能因为名字相似就替换。裁剪发生在反向之后、o
                        # ptimizer.step之前。
                        p.grad.clamp_(-.5,.5)
                if before is not None and any(p.grad is None for p in key_params):
                    raise RuntimeError("A supervised prediction head received no gradient")
                # Adam根据当前尺度计算得到的梯度和内部一阶、二阶状态更新参数。仅前向与反向成功不能证明参数真正变化，因此首次更新前后会比较关键预测头权重，并记录检查结果。该过程每个尺度
                # 独立执行。
                optimizer.step()
                if before is not None:
                    if not any(not torch.equal(old,p.detach()) for old,p in zip(before,key_params)):
                        raise RuntimeError("No supervised head parameter changed after optimizer step")
                    logging.info("First optimizer update: four heads received gradients; at least one changed")
                if rate==1.0:
                    with torch.no_grad():
                        pred=(out[3].sigmoid()>=.5)
                        truth=(y>=.5)
                        tp=(pred & truth).flatten(1).sum(1)
                        denom=pred.flatten(1).sum(1)+truth.flatten(1).sum(1)
                        train_dice.extend(torch.where(denom>0,2*tp/denom.clamp_min(1),torch.ones_like(denom,dtype=torch.float)).cpu().tolist())
                loss_sum+=loss.item()
                steps+=1
                logging.info("epoch=%d batch=%d scale=%s loss=%f heads=%s lr=%g",epoch,batch,rate,loss.item(),[v.item() for v in losses],optimizer.param_groups[0]["lr"])
            if a.mode=="smoke" and batch>=2:
                break
        sync(device)
        train_seconds=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
        # 先执行每轮验证，仅计算重叠指标，不进行昂贵的表面距离计算；验证不更新权重。
        val_start=time.perf_counter()
        rows,stats=evaluate_readonly(model,val,device,limit=1 if a.mode=="smoke" else 0,compute_surface=False)
        val_seconds=time.perf_counter()-val_start
        dice=stats["dice"]["mean"]
        if dice is None or not math.isfinite(dice):
            raise ValueError("Non-finite validation Dice")
        record={"epoch":epoch,"train_loss":loss_sum/steps,"train_dice_raw_sigmoid":float(np.mean(train_dice)),
                "val_loss":stats["val_loss"]["mean"],"val_dice":dice,"val_iou":stats["iou"]["mean"],
                "val_hd95":None,"val_seconds":val_seconds,"train_seconds":train_seconds,"peak_allocated_bytes":peak,
                "is_new_best":int(dice>best_dice)}
        write_rows(folder/f"val_epoch_{epoch:03}.csv",rows)
        # 与 EMCAD Polyp 一致：只有验证 Dice 严格刷新历史最优才保存 best.pth；同分保留较早轮次。
        if dice>best_dice:
            best_dice=dice
            best_validation={"epoch":epoch,"val_dice":dice,"val_iou":stats["iou"]["mean"],"file":"best.pth"}
            save_ckpt(folder/"best.pth",model,optimizer,epoch,config,best_validation)
            json_write(folder/"best_validation.json",best_validation)
            logging.info("BEST_VALIDATION epoch=%d val_dice=%.8f file=best.pth",epoch,dice)
        history.append(record)
        write_rows(folder/"history.csv",history)
        save_ckpt(folder/"latest.pth",model,optimizer,epoch,config,best_validation)
        logging.info("epoch summary=%s best_validation=%s",record,best_validation)
    if a.mode=="smoke":
        # 同一真实验证图像，严格重建并比较重载前后输出。
        # 将模型切换为评估模式，冻结BN运行统计并关闭训练态随机行为。仅关闭梯度不能替代该操作；若未调用eval，模型仍可能根据验证或测试样本改变BN缓冲区，导致指标不可复现及数据
        # 泄漏。
        model.eval()
        x=val[0][0][None].to(device)
        with torch.inference_mode():
            before=model(x)[3].cpu()
            # 释放训练模型及 Adam 状态的 GPU 内存，再构建重载实例。
            del optimizer
            model.to("cpu")
            if device.type=="cuda":
                torch.cuda.empty_cache()
            with load_event("smoke_checkpoint_deserialize", folder/"latest.pth"):
                loaded=torch.load(folder/"latest.pth",map_location="cpu")
            restored=PraNet(pretrained=False)
            with load_event("smoke_checkpoint_reload", folder/"latest.pth", detail="strict=True"):
                restored.load_state_dict(loaded["model"],strict=True)
            restored.to(device).eval()
            after=restored(x)[3].cpu()
            # 比较保存和严格重载前后相同输入、相同eval模式下的最终预测logits，在框架定义的合理数值容差内要求一致。若失败应定位网络结构、BN缓冲区、权重格式、随机行为或设备精
            # 度问题；不能忽略差异直接开始正式实验。
            torch.testing.assert_close(before,after)
        rows,stats=evaluate(restored,val,device,limit=1,folder=folder,save_prob=a.save_probability)
        write_rows(folder/"smoke_val_metrics.csv",rows)
        json_write(folder/"smoke_summary.json",stats)
        logging.info("SMOKE validation and strict reload completed; formal test not run")
    print("Run directory:",folder)


if __name__=="__main__":
    main()
