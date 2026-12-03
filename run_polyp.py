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

PROJECT = Path(__file__).resolve().parent
SHARED = PROJECT.joinpath("../../../..").resolve()
DATA_ROOT = SHARED / "data/polyp/target"
WEIGHT = SHARED / "pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SCALES = (0.75, 1.0, 1.25)
RESAMPLE = getattr(Image, "Resampling", Image)
MEAN = np.array([.485,.456,.406], dtype=np.float32)
STD = np.array([.229,.224,.225], dtype=np.float32)


def sha(path):
    """按块读取文件计算摘要，避免一次性把大型权重载入内存。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


class Polyp(Dataset):
    """读取 EMCAD 已有 split 目录；不重新划分，不更改公共数据。"""
    def __init__(self, root, split, size):
        self.size, self.split = size, split
        images, masks = index(root/split/"images"), index(root/split/"masks")
        if images.keys() != masks.keys():
            raise ValueError(f"Unpaired {split}: image-only={images.keys()-masks.keys()}, mask-only={masks.keys()-images.keys()}")
        self.items = [(k,images[k],masks[k]) for k in sorted(images)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self,i):
        key,ip,mp = self.items[i]
        with Image.open(ip) as im:
            rgb = np.asarray(im.convert("RGB")).copy()
        with Image.open(mp) as im:
            raw = np.asarray(im).copy()
        if raw.ndim == 3:
            if raw.shape[2] != 3 or not np.array_equal(raw[:,:,0],raw[:,:,1]) or not np.array_equal(raw[:,:,0],raw[:,:,2]):
                raise ValueError(f"Mask is not grayscale binary: {mp}")
            raw = raw[:,:,0]
        if raw.ndim != 2 or raw.shape != rgb.shape[:2]:
            raise ValueError(f"Image/mask shape mismatch: {ip} / {mp}")
        if not np.isin(raw,[0,1,255]).all():
            raise ValueError(f"Unexpected mask values: {mp}, {np.unique(raw)[:20]}")
        mask = (raw != 0).astype(np.uint8)
        x = np.asarray(Image.fromarray(rgb).resize((self.size,self.size),RESAMPLE.BILINEAR),dtype=np.float32)/255
        x = torch.from_numpy(((x-MEAN)/STD).transpose(2,0,1).copy())
        if self.split == "train":
            # 原作者使用双线性缩放二值目标形成软监督；仅训练如此，评价保留原始二值真值。
            y = np.asarray(Image.fromarray(mask*255).resize((self.size,self.size),RESAMPLE.BILINEAR),dtype=np.float32)/255
            return x, torch.from_numpy(y[None].copy())
        return x, mask, rgb, key

    def manifest(self):
        return [{"id":k,"image":p.name,"mask":m.name,"image_sha256":sha(p),"mask_sha256":sha(m)} for k,p,m in self.items]


def preflight(root,size):
    """生成所有划分内容指纹；拒绝同名或完全相同图像跨 split。不能替代患者/视频级审计。"""
    manifests, seen_ids, seen_hash = {}, {}, {}
    for split in ("train","val","test"):
        ds = Polyp(root,split,size)
        rows = ds.manifest()
        # 提前解码所有样本，检查真实尺寸、标签范围及损坏文件；不执行测试模型推理。
        for i in range(len(ds)):
            ds[i]
        for row in rows:
            k,h = row["id"],row["image_sha256"]
            if k in seen_ids and seen_ids[k] != split:
                raise ValueError(f"Split ID leakage: {k}")
            if h in seen_hash and seen_hash[h] != split:
                raise ValueError(f"Exact image leakage: {k}")
            seen_ids[k],seen_hash[h] = split,split
        manifests[split] = rows
    return manifests


def structure_loss(pred,mask):
    """作者 Weighted BCE + Weighted IoU：BCE 必须保留逐像素值才能施加边界权重。"""
    w = 1 + 5*(F.avg_pool2d(mask,31,stride=1,padding=15)-mask).abs()
    bce = (w*F.binary_cross_entropy_with_logits(pred,mask,reduction="none")).sum((2,3))/w.sum((2,3))
    p = pred.sigmoid()
    inter = (p*mask*w).sum((2,3))
    union = ((p+mask)*w).sum((2,3))
    return (bce+1-(inter+1)/(union-inter+1)).mean()


def check_heads(outputs,x):
    expected = (x.shape[0],1,*x.shape[-2:])
    if len(outputs)!=4 or any(tuple(y.shape)!=expected or not torch.isfinite(y).all() for y in outputs):
        raise RuntimeError(f"Invalid four-head outputs, expected {expected}")


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def metrics(pred,gt,prob):
    """与 EMCAD binary_metrics 的重叠、空掩膜及 MedPy 表面距离规则对应。"""
    p,g = pred.astype(bool),gt.astype(bool)
    tp,tn = int((p&g).sum()),int((~p&~g).sum())
    fp,fn = int((p&~g).sum()),int((~p&g).sum())
    d,u = 2*tp+fp+fn,tp+fp+fn
    hd,assd = float("nan"),float("nan")
    if p.any() and g.any():
        hd,assd = float(surface.hd95(p,g)),float(surface.assd(p,g))
    elif not p.any() and not g.any():
        hd=assd=0.
    return dict(dice=2*tp/d if d else 1.,iou=tp/u if u else 1.,
        precision=tp/(tp+fp) if tp+fp else float(not g.any()),
        sensitivity=tp/(tp+fn) if tp+fn else float(not p.any()),
        specificity=tn/(tn+fp) if tn+fp else 1.,
        accuracy=(tp+tn)/p.size,mae=float(np.abs(prob-gt).mean()),
        hd95=hd,assd=assd,surface_distance_defined=int(math.isfinite(hd)),tp=tp,tn=tn,fp=fp,fn=fn)


def png(path,arr):
    Image.fromarray(arr.astype(np.uint8)).save(path)


def export(folder,rgb,gt,pred,prob,save_prob):
    """保存真实参与评价的掩膜；叠加图仅用于展示，不参与评价。"""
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


@torch.inference_mode()
def evaluate(model,ds,device,limit=0,folder=None,save_prob=False):
    model.eval()
    rows=[]
    for i in range(len(ds) if not limit else min(limit,len(ds))):
        x,gt,rgb,key=ds[i]
        x=x[None].to(device)
        sync(device)
        start=time.perf_counter()
        outputs=model(x)
        sync(device)
        elapsed=time.perf_counter()-start
        check_heads(outputs,x)
        # 原始代码最后一个头是 RA2；先恢复原尺寸 logits，再 sigmoid 和逐图 min-max。
        logits=F.interpolate(outputs[3],size=gt.shape,mode="bilinear",align_corners=False)
        prob=logits.sigmoid()[0,0].cpu().numpy()
        prob=(prob-prob.min())/(prob.max()-prob.min()+1e-8)
        pred=(prob>=.5).astype(np.uint8)
        row={"id":key,**metrics(pred,gt,prob),"forward_seconds":elapsed}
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


def save_ckpt(path,model,optimizer,epoch,config,ranking):
    """在独立实验目录内原子保存完整权重及恢复信息。"""
    tmp=path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
        config=config,ranking=ranking,torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),tmp)
    tmp.replace(path)


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["train","smoke","val","test"])
    p.add_argument("--dataset",default="ColonDB")
    p.add_argument("--data-root",type=Path,default=Path(os.environ.get("DATA_ROOT",str(DATA_ROOT))))
    p.add_argument("--pretrained",type=Path,default=Path(os.environ.get("PRETRAINED_WEIGHT",str(WEIGHT))))
    p.add_argument("--output-root",type=Path,default=PROJECT/"model_pth")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--img-size",type=int,default=352)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=2222)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--top-n",type=int,default=3)
    p.add_argument("--device",default="cuda")
    p.add_argument("--save-probability",action="store_true")
    p.add_argument("--profile",action="store_true")
    return p.parse_args()


def main():
    a=options()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.dataset):
        raise ValueError("Invalid dataset directory name")
    if a.img_size<64 or a.img_size%32 or min(a.batch_size,a.epochs,a.top_n)<1 or a.lr<=0 or a.workers<0:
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
    if a.mode in ("val","test"):
        if a.checkpoint is None or not a.checkpoint.is_file():
            raise FileNotFoundError("Provide an existing --checkpoint")
        ck=torch.load(a.checkpoint,map_location="cpu")
        config=ck["config"]
        if config["dataset"]!=a.dataset:
            raise ValueError("Dataset differs from checkpoint; this entry supports internal split only")
        if config["mode"]=="smoke" and a.mode=="test":
            raise ValueError("SMOKE checkpoint cannot be used for formal test")
        size=config["img_size"]
        actual=preflight(root,size)
        if actual!=config["manifest"]:
            raise ValueError("Current data manifest differs from training checkpoint")
        if a.mode=="test":
            ranking_path=a.checkpoint.resolve().parent/"topn.json"
            ranking=json.loads(ranking_path.read_text(encoding="utf-8"))
            if not ranking or a.checkpoint.name!=ranking[0]["file"] or ck["epoch"]!=ranking[0]["epoch"]:
                raise ValueError("Formal test requires validation-selected rank-1 checkpoint from topn.json")
        model=PraNet(pretrained=False)
        model.load_state_dict(ck["model"],strict=True)
        model.to(device)
        folder=a.checkpoint.resolve().parent/"test_results"/(a.mode+"_"+runid)
        # 后台启动器已原子创建本次测试目录并打开 test.log；严禁复用其他历史目录。
        if launch_log:
            if Path(launch_log).resolve() != (folder/"test.log").resolve() or not folder.is_dir() or not Path(launch_log).is_file():
                raise RuntimeError("Background launcher log/run directory mismatch")
            logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",handlers=[logging.StreamHandler()])
        else:
            folder.mkdir(parents=True,exist_ok=False)
            logging.basicConfig(filename=folder/"test.log",level=logging.INFO,format="%(asctime)s %(message)s")
        logging.info("checkpoint=%s epoch=%s config=%s",a.checkpoint,ck["epoch"],config)
        ds=Polyp(root,a.mode,size)
        rows,stats=evaluate(model,ds,device,folder=folder,save_prob=a.save_probability)
        write_rows(folder/"metrics.csv",rows)
        json_write(folder/"summary.json",stats)
        json_write(folder/"config.json",config)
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
    manifests=preflight(root,a.img_size)
    if not a.pretrained.is_file():
        raise FileNotFoundError(a.pretrained)
    config=vars(a).copy()
    config.update(run_id=runid,launcher_log=launch_log,manifest=manifests,weight_sha256=sha(a.pretrained),
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,scales=SCALES,
        threshold=.5,postprocess="sigmoid then per-image minmax",selection="val dice desc; earlier epoch tie")
    for k,v in list(config.items()):
        if isinstance(v,Path):
            config[k]=str(v.resolve())
    folder=a.output_root/("SMOKE_TEST" if a.mode=="smoke" else "Polyp")/("dataset_"+a.dataset)/"encoder_res2net50"/f"img_{a.img_size}"/f"batch_{a.batch_size}"/f"epochs_{a.epochs}"/f"lr_{a.lr}"/f"seed_{a.seed}"/runid
    folder.mkdir(parents=True,exist_ok=False)
    (PROJECT/"logs").mkdir(exist_ok=True)
    # nohup 已重定向标准输出及错误；只用 StreamHandler，避免同一日志重复写入。
    handlers=[logging.StreamHandler()]
    if not launch_log:
        handlers.insert(0,logging.FileHandler(PROJECT/"logs"/("train_"+a.dataset+"_"+a.mode+"_"+runid+".log")))
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",handlers=handlers)
    json_write(folder/"config.json",config)
    logging.info("output=%s; train/val/test counts=%s",folder,{k:len(v) for k,v in manifests.items()})
    model=PraNet(pretrained=True,pretrained_path=a.pretrained).to(device)
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    json_write(folder/"complexity.json",{"registered_params":total,"trainable_params":trainable,"frozen_params":total-trainable})
    if a.profile:
        from contextlib import redirect_stdout
        model.eval()
        # 调用作者原有 CalParams；仅统计模型前向，不把 MACs 擅自乘二。
        with (folder/"author_complexity.txt").open("w",encoding="utf-8") as stream, redirect_stdout(stream), torch.no_grad():
            CalParams(model,torch.randn(1,3,a.img_size,a.img_size,device=device))
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr)
    train=DataLoader(Polyp(root,"train",a.img_size),batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=device.type=="cuda")
    val=Polyp(root,"val",a.img_size)
    ranking=[]
    history=[]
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
            for rate in SCALES:
                size=int(round(a.img_size*rate/32)*32)
                x,y=images,targets
                if size!=a.img_size:
                    x=F.interpolate(x,size=(size,size),mode="bilinear",align_corners=True)
                    y=F.interpolate(y,size=(size,size),mode="bilinear",align_corners=True)
                optimizer.zero_grad(set_to_none=True)
                # 首次更新核对关键预测头真实参与梯度计算且参数确实变化。
                key_params=[model.agg1.conv5.weight,model.ra4_conv5.conv.weight,model.ra3_conv4.conv.weight,model.ra2_conv4.conv.weight]
                before=[p.detach().clone() for p in key_params] if epoch==1 and steps==0 else None
                out=model(x)
                check_heads(out,x)
                losses=[structure_loss(z,y) for z in out]
                loss=sum(losses)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                loss.backward()
                # 作者采用逐元素裁剪；不是梯度范数裁剪。
                for p in model.parameters():
                    if p.grad is not None:
                        if not torch.isfinite(p.grad).all():
                            raise FloatingPointError("Non-finite gradient")
                        p.grad.clamp_(-.5,.5)
                if before is not None and any(p.grad is None for p in key_params):
                    raise RuntimeError("A supervised prediction head received no gradient")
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
        val_start=time.perf_counter()
        rows,stats=evaluate(model,val,device,limit=1 if a.mode=="smoke" else 0)
        val_seconds=time.perf_counter()-val_start
        dice=stats["dice"]["mean"]
        record={"epoch":epoch,"train_loss":loss_sum/steps,"train_dice_raw_sigmoid":float(np.mean(train_dice)),"val_loss":stats["val_loss"]["mean"],"val_dice":dice,"val_iou":stats["iou"]["mean"],"val_hd95":stats["hd95"]["mean"],"val_seconds":val_seconds,"train_seconds":train_seconds,"peak_allocated_bytes":peak}
        history.append(record)
        write_rows(folder/"history.csv",history)
        write_rows(folder/f"val_epoch_{epoch:03}.csv",rows)
        filename=f"epoch_{epoch:03}.pth"
        new={"epoch":epoch,"dice":dice,"file":filename}
        next_rank=sorted(ranking+[new],key=lambda r:(-r["dice"],r["epoch"]))[:a.top_n]
        if new in next_rank:
            save_ckpt(folder/filename,model,optimizer,epoch,config,next_rank)
            # 只清理本次新建实验目录中失去候选资格的权重，不接触历史实验。
            for old in ranking:
                if old not in next_rank:
                    (folder/old["file"]).unlink()
        ranking=next_rank
        json_write(folder/"topn.json",ranking)
        save_ckpt(folder/"latest.pth",model,optimizer,epoch,config,ranking)
        logging.info("epoch summary=%s topn=%s",record,ranking)
    if a.mode=="smoke":
        # 同一真实验证图像，严格重建并比较重载前后输出。
        model.eval()
        x=val[0][0][None].to(device)
        with torch.inference_mode():
            before=model(x)[3].cpu()
            # 释放训练模型及 Adam 状态的 GPU 内存，再构建重载实例。
            del optimizer
            model.to("cpu")
            if device.type=="cuda":
                torch.cuda.empty_cache()
            loaded=torch.load(folder/"latest.pth",map_location="cpu")
            restored=PraNet(pretrained=False)
            restored.load_state_dict(loaded["model"],strict=True)
            restored.to(device).eval()
            after=restored(x)[3].cpu()
            torch.testing.assert_close(before,after)
        rows,stats=evaluate(restored,val,device,limit=1,folder=folder,save_prob=a.save_probability)
        write_rows(folder/"smoke_val_metrics.csv",rows)
        json_write(folder/"smoke_summary.json",stats)
        logging.info("SMOKE validation and strict reload completed; formal test not run")
    print("Run directory:",folder)


if __name__=="__main__":
    main()
