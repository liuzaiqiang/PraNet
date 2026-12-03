"""CPU 合成数据测试，不访问真实数据、不加载预训练；不能替代服务器真实冒烟。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from lib.PraNet_Res2Net import PraNet
from run_polyp import Polyp, preflight, structure_loss, check_heads, metrics, export, evaluate_readonly, state_fingerprint
from lib.project_paths import PROJECT_ROOT, SHARED_ROOT, DEFAULT_POLYP_ROOT, DEFAULT_RES2NET
from lib.experiment_paths import experiment_path


class TestPraNet(unittest.TestCase):
    def test_shared_paths_and_hyperparameter_hierarchy(self):
        self.assertEqual(SHARED_ROOT, PROJECT_ROOT.joinpath('..','..','..','..').resolve())
        self.assertEqual(DEFAULT_POLYP_ROOT, SHARED_ROOT/'data'/'polyp'/'target')
        self.assertEqual(DEFAULT_RES2NET.parent, SHARED_ROOT/'pretrained_pth'/'res2net')
        with tempfile.TemporaryDirectory() as td:
            path=experiment_path(td,'Polyp','ColonDB','res2net50',352,16,20,1e-4,2222,'20261204000000_abcdef12')
            self.assertEqual(path.relative_to(td).parts,('Polyp','dataset_ColonDB','encoder_res2net50','img_352','batch_16','epochs_20','lr_0.0001','seed_2222','20261204000000_abcdef12'))
            self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            experiment_path(SHARED_ROOT/'data','Polyp','ColonDB','res2net50',352,16,20,1e-4,2222,'example')

    def test_four_heads_and_update(self):
        torch.manual_seed(7)
        model=PraNet(pretrained=False)
        model.train()
        # 小输入仅用于快速合成测试；正式 352 和实际 batch 由服务器 smoke 验收。
        x=torch.randn(2,3,64,64)
        y=(torch.rand(2,1,64,64)>.7).float()
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        optimizer.zero_grad()
        outputs=model(x)
        check_heads(outputs,x)
        params=[model.agg1.conv5.weight,model.ra4_conv5.conv.weight,model.ra3_conv4.conv.weight,model.ra2_conv4.conv.weight]
        before=[p.detach().clone() for p in params]
        loss=sum(structure_loss(z,y) for z in outputs)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
        optimizer.step()
        self.assertTrue(any(not torch.equal(old,p.detach()) for old,p in zip(before,params)))
        model.eval()
        with torch.inference_mode():
            expected=model(x)[3]
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/"synthetic.pth"
                torch.save(model.state_dict(),path)
                restored=PraNet(pretrained=False)
                restored.load_state_dict(torch.load(path,map_location="cpu"),strict=True)
                restored.eval()
                torch.testing.assert_close(restored(x)[3],expected)

    def test_readonly_full_test_no_parameter_or_bn_change(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv=torch.nn.Conv2d(3,1,1)
                self.bn=torch.nn.BatchNorm2d(1)
            def forward(self,x):
                assert not torch.is_grad_enabled()
                assert not self.training
                z=self.bn(self.conv(x))
                return z,z,z,z

        class TinyTest:
            split="test"
            size=8
            def __len__(self):
                return 3
            def __getitem__(self,i):
                x=torch.zeros(3,8,8)
                x[:,2:6,2:6]=i+1
                gt=np.zeros((8,8),dtype=np.uint8)
                gt[2:6,2:6]=1
                return x,gt,np.zeros((8,8,3),dtype=np.uint8),str(i)
        model=TinyModel().train()
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        optimizer.zero_grad()
        # 预先创建非空梯度和 Adam 状态，再验证评估不更新任何训练状态。
        model.bn(model.conv(torch.randn(2,3,8,8))).square().mean().backward()
        optimizer.step()
        before=state_fingerprint(model)
        grads=[p.grad.clone() for p in model.parameters()]
        import copy
        state=copy.deepcopy(optimizer.state_dict())
        rng=torch.get_rng_state().clone()
        rows,stats=evaluate_readonly(model,TinyTest(),torch.device("cpu"))
        self.assertEqual(len(rows),3)
        self.assertEqual(stats["dice"]["defined"],3)
        self.assertEqual(before,state_fingerprint(model))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for p,g in zip(model.parameters(),grads):
            self.assertTrue(torch.equal(p.grad,g))
        after=optimizer.state_dict()
        self.assertEqual(state["param_groups"],after["param_groups"])
        for key,items in state["state"].items():
            for name,value in items.items():
                other=after["state"][key][name]
                self.assertTrue(torch.equal(value,other) if torch.is_tensor(value) else value==other)

    def test_metrics_and_exports(self):
        empty=np.zeros((8,9),dtype=np.uint8)
        one=empty.copy()
        one[3,4]=1
        self.assertEqual(metrics(empty,empty,empty.astype(float))["dice"],1)
        self.assertEqual(metrics(one,empty,one.astype(float))["dice"],0)
        self.assertEqual(metrics(one,empty,one.astype(float))["surface_distance_defined"],0)
        self.assertEqual(metrics(one,one,one.astype(float))["hd95"],0)
        with tempfile.TemporaryDirectory() as td:
            dest=Path(td)/"sample"
            export(dest,np.zeros((8,9,3),dtype=np.uint8),empty,one,one.astype(float),True)
            with Image.open(dest/"prediction.png") as im:
                np.testing.assert_array_equal(np.asarray(im),one*255)
            np.testing.assert_array_equal(np.load(dest/"probability.npy"),one.astype(np.float32))

    def test_split_leakage_and_mask_range(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for i,split in enumerate(("train","val","test")):
                for kind in ("images","masks"):
                    (root/split/kind).mkdir(parents=True)
                Image.fromarray(np.full((8,9,3),i,dtype=np.uint8)).save(root/split/"images"/f"id{i}.png")
                Image.fromarray(np.ones((8,9),dtype=np.uint8)).save(root/split/"masks"/f"id{i}.png")
            data=preflight(root,64)
            self.assertEqual(len(data["train"]),1)
            self.assertEqual(float(Polyp(root,"train",64)[0][1].max()),1.)
            (root/"test/images/id2.png").write_bytes((root/"train/images/id0.png").read_bytes())
            with self.assertRaisesRegex(ValueError,"leakage"):
                preflight(root,64)

if __name__=="__main__":
    unittest.main()
