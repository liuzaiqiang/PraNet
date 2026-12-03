"""CPU 回归测试：真实文件和 torch 严格加载，不需要数据集、GPU 或 PraNet 完整训练。"""
import io
import logging
from pathlib import Path
import tempfile
import unittest
import torch
from lib.load_logging import load_event, load_strict_weights

class FileLoadLoggingTest(unittest.TestCase):
    def setUp(self):
        self.stream=io.StringIO()
        self.handler=logging.StreamHandler(self.stream)
        self.root=logging.getLogger()
        self.old_level=self.root.level
        self.root.setLevel(logging.INFO)
        self.root.addHandler(self.handler)
        self.addCleanup(self.root.setLevel,self.old_level)
        self.addCleanup(self.root.removeHandler,self.handler)
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"good.pth"
        self.source=torch.nn.Linear(2,3)
        torch.save(self.source.state_dict(),self.path)

    def test_strict_success_only_once(self):
        target=torch.nn.Linear(2,3)
        for _ in range(2):
            load_strict_weights(target,self.path,"encoder_pretrained")
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(self.source.parameters(),target.parameters())))
        self.assertEqual(self.stream.getvalue().count("[LOAD_SUCCESS] role=encoder_pretrained"),1)
        self.assertEqual(self.stream.getvalue().count("[LOAD_START] role=encoder_pretrained"),1)
        with self.assertRaises(RuntimeError):
            load_strict_weights(torch.nn.Linear(2,4),self.path,"encoder_pretrained")
        self.assertIn("[LOAD_FAILED] role=encoder_pretrained",self.stream.getvalue())

    def test_missing_and_corrupt(self):
        missing=self.path.parent/"missing.pth"
        corrupt=self.path.parent/"corrupt.pth"
        corrupt.write_bytes(b"not a checkpoint")
        for path,role in ((missing,"missing"),(corrupt,"corrupt")):
            with self.assertRaises(Exception):
                load_strict_weights(torch.nn.Linear(2,3),path,role)
            self.assertIn("[LOAD_FAILED] role="+role,self.stream.getvalue())
            self.assertNotIn("[LOAD_SUCCESS] role="+role,self.stream.getvalue())

    def test_quiet_repeated_data_reads(self):
        for _ in range(3):
            with load_event("image_decode",self.path,report=False):
                self.path.read_bytes()
        self.assertNotIn("role=image_decode",self.stream.getvalue())
        with self.assertRaises(ValueError):
            with load_event("image_decode",self.path,report=False):
                raise ValueError("corrupt image")
        self.assertIn("[LOAD_FAILED] role=image_decode",self.stream.getvalue())

if __name__=="__main__":
    unittest.main()
