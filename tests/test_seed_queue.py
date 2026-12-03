"""真实 Shell 调度器 + 模拟模型进程的集成测试；不安装 Conda、不访问 GPU 或真实数据。"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAKE_MODEL = r'''
import argparse,json,os,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("mode")
p.add_argument("--dataset")
p.add_argument("--seed",type=int)
p.add_argument("--output-root",type=Path)
p.add_argument("--checkpoint",type=Path)
a,_=p.parse_known_args()
rid=os.environ["PRANET_RUN_ID"]
log=Path(os.environ["PRANET_LAUNCH_LOG"])
if a.mode=="train":
    seed=a.seed
else:
    seed=json.loads((a.checkpoint.parent/"config.json").read_text())["seed"]
def event(kind):
    with open(os.environ["MOCK_EVENTS"],"a") as stream:
        stream.write(f"{kind}:{a.mode}:{seed}\n")
event("start")
time.sleep(float(os.environ.get("MOCK_SLEEP",".1")))
if a.mode=="train" and str(seed)==os.environ.get("MOCK_FAIL_SEED"):
    event("fail")
    raise SystemExit(7)
if a.mode=="train":
    folder=a.output_root/f"seed_{seed}"/rid
    folder.mkdir(parents=True)
    (folder/"config.json").write_text(json.dumps(dict(seed=seed,dataset=a.dataset,mode="train",run_id=rid,launcher_log=str(log))))
    (folder/"best_validation.json").write_text(json.dumps(dict(epoch=1,val_dice=.8,file="best.pth")))
    (folder/"best.pth").write_bytes(b"fake")
    print("Run directory:",folder)
else:
    assert a.mode=="test" and a.checkpoint.name=="best.pth"
    (log.parent/"metrics.csv").write_text("id,dice\nexample,0.8\n")
    (log.parent/"summary.json").write_text(json.dumps({"dice":{"mean":.8}}))
event("end")
'''

class SeedQueueIntegration(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/"repo"
        for directory in ("sh","utils"):
            (self.root/directory).mkdir(parents=True)
        for file in ("run_seed_queue.sh","start_train_polyp.sh","start_test_polyp.sh"):
            shutil.copy2(ROOT/"sh"/file,self.root/"sh"/file)
        for file in ("seed_queue.py","queue_lock.py"):
            shutil.copy2(ROOT/"utils"/file,self.root/"utils"/file)
        (self.root/"run_polyp.py").write_text(FAKE_MODEL)
        base=self.root/"mock_conda"
        (base/"etc/profile.d").mkdir(parents=True)
        (base/"etc/profile.d/conda.sh").write_text('conda() { if [[ "$1" == activate ]]; then export CONDA_PREFIX="$2"; else return 2; fi; }\n')
        data=self.root/"data"
        for split in ("train","val","test"):
            for kind in ("images","masks"):
                (data/"ColonDB"/split/kind).mkdir(parents=True)
        weight=self.root/"weight.pth"
        weight.write_bytes(b"fake")
        self.events=self.root/"events.txt"
        self.env=os.environ.copy()
        self.env.update(CONDA_BASE=str(base),CONDA_ENV_PREFIX=str(base/"envs/pranet"),
                        QUEUE_PYTHON=sys.executable,PYTHON_BIN=sys.executable,DATASET_NAME="ColonDB",
                        DATA_ROOT=str(data),PRETRAINED_WEIGHT=str(weight),OUTPUT_ROOT=str(self.root/"weights"),
                        DEVICE="cpu",MODE="train",QUEUE_MODE="train",CONTINUE_ON_ERROR="0",
                        MOCK_EVENTS=str(self.events),MOCK_SLEEP=".1",MOCK_FAIL_SEED="")
        self.queue_pid=None
        self.addCleanup(self.stop_queue)

    def stop_queue(self):
        if self.queue_pid is not None:
            try:
                os.kill(self.queue_pid,signal.SIGTERM)
            except ProcessLookupError:
                pass

    def start(self,*seeds,**overrides):
        env=dict(self.env,**overrides)
        result=subprocess.run(["bash",str(self.root/"sh/run_seed_queue.sh"),"polyp",*map(str,seeds)],
                              cwd=self.root,env=env,capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        line=next(x for x in result.stdout.splitlines() if x.startswith("[QUEUE] QUEUE_DIR="))
        folder=Path(line.split("=",1)[1])
        self.queue_pid=int((folder/"queue.pid").read_text())
        return folder

    def finish(self,folder):
        deadline=time.monotonic()+20
        while not (folder/"exit_code").exists() and time.monotonic()<deadline:
            time.sleep(.05)
        self.assertTrue((folder/"exit_code").exists(),(folder/"queue.log").read_text())
        code=int((folder/"exit_code").read_text())
        self.queue_pid=None
        return code,json.loads((folder/"queue_summary.json").read_text())

    def test_train_test_serial(self):
        folder=self.start(2222,3407,5678,QUEUE_MODE="train_test")
        code,summary=self.finish(folder)
        self.assertEqual(code,0,(folder/"queue.log").read_text())
        expected=[f"{event}:{stage}:{seed}" for stage in ("train","test") for seed in (2222,3407,5678) for event in ("start","end")]
        self.assertEqual(self.events.read_text().splitlines(),expected)
        self.assertEqual(len(summary["tasks"]),6)
        self.assertEqual(len({t["checkpoint"] for t in summary["tasks"] if t["stage"]=="train"}),3)

    def test_repeated_seed_runs_and_tests_are_distinct(self):
        folder=self.start(2222,2222,3407,2222,QUEUE_MODE="train_test")
        code,summary=self.finish(folder)
        self.assertEqual(code,0,(folder/"queue.log").read_text())
        self.assertEqual(summary["seeds"],[2222,2222,3407,2222])
        trains=[t for t in summary["tasks"] if t["stage"]=="train"]
        tests=[t for t in summary["tasks"] if t["stage"]=="test"]
        self.assertEqual([t["task_index"] for t in trains],[1,2,3,4])
        self.assertEqual([t["task_index"] for t in tests],[1,2,3,4])
        self.assertEqual(len({t["checkpoint"] for t in trains}),4)
        self.assertEqual(len({t["launcher_log"] for t in summary["tasks"]}),8)
        for task in summary["tasks"]:
            self.assertRegex(task["started_at"],r"^\d{8}_\d{6}$")
            expected=f'{task["stage"]}_seed_{task["seed"]}_{task["started_at"]}'
            self.assertRegex(Path(task["launcher_log"]).name,rf"^{expected}(?:_\d+)?\.log$")
        for train,test in zip(trains,tests):
            self.assertEqual(Path(test["test_dir"]).parents[1],Path(train["checkpoint"]).parent)
            self.assertTrue(Path(train["launcher_log"]).is_file())
            self.assertTrue(Path(test["launcher_log"]).is_file())
        expected=[f"{event}:{stage}:{seed}" for stage in ("train","test") for seed in (2222,2222,3407,2222) for event in ("start","end")]
        self.assertEqual(self.events.read_text().splitlines(),expected)

    def test_failure_stops(self):
        folder=self.start(1,2,3,MOCK_FAIL_SEED="2")
        code,summary=self.finish(folder)
        self.assertNotEqual(code,0)
        self.assertEqual([t["exit_code"] for t in summary["tasks"]],[0,7])
        self.assertEqual(self.events.read_text().splitlines(),["start:train:1","end:train:1","start:train:2","fail:train:2"])

    def test_continue_failure(self):
        folder=self.start(1,2,3,MOCK_FAIL_SEED="2",CONTINUE_ON_ERROR="1")
        code,summary=self.finish(folder)
        self.assertNotEqual(code,0)
        self.assertEqual([t["exit_code"] for t in summary["tasks"]],[0,7,0])

    def test_duplicate_queue_rejected(self):
        first=self.start(1,2,MOCK_SLEEP="30")
        first_pid=self.queue_pid
        deadline=time.monotonic()+10
        while not self.events.exists() and time.monotonic()<deadline:
            time.sleep(.05)
        self.assertTrue(self.events.exists())
        try:
            second=self.start(3,4)
            code,summary=self.finish(second)
            self.assertNotEqual(code,0)
            self.assertEqual(summary["tasks"],[])
            self.assertIn("already active",(second/"queue.log").read_text())
            self.assertEqual(self.events.read_text().splitlines(),["start:train:1"])
        finally:
            self.queue_pid=first_pid
            os.kill(first_pid,signal.SIGTERM)
            self.finish(first)
        # 旧队列退出后必须可以重新获取锁；不靠删除锁文件或 PID 复用。
        third=self.start(5)
        code,_=self.finish(third)
        self.assertEqual(code,0,(third/"queue.log").read_text())

    def test_standalone_returns_before_model_finishes(self):
        env=dict(self.env,MOCK_SLEEP="2")
        for stage in ("train","test"):
            if stage=="test":
                env["CKPT"]=str(checkpoint)
            result=subprocess.run(["bash",str(self.root/"sh"/f"start_{stage}_polyp.sh")],
                                  cwd=self.root,env=env,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            fields=dict(line[len("[INFO] "):].split("=",1) for line in result.stdout.splitlines()
                        if line.startswith("[INFO] ") and "=" in line and line.split("=",1)[0] in
                        ("[INFO] LOG_FILE","[INFO] PID_FILE","[INFO] EXIT_CODE_FILE"))
            exit_file=Path(fields["EXIT_CODE_FILE"])
            self.assertFalse(exit_file.exists(),"standalone launcher waited for model completion")
            self.assertTrue(Path(fields["PID_FILE"]).is_file())
            self.assertTrue(Path(fields["LOG_FILE"]).is_file())
            deadline=time.monotonic()+10
            while not exit_file.exists() and time.monotonic()<deadline:
                time.sleep(.05)
            self.assertEqual(exit_file.read_text().strip(),"0")
            if stage=="train":
                run_line=next(x for x in Path(fields["LOG_FILE"]).read_text().splitlines() if x.startswith("Run directory: "))
                checkpoint=Path(run_line.split(": ",1)[1])/"best.pth"

    def test_invalid_seeds(self):
        for values in (("4294967296",),("-1",),("abc",)):
            result=subprocess.run(["bash",str(self.root/"sh/run_seed_queue.sh"),"polyp",*values],
                                  cwd=self.root,env=self.env,capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
        self.assertFalse(self.events.exists())

    def test_cancel_does_not_launch_next(self):
        folder=self.start(1,2,MOCK_SLEEP="30")
        deadline=time.monotonic()+10
        while not self.events.exists() and time.monotonic()<deadline:
            time.sleep(.05)
        self.assertTrue(self.events.exists())
        os.kill(self.queue_pid,signal.SIGTERM)
        code,summary=self.finish(folder)
        self.assertEqual(code,143)
        self.assertEqual(summary["state"],"cancelled")
        self.assertEqual(self.events.read_text().splitlines(),["start:train:1"])

if __name__=="__main__":
    unittest.main()
