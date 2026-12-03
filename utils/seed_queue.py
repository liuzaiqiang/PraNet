"""PraNet 串行种子队列。仅使用标准库，训练/测试全部委托现有启动器。"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback

from queue_lock import acquire_queue_lock, resource_key

PROJECT = Path(__file__).resolve().parents[1]
STOP_SIGNAL = 0

def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)

def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def parse_options():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--run-dir", type=Path)
    parser.add_argument("dataset_key", choices=["polyp", "colondb"])
    parser.add_argument("seeds", nargs="+")
    args = parser.parse_args()
    dataset = os.environ.get("DATASET_NAME") or "ColonDB"
    if args.dataset_key == "colondb" and dataset != "ColonDB":
        parser.error("colondb requires DATASET_NAME=ColonDB")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset) or dataset.casefold() in ("synapse", "acdc"):
        parser.error("PraNet V1 only supports binary polyp segmentation")
    seeds = []
    for raw in args.seeds:
        if not re.fullmatch(r"[0-9]+", raw) or len(raw) > 10 or int(raw) > 4294967295:
            parser.error("seed must be an integer in [0, 4294967295], compatible with NumPy")
        seeds.append(int(raw))
    # 保留输入顺序及重复值；相同 seed 的每次运行由独立任务序号和 Run ID 区分。
    mode = os.environ.get("QUEUE_MODE", "train")
    policy = os.environ.get("CONTINUE_ON_ERROR", "0")
    if mode not in ("train", "train_test") or policy not in ("0", "1"):
        parser.error("QUEUE_MODE=train|train_test; CONTINUE_ON_ERROR=0|1")
    if os.environ.get("MODE", "train") != "train":
        parser.error("seed queue is for formal training, not smoke")
    try:
        resource_key(os.environ)
    except ValueError as exc:
        parser.error(str(exc))
    return args, dataset, seeds, mode, policy == "1"

def on_signal(signum, _frame):
    # 不在 signal handler 中抛异常或启动子任务；主循环观察取消标记后终止整个当前任务进程组。
    global STOP_SIGNAL
    STOP_SIGNAL = signum

def group_alive(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False

def stop_group(process):
    # 每个启动器处于独立 session，连同它的 nohup 监护、Python 及同组 DataLoader 子进程一起停止。
    # 不搜索或杀死其他队列/其他用户的 Python。先 TERM，超过5秒才 KILL。
    for sig, seconds in ((signal.SIGTERM, 5), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            process.poll()
            if not group_alive(process.pid):
                break
            time.sleep(.1)
        if not group_alive(process.pid):
            break
    process.wait()

def open_task_log(queue_dir, stage, seed, timestamp):
    """按秒级启动时间命名；极少数同秒启动时才增加后缀，绝不覆盖日志。"""
    stem = f"{stage}_seed_{seed}_{timestamp}"
    suffix = 0
    while True:
        name = stem if suffix == 0 else f"{stem}_{suffix}"
        path = queue_dir / (name + ".log")
        try:
            return path, path.open("x", encoding="utf-8")
        except FileExistsError:
            suffix += 1

def launch(stage, seed, dataset, queue_dir, lock_fd, task_index, checkpoint=None):
    """启动单次入口并等待真实监护子进程；不通过文件名猜测下一阶段权重。"""
    if STOP_SIGNAL:
        raise InterruptedError("Queue cancelled")
    env = os.environ.copy()
    env.update(SEED=str(seed), DATASET_NAME=dataset, PRANET_QUEUE_WAIT="1", MODE="train", SPLIT="test")
    env.pop("PRANET_RUN_ID", None)
    env.pop("PRANET_LAUNCH_LOG", None)
    if checkpoint is not None:
        env["CKPT"] = str(checkpoint)
    else:
        env.pop("CKPT", None)
    launcher = PROJECT / "sh" / ("start_train_polyp.sh" if stage == "train" else "start_test_polyp.sh")
    # 在每个任务实际启动时获取本机时间，而不是整个队列共用一个时间戳。
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    launch_log, stream = open_task_log(queue_dir, stage, seed, timestamp)
    with stream:
        log(f"[START] {stage} task={task_index} seed={seed} launcher_log={launch_log}")
        process = subprocess.Popen(["bash", str(launcher)], cwd=str(PROJECT), env=env,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                   pass_fds=(lock_fd,))
        try:
            while True:
                if STOP_SIGNAL:
                    raise InterruptedError("Queue cancelled")
                try:
                    status = process.wait(timeout=.5)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            stop_group(process)
            raise
        # 异常退出时若仍有同组子进程，清理后停止整个队列，不能并发启动下一个 seed。
        if group_alive(process.pid):
            stop_group(process)
            raise RuntimeError("Launcher left processes behind; refusing to advance queue")
    if STOP_SIGNAL:
        raise InterruptedError("Queue cancelled")
    result = {"stage": stage, "task_index": task_index, "seed": seed, "started_at": timestamp, "exit_code": status, "launcher_log": str(launch_log)}
    # 单次启动器输出明确的日志和退出码路径；任何缺失或冲突都不被视为任务成功。
    fields = {}
    for line in launch_log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.fullmatch(r"\[INFO\] (RUN_ID|LOG_FILE|EXIT_CODE_FILE)=(.+)", line)
        if match:
            fields[match[1]] = match[2]
    result.update({k.lower(): v for k, v in fields.items()})
    # 已产生任务元数据但实际退出码缺失或不一致属于调度故障，禁止继续下一个 seed。
    if fields and (set(fields) != {"RUN_ID", "LOG_FILE", "EXIT_CODE_FILE"} or
                   not Path(fields["EXIT_CODE_FILE"]).is_file() or
                   Path(fields["EXIT_CODE_FILE"]).read_text().strip() != str(status)):
        raise RuntimeError("Unconfirmed supervisor exit; refusing to advance queue")
    if status:
        log(f"[FAIL] {stage} task={task_index} seed={seed} exit={status}")
        return result
    if set(fields) != {"RUN_ID", "LOG_FILE", "EXIT_CODE_FILE"}:
        raise RuntimeError("Successful launcher did not return required metadata")
    if not Path(fields["LOG_FILE"]).is_file() or Path(fields["EXIT_CODE_FILE"]).read_text().strip() != "0":
        raise RuntimeError("Missing log or successful supervisor exit code")
    if stage == "train":
        # run_polyp.py 在成功完成全部训练后打印真实目录；不 glob、不取最新目录，不重复拼接浮点超参数。
        run_dir = None
        with Path(fields["LOG_FILE"]).open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.startswith("Run directory: "):
                    run_dir = Path(line[len("Run directory: "):].strip()).resolve()
        if run_dir is None or run_dir.name != fields["RUN_ID"]:
            raise RuntimeError("Training run directory missing or mismatched")
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        best = json.loads((run_dir / "best_validation.json").read_text(encoding="utf-8"))
        ckpt = run_dir / "best.pth"
        if (config.get("seed") != seed or config.get("dataset") != dataset or config.get("mode") != "train"
                or config.get("run_id") != fields["RUN_ID"]
                or Path(config.get("launcher_log") or ".").resolve() != Path(fields["LOG_FILE"]).resolve()
                or best.get("file") != "best.pth" or not ckpt.is_file()):
            raise RuntimeError("Checkpoint identity does not match the current seed")
        result.update(run_dir=str(run_dir), checkpoint=str(ckpt), best_validation=best)
    else:
        # 测试目录随当前 seed 的 best.pth 存放；禁止用其他 seed 的结果代替本次测试。
        test_dir = Path(fields["LOG_FILE"]).resolve().parent
        expected = checkpoint.parent / "test_results" / ("test_" + fields["RUN_ID"])
        if test_dir != expected.resolve() or not (test_dir / "metrics.csv").is_file():
            raise RuntimeError("Test output directory or metrics missing")
        result.update(test_dir=str(test_dir), metrics=json.loads((test_dir / "summary.json").read_text(encoding="utf-8")))
    log(f"[DONE] {stage} task={task_index} seed={seed} exit=0")
    return result

def run(queue_dir, dataset, seeds, mode, continue_on_error):
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    summary = {"dataset": dataset, "seeds": seeds, "mode": mode, "purpose": os.environ.get("RUN_PURPOSE", ""),
               "continue_on_error": continue_on_error, "tasks": [], "state": "running"}
    status = 1
    lock_fd = None
    def publish():
        atomic_json(queue_dir / "queue_summary.json", summary)
    try:
        publish()
        # 整条队列只获取一次锁，且传给启动器及其后台子进程；即使控制器被强杀，任务尚存时锁仍有效。
        lock_fd, lock_key = acquire_queue_lock(os.environ)
        summary["lock_resource"] = lock_key
        publish()
        log(f"[LOCK] acquired {lock_key}")
        log(f"[QUEUE] dataset={dataset} seeds={seeds} mode={mode} purpose={summary['purpose']}")
        failed = False
        completed = []
        # 第一阶段：每个 seed 独立训练、独立初始化；验证集选择 best.pth。
        for task_index, seed in enumerate(seeds, start=1):
            result = launch("train", seed, dataset, queue_dir, lock_fd, task_index)
            summary["tasks"].append(result)
            publish()
            if result["exit_code"]:
                failed = True
                if not continue_on_error:
                    return 1
            else:
                completed.append(result)
        # 第二阶段仅显式启用时运行，并在所有训练退出之后开始；测试指标不反馈训练。
        if mode == "train_test":
            for result in completed:
                tested = launch("test", result["seed"], dataset, queue_dir, lock_fd,
                                result["task_index"], Path(result["checkpoint"]))
                summary["tasks"].append(tested)
                publish()
                if tested["exit_code"]:
                    failed = True
                    if not continue_on_error:
                        return 1
        status = 1 if failed else 0
        return status
    except InterruptedError:
        status = 128 + (STOP_SIGNAL or signal.SIGTERM)
        log("[QUEUE] cancelled; no further task will start")
        return status
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        summary.update(state="cancelled" if STOP_SIGNAL else ("completed" if status == 0 else "failed"), exit_code=status)
        try:
            publish()
        finally:
            tmp = queue_dir / "exit_code.tmp"
            tmp.write_text(str(status) + "\n", encoding="ascii")
            tmp.replace(queue_dir / "exit_code")
        log(f"[QUEUE] exit_code={status}")

def main():
    args, dataset, seeds, mode, policy = parse_options()
    if args.check:
        return 0
    return run(args.run_dir.resolve(), dataset, seeds, mode, policy)

if __name__ == "__main__":
    raise SystemExit(main())
