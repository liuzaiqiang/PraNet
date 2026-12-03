"""Linux 本机同用户的 PraNet 多种子队列互斥锁，不依赖 CUDA/PyTorch。"""
import fcntl
import os
from pathlib import Path
import re
import stat

def resource_key(env):
    """单 GPU 队列只接受一个物理设备编号；CPU 调试使用独立锁。"""
    if env.get("DEVICE", "cuda") == "cpu":
        return "cpu"
    value = env.get("CUDA_DEVICE", "0")
    if not re.fullmatch(r"[0-9]{1,10}", value):
        raise ValueError("CUDA_DEVICE must be one non-negative GPU index for a seed queue")
    return "gpu_" + str(int(value))

def acquire_queue_lock(env):
    """非阻塞排他锁；只关闭 FD、不 unlink 锁文件、不主动 unlock 已继承的锁。"""
    key = resource_key(env)
    # 固定本机路径，与项目克隆位置无关；同一用户的不同 PraNet 队列共享此锁。
    # 不使用 PID 文件判断是否占用：PID 可重用；flock 随最后一个持有 FD 的进程退出释放。
    directory = Path("/tmp") / ("pranet-seed-queue-" + str(os.getuid()))
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Unsafe queue lock directory: " + str(directory))
    path = directory / (key + ".lock")
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError("Unsafe queue lock file: " + str(path))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("PraNet seed queue already active for " + key + "; refusing concurrent launch")
        return fd, key
    except BaseException:
        os.close(fd)
        raise
