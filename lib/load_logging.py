"""文件加载日志：只报告真实操作结果，不吞异常，不缓存或改变文件读取行为。"""
import logging
from contextlib import contextmanager
from pathlib import Path
import time

# 仅对成功提示去重；每次失败均打印。每个新 Python 实验进程自然拥有独立记录。
_REPORTED = set()

def emit_load(message, error=False):
    root = logging.getLogger()
    if root.handlers:
        root.log(logging.ERROR if error else logging.INFO, message)
    else:
        # 兼容作者历史入口未配置 logging 的情况；nohup 重定向仍可持久化。
        print(message, flush=True)

@contextmanager
def load_event(role, path, detail="", report=True):
    """在真实读取/校验完成后输出 SUCCESS；异常原样抛出且始终记录 FAILED。"""
    # 高频 DataLoader 读取仅在失败时解析路径并打印；不为成功重复读取执行额外文件系统查询。
    if not report:
        try:
            yield
        except Exception as exc:
            emit_load(f"[LOAD_FAILED] role={role} path={path} error={type(exc).__name__}: {exc}", error=True)
            raise
        return
    resolved = str(Path(path).expanduser().resolve())
    key = (role, resolved, detail)
    first = key not in _REPORTED
    suffix = f" {detail}" if detail else ""
    started = time.perf_counter()
    if first:
        emit_load(f"[LOAD_START] role={role} path={resolved}{suffix}")
    try:
        yield
    except Exception as exc:
        emit_load(f"[LOAD_FAILED] role={role} path={resolved}{suffix} error={type(exc).__name__}: {exc}", error=True)
        raise
    else:
        if first:
            emit_load(f"[LOAD_SUCCESS] role={role} path={resolved}{suffix} elapsed_s={time.perf_counter()-started:.3f}")
            _REPORTED.add(key)

def load_strict_weights(model, path, role, map_location="cpu"):
    """读取可信权重文件并严格加载模型；成功提示必须在 load_state_dict 返回之后。"""
    import torch
    with load_event(role, path, detail="strict=True"):
        state = torch.load(str(path), map_location=map_location)
        model.load_state_dict(state, strict=True)
