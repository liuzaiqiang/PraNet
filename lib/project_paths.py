"""公共只读输入路径；以仓库根为基准，绝不以调用者 cwd 为基准。"""
import os
from pathlib import Path
from .load_logging import emit_load

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DEFAULT_DATA_DIR = SHARED_ROOT / "data"
DEFAULT_PRETRAINED_DIR = SHARED_ROOT / "pretrained_pth"
DEFAULT_POLYP_ROOT = DEFAULT_DATA_DIR / "polyp" / "target"
DEFAULT_AUTHOR_TRAIN = DEFAULT_DATA_DIR / "polyp" / "TrainDataset"
DEFAULT_AUTHOR_TEST = DEFAULT_DATA_DIR / "polyp" / "TestDataset"
DEFAULT_RES2NET = DEFAULT_PRETRAINED_DIR / "res2net" / "res2net50_v1b_26w_4s-3cf99910.pth"

def resolve_input(value, env, default):
    """显式参数优先，其次非空环境变量，最后使用四级公共路径；调用方检查存在性。"""
    return Path(value or os.environ.get(env) or default).expanduser().resolve()

def require_weight(value, env, default):
    path = resolve_input(value, env, default)
    if not path.is_file():
        emit_load(f"[LOAD_FAILED] role=required_weight path={path} error=FileNotFoundError: missing local weight", error=True)
        raise FileNotFoundError(f"Required local weight not found: {path}")
    return path
