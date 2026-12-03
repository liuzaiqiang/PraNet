"""实验输出路径只写入项目本地 model_pth；公共输入目录不保存新训练产物。"""
from pathlib import Path
import re
import math
from .project_paths import PROJECT_ROOT, DEFAULT_DATA_DIR, DEFAULT_PRETRAINED_DIR

def experiment_path(output_root, family, dataset, encoder, size, batch, epochs, lr, seed, run_id):
    """与 EMCAD 类似，以实际生效参数逐级拼接；不同任务用唯一 Run ID 隔离。"""
    for value in (family, dataset, encoder, run_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(value)):
            raise ValueError(f"Invalid path component: {value}")
    if min(size, batch, epochs) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid experiment hyperparameters")
    root = Path(output_root or PROJECT_ROOT / "model_pth").expanduser().resolve()
    # 公共输入目录只读，训练产物必须与原始数据及预训练权重隔离。
    if any(root == d or d in root.parents for d in (DEFAULT_DATA_DIR, DEFAULT_PRETRAINED_DIR)):
        raise ValueError(f'Output root must not be inside shared input directories: {root}')
    return root / family / f"dataset_{dataset}" / f"encoder_{encoder}" / f"img_{size}" / f"batch_{batch}" / f"epochs_{epochs}" / f"lr_{lr}" / f"seed_{seed}" / run_id
