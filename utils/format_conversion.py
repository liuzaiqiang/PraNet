"""旧 TIFF 转 PNG 工具；只允许输出到公共数据以外的目录，禁止覆盖源文件。"""
import argparse
from pathlib import Path
import random
from PIL import Image
from lib.project_paths import DEFAULT_DATA_DIR, PROJECT_ROOT

def tif2png(_src_path, _dst_path):
    src, dst = Path(_src_path).resolve(), Path(_dst_path).resolve()
    if dst == DEFAULT_DATA_DIR or DEFAULT_DATA_DIR in dst.parents or dst == src:
        raise ValueError("Output must not modify shared source data")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im, dst.open("xb") as stream:
        im.save(stream, format="PNG")

def data_split(src_list):
    """历史随机抽取工具；不用于正式统一划分。"""
    return random.sample(range(len(src_list)), 550)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, required=True, help="Explicit TIFF input folder under shared data")
    parser.add_argument("--dst-dir", type=Path, default=PROJECT_ROOT/"converted_masks")
    args = parser.parse_args()
    for path in sorted(args.src_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in (".tif", ".tiff"):
            tif2png(path, args.dst_dir/(path.stem+".png"))
