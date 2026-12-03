"""动态 TopN 纯选择规则；只接收验证集 Dice，不接收测试指标。"""
import math
from decimal import Decimal

def validate_topn(enabled, n, threshold_percent):
    if enabled not in (0, 1):
        raise ValueError("topn_enabled must be 0 or 1")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("top_n must be a positive integer")
    if not math.isfinite(threshold_percent) or not 0 <= threshold_percent <= 100:
        raise ValueError("topn_threshold must be a finite percentage in [0, 100]")

def should_enter(dice, board, n, threshold_percent):
    """达到门槛且未满榜，或严格超过当前榜尾；同分时保留较早 epoch。"""
    validate_topn(1, n, threshold_percent)
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        raise ValueError("Invalid validation Dice")
    if Decimal(str(dice)) * 100 < Decimal(str(threshold_percent)):
        return False
    return len(board) < n or dice > min(item["dice"] for item in board)

def insert_entry(board, entry, n):
    """dice 字段始终为验证集分数；测试结果仅用于观察。"""
    if n < 1 or any(item["epoch"] == entry["epoch"] for item in board):
        raise ValueError("Invalid board capacity or duplicate epoch")
    ranked = sorted([*board, entry], key=lambda item: (-item["dice"], item["epoch"]))
    return ranked[:n], ranked[n:]

def candidate_name(epoch, test_dice, test_hd95):
    """文件名 Dice 是百分数，HD95 是像素；无有效表面距离时显式标为 nan。"""
    if epoch < 1 or not math.isfinite(test_dice) or not 0 <= test_dice <= 1:
        raise ValueError("Invalid candidate epoch or test Dice")
    if test_hd95 is None:
        hd = "nan"
    elif not math.isfinite(test_hd95) or test_hd95 < 0:
        raise ValueError("Invalid test HD95")
    else:
        hd = f"{test_hd95:.4f}"
    return f"epoch_{epoch:03d}_dice_{100*test_dice:.4f}_hd95_{hd}.pth"
