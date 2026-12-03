#!/usr/bin/env bash
set -euo pipefail
# 仅访问独立验证集；恢复指定完整 checkpoint，不能用测试集选择训练权重。
export SPLIT=val
# 复用通用启动器的全部检查和参数，避免维护多个互相漂移的实现。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_test_polyp.sh" "$@"
