#!/usr/bin/env bash
set -euo pipefail
# 固定 ColonDB 内部验证划分；适用于训练候选的独立复核。
export DATASET_NAME=ColonDB
export SPLIT=val
# 复用通用启动器的全部检查和参数，避免维护多个互相漂移的实现。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_test_polyp.sh" "$@"
