#!/usr/bin/env bash
set -euo pipefail
# 固定 ColonDB 内部测试划分；必须明确 CKPT，不得将外部泛化结果混用。
export DATASET_NAME=ColonDB
export SPLIT=test
# 复用通用启动器的全部检查和参数，避免维护多个互相漂移的实现。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_test_polyp.sh" "$@"
