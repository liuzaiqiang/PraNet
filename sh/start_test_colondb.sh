#!/usr/bin/env bash
set -euo pipefail
# 固定 ColonDB 内部测试划分；必须明确 CKPT，不得将外部泛化结果混用。
export DATASET_NAME=ColonDB
export SPLIT=test
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_test_polyp.sh" "$@"
