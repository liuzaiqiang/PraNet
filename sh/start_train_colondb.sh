#!/usr/bin/env bash
set -euo pipefail
# 固定 EMCAD 的 ColonDB 目录名；训练输入与超参数沿用通用 PraNet 启动器。
export DATASET_NAME=ColonDB
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_train_polyp.sh" "$@"
