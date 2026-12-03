#!/usr/bin/env bash
set -euo pipefail
# 只运行小规模真实训练、验证及权重重载，产物隔离至 SMOKE_TEST；默认用正式 batch 预检显存。
export MODE=smoke
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_train_polyp.sh" "$@"
