#!/usr/bin/env bash
set -euo pipefail
# 只运行小规模真实训练、验证及权重重载，产物隔离至 SMOKE_TEST；默认用正式 batch 预检显存。
export MODE=smoke
# 复用通用启动器的全部检查和参数，避免维护多个互相漂移的实现。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_train_polyp.sh" "$@"
