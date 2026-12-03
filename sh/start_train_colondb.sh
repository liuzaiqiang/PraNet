#!/usr/bin/env bash
set -euo pipefail
# 固定 EMCAD 的 ColonDB 目录名；训练输入与超参数沿用通用 PraNet 启动器。
export DATASET_NAME=ColonDB
# 复用通用启动器的全部检查和参数，避免维护多个互相漂移的实现。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_train_polyp.sh" "$@"
