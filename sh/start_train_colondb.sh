#!/usr/bin/env bash
set -euo pipefail
# 固定 EMCAD 的 ColonDB 目录名；训练输入与超参数沿用通用 PraNet 启动器。
# DATASET_NAME 固定为 ColonDB 是为了让专用训练入口明确对应 EMCAD 的 ColonDB 内部划分目录，而不是在不同启动器中重复维护网络和超参数。
# export 会把这个值传给随后由 exec 启动的通用脚本，使其读取同一公共数据根、定位 train/val/test，并把 ColonDB 写入超参数目录和日志名称。
# 如果你准备运行 Kvasir 或 ClinicDB，应调用通用 start_train_polyp.sh 并显式配置 DATASET_NAME，而不是修改这里的固定数据集后仍把文件称为 ColonDB。
# 这个包装脚本不执行独立模型训练、不重新随机划分公共数据，也不启动第二层 nohup；真正的后台进程、真实 Python PID、退出码和日志由通用入口管理。
# 只有经过真实数据冒烟和预训练权重验证后，才应使用该脚本开展正式训练。
export DATASET_NAME=ColonDB
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_train_polyp.sh" "$@"
