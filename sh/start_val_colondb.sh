#!/usr/bin/env bash
set -euo pipefail
# 固定 ColonDB 内部验证划分；适用于训练候选的独立复核。
# DATASET_NAME=ColonDB 使专用验证入口使用与该数据集训练完全一致的公共数据根和目录名称。SPLIT=val 表示使用独立验证划分而非最终测试划分，
# 该划分可用于核查模型权重、预测流程和验证指标。验证时恢复完整 checkpoint 中的模型配置，不重新初始化编码器权重，也不更新模型参数。
# 如果使用冒烟训练权重，它可以被用于验证流程诊断，但不能作为正式测试结果。真实训练候选权重应按事前固定的验证 Dice 规则选择。
# 包装器不运行自己的 Python 或 nohup，而是 exec 到通用测试启动器，因此整个后台任务具有唯一 Run ID 和一套日志，避免重复进程。
export DATASET_NAME=ColonDB
export SPLIT=val
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_test_polyp.sh" "$@"
