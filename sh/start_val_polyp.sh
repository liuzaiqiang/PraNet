#!/usr/bin/env bash
set -euo pipefail
# 仅访问独立验证集；恢复指定完整 checkpoint，不能用测试集选择训练权重。
# SPLIT=val 将通用评估入口限定到独立验证划分。该参数决定读取 DATA_ROOT/DATASET_NAME/val/images 与 masks，而不是通过文件名猜测划分。
# 验证属于模型选择机制的一部分，指标不是完全独立测试成绩，因此应在报告中与 test 区分。你可用 DATASET_NAME=Kvasir 或 ClinicDB 显式指定真实数据集，
# 同时提供相应完整分割 CKPT。模型结构、输入尺寸、数据指纹由 checkpoint 恢复与核验，测试阶段不重新加载公共 ImageNet 编码器文件。
# 本包装器只设置一个环境变量并复用通用 nohup 启动器，确保后台运行、退出码、日志与路径检查规则完全一致，不复制训练或评价逻辑。
export SPLIT=val
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_test_polyp.sh" "$@"
