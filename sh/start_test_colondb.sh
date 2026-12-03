#!/usr/bin/env bash
set -euo pipefail
# 固定 ColonDB 内部测试划分；必须明确 CKPT，不得将外部泛化结果混用。
# DATASET_NAME 固定为 ColonDB，保证测试与对应训练实验所记录的内部划分一致。通用 Python 测试入口会核对 checkpoint 中的数据清单和数据集名称，
# 因此不能把另一个数据集的权重误当作 ColonDB 内部训练权重直接测试。SPLIT=test 只读取最终测试划分，不用测试结果反向选择超参数、权重或阈值。
# 必须显式指定 CKPT 指向预先按照独立验证集规则选择的完整分割权重，而不是公共 Res2Net 编码器初始化文件。通用脚本将所有预测输出存放于相应权重实验目录，
# 并创建独立测试日志、Python PID 和退出码。当前包装器只负责固定任务语义并转发给通用脚本，不复制网络实现、不额外派生后台任务。
export DATASET_NAME=ColonDB
export SPLIT=test
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_test_polyp.sh" "$@"
