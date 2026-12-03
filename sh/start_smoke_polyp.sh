#!/usr/bin/env bash
set -euo pipefail
# 只运行小规模真实训练、验证及权重重载，产物隔离至 SMOKE_TEST；默认用正式 batch 预检显存。
# MODE=smoke 将通用训练入口限制为短时间真实数据预检：在独立输出子树中运行有限训练批次，再执行验证、权重保存、严格重载和预测导出。
# 它使用相同网络、原作者损失、多尺度策略和公共预训练权重。默认保留正式 batch 以尽可能发现最大输入尺度的显存问题；如仅为排查错误而减小 batch，
# 必须另行记录并在正式配置下重新验收。此脚本不会自动启动完整训练，冒烟权重也不允许进入正式测试入口。
# 注意后台脚本返回仅表示进程创建成功，应检查对应 exit_code、完整日志和 smoke_summary 等真实输出，不能把启动成功或小尺寸合成测试通过当作正式验收。
export MODE=smoke
# 复用通用启动器的 nohup 后台运行、日志、真实 Python PID 和退出码机制；这里不再套一层 nohup，避免重复创建后台任务。
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_train_polyp.sh" "$@"
