# 实验验收报告（未通过验收）
本次操作环境只可通过 GitHub 读取和提交远端文本；无法访问用户服务器、真实数据、GPU、权重或 Conda 环境。本地容器 git ls-remote 失败：Could not resolve host: github.com；nvidia-smi 不存在。没有完整训练，也没有声称任何运行测试通过。
| 检查 | 状态 | 说明 |
|---|---|---|
| GitHub 目标分支访问和提交 | PASS | 仅仓库操作，不代表代码可运行 |
| 论文公开稿核心章节审读 | PASS | 正式全文、补充材料未取得 |
| Python compileall / bash -n | NOT RUN | 未在目标机执行 |
| 依赖 import、GPU | BLOCKED | 未取得目标机 |
| 合成前向、反向、严格重载 | NOT RUN | 已添加 tests/test_reproduction.py |
| 真实三划分数据读取 | BLOCKED | 无服务器数据 |
| 预训练严格加载 | BLOCKED | 无权重文件 |
| 真实训练两批、验证一张 | NOT RUN | 已提供 smoke 入口 |
| checkpoint 保存重载/预测一致 | NOT RUN | 已提供 smoke 内部检查 |
| 正式测试入口/PNG/CSV | NOT RUN | SMOKE 权重禁止正式 test；需另行验证入口 |
| 实际 GPU 显存/耗时 | BLOCKED | 无测量数据 |
| 全量逐行注释 | NOT RUN | 未完成 |
模型—数据集最终状态：ColonDB / Kvasir / ClinicDB / ETIS / CVC-300 均 NOT ACCEPTED；Synapse/ACDC 不适用。
目标机命令（以下未执行）：
    python -m compileall -q lib utils run_polyp.py MyTrain.py MyTest.py tests
    for f in sh/*.sh; do bash -n "$f" || exit 1; done
    python -m unittest discover -s tests -p test_reproduction.py -v
    DATASET_NAME=ColonDB bash sh/start_smoke_polyp.sh
真实 smoke 使用正式 batch 和三尺度，验证一张真实 val，检查关键预测头梯度和参数变化、严格重载及输出保存。不能用成功的小 batch 证明正式 batch 不OOM。

## 后台启动器更新
七个 .sh 启动器现已统一为 nohup 后台运行；新增真实 Python PID、监护 PID 和退出码记录。GPU/真实数据运行状态仍为 NOT RUN/BLOCKED，启动成功不能代替科研验收。
