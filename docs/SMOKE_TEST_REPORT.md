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

## 本次补充实测（与原模型运行验收区分）
- PASS：从远端取得 lib/project_paths.py、lib/experiment_paths.py，按内容复制到本地临时目录；git hash-object 与远端 blob 完全一致（e1079997a99aae3c43dbf88b230b6f386f1cf38b / b51eb22e09277e8da27945f4dde0822ecc9eb8b0）。实际运行断言：上四级、默认路径、显式/环境变量覆盖优先级、缺失权重拒绝、三种实验输出层级、禁止共享输入目录作为输出根。
- PASS：安装器原始内容 git blob 032d4c90783b89043a7a6eab3fede8b632d5ef51 与本地相同，bash -n 通过。未执行 Conda 或 pip 安装。
- PASS：两个通用启动器去除注释后的命令内容在临时目录用模拟解释器运行，正常退出0、异常退出7分别检查日志、Run ID、PID文件及真实退出码文件；四组通过。此为启动器模拟，不是真实Python/PraNet前后向。实际完整仓库未克隆，本地 DNS 无法解析 github.com，真实服务器 Conda、GPU、权重及数据不可访问。
- NOT RUN：完整仓库 compileall、真实安装、合成模型训练及真实数据 smoke、显存与测试验收。新增 install_pranet.sh 会在服务器执行这些合成检查；不能将新增测试代码或上述模拟测试视为正式训练通过。
- 注释仍未达到全工程每个物理行至少200汉字。

## 本次 TopN 补充测试
- PASS（本地实际执行）：utils/topn.py 与 tests/test_topn.py 复制到临时目录后用 git hash-object 核对远程 blob（3765cbc169b4f03bb7aa80bc11fc473a2a2c33f8、513e0245f3c34b94b9901353962905e8e0854e52），3项 unittest 通过；另外300轮文件淘汰模拟实际35次入榜、保留7份候选、manifest与文件一致。
- PASS（本地 CPU 合成模拟）：复制 run_polyp.py 的 state_fingerprint/evaluate_readonly 原函数，使用替代 evaluator 和 Conv2d+BatchNorm2d 小网络实际前向3个样本；参数、BN缓冲、梯度、Adam状态与随机数状态不变；故意改变BN缓冲会抛 RuntimeError。
- NOT RUN：完整 PraNet evaluate 与真实数据、GPU、Conda 环境安装及所有新 Shell 实际启动。已新增完整评价回归测试，目标机安装器将执行 tests/test_*.py。当前本地缺少 MedPy，不能将 CPU 模拟视为完整分割测试或正式实验验收。
- Synapse：当前 PraNet V1 无 Synapse 训练入口，显式拒绝该数据集；对 EMCAD 参考分支仅静态阅读其 eval/no_grad 路径，并未修改或执行真实12病例。
