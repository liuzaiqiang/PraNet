# 改造记录（阶段性）
仅修改 liuzaiqiang/PraNet/codex_deal_1。EMCAD 未写入。原始提交 95f12bd4e32ec954b5069654abae7de9473fd1f5 保留在 Git 历史。
| 文件/定位 | 原行为 → 新行为 | 理由 | 验证 |
|---|---|---|---|
| lib/PraNet_Res2Net.py PraNet.__init__ | 强制预训练 → 显式 pretrained/pretrained_path | 测试不重复依赖骨干文件；不改变模块参数形状 | NOT RUN |
| lib/Res2Net_v1b.py res2net50_v1b_26w_4s | 私有绝对路径 → 公共四级路径/显式覆盖，严格加载 | 服务器可移植 | NOT RUN |
| MyTrain.py structure_loss / main | reduce='none'→reduction='none'；19→20轮；默认共享数据目录 | 修正数学语义与轮数 | NOT RUN |
| utils/utils.py adjust_lr | 当前LR累计乘→初始LR计算 | 避免重复衰减 | NOT RUN |
| utils/dataloader.py paired_files | 排序/跳过→严格stem与尺寸校验 | 防错配，0/1或255二值转换 | NOT RUN |
| MyTest.py | 强制预训练/旧SciPy→strict、no_grad、Pillow、显式分割权重 | 兼容现代依赖 | NOT RUN |
| run_polyp.py | 新入口 | 内部分割协议、数据指纹、独立val、TopN、日志、原图输出、SMOKE | NOT RUN |
| sh/ 七个入口 | 新增 | 参数集中、中文说明、nohup 后台执行 | NOT RUN |
| tests/test_reproduction.py | 新增 | 合成前后向、重载、指标/数据负例 | NOT RUN |
新入口不改动原网络 forward、RA、RFB、PPD及编码器拓扑。训练/评估协议适配确实可能影响指标，不得称与原论文实验数字等价。
TopN 仅清理本次新建目录中跌出候选的文件；不清理其他历史运行。latest 仅更新当前 run。
待完成：恢复训练CLI及完整随机状态、完整外部泛化协议、统一定性对比绘图、跨seed汇总、详细性能预热测试、全项目200字逐行注释、实际GPU/真实数据验收。

## 后台启动更新
两个通用启动器使用 nohup 监护进程等待真实 Python 并写入 PID/退出码；其余五个包装脚本复用该机制。训练日志位于项目根 logs，测试日志位于 checkpoint 对应 test_results 目录。run_polyp.py 共享启动器生成的唯一 Run ID，避免重复日志或输出路径不一致。未改变模型结构、超参数、数据目录与模型选择策略。服务器真实运行仍未验收。
