# 复现配置
默认新入口：run_polyp.py；旧 MyTrain/MyTest 保留作历史协议核对，不作为统一论文实验入口。
输入352×352 RGB、ImageNet mean/std、Res2Net50-v1b-26w-4s、四个单通道 logits、Adam lr=0.0001、batch=16、epochs=20、worker=4、seed=2222。
作者多尺度：0.75/1/1.25，每个尺度分别优化一次；352 实际缩放为256/352/448（Python round 规则）。训练标签沿用原作者双线性软监督；原始评价标签严格二值。
加权 BCE 和加权 IoU 对四个输出等权求和。梯度裁剪逐元素[-0.5,0.5]。不默认增加 AMP、增强、weight decay、暖启动、学习率搜索。统一入口固定LR；默认20轮内与作者50轮衰减间隔一致，超过50轮则不等价，需另行决定。
独立验证每轮，以 mDice 最大、较早epoch优先同分为准，TopN=3。正式 test 仅接受 rank1 权重，拒绝 SMOKE checkpoint。
评估：最后一个 RA2 logits 恢复原图尺寸后 sigmoid、逐图 minmax、>=0.5。两空 Dice/IoU=1，HD95/ASSD=0；单空 HD95/ASSD=NaN，不参与有限值均值并报告 defined 数量。表面距离为像素，非毫米；MedPy 默认连通性。标准差为总体标准差 ddof=0。
预训练：上四级 pretrained_pth/res2net/res2net50_v1b_26w_4s-3cf99910.pth。真实文件来源及哈希需由目标机确认；训练严格加载完整分类骨干，测试不加载该文件。
推荐独立环境 Python 3.10/3.11，PyTorch >=2.0、与其匹配 torchvision/CUDA、NumPy、Pillow、SciPy、MedPy、THOP。此为建议而非已经验证的版本锁定。需记录 pip freeze、nvidia-smi、conda list。作者旧 Jittor/MATLAB 入口未统一适配。
