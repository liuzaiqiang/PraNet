# 数据适配
EMCAD 参考 sh/start_train_polyp.sh 及 sh/start_test_polyp.sh 实际使用 PROJECT_DIR/../../../../data/polyp/target；utils/dataloader_polyp.py 使用 split/images、split/masks 与 stem 配对。
PraNet 新入口在同一目录读取 ColonDB、ClinicDB、Kvasir 等已经存在的 train/val/test；不创建新划分、不复制或写入公共原始数据。DATA_ROOT 或 --data-root 可显式覆盖；默认以项目根目录而非任意工作目录为基准。原作者旧 TrainDataset/TestDataset 入口默认上四级 data/polyp 下的同名目录，非统一协议目录；是否实际存在尚未确认。
当前只支持二分类：RGB输入，mask严格0、1、255，三通道mask需三个通道相同。其它编码会明确失败，请先审计，不静默阈值化异常标签。训练缩放采用作者软目标逻辑，验证测试保留原始空间标签。
预检：扫描三划分，文件名配对、重复stem、跨split同ID与文件字节SHA256重复、真实解码/尺寸/标签范围；保存每张图和掩膜文件哈希清单。该机制不证明相邻帧/同患者无泄漏，不检测所有压缩不同但内容相似的重复样本。必须另取视频或患者元数据核对。实际样本数、文件布局、编码及预训练文件未在服务器读取。
内部ColonDB实验与Kvasir+ClinicDB训练后ColonDB外测严格区分。新入口目前只接受同一内部数据集 checkpoint，跨数据集测试会拒绝；原作者旧入口不具有新入口的完整泄漏保护。ETIS/CVC-300若已有独立统一划分可通过变量运行，缺划分则停止；不强制构造。
Synapse与ACDC不适配，因为V1不是原生多分类。无器官顺序或染色改动。

补充：路径常量统一进入 lib/project_paths.py；历史作者数据使用上四级 data/polyp/TrainDataset 和 TestDataset，MATLAB、Jittor也不再默认读取项目内data。旧转换工具不允许输出到公共数据。真实服务器目录及数据内容未核验。Synapse 若其他模型原作者采用18/12则保留，不擅自新划分；PraNet V1不支持该任务，不改动当前Polyp验证流程。
