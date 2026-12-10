# ECESFormer

**融合语义与边缘信息的傣文贝叶经文本行前景分割方法**

ECESFormer 面向傣文贝叶经图像中的文本行前景与背景分割。四阶段 MiT-B5 编码器在各阶段末依次接入 EGA 和 BiMamba。解码器用 MSE 增强最高分辨率的特征，并用 CGA 逐级融合不同层级的特征。

<p align="center">
  <img src="assets/ecesformer-architecture.svg" width="960" alt="ECESFormer architecture with four augmented MiT stages, multi-scale enhancement, progressive CGA fusion, and a binary prediction head">
</p>

## 项目目录

~~~text
ECESFormer-core/
├── assets/ecesformer-architecture.svg   # 四阶段模型结构示意图
├── configs/ecesformer_mit_b5.py         # 模型配置和推理预处理
├── models/ecesformer.py                  # 编码器和解码器接入
├── ecesformer_core.py                    # EGA、BiMamba、MSE 和 CGA 核心算子
├── ecesformer_model.py                   # 已发布导入路径的兼容入口
├── demo.py                             # 核心模块的 CPU 示例
├── infer.py                            # 整网前向检查和单图推理
├── test.py                             # 本地测试集的批量评估
├── requirements.txt                   # 核心模块依赖
└── requirements-model.txt              # 整网运行与评估依赖
~~~

## 环境配置

推荐使用 Python 3.11。单独运行四个模块只需要基础依赖。

~~~sh
python -m pip install -r requirements.txt
python demo.py
~~~

整网使用 MMSegmentation 1.2.2、MMEngine 0.10.7 和完整的 MMCV 2.1.0。以下安装命令对应 PyTorch 2.1.2 + CUDA 11.8。其他环境可参考 [MMCV 安装说明](https://mmcv.readthedocs.io/en/latest/get_started/installation.html)，选择与 PyTorch、CUDA 和操作系统匹配的完整版本。

~~~sh
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-model.txt
python -m pip install --only-binary mmcv mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
~~~

## 数据集与权重

DLLS2025-4 用于傣文贝叶经文本行的像素级二分类。使用自备数据时，可按如下方式组织本地文件。图像和掩膜按文件名匹配，例如 input.png 对应同名掩膜 input.png。掩膜须为单通道 PNG，像素值为 0/1 或 0/255，其中 0 表示背景。

~~~text
data/DLLS2025-4/
├── images/test/
└── masks/test/
weights/
└── ecesformer_mit_b5.pth
~~~

数据集、标注和训练权重由作者单独管理。仓库中的四阶段配置用于模型接入和运行示例。单图推理与批量评估需要使用者提供同一配置下训练得到的 PyTorch state_dict，或者含 state_dict 的检查点。

## 模型配置与运行

[MiT-B5 配置](configs/ecesformer_mit_b5.py)中的各阶段输出宽度为 64、128、320、512，Transformer 块数为 3、6、40、3。双向逐通道卷积核宽为 7。MSE 的三条分支采用 1、2、4 的膨胀率。接入自建 MMSegmentation 工程时，可沿用配置中的模型定义并添加自己的训练数据加载、调度与优化器设置。

快速检查使用合成图像与随机初始化权重，验证整网可输出与原图尺寸一致的二值掩膜。

~~~sh
python infer.py --smoke-test --device cpu
~~~

## 推理与评估

用自备权重导出单图预测。输出为单通道 PNG，前景像素值为 255，背景为 0。

~~~sh
python infer.py --image data/DLLS2025-4/images/test/input.png --checkpoint weights/ecesformer_mit_b5.pth --output outputs/mask.png --device cuda
~~~

批量评估以文本行前景为正类。脚本先对整个测试集累加 TP、TN、FP 和 FN，再计算前景 IoU、Dice 和像素 Acc。

~~~sh
python test.py --images data/DLLS2025-4/images/test --masks data/DLLS2025-4/masks/test --checkpoint weights/ecesformer_mit_b5.pth --output outputs/dlls2025-4.json --device cuda
~~~

如使用 CPU，将命令中的设备设为 cpu。

## 输出文件

~~~text
outputs/
├── mask.png          # 单图的原尺寸二值掩膜
└── dlls2025-4.json   # 样本数、汇总像素计数和三项指标
~~~

批量评估结果文件中的三个指标均以百分比表示。指标分母为零时对应值为 null。

## 引用与许可

使用本仓库的实现时，可引用论文题名《融合语义与边缘信息的傣文贝叶经文本行前景分割方法》，并注明所用的[代码版本](https://github.com/255551/ECESFormer-core/commits/main/)。

代码采用 [Apache License 2.0](LICENSE)。整网接入基于 [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) 的 MiT 与 SegFormer 基础组件。
