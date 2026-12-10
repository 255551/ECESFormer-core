# ECESFormer

ECESFormer 面向傣文贝叶经图像的文本行前景分割。仓库提供 EGA、BiMamba、MSE 和 CGA 的 PyTorch 实现，以及与论文架构图对应的四阶段 MiT-B5 接入示例。

~~~mermaid
flowchart LR
    Input["输入图像"] --> Encoder["MiT-B5 四阶段编码器<br/>各阶段末接入 EGA → BiMamba"]
    Encoder --> MSE["最高分辨率特征 → MSE"]
    Encoder --> Proj["其余三层特征 → 投影并对齐"]
    MSE --> CGA["逐级 CGA 融合"]
    Proj --> CGA
    MSE --> Head["拼接 → 分类头"]
    CGA --> Head
    Head --> Mask["文本行前景掩膜"]
~~~

| 模块 | 在网络中的位置 | 主要操作 |
| --- | --- | --- |
| EGA | 每个编码阶段的 Transformer 块之后 | 融合背景、边界和高频引导信息 |
| BiMamba | 每个 EGA 之后 | 将特征按行优先展平，通过正、反向逐通道卷积与门控混合后还原空间布局 |
| MSE | 解码器最高分辨率的投影特征 | 用膨胀率为 1、2、4 的三路分组卷积提取多尺度特征 |
| CGA | 解码器相邻层级的融合位置 | 用空间、通道和像素注意力对已对齐的特征进行加权融合 |

## 运行核心模块

在 Python 3.11 环境中执行以下命令。示例用随机张量在 CPU 上验证四个模块的输入与输出。

~~~sh
python -m pip install -r requirements.txt
python demo.py
~~~

## 运行四阶段模型

整网接入依赖 MMSegmentation 1.2.2、MMEngine 0.10.7 和 **完整的 MMCV 2.1.0**。请按 PyTorch 版本和系统选择 [MMCV 安装方式](https://mmcv.readthedocs.io/en/latest/get_started/installation.html)。以下是 PyTorch 2.1.2 + CUDA 11.8 的安装示例。CPU 环境可参照 [MMSegmentation 安装说明](https://mmsegmentation.readthedocs.io/en/latest/get_started.html#install-on-cpu-only-platforms) 安装对应的完整 MMCV。

~~~sh
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-model.txt
python -m pip install --only-binary mmcv mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
python infer.py --smoke-test --device cpu
~~~

整网检查使用一幅合成图像和随机初始化，验证输出能恢复为输入图像大小。四阶段通道数为 64、128、320 和 512，Transformer 块数为 3、6、40 和 3，每个阶段结束后接入一组 EGA 和 BiMamba。模型和预处理参数见 [MiT-B5 配置](configs/ecesformer_mit_b5.py)。

如果已有该配置训练得到的权重，可运行单图推理。权重应为 PyTorch state_dict 或包含 state_dict 的检查点。输出为单通道 PNG，背景为 0，文本行前景为 255。

~~~sh
python infer.py --image input.png --checkpoint model.pth --output outputs/mask.png --device cuda
~~~

## 发布内容

| 文件 | 用途 |
| --- | --- |
| [ecesformer_core.py](ecesformer_core.py) | 四个核心模块及辅助算子 |
| [ecesformer_model.py](ecesformer_model.py) | MiT 编码器和解码器接入 |
| [configs/ecesformer_mit_b5.py](configs/ecesformer_mit_b5.py) | 四阶段模型与推理预处理 |
| [demo.py](demo.py) | 核心模块的 CPU 前向示例 |
| [infer.py](infer.py) | 整网检查和单图掩膜导出 |

核心算子取自归档复现实现，整网配置用于展示四阶段扩展结构。论文实验指标对应其各自的评估记录。此仓库发布方法核心与接入示例，DLLS2025-4 图像及标注、训练权重和完整训练工程由作者单独管理。

代码采用 [Apache License 2.0](LICENSE)。架构接入使用 [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) 的 MiT 和 SegFormer 基础组件。
