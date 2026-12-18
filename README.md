# Project 4: NumPy 图文编码与检索

本项目使用纯 NumPy 从零实现 OpenCLIP ViT-B-32 多模态模型，完成图像编码、文本编码、图文相似度与对称对比损失，实现「以文搜图」与「以图搜文」的跨模态检索。基于课程提供的完整微调权重，无需 GPU、无需联网，直接对权重做前向推理并用教师 FP32 参考特征核对数值正确性。

## 环境依赖

- Python 3.9 或更高版本
- NumPy
- Pillow

如未安装依赖，请先运行：

```bash
python -m pip install -r requirements.txt
```

## 文件说明

- `image_encoder.py`：图像编码器。实现 Patch 分块、多头注意力拆分、Q/K/V 与注意力、Transformer 块、Patch 投影 + CLS + 位置编码、最终编码与 L2 单位化（TODO-01～06）。图像部分复用了已完成并通过 P1 检查的实现。
- `text_encoder.py`：文本编码器。实现因果（causal）文本编码与 EOT 池化（TODO-07），输出单位化的 `[B,512]` 句向量。
- `clip.py`：CLIP 顶层封装。实现图文相似度矩阵与对称对比损失（TODO-08、TODO-09），并提供编码、检索与排序接口。

本仓库仅包含本人填写的三个核心代码文件。运行还需课程发放的学生包中的 `openclip.npz`（完整图像与文本权重）、`helpers.py`、`preprocess_image.py`、`preprocess_text.py`、`test.py` 及 `demo_data/`（十案例图片与教师参考特征）。

## 如何复现结果

将上述三个文件覆盖到课程学生版包的同名位置，在 README 所在目录运行以下命令（推荐 Python 3.9+，无 GPU 要求）：

1. 完整检查（对照教师 FP32 参考 + 10 个检索案例）：

```bash
python -B test.py --check
```

1. 文搜图：

```bash
python -B test.py --text "a panda"
```

1. 图搜文：

```bash
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

1. 交互模式（输入 `q` 退出）：

```bash
python -B test.py --interactive
```

`--check` 通过时输出 `PASS: image/text embeddings agree with teacher FP32 reference`、对称 loss 为正有限值，以及 `Passed 10/10 curated examples`。

## 贡献说明

本项目代码由本人参照课程学生版要求独立完成（图像部分复用已通过的 P1 实现，文本编码、相似度与对比损失为本项目新填），AI 辅助查找函数及报告填写。项目链接：<https://github.com/l1r2z3/Python-Final-Project>
