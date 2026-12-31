# 图文拼装与推理

[文档目录](README.md) · [多输入网络](networks.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/vision.md)

> [使用本地权重](#使用本地权重) · [从本地图片构造记录](#从本地图片构造记录) · [独立编码](#独立编码) · [扩展接口与边界](#扩展接口与边界)

三份配方都回答同一个问题，图片与描述是否相符。样例用八对色块和文字训练、四对验证，适合检查数据、训练和导出流程。实际任务请替换训练集与验证集。

| 目标 | 配方 | 图像走哪条路径 |
| --- | --- | --- |
| 利用同一主干的预训练图文能力 | [原生图文判断](../../recipes/vision-language/model.yaml) | Qwen3.5 视觉编码器和合并层输出图像前缀，接原生多维旋转位置编码与语言主干 |
| 提前计算图片向量 | [图文检索](../../recipes/image-retrieval/model.yaml) | BGE 文本塔与 Qwen3.5 视觉塔分别投影到 64 维，用 InfoNCE 和困难负样本学习匹配关系 |
| 让词元读取图像区域 | [图文融合](../../recipes/vision-fusion/model.yaml) | 文本作查询，图像块作键和值。交叉注意力与文本残差经过门控融合后分类 |

## 使用本地权重

原生配方默认从 `weights/Qwen3.5-2B` 读取完整权重、分词器、模型配置与 `preprocessor_config.json`。后两个配方另用 `weights/bge-small-zh-v1.5`。也可以将 `backbone.path` 和独立视觉分支的 `checkpoint` 指向实际目录。相对路径以声明字段的 YAML 文件为基准。原生分支省略 `checkpoint`，与语言主干共用权重目录。

```bash
puzuo check recipes/vision-language/model.yaml --set backbone.path=/path/to/Qwen3.5-2B
puzuo train recipes/vision-language/model.yaml --set backbone.path=/path/to/Qwen3.5-2B
puzuo evaluate outputs/vision-language/v1 --split validation
puzuo export outputs/vision-language/v1 --verify
```

将上面命令中的运行路径换成训练命令返回的目录。导出的 Puzuo 原生模型包含视觉权重、预处理配置和完整性校验信息，可直接加载。视觉塔固定为冻结状态。原生模式训练语言侧 LoRA 和评分头，独立模式还训练投影与融合层。

## 从本地图片构造记录

```python
import json
from pathlib import Path
from puzuo.media import image_input
from puzuo.inference import DecisionModel

request = {
    "state": {"image": image_input("sample.png"), "caption": "A yellow square."},
    "questions": {
        "relevant": {"type": "matching", "criteria": "The image matches the caption."}
    },
}
record = {**request, "targets": {"relevant": True}}
Path("one.jsonl").write_text(
    json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
)
model = DecisionModel("outputs/vision-language/v1/export", device="cuda:0")
print(model.predict(request)["answers"]["relevant"])
```

图片以 data URI 内嵌。只在调用 `image_input` 的客户端读取路径，推理服务不按请求打开文件或访问网址。输入支持单帧 PNG/JPEG，文件最多 8 MiB、解码后最多 16,777,216 像素。数据集和任务记录包含图片内容，请按原图的访问权限管理。RGB 变换会校正 EXIF 方向，再缩放成固定正方形，长宽比可能变化。Qwen3.5 配方使用 128 像素边长，产生 16 个视觉词元。边长须为 32 的倍数。

在 Web 拼装画布中新建「原生图文」「图文检索」或「图文融合」，点击输入分支调整来源、边长、权重路径和输出方式。选择预设只设置计算图，仍需手动选择主干、匹配任务、损失与数据。推理测试页可点击「图文样例」并附加一张图片。批量请求请在每条记录中提供图片。

## 独立编码

```python
model = DecisionModel("outputs/image-retrieval/v1/export", device="cuda:0")
q = model.embed_tower("q", [request["state"]["caption"]])[0]
d = model.embed_tower("d", [request["state"]["image"]])[0]
print(sum(a * b for a, b in zip(q, d)))
```

点积得到分类前的余弦相似度。原生图文分支同时依赖图片与提示词，不能独立预编码。批内检索损失只在当前进程的微批内挖掘负例，按内嵌图片内容识别重复候选。同一图片经过不同压缩后可能被视为不同候选。

## 扩展接口与边界

在 `components/transforms` 注册预处理器，声明 `modality`、`validate_input` 与 `batch`。在 `components/encoders` 注册同一模态的编码器，实现 `profile`、`load`、`encode` 与 `save`。其中 `profile` 返回可序列化的宽度、词元数和配置，`save` 在分配的目录中写入 `model.safetensors`。可选的 `build` 用于分析参数量。原生图文模式还需声明 `native_backbone` 并提供 `integrate`。

`FeatureStream` 携带 `tokens [B,L,D]`、`mask [B,L]`、模态、可选位置与元数据。新网络块可实现 `forward_streams(streams)` 读取网格坐标，原有接收张量和掩码的块可继续使用。图像内容与文本 ID 单独传递，视觉前缀计入提示词预算。

当前内置模态为文本与静态图像，每个原生输入使用一张图片和一个文本提示。支持独立问题、原生 Puzuo 导出。暂未实现视频、音频、视觉塔微调、图文蒸馏和自由生成。详见[本地验证记录](../../benchmarks/results/vision-h100.json)。
