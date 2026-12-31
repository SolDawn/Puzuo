# 双塔、多输入与混合网络

[文档目录](README.md) · [图文模型](vision.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/networks.md)

> [重复与共享](#重复与共享) · [输入与交互规则](#输入与交互规则) · [独立生成向量](#独立生成向量) · [双塔召回与交叉编码器重排](#双塔召回与交叉编码器重排) · [扩展与限制](#扩展与限制) · [单独提取词嵌入](#单独提取词嵌入) · [性能选择](#性能选择)

使用顶层 `network` 将多路文本独立编码，在词元级别交互，再把一个输出交给 `readout → projector → head`。没有声明 `network` 的配方沿用原有取层和融合流程。

| 想验证的能力 | 可运行配方 | 数据如何流动 |
| --- | --- | --- |
| 独立编码与匹配 | [双塔](../../recipes/dual-tower/model.yaml) | `state.query` 和 `state.document` 共享主干和投影，各自池化成 64 维向量，计算余弦相似度后做二分类 |
| 两个模型之间的交互 | [跨模型](../../recipes/cross-model/model.yaml) | 主干编码问题，辅助主干编码材料。分别投影为 128 和 192 维，交叉注意力输出 128 维 |
| 自定义主分支和旁路 | [混合网络](../../recipes/hybrid/model.yaml) | 材料经过十层混合网络，问题从旁路参与交叉注意力，最后接注意力池化和自定义输出网络 |

从仓库根目录运行。主干默认读取 `weights/Qwen3-0.6B`，跨模型示例另需 `weights/Qwen3-1.7B`。其他路径请修改基础配方的 `backbone.path` 和跨模型配方的 `features.backbones`。

```bash
puzuo check recipes/hybrid/model.yaml
puzuo analyze recipes/hybrid/model.yaml
puzuo dashboard
```

在配方编辑器的主干编码区点击「多输入与自定义网络」，从单路、双塔、交叉注意力或混合网络开始。点击节点编辑参数和上游连接，用「输出」选择读出来源。预设只加入计算图，双塔预设用问题和材料做拼接。要独立导出两路向量，请用上表的双塔配方。混合预设需自行选择冻结主干。遇到冲突时，按诊断修改草稿，再执行完整检查。

## 重复与共享

下面是混合配方中定义网络的部分。

```yaml
tuner: frozen
network:
  inputs:
    - {id: text, source: state, encoder: embedding}
    - {id: context, source: question, encoder: embedding}
  nodes:
    - {id: tokens, from: text, block: {name: project, width: 64}}
    - {id: memory, from: context, share: tokens}
    - {id: self_attention, from: tokens, block: transformer, repeat: 4}
    - {id: scan, from: self_attention, block: mamba, repeat: 2}
    - {id: experts, from: scan, block: moe, repeat: 4}
    - {id: interaction, from: [experts, memory], block: cross-attention}
  output: interaction
readout: attention-pooling
projector: [rmsnorm, {name: residual, hidden_size: 32}]
head: {name: mlp, hidden_size: 32}
```

- `repeat: 4` 顺序执行四个同类型的单输入块，默认每层独立初始化和训练。可重复 1 至 128 次。多次重复时加 `tie: true` 可复用同一套参数，输入输出宽度必须相等。
- `share: tokens` 让另一路数据复用整个投影栈，要求对应输入宽度相同。两个分支各自计算，保留各自的词元和掩码。
- `from` 按节点名连线，支持分叉、汇合、残差与前向引用。所有节点都必须能到达唯一的 `output`。重复名称、缺失引用、环和断开的分支会报错。

## 输入与交互规则

`source` 支持渲染后的 `prompt`、原材料 `state`、单个字段 `state.<key>`、带选项且材料留空的问题 `question` 和指令 `instructions`。各路独立分词，所有输入的总长度受配方的词元预算限制。多个 `main` 输入共享同一主干。`aux.0` 指向 `features.backbones` 第一项，辅助主干冻结，要求分词器的词元 ID 兼容。`embedding` 使用主干词嵌入和正弦位置编码，跳过主干编码层，默认仍加载和导出主干，也可以先单独提取词嵌入。没有 `main` 时要设 `tuner: frozen`。

| 网络块 | 规则 |
| --- | --- |
| `project`、`pool` | 改变通道宽度，或用 mean、max、last 压缩到一个有效位置 |
| `add`、`product`、`cosine`、`concat` | 要求词元位置对齐。来自不同文本的分支可以先分别池化。仅 concat 允许宽度不同 |
| `stack` | 等宽序列首尾相接，按样本移除中间的填充位置 |
| `transformer`、`cross-attention` | 双向自注意力，或由第一路查询第二路的键和值。查询宽度要能整除头数，第二路可不同长、不同宽 |
| `mamba`、`moe` | 因果卷积和选择性状态空间扫描，或逐词元 top-k 专家路由。专家数必须大于等于 top_k |
| `rope` | 按位置旋转相邻通道对，宽度须为偶数。只需旋转注意力中的 Q/K 时使用 `gqa` 内置的 `rope: true` |
| `gqa`、`swiglu`、`gqa-block` | [分组查询编码器](../../recipes/gqa-encoder/model.yaml) 将注意力和门控前馈层作为一个单元重复三次。宽度须能被 `heads` 整除，`heads` 须能被 `kv_heads` 整除。启用 RoPE 时每头宽度为偶数 |
| `conv1d` | [TextCNN](../../recipes/textcnn/model.yaml) 并行使用 3、5、7 三种卷积核，分别最大池化后拼接。可设 `dilation`、`depthwise`、`causal` |
| `gated-fusion` | [局部与全局特征融合](../../recipes/gated-fusion/model.yaml) 在两条等宽、对齐的分支间逐通道学习混合比例。不同文本须先分别池化 |

## 独立生成向量

将下面路径替换为双塔配方实际导出目录。`embed_tower` 只计算指定节点所依赖的单路原始文本，默认做 L2 归一化。已渲染的 prompt、question 和交互后的多路节点不适用。

```python
from puzuo.inference import DecisionModel

model = DecisionModel("outputs/dual-tower/v1/export", device="cpu")
q = model.embed_tower("q", ["How do I return an order?"])[0]
docs = model.embed_tower("d", ["Return policy", "Payment options"])
similarities = [sum(x * y for x, y in zip(q, d)) for d in docs]
```

点积是分类头之前的余弦分数。双塔样例使用有标签的文本对训练，样本只用于跑通流程。检索质量需要在实际语料上单独评测。

<a id="retrieval"></a>

## 双塔召回与交叉编码器重排

[双塔检索](../../recipes/siamese-retrieval/model.yaml)和[交叉编码器](../../recipes/cross-encoder/model.yaml)共用一组中文问答匹配数据。前者可以离线编码文档，用上面的 `embed_tower` 计算候选分数。后者将查询和候选一起编码，可按 `answers.relevant.probability` 对候选重新排序。两份配方各自训练、导出。

```bash
puzuo train recipes/siamese-retrieval/model.yaml --set backbone.path=/path/to/bge-small-zh-v1.5
puzuo train recipes/cross-encoder/model.yaml --set backbone.path=/path/to/bge-small-zh-v1.5
```

在画布上选择「双塔检索」只会添加计算图。手动选择 `types: [matching]`，在每条记录中提供 `state.query`、`state.document` 和布尔标签。保留一个逐题损失，例如 `nll`，再按需加下面任一项。默认从融合前的 `q` 和 `d` 节点取向量，可通过各损失的 `query` 和 `document` 参数改名。两塔须来自不同的原始文本，输出等宽。

| 训练目标 | 计算方式 |
| --- | --- |
| `info-nce` | 按 `temperature` 缩放余弦分数，最大化所有已知正例的总概率。`symmetric: true` 同时计算文档到查询的方向 |
| `hard-negative` | 为每个正例选择最相似的 `top_k` 个非正例文档，惩罚低于 `margin` 的分差 |
| `pair-contrastive` | 将正例余弦分数拉向 1，对超过 `margin` 的显式负例施加平方惩罚 |

前两项目标只在单卡本次微批内比较，`training.batch_size` 至少为 2。梯度累积和增加显卡数量都不会扩大候选池。按截断后去掉填充的词元序列去重，排除同一查询在本批出现的所有已知正例。未标注的相关文档仍可能被当成负例。没有可用负例时这两项贡献为零。评估中的 `matching` 指标衡量二分类，召回质量可用[检索评测脚本](../../benchmarks/README.md#retrieval-and-reranking--召回与重排)计算 Recall@K 和 MRR@K。

## 扩展与限制

在 [components/blocks](../../components/blocks) 下新增 Python 文件即可注册保持宽度的单输入块。默认 `arity=1`、`shape="same"`。`build` 返回的模块接收一组 `[B,L,H]` 张量和对应的 `[B,L]` 布尔掩码，输出同样的一对张量，True 表示有效位置。保持右侧填充。更多形状规则见[内置实现](../../components/blocks/standard.py)和[组件开发](components.md)。

```python
class TokenNorm:
    interface_version = 1
    parameters = {}

    def build(self, widths, options):
        from torch import nn

        class Norm(nn.LayerNorm):
            def forward(self, xs, masks):
                return super().forward(xs[0]), masks[0]

        return Norm(widths[0])


COMPONENTS = {"token-norm": TokenNorm}
```

当前支持独立问题布局、因果或双向主干注意力和按问题池化，使用 Puzuo 原生导出。不能同时配置 `features.layers`、`features.fusion`、前缀打包、逐候选读出或序列解码器。图内可训练层需要逐批计算，冻结主干也不会复用旧的池化特征缓存。分析报告的 `memory_bytes.graph_outputs` 按训练数据中各输入的最大长度、节点宽度和执行次数估算节点输出。共享参数的重复调用分别计入。算子内部临时缓冲区及反向保存的张量还需用实际批量测量。

## 单独提取词嵌入

如果每路都使用 `encoder: embedding`，可以先从本地浮点 safetensors 提取冻结词表。命令只读取含词嵌入的分片和本地分词器，输出到新目录。原权重保持不变。Qwen4 MoE 需自带 `tokenizer-compat/`，仅复用输入词嵌入，不执行其 MoE、视觉或语言建模层。

```bash
puzuo extract-embeddings weights/Qwen4-35B-A3B --output weights/qwen4-table
puzuo check recipes/hybrid/model.yaml --set backbone.path=weights/qwen4-table
puzuo train recipes/hybrid/model.yaml --set backbone.path=weights/qwen4-table
```

`token_table` 配合 `tuner: frozen` 使用，训练更新计算图和评分头。不能用它作为上下文编码器、辅助主干或语言模型输出初始化来源。输出目录可供多次训练使用。Puzuo 原生导出包含词表和分词器。

## 性能选择

- 同一编码器的多路输入按长度分组，每组最多四路，最长一路不超过最短一路的 1.25 倍。每条样本的注意力范围独立。显存紧张时设 `training.optimize_for: memory`，训练会逐路调用编码器。
- Mamba 在安装 Triton 的 CUDA 环境中可以融合正反向扫描，适用于内部宽度能被 8 整除且 `state_size` 为 4、8、16 或 32 的常用配置。其他形状与 CPU 使用 PyTorch 参考实现。
- 使用 FLA 的环境若出现 TileLang 的 CUDA 头文件版本冲突，可仅为该次命令设置 `FLA_TILELANG=0`。详见[实测条件](../../benchmarks/README.md)。

同一批中，对同一文本字段使用同一编码器的多路输入，如果分词结果和长度完全相同、编码器处于评估模式且输入仍在 CPU 上，框架只编码一次。各路投影与后续计算仍独立执行。使用训练模式的编码器保留各路独立的随机行为。
