# Dual towers, multiple inputs and hybrid networks

[Documentation](README.md) · [Image–text models](vision.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/networks.md)

> [Repetition and sharing](#repetition-and-sharing) · [Inputs and interactions](#inputs-and-interactions) · [Encode one tower](#encode-one-tower) · [Retrieval and reranking](#retrieval-and-reranking) · [Extension and limits](#extension-and-limits) · [Extract embeddings](#extract-embeddings) · [Performance](#performance)

Use a top-level `network` to encode text streams separately, interact at token level and send one result to `readout → projector → head`. Without this field, layer selection and fusion work as before.

| Goal | Runnable recipe | Data flow |
| --- | --- | --- |
| Encode independently and match | [Dual tower](../../recipes/dual-tower/model.yaml) | Share the backbone and projection across `state.query` and `state.document`, pool each to 64 dimensions and classify their cosine score |
| Interact across models | [Cross-model](../../recipes/cross-model/model.yaml) | Project questions from the main encoder to 128 dimensions and material from another encoder to 192. Cross-attention returns 128 dimensions |
| Build a hybrid stack | [Hybrid](../../recipes/hybrid/model.yaml) | Run material through ten blocks and attend to the question, then use attention pooling and a custom output network |

Run from the repository root. The default checkpoint is `weights/Qwen3-0.6B`. Cross-model also needs `weights/Qwen3-1.7B`. To use other paths, edit `backbone.path` in the base recipe and `features.backbones` in the cross-model recipe.

```bash
puzuo check recipes/hybrid/model.yaml
puzuo analyze recipes/hybrid/model.yaml
puzuo dashboard
```

In the recipe editor, open **Multi-input & custom network** in the backbone section. Choose a single stream, dual tower, cross-attention or hybrid preset. Click a node to edit parameters and connections. Choose **Output** to set the readout source. Presets only insert the graph. The dual preset concatenates pooled question and material features. For separate query and document vectors, use the dual-tower recipe above. Select a frozen backbone for the hybrid preset. Review diagnostics, edit the draft and run a full check.

## Repetition and sharing

The hybrid recipe defines the following network.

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

- `repeat: 4` runs four independently initialized copies of a unary block in sequence. The allowed range is 1–128. Set `tie: true` with multiple repetitions to reuse weights when input and output widths match.
- `share: tokens` applies the entire projection stack to another stream with matching input widths. Each branch retains its own tokens and mask.
- Wire nodes by ID with `from`. Branches, joins, residuals and forward references are supported. All paths must reach the single `output`. Duplicate IDs, missing references, cycles and disconnected branches fail validation.

## Inputs and interactions

Choose a rendered `prompt`, raw material `state`, a field `state.<key>`, a rendered `question` with options and empty material, or `instructions`. Streams are tokenized separately and their total length must fit the token budget. All `main` inputs share the same backbone. `aux.0` selects the first checkpoint in `features.backbones`. Auxiliary models are frozen and require compatible token IDs. `embedding` uses the main embedding table and sinusoidal positions, skipping the encoder blocks. The backbone is still loaded and exported unless you extract its embedding table first. Without a `main` stream, set `tuner: frozen`.

| Blocks | Rules |
| --- | --- |
| `project`, `pool` | Change width or reduce valid tokens to one position with mean, max or last |
| `add`, `product`, `cosine`, `concat` | Align token axes. Pool first for independent texts. Only concat allows different widths |
| `stack` | Append equal-width sequences and compact valid tokens in each row |
| `transformer`, `cross-attention` | Bidirectional self-attention or queries from the first input and keys and values from the second. Head count must divide query width. The second input may differ in length and width |
| `mamba`, `moe` | Causal convolution and selective state-space scan, or sparse per-token routing with top_k at most the number of experts |
| `rope` | Rotate adjacent channel pairs by position. Requires even width. Use the built-in `rope: true` in GQA to rotate only Q/K |
| `gqa`, `swiglu`, `gqa-block` | The [GQA encoder](../../recipes/gqa-encoder/model.yaml) repeats attention and a gated feed-forward block three times. Width must divide evenly across heads and heads across KV heads. Rotary attention requires even head width |
| `conv1d` | [TextCNN](../../recipes/textcnn/model.yaml) concatenates max-pooled outputs from kernels of size 3, 5 and 7. Supports dilation, depthwise and causal modes |
| `gated-fusion` | [Local and global branches](../../recipes/gated-fusion/model.yaml) learn a channel-wise interpolation between two aligned, equal-width streams. Pool different texts first |

## Encode one tower

Use the export directory from the dual-tower run. `embed_tower` computes only the ancestors of a node with one raw text input and L2-normalizes by default. Rendered prompts, questions and multi-stream joins are ineligible.

```python
from puzuo.inference import DecisionModel

model = DecisionModel("outputs/dual-tower/v1/export", device="cpu")
q = model.embed_tower("q", ["How do I return an order?"])[0]
docs = model.embed_tower("d", ["Return policy", "Payment options"])
similarities = [sum(x * y for x, y in zip(q, d)) for d in docs]
```

These dot products give cosine scores before classification. The recipe trains on labeled pairs. Measure retrieval quality separately on a representative corpus.

<a id="retrieval"></a>

## Retrieval and reranking

[Siamese retrieval](../../recipes/siamese-retrieval/model.yaml) and the [cross-encoder](../../recipes/cross-encoder/model.yaml) share Chinese matching pairs. Use the first export to precompute document vectors and retrieve by cosine with `embed_tower`. Train and export the second separately to jointly encode each shortlisted pair and rerank by `answers.relevant.probability`.

```bash
puzuo train recipes/siamese-retrieval/model.yaml --set backbone.path=/path/to/bge-small-zh-v1.5
puzuo train recipes/cross-encoder/model.yaml --set backbone.path=/path/to/bge-small-zh-v1.5
```

The retrieval preset adds only the graph. Select `types: [matching]` and supply `state.query`, `state.document` and a boolean target per pair. Keep a per-question objective such as `nll` and add any of the following. Each loss reads independent equal-width towers before interaction, named `q` and `d` by default. Override the node names with `query` and `document`.

| Objective | Behavior |
| --- | --- |
| `info-nce` | Divide cosine logits by `temperature` and maximize the summed probability of all known positives. Set `symmetric: true` to include document-to-query retrieval |
| `hard-negative` | Mine the closest `top_k` nonpositive documents per positive and penalize score gaps below `margin` |
| `pair-contrastive` | Pull matches toward cosine 1 and apply a squared penalty to labeled negatives above `margin` |

Use `training.batch_size` of at least 2 for the first two objectives. The candidate pool is local to each microbatch and rank, independent of gradient accumulation. Candidates are deduplicated by truncated, unpadded token IDs. All known positives in that batch are excluded from negatives. Unlabeled relevant documents can still become false negatives. Directions with no available negative contribute zero. The matching report measures binary classification. Use the [retrieval benchmark](../../benchmarks/README.md) to compute Recall@K and MRR@K on labeled candidates.

## Extension and limits

Register a width-preserving unary block in a Python file under [components/blocks](../../components/blocks). Defaults are `arity=1` and `shape="same"`. The module returned by `build` receives tuples of tensors `[B,L,H]` and boolean masks `[B,L]`, returning one tensor and one mask. True means valid. Keep sequences right-padded. See the [built-in blocks](../../components/blocks/standard.py) and [component guide](components.md).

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

Graphs support independent questions, causal or bidirectional backbones, per-question pooling and native Puzuo exports. Omit `features.layers`, `features.fusion`, prefix packing, candidate readouts and sequence decoders. Graphs bypass the pooled feature cache even for frozen backbones. Peak estimates include `memory_bytes.graph_outputs`, the estimated FP32 node outputs at observed maximum stream lengths, including repeated calls with shared parameters. Block workspaces and tensors saved for backward can add further memory. Profile your actual batch size and stream lengths.

## Extract embeddings

For all-embedding graphs, extract the input table from local floating-point safetensors. Only the shard containing the table and the local tokenizer are needed. The command writes a new directory and leaves the source intact. Qwen4 MoE requires its bundled `tokenizer-compat/` directory. This reuses the input embeddings only, skipping the MoE, vision and language modeling layers.

```bash
puzuo extract-embeddings weights/Qwen4-35B-A3B --output weights/qwen4-table
puzuo check recipes/hybrid/model.yaml --set backbone.path=weights/qwen4-table
puzuo train recipes/hybrid/model.yaml --set backbone.path=weights/qwen4-table
```

Use `token_table` with `tuner: frozen` and `encoder: embedding` on all streams. Train the graph and task heads. The table cannot serve as a contextual encoder, auxiliary model or LM head initializer. Native exports include the table and tokenizer.

## Performance

- Streams using the same encoder share a batch of up to four streams when the longest length is at most 1.25 times the shortest. Each sequence retains its own attention context. Use `training.optimize_for: memory` to schedule one stream at a time during training.
- With Triton on CUDA, Mamba can fuse forward and backward scans for inner widths divisible by eight and `state_size` of 4, 8, 16 or 32. CPU and other shapes use the PyTorch reference.
- On FLA installations with incompatible TileLang CUDA headers, set `FLA_TILELANG=0` for the affected command. See the [benchmark notes](../../benchmarks/README.md).

Multiple branches reading the same text field through the same encoder can share one encoding when the encoder is in evaluation mode and the CPU token IDs and lengths match exactly. Each branch keeps its own downstream projections. Training-mode encoders retain independent stochastic behavior.
