# Benchmarks · 基准测试

[Training execution / 训练执行优化](#training-execution--训练执行优化) · [Held-out tasks / 真实任务](#held-out-tasks--真实任务) · [H100 measurements](#h100-measurements) · [Regression checks / 回归对比](#regression-checks--回归对比)

> [!NOTE]
> These historical measurements belong to the revisions, workloads and hardware recorded with each run. To estimate performance for the current release, repeat the relevant workload in your own environment.
>
> 这些历史测量结果只适用于各次记录中的代码、负载与硬件。评估当前版本时，请在目标环境中用实际负载复测。

| Environment · 环境 | PyTorch | Transformers | PEFT |
| --- | --- | --- | --- |
| [Execution trials / 训练执行对照](results/execution-h100.json) | 2.11.0 | 5.12.1 | 0.20.0 |
| [Puzuo 1.0 dependencies / 依赖范围](../pyproject.toml) | ≥2.13, <2.15 | ≥5.25.1, <5.28 | ≥0.21, <0.23 |

For a fair comparison, keep the model, data split, batch size, precision and hardware fixed. Read throughput alongside peak memory, elapsed time and held-out quality.

对照测试应固定模型、数据划分、批量、精度与硬件。比较吞吐时，也要核对峰值显存、总耗时和留出集效果。

## Training execution · 训练执行优化

[Raw trials / 原始记录](results/execution-h100.json) · [Runner / 离线对照脚本](execution.py)

Single H100 80 GB per run, local Qwen3-0.6B, BF16 autocast, seed 17, batch 4, 60 optimizer updates. Each workload ran three times per revision in alternating order. Each column reports the median across three runs. Throughput counts supervised questions per second of training. Peak memory measures PyTorch allocations in GiB. Wall time covers the full command in seconds. Both revisions use identical settings within each workload. These synthetic inputs target specific execution paths and measure no task quality.

| Workload | Questions/s before → after | Change | Peak GiB before → after | Wall s before → after |
| --- | ---: | ---: | ---: | ---: |
| Long, automatic backend | 18.17 → 19.52 | +7.4% | 13.58 → 8.14 | 28.34 → 27.04 |
| Frozen encoder, repeated stream | 100.92 → 122.25 | +21.1% | 1.26 → 1.22 | 12.61 → 11.91 |
| Short, manual SDPA | 25.25 → 23.71 | −6.1% | 3.08 → 2.60 | 22.24 → 22.36 |
| Long, manual SDPA | 18.87 → 16.41 | −13.0% | 13.57 → 10.61 | 27.79 → 28.98 |

以 `97f0d99` 为基线，每组在同一张 H100 上交替运行新旧版本，各三轮。固定训练步数、批量、BF16 和随机种子，数据按构造规则生成。总耗时含进程启动、数据准备、预热、训练、验证和保存。自动组固定批量并显式启用共享前缀，两个版本都选择了变长 FlashAttention。按实际后端打包后，前向词元从 383,608 降至 198,142。冻结编码器组的两条分支使用同一字段和不同投影，记录的输入词元数包含两路逻辑输入。不同文本的双塔不会获得同样的复用收益。

手动 SDPA 的两组都显式启用共享前缀。拆分长分支分别降低了 15.4% 和 21.8% 的峰值分配，吞吐下降。自动调优选择 SDPA 时，只有显存优先才尝试这类部分共享。硬件、序列分布和其他进程会影响结果，正式训练请用自己的批量复测。

The automatic run used variable-length FlashAttention in both revisions. Only the new planner applied its actual packing rules. Both manual SDPA cases traded throughput for lower peak memory. With automatic tuning and SDPA, only the memory objective opts into partial splitting. The graph case used identical text on both branches and separate projections. Results do not predict speedups on distinct tower inputs.

单项计时与完整训练分开统计。H100 上用 CUDA 事件测量两条长度 4096 的因果掩码，预热 10 次，7 轮各 100 次，中位耗时从 512.9 降至 81.9 µs，临时显存峰值从 128 降至 32 MiB。用本地 bge-small-zh-v1.5 的 9 条特征重复读取缓存，9 轮各 300 次，每批中位耗时从 194.1 降至 90.1 µs。

Isolated timings in the JSON cover causal mask construction (2 × 4096, 512.9 → 81.9 µs) and a warm read of nine BGE feature rows (194.1 → 90.1 µs). The following command reproduces the training scenarios only. Set the weights directory to the parent of `Qwen3-0.6B`.

The release snapshots do not include the original baseline `97f0d99`. To run the same scenarios, set `PUZUO_BASELINE` to a separate, compatible Puzuo source tree containing the original reference implementation or your own baseline. A different baseline produces a new comparison. The script uses local weights and requires a new output path.

历史测试使用的 `97f0d99` 未包含在正式发布的源码快照中。将 `PUZUO_BASELINE` 设为单独的、接口兼容的 Puzuo 基线源码目录。换用其他版本可以运行同样的测试场景，结果只代表本次对比。脚本使用本地权重，输出文件需尚未创建。

```bash
before="${PUZUO_BASELINE:?Set PUZUO_BASELINE to a separate Puzuo source directory}"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python benchmarks/execution.py --before "$before" --weights weights \
  --repeat 3 --output /tmp/puzuo-execution.jsonl
```

## Image and text · 图文模型

[H100 verification · 实测记录](results/vision-h100.json) · [Recipes](../docs/en/vision.md) · [图文指南](../docs/zh/vision.md)

Three updates per recipe on eight synthetic pairs, seed 17, fixed 128 × 128 RGB inputs. All three exports agreed with checkpoint decisions on four validation pairs. To check image sensitivity, keep the first validation caption and substitute the image from the third row. The report records the maximum absolute change from `embed(normalize=False)`. These fixtures test execution and cannot establish task quality.

使用本地 Qwen3.5-2B 和 BGE 测试。原生对照使用同一套未微调的 Qwen3.5 权重，比较两个 128 × 128 输入在有效位置的最后一层隐藏状态。位置编码和视觉特征均使用同一图像前缀布局。这里只验证固定输入下的实现和导出一致性。

## Retrieval and reranking · 召回与重排

[Five recipe checks · 五份配方实测](results/retrieval-h100.json) · [Evaluation script · 评测脚本](retrieval.py) · [配方说明](../docs/zh/networks.md#双塔召回与交叉编码器重排)

Run from the repository root after installing Puzuo and exporting the two matching recipes. Pass the actual export directories. Each query competes only against the documents paired with it in the JSONL. Include every candidate with an explicit boolean label and at least one positive per query. The optional reranker reorders the retrieved shortlist. Recall@K and MRR@K include missed positives.

```bash
python benchmarks/retrieval.py outputs/siamese-retrieval/v1/export \
  --reranker outputs/cross-encoder/v1/export \
  --data recipes/siamese-retrieval/validation.jsonl --top-k 3 --k 1
```

With seed 17, four epochs capped at four updates and the batch sizes in each recipe, BGE small Chinese v1.5 ran both matching recipes and Qwen3-0.6B supplied embeddings for TextCNN, GQA and gated fusion. All five passed native export checks. Across three held-out queries and three documents, the retriever placed three correct documents first. Reranking placed zero first after four updates and one first after 48 updates (24 epochs). This tiny fixture checks execution only.

在仓库根目录运行上面的命令，传入实际导出目录。每个查询只在与它配对的文档中排序，每对都需要布尔标签。双塔取前 `--top-k` 个候选，交叉编码器可选，指标按 `--k` 截断。五份配方都通过原生导出校验。三个验证查询的首位命中数分别为双塔 3、重排 0，单独将重排训练延长到 48 步后为 1。该样例仅验证流程。

## Token graphs · 计算图与连续训练

[Measured results · 实测数据](results/networks-h100.json) · [Graph benchmark · 计算图脚本](networks.py) · [配方指南](../docs/zh/networks.md)

On one H100 80 GB, the three original graph recipes ran for four optimizer steps with seed 17, batch size 2 and gradient accumulation 1. Dual towers used BGE small Chinese v1.5, Qwen2.5-0.5B-Instruct, Qwen3-0.6B and Qwen3.5-2B. Cross-model attention used Qwen3-0.6B with frozen Qwen3-1.7B. Hybrid runs used Qwen3-0.6B embeddings and a table extracted from Qwen4-35B-A3B. All seven passed native export verification. Each validation set contains only two or three questions. Use these as execution checks. They cannot establish task quality.

七组实训均通过验证集评估和原生导出验收。Qwen4 只使用词嵌入和兼容分词器。该混合网络额外做了 40 步连续训练和第 16 步断点续训对照，两个过程的逐步损失一致，最终评分网络权重文件的 SHA-256 相同。测试环境中 Qwen3.5 的可选 TileLang 编译工具链冲突，使用了进程级 `FLA_TILELANG=0`。

Run the microbenchmark from the project root with an installed checkout. The benchmark uses frozen Qwen3-0.6B, batch size 8 and equal-length synthetic inputs on two branches. It times forward and backward with a mean squared feature objective, excluding the optimizer, data loading and task heads. Each row reports the median of 35 synchronized samples after six warmups. The memory delta is peak PyTorch allocation above the warmed model and graph, in MiB.

```bash
python benchmarks/networks.py --weights weights --steps 35
```

| Graph | Tokens per stream | Before (ms) | After (ms) | Speedup | Peak delta (MiB), before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual tower | 32 | 44.745 | 21.586 | 2.07× | 8.06 → 13.10 |
| Dual tower | 128 | 46.065 | 21.577 | 2.13× | 32.22 → 52.38 |
| Hybrid | 32 | 55.831 | 26.128 | 2.14× | 23.55 → 19.00 |
| Hybrid | 128 | 141.271 | 35.000 | 4.04× | 93.63 → 75.01 |

The earlier implementation encoded streams separately and ran a Python loop for the selective scan. The new version groups streams and uses a fused Triton scan for compatible CUDA tensors. During training, `training.optimize_for: memory` keeps streams separate to avoid the higher peak from encoder batching. The speedups above apply to the measured graph operations only.

## Offline microbenchmarks · 离线基准

From an installed checkout, put local checkpoints under one weights directory and select the comparisons you need. No downloads are performed. The full command needs two CUDA devices, `Qwen3-0.6B`, `Qwen2.5-0.5B` and `bge-small-zh-v1.5`.

```bash
CUDA_VISIBLE_DEVICES=0,1 python benchmarks/run.py --weights weights \
  --suites accuracy throughput memory shared_prefix feature_cache distributed inference \
  --steps 3 --repeat 10 --output /tmp/puzuo-measurement.json
```

Choose `--suites throughput` to run on one device with only the default checkpoint, or `--device cpu` for a CPU smoke test. Pass `--backbone` to change the default checkpoint subdirectory. Each trial gets a fresh output directory. Cases share an isolated cache, so cold and warm results depend on execution order. Leave enough temporary space for a full checkpoint and export. Results are written incrementally to a new JSON file. Weights and temporary runs are removed.

## Held-out tasks · 真实任务

[Raw results / 两个种子的原始结果](results/quality-h100.json) · [Runner / 复现实验](quality.py)

Each trial uses a single H100 80 GB HBM3, two full epochs of LoRA training, batch size 32, BF16 autocast and a fixed final checkpoint. Seeds 42 and 43 share the same split. Reported scores and training views/s are arithmetic means across seeds. Peak GiB is the higher PyTorch allocated peak. Each SMS or hotel review contributes one view. Each WNUT token contributes a separate question with sentence context.

| Task · backbone | Train / test views | Majority accuracy | Accuracy | Positive F1 | Views/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) · Qwen3-0.6B | 4,054 / 1,085 | 87.28% | 99.35% | 97.45% | 183.46 | 12.95 |
| [ChnSentiCorp hotel](https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/ChnSentiCorp_htl_all) · bge-small-zh-v1.5 | 5,792 / 1,504 | 69.68% | 89.86% | 92.62% | 1,202.91 | 1.42 |
| [WNUT 2017](https://github.com/leondz/emerging_entities_17) binary token detection · Qwen3-0.6B | 9,414 / 4,599 | 91.65% | 94.93% | 66.11% | 141.12 | 21.94 |

For SMS and hotel, skip empty texts and texts over 350 characters, keep the first occurrence after case folding and whitespace normalization, and hold out texts where the integer SHA-256 digest modulo five is zero. The positive classes are spam and positive reviews. For WNUT, remove repeated sentences across the official train and test splits, then select the first 512 train and 256 test sentences in hash order. Map all entity tags to ENT and keep O. Token F1 measures binary detection. Official typed entity spans require a separate evaluation. Use these numbers to reproduce each workload independently. The models and tasks differ across rows.

每次单卡训练两轮，取最终检查点在留出集评测，不用测试集挑选检查点。表中准确率、正类 F1 和训练吞吐是两个随机种子的均值，显存取两次的峰值上限。短信和酒店评论去重后按文本哈希划分，正类分别为垃圾短信和正面评论。WNUT 从官方训练集、测试集分别取 512 和 256 句，每个词元只判断是否属于实体。实体词元平均精确率为 75.74%，召回率为 59.51%。大量非实体词会拉高准确率，分析漏检应关注召回率。这里没有评测实体边界和类别，不能与官方实体级得分直接比较。仅去除了规范化后完全相同的文本，近似重复内容可能仍然存在。

Run from an installed checkout. The optional first download fetches public data only and verifies fixed SHA-256 values. Models are always local. Omit `--download` to require cached files. Use a new result file per run. For one task, append `--cases sms --seeds 42`.

首次加 `--download` 获取并校验公开数据，后续可移除此参数离线复跑。权重目录应包含上表的两个模型子目录。训练产生的临时权重、原始预测与缓存会自动清理，结果文件保留各次的混淆矩阵、数据摘要和资源指标。

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/quality.py --weights weights \
  --data /tmp/puzuo-public-data --download --output /tmp/puzuo-quality.json
```

## Single-pass tagging and stability · 单次编码与稳定性

Use the same WNUT sentences, train/test hashes and two seeds as above. Single-pass runs use bidirectional Qwen3-0.6B and the last subword of each word. Each mini-batch contains sentences. The prompt baseline batches individual decisions. Speed counts supervised words per training second. The number of optimizer updates and input context differ. These are end-to-end comparisons on a shared machine.

| Method | Batch | Steps | Entity recall | Entity F1 | Words/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-word prompt, focal | 32 | 590 | 59.51% | 66.11% | 141.12 | 21.94 |
| [Independent, NLL](results/tagging-h100.json) | 8 | 128 | 13.02% | 21.51% | 845.20 | 2.39 |
| [Independent, class-balanced](results/tagging-balanced-h100.json) | 8 | 128 | 56.25% | 54.39% | 564.85 | 2.39 |
| [CRF, marginal predictions](results/tagging-h100.json) | 8 | 128 | 18.49% | 29.27% | 794.44 | 2.39 |
| [Independent, focal](results/tagging-focal-h100.json) | 4 | 256 | 12.37% | 20.64% | 217.92 | 1.86 |

The CRF and independent runs at batch 8 use an adapter learning rate of 0.00015. The class-balanced run uses only training-set label counts in decoder order and beta 0.9999. The exploratory focal run also changes the batch size and lowers the rate to 0.00005. F1 counts binary entity words. No typed span metric or hard BIO constraints are applied.

在相同的训练集和留出集上，单次编码降低了显存和每词计算成本，但普通交叉熵的实体召回率偏低。按训练集标签数对独立分类损失加权后，平均召回率从 13.02% 提升到 56.25%，平均 F1 从 21.51% 提升到 54.39%，仍低于逐词提示。这里的 F1 衡量词是否属于实体。两种输入方式的上下文与优化步数不同，小批次实验还调整了学习率，不能单独归因于某个因素。现有逐词提示配方保留，建议在自己的验证集上比较后再切换。

[Qwen3-4B stability run](results/endurance-h100.json) uses the SMS split, seed 42, LoRA, batch 8 and two epochs. All 1,014 steps had finite loss and gradient norm. Checkpoints were recorded at steps 250, 500, 750, 1,000 and 1,014. The default retention limit applies. Allocated memory sampled every 100 steps stayed at 8,640,629,760 bytes. Peak allocation reached 16.97 GiB. The run recorded 50 loss spikes. Mean loss over the first 100 steps was 0.530 and over steps 901–1,000 was 0.066. Test accuracy was 99.26% with 97.12% spam F1.

4B 实验覆盖 8,108 个训练样本位置和 1,085 条留出短信。每步检查损失和梯度范数，每 100 步记录一次显存。测试集误报 5 条、漏报 3 条。单次短文本训练可发现非有限值和持续显存增长等问题，长上下文、多机和长时间运行仍需要单独验证。

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/quality.py --weights weights \
  --data /tmp/puzuo-public-data --download --cases wnut-independent wnut-crf wnut-focal wnut-balanced \
  --output /tmp/puzuo-tagging.json
CUDA_VISIBLE_DEVICES=0 python benchmarks/quality.py --weights weights \
  --data /tmp/puzuo-public-data --download --cases endurance --seeds 42 \
  --output /tmp/puzuo-endurance.json
```

## H100 measurements

[Long-input prefix sharing](../.github/assets/puzuo-prefix.svg) · [长输入前缀共享示意图](../.github/assets/zh-CN/puzuo-prefix.svg)

[Raw measurements](results/h100.json) include Python, CUDA, dependency versions, code digest, per-rank peaks, trial overrides, validation results and latency samples. The tests used H100 80 GB HBM3 GPUs, CUDA 13.0, PyTorch 2.11.0 and Transformers 5.12.1. A single device was used except for DDP. Training rates use the trainer's question views divided by training time. Wall time includes process startup, preparation, validation and saving, excluding separate export and inference. Peak memory is PyTorch allocated memory on the busiest rank.

| Case | Views | Views/s | Forward tokens | Peak MiB | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 LoRA, mean, linear | 9 | 3.46 | 615 | 1,372 | 13.18 |
| Last token | 9 | 3.32 | 624 | 1,372 | 10.97 |
| MLP | 9 | 3.37 | 615 | 1,374 | 10.98 |
| Qwen2.5 | 9 | 3.17 | 615 | 1,158 | 12.77 |
| BGE | 9 | 10.80 | 552 | 126 | 7.91 |
| Microbatch 3 | 9 | 5.84 | 615 | 1,385 | 9.93 |
| BF16 autocast | 9 | 3.08 | 615 | 1,385 | 11.97 |
| Full tuning | 9 | 4.63 | 615 | 10,352 | 15.28 |
| Frozen MLP, cold | 9 | 45.59 | 0 | 1,177 | 9.48 |
| Frozen MLP, warm | 9 | 22.07 | 0 | 69 | 7.55 |
| Long input | 9 | 5.70 | 4,203 | 1,628 | 10.50 |
| Long input, shared | 9 | 6.35 | 1,569 | 1,426 | 10.23 |
| Single GPU | 6 | 2.91 | 409 | 1,371 | 10.33 |
| DDP, two GPUs | 6 | 4.11 | 403 | 1,678 | 21.08 |

- **Quality.** The [fixture](../data/example) has three training records and one validation record with one question per type. Baseline validation accuracy was 1/1 for binary, 0/1 for choice and 0/1 for ordinal scoring. These are functional checks. A defensible model ranking requires independent held-out data and multiple seeds.
- **Compute.** The ordinary cases use three views per update. The distributed pair uses two globally, with different sampler orders. In the shared-prefix pair each material is repeated 24 times to expose redundant work. All three batches packed. Forward tokens fell by 62.7%. In the [initial run](results/h100-initial.json) this same pair measured 5.54 and 4.69 views/s. That first run used the recipe's default accumulation for the ordinary baseline. Short runs include kernel warm-up and scheduling noise. Remeasure on representative lengths and devices.
- **Caching.** Frozen training times exclude extracting features. The cold and warm feature stages took about 1.45 s and 0.00034 s. Forward token counts in the table refer to the head training stage.
- **Inference.** After two warm-up calls per batch size, ten synchronized calls with [three questions per request](../recipes/multi-task/request.json) measured 17.48 ms median batch latency and 57.62 requests/s for batch one, 20.33 ms and 201.78 requests/s for batch four. This measures local `predict_batch` including tokenization. HTTP transport and queueing are excluded.

## 如何解读

上表使用实际本地权重与仓库示例。普通训练每次更新处理 3 个问题视图，单双卡对照组每次处理 2 个。前向 token、峰值显存、训练吞吐和含启动开销的耗时分开统计。冻结主干的特征提取单独计时。共享前缀两轮都减少了前向计算量，但实测吞吐变化方向不同。三步短跑适合检查功能和资源开销，单条验证材料无法支持质量排名。请用自己的数据和硬件重复测量。

## Regression checks · 回归对比

```bash
python benchmarks/compare.py benchmarks/results/h100.json /tmp/puzuo-measurement.json \
  --cases baseline batch3 bf16 --slowdown 0.20 --memory-growth 0.10 --quality-drop 0.01
```

The default tolerances above are starting points. Use matched hardware, software, checkpoints, data and load. The comparison rejects mismatched devices, settings, view counts, token counts or trainable parameter counts. It compares training throughput, peak allocated memory, median inference latency and validation metrics present in the reference. Quality uses absolute differences. A regression exits with 1, an incompatible workload with 2. Rerun noisy measurements before attributing a change to the code.

请在同样的设备、软件、权重、数据和负载下复测。默认容差为吞吐或延迟变化 20%、显存增加 10%、质量指标绝对变化 0.01。若只跑部分组合，请用 `--cases` 选取对应条目。程序会逐项输出基线、实测值和阈值。超过阈值返回 1，工作量或设备不一致返回 2。短训练容易受预热影响，建议重复测量确认。
