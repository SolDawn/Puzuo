"""Public slots shared by recipe parsing, discovery, execution and packaging."""

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Slot:
    group: str
    field: str
    zh: str
    en: str
    section: str
    methods: tuple[str, ...] = ()
    stages: tuple[str, ...] = ()
    default: str | None = None
    multiple: bool = False
    extension: bool = True
    suffix: str = ".py"
    interface_version: int = 1

    @property
    def kind(self):
        return {"losses": "loss", "labels": "labels"}.get(self.group, self.group[:-1])

    @property
    def public(self):
        return "types" if self.group == "tasks" else self.group


SLOTS = (
    Slot(
        "backbones",
        "backbone.adapter",
        "主干",
        "Backbones",
        "model",
        ("config", "profile", "load", "forward_hidden", "validate"),
        ("features", "runtime"),
        extension=False,
    ),
    Slot(
        "readouts",
        "readout",
        "读出",
        "Readouts",
        "model",
        stages=("preparation", "features", "runtime"),
        extension=False,
    ),
    Slot(
        "fusions",
        "features.fusion",
        "特征融合",
        "Feature fusion",
        "model",
        ("build",),
        ("runtime",),
    ),
    Slot(
        "transforms",
        "network.inputs.transform",
        "输入预处理",
        "Input transforms",
        "model",
        ("validate_input", "batch"),
        ("preparation", "features", "runtime"),
        multiple=True,
    ),
    Slot(
        "encoders",
        "network.inputs.encoder",
        "模态编码器",
        "Modality encoders",
        "model",
        ("profile", "load", "encode", "save"),
        ("features", "runtime"),
        multiple=True,
    ),
    Slot(
        "blocks",
        "network.nodes",
        "网络块",
        "Network blocks",
        "model",
        ("build",),
        ("runtime",),
        multiple=True,
    ),
    Slot(
        "projectors",
        "projector",
        "特征变换",
        "Projectors",
        "model",
        ("build",),
        ("runtime",),
        multiple=True,
    ),
    Slot(
        "decoders",
        "decoder",
        "序列解码",
        "Sequence decoder",
        "model",
        ("build",),
        ("preparation", "features", "runtime"),
    ),
    Slot(
        "heads",
        "head",
        "评分头",
        "Scoring heads",
        "model",
        ("validate", "build"),
        ("runtime",),
        "linear",
        extension=False,
    ),
    Slot(
        "attentions",
        "attention",
        "注意力",
        "Attention",
        "model",
        ("mask",),
        ("features", "runtime"),
        "visibility",
    ),
    Slot(
        "backends",
        "backend",
        "计算后端",
        "Attention backend",
        "model",
        ("select", "resolve"),
        ("features",),
        "transformers",
    ),
    Slot("packers", "packing", "序列拼接", "Packing", "training", ("pack",)),
    Slot(
        "caches",
        "export.cache",
        "前缀缓存",
        "Prefix cache",
        "delivery",
        ("states",),
        ("runtime",),
        "auto",
    ),
    Slot(
        "templates",
        "template",
        "模板",
        "Templates",
        "model",
        extension=False,
        suffix=".jinja",
    ),
    Slot(
        "tasks",
        "types",
        "题型",
        "Tasks",
        "model",
        ("options", "target", "decode", "loss", "probabilities", "metrics"),
        ("preparation", "runtime"),
        multiple=True,
        extension=False,
    ),
    Slot(
        "labels",
        "labels",
        "答案代号",
        "Label tables",
        "model",
        default="standard",
        extension=False,
        suffix=".json",
    ),
    Slot(
        "sources",
        "data.source",
        "数据源",
        "Data source",
        "training",
        ("read",),
        ("preparation",),
    ),
    Slot(
        "processors",
        "data.processors",
        "预处理",
        "Processing",
        "training",
        ("process",),
        ("preparation",),
        multiple=True,
    ),
    Slot(
        "samplers",
        "data.sampler",
        "采样",
        "Sampling",
        "training",
        ("order",),
        default="random",
    ),
    Slot(
        "collators",
        "data.collator",
        "组批",
        "Collation",
        "training",
        ("collate",),
        default="dynamic",
    ),
    Slot(
        "tuners", "tuner", "微调策略", "Tuning", "training", ("apply",), default="lora"
    ),
    Slot(
        "losses",
        "loss",
        "损失",
        "Loss",
        "training",
        ("compute",),
        default="nll",
        multiple=True,
    ),
    Slot(
        "distillers",
        "distillation",
        "知识蒸馏",
        "Distillation",
        "training",
        ("compute",),
    ),
    Slot(
        "optimizers",
        "optimizer",
        "优化器",
        "Optimizer",
        "training",
        ("build",),
        default="adamw",
    ),
    Slot(
        "schedulers",
        "scheduler",
        "学习率",
        "Schedule",
        "training",
        ("build",),
        default="constant",
    ),
    Slot(
        "metrics",
        "metrics",
        "指标",
        "Metrics",
        "delivery",
        ("compute",),
        ("runtime",),
        multiple=True,
    ),
    Slot(
        "calibrators",
        "calibration",
        "校准",
        "Calibration",
        "delivery",
        ("fit",),
        ("runtime",),
        "temperature",
    ),
    Slot(
        "callbacks",
        "callbacks",
        "回调",
        "Callbacks",
        "delivery",
        ("on_event",),
        multiple=True,
    ),
    Slot(
        "exporters",
        "export.format",
        "导出",
        "Export",
        "delivery",
        ("save",),
        default="merged",
    ),
    Slot(
        "quantizers",
        "export.quantization",
        "量化",
        "Quantization",
        "delivery",
        ("quantize",),
        ("runtime",),
    ),
    Slot(
        "runtimes",
        "export.runtime",
        "推理方式",
        "Inference",
        "delivery",
        ("load", "predict", "batch"),
        ("runtime",),
        "native",
    ),
)
BY_GROUP = {slot.group: slot for slot in SLOTS}
COMPONENT_GROUPS = {slot.kind: slot.group for slot in SLOTS}
INTERFACE_VERSIONS = {slot.group: slot.interface_version for slot in SLOTS}
EXTRA_FIELDS = {slot.public: slot.field for slot in SLOTS if slot.extension}
MULTIPLE = frozenset(slot.public for slot in SLOTS if slot.multiple)


def stage_groups(stage):
    return frozenset(slot.group for slot in SLOTS if stage in slot.stages)


RUNTIME_GROUPS = stage_groups("runtime")


def describe_slots():
    return {slot.public: {**asdict(slot), "kind": slot.kind} for slot in SLOTS}
