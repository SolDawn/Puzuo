"""Small trainable networks kept alongside the exported frozen backbone."""

from puzuo.core.tuning import ParameterTuner


class Conditioning(ParameterTuner):
    interface_version = 1
    mode = "partial"
    full_precision = False
    runtime_required = True
    supports_fsdp = False
    supports_ddp = True

    def configure(self, backbone, config, profile, options):
        import torch
        from torch import nn

        strategy = self

        class Conditioned(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = backbone.requires_grad_(False)
                self.config = backbone.config
                device = next(backbone.parameters()).device
                with torch.device(device):
                    strategy.install(self, options)

            def get_output_embeddings(self):
                return self.backbone.get_output_embeddings()

            def forward(self, **kwargs):
                return strategy.forward(self, kwargs)

            def save_pretrained(self, path, **kwargs):
                self.backbone.save_pretrained(path, **kwargs)
                strategy.save(self, path, options)

        return Conditioned()

    def restore_runtime(self, backbone, directory, options):
        return self.restore(backbone, directory, {}, {}, options)


class Prompt(Conditioning):
    """Prepend learned embeddings and remove their positions before feature pooling."""

    parameters = {
        "tokens": {"type": "integer", "minimum": 1, "maximum": 1024, "default": 16},
        "lr": {"type": "number", "exclusiveMinimum": 0},
    }

    def validate_plan(self, attention, training, options):
        if (
            attention != "causal"
            or training.get("shared_prefix_training")
            or training["attention_backend"] not in ("sdpa", "eager")
        ):
            raise ValueError(
                "virtual tokens need unpacked causal attention with sdpa or eager"
            )

    def install(self, model, options):
        import torch

        model.prompt = torch.nn.Parameter(
            torch.randn(options["tokens"], model.config.hidden_size) * 0.02
        )

    def inputs(self, kwargs, count):
        import torch.nn.functional as F

        mask = kwargs["attention_mask"]
        if mask.ndim != 2:
            raise ValueError("virtual tokens require a 2D causal padding mask")
        kwargs["attention_mask"] = F.pad(mask, (count, 0), value=True)
        return kwargs["input_ids"]

    def forward(self, model, kwargs):
        import torch

        n = model.prompt.shape[0]
        ids = self.inputs(kwargs, n)
        embedded = model.backbone.get_input_embeddings()(ids)
        kwargs.pop("input_ids")
        kwargs["inputs_embeds"] = torch.cat(
            (model.prompt.expand(len(ids), -1, -1).to(embedded.dtype), embedded), dim=1
        )
        output = model.backbone(**kwargs)
        output.last_hidden_state = output.last_hidden_state[:, n:]
        if output.hidden_states is not None:
            output.hidden_states = tuple(s[:, n:] for s in output.hidden_states)
        return output


class Prefix(Prompt):
    """Provide learned key and value prefixes independently at each attention layer."""

    def training_fields(self, options):
        return {**super().training_fields(options), "gradient_checkpointing": False}

    def install(self, model, options):
        import torch

        config = model.config
        if set(getattr(config, "layer_types", None) or ()) - {"full_attention"}:
            raise ValueError(
                "prefix tuning requires full attention in every decoder block"
            )
        heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        model.prefix = torch.nn.Parameter(
            torch.randn(config.num_hidden_layers, 2, heads, options["tokens"], dim)
            * 0.02
        )

    def forward(self, model, kwargs):
        from transformers import DynamicCache

        ids = self.inputs(kwargs, model.prefix.shape[-2])
        cache = DynamicCache(config=model.config)
        dtype = next(model.backbone.parameters()).dtype
        for i, (key, value) in enumerate(model.prefix.to(dtype)):
            cache.update(
                key.expand(len(ids), -1, -1, -1), value.expand(len(ids), -1, -1, -1), i
            )
        return model.backbone(past_key_values=cache, **kwargs)


class Adapter(Conditioning):
    """Insert trainable residual bottlenecks after selected Transformer blocks."""

    parameters = {
        "width": {"type": "integer", "minimum": 1, "default": 64},
        "layers": {"type": "object"},
        "lr": {"type": "number", "exclusiveMinimum": 0},
    }

    def install(self, model, options):
        from torch import nn
        from puzuo.core.adaptation import layer_selection

        depth = model.config.num_hidden_layers
        blocks = next(
            (
                m
                for n, m in model.backbone.named_modules()
                if isinstance(m, nn.ModuleList)
                and len(m) == depth
                and n.split(".")[-1] in ("h", "layer", "layers", "blocks")
            ),
            None,
        )
        if blocks is None:
            raise ValueError(
                "adapter tuner requires an identifiable transformer block list"
            )
        hidden = model.config.hidden_size
        chosen = layer_selection(options.get("layers"), depth)
        model.adapters = nn.ModuleDict()

        def hook(module):
            def update(layer, args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                value = hidden + module(hidden.float()).to(hidden.dtype)
                return (value, *output[1:]) if isinstance(output, tuple) else value

            return update

        for i in sorted(chosen if chosen is not None else range(depth)):
            adapter = nn.Sequential(
                nn.Linear(hidden, options["width"]),
                nn.GELU(),
                nn.Linear(options["width"], hidden),
            )
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
            model.adapters[str(i)] = adapter
            blocks[i].register_forward_hook(hook(adapter))

    def forward(self, model, kwargs):
        return model.backbone(**kwargs)


COMPONENTS = {"prompt-tuning": Prompt, "prefix-tuning": Prefix, "adapter": Adapter}
