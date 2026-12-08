"""Structured attention for the Qwen3.5 text decoder."""

from functools import partial
from itertools import groupby

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import transformers
from transformers.activations import ACT2FN

try:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as kernels
except ImportError as error:
    raise ImportError(
        f"Transformers {transformers.__version__} cannot load the selected Qwen3.5 runtime ({error})"
    ) from error


def require_kernels():
    required = ["torch_chunk_gated_delta_rule"]
    if hasattr(kernels, "torch_causal_conv1d_update"):
        required.extend(("torch_recurrent_gated_delta_rule", "Qwen3_5RMSNormGated"))
    elif not callable(getattr(kernels, "causal_conv1d_update", None)):
        required.append("causal_conv1d_update")
    if missing := [
        name for name in required if not callable(getattr(kernels, name, None))
    ]:
        raise ImportError(
            f"Transformers {transformers.__version__} lacks Qwen3.5 runtime functions: {', '.join(missing)}"
        )


require_kernels()


def use_cpu_kernels(model):
    """Transformers selects optional FLA kernels by host capability at construction."""
    legacy_update = getattr(kernels, "torch_causal_conv1d_update", None)
    if legacy_update is None:
        # New Transformers dispatches optional kernels at call time and keeps its CPU fallbacks.
        return
    decoder = model.get_base_model() if hasattr(model, "peft_config") else model
    if getattr(decoder, "_puzuo_cpu_kernels", False):
        return
    for layer in decoder.layers:
        delta = getattr(layer, "linear_attn", None)
        if delta is None:
            continue
        delta.causal_conv1d_fn = None
        delta.causal_conv1d_update = legacy_update
        delta.chunk_gated_delta_rule = kernels.torch_chunk_gated_delta_rule
        delta.recurrent_gated_delta_rule = kernels.torch_recurrent_gated_delta_rule
        if not isinstance(delta.norm, kernels.Qwen3_5RMSNormGated):
            norm = kernels.Qwen3_5RMSNormGated(
                delta.head_v_dim, eps=delta.layer_norm_epsilon
            )
            norm.weight = delta.norm.to(device="cpu").weight
            delta.norm = norm.train(delta.norm.training)
    decoder._puzuo_cpu_kernels = True


def branch_lengths(packed):
    """Read each material length and its contiguous question lengths once per batch."""
    return [
        tuple(sum(1 for _ in tokens) for branch, tokens in groupby(row) if branch != -2)
        for row in packed.branches.tolist()
    ]


def delta_chunk(delta, hidden, *, history=None, initial_state=None, return_state=False):
    """Run a Gated DeltaNet segment with differentiable convolution and recurrent state."""
    batch, length, _ = hidden.shape
    projected = delta.in_proj_qkv(hidden).transpose(1, 2)
    if history is not None:
        projected = torch.cat((history.expand(batch, -1, -1), projected), dim=-1)
    mixed = ACT2FN[delta.activation](
        delta.conv1d(projected)[..., : projected.shape[-1]]
    )
    mixed = mixed[..., -length:].transpose(1, 2)
    q, k, v = mixed.split((delta.key_dim, delta.key_dim, delta.value_dim), dim=-1)
    q = q.reshape(batch, length, delta.num_k_heads, delta.head_k_dim)
    k = k.reshape_as(q)
    v = v.reshape(batch, length, delta.num_v_heads, delta.head_v_dim)
    repeats = delta.num_v_heads // delta.num_k_heads
    if repeats > 1:
        q, k = (tensor.repeat_interleave(repeats, dim=2) for tensor in (q, k))
    beta = delta.in_proj_b(hidden).sigmoid()
    decay = -delta.A_log.float().exp() * F.softplus(
        delta.in_proj_a(hidden).float() + delta.dt_bias
    )
    state = (
        None
        if initial_state is None
        else initial_state.expand(batch, -1, -1, -1).contiguous()
    )
    output, state = kernels.torch_chunk_gated_delta_rule(
        q,
        k,
        v,
        g=decay,
        beta=beta,
        initial_state=state,
        output_final_state=return_state,
        use_qk_l2norm_in_kernel=True,
    )
    gate = delta.in_proj_z(hidden).reshape(-1, delta.head_v_dim)
    output = delta.norm(output.reshape(-1, delta.head_v_dim), gate)
    output = delta.out_proj(output.reshape(batch, length, -1))
    history_start = max(0, projected.shape[-1] - delta.conv_kernel_size + 1)
    return output, projected[..., history_start:], state


def packed_delta_layer(layer, hidden, *, lengths):
    """Share the material state across questions without carrying state between questions."""
    normalized = layer.input_layernorm(hidden)
    streams = []
    for row, (material_length, *questions) in zip(normalized, lengths, strict=True):
        material, *branches = row[: material_length + sum(questions)].split(
            (material_length, *questions)
        )
        prefix, history, state = delta_chunk(
            layer.linear_attn, material.unsqueeze(0), return_state=True
        )
        tails, _, _ = delta_chunk(
            layer.linear_attn,
            pad_sequence(branches, batch_first=True),
            history=history,
            initial_state=state,
        )
        output = torch.cat(
            (
                prefix[0],
                *(tail[:length] for tail, length in zip(tails, questions, strict=True)),
            )
        )
        streams.append(F.pad(output, (0, 0, 0, row.shape[0] - output.shape[0])))
    hidden = hidden + torch.stack(streams)
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


def hidden_states(model, inputs, padding_mask, packed):
    """Route mask and branch state separately for the decoder's two layer types."""
    # PEFT installs LoRA in the decoder modules, which are also used by this forward.
    decoder = model.get_base_model() if hasattr(model, "peft_config") else model
    hidden = decoder.embed_tokens(inputs["input_ids"])
    positions = inputs.get("position_ids")
    if positions is None:
        positions = torch.arange(hidden.shape[1], device=hidden.device).expand(
            hidden.shape[0], -1
        )
    rotary = decoder.rotary_emb(hidden, positions)
    lengths = branch_lengths(packed) if packed is not None else None
    for layer, kind in zip(decoder.layers, decoder.config.layer_types, strict=True):
        if kind == "linear_attention" and lengths is not None:
            run_layer = partial(packed_delta_layer, layer, lengths=lengths)
            hidden = (
                layer._gradient_checkpointing_func(run_layer, hidden)
                if layer.gradient_checkpointing and layer.training
                else run_layer(hidden)
            )
        else:
            mask = (
                padding_mask if kind == "linear_attention" else inputs["attention_mask"]
            )
            hidden = layer(
                hidden,
                position_embeddings=rotary,
                position_ids=positions,
                attention_mask=mask,
            )
    return decoder.norm(hidden)
