"""Render a complete group of questions and associate its markers with question IDs."""

import re
from secrets import token_hex
from typing import Any

from jinja2 import TemplateError

from .pointwise import describe
from .tasks import question_options
from .templates import QuestionPrompt


def question_tokens(tokenizer, rendered, marker, anchor, anchor_id, count):
    """Map template-generated placeholders to exact token spans in the final text."""
    pattern = re.compile(re.escape(marker) + r"(\d+)\]")
    spans = {}
    parts: list[str] = []
    start = end = 0
    for match in pattern.finditer(rendered):
        index = int(match[1])
        if index in spans:
            raise ValueError("render question.anchor exactly once for each question")
        literal = rendered[start : match.start()]
        parts.extend((literal, anchor))
        end += len(literal) + len(anchor)
        spans[index] = (end - len(anchor), end)
        start = match.end()
    if spans.keys() != set(range(count)):
        raise ValueError("render question.anchor exactly once for each question")
    parts.append(rendered[start:])
    text = "".join(parts)
    if tokenizer.is_fast:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        anchors = {}
        for pos, (start, end) in enumerate(encoded["offset_mapping"]):
            if ids[pos] != anchor_id:
                continue
            # Some special tokens consume separator whitespace on either side.
            before, found, after = text[start:end].partition(anchor)
            if found and not before.strip() and not after.strip():
                start += len(before)
                anchors[start, start + len(anchor)] = pos
        if any(span not in anchors for span in spans.values()):
            raise ValueError(
                "question.anchor must produce a distinct score_anchor token; add a separator"
            )
        positions = [anchors[spans[i]] for i in range(count)]
    else:
        ids = tokenizer.encode(text, add_special_tokens=False)
        positions = []
        for i in range(count):
            prefix = tokenizer.encode(text[: spans[i][1]], add_special_tokens=False)
            if not prefix or prefix[-1] != anchor_id or ids[: len(prefix)] != prefix:
                raise ValueError(
                    "question.anchor must produce a distinct score_anchor token; add a separator"
                )
            positions.append(len(prefix) - 1)
    return text, ids, positions


def joint_prompts(template, state, questions):
    """Yield capacity-bounded chunks in request order, retaining the full state in each."""
    anchor = template.score_anchor
    specials = sorted(
        {*template.tokenizer.all_special_tokens, anchor}, key=len, reverse=True
    )

    def escape(value):
        text = describe(value)
        for token in specials:
            text = text.replace(token, token.replace("<", "＜").replace(">", "＞"))
        return text

    state_text = escape(state)
    contexts, prompts = [], {}
    for key, question in questions.items():
        kind = question["type"]
        keys, descriptions = question_options(
            template.tasks[kind],
            kind,
            question.get("criteria"),
            template.spec,
            template.limits[kind],
        )
        labels = template.labels_for(kind, len(keys))
        options = []
        for option, description, label in zip(keys, descriptions, labels):
            value = option if description is None else describe(description)
            text = (
                f"{option}: {value}"
                if template.tasks[kind].candidate_scoring and description is not None
                else value
            )
            options.append(
                {
                    "key": option,
                    "description": escape(value),
                    "label": label,
                    "text": escape(text),
                }
            )
        instructions = escape(question.get("instructions") or "")
        contexts.append(
            {
                "id": key,
                "type": kind,
                "instructions": instructions,
                "text": instructions,
                "options": options,
            }
        )
        prompts[key] = (
            kind,
            keys,
            descriptions,
            [template.row_of[label] for label in labels],
        )

    def chunk(items):
        # Opaque placeholders let us validate what survived rendering (including loops,
        # conditionals and reordering), before replacing them with real scoring tokens.
        marker = f"[puzuo-{token_hex(16)}:"
        bound = [{**q, "anchor": f"{marker}{i}]"} for i, q in enumerate(items)]
        try:
            text = template.template.render(
                questions=bound,
                model_type=template.model_type,
                input={"material": state_text},
            )
        except TemplateError as exc:
            raise ValueError(f"unable to render joint template: {exc}") from exc
        text = template.wrap_chat(text)
        text, ids, positions = question_tokens(
            template.tokenizer, text, marker, anchor, template.score_token, len(items)
        )
        if len(ids) > template.max_tokens:
            if len(items) == 1:
                raise ValueError(
                    f"question {items[0]['id']!r} with complete material is {len(ids)} tokens, limit is {template.max_tokens}"
                )
            middle = len(items) // 2
            yield from chunk(items[:middle])
            yield from chunk(items[middle:])
            return
        rendered = {
            q["id"]: QuestionPrompt(
                *prompts[q["id"]], ids, 0, text, question_position=positions[i]
            )
            for i, q in enumerate(items)
        }
        if template.validate_readout_prompt:
            for prompt in rendered.values():
                template.validate_readout_prompt(prompt)
        yield rendered

    if contexts:
        yield from chunk(contexts)


def _tail_batches(tails, prefix_length, max_positions):
    """Coalesce short tails without growing a large explicit attention mask."""
    pending = None
    for item in tails:
        if pending is not None:
            width = len(pending[1]) + len(item[1])
            context = prefix_length + width
            # A one-byte boolean mask is created per query/key pair.
            if (
                pending[1]
                and item[1]
                and width <= prefix_length
                and context <= max_positions
                and width * context <= 1024**2
            ):
                yield (pending, item)
                pending = None
                continue
            yield (pending,)
        pending = item
    if pending is not None:
        yield (pending,)


def _cached_tail_states(model, adapter, cache, prefix_hidden, tails, crop, device):
    from copy import deepcopy

    import torch

    length = prefix_hidden.shape[1]
    pair_tails = (
        crop
        and adapter.pack_cached_tails
        and model.config._attn_implementation == "sdpa"
    )
    batches: Any = (
        _tail_batches(tails, length, model.config.max_position_embeddings)
        if pair_tails
        else ((item,) for item in tails)
    )
    for batch in batches:
        first, tail = batch[0]
        if not tail:
            yield first, prefix_hidden
            continue
        branch = cache if crop else deepcopy(cache)
        split = len(tail)
        options = {}
        if len(batch) == 2:
            # Each tail sees the cached prefix and its own causal history. Rotary
            # positions restart at the end of the prefix for the second tail.
            other = batch[1][1]
            total = split + len(other)
            q = torch.arange(total, device=device)
            k = torch.arange(-length, total, device=device)
            allowed = (k <= q[:, None]) & (
                (k < 0) | ((k < split) == (q[:, None] < split))
            )
            options = {
                "attention_mask": allowed[None, None],
                "position_ids": (length + torch.where(q < split, q, q - split))[
                    None, :
                ],
            }
            tail = tail + other
        ids = torch.tensor([tail], device=device)
        hidden = adapter.cached_forward(model, ids, branch, **options).last_hidden_state
        del branch
        if crop:
            cache.crop(-len(tail))
        yield first, torch.cat((prefix_hidden, hidden[:, :split]), dim=1)
        if len(batch) == 2:
            yield batch[1][0], torch.cat((prefix_hidden, hidden[:, split:]), dim=1)


def causal_chunk_states(chunks, model, adapter, device):
    """Share an exact token prefix between consecutive chunks of one inference request."""
    from itertools import chain

    import torch

    from ..data.prepared import common_token_prefix

    chunks = iter(chunks)
    current = next(chunks, None)
    while current is not None:
        following = next(chunks, None)
        if following is None:
            yield current, None
            return
        ids = next(iter(current.values())).input_ids
        length = common_token_prefix([ids, next(iter(following.values())).input_ids])
        if length < 1:
            yield current, None
            current = following
            continue
        prefix = ids[:length]
        # A dense KV cache can discard each tail. Recurrent and sliding-window
        # caches overwrite prefix state, so give each tail a separate copy.
        crop = set(
            getattr(model.config, "layer_types", None) or ("full_attention",)
        ) == {"full_attention"}
        # For a dense cache the first chunk can also serve as the prefix prefill.
        prefill_whole = crop and adapter.pack_cached_tails
        state = adapter.cached_forward(
            model, torch.tensor([ids if prefill_whole else prefix], device=device)
        )
        cache = state.past_key_values
        prefix_hidden = state.last_hidden_state[:, :length]
        pending: tuple[Any, ...] = (current, following)
        if prefill_whole:
            if tail_length := len(ids) - length:
                cache.crop(-tail_length)
            yield current, state.last_hidden_state
            pending = (following,)
        del state

        def tails():
            nonlocal current
            for current in chain(pending, chunks):
                ids = next(iter(current.values())).input_ids
                if ids[:length] != prefix:
                    return
                yield current, ids[length:]
            current = None

        yield from _cached_tail_states(
            model, adapter, cache, prefix_hidden, tails(), crop, device
        )
        del cache, prefix_hidden
