"""Convert pre-tokenized sequences into indexed labeling questions."""


def sequence_request(
    tokens, labels, instructions="Assign a label to the specified token."
):
    if (
        not isinstance(tokens, list)
        or not tokens
        or not all(isinstance(t, str) and t for t in tokens)
    ):
        raise ValueError("tokens must be a nonempty list of strings")
    if not isinstance(labels, dict) or len(labels) < 2:
        raise ValueError("labels must map at least two tag IDs to descriptions")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be a nonempty string")
    return {
        "state": {str(i): token for i, token in enumerate(tokens)},
        "questions": {
            str(i): {
                "type": "sequence",
                "instructions": f"{instructions} Token {i}: {token}",
                "criteria": labels,
            }
            for i, token in enumerate(tokens)
        },
    }


def word_prompts(template, state, questions):
    """Encode each supplied word without cross-boundary merges, share one model input."""
    from ..core.templates import QuestionPrompt
    from ..core.tasks import question_options

    indices = [str(i) for i in range(len(questions))]
    if (
        not isinstance(state, dict)
        or set(state) != set(indices)
        or set(questions) != set(indices)
    ):
        raise ValueError(
            "decoder expects consecutive word IDs starting at 0. Use data.processors: [token-labels]."
        )
    words = [state[i] for i in indices]
    if not all(isinstance(word, str) and word for word in words):
        raise ValueError("each word must be a nonempty string")
    tokenizer = template.tokenizer
    pieces = tokenizer(
        words, add_special_tokens=False, return_attention_mask=False, truncation=False
    )["input_ids"]
    ids, positions = [], []
    if tokenizer.cls_token_id is not None:
        ids.append(tokenizer.cls_token_id)
    for index, part in enumerate(pieces):
        if not part:
            raise ValueError(f"word {index} produced no subword tokens")
        ids.extend(part)
        positions.append(len(ids) - 1)
    if tokenizer.sep_token_id is not None:
        ids.append(tokenizer.sep_token_id)
    if len(ids) > template.max_tokens:
        raise ValueError(
            f"sequence has {len(ids)} tokens, limit is {template.max_tokens}. Split at sentence boundaries."
        )
    tags = template.word_tags
    rows = [
        template.row_of[label] for label in template.labels_for("sequence", len(tags))
    ]
    text = " ".join(words)
    result = {}
    for key, position in zip(indices, positions, strict=True):
        keys, descriptions = question_options(
            template.tasks["sequence"],
            "sequence",
            questions[key]["criteria"],
            template.spec,
        )
        if set(keys) != set(tags):
            raise ValueError(f"word {key}: labels must match decoder.tags {tags}")
        mapping = dict(zip(keys, descriptions, strict=True))
        result[key] = QuestionPrompt(
            "sequence",
            tags,
            [mapping[tag] for tag in tags],
            rows,
            ids,
            0,
            text,
            question_position=position,
        )
    return result
