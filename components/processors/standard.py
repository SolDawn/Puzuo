class Normalize:
    """Normalize Unicode and trim surrounding whitespace in text values."""

    interface_version = 1
    parameters = {"form": {"type": "string", "enum": ["NFC", "NFKC"], "default": "NFC"}}

    def process(self, record, state, options):
        import unicodedata

        def clean(value):
            if isinstance(value, str):
                return unicodedata.normalize(options["form"], value).strip()
            if isinstance(value, list):
                return [clean(x) for x in value]
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items()}
            return value

        return {
            k: clean(v) if k in ("state", "questions") else v for k, v in record.items()
        }


class Deduplicate:
    """Keep the first occurrence of each exact record in a split."""

    interface_version = 1

    def process(self, record, state, options):
        import hashlib
        import json

        key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).digest()
        if key not in state:
            state[key] = True
            return record


class TokenLabels:
    """Expand tokens, labels and aligned tags into one sequence decision per token."""

    interface_version = 1

    def process(self, record, state, options):
        from puzuo.data.sequence import sequence_request

        if (
            not isinstance(record, dict)
            or not {"labels", "tokens", "tags"} <= record.keys()
        ):
            raise ValueError("token-labels requires tokens, labels and tags")
        inputs = dict(record)
        args = {
            k: inputs.pop(k)
            for k in ("tokens", "labels", "instructions")
            if k in inputs
        }
        tags = inputs.pop("tags")
        request = sequence_request(**args)
        if not isinstance(tags, list) or len(tags) != len(args["tokens"]):
            raise ValueError("tags must align one-to-one with tokens")
        if inputs.keys() & {"state", "targets", "questions"}:
            raise ValueError("provide only one representation of a labeled sequence")
        return {
            **inputs,
            **request,
            "targets": {str(i): tag for i, tag in enumerate(tags)},
        }


COMPONENTS = {
    "token-labels": TokenLabels,
    "normalize": Normalize,
    "deduplicate": Deduplicate,
}
