class SharedPrefix:
    """Group questions that share a material and pack only when it reduces work."""

    interface_version = 1
    enabled = True
    parameters = {"max_tokens": {"type": "integer", "minimum": 1}}

    def pack(self, build, rows, pad_token_id, attention, max_tokens, options, **limits):
        return build(rows, pad_token_id, attention, max_tokens, **limits)


class Padded:
    """Use independent padded inputs, even when automatic tuning is enabled."""

    interface_version = 1
    enabled = False

    def pack(self, build, rows, pad_token_id, attention, max_tokens, options, **limits):
        return None


COMPONENTS = {"shared-prefix": SharedPrefix, "padded": Padded}
