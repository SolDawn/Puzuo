class Auto:
    """Reuse causal prefix states for compatible joint prompts."""

    interface_version = 1

    def states(self, chunks, model, adapter, device, options):
        from puzuo.core.joint import causal_chunk_states

        return causal_chunk_states(chunks, model, adapter, device)


class Disabled:
    """Recompute every joint prompt without storing shared prefix states."""

    interface_version = 1

    def states(self, chunks, model, adapter, device, options):
        return ((chunk, None) for chunk in chunks)


COMPONENTS = {"auto": Auto, "disabled": Disabled}
