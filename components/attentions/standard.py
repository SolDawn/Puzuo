class Visibility:
    """Construct the padding, causal, prefix, block or bidirectional visibility mask."""

    interface_version = 1

    def mask(self, mask, prefixes, mode, options):
        import torch

        if mode == "causal":
            return mask
        if mode == "bidirectional":
            return mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
        positions = torch.arange(mask.shape[-1], device=mask.device)
        material = positions[None, :] < prefixes.to(mask.device)[:, None]
        # Material reads its own block. Each sequence contains just one independent question.
        question_keys = mask[:, None, :]
        if mode == "prefix":
            question_keys = question_keys & (positions[None, :] <= positions[:, None])
        allowed = torch.where(material[:, :, None], material[:, None, :], question_keys)
        return allowed[:, None, :, :]


COMPONENTS = {"visibility": Visibility}
