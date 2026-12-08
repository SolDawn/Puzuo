"""Implementation of candidate-last."""


class CandidateLastReadout:
    interface_version = 1
    supports_packed = False

    def read_candidates(self, hidden, positions):
        import torch

        batch = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        return hidden[batch, positions]


COMPONENTS = {"candidate-last": CandidateLastReadout}
