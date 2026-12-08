"""Implementation of question-last."""


class LastReadout:
    interface_version = 1
    supports_packed = True
    question_pooling = "last"

    def __call__(self, hidden, mask, lengths, packed):
        if packed is not None:
            return packed.read(hidden, hidden.device)
        import torch

        return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths - 1]


COMPONENTS = {"question-last": LastReadout}
