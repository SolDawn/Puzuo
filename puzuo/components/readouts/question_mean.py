"""Implementation of question-mean."""


class MeanReadout:
    interface_version = 1
    supports_packed = True
    question_pooling = "mean"

    def __call__(self, hidden, mask, lengths, packed):
        if packed is not None:
            return packed.mean(hidden, lengths)
        return hidden.float().masked_fill(~mask.unsqueeze(-1), 0).sum(
            1
        ) / lengths.unsqueeze(-1)


COMPONENTS = {"question-mean": MeanReadout}
