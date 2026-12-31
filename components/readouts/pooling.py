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


class LastReadout:
    interface_version = 1
    supports_packed = True
    question_pooling = "last"

    def __call__(self, hidden, mask, lengths, packed):
        if packed is not None:
            return packed.read(hidden, hidden.device)
        import torch

        return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths - 1]


class CandidateLastReadout:
    interface_version = 1
    supports_packed = False

    def read_candidates(self, hidden, positions):
        import torch

        batch = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        return hidden[batch, positions]


class QuestionAnchor:
    interface_version = 1
    supports_packed = False

    def read_questions(self, hidden, positions):
        return hidden[positions[:, 0], positions[:, 1]]


class MaxReadout:
    """Pool each feature over unmasked tokens by maximum."""

    interface_version = 1
    supports_packed = False

    def __call__(self, hidden, mask, lengths, packed):
        return hidden.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(1)


class AttentionPooling:
    """Use the last valid token as a query for scaled dot-product pooling."""

    interface_version = 1
    supports_packed = False

    def __call__(self, hidden, mask, lengths, packed):
        import torch

        values = hidden.float()
        last = values[torch.arange(hidden.size(0), device=hidden.device), lengths - 1]
        scores = (values * last[:, None]).sum(-1) / hidden.size(-1) ** 0.5
        weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        return (values * weights.unsqueeze(-1)).sum(1)


class WeightedMean:
    """Pool valid tokens with linearly increasing positional weights."""

    interface_version = 1
    supports_packed = False

    def __call__(self, hidden, mask, lengths, packed):
        weights = mask.float().cumsum(1) * mask
        return (hidden.float() * weights.unsqueeze(-1)).sum(1) / weights.sum(
            1, keepdim=True
        ).clamp_min(1)


COMPONENTS = {
    "weighted-mean": WeightedMean,
    "question-max": MaxReadout,
    "attention-pooling": AttentionPooling,
    "question-mean": MeanReadout,
    "question-last": LastReadout,
    "candidate-last": CandidateLastReadout,
    "question-anchor": QuestionAnchor,
}
