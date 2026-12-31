"""Sequence decoders operate on contiguous word emissions, never on padding."""


class Independent:
    """Classify each word independently from its contextual representation."""

    interface_version = 1
    parameters = {
        "tags": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "uniqueItems": True,
            "required": True,
        }
    }

    def build(self, size, options):
        from torch import nn

        class WordScores(nn.Identity):
            def forward(self, emissions, lengths):
                return emissions

        return WordScores()


class Chain:
    """Learn start, end and adjacent tag scores with a linear-chain CRF."""

    interface_version = 1
    structured = True
    parameters = {
        "tags": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "uniqueItems": True,
            "required": True,
        }
    }

    def build(self, size, options):
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pad_sequence

        class LinearChain(nn.Module):
            def __init__(self):
                super().__init__()
                self.start = nn.Parameter(torch.zeros(size))
                self.end = nn.Parameter(torch.zeros(size))
                self.transitions = nn.Parameter(torch.zeros(size, size))

            def padded(self, emissions, lengths):
                sequence = pad_sequence(emissions.float().split(lengths))
                steps = torch.arange(len(sequence), device=sequence.device)
                mask = steps[:, None] < steps.new_tensor(lengths)
                return sequence, mask

            def forward_scores(self, x, mask):
                states = [x[0] + self.start]
                for i in range(1, len(x)):
                    scores = states[-1].unsqueeze(-1) + self.transitions
                    current = x[i] + scores.logsumexp(1)
                    states.append(torch.where(mask[i, :, None], current, states[-1]))
                return torch.stack(states)

            def nll(self, emissions, targets, lengths):
                x, mask = self.padded(emissions, lengths)
                labels = pad_sequence(targets.long().argmax(-1).split(lengths))
                alpha = self.forward_scores(x, mask)
                normalizer = (alpha[-1] + self.end).logsumexp(-1)
                gold = x.gather(2, labels.unsqueeze(-1)).squeeze(-1).sum(0)
                edges = self.transitions[labels[:-1], labels[1:]]
                gold = gold + (edges * mask[1:]).sum(0) + self.start[labels[0]]
                counts = mask.sum(0)
                last = labels.gather(0, (counts - 1).unsqueeze(0)).squeeze(0)
                losses = (normalizer - gold - self.end[last]) / counts
                # The trainer sums per-word terms and divides by the global word count.
                return losses.repeat_interleave(counts, output_size=len(emissions))

            def forward(self, emissions, lengths):
                """Exact log marginal for every word via forward-backward."""
                x, mask = self.padded(emissions, lengths)
                alpha = self.forward_scores(x, mask)
                beta = [self.end.expand_as(x[0])]
                for i in range(len(x) - 1, 0, -1):
                    scores = (x[i] + beta[-1]).unsqueeze(1) + self.transitions
                    beta.append(
                        torch.where(mask[i, :, None], scores.logsumexp(-1), beta[-1])
                    )
                scores = alpha + torch.stack(beta[::-1])
                return torch.cat(
                    [scores[:n, i] for i, n in enumerate(lengths)]
                ).log_softmax(-1)

            def best_path(self, emissions):
                """Viterbi path for a single unpadded request."""
                state = emissions[0].float() + self.start
                back = []
                for word in emissions[1:]:
                    values, previous = (state[:, None] + self.transitions).max(0)
                    state = values + word.float()
                    back.append(previous)
                path = [(state + self.end).argmax()]
                for previous in reversed(back):
                    path.append(previous[path[-1]])
                return torch.stack(path[::-1]).tolist()

        return LinearChain()


COMPONENTS = {"independent": Independent, "crf": Chain}
