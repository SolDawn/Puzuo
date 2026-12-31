from puzuo.core.tasks import CategoricalTask, normalized_probabilities


class NoulTask(CategoricalTask):
    interface_version = 1
    binary = True
    min_options = max_options = 2
    accepts_multiple_targets = False

    def options(self, criteria, spec):
        if (
            not isinstance(criteria, dict)
            or criteria.keys() != {"false", "true"}
            or any(value is None for value in criteria.values())
        ):
            raise ValueError(
                "noul criteria must provide both false and true option descriptions"
            )
        keys = ["false", "true"]
        return keys, [criteria[key] for key in keys]

    def target(self, keys, value):
        if type(value) is not bool:
            raise ValueError(f"invalid noul target {value!r}; expected a boolean")
        return keys.index("true" if value else "false")

    def decode(self, keys, descriptions, scores):
        return {"noul": normalized_probabilities(scores)[keys.index("true")]}


class ChoiceTask(CategoricalTask):
    interface_version = 1
    pointwise = True
    candidate_scoring = True
    consistency = True
    report_by_options = True


class ScoreTask(CategoricalTask):
    interface_version = 1
    min_options = 2
    accepts_multiple_targets = False
    ordered = True

    def options(self, criteria, spec):
        if not isinstance(criteria, list):
            raise ValueError("invalid criteria: expected a list of levels")
        return [str(index) for index in range(len(criteria))], criteria

    def target(self, keys, value):
        if type(value) is not int or not 0 <= value < len(keys):
            raise ValueError(f"invalid score target {value!r}; expected a level index")
        return value

    def metrics(self, logits, counts, targets):
        import torch

        result = super().metrics(logits, counts, targets)
        prob = self.probabilities(logits, counts)
        expected = prob @ torch.arange(
            prob.shape[-1], dtype=prob.dtype, device=prob.device
        )
        result["expected_level_mae"] = (
            (expected - targets.long().argmax(dim=-1)).abs().mean().item()
        )
        return result

    def decode(self, keys, descriptions, scores):
        scores = normalized_probabilities(scores)
        center = (len(scores) - 1) / 2
        uniform_distance = sum(abs(i - center) for i in range(len(scores))) / len(
            scores
        )
        mode = max(range(len(scores)), key=scores.__getitem__)
        distance = sum(abs(i - mode) * score for i, score in enumerate(scores))
        return {
            "score": sum(i * score for i, score in enumerate(scores)),
            "legend": dict(zip(keys, descriptions)),
            "probabilities": dict(zip(keys, scores)),
            "confidence": max(0.0, 1 - distance / uniform_distance),
        }


COMPONENTS = {"noul": NoulTask, "choice": ChoiceTask, "score": ScoreTask}
