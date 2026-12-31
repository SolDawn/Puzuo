"""Metrics computed once per group by the classification report."""


class ReportMetric:
    def compute(self, probabilities, counts, targets, summary, options):
        return summary.get(self.key)


class Accuracy(ReportMetric):
    interface_version = 1
    key = "accuracy"
    direction = "max"
    description = "Maximize accuracy."


class Nll(ReportMetric):
    interface_version = 1
    key = "nll"
    direction = "min"
    description = "Minimize nll."


class Brier(ReportMetric):
    interface_version = 1
    key = "brier"
    direction = "min"
    description = "Minimize brier."


class Ece(ReportMetric):
    interface_version = 1
    key = "ece"
    direction = "min"
    description = "Minimize ece."


class F1(ReportMetric):
    interface_version = 1
    key = "f1"
    direction = "max"
    description = "Maximize f1."


class Precision(ReportMetric):
    interface_version = 1
    key = "precision"
    direction = "max"
    description = "Maximize precision."


class Recall(ReportMetric):
    interface_version = 1
    key = "recall"
    direction = "max"
    description = "Maximize recall."


class WeightedF1(ReportMetric):
    interface_version = 1
    key = "weighted_f1"
    direction = "max"
    description = "Maximize weighted f1."


class MacroF1(ReportMetric):
    interface_version = 1
    key = "macro_f1"
    direction = "max"
    description = "Maximize macro f1."


class WeightedPrecision(ReportMetric):
    interface_version = 1
    key = "weighted_precision"
    direction = "max"
    description = "Maximize weighted precision."


class WeightedRecall(ReportMetric):
    interface_version = 1
    key = "weighted_recall"
    direction = "max"
    description = "Maximize weighted recall."


class MacroPrecision(ReportMetric):
    interface_version = 1
    key = "macro_precision"
    direction = "max"
    description = "Maximize macro precision."


class MacroRecall(ReportMetric):
    interface_version = 1
    key = "macro_recall"
    direction = "max"
    description = "Maximize macro recall."


class RocAuc(ReportMetric):
    interface_version = 1
    key = "roc_auc"
    direction = "max"
    description = "Maximize roc auc."


class PrAuc(ReportMetric):
    interface_version = 1
    key = "pr_auc"
    direction = "max"
    description = "Maximize pr auc."


class ExpectedLevelMae(ReportMetric):
    interface_version = 1
    key = "expected_level_mae"
    direction = "min"
    description = "Minimize expected level mae."


COMPONENTS = {
    "accuracy": Accuracy,
    "nll": Nll,
    "brier": Brier,
    "ece": Ece,
    "f1": F1,
    "precision": Precision,
    "recall": Recall,
    "weighted_f1": WeightedF1,
    "macro_f1": MacroF1,
    "weighted_precision": WeightedPrecision,
    "weighted_recall": WeightedRecall,
    "macro_precision": MacroPrecision,
    "macro_recall": MacroRecall,
    "roc_auc": RocAuc,
    "pr_auc": PrAuc,
    "expected_level_mae": ExpectedLevelMae,
}
