"""Question types and native attention modes."""

ATTENTION_MODES = ("causal", "prefix", "blocks", "bidirectional")
QUESTION_LAYOUTS = ("independent", "joint")
DEFAULT_READOUT = "question-mean"
DEFAULT_FORWARD_TOKEN_BUDGET = 4096
