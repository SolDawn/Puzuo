"""Versions for Puzuo artifacts and plugin interfaces."""

from .core.kinds import INTERFACE_VERSIONS as INTERFACE_VERSIONS

MODEL_QUESTION_SCHEMA = "puzuo-model-v3"
DEPLOYMENT_FORMAT_ID = "puzuo-decision-v1"
NATIVE_TEMPLATE_FORMAT = "puzuo-template-v13"
PREPARED_FORMAT = "puzuo-prepared-v13"
RUN_FILE = "run.yaml"
DEFINITION_FORMAT = "puzuo-run-v12"
CHECKPOINT_FORMAT = "puzuo-training-state-v5"
COMPONENTS_FORMAT = "puzuo-components-v2"

TASK_INTERFACE_V1 = INTERFACE_VERSIONS["tasks"]
