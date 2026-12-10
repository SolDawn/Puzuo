"""Versions for Puzuo artifacts and plugin interfaces."""

MODEL_QUESTION_SCHEMA = "puzuo-model-v3"
DEPLOYMENT_FORMAT_ID = "puzuo-decision-v1"
NATIVE_TEMPLATE_FORMAT = "puzuo-template-v13"
PREPARED_FORMAT = "puzuo-prepared-v13"
RUN_FILE = "run.yaml"
DEFINITION_FORMAT = "puzuo-run-v11"
CHECKPOINT_FORMAT = "puzuo-training-state-v4"
COMPONENTS_FORMAT = "puzuo-components-v2"

TASK_INTERFACE_V1 = 1
INTERFACE_VERSIONS = {
    "backbones": 1,
    "heads": 1,
    "readouts": 1,
    "tasks": TASK_INTERFACE_V1,
    "templates": 1,
}
