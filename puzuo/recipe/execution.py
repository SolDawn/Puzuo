"""Describe a compiled assembly without reading training samples or weight tensors."""

import hashlib
import json

from ..core.kinds import BY_GROUP


def execution(model, assembly):
    experiment = model.experiment
    training = experiment.training
    rows = []
    for (group, name), code in assembly.component_code.items():
        slot = BY_GROUP[group]
        key = group + "/" + name
        options = code.options or {}
        if group == "heads":
            head = assembly.spec["components"]["head"]
            routes = head.get("graph", {}).get("branches", {})
            options = (
                {
                    task: part["head"]
                    for task, part in routes.items()
                    if part["head"]["type"] == name
                }
                if routes
                else head
            )
        rows.append(
            {
                "id": key,
                "field": slot.field,
                "order": code.order,
                "source": model.origins[key],
                "path": str(code.entry),
                "sha256": code.fingerprint(),
                "options": options,
                "dependencies": code.dependencies or {},
                "interface_version": slot.interface_version,
                "stages": list(slot.stages),
            }
        )
    for key, value in experiment.data_components.items():
        slot = BY_GROUP[key.partition("/")[0]]
        rows.append(
            {
                "id": key,
                "field": slot.field,
                "source": model.origins[key],
                "path": str(model.sources[slot.field]),
                "sha256": value["sha256"],
                "options": {},
                "order": 0,
                "interface_version": slot.interface_version,
                "dependencies": {},
                "stages": ["preparation"],
            }
        )
    decision = hashlib.sha256(assembly.content).hexdigest()
    inputs = {
        "decision_sha256": decision,
        "training": training,
        "base": str(experiment.base_path()),
        "data": experiment.data_files,
        "data_options": experiment.data,
        "distributed": model.distributed,
        "sources": model.origins,
    }
    digest = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, default=str).encode()
    ).hexdigest()
    return {
        "fingerprint": digest,
        "decision_sha256": decision,
        "task_losses": assembly.spec.get("task_losses", {}),
        "graph": assembly.spec["components"]["head"].get("graph", {}),
        "parts": sorted(rows, key=lambda r: (r["field"], r["order"])),
        "attention": assembly.template.attention,
        "backend": training["attention_backend"],
        "automatic": sorted(training.get("automatic_options", ())),
        "shared_prefix": training.get("shared_prefix_training", False),
        "trainable": training["trainable"],
        "distributed": model.distributed,
        "resources": {
            key: training[key]
            for key in (
                "batch_size",
                "gradient_accumulation",
                "max_steps",
                "epochs",
                "gradient_checkpointing",
                "bf16_autocast",
                "forward_token_budget",
            )
            if training.get(key) is not None
        },
    }
