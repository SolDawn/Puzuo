"""DeepSpeed ZeRO-1/2/3 integration. The ordinary Puzuo checkpoint remains deployable."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..formats import CHECKPOINT_FORMAT
from ..runs.checkpoints import publish_selection
from ..artifacts.adapter import save_checkpoint_model


def initialize(decider, optimizer, config, distributed):
    if distributed.world < 2 or distributed.device.type != "cuda":
        raise ValueError(
            "DeepSpeed ZeRO needs a distributed CUDA launch. Select at least two GPUs."
        )
    try:
        from importlib import import_module

        deepspeed = import_module("deepspeed")
    except ImportError as exc:
        raise ValueError(
            "install puzuo[deepspeed] for distributed.strategy: deepspeed"
        ) from exc

    if config.get("zero_stage") == 3:
        # ZeRO-3 flattens frozen and trainable tensors into dtype-specific collectives.
        decider.float()
    settings = {
        "train_micro_batch_size_per_gpu": config["batch_size"],
        "gradient_accumulation_steps": config["gradient_accumulation"],
        "gradient_clipping": config.get("max_grad_norm", 1.0),
        "steps_per_print": 100000000,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": config.get("zero_stage", 2),
            "reduce_bucket_size": 5000000,
            "allgather_bucket_size": 5000000,
            "overlap_comm": False,
        },
    }
    engine, _, _, _ = deepspeed.initialize(
        model=decider, optimizer=optimizer, config=settings
    )
    return engine


def gather(session):
    from contextlib import nullcontext

    if session.config.get("zero_stage") != 3:
        return nullcontext()
    from importlib import import_module

    return import_module("deepspeed").zero.GatheredParameters(
        list(session.decider.module.parameters())
    )


def save(path, session, identity, progress, rng, keep):
    engine = session.decider
    distributed = session.distributed
    staging = None

    def stage():
        nonlocal staging
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = TemporaryDirectory(dir=path.parent, prefix=".zero-")

    distributed.on_primary(stage)
    folder = Path(distributed.broadcast([staging.name if staging else None]))

    def publish():
        state = None
        if keep:
            state = {
                "format": CHECKPOINT_FORMAT,
                "identity": identity,
                "progress": dict(progress),
                "scheduler": session.scheduler.state_dict()
                if session.scheduler
                else None,
                "rng": rng,
            }
        model = engine.module
        save_checkpoint_model(
            path,
            model.backbone,
            model.head,
            tuning=session.config["backbone_tuning"],
            training_state=state,
            zero_dir=folder / "zero" if keep else None,
        )
        publish_selection(path, progress, keep)

    try:
        if keep:
            engine.save_checkpoint(
                str(folder),
                tag="zero",
                save_latest=False,
                exclude_frozen_parameters=True,
            )
        with gather(session):
            distributed.on_primary(publish)
    finally:
        if staging:
            staging.cleanup()


def restore(path, engine, scheduler, state):
    result, _ = engine.load_checkpoint(
        str(path), tag="zero", load_module_strict=False, load_lr_scheduler_states=False
    )
    if not result:
        raise ValueError(f"failed to restore ZeRO optimizer partitions from {path}")
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])


def step(engine, device):
    engine.step()
    value = engine.get_global_grad_norm()
    norm = torch.as_tensor(value, device=device)
    if not torch.isfinite(norm):
        raise RuntimeError("nonfinite ZeRO gradient norm")
    return norm
