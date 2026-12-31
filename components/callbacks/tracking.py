"""Opt-in local experiment tracking. SDKs are imported only for selected callbacks."""


class LocalTracker:
    """Write metrics locally to TensorBoard, W&B offline, MLflow or SwanLab local mode."""

    interface_version = 1
    lifecycle = True
    parameters = {
        "backend": {
            "type": "string",
            "enum": ["tensorboard", "wandb", "mlflow", "swanlab"],
            "default": "tensorboard",
        }
    }

    def start(self, root, backend):
        from pathlib import Path
        from importlib import import_module

        directory = Path(root).resolve() / "logs" / backend
        directory.mkdir(parents=True, exist_ok=True)
        if backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(directory))
        elif backend == "wandb":
            self.writer = import_module("wandb").init(
                mode="offline", dir=str(directory), project="puzuo"
            )
        elif backend == "mlflow":
            client = import_module("mlflow.tracking").MlflowClient(
                tracking_uri="sqlite:///" + str(directory / "metrics.db")
            )
            experiment = client.create_experiment(
                "puzuo", artifact_location=directory.as_uri()
            )
            self.run = client.create_run(experiment).info.run_id
            self.writer = client
        else:
            self.writer = import_module("swanlab").init(
                project="puzuo", mode="local", logdir=str(directory)
            )

    def on_event(self, event, payload, options):
        if payload["rank"]:
            return
        backend = options["backend"]
        if event == "start":
            self.start(payload["root"], backend)
            return
        if getattr(self, "writer", None) is None:
            return
        if event == "end":
            if backend == "tensorboard":
                self.writer.close()
            elif backend == "mlflow":
                self.writer.set_terminated(self.run)
            else:
                self.writer.finish()
            return
        values = {k: v for k, v in payload.items() if k in ("loss", "grad_norm")}
        for kind, metrics in payload.get("metrics", {}).items():
            values.update(
                {
                    f"validation/{kind}/{k}": v
                    for k, v in metrics.items()
                    if type(v) in (float, int)
                }
            )
        if not values:
            return
        step = payload["step"]
        if backend == "tensorboard":
            for key, value in values.items():
                self.writer.add_scalar(key, value, step)
        elif backend == "mlflow":
            for key, value in values.items():
                self.writer.log_metric(self.run, key, value, step=step)
        else:
            self.writer.log(values, step=step)


COMPONENTS = {"tracker": LocalTracker}
