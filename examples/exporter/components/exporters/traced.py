"""Example external format. Copy into your project's components/exporters/."""


class Traced:
    """Trace a CPU classifier for independent questions with causal attention."""

    interface_version = 1
    export_kind = "portable"
    classifier = True
    label = "TorchScript (CPU)"
    parameters = {"freeze": {"type": "boolean", "default": True}}
    instructions = "Load traced/classifier.pt with torch.jit.load. Pass right-padded input_ids and attention_mask as int64 tensors."

    def validate_plan(self, spec, training, options):
        if spec["attention"] != "causal" or spec["readout"] == "question-anchor":
            raise ValueError("traced needs causal attention and independent questions")

    def convert(self, context, options):
        import torch

        model = context.classifier()
        sample = torch.ones((1, 8), dtype=torch.long)
        with torch.inference_mode():
            traced = torch.jit.trace(model, (sample, sample.clone()))
            if options["freeze"]:
                traced = torch.jit.freeze(traced)
            torch.jit.save(traced, str(context.output / "classifier.pt"))

    def load_logits(self, folder, options):
        import torch

        model = torch.jit.load(str(folder / "classifier.pt"), map_location="cpu").eval()
        return lambda input_ids, attention_mask: model(input_ids, attention_mask)


COMPONENTS = {"traced": Traced}
