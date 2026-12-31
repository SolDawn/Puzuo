"""An example scoring head with a user-configurable hidden width."""


class TanhHead:
    interface_version = 1
    parameters = {"width": {"type": "integer", "minimum": 1, "default": 32}}

    def validate(self, options):
        width = options.get("width", 32)
        if options.keys() - {"width"} or type(width) is not int or width < 1:
            raise ValueError("example-tanh accepts a positive integer width")

    def build(self, input_size, output_size, options):
        from torch import nn

        width = options.get("width", 32)
        return nn.Sequential(
            nn.Linear(input_size, width), nn.Tanh(), nn.Linear(width, output_size)
        )


COMPONENTS = {"example-tanh": TanhHead}
