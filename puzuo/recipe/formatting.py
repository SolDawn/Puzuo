"""Learning-rate notation for recipe YAML and human-readable progress."""

from decimal import Decimal
import re

import yaml


def scientific_rate(value, *, precision=None):
    """Keep round-trip precision in recipes, with optional rounding for display."""
    number = Decimal(str(value))
    if not number.is_finite():
        return str(value)
    if not number:
        return "0e0"
    text = format(number, "e" if precision is None else f".{precision - 1}e")
    mantissa, exponent = text.split("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def resolve_exponents(codec):
    # Match JSON exponents on both read and write, including quoting strings
    # such as "1e-4" that would otherwise change type on the next load.
    codec.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(r"^[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][-+]?[0-9]+$"),
        list("-+.0123456789"),
    )


def _format_rate(node):
    if isinstance(node, yaml.SequenceNode):
        # A sweep can supply several candidates for one learning rate.
        for item in node.value:
            _format_rate(item)
    elif node.tag == "tag:yaml.org,2002:float" and node.value not in (
        ".nan",
        ".inf",
        "-.inf",
    ):
        node.value = scientific_rate(node.value)


class _RecipeDumper(yaml.SafeDumper):
    def represent_mapping(self, tag, mapping, flow_style=None):
        node = super().represent_mapping(tag, mapping, flow_style)
        for key, value in node.value:
            if not isinstance(key.value, str):
                continue
            # Sweep axes also use dotted keys, e.g. training.head_lr.
            field = key.value.rsplit(".", 1)[-1]
            if (
                field in ("lr", "learning_rate")
                or field.endswith("_lr")
                or "lr_pattern." in key.value
            ):
                _format_rate(value)
            elif field == "lr_pattern" and isinstance(value, yaml.MappingNode):
                for _, rate in value.value:
                    _format_rate(rate)
        return node


resolve_exponents(_RecipeDumper)


def recipe_yaml(data, *, sort_keys=False, default_flow_style=False):
    return yaml.dump(
        data,
        Dumper=_RecipeDumper,
        allow_unicode=True,
        sort_keys=sort_keys,
        default_flow_style=default_flow_style,
    )
