"""Bind the framework's bundled templates to a particular deployment."""

import hashlib
import json
from itertools import takewhile
import re

from jinja2 import meta, nodes

from ..core.catalog import TEMPLATE_HEADER
from ..core.templates import parse_prompt, prompt_environment

# Specialization relies on the precise structure of the standard independent template.
INDEPENDENT_TEMPLATE_SHA256 = (
    "02c20e0d7b61ff4f9c86715e926d2d1ca66e4efe13c352c0787753c552ff8f12"
)
OPTION_END_OUTPUT = re.compile(r"\{\{(-?)\s*option\s*\.\s*end\s*(-?)\}\}")
RIGHT_TRIM = re.compile(r"-[}%#]}\s*$")
LEFT_TRIM_OR_END = re.compile(r"\s*(?:\{[{%#]-|$)")


def without_component_header(body):
    match = TEMPLATE_HEADER.match(body)
    if match is None:
        return body
    rest = body[match.end() :]
    return rest.lstrip() if match[0].endswith("-#}") else rest


def without_option_end(source):
    """Drop standalone candidate markers without changing the rendered prompt."""
    if not OPTION_END_OUTPUT.search(source):
        return source
    # Jinja normalizes line endings before lexing. Keep the source newline while
    # locating spans so rendering can apply its usual trailing-newline behavior.
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    env = prompt_environment().overlay(keep_trailing_newline=True)
    output = []
    cursor = copied = start = 0
    for _, kind, value in env.lex(source):
        position = source.index(value, cursor)
        cursor = position + len(value)
        if kind == "variable_begin":
            start = position
        if kind != "variable_end":
            continue
        end = position + len(value.rstrip())
        if match := OPTION_END_OUTPUT.fullmatch(source, start, end):
            left, right = match.groups()
            output.append(source[copied:start])
            # An empty comment can carry trimming flags and keeps neighboring
            # Jinja delimiters and whitespace from interacting across this span.
            if (
                left
                or right
                or source[max(0, start - 1) : start] == "{"
                or RIGHT_TRIM.search(source, copied, start)
                or LEFT_TRIM_OR_END.match(source, end)
            ):
                output.append(f"{{#{left} {right}#}}")
            copied = end
    return "".join(output) + source[copied:]


def uses_runtime_option(template, names):
    if "option" in names:
        return False
    option_targets = {
        id(loop.target)
        for loop in template.find_all(nodes.For)
        if isinstance(loop.target, nodes.Name)
        and loop.target.name == "option"
        and isinstance(loop.iter, nodes.Name)
        and loop.iter.name == "options"
    }
    # A custom template can assign these names to values it defines itself.
    return all(
        name.ctx == "load" or id(name) in option_targets
        for name in template.find_all(nodes.Name)
        if name.name in {"option", "options"}
    )


def conditional_candidate_prompt(candidate, question):
    """Keep a single copy of the shared lines surrounding the candidate view."""
    first, second = (
        candidate.splitlines(keepends=True),
        question.splitlines(keepends=True),
    )
    head = sum(
        1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(first, second))
    )
    suffix = list(
        takewhile(
            lambda pair: pair[0] == pair[1],
            zip(reversed(first[head:]), reversed(second[head:])),
        )
    )
    tail = len(suffix)
    return "".join(
        [
            *first[:head],
            "{% if candidate %}",
            *first[head : len(first) - tail],
            "{% else %}",
            *second[head : len(second) - tail],
            "{% endif %}",
            *first[len(first) - tail :],
        ]
    )


def independent_template(body, prompt, *, pointwise, separator):
    # Render only the static dimensions of the builtin. Symbolic text preserves
    # Jinja variables and the options loop for the deployment renderer.
    if separator is None:
        boundary = ""
    elif prompt.attention in ("prefix", "blocks"):
        boundary = "{{ markers.material_separator }}"
    elif any(tag in separator for tag in ("{{", "{%", "{#", "\r")):
        boundary = "{{ " + json.dumps(separator, ensure_ascii=False) + " }}"
    else:
        boundary = separator

    template = prompt_environment().from_string(body)
    end = "{{ option.end }}" if prompt.candidate_scoring else ""
    end += r'{% if not loop.last %}{{ "\n" }}{% endif %}{% endfor %}'

    def render(candidate):
        return template.render(
            model_type=prompt.model_type,
            question_last=prompt.question_last,
            input={"material": "{{ input.material }}"},
            markers={"material_separator": boundary},
            question={"text": "{{ question.text }}", "anchor": "{{ question.anchor }}"},
            candidate={"text": "{{ candidate.text }}"} if candidate else None,
            binary_text={"option": "{{ binary_text[option.key] }}"},
            options=[
                {
                    "key": "option",
                    "label": "{% for option in options %}{{ option.label }}",
                    "text": "{{ option.text }}",
                    "end": end,
                }
            ],
        )

    if not pointwise:
        return render(False)
    candidate = render(True)
    if all(task.pointwise for task in prompt.tasks.values()):
        return candidate
    return conditional_candidate_prompt(candidate, render(False))


def export_prompt(body, prompt, choice_strategy):
    layout = "joint" if prompt.joint else "independent"
    pointwise = choice_strategy == "pointwise" and any(
        task.pointwise for task in prompt.tasks.values()
    )
    source = without_component_header(body)
    specialized = (
        layout == "independent"
        and hashlib.sha256(source.encode("utf-8")).hexdigest()
        == INDEPENDENT_TEMPLATE_SHA256
    )
    names = set()
    if specialized:
        source = independent_template(
            body, prompt, pointwise=pointwise, separator=prompt.material_separator
        )
        # A final literal newline produced by the first render must survive Jinja's
        # removal of the source file's own final newline during the second render.
        if source.endswith("\n"):
            source += "\n"
    else:
        template = parse_prompt(prompt_environment(), source)
        names = meta.find_undeclared_variables(template)
        if (
            layout == "independent"
            and not prompt.candidate_scoring
            and OPTION_END_OUTPUT.search(source)
            and uses_runtime_option(template, names)
        ):
            source = without_option_end(source)

    settings = {"layout": layout, "max_tokens": prompt.max_tokens}
    if prompt.score_anchor is not None and (
        prompt.joint or prompt.question_last or (not specialized and prompt.uses_anchor)
    ):
        settings["score_anchor"] = prompt.score_anchor
    if (
        layout == "independent"
        and prompt.material_separator is not None
        and (not specialized or prompt.attention in ("prefix", "blocks"))
    ):
        settings["material_separator"] = prompt.material_separator
    if prompt.chat_system is not None:
        settings["chat_system"] = prompt.chat_system
    if pointwise or "binary_text" in names:
        settings["binary_text"] = prompt.binary_text
    return settings, source
