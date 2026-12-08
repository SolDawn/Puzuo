"""Validate questions and render Puzuo text templates for preparation and inference."""

from bisect import bisect_right
from dataclasses import dataclass
import re
from secrets import token_hex

from jinja2 import StrictUndefined, TemplateError, meta, nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

from ..formats import NATIVE_TEMPLATE_FORMAT
from .catalog import component_name, template_header
from .contracts import Conflict, DiagnosticError
from .extensions import validate_component_versions
from .pointwise import describe
from .readouts import reads_candidates, resolve_readout
from .settings import ATTENTION_MODES, DEFAULT_READOUT
from .tasks import (
    question_options,
    resolve_task_layout,
    resolve_tasks,
    validate_answer_codes,
)

FIELDS = {
    "format_id",
    "types",
    "attention",
    "max_prompt_tokens",
    "labels",
    "label_tokens",
    "head_file",
    "temperature",
    "name",
    "body",
    "readout",
    "readout_options",
    "components",
    "component_code",
    "data_components",
    "deployment",
    "dependencies",
    "calibration",
    "question_schema",
    "question_layout",
}


@dataclass
class QuestionPrompt:
    kind: str
    keys: list
    descriptions: list
    rows: list
    input_ids: list
    prefix_length: int
    text: str
    candidate_positions: list[int] | None = None
    question_position: int | None = None


def refuse(message):
    raise ValueError(message)


def prompt_environment(labels_for=None):
    env = ImmutableSandboxedEnvironment(undefined=StrictUndefined)
    env.filters["describe"] = describe
    env.globals.update(refuse=refuse, labels_for=labels_for)
    return env


def template_settings(body):
    settings = template_header(body)
    if "name" in settings:
        component_name(settings.pop("name"))
    if "types" in settings:
        raise ValueError(
            "move types from the template header to the top level of model.yaml"
        )
    if unknown := settings.keys() - {"material_separator", "score_anchor"}:
        raise ValueError(
            f"unknown prompt markers: {', '.join(sorted(map(str, unknown)))}"
        )
    anchor = settings.get("score_anchor")
    for name, value in settings.items():
        if name == "score_anchor" and isinstance(value, dict):
            if not value or not all(
                isinstance(key, str)
                and key.strip()
                and isinstance(marker, str)
                and marker.strip()
                for key, marker in value.items()
            ):
                raise anchor_error(
                    "score_anchor mapping requires model types and nonempty text markers"
                )
            continue
        if value is not None and (not isinstance(value, str) or not value.strip()):
            message = f"{name} must be nonempty text or null"
            if name == "score_anchor":
                raise anchor_error(message)
            raise ValueError(message)
    separator = settings.get("material_separator")
    if separator is not None and separator in (
        anchor.values() if isinstance(anchor, dict) else (anchor,)
    ):
        raise ValueError(
            "material_separator and score_anchor must use different markers"
        )
    return settings


def parse_prompt(env, body):
    try:
        source = env.parse(body)
    except TemplateError as exc:
        raise ValueError(f"invalid prompt template: {exc}") from exc
    if (
        next(
            source.find_all(
                (nodes.Include, nodes.Extends, nodes.Import, nodes.FromImport)
            ),
            None,
        )
        is not None
    ):
        raise ValueError(
            "prompt templates must be self-contained: put included or imported content in the same template file"
        )
    return source


class TemplateQuestion(dict):
    """Question fields exposed to Jinja and the marker bound to this rendered question."""

    def __init__(self, fields, marker):
        super().__init__(fields)
        self._marker = marker

    def set_score_anchor(self):
        if self._marker is None:
            raise anchor_error(
                "question.set_score_anchor() requires score_anchor in the template header"
            )
        return self._marker


def check_template_anchors(source, score_anchor, *, joint):
    names = meta.find_undeclared_variables(source)
    if joint and "question" in names:
        raise ValueError(
            "joint templates receive questions; use each question inside the loop"
        )
    if not joint and "questions" in names:
        raise ValueError(
            "template uses the joint questions collection; expected templates/joint/"
        )
    calls = [
        call
        for call in source.find_all(nodes.Call)
        if isinstance(call.node, nodes.Getattr) and call.node.attr == "set_score_anchor"
    ]
    if calls and score_anchor is None:
        raise anchor_error(
            "question.set_score_anchor() requires score_anchor in the template header"
        )
    if any(
        call.args or call.kwargs or call.dyn_args or call.dyn_kwargs for call in calls
    ):
        raise anchor_error("question.set_score_anchor() takes no arguments")
    if joint and not calls:
        raise anchor_error(
            "joint templates must render question.set_score_anchor() once per question"
        )
    return bool(calls)


def has_candidate_positions(source):
    return any(
        name.ctx == "load" and name.name == "options_text"
        for name in source.find_all(nodes.Name)
    ) or any(
        isinstance(call.node, nodes.Name) and call.node.name == "candidate_end"
        for call in source.find_all(nodes.Call)
    )


def material(value):
    return describe(value).replace("<|", "＜|").replace("|>", "|＞")


class CandidatePositionError(ValueError):
    """The rendered prompt did not identify one token per candidate."""


def candidate_tokens(tokenizer, text, marker, keys):
    """Remove render-only markers and find candidate ends in one full tokenization."""
    pattern = re.compile(re.escape(marker) + r"(\d+)\]")
    chunks, ends = [], {}
    start = clean_length = 0
    for match in pattern.finditer(text):
        index = int(match[1])
        chunk = text[start : match.start()]
        content = chunk.rstrip()
        if not content or index in ends:
            raise CandidatePositionError(
                "candidate_end must follow each candidate's text exactly once"
            )
        ends[index] = (clean_length + len(content) - 1, clean_length + len(chunk))
        chunks.append(chunk)
        clean_length += len(chunk)
        start = match.end()
    if ends.keys() != set(range(len(keys))):
        missing = [key for index, key in enumerate(keys) if index not in ends]
        raise CandidatePositionError(
            f"render options_text or mark each candidate with candidate_end(option.key); missing {missing}"
        )
    chunks.append(text[start:])
    text = "".join(chunks)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [
        (begin, end, i)
        for i, (begin, end) in enumerate(encoded["offset_mapping"])
        if end > begin
    ]
    token_starts = [begin for begin, _, _ in offsets]
    positions = []
    for index, key in enumerate(keys):
        character, boundary = ends[index]
        token = bisect_right(token_starts, character) - 1
        if (
            token < 0
            or offsets[token][1] <= character
            or text[boundary : offsets[token][1]].strip()
        ):
            raise CandidatePositionError(
                f"candidate {key!r}: end falls inside a token; add a separator after the candidate"
            )
        positions.append(offsets[token][2])
    if len(set(positions)) != len(positions):
        raise CandidatePositionError("candidate ends must refer to distinct tokens")
    return text, encoded["input_ids"], positions


def material_tokens(tokenizer, text, boundary):
    """Tokenize the visible prompt and map the material end to a token boundary."""
    issue = "the material boundary falls inside a token; use a separator that ends at a token boundary"
    if tokenizer.is_fast:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        prefix_length = 0
        for index, (begin, end) in enumerate(encoded["offset_mapping"]):
            if end <= begin:
                continue
            if begin >= boundary:
                break
            if end > boundary and text[boundary:end].strip():
                if text[begin:boundary].strip():
                    raise ValueError(issue)
                break
            prefix_length = index + 1
    else:
        ids = tokenizer.encode(text, add_special_tokens=False)
        prefix = tokenizer.encode(text[:boundary], add_special_tokens=False)
        if ids[: len(prefix)] != prefix:
            raise ValueError(issue)
        prefix_length = len(prefix)
    if not 0 < prefix_length < len(ids):
        raise ValueError(
            "material_separator must separate the material from the question"
        )
    return ids, prefix_length


def anchor_error(message):
    return DiagnosticError(Conflict("template.anchor", "template", message))


def scoring_token(tokenizer, marker):
    if marker is None:
        raise anchor_error("question-last requires score_anchor in the template header")
    ids = tokenizer.encode(marker, add_special_tokens=False)
    if len(ids) != 1:
        raise anchor_error(
            f"score_anchor must encode to one scoring token; {marker!r} produced {len(ids)}"
        )
    token = ids[0]
    text = tokenizer.decode([token], clean_up_tokenization_spaces=False)
    if not any(character.isalnum() for character in text):
        raise anchor_error(
            f"score_anchor must contain a letter or digit; got token {token} {text!r}"
        )
    return token


class DecisionPrompt:
    def __init__(self, tokenizer, spec, *, shared_prefix_training=False):
        self.spec = spec
        validate_component_versions(spec.get("components", {}))
        self.readout = spec.get("readout", DEFAULT_READOUT)
        self.readout_impl = resolve_readout(
            self.readout,
            options=spec.get("readout_options"),
            shared_prefix_training=shared_prefix_training,
        )
        self.validate_readout_prompt = getattr(
            self.readout_impl, "validate_prompt", None
        )
        format_id = spec.get("format_id")
        body = spec.get("body")
        if (
            format_id != NATIVE_TEMPLATE_FORMAT
            or set(spec) - FIELDS
            or not isinstance(body, str)
            or not body.strip()
        ):
            raise ValueError("expected a Puzuo prompt template with a body")
        self.tokenizer = tokenizer
        self.attention = spec.get("attention", "causal")
        if self.attention not in ATTENTION_MODES:
            raise ValueError(f"unsupported attention mode: {self.attention!r}")
        self.candidate_scoring = reads_candidates(self.readout_impl)
        self.labels, self.tasks, self.limits = resolve_task_layout(spec)
        self.view_labels = dict(self.labels)
        if "choice" in self.labels and "noul" not in self.labels:
            # Generated candidate questions need false/true rows even in a choice-only recipe.
            binary = spec["labels"].get("noul", self.labels["choice"][:2])
            if len(binary) == 2:
                validate_answer_codes("noul", binary)
                self.view_labels["noul"] = binary
        self.view_tasks = resolve_tasks(self.view_labels)
        self.max_tokens = spec.get("max_prompt_tokens", 8192)
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_prompt_tokens must be a positive integer")
        self.joint = spec.get("question_layout", "independent") == "joint"
        if self.joint != callable(getattr(self.readout_impl, "read_questions", None)):
            raise ValueError(
                "joint layout requires a per-question anchor readout (question-anchor)"
            )
        self.question_last = (
            getattr(self.readout_impl, "question_pooling", None) == "last"
        )
        settings = template_settings(body)
        self.material_separator = settings.get("material_separator")
        self.has_material = bool(self.material_separator)
        self.model_type = (
            spec.get("components", {})
            .get("backbone", {})
            .get("profile", {})
            .get("model_type")
        )
        anchor = settings.get("score_anchor")
        self.score_anchor = (
            anchor.get(self.model_type, anchor.get("default"))
            if isinstance(anchor, dict)
            else anchor
        )
        if isinstance(anchor, dict) and self.score_anchor is None:
            raise anchor_error(
                f"score_anchor has no entry for model_type {self.model_type!r} and no default"
            )
        self.score_token = None
        all_labels = list(
            dict.fromkeys(
                label for codes in self.view_labels.values() for label in codes
            )
        )
        self.row_of = {label: row for row, label in enumerate(all_labels)}
        self.token_labels = spec.get("label_tokens") == "standalone"
        self.row_ids = self.answer_token_ids(all_labels)
        env = prompt_environment(self.labels_for)
        try:
            source = parse_prompt(env, body)
            self.uses_anchor_method = check_template_anchors(
                source, self.score_anchor, joint=self.joint
            )
            self.renders_candidate = any(
                node.ctx == "load" and node.name == "candidate"
                for node in source.find_all(nodes.Name)
            )
            self.has_candidate_anchors = has_candidate_positions(source)
            self.template = env.from_string(source)
        except TemplateError as exc:
            raise ValueError(f"invalid prompt template: {exc}") from exc

        if self.joint:
            ids = tokenizer.encode(self.score_anchor, add_special_tokens=False)
            if (
                len(ids) != 1
                or tokenizer.decode(ids, clean_up_tokenization_spaces=False)
                != self.score_anchor
            ):
                raise anchor_error(
                    f"joint score_anchor {self.score_anchor!r} must encode to one existing token and decode to the same text"
                )
            self.score_token = ids[0]
        elif self.question_last:
            self.score_token = scoring_token(tokenizer, self.score_anchor)

    def labels_for(self, kind, count):
        return self.view_labels[kind][:count]

    def chat(self, system=None, thinking=False, caller=None):
        if (
            caller is None
            or (system is not None and not isinstance(system, str))
            or type(thinking) is not bool
        ):
            raise ValueError(
                "chat() requires a call block with optional system text and a boolean thinking flag"
            )
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": caller()})
        return self.tokenizer.apply_chat_template(
            # A checkpoint template may otherwise insert today's date into cached prompts.
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
            date_string="",
        )

    def render_request(self, state, questions):
        if self.joint:
            from .joint import joint_prompts

            yield from joint_prompts(self, state, questions)
        else:
            for key, question in questions.items():
                try:
                    yield {key: self.render(state, key, question)}
                except ValueError as exc:
                    raise ValueError(f"question {key!r}: {exc}") from exc

    def answer_token_ids(self, labels):
        if not self.token_labels:
            return list(range(len(labels)))
        row_ids = []
        for label in labels:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if (
                len(ids) != 1
                or self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
                != label
            ):
                raise ValueError(f"label {label!r} is not one standalone token")
            row_ids.append(ids[0])
        if len(set(row_ids)) != len(row_ids):
            raise ValueError("answer codes must map to distinct token IDs")
        return row_ids

    def render(self, state, question_id, question):
        kind = question.get("type")
        enabled = self.view_labels if "_candidate" in question else self.labels
        if not isinstance(kind, str) or kind not in enabled:
            raise ValueError(f"unsupported question type: {kind!r}")
        criteria = question.get("criteria")
        keys, descriptions = question_options(
            self.view_tasks[kind], kind, criteria, self.spec, len(enabled[kind])
        )
        labels = self.labels_for(kind, len(keys))
        options = [
            {
                "index": i,
                "label": label,
                "visible_label": label,
                "key": key,
                "description": description,
            }
            for i, (label, key, description) in enumerate(
                zip(labels, keys, descriptions)
            )
        ]
        anchor_marker = (
            f"[puzuo-anchor-{token_hex(16)}]" if self.uses_anchor_method else None
        )
        context = TemplateQuestion(
            {
                "key": question_id,
                "type": kind,
                "instructions": question.get("instructions"),
                "given": sorted(question),
                "criteria": criteria,
            },
            anchor_marker,
        )
        marker = f"[puzuo-{token_hex(8)}:" if self.candidate_scoring else ""
        candidate_indices = (
            {key: index for index, key in enumerate(keys)} if marker else {}
        )

        def candidate_end(key):
            if not marker:
                return ""
            if not isinstance(key, str) or key not in candidate_indices:
                raise CandidatePositionError(
                    f"candidate_end received unknown candidate {key!r}"
                )
            return f"{marker}{candidate_indices[key]}]"

        options_text = "\n".join(
            f"{label}. {describe(key if description is None else description)}{candidate_end(key)}"
            for key, label, description in zip(keys, labels, descriptions)
        )
        try:
            text = self.template.render(
                state=state,
                question=context,
                options=options,
                candidate=question.get("_candidate"),
                material=material,
                material_text=material(state),
                question_text=describe(context["instructions"])
                if context["instructions"] is not None
                else "",
                options_text=options_text,
                model_type=self.model_type,
                chat=self.chat,
                candidate_end=candidate_end,
                question_last=self.question_last,
            )
        except TemplateError as exc:
            raise ValueError(f"unable to render prompt: {exc}") from exc
        if anchor_marker is not None:
            if self.question_last and (
                text.count(anchor_marker) != 1 or not text.endswith(anchor_marker)
            ):
                raise anchor_error(
                    "render question.set_score_anchor() exactly once at the end for question-last"
                )
            text = text.replace(anchor_marker, self.score_anchor)
        if "_candidate" in question and not self.renders_candidate:
            raise ValueError(
                "pointwise views require the template to render candidate.key or candidate.description"
            )
        text, ids, positions, prefix_length = self.tokenize_rendered(text, marker, keys)
        prompt = QuestionPrompt(
            kind,
            keys,
            descriptions,
            [self.row_of[label] for label in labels],
            ids,
            prefix_length,
            text,
            positions,
        )
        if self.validate_readout_prompt:
            self.validate_readout_prompt(prompt)
        return prompt

    def tokenize_rendered(self, text, marker, keys):
        positions = None
        prefix_length = 0
        if marker:
            text, ids, positions = candidate_tokens(self.tokenizer, text, marker, keys)
        separator = self.material_separator
        boundary = 0
        if separator is not None:
            start = text.find(separator)
            if start < 0 or start != text.rfind(separator):
                raise ValueError(
                    f"the rendered prompt must contain exactly one material_separator {separator!r}"
                )
            boundary = start + len(separator)
        if not marker:
            if self.attention == "causal":
                ids = self.tokenizer.encode(text, add_special_tokens=False)
            elif not boundary:
                raise ValueError(
                    "prefix/blocks attention requires material_separator in the template header"
                )
            else:
                ids, prefix_length = material_tokens(self.tokenizer, text, boundary)
        if not ids:
            raise ValueError("the rendered prompt has no tokens")
        if self.score_token is not None:
            if not text.endswith(self.score_anchor) or ids[-1] != self.score_token:
                actual = self.tokenizer.decode(
                    [ids[-1]], clean_up_tokenization_spaces=False
                )
                raise anchor_error(
                    f"score_anchor expected final token {self.score_token}, got {ids[-1]} "
                    f"{actual!r}; place it last and remove trailing text or whitespace"
                )
            occurrences = ids.count(self.score_token)
            if occurrences != 1:
                raise anchor_error(
                    f"score_anchor {self.score_anchor!r} (token {self.score_token}) must occur "
                    f"exactly once in the rendered prompt; found {occurrences}"
                )
        if len(ids) > self.max_tokens:
            raise ValueError(f"prompt is {len(ids)} tokens, limit is {self.max_tokens}")
        return text, ids, positions, prefix_length
