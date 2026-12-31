"""Keyboard and line-oriented input for the recipe wizard."""

from importlib.util import find_spec
import os
from shutil import get_terminal_size
import sys
from textwrap import fill

from .terminal import styled


class Back(Exception):
    pass


class Cancel(Exception):
    pass


def interactive():
    return (
        sys.stdin.isatty()
        and sys.stderr.isatty()
        and os.getenv("TERM") != "dumb"
        and find_spec("prompt_toolkit") is not None
    )


def warn(message):
    print(styled("  ! ", "1;33") + str(message))


def keyboard(message, names, directory, file):
    from prompt_toolkit import ANSI, PromptSession
    from prompt_toolkit.completion import PathCompleter
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.output import create_output
    from prompt_toolkit.output.vt100 import Vt100_Output

    position = 0
    bindings = KeyBindings()
    if names:

        @bindings.add("up")
        @bindings.add("down")
        def move(event):
            nonlocal position
            delta = 1 if event.key_sequence[0].key == "down" else -1
            position = (position + delta) % len(names)
            event.current_buffer.reset()

    output = create_output(stdout=sys.stderr)
    if isinstance(output, Vt100_Output):
        # No cursor-position query on terminals that cannot reply (e.g. a PTY).
        output.enable_cpr = False
    session: PromptSession[str] = PromptSession(
        output=output,
        key_bindings=bindings,
        completer=PathCompleter(only_directories=directory, expanduser=True)
        if directory or file
        else None,
        complete_while_typing=False,
        erase_when_done=bool(names),
    )
    answer = session.prompt(lambda: ANSI(message(position)))
    return answer, position


def menu(options, position):
    width = max(32, min(94, get_terminal_size().columns - 2))
    lines = []
    for index, (name, description) in enumerate(options.items()):
        active = index == position
        marker = "◆" if active else "·"
        lines.append(
            styled(f"  {marker} {index + 1:>2}  {name}", "1;36" if active else "1")
        )
        lines.append(
            styled(
                fill(
                    description,
                    width,
                    initial_indent="        ",
                    subsequent_indent="        ",
                ),
                "2",
            )
        )
    return "\n".join(lines) + "\n"


def prompt(label, default="", *, options=None, directory=False, file=False):
    names = list(options or {})

    def message(position):
        value = names[position] if names else default
        hint = styled(f" [{value}]", "2") if value else ""
        prefix = menu(options, position) if options else ""
        return prefix + styled("  › ", "1;36") + label + hint + "  "

    if interactive():
        answer, position = keyboard(message, names, directory, file)
    else:
        answer, position = input(message(0)), 0
        if not sys.stdin.isatty():
            print()
    answer = answer.strip()
    if answer.lower() == "q":
        raise Cancel
    if answer.lower() == "b":
        raise Back
    return answer or (names[position] if names else default)


def choose(options, blocked=None):
    """Accept a number or an exact component name, always from the visible set."""
    # Keep explanations in scrollback even after the interactive menu closes.
    if blocked:
        width = max(32, min(94, get_terminal_size().columns - 2))
        print(styled(f"  Unavailable · {len(blocked)}", "1;33"))
        for name, reason in blocked.items():
            print(
                styled(
                    fill(
                        f"× {name}  {reason}",
                        width,
                        initial_indent="  ",
                        subsequent_indent="      ",
                        break_on_hyphens=False,
                    ),
                    "2",
                )
            )
    print(styled(f"  Available · {len(options)}", "1;32"))
    numbered = {str(i): name for i, name in enumerate(options, 1)}
    while True:
        answer = prompt("Number or name", options=options)
        name = numbered.get(answer, answer)
        if name in options:
            if interactive():
                print(styled("  ✓  " + name, "1;32"))
            return name
        if blocked and name in blocked:
            warn(f"{name} is unavailable. {blocked[name]}")
        else:
            warn("Choose one of the listed options, or b to change an earlier choice.")
