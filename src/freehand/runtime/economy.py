"""Opt-in token economy: working habits that save round trips, and command output without what says nothing."""
from __future__ import annotations

import re

SILENCE = "Write no commentary between calls. "       # left out when progress updates are on: they win
PROMPT = f"""
## Token economy
Every request re-reads the whole conversation, and reasoning and output cost the most. Save on how you work, never on
what you deliver: cover the scope, edge cases and tests you would cover without this section.
- Commands already start in the working directory; do not prefix them with cd.
- Start with one command that shows the layout, finds the names the task mentions in source and tests, and runs the
  tests for the files involved. Note the pass count: later it must not drop, and nothing new may fail.
- Read files in ranges, each part once; output over 16,000 characters is cut in the middle. Before adding to a file,
  list the names it defines, so that a new one does not replace an existing one.
- When you catch yourself working out by hand what code would do, stop and run a few lines instead.
- Edit and check in one command (edit && lint && test), quiet, showing only failures. Pass text that contains quotes
  or backslashes through a quoted heredoc (<<'EOF'), not through nested escaping.
- Before you finish, go through the task sentence by sentence: each behaviour, example and "keep working" clause needs
  one command or test that exercised it. Then stop: do not repeat a check that passed or print what you wrote.
- When a command fails twice in the same way, change the approach.
- {SILENCE}End with a few lines: what changed and anything left open.
"""
MAX_CHARS = 16000
_ESCAPES = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_REPEATS = 4


def compact(text: str) -> str:
    """The text a terminal would end up showing: no escape sequences, only the last state of a line redrawn with
    carriage returns, and runs of the same line once, each with a count of what was left out. The saved
    output file keeps everything."""
    out: list[str] = []
    last, run = None, 0

    def close() -> None:
        if last is not None:
            out.extend([last] * run if run < _REPEATS else [last, f"…[the line above {run - 1} more times]…"])

    text = _ESCAPES.sub("", text)
    end = "\n" if text.endswith("\n") else ""                 # it closes the last line: not one more, empty, line
    for line in text[:len(text) - len(end)].split("\n"):
        states = line.rstrip("\r").split("\r")
        crlf = "\r" if line.endswith("\r") else ""
        line = states[-1] + (f" …[{len(states) - 1} earlier states of this line]…" if len(states) > 1 else "") + crlf
        if line == last:
            run += 1
            continue
        close()
        last, run = line, 1
    close()
    return "\n".join(out) + end
