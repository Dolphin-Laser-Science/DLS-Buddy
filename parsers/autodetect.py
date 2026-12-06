"""
parsers/autodetect.py
=====================

The one place that answers "which parser reads this file?".

**Why this is a module and not a method on the window.** The contract used to live in two
hand-copied loops (`MainWindow._autodetect`, shared by the DLS and SLS routes, and
`UtilitiesModule._autodetect_trace`) plus three generic fallbacks, and the five call sites
disagreed with each other about their sentinels. A remediation round taught one loop the
new rule and left the others as they were, so a trace or SLS file with a bad column still
reported as "unrecognised format" — the very defect the round existed to fix, standing one
file over. Hoisting it here gives one shared mechanism instead of N hand-added
predicates.

It cannot live in `gui/main_window.py`, because `main_window` imports `utilities_module`
and a helper there would be unreachable from the trace route — which is precisely the seam
the previous attempt stopped at.

**Invariant 2 holds.** This module imports only `base_parser`; the parser list is an
argument, and no parser class is named here. `Detection` deliberately carries **no** parser
name: an earlier version had `parser_name` / `malformed_parser` fields that every path wrote
and nothing read, and a name in scope is a name someone eventually branches on. They are
gone until a message actually needs one, and the GUI does not branch on parser identity.

**A commit failure is RECORDED, not raised.** Re-raising inside the loop would make the
load hostage to parser ORDER: a foreign file that happens to trip an earlier parser's
post-commit raise would abort before its own parser is ever tried. Measured across
`test-data/` that has no live instance today, but it is a real hazard and it is cheaper to
remove structurally than to pin. So the loop keeps going, and a later winner discards the
recorded error — which means a mis-classified raise site cannot make one parser's failure
pre-empt another parser's success.

**What it does NOT buy.** A mis-classified site can lose a file: every loader skips the
generic fallback when `malformed` is set (deliberately — see `_finish_load`), so a commit
point set one call too early turns "falls through and loads as a plain two-column table"
into "not loaded, with a misleading report". The classification is therefore held
behaviourally, over every committed file under `test-data/Real/` walked through the three
autodetect lists (the generic fallbacks stay out by design), rather than argued: no file is
diagnosed as malformed by a parser that does not own it, each parser's accepted set is fixed
by identity, and a foreign plain file comes back with `malformed is None`. That behaviour,
held over the whole corpus, is the reason a per-parser review is enough; this loop's
deferral is not.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence

from parsers.base_parser import MalformedDataError, ParseError


@dataclass(frozen=True)
class Detection:
    """What `autodetect` found. One sentinel, not two.

    `previews` is always a list, never None: both old "nothing matched" sentinels (`None`
    from the DLS/SLS loop, `[]` from the trace loop) collapse to one falsy value, so every
    call site's `if not detection.previews:` reads identically. That frees `None` at the
    two functions that own a dialog to mean exactly one thing — "nothing to load and the
    user has already been dealt with".
    """

    previews: list = field(default_factory=list)
    malformed: Optional[MalformedDataError] = None
    #: The operating system's message when it refused to let the file be read (a lock
    #: another program holds, a permission), so no parser was asked; None otherwise.
    read_refused: Optional[str] = None

    def reason(self, basename: str) -> str:
        """The `'<file>: <why>'` line for the malformed-file report. '' when there is none.

        Formatted here so the two loaders that render it cannot drift apart in wording.
        """
        return f'{basename}: {self.malformed}' if self.malformed is not None else ''

    def refusal(self, basename: str) -> str:
        """The `'<file>: <OS message>'` line for the refused-read report, formatted here
        for the same reason as `reason`. '' when the read was not refused."""
        return f'{basename}: {self.read_refused}' if self.read_refused is not None else ''


def autodetect(path: str, parser_classes: Sequence[type], *,
               skip_missing_file: bool = False) -> Detection:
    """Try each parser in order; return the first one whose previews are non-empty.

    Parameters
    ----------
    path
        The file to read.
    parser_classes
        Instrument parsers, in priority order. Generic (lenient) parsers must NOT be in
        this list -- they match anything, so they are the explicit fallback each caller
        applies afterwards.
    skip_missing_file
        Whether a parser's `FileNotFoundError` is skipped like a refusal (True) or
        propagates (False, the default). The trace route passes True
        (`app/loading.py::detect_trace`); the DLS and SLS loaders keep the default. Each
        route's choice is its own call.

    Returns
    -------
    Detection
        `previews` non-empty on a match. Otherwise `malformed` carries the FIRST
        post-commit failure seen, if any -- see the module docstring on why it is recorded
        rather than raised, and why "first" rather than "last". `read_refused` carries the
        operating system's message when it refused the read probe, and then no parser was
        asked.

    The read probe. Before any parser, one byte is read, because a parser turns an OS
    refusal (a lock another program holds, a permission) into a plain `ParseError`, and the
    file would otherwise be reported as a format nothing matched. A missing file is left to
    the parsers, so `skip_missing_file` keeps its meaning; a directory is not probed, since
    opening one raises `PermissionError` on Windows without any read being refused.
    """
    if not os.path.isdir(path):
        try:
            with open(path, 'rb') as handle:
                handle.read(1)
        except FileNotFoundError:
            pass
        except OSError as exc:
            return Detection([], read_refused=str(exc))
    first: Optional[MalformedDataError] = None
    for parser_cls in parser_classes:
        try:
            previews = parser_cls().parse(path)
        except MalformedDataError as exc:
            # MUST precede `except ParseError` -- MalformedDataError is a subclass, so the
            # other order silently swallows it. This is the single mechanical fact that
            # made the previous attempt's handler dead code.
            if first is None:
                first = exc
            continue
        except ParseError:
            continue                      # not this format; try the next
        except FileNotFoundError:
            if skip_missing_file:
                continue
            raise
        if previews:
            return Detection(previews)
    return Detection([], first)
