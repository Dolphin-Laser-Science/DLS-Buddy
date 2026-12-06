"""The notes block: the one place a result surface shows its notes.

A surface that shows results owns one :class:`NotesBlock`, pinned under the widget that
shows the values. It is fed the results the surface shows and renders, for each
distinct precondition code among them, one line under the surface,
``⚠ᵃ PDI 0.914 > 0.3, the cumulant limit (§3.2.1)``, the runs named or counted when the
surface shows several (``core.notes.grouped``, the message rule). The value a note
is about carries the same marker, ``24.2 ⚠ᵃ`` (:meth:`NotesBlock.marker`,
:meth:`NotesBlock.mark_item`). A click on a line or a marked cell opens the popup the help
badge uses, with the clause, the remedy from ``gui/note_text.py`` and the guide section; a
hover opens it too, through the Show-tooltips gate, which a click never obeys. A line that
fails no check and marks a value (``CALM_LINES``: a pick whose source has moved) is drawn
``ⓘᵇ`` on the calm qualifier tier, lettered in the same sequence, and only a calm marker
(``marker(..., calm=True)``) names it, never a ⚠ marker or a marked cell.

Nothing here composes a sentence: every word is the registry's clause, the remedy table's
imperative or a qualifier's vocabulary (``core.notes.vocabulary``). A record never reaches
the block (it goes to the Summary cell's tooltip and the export), but for the records of
``SHOWN_RECORDS``, two kinds named there: a residual weight the fit fell back to, and a
stored Mw a cross-sample readout left out. Each is one plain line after the lettered ones,
with no glyph, no letter, no alarm colour and no marker at any value, since it fails no
verdict, and it opens its popup on a click like any line. A qualifier is a word
on a row or column label (:func:`qualifier_words`), never a line. One record is words too:
a ``no_pm`` record, why a ± is absent beside its value, stands where the ± would print,
after the value and its marker, "10000 ⚠ᵃ (no ±: one correlogram)" (:func:`with_absent_pm`),
its clause in the label's tooltip (:func:`qualifier_tooltip`); never a line, never a row or
column label's words. A sentence loaded from an older session (a ``legacy`` note) is shown as a line, since
its kind was never recorded.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from core.note_registry import REGISTRY
from core.notes import (BASIS_CODES, RANGE_ENDINGS, REPEATS_CODES, SCREEN_SILENT,
                        SURFACE_SILENT, WHERE, WHERE_UNIT, Note,
                        basis_words, groups, notes_in, pm_held, qualifiers, render, vocabulary)
from gui.field_labels import has_honest_se
from gui.note_text import REMEDIES
from gui.theme import ThemedLabel
from gui.widgets import REPEATS_FIT_PM_HINT, REPEATS_PM_HINT

# The kinds a block shows as lettered lines; a qualifier never is, a record only below.
SHOWN_KINDS: Tuple[str, ...] = ('precondition', 'legacy')
# The records shown as a plain line, by name, two kinds and no other: a residual weight the
# fit fell back to, which the user did not choose; and a stored Mw a scaling or architecture
# readout left out (read off an intercept at or below zero), named, since the count of points
# left out alone reads as a missing Mw.
SHOWN_RECORDS: FrozenSet[str] = frozenset({'weight_fallback_uniform', 'weight_fallback_g1',
                                           'mw_left_out'})
# The lines that fail no check and mark a value, by name: a picked value whose source now
# gives another value or no longer lists it. Each is lettered in the one sequence with the
# alarm lines, drawn ⓘ on the calm `qualifier` tier, and named only by a calm marker.
CALM_LINES: FrozenSet[str] = frozenset({'pick_out_of_date', 'pick_unlisted'})
MARKER_GLYPH = '⚠'
CALM_GLYPH = 'ⓘ'
# The item data role a marked cell keeps its codes in, for the click popup.
CODES_ROLE = int(QtCore.Qt.ItemDataRole.UserRole) + 41
#: The block's lines a marked cell's letters name, by index: what its click shows.
LINES_ROLE = CODES_ROLE + 1
_SUPERSCRIPT = 'ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ'
GUIDE = 'Theory Guide'


def letter(index: int) -> str:
    """The superscript letter of the ``index``-th cause on a surface (a, b, ... z, then
    two letters)."""
    n = len(_SUPERSCRIPT)
    if index < n:
        return _SUPERSCRIPT[index]
    return _SUPERSCRIPT[index // n - 1] + _SUPERSCRIPT[index % n]


def shown_notes(source: Any) -> Tuple[Note, ...]:
    """The notes of ``source`` (a result, or a tuple of notes) a block shows as lettered
    lines, the ones a marker can name."""
    return tuple(n for n in notes_in(source) if isinstance(n, Note)
                 and (n.code == 'legacy' or n.code in REGISTRY
                      and REGISTRY[n.code].kind in SHOWN_KINDS))


def shown_records(source: Any) -> Tuple[Note, ...]:
    """The records of ``source`` a block shows as plain lines (``SHOWN_RECORDS``)."""
    return tuple(n for n in notes_in(source)
                 if isinstance(n, Note) and n.code in SHOWN_RECORDS)


def stored_value_notes(result: Any, fields: Sequence[str]) -> Tuple[Note, ...]:
    """The failed preconditions a stored sample ``result`` carries about the value fields
    ``fields``, written by the candidate or run that stored each value
    (``set_value_notes``): what a surface showing a stored value feeds its block, so the
    value carries the marker its source would. A legacy note from an older session marks
    no value and is left out."""
    return tuple(n for n in notes_in(result)
                 if isinstance(n, Note) and set(n.about) & set(fields)
                 and REGISTRY.get(n.code) is not None
                 and REGISTRY[n.code].kind == 'precondition')


def pm_shown(result: Any, attr: str) -> bool:
    """Whether the ± field ``attr`` of ``result`` is on screen: a ``*_se`` by `has_honest_se`,
    as the ± display decides it; a range (``core.notes.RANGE_ENDINGS``) where the result
    holds one (``core.notes.pm_held``: a shape fit's range across shapes keeps its value
    beside a range never formed, which a ``no_pm`` record names). Any other field is a
    value."""
    if attr.endswith('_se'):
        return has_honest_se(getattr(result, attr, None))
    if attr.endswith(RANGE_ENDINGS):
        return pm_held(result, attr)
    return True


def _applies(q: Note, result: Any, attrs: Sequence[str], whole: bool) -> bool:
    """A qualifier speaks to a label showing ``attrs``: it is about one of them (a ± word
    only beside a ± on screen, `pm_shown`, so a withheld one reads no estimator and a range
    never formed no range words), or, when ``whole``, about the whole fit."""
    if not q.about:
        return whole
    return any(pm_shown(result, a) for a in set(q.about) & set(attrs))


def absent_pm_notes(result: Any, attrs: Sequence[str] = ()) -> List[Note]:
    """The ``no_pm`` records of ``result`` about a ± field among ``attrs`` that is not on
    screen (`pm_shown`): why the ± of a value a surface shows is absent, each once."""
    out: List[Note] = []
    for n in notes_in(result):
        if (isinstance(n, Note) and n.code == 'no_pm' and n not in out
                and any(not pm_shown(result, a) for a in set(n.about) & set(attrs))):
            out.append(n)
    return out


def absent_pm_words(result: Any, attrs: Sequence[str] = ()) -> str:
    """Why the ± of a value ``result`` shows is absent, in its records' words, "no ±: one
    correlogram" (`absent_pm_notes`; several joined by ', '); '' beside a ± on screen."""
    return ', '.join(dict.fromkeys(vocabulary(n) for n in absent_pm_notes(result, attrs)))


def absent_pm_suffix(words: str) -> str:
    """What follows a value and its marker where its ± is absent, " (<words>)"; '' for no
    words. The one composition of that text: `with_absent_pm`, and every surface that holds
    the reason as words (a row built ahead of its cell, a rich-text readout that escapes
    them, a summary line that adds a bound's note), read it."""
    return f' ({words})' if words else ''


def with_absent_pm(text: str, result: Any, attrs: Sequence[str] = ()) -> str:
    """A value as a surface shows it, ``text`` with its marker already after it, then why
    its ± is absent: "10000 ⚠ᵃ (no ±: one correlogram)". The reason stands where a ± would
    print, after the value and its marker, so a cell that elides at the pane's edge cuts the
    reason and never the marker; a row or column label names what the number is and never
    the reason (a description of a source that names its ± names the reason in the ±'s
    place, `core.notes`' "Where a note goes"). ``text`` unchanged beside a ± on screen, or
    for no value."""
    return text + absent_pm_suffix(absent_pm_words(result, attrs)) if text else text


def shown_qualifiers(result: Any, attrs: Sequence[str] = (), *, whole: bool = True,
                     exclude: Iterable[str] = ()) -> List[Note]:
    """The qualifiers of ``result`` a label showing ``attrs`` speaks: each about one of
    them, and, when ``whole``, each about the whole fit, in ``core.notes.qualifiers``'
    order; never one true of every ± (``core.notes.SURFACE_SILENT``), which the guides say
    once, nor one the export alone names (``core.notes.SCREEN_SILENT``). ``exclude`` drops
    codes a label states otherwise (a column already headed 'apparent' for every row, a basis
    a cell prints after its ±, `pm_basis_suffix`)."""
    skip = set(exclude) | SURFACE_SILENT | SCREEN_SILENT
    return [q for q in qualifiers(result)
            if q.code not in skip and _applies(q, result, attrs, whole)]


def qualifier_words(result: Any, attrs: Sequence[str] = (), *, whole: bool = True,
                    exclude: Iterable[str] = ()) -> List[str]:
    """The vocabulary of :func:`shown_qualifiers`, each word once."""
    words: List[str] = []
    for q in shown_qualifiers(result, attrs, whole=whole, exclude=exclude):
        word = vocabulary(q)
        if word not in words:
            words.append(word)
    return words


def with_words(text: str, words: List[str]) -> str:
    """A shown value with its qualifier words (`qualifier_words`),
    `40.5 (model-dependent)`: vocabulary, never an alarm."""
    return f'{text} ({", ".join(words)})' if words else text


def qualifier_tooltip(result: Any, attrs: Sequence[str] = (), *, whole: bool = True,
                      exclude: Iterable[str] = (), through_fit: bool = False) -> str:
    """The clauses behind :func:`qualifier_words`, one per line with its guide section,
    then the clause of each ± field among ``attrs`` absent beside its value
    (`absent_pm_notes`), whose words the value's cell carries (`with_absent_pm`): the
    passive tooltip of a qualified label. A ± from repeats among them adds what such a ±
    covers and what lies outside it (`REPEATS_PM_HINT`), after, on a fit's row
    (``through_fit``), where it comes from (`REPEATS_FIT_PM_HINT`)."""
    lines: List[str] = []
    shown = shown_qualifiers(result, attrs, whole=whole, exclude=exclude)
    for q in (*shown, *absent_pm_notes(result, attrs)):
        text = render(q, counted=True)
        if text not in lines:
            lines.append(text)
    hint = f'{REPEATS_FIT_PM_HINT} {REPEATS_PM_HINT}' if through_fit else REPEATS_PM_HINT
    return '\n'.join(lines + ([hint] if _from_repeats(shown) else []))


def _from_repeats(notes: Iterable[Note]) -> bool:
    return any(n.code in REPEATS_CODES for n in notes)


def pm_basis_notes(result: Any, attrs: Sequence[str] = ()) -> List[Note]:
    """The basis qualifiers of ``result`` about a ± field among ``attrs`` that is on
    screen (`pm_shown`), each once, in ``core.notes.qualifiers``' order."""
    return [q for q in qualifiers(result) if q.code in BASIS_CODES
            and any(pm_shown(result, a) for a in set(q.about) & set(attrs))]


def pm_basis_suffix(result: Any, attrs: Sequence[str] = (), *,
                    more: Sequence[str] = ()) -> str:
    """What follows a ± printed in a cell or a headline: the ±'s basis and count in the
    words of a place that already shows it is a ±, " (fit, 5 points)", " (3 repeats)", then
    ``more`` (an estimator's word), " (fit, 5 points, OLS)"; '' for none. A row or column
    label whose ± sits in another column takes the label word instead,
    "± (fit, 5 points)" (`qualifier_words`)."""
    words = [*dict.fromkeys(basis_words(q) for q in pm_basis_notes(result, attrs)), *more]
    return f' ({", ".join(words)})' if words else ''


def repeats_hint(result: Any, attrs: Sequence[str] = ()) -> str:
    """`REPEATS_PM_HINT` where a ± among ``attrs`` on screen is from repeats, else '': what
    a surface outside :func:`qualifier_tooltip` adds to the tooltip of such a ±."""
    return REPEATS_PM_HINT if _from_repeats(pm_basis_notes(result, attrs)) else ''


def _line_key(note: Note) -> tuple:
    """What identifies the line a note is on: its code and its values, never the attributes
    it is about (a relayed copy names another result's field) nor where it was found. A
    code whose row says `merge_identical` counts what its `where` names, so that is part of
    its identity."""
    spec = REGISTRY.get(note.code)
    skipped = (() if spec is not None and spec.merge_identical else (WHERE, WHERE_UNIT))
    return (note.code, tuple(sorted((k, v) for k, v in note.values.items()
                                    if k not in skipped)))


def _escape(text: str) -> str:
    return (text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


class _Line(ThemedLabel):
    """One clickable line of the block: a failed precondition's on the alarm tier, a
    calm line's (``CALM_LINES``, ``role='qualifier'``) on the qualifier tier, a shown
    record's (``role='muted'``) on the muted one."""

    def __init__(self, text: str, html: str, parent: Optional[QtWidgets.QWidget] = None,
                 *, role: str = 'error'):
        super().__init__(text, role, parent=parent)
        self._html = html
        self.setWordWrap(True)
        self.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setToolTip(html)        # hover: the gated, passive route

    def mousePressEvent(self, ev: QtGui.QMouseEvent) -> None:
        # Programmatic show: a click opens the popup whatever the tooltip setting.
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), self._html, self)
        super().mousePressEvent(ev)


class NotesBlock(QtWidgets.QWidget):
    """The notes of the results one surface shows: one line per distinct precondition,
    a marker at each value a note is about, the remedy on click; then one plain line per
    distinct shown record (``SHOWN_RECORDS``), which no marker names. A line of a code in
    ``CALM_LINES`` fails no check: it is drawn ``ⓘᵇ`` on the calm qualifier tier, lettered
    in the one sequence with the alarm lines, and only a reader passing ``calm=True``
    (:meth:`marker`, :meth:`codes_for`, :meth:`lines_for`) names it, so no ⚠ marker and
    no marked cell (:meth:`mark_item`) ever does.

    ``what`` is the noun a counted line names ('runs', 'angles', 'fits'); ``run_name`` is
    the controller's mapping from an item id to a run's current name
    (``Controller.current_run_name``), with which a note that names runs by id prints
    them as they read now (``core.notes.render``)."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None, *, what: str = 'runs',
                 run_name: Optional[Callable[[str], Optional[str]]] = None):
        super().__init__(parent)
        self._what = what
        self._run_name = run_name
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 2, 0, 2)
        self._layout.setSpacing(1)
        # The lettered lines first, the shown records' plain lines after them, so a line
        # appended later keeps its letter's place above every record.
        self._lettered = QtWidgets.QVBoxLayout()
        self._plain = QtWidgets.QVBoxLayout()
        for sub in (self._lettered, self._plain):
            sub.setContentsMargins(0, 0, 0, 0)
            sub.setSpacing(1)
            self._layout.addLayout(sub)
        # One entry per line: its code, its letter, its popup, whether it is a calm line;
        # and the line each note shown is on (copies of one code that differ in a limit
        # are separate lines).
        self._codes: List[str] = []
        self._marks: List[str] = []
        self._html: List[str] = []
        self._lines: List[str] = []
        self._calm: List[bool] = []
        self._line_of: Dict[Note, int] = {}
        # The shown records' lines: their codes, popups, text and the copies they stand for.
        self._record_codes: List[str] = []
        self._record_html: List[str] = []
        self._record_lines: List[str] = []
        self._record_keys: set = set()
        self._watched: List[QtWidgets.QAbstractItemView] = []
        self.setVisible(False)

    # ---- feeding --------------------------------------------------------------------

    def show_notes(self, sources: Any, *, n_total: Optional[int] = None) -> None:
        """Show the notes of ``sources``: one result (or tuple of notes), or a sequence
        of ``(name, result or notes)`` pairs when the surface shows several. ``n_total``
        is the count a counted line is out of (default: the number of pairs)."""
        pairs = self._pairs(sources)
        self.clear()
        self._add_lines(groups([(name, shown_notes(src)) for name, src in pairs],
                               kinds=SHOWN_KINDS, what=self._what, n_total=n_total))
        self._add_records(groups([(name, shown_records(src)) for name, src in pairs],
                                 kinds=('record',), what=self._what, n_total=n_total))

    def append_notes(self, notes: Any) -> None:
        """Add the lines of ``notes`` (a tuple of notes the surface shows beside what
        :meth:`show_notes` was fed: a controller's relay about everything it shows, or the
        notes of a second table's rows) after the lines shown, their letters continuing,
        so a marker already written keeps its letter. A line that repeats one shown is
        not drawn twice."""
        fresh = tuple(n for n in shown_notes(notes) if _line_key(n) not in self._line_of)
        self._add_lines(groups([('', fresh)], kinds=SHOWN_KINDS, what=self._what))
        records = tuple(n for n in shown_records(notes)
                        if _line_key(n) not in self._record_keys)
        self._add_records(groups([('', records)], kinds=('record',), what=self._what))

    def _add_lines(self, lines) -> None:
        for note, names, members in lines:
            i = len(self._lines)
            mark = letter(i)
            calm = note.code in CALM_LINES
            glyph = CALM_GLYPH if calm else MARKER_GLYPH
            line = f'{glyph}{mark} {render(note, counted=True, run_name=self._run_name)}'
            html = self._popup_html(note, names, line)
            self._codes.append(note.code)
            self._marks.append(mark)
            self._html.append(html)
            self._lines.append(line)
            self._calm.append(calm)
            for member in members:
                self._line_of.setdefault(_line_key(member), i)
            self._lettered.addWidget(_Line(line, html, self,
                                           role='qualifier' if calm else 'error'))
        self.setVisible(bool(self._lines or self._record_lines))

    def _add_records(self, lines) -> None:
        """The shown records' plain lines: the clause alone, no glyph and no letter, on
        the muted tier; never in ``_line_of``, so no marker can name one."""
        for note, names, members in lines:
            line = render(note, counted=True, run_name=self._run_name)
            html = self._popup_html(note, names, line)
            self._record_codes.append(note.code)
            self._record_html.append(html)
            self._record_lines.append(line)
            self._record_keys.update(_line_key(m) for m in members)
            self._plain.addWidget(_Line(line, html, self, role='muted'))
        self.setVisible(bool(self._lines or self._record_lines))

    def clear(self) -> None:
        """Remove every line; markers already written stay with their cells."""
        for sub in (self._lettered, self._plain):
            while sub.count():
                item = sub.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    # Hidden at once: out of the layout, a line waiting for its deletion
                    # would still be drawn where it stood, under the lines that replace it.
                    widget.hide()
                    widget.deleteLater()
        for store in (self._codes, self._marks, self._html, self._lines, self._calm,
                      self._record_codes, self._record_html, self._record_lines):
            store.clear()
        self._line_of.clear()
        self._record_keys.clear()
        self.setVisible(False)

    @staticmethod
    def _pairs(sources: Any) -> List[Tuple[str, Any]]:
        if sources is None:
            return []
        if isinstance(sources, (list, tuple)) and sources and all(
                isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str)
                for p in sources):
            return list(sources)
        return [('', sources)]

    def _popup_html(self, note: Note, names: Sequence[str], line: str) -> str:
        spec = REGISTRY.get(note.code)
        parts = [f'<b>{_escape(line)}</b>']
        if len(names) > 1 and any(names):
            parts.append(f'{self._what.capitalize()}: '
                         + _escape(', '.join(n for n in names if n)))
        remedy = REMEDIES.get(note.code)
        if remedy:
            parts.append(f'<i>{_escape(remedy)}</i>')
        if spec is not None and spec.section:
            parts.append(f'{GUIDE if spec.guide == "theory" else "Manual"} §{spec.section}')
        return '<br>'.join(parts)

    # ---- markers --------------------------------------------------------------------

    def _lines_for(self, source: Any, attrs: Sequence[str], whole: bool, *,
                   calm: bool = False) -> List[int]:
        """The lines of this block that ``source``'s notes put at the value showing
        ``attrs``: each shown note about one of them, and, when ``whole``, each about the
        whole fit; the alarm lines, or with ``calm`` the calm lines (``CALM_LINES``)."""
        wanted = set(attrs)
        out: List[int] = []
        for n in shown_notes(source):
            i = self._line_of.get(_line_key(n))
            spec = REGISTRY.get(n.code)
            counted = spec is not None and spec.merge_identical    # another line: another count
            if i is None and not counted and self._codes.count(n.code) == 1:
                i = self._codes.index(n.code)     # one line of the code: it is that one
            if i is None or i in out or self._calm[i] != calm:
                continue
            if (whole and not n.about) or wanted & set(n.about):
                out.append(i)
        return out

    def codes_for(self, source: Any, attrs: Sequence[str] = (), *,
                  whole: bool = True, calm: bool = False) -> Tuple[str, ...]:
        """The codes of the lines :meth:`marker` would letter, each once."""
        return tuple(dict.fromkeys(self._codes[i] for i in
                                   self._lines_for(source, attrs, whole, calm=calm)))

    def marker(self, source: Any, attrs: Sequence[str] = (), *, whole: bool = True,
               calm: bool = False) -> str:
        """``'⚠ᵃ'`` (``'⚠ᵃᵇ'`` for two causes) for the value showing ``attrs`` of
        ``source``, '' when no alarm line on this block is about it; with ``calm``, the
        calm lines' marker instead, ``'ⓘᵇ'``, '' when no calm line is about it. The two
        never name one line, so a value marked by both shows ``⚠ᵃ ⓘᵇ`` from two calls."""
        lines = self._lines_for(source, attrs, whole, calm=calm)
        glyph = CALM_GLYPH if calm else MARKER_GLYPH
        return (glyph + ''.join(self._marks[i] for i in lines)) if lines else ''

    def lines_for(self, source: Any, attrs: Sequence[str] = (), *,
                  whole: bool = True, calm: bool = False) -> Tuple[str, ...]:
        """The text of each line :meth:`marker` would letter."""
        return tuple(self._lines[i]
                     for i in self._lines_for(source, attrs, whole, calm=calm))

    def _popup_of(self, lines: Sequence[int]) -> str:
        """The popup of the lettered lines at these indices, one after another."""
        return '<hr>'.join(self._html[i] for i in lines)

    def popup_for(self, codes: Sequence[str]) -> str:
        """The popup of every line of these codes on this block, one after another."""
        return '<hr>'.join(html for c, html in zip((*self._codes, *self._record_codes),
                                                   (*self._html, *self._record_html),
                                                   strict=True) if c in codes)

    def mark_item(self, item: QtWidgets.QTableWidgetItem, source: Any,
                  attrs: Sequence[str] = (), *, whole: bool = True) -> str:
        """Append the marker to a table cell showing ``attrs`` of ``source``, give it the
        popup of its own lines as its (gated) tooltip and keep their codes and indices for
        the click; returns the marker."""
        codes = self.codes_for(source, attrs, whole=whole)
        if not codes:
            item.setData(CODES_ROLE, None)
            item.setData(LINES_ROLE, None)
            return ''
        mark = self.marker(source, attrs, whole=whole)
        text = item.text()
        if not text.endswith(mark):
            item.setText(f'{text} {mark}' if text else mark)
        lines = self._lines_for(source, attrs, whole)
        item.setData(CODES_ROLE, list(codes))
        item.setData(LINES_ROLE, lines)
        item.setToolTip(self._popup_of(lines))
        return mark

    def watch(self, view: QtWidgets.QAbstractItemView) -> None:
        """A click on a cell :meth:`mark_item` marked opens its popup."""
        if view in self._watched:
            return
        self._watched.append(view)
        view.clicked.connect(lambda index, v=view: self._clicked(v, index))

    def _clicked(self, view: QtWidgets.QAbstractItemView, index: QtCore.QModelIndex) -> None:
        lines = index.data(LINES_ROLE)
        if lines:
            html = self._popup_of(lines)
            if html:
                QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), html, view)

    # ---- reading (tests, and a surface that relays the lines) ---------------------------

    def lines(self) -> Tuple[str, ...]:
        """The lines shown, in order: the lettered ones, then the shown records'."""
        return (*self._lines, *self._record_lines)

    def codes(self) -> Tuple[str, ...]:
        """The codes of the lines shown, in order (a code twice when its copies differ
        in a limit)."""
        return (*self._codes, *self._record_codes)
