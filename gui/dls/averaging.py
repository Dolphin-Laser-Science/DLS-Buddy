"""
The replicate-averaging dialog the shell opens, its request and the summary it shows after
the average.
"""
from __future__ import annotations

import dataclasses
import math
from collections import namedtuple
from typing import List, Optional, Tuple

from PySide6 import QtCore, QtWidgets

from core.note_registry import REGISTRY
from core.notes import WHERE, Note, as_count, basis_words_of, grouped, render, vocabulary
from gui.field_labels import has_honest_se
from gui.help import HelpBadge
from gui.notes_block import absent_pm_suffix
from gui.widgets import REPEATS_PM_HINT
from gui.theme import ThemedLabel
from core.formatting import format_fixed_sig, format_pm_display

from gui.dls.region import _AnalysisRegion, RegionCheckBox
from gui.dls.tables import _qualified


# ===========================================================================
# Replicate-averaging dialogs (driven from the sidebar right-click)
# ===========================================================================

# Display name -> controller method key, in menu order. The distribution methods
# (NNLS/CONTIN/lognormal) yield peaks, averaged positionally (Rh-ascending).
_AVERAGE_METHODS = [
    ('Cumulant', 'cumulant'),
    ('Single exponential', 'single'),
    ('Double exponential', 'double'),
    ('Stretched Exponential (KWW)', 'kww'),
    ('NNLS distribution', 'nnls'),
    ('CONTIN distribution', 'contin'),
    ('Lognormal distribution', 'lognormal'),
]


#: What the averaging prompt can read or copy from the DLS tab, handed in by the module
#: that owns the tabs: the shared region, and zero-argument / per-method accessors for the
#: Correlogram tab's order box and the Distribution tab's fields, read at confirmation.
AverageSources = namedtuple('AverageSources',
                            'region cumulant_order distribution_kwargs')


class AverageRequest(namedtuple('AverageRequest',
                                'method region cumulant_order distribution_kwargs',
                                defaults=(None, None, None))):
    """What the averaging prompt asked for: the method, the region when its box was
    ticked, and the one-time copy of the Correlogram tab's order or the Distribution
    tab's fields when the copy box was ticked (None: the Settings values)."""

    def run_kwargs(self) -> dict:
        """The keyword arguments `Controller.average_dls_results` takes for them."""
        return dict(region=self.region, cumulant_order=self.cumulant_order,
                    distribution_kwargs=self.distribution_kwargs)


class AverageDialog(QtWidgets.QDialog):
    """The "Average derived results…" prompt: which fit each replicate gets, whether it
    reads the Correlogram tab's region (the shared `RegionCheckBox`), and whether it
    copies the matching DLS sub-tab's per-run settings -- the Correlogram tab's cumulant
    order for a cumulant average, the Distribution tab's fields for CONTIN, NNLS or
    lognormal. The Settings values an unticked copy runs on are shown either way, from
    the same controller computation that writes the summary's note, so what the prompt
    showed and what the average recorded cannot disagree. Averaging runs once, so a copy
    taken here is one-time by construction -- the Mode Map's copy button, in the one
    place averaging is started. Its ? badge says what the summary's values are, the same
    on every average: a peak's position, what its ± is, and where a fit's caveat goes."""

    def __init__(self, parent, controller, sources: Optional[AverageSources] = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._sources = sources
        self.setWindowTitle('Average derived results')
        lay = QtWidgets.QVBoxLayout(self)
        self.intro_label = QtWidgets.QLabel(
            'Fit each replicate with which method? The mean ± SD/√N of its parameters is '
            'reported; where a ± would measure nothing, the summary withholds it and says '
            'why. Distribution methods report per-peak averages in Rh order over the peaks '
            'at or above the amplitude floor, and a peak on one grid point (not the grid’s '
            'end) in every fit also carries the grid’s resolution in its ±. CONTIN over '
            'many replicates is slow.')
        self.intro_label.setWordWrap(True)
        # What the summary's values are, the same on every average, said once here rather
        # than on every summary; the badge sits right after the intro it belongs to.
        self.help_badge = HelpBadge('What the summary after the average reports.', bullets=[
            'Peak positions depend on the regularization, so their ± is the '
            'standard error of their mean across the runs, not a calibrated error.',
            'What the ± holds: Theory Guide §6.4.',
            'More: Manual §7.1.1.',
        ])
        intro_row = QtWidgets.QHBoxLayout()
        intro_row.addWidget(self.intro_label, 1)
        intro_row.addWidget(self.help_badge, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        lay.addLayout(intro_row)
        self.method_combo = QtWidgets.QComboBox()
        for label, key in _AVERAGE_METHODS:
            self.method_combo.addItem(label, key)
        lay.addWidget(self.method_combo)
        self.region_box = RegionCheckBox(
            sources.region if sources is not None else _AnalysisRegion())
        lay.addWidget(self.region_box)
        self.copy_box = QtWidgets.QCheckBox()
        self.copy_box.setToolTip(
            'A one-time copy of that sub-tab\'s current value(s), taken when you '
            'press OK. Unticked, the average uses the Settings values (Manual §7.1.1).')
        lay.addWidget(self.copy_box)
        self.settings_label = ThemedLabel('', role='hint', size=10)
        self.settings_label.setWordWrap(True)
        lay.addWidget(self.settings_label)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.method_combo.currentIndexChanged.connect(self._sync_method)
        self._sync_method()

    def method(self) -> str:
        return self.method_combo.currentData()

    def _sync_method(self, *_args) -> None:
        """Show the copy choice the method has -- the order for a cumulant average, the
        Distribution tab's fields for an inversion, none for the other fits -- and the
        Settings values it would otherwise run on."""
        method = self.method()
        s = self._sources
        if method == 'cumulant':
            now = f' (now {s.cumulant_order()})' if s is not None else ''
            self.copy_box.setText(f"Use the Correlogram tab's cumulant order{now}")
        else:
            self.copy_box.setText("Use the Distribution tab's settings")
        copyable = method == 'cumulant' or method in ('contin', 'nnls', 'lognormal')
        self.copy_box.setVisible(copyable and s is not None)
        try:
            text = self.controller.average_inputs_text(method)
            text = f'Unticked: {text}' if text else ''
        except ValueError as exc:
            # A hand-edited Settings token the seed home refuses: say so here, where the
            # average would otherwise fail on every replicate with the same refusal.
            text = f'Settings cannot seed this fit: {exc}'
        self.settings_label.setText(text)
        self.settings_label.setVisible(bool(text))

    def request(self) -> AverageRequest:
        """The request for what the dialog shows now. The copy is taken HERE, once."""
        method = self.method()
        s = self._sources
        copy = (not self.copy_box.isHidden()) and self.copy_box.isChecked() and s is not None
        order = s.cumulant_order() if copy and method == 'cumulant' else None
        dist = (s.distribution_kwargs(method)
                if copy and method in ('contin', 'nnls', 'lognormal') else None)
        return AverageRequest(method, self.region_box.region_for_run(
            self.region_box.isChecked()), order, dist)


def ask_average_method(parent, controller,
                       sources: Optional[AverageSources] = None) -> Optional[AverageRequest]:
    """Ask which dynamic fit to run on each replicate, and whether it reads the
    Correlogram tab's region and copies the matching sub-tab's per-run settings.
    Returns the request, or None if the user canceled. Cumulant is the default (ISO
    22412's sizing basis, whose size is the scattered-intensity-weighted harmonic mean)."""
    dlg = AverageDialog(parent, controller, sources)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    try:
        return dlg.request()
    except ValueError as exc:       # a copied CONTIN α range the engine would refuse
        QtWidgets.QMessageBox.warning(parent, 'Average derived results', str(exc))
        return None


def _grouped_preconditions(notes, n_total: int) -> Tuple[List[Note], list]:
    """The precondition notes of `notes` as the averaging dialog states them, each once
    with the runs that hold it named or counted out of the `n_total` averaged
    (`core.notes.grouped`, the block's rule), and every other note in order. A relayed
    note's `where` names its runs: each becomes one source for the grouping; one with no
    runs named is kept as it is."""
    pairs, whole, rest = [], [], []
    for note in notes:
        spec = REGISTRY.get(note.code) if isinstance(note, Note) else None
        if spec is None or spec.kind != 'precondition':
            rest.append(note)
            continue
        where = note.values.get(WHERE)
        if not (isinstance(where, tuple) and where):
            whole.append(note)
            continue
        bare = dataclasses.replace(
            note, values={k: v for k, v in note.values.items() if k != WHERE})
        pairs.extend((str(name), (bare,)) for name in where)
    return whole + [n for n, _names in grouped(pairs, what='runs', n_total=n_total)], rest


def _average_note_lines(notes, n_total: int) -> List[str]:
    """The averaging dialog's note lines. Each precondition once, with the runs that hold
    it named or counted out of the `n_total` averaged (`_grouped_preconditions`); then, in
    the controller's order, the line saying what the fits read and every other note's
    rendered clause. Six significant figures, so replicate temperatures show the digits
    they differ in."""
    shown, rest = _grouped_preconditions(notes, n_total)
    lines = [f'⚠ {render(n, sig=6, counted=True)}' for n in shown]
    lines += [f'ⓘ {render(n, sig=6, counted=True) if isinstance(n, Note) else n}' for n in rest]
    return lines


def _from_repeats_alone(row: dict, sem_key: str) -> bool:
    """Is the shown ± of a summary row (its `sem_key`) the spread of its repeats alone? Not
    where it includes the Rh grid's resolution (a peak's `grid_resolution_in_pm` record, which
    its ⓘ line names): that ± holds a term every run shares, and where the runs agree
    exactly it is that term alone."""
    return has_honest_se(row.get(sem_key)) and not any(
        isinstance(n, Note) and n.code == 'grid_resolution_in_pm'
        for n in row.get('notes') or ())


def _repeats(row: dict, sem_key: str, n_key: str) -> str:
    """What follows a replicate average's shown ±, the repeats it is the spread of, " (3
    repeats)" (`core.notes.basis_words_of`); '' beside no ±, no count, or a ± that is not
    the spread of the repeats alone (`_from_repeats_alone`), whose ⓘ line says what it holds."""
    n = as_count(row.get(n_key))
    if not _from_repeats_alone(row, sem_key) or n is None:
        return ''
    return f" ({basis_words_of('repeats', {'n': n})})"


def _absent_pm(row: dict) -> str:
    """Why a summary row's ± is absent, after its mean and marker: " (no ±: <reason>)", its
    `no_pm` record's words (`pm_absent`), then, after '; ', the note of a bound that
    withholds it (`se_withheld`, the fits on the bound counted), a sentence of its own;
    '' beside a ±."""
    reasons = [vocabulary(n) for n in row.get('pm_absent') or ()]
    why = row.get('se_withheld')
    if why is not None:
        reasons.append(render(why, sig=6, counted=True))
    return absent_pm_suffix('; '.join(reasons))


def format_average_summary(summary: dict, sig: int) -> str:
    """Render the controller's average_dls_results summary as display text.

    Kept Qt-free so it can be unit-tested headlessly; the GUI wraps it in a
    QMessageBox. Handles both the parametric summary (a `parameters` list) and the
    distribution summary (a `peaks` list, each position with its own notes); each draws
    its `verdict` notes as ⚠ lines after its rows, then the line saying whether the Rh
    was written. The header counts the fits that succeeded (`n_fit_ok`); every count of
    runs below it is out of the runs averaged (`n_averaged`). ``sig`` is the
    no-uncertainty precision a value without a ± takes."""
    method = summary.get('method', '?')
    n_ok = summary.get('n_fit_ok', 0)
    n_averaged = summary.get('n_averaged', n_ok)
    n_rep = summary.get('n_replicates', 0)
    lines = [f'DLS replicate average — {method}',
             f'{n_ok} of {n_rep} replicate(s) fit successfully.']
    # An average of depolarized runs (`polarization_state` 'VH'): the `vh_family`
    # qualifier's clause leads the note lines, and each size row carries its word, as a
    # VH mode family's rows do.
    vh = (Note('vh_family'),) if summary.get('polarization_state') == 'VH' else ()
    words = [vocabulary(n) for n in vh]
    lines += _average_note_lines((*vh, *(summary.get('notes') or ())), n_averaged)
    lines.append('')

    peaks = summary.get('peaks')
    if peaks is not None:                          # distribution method
        if not peaks:
            lines.append('No peaks resolved in the replicates.')
        for pk in peaks:
            seen = f"seen in {pk['n_resolved']}/{pk['n_total']} runs"
            rh = format_pm_display(pk['rh_mean'], pk['rh_sem'], sig, 'nm').strip()
            w = pk['weight_mean']
            wtxt = '' if (w is None or not math.isfinite(w)) else \
                   f", weight ≈ {format_fixed_sig(w * 100, sig)}%"
            # The position's own verdict: a marker at its Rh when an averaged input peak
            # failed a precondition, and the causes on the lines under it, each once with
            # its runs, out of the runs that resolved this peak; then its records (what
            # its ± holds), one line each.
            verdict, rest = _grouped_preconditions(pk.get('notes') or (),
                                                   pk.get('n_resolved') or 0)
            mark = ' ⚠' if verdict else ''
            # The value, its marker, then the repeats its ± is the spread of, or why its ±
            # is absent where it is.
            lines.append(f"Peak {pk['position']} ({seen}): "
                         f"{_qualified('geometric-mean Rh', words)} = {rh}{mark}"
                         f"{_repeats(pk, 'rh_sem', 'rh_n')}{_absent_pm(pk)}{wtxt}")
            lines += [f'   ⚠ {render(n, sig=6, counted=True)}' for n in verdict]
            lines += [f'   ⓘ {render(n, sig=6, counted=True)}' for n in rest
                      if isinstance(n, Note)]
    else:
        for p in summary.get('parameters', []):    # parametric method
            # ± is the SD/√N across replicates; a row with none says why after its mean
            # (`_absent_pm`), and a bound that withholds it names its fits.
            name = _qualified(p['name'], words) if p.get('unit') == 'nm' else p['name']
            lines.append(f"{name:<10} = "
                         f"{format_pm_display(p['mean'], p['sem'], sig, p['unit']).strip()}"
                         + _repeats(p, 'sem', 'n') + _absent_pm(p))
    # The contributing fits' verdict, one ⚠ line per note after the rows: the dialog may
    # be the only surface the verdict reaches (a double exponential is never written).
    verdict = summary.get('verdict') or ()
    if verdict:
        lines += ['', *_average_note_lines(verdict, n_averaged)]
    # A ± from repeats says once what it covers and what lies outside it, the sentence
    # every such ± carries in its tooltip, which this box has none of; never for a ± that
    # includes the grid's resolution, which every run shares.
    if (any(_from_repeats_alone(r, 'sem') for r in summary.get('parameters', []) if r)
            or any(_from_repeats_alone(pk, 'rh_sem') for pk in (peaks or ()))):
        lines += ['', REPEATS_PM_HINT]
    lines.append('')
    if summary.get('rh_written'):
        written = 'Rh ± SE' if summary.get('rh_written_pm', True) else 'Rh'
        lines.append(f'{written} written to the sample '
                     '(Cross-Sample / ρ = Rg/Rh will use it).')
        # The replacement disclosure is unconditional -- it never turns off; the
        # optional ask-BEFORE confirm is the Settings checkbox (tier rule:
        # SampleResult docstring).
        if summary.get('rh_replaced_pick'):
            lines.append(f"This average replaced your picked Rh "
                         f"({summary['rh_replaced_pick']}).")
    elif summary.get('rh_skip_reason'):
        lines.append(f"Rh not written: {summary['rh_skip_reason']}")
    else:
        # Belt and braces. The controller's chain is exhaustive, so this line should be
        # unreachable -- but a missing reason must never render as SILENCE about the
        # sample Rh.
        lines.append('Rh not written (no reason recorded).')
    return '\n'.join(lines)


def show_average_summary(parent, summary: dict, sig: int) -> None:
    """Show the derived-results averaging summary in a modal box, a value without a ±
    at ``sig`` significant figures."""
    QtWidgets.QMessageBox.information(
        parent, 'DLS replicate average', format_average_summary(summary, sig))
