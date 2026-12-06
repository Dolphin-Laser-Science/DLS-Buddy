"""
Helpers the SLS sub-tabs share: the not-applicable cell, the dash-the-value scale
convention, the Rg and Mw qualifiers, and the prompt before a run over an unmeasured blank.
"""
from __future__ import annotations

from typing import Tuple

from PySide6 import QtWidgets

from app.controller_sls import (SHAPE_NOISE_COMBINED, SHAPE_NOISE_EQUAL_RELATIVE,
                                SHAPE_NOISE_REPLICATES)
from core.note_registry import REGISTRY
from core.notes import noise_model_code
from plotting.plots import scale_causes, scaled_value


# The Noise model box of the ellipsoid and core-shell fits and its Settings seed: each
# option's label and the token the fit takes, in menu order. A label is the clause of the
# qualifier a fit under that choice carries (`core.notes.noise_model_code`), capitalized, so
# the box, the ± caption and the export's Comments name a choice in one set of words.
NOISE_CHOICE_OPTIONS: Tuple[Tuple[str, str], ...] = tuple(
    (REGISTRY[noise_model_code(token)].clause.capitalize(), token)
    for token in (SHAPE_NOISE_COMBINED, SHAPE_NOISE_REPLICATES, SHAPE_NOISE_EQUAL_RELATIVE))

# The box's passive tooltip, an option catalogue and its only help: the Analysis badge
# carries no bullet for it.
NOISE_CHOICE_TOOLTIP = (
    'How the fit treats the noise at each angle.\n'
    'Combined noise models (safest): ranges wide enough to cover both models below.\n'
    'Measured noise only: the noise in your repeat runs alone. Its ranges can be too '
    'narrow, at worst half as wide as they should be.\n'
    'Equal noise only: the same relative noise assumed at every angle. Its ranges can be '
    'much too narrow when the noise varies with angle.\n'
    'See Theory Guide §6.7.')

# The tooltip of the two options that read repeat runs, grayed while the shown sample's data
# carry none, in the shape every grayed entry's tooltip takes (`missing_input_lines`).
NOISE_CHOICE_NEEDS_REPEATS = ('Needs:\n• repeat runs: every angle and concentration measured '
                              'two or more times, or every point averaged from two or more '
                              'runs')


def populate_noise_choice_combo(combo: QtWidgets.QComboBox) -> None:
    """Fill a Noise model combo with `NOISE_CHOICE_OPTIONS`, each token on its item data."""
    for label, token in NOISE_CHOICE_OPTIONS:
        combo.addItem(label, token)


# Single not-applicable placeholder for a structurally missing table cell, with a
# reason tooltip beside it (the placeholder `gui/cross_module.py` uses).
_EMPTY = '—'


# The convention's one body now lives in `plotting.plots`: the Debye/Zimm figure titles
# honour it too, a plotter cannot import the GUI, and a second spelling here is exactly the
# family defect it exists to prevent. Aliased under the private names the call sites use.
_scale_causes = scale_causes


# The "dash the value, name the cause" convention, so the Mw/A₂ cells on this tab cannot
# disagree about which causes they honour (the dash IS the disclosure, so a dashed value
# takes no marker) — and cannot disagree with the figure drawn beside them either.
_scaled_value = scaled_value


# Qualifiers about the whole fit that say what its Rg and Mw are: those two rows' labels
# carry the word and the A₂ row's does not; the rule is `core.notes.qualifiers`' Berry clause.
_RG_MW_QUALIFIERS: Tuple[str, ...] = ('berry_past_zimm_limit',)


def _confirm_unmeasured_blank(parent, controller, sid: str, *, reuse: bool) -> bool:
    """Ask before analysing a sample with NO measured c = 0 solvent blank.

    MODULE-level, not a method, because TWO tabs reach the same blankless path and a gate
    on one of them is not a gate: `_ModeResolvedTab` runs `run_mode_partition` through the
    same `masked_rayleigh`, and the acknowledgement is controller-wide, so a prompt on the
    Analysis tab alone would let the other tab compute SILENTLY once the Analysis tab had
    been confirmed.

    True = go ahead (the controller has been told); False = the caller returns and
    the tab is left exactly as it was.

    This replaced a flat refusal, and it is deliberately the LOUD part of the
    feature. Every other convenience the program offers rests on a published method;
    a blank computed from one 90° value rests on an inference no opened source
    endorses, so a flag on the result alone is too quiet -- the user is told what
    will happen, in the words of the case they are actually in, before any number
    appears.

    Cancel is the DEFAULT button (the house pattern is
    `gui.export_helper.confirm_overwrite`), so Return or Escape declines.

    It fires on EVERY press of Run while the sample has no measured blank -- the
    answer is not remembered across presses. `reuse=True` is the exception the two
    live-refit callers pass: a mask edit after a confirmed Run reuses that answer
    rather than interrupting the user mid-curation.
    """
    if reuse and controller.has_unmeasured_blank_acknowledgement(sid):
        return True
    typed = controller.committed_typed_blank(sid)
    if typed:
        what = (
            f'The solvent blank will be <b>computed from the typed 90° '
            f'intensity</b> ({typed:.10g}), scaled by 1/sinθ at each '
            f'angle — it assumes the solvent scatters like a simple liquid '
            f'and that the scattering volume goes as 1/sinθ.')
    else:
        what = ('<b>No solvent subtraction</b> will be applied — the solvent '
                'blank intensity at 90° on the Data tab is empty. The dark '
                'count is still removed.')
    resp = QtWidgets.QMessageBox.question(
        parent, 'No solvent blank measured',
        f'<p>This sample has no c = 0 solvent run.</p><p>{what}</p>'
        f'<p><b>Every result will be flagged unreliable</b>, the radius of '
        f'gyration included — an unmeasured blank is <b>additive</b>, so unlike '
        f'an unknown calibration scale it does not cancel out of a slope.</p>'
        f'<p>The fit will <b>not</b> update this sample\'s Cross-Sample values '
        f'(M<sub>w</sub>, R<sub>g</sub>, A₂) — a blankless fit is not offered '
        f'there. Enter a value by hand on the Cross-Sample tab if you need it in a '
        f'scaling plot.</p>'
        f'<p>Set or clear the value in <i>Solvent blank intensity at 90°</i> '
        f'on the Data tab.</p><p>Continue?</p>',
        QtWidgets.QMessageBox.StandardButton.Yes
        | QtWidgets.QMessageBox.StandardButton.Cancel,
        QtWidgets.QMessageBox.StandardButton.Cancel)
    if resp != QtWidgets.QMessageBox.StandardButton.Yes:
        return False
    controller.acknowledge_unmeasured_blank(sid)
    return True
