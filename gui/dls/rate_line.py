"""
The switch on a line of decay rates against q² (`RateLineChoice`), through the origin or
with a free intercept, and the two Results rows the free line reports on every tab that
fits such a line, under the line's prefix where a tab shows two (`line_row`).
"""
from __future__ import annotations

from typing import Dict

from PySide6 import QtCore, QtWidgets

from core.data_models import RATE_LINE_NAMES, RATE_LINES, require_rate_line
from gui.help import HelpBadge
from plotting.plots import display_unit as _disp_unit

#: Each position's label, keyed by its token in the data model's roster: the line's name
#: (`RATE_LINE_NAMES`) capitalised. The switch and the Settings tab's seed box read these.
RATE_LINE_LABELS: Dict[str, str] = {token: name[:1].upper() + name[1:]
                                    for token, name in RATE_LINE_NAMES.items()}

#: The Results row of the intercept over the mean decay rate, unitless, on every line tab.
INTERCEPT_RELATIVE_LABEL = 'Intercept / mean Γ'

#: The passive tooltip of both intercept rows, on every line tab.
INTERCEPT_ROW_TIP = (
    'From the line fitted with a free intercept; it is zero for purely translational '
    'diffusion. See the Theory Guide §3.5.1.')


#: The lead and two bullets the Γ vs q² and Mode Map switches' `?` share, each written
#: once; the two badges differ in how the position is held and what a move does.
_ONE_LINE_LEAD = 'Choose the line D is read from; the Rh is read from that D.'
_ORIGIN_BULLET = '<b>Through the origin</b>: D is the slope of Γ = D·q².'
_FREE_BULLET = '<b>Free intercept</b>: D is the slope of Γ = D·q² + b, with b fitted.'


def intercept_label() -> str:
    """The Results row of the free line's intercept, in the decay-rate display unit
    ('Intercept (s⁻¹)' at the default), as the D row names the diffusion unit. Read at
    render time, so a row label built across a unit change follows it."""
    return f'Intercept ({_disp_unit("decay_rate")})'


def line_row(prefix: str, label: str) -> str:
    """The Results label of a row of one of the two lines a tab shows, `prefix` naming the
    line ('VV' or 'VH' on the DDLS tab): the label a one-line tab gives the row, after the
    prefix ('VV Intercept (s⁻¹)'), so each row keeps its one name (`tip_intercept_row`
    reads both forms)."""
    return f'{prefix} {label}'


def tip_intercept_row(head, label: str) -> None:
    """Add the intercept rows' tooltip to a Results label cell `head` showing `label`, bare
    or after a line's prefix (`line_row`), below the qualifier clauses `_label_row` set
    there; any other row is left as it is."""
    names = (intercept_label(), INTERCEPT_RELATIVE_LABEL)
    if label in names or label.partition(' ')[2] in names:
        tip = head.toolTip()
        head.setToolTip(f'{tip}\n\n{INTERCEPT_ROW_TIP}' if tip else INTERCEPT_ROW_TIP)


class RateLineChoice(QtWidgets.QWidget):
    """The switch on a line of decay rates against q²: ONE widget on every tab that fits
    such a line (the Γ vs q², Mode Map and DDLS sub-tabs), so its behaviour cannot drift
    between them.

    - two radio buttons in one group, their tokens the data model's roster
      (`core.data_models.RATE_LINES`); `line()` is the token shown;
    - the owning tab holds the position per (sample, fraction), per sample on DDLS, which
      has no fraction, and shows it with `set_line_silently`: one the user has not set
      shows the Settings seed (`SettingsState.dls_rate_line`) or the line its stored or
      shown fit was run in, and a later Settings change never moves a position the user
      set;
    - `changed` fires on the user's click only, never on `set_line_silently`;
    - the owning tab passes the position to its fit and keys its staleness on it: the
      Γ vs q² and DDLS tabs mark a shown fit out of date until Run, and the Mode Map, whose
      family fits follow every family edit at once, re-fits its families on the spot
      (`refits`).

    `vv_line` is the DDLS tab's: there the switch picks the line D_t is read from, the VV
    line, and the VH line is always fitted with a free intercept, D_r being its intercept
    over 6, so the switch's texts say so in place of the one-line tabs' D and Γ = D·q²."""

    changed = QtCore.Signal(str)

    def __init__(self, *, refits: bool = False, vv_line: bool = False, parent=None) -> None:
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QtWidgets.QLabel('Line:'))
        self.group = QtWidgets.QButtonGroup(self)
        self.buttons: Dict[str, QtWidgets.QRadioButton] = {}
        for token in RATE_LINES:
            button = QtWidgets.QRadioButton(RATE_LINE_LABELS[token])
            button.setToolTip(
                'See the Theory Guide §3.6.1.' if vv_line else
                'See the Theory Guide §3.5.1.')
            self.group.addButton(button)
            self.buttons[token] = button
            lay.addWidget(button)
        self.buttons[RATE_LINES[0]].setChecked(True)
        self.group.buttonToggled.connect(self._on_toggled)
        # One badge call per form, so each text's bullets are its own in the help.
        if vv_line:
            # DDLS fits on Run alone, so its switch marks a shown fit out of date (`refits`
            # is the Mode Map's).
            badge = HelpBadge(
                'Choose the VV line D_t is read from; R_h,t is read from that D_t.', bullets=[
                    '<b>Through the origin</b>: D_t is the slope of Γ_VV = D_t·q².',
                    '<b>Free intercept</b>: D_t is the slope of Γ_VV = D_t·q² + b, with b '
                    'fitted.',
                    'The VH line always has a free intercept: with VH runs at two or more '
                    'angles, D_r is its intercept over 6.',
                    'Held per sample: it starts at the line of the fit shown, else at the '
                    'Settings tab’s <b>Γ vs q² line</b>.',
                    'More: Manual §8.7.',
                ])
        elif refits:
            badge = HelpBadge(_ONE_LINE_LEAD, bullets=[
                _ORIGIN_BULLET, _FREE_BULLET,
                'Held per sample: until you set it, it follows the Settings tab’s '
                '<b>Γ vs q² line</b>.',
                'Moving it re-fits the families at once.',
                'More: Manual §8.5.2.',
            ])
        else:
            badge = HelpBadge(_ONE_LINE_LEAD, bullets=[
                _ORIGIN_BULLET, _FREE_BULLET,
                'Held per sample: it starts at the Settings tab’s <b>Γ vs q² line</b>, or '
                'at the line a stored fit was run in.',
                'More: Manual §8.4.',
            ])
        lay.addWidget(badge)
        lay.addStretch(1)

    def line(self) -> str:
        """The token of the position shown."""
        return next(t for t, b in self.buttons.items() if b.isChecked())

    def set_line_silently(self, line: str) -> None:
        """Show a held position without firing `changed`. Any other token than the
        roster's raises ValueError."""
        require_rate_line(line)
        was = self.group.blockSignals(True)
        try:
            self.buttons[line].setChecked(True)
        finally:
            self.group.blockSignals(was)

    def _on_toggled(self, button, checked: bool) -> None:
        """Relay a click as the position's token: a radio group toggles two buttons per
        move, and only the one switched on names the new position."""
        if checked:
            self.changed.emit(next(t for t, b in self.buttons.items() if b is button))
