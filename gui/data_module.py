"""
gui/data_module.py
==================

The Data tab: confirm and manage the physical parameters of the loaded runs. This is the
home of the parser "confirmation step" (parse -> blanks -> user fills -> commit).

It shows the focused run's SAMPLE: a panel of the sample's identity, its display name and
the properties of its solute and solvent, each stored once on the sample, over two runs
grids, the sample's DLS runs and its SLS series, one row per run and one column per field
the run stores. The panel's rows and the grids' columns are built from the owner rosters
(`core.sample.IDENTITY_FIELDS`, `SAMPLE_PROPERTY_FIELDS`, `RUN_FIELDS`), filtered to the
fields each measurement kind reads (`core.workspace.DLS_PARAM_KEYS`, `SLS_PARAM_KEYS`),
and the field table (`gui.field_labels.FIELD_SPECS`), read when the tab is built, so a new
field is one roster entry and one table row, never a hand-listed row or column.

Every value, tag, pending flag and offer is read through the controller's views
(`Controller.sample_view`, `Controller.measurement_view`, `Controller.library_supply`), and
the library's facts at the panel's nominal temperature through
`Controller.sample_library_value`: the tab evaluates the solvent library nowhere itself. A
panel edit is written to every sample selected in the sidebar whose runs read the field
(`Controller.set_sample_property`), a grid cell edit to its run (`Controller.set_param`),
and a value typed into one cell of a selection of cells in one column to every selected
cell's run, a typed label numbered in sidebar order. Each value carries the mark of where
it came from (`gui.widgets.MARK_FOR_ORIGIN`); a value the user typed carries none.

The solvent decides who supplies the solvent refractive index and the viscosity
(`core.sample.library_supplies`). For a solvent the library carries, either list, both are
greyed, read-only and marked: the panel's viscosity shows the library's value at the
sample's nominal temperature, each run's index the value at the run's own temperature and
the sample's wavelength, and an "η used" column appears beside the runs whose own
temperature gives another viscosity. Outside the record's validated range the value is the
library's form extrapolated: the cell says "(extrapolated)" and its tooltip names the
range. Where the library has no number (no temperature or wavelength yet) the cell says
what is missing. A value stored earlier is kept, unused, and shows again when the solvent
is renamed to one the library does not carry; naming one's own solvent through Other… is
the way to enter one's own values, which are then used as given.

It owns the Update (commit), Discard (drop every pending edit) and Clear all (blank the
selected samples' properties) buttons, pinned below the scrolled body so they are always in
view, the pending tint and the pending indicator. It runs NO analysis. It exposes a
`committed` signal so the shell can refresh the sidebar after a commit (committing can
change a sample's identity and merge samples), and `run_focus_requested` when a grid row
is chosen, which the shell answers as a sidebar click on that run.

The tab's public read and action methods (`cell_state`, `edit_panel`, `edit_cell`,
`edit_column`, `press_update` and the rest) drive the same handlers a user's gestures
drive, so a script can work the tab without reaching into its widgets.
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

import core.sample as _sample
import core.workspace as _ws
from core import units as U
from core.data_models import implausible_metadata_reasons
from core.formatting import format_fixed_sig, format_value_at_uncertainty
from core.naming import measurement_display_name, measurement_hover_card, source_file_name
from core.sample import LIBRARY_FIELDS, FieldView, LibraryValue
from core.workspace import VENDOR_SOLVENT_RECORD_KEYS, blank_labels
from gui import field_labels as _fl
from gui.field_labels import CHAIN_TYPE_LABELS, FieldSpec
from gui.help import HelpBadge, section_header
from gui.solvent_picker import OTHER_DATA, index_of_solvent, populate_solvent_combo
from gui.theme import (ThemedLabel, set_flag, color as theme_color, edited_style,
                       token as theme_token)
from core.sample import COUNT_RATE_SOURCE_WORDS
from gui.widgets import (MARK_FOR_ORIGIN, MARK_SENTENCE,
                         MARK_SIZE, PENDING_UPDATE, TOLERANCE_PM_HINT, SourcePicker,
                         confirm_sample_ask, mark_icon,
                         mark_legend_entry,
                         mark_tooltip, run_view_or_none, sidebar_measurement_order)
from gui.worker import busy_notice, runner


# ---------------------------------------------------------------------------
# The rows and columns, from the rosters and the field table
# ---------------------------------------------------------------------------

def _kind_reads(kind: str) -> Tuple[str, ...]:
    """The fields a measurement of `kind` ('dls' or 'sls') is analysed with, read from
    `core.workspace` when called. KeyError for another kind."""
    return {'dls': _ws.DLS_PARAM_KEYS, 'sls': _ws.SLS_PARAM_KEYS}[kind]


def panel_fields(kinds: Iterable[str]) -> Tuple[str, ...]:
    """The sample panel's rows, in order, for a sample holding runs of `kinds`: the
    identity (`core.sample.IDENTITY_FIELDS`), then the sample's own label fields (the
    display name), then each property (`core.sample.SAMPLE_PROPERTY_FIELDS`) a measurement
    kind present reads; every property for a sample with no runs. Read from the rosters
    when called."""
    kinds = tuple(kinds)
    read = set().union(*(_kind_reads(k) for k in kinds)) if kinds else None
    identity = tuple(_sample.IDENTITY_FIELDS)
    properties = tuple(_sample.SAMPLE_PROPERTY_FIELDS)
    own = tuple(f for f in _sample.SAMPLE_FIELDS if f not in identity and f not in properties)
    return identity + own + tuple(f for f in properties if read is None or f in read)


def grid_fields(kind: str) -> Tuple[str, ...]:
    """The runs grid's field columns, in order, for runs of `kind`: the run's fields
    (`core.sample.RUN_FIELDS`) the kind reads. Read from the rosters when called."""
    read = set(_kind_reads(kind))
    return tuple(f for f in _sample.RUN_FIELDS[kind] if f in read)


def _spec(key: str) -> FieldSpec:
    """The field table's row for `key` (`gui.field_labels.FIELD_SPECS`, read when
    called); a field the table lacks is shown under its own name, as plain text."""
    return _fl.FIELD_SPECS.get(key) or FieldSpec(key)


#: The runs grid's columns that are not fields: the run's file name, the viscosity each DLS
#: run's fit receives from the library, and a run's file value of a sample field
#: ('<field>:file').
FILE_COLUMN = 'file'
ETA_USED_COLUMN = 'eta_used'
FILE_VALUE_SUFFIX = ':file'

# Where a grid cell keeps its mark's name, whether it is greyed, and its dropdown choices.
_MARK_ROLE = QtCore.Qt.ItemDataRole.UserRole + 1
_GREYED_ROLE = QtCore.Qt.ItemDataRole.UserRole + 2
_CHOICES_ROLE = QtCore.Qt.ItemDataRole.UserRole + 3

# The focused run's row in a grid carries this glyph in its row header, the others none.
_FOCUS_GLYPH = '▸'

# Polarization: unspecified (None) is ordinary polarized DLS, which the depolarized analysis
# ignores; only VV + VH correlograms pair into D_r, VU is record-only. Chain type: the
# sample's architecture label for the Cross-Sample branching factors g and h.
_GEOMETRY_BLANK = '—'
_COMBO_CHOICES = {
    'analyzer_geometry': ((_GEOMETRY_BLANK, None), ('VV', 'VV'), ('VH', 'VH'), ('VU', 'VU')),
    'chain_type': ((_GEOMETRY_BLANK, None),
                   *((shown, stored) for stored, shown in CHAIN_TYPE_LABELS.items())),
}
# The solvent-blank dropdown's first entry: the automatic pairing
# (`Workspace.solvent_reference_for`, its rules `core.workspace.resolve_series_blank`'s): for
# an average of series the blank its series use, else the blank from this series' own source
# file, else the sample's reference, either redirected to an averaged blank made from it.
_BLANK_AUTO = 'auto'
# The way out of the library's values, said in the library note wherever the library has no
# value or extrapolates; the ? badge says it always.
_OWN_VALUES_HINT = ('To use your own values, name your solvent through Other… with a '
                    'name the library does not carry (for example “water, 5 mM NaCl”).')
# What a cell the library supplies shows in place of a value it has none for, by its
# reason (`core.sample.library_value`).
_REFUSED_CELL_TEXT = {
    'no value': 'no library value here',
    'need a temperature': 'needs a temperature',
    'need both temperature and wavelength': 'needs a temperature and wavelength',
}
# The qualifier a library value extrapolated outside its record's validated range carries
# in its cell, beside its tooltip's note naming the range (words, never colour alone).
_EXTRAPOLATED_MARK = '(extrapolated)'
# A run's blank temperature cell shows its sample's nominal one, greyed: what its fit uses.
_NOMINAL_TIP = ("From the sample's nominal temperature; type a value for this run to "
                "override.")
# The panel's library viscosity is the value at the nominal temperature.
_LIBRARY_VISCOSITY_TIP = "Evaluated at each run's temperature when a fit is built."
# The grids' column headers that read otherwise than the panel row of the same field, and
# the columns that are not fields. Checked before `_ROW_TOOLTIPS`.
_COLUMN_TOOLTIPS = {
    FILE_COLUMN: "The run's file name, without its extension.",
    ETA_USED_COLUMN: (
        "The viscosity each run's fit receives: the solvent library's value at the run's "
        "own temperature, shown while one differs from the panel's value at the nominal "
        "temperature (Theory Guide §1.3)."),
    'temperature_K': (
        "Each run's measured temperature, the one Stokes–Einstein's kT and the fits use "
        "(Theory Guide §1.3; Manual §6.1.1)."),
}
_FILE_VALUE_TIP = ("What each run's file stated for this sample property, which no fit "
                   "uses. Shown while a file's value differs from the panel's "
                   "(Manual §6.1.2).")
# A display unit, on the panel's unit pickers and the grids' header unit menus.
_UNIT_TIP = ("Every value of this quantity in the tab's cells is shown, and typed, in this "
             'unit; changing it changes no stored value.')
_COLUMNS_MENU_TIP = ('The optional columns, hidden while no run of the sample holds a '
                     'value; a column holding one is always shown.')
_SOLVENT_TIP = (
    "Part of the sample's identity. A solvent the library carries supplies the refractive "
    "index and the viscosity at each run's own temperature and wavelength "
    "(Theory Guide §1.1; Manual §6.3).")
_CHAIN_TYPE_TIP = (
    'Chain architecture of this sample, used by the Cross-Sample branching contraction '
    'factors (Theory Guide §5.3–5.4).')

# Passive tooltips on the panel's row labels and the grids' column headers (calculation
# nuance, honouring the global "Show tooltips" gate at render). How-to lives in the ? badge.
_ROW_TOOLTIPS = {
    'polymer_name': (
        "Part of the sample's identity, with the solvent, the nominal temperature and the "
        "wavelength (Manual §6.3). An edit that gives the sample another sample's identity, "
        'all four parts set, merges the two at Update.'),
    'temperature_K': (
        "Part of the sample's identity, and the temperature that a run with none of its "
        'own uses (Manual §6.1.1).'),
    'name': (
        "Shown in place of the name the sample's identity gives; it changes no grouping "
        'and no analysis.'),
    'viscosity_Pa_s': (
        'The viscosity η₀ of the medium, which sets the hydrodynamic radius through '
        'Stokes–Einstein (Theory Guide §1.3; Manual §6.1.1).'),
    'solvent_refractive_index': (
        "The solvent's refractive index at the sample's wavelength and this run's "
        'temperature, which sets q (Theory Guide §1.2; Manual §6.3).'),
    'angle_deg': (
        'The scattering angle θ, which with the wavelength and the solvent index sets q '
        '(Theory Guide §1.2).'),
    'mw_fraction': (
        'A partition tag: runs of one sample whose fractions differ are never fitted or '
        'averaged together.'),
    'analyzer_geometry': (
        'Polarization geometry of this correlogram (Theory Guide §1.6.1). The DDLS '
        'sub-tab pairs a VV with a VH at each angle to extract rotational diffusion.'),
    'label': (
        'A short name of your own, shown wherever the run appears (Manual §6.1.2). It '
        'changes no grouping and no analysis.'),
    'solvent_blank_item_id': (
        'The c = 0 solvent run subtracted from this series to form its excess '
        'Rayleigh ratio (Theory Guide §1.7; Manual §6.1.5).'),
    'mean_count_rate_cps': (
        'The Nonlinear cumulant and the distribution fits read it in their default '
        'residual weight (Theory Guide §3.2.9; Manual §6.1.4).'),
    'solvent_blank_intensity_90deg': (
        "The pure solvent's reading at 90°, in the loaded intensity column's units, "
        'before dark-count subtraction. It stands in for a solvent blank that was never '
        'measured (Manual §6.6). Every result computed on it is flagged unreliable, Rg '
        'included (Theory Guide §1.7.2).'),
    'dn_dc_mL_per_g': (
        'Refractive-index increment of this solute in this solvent (Theory Guide §1.5). '
        'A blank cell puts Mw and the absolute A₂ on a flagged arbitrary scale '
        '(Manual §6.5).'),
    'solute_refractive_index': (
        "Refractive index of the particle or solute itself, not the solvent's and not "
        'dn/dc. It sets the contrast m = solute / solvent index for the DLS RDG and Mie '
        'weightings and the SLS Mie fit (Theory Guide §4.10; Manual §9.1.2).'),
    'shell_refractive_index': (
        'Refractive index of the shell of a core–shell (coated) particle. Only the SLS '
        'core–shell fit reads it (Theory Guide §4.11).'),
    'concentration_g_per_mL': (
        "On an SLS series, 0 marks the solvent blank. An empty cell puts the series' Mw "
        'on an arbitrary scale (Theory Guide §4.3; Manual §9.1.2).'),
    'wavelength_nm': (
        "Part of the sample's identity, used by every run of the sample (Manual §7.1)."),
}


def _fmt_num(x: float) -> str:
    """Clean numeric display: no float-noise tail (0.00089, not 0.000890000…1)."""
    return f'{x:.10g}'


def _empty(value: Any) -> bool:
    """Whether a stored value is an empty cell: nothing stored, or a blank string."""
    return value is None or (isinstance(value, str) and not value.strip())


@dataclass(frozen=True)
class CellState:
    """What one cell of the tab shows: its text, the mark of where its value came from (a
    `gui.widgets.MARK_SENTENCE` key, None for a value the user typed or an empty cell),
    its tooltip, whether its edit is pending (tinted), whether the user may edit it, and
    whether it is greyed (a value the user does not own here, or one not in use)."""
    text: str
    mark: Optional[str]
    tooltip: str
    pending: bool
    editable: bool
    greyed: bool


@dataclass(frozen=True)
class CellPaint:
    """How one cell is painted, read off its widget: the background and text colours as
    '#rrggbb' (None where the theme's own colour applies), and whether its text is
    italic, the cue of a pending edit that does not ride on colour."""
    background: Optional[str]
    foreground: Optional[str]
    italic: bool


@dataclass(frozen=True)
class _Cell:
    """What one cell is to show, computed from the views before it is applied."""
    text: str = ''
    mark: Optional[str] = None
    tooltip: str = ''
    pending: bool = False
    editable: bool = True
    greyed: bool = False
    choices: Tuple[Tuple[str, Any], ...] = ()
    placeholder: str = ''


class _ChoiceDelegate(QtWidgets.QStyledItemDelegate):
    """Edits a grid cell whose value is one of a fixed list (polarization, a series'
    solvent blank) with a dropdown over the cell; any other cell with the default editor.
    The choices ride the cell (`_CHOICES_ROLE`), so the grid's own text is what is edited
    and an edit reaches the grid's `itemChanged` like any other.

    Qt emits no `itemChanged` for a cell set to the text it already holds, so text the
    user typed that equals the cell's own (a column edit typed into a cell that already
    shows the value, a run pinned to the nominal temperature its cell shows greyed) is
    handed on by `typed_unchanged`; a cell clicked into and left untyped is not."""

    typed_unchanged = QtCore.Signal(QtCore.QModelIndex)

    def createEditor(self, parent, option, index):            # noqa: N802 -- Qt override
        choices = index.data(_CHOICES_ROLE)
        if not choices:
            return super().createEditor(parent, option, index)
        combo = QtWidgets.QComboBox(parent)
        combo.addItems([shown for shown, _stored in choices])
        combo.activated.connect(lambda _i, c=combo: self._finish(c))
        return combo

    def setEditorData(self, editor, index):                   # noqa: N802 -- Qt override
        if isinstance(editor, QtWidgets.QComboBox):
            found = editor.findText(index.data(QtCore.Qt.ItemDataRole.DisplayRole) or '')
            editor.setCurrentIndex(max(found, 0))
            return
        super().setEditorData(editor, index)

    def setModelData(self, editor, model, index):             # noqa: N802 -- Qt override
        if isinstance(editor, QtWidgets.QComboBox):
            model.setData(index, editor.currentText(), QtCore.Qt.ItemDataRole.EditRole)
            return
        before = index.data(QtCore.Qt.ItemDataRole.EditRole)
        super().setModelData(editor, model, index)
        if (isinstance(editor, QtWidgets.QLineEdit) and editor.isModified()
                and index.data(QtCore.Qt.ItemDataRole.EditRole) == before):
            self.typed_unchanged.emit(index)

    def _finish(self, editor) -> None:
        self.commitData.emit(editor)
        self.closeEditor.emit(editor)


class _GridHeader(QtWidgets.QHeaderView):
    """A runs grid's column header. A press on a section, or a drag across sections,
    selects whole columns, the gesture a column edit starts from; `selecting` is True
    while the header's own press or drag runs, so the tab tells that selection from a
    cell's (`DataModule._on_grid_selection`). In a grid of one run a column is one cell, so
    nothing in the selection itself says which made it. The flag is set and cleared around
    each event, so no event that never arrives can leave it set."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(QtCore.Qt.Orientation.Horizontal, parent)
        self.selecting = False
        # As QTableView sets up its own header.
        self.setSectionsClickable(True)
        self.setHighlightSections(True)

    def mousePressEvent(self, event) -> None:                 # noqa: N802 -- Qt override
        self.selecting = True
        try:
            super().mousePressEvent(event)
        finally:
            self.selecting = False

    def mouseMoveEvent(self, event) -> None:                  # noqa: N802 -- Qt override
        self.selecting = True
        try:
            super().mouseMoveEvent(event)
        finally:
            self.selecting = False


class _PanelRow:
    """The widgets of one sample-panel row: label, mark, editor (with the Other… box for
    the solvent), unit and From… picker."""

    def __init__(self, field: str) -> None:
        self.field = field
        self.label: Optional[QtWidgets.QLabel] = None
        self.mark: Optional[QtWidgets.QLabel] = None
        self.editor: Optional[QtWidgets.QWidget] = None
        self.other: Optional[QtWidgets.QLineEdit] = None
        self.unit: Optional[QtWidgets.QWidget] = None
        self.picker: Optional[SourcePicker] = None


class _Grid:
    """One runs grid and its title row: the measurement kind, its columns' keys and its
    rows' runs, and the Columns ▾ menu's entry per optional field."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.title_row: Optional[QtWidgets.QWidget] = None
        self.table: Optional[QtWidgets.QTableWidget] = None
        self.columns_button: Optional[QtWidgets.QToolButton] = None
        self.actions: Dict[str, QtGui.QAction] = {}
        self.columns: Tuple[str, ...] = ()
        self.runs: Tuple[str, ...] = ()


class DataModule(QtWidgets.QWidget):
    """Parameter confirmation surface for the focused run's sample."""

    committed = QtCore.Signal()            # emitted after a commit (grouping may change)
    run_focus_requested = QtCore.Signal(str)   # a grid row chosen: focus that run

    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.item_id: Optional[str] = None
        self._sample_id: Optional[str] = None
        # Every measurement highlighted in the sidebar (the focused one is item_id): a
        # panel edit reaches each of their samples.
        self._selected_ids: Tuple[str, ...] = ()
        self._suppress = False
        self._panel_keys: Tuple[str, ...] = ()
        self._panel_rows: Dict[str, _PanelRow] = {}
        # Whether the user chose Other… for the solvent and has not typed a name yet.
        self._solvent_other_mode = False
        # The display unit per quantity (the stored value is always canonical), shared by
        # the panel and both grids, kept across samples within the session.
        self._units: Dict[str, str] = {}
        # An optional column the user showed from Columns ▾, by (kind, field).
        self._optional_shown: Dict[Tuple[str, str], bool] = {}
        self._estimate_list = False
        self._grids: Dict[str, _Grid] = {}
        self._build_ui()
        self.set_measurement(None)

    # ------------------------------------------------------------------ UI ---
    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        self.header = QtWidgets.QLabel()
        self.header.setWordWrap(True)
        layout.addWidget(self.header)
        self.selection_line = ThemedLabel('', role='hint', size=11, hide_when_empty=True)
        self.selection_line.setWordWrap(True)
        layout.addWidget(self.selection_line)

        self.body_scroll = QtWidgets.QScrollArea()
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        body = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(section_header(
            'Physical Parameters — edit, then Update to apply',
            'The sample, entered once for all its runs:',
            bullets=[
                'Every analysis needs solute, solvent, temperature, wavelength and solvent '
                'index. DLS needs a viscosity for a size. Solute and shell indices are '
                'optional.',
                'An edit here reaches every sample selected in the sidebar.',
                'A library <b>Solvent</b> supplies the index and viscosity, grayed. To type '
                'your own, name the solvent through <b>Other…</b>.',
                '<b>From…</b> beside a row fills it with a value a loaded file recorded.',
                '<b>Chain type</b>: a <b>Linear</b> reference defines the linear Rg–Mw and '
                'Rh–Mw laws, a <b>Branched</b> target gets g (from Rg) and/or h (from Rh), '
                'and <b>—</b> is untagged.',
                'Each field, the library and the marks: Manual §6.',
            ]))
        self.panel = QtWidgets.QWidget()
        self._panel_layout = QtWidgets.QGridLayout(self.panel)
        self._panel_layout.setContentsMargins(0, 0, 0, 0)
        self._panel_layout.setHorizontalSpacing(6)
        col.addWidget(self.panel)

        for kind, title in (('dls', 'DLS runs'), ('sls', 'SLS series')):
            grid = self._build_grid(kind, title)
            self._grids[kind] = grid
            col.addWidget(grid.title_row)
            col.addWidget(grid.table)
            if kind == 'dls':
                col.addWidget(self._build_count_rate_row())
        self.dls_grid = self._grids['dls'].table
        self.sls_grid = self._grids['sls'].table

        # The marks shown on the current sample, each icon with its word; data-dependent
        # chrome, hidden while no measurement is shown.
        self.legend = QtWidgets.QWidget()
        legend_row = QtWidgets.QHBoxLayout(self.legend)
        legend_row.setContentsMargins(0, 0, 0, 0)
        self._legend_items: Dict[str, Tuple[QtWidgets.QLabel, QtWidgets.QLabel]] = {}
        for mark in MARK_SENTENCE:
            icon, word = mark_legend_entry(mark)
            legend_row.addWidget(icon)
            legend_row.addWidget(word)
            self._legend_items[mark] = (icon, word)
        self._legend_plain = ThemedLabel('plain = typed by you', size=11)
        legend_row.addWidget(self._legend_plain)
        legend_row.addStretch(1)
        col.addWidget(self.legend)

        # Non-blocking note on who supplies the solvent's index and viscosity
        # (`Controller.library_supply`): the library's reason where it has no value, the
        # range where it extrapolates, its estimated list, or a solvent it does not carry
        # whose values are missing. A standing fact, refreshed with the other notes.
        self.library_note = ThemedLabel('', role='hint', size=11)
        self.library_note.setWordWrap(True)
        col.addWidget(self.library_note)
        self.file_value_note = ThemedLabel('', role='hint', size=11)
        self.file_value_note.setWordWrap(True)
        col.addWidget(self.file_value_note)
        # Passive plausibility note (a likely unit slip in the focused run's T / n): a
        # neutral ⓘ qualifier, not an alarm -- the value is user-owned and used as entered.
        # Shares its band with the load-time warning (implausible_metadata_reasons).
        self.plausibility_note = ThemedLabel('', size=11)
        self.plausibility_note.setWordWrap(True)
        col.addWidget(self.plausibility_note)
        # The focused run's mean count rate against its linked trace's own mean: its own
        # label, so a unit slip in T / n is never crowded out by this one.
        self.trace_divergence_note = ThemedLabel('', size=11)
        self.trace_divergence_note.setWordWrap(True)
        col.addWidget(self.trace_divergence_note)
        col.addStretch(1)
        self.body_scroll.setWidget(body)
        layout.addWidget(self.body_scroll, 1)

        # The commit cluster, outside the scrolled body so it is in view by construction.
        row = QtWidgets.QHBoxLayout()
        self.update_button = QtWidgets.QPushButton('Update')
        self.update_button.setToolTip(
            'If an identity edit gives two samples the same identity, all four parts '
            'set, they merge (Manual §6.2).')
        self.update_button.clicked.connect(self._on_update)
        self.discard_button = QtWidgets.QPushButton('Discard')
        self.discard_button.setToolTip(
            'Discard every edit not yet applied with Update, on every run and sample and '
            'in the calibration, back to the last applied values.')
        self.discard_button.clicked.connect(self._on_discard)
        self.clear_all_button = QtWidgets.QPushButton('Clear all')
        self.clear_all_button.setToolTip(
            'Clear the properties of the selected samples, keeping their identity, name '
            "and every run's own values (Manual §6.2).")
        self.clear_all_button.clicked.connect(self._on_clear_all)
        row.addWidget(self.update_button)
        row.addWidget(self.discard_button)
        row.addWidget(self.clear_all_button)
        self.pending = ThemedLabel('', role='pending')
        row.addWidget(self.pending, 1)
        layout.addLayout(row)

    def _build_grid(self, kind: str, title: str) -> _Grid:
        """One runs grid under its title row, the row carrying the Columns ▾ menu."""
        grid = _Grid(kind)
        grid.title_row = QtWidgets.QWidget()
        title_layout = QtWidgets.QHBoxLayout(grid.title_row)
        title_layout.setContentsMargins(0, 6, 0, 0)
        title_layout.addWidget(ThemedLabel(title, role='header', bold=True))
        title_layout.addWidget(HelpBadge(
            'One row per run of the sample:',
            bullets=[
                'Select cells in one column and type once to edit them all.',
                'A <b>Label</b> typed over several is numbered (<b>batch 1</b>, '
                '<b>batch 2</b> …).',
                'Click a row to focus that run on every tab.',
                'Click a header marked ▾ to choose its unit.',
                '<b>Mean count rate</b>: <b>From…</b> under the DLS grid fills the '
                'focused run\'s from its file or linked trace.',
                '<b>Polarization (DDLS)</b>: <b>VV</b> is polarized, <b>VH</b> depolarized, '
                '<b>VU</b> without an analyzer, and <b>—</b> unspecified, for ordinary DLS.',
                'Each column: Manual §6.1.2.',
            ]))
        grid.columns_button = QtWidgets.QToolButton()
        grid.columns_button.setText('Columns ▾')
        grid.columns_button.setToolTip(_COLUMNS_MENU_TIP)
        grid.columns_button.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        grid.columns_button.setMenu(QtWidgets.QMenu(grid.columns_button))
        title_layout.addWidget(grid.columns_button)
        title_layout.addStretch(1)

        table = QtWidgets.QTableWidget(0, 0)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectItems)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
                              | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
                              | QtWidgets.QAbstractItemView.EditTrigger.AnyKeyPressed)
        table.setSortingEnabled(False)
        delegate = _ChoiceDelegate(table)
        delegate.typed_unchanged.connect(
            lambda index, g=grid: self._on_grid_item_changed(
                g, g.table.item(index.row(), index.column())))
        table.setItemDelegate(delegate)
        # The body scrolls, not the grid: it takes its content height (`_fit_height`).
        table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.verticalHeader().setVisible(True)
        header = _GridHeader(table)
        table.setHorizontalHeader(header)
        header.setStretchLastSection(False)
        header.sectionClicked.connect(lambda logical, g=grid: self._on_header_clicked(g, logical))
        table.itemChanged.connect(lambda item, g=grid: self._on_grid_item_changed(g, item))
        table.itemSelectionChanged.connect(lambda g=grid: self._on_grid_selection(g))
        grid.table = table
        return grid

    def _build_count_rate_row(self) -> QtWidgets.QWidget:
        """The focused DLS run's mean count rate source and its From… picker."""
        holder = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        self.count_rate_source_label = ThemedLabel('', size=11)
        self.count_rate_picker = SourcePicker(
            'From…', title='Mean count rate',
            prompt='Fill the mean count rate from:')
        self.count_rate_picker.picked.connect(self._on_count_rate_source_picked)
        row.addWidget(self.count_rate_source_label)
        row.addWidget(self.count_rate_picker)
        row.addStretch(1)
        self._count_rate_row = holder
        return holder

    # ---------------------------------------------------------- selection ---
    def set_selected_ids(self, item_ids) -> None:
        """Record which measurements are highlighted in the sidebar. The shell calls this
        on every selection change; the focused one is set by `set_measurement`. A panel
        edit reaches each of their samples."""
        self._selected_ids = tuple(item_ids)
        self._refresh_selection_line()

    def set_measurement(self, item_id: Optional[str]) -> None:
        """Show `item_id`'s sample with `item_id` focused, or nothing for None. A run of
        the sample already shown moves the focus mark, the header, the count-rate row and
        the focused run's notes and keeps the grids' cell selection; the grids are rebuilt
        only when the sample, its runs or its columns differ."""
        sid = None if item_id is None else self.controller.sample_id_of(item_id)
        if sid is None:
            self._show_nothing()
            set_flag(self.plausibility_note, '', problem=False)
            set_flag(self.trace_divergence_note, '', problem=False)
            return
        self.item_id = item_id
        runs = self._sample_runs(sid)
        kinds = tuple(k for k in self._grids if runs[k])
        keys = panel_fields(kinds)
        if sid != self._sample_id or keys != self._panel_keys:
            self._solvent_other_mode = False
        if keys != self._panel_keys:
            # Hiding a focused row's box finishes its unfinished typing, which would then
            # land on the sample now shown; `_show_solvent` guards the same hazard.
            self._suppress = True
            try:
                self._build_panel(keys)
            finally:
                self._suppress = False
        self._sample_id = sid
        for kind, grid in self._grids.items():
            columns = self._grid_columns(kind)
            if runs[kind] != grid.runs or columns != grid.columns:
                self._build_grid_rows(grid, runs[kind], columns)
        self._set_enabled(True)
        self.legend.show()
        self._refresh()

    def _show_nothing(self) -> None:
        self.item_id = None
        self._sample_id = None
        self._build_panel(())
        for grid in self._grids.values():
            self._build_grid_rows(grid, (), ())
            grid.title_row.hide()
            grid.table.hide()
        self._count_rate_row.hide()
        # Don't repeat "load data" here (the load buttons and status bar say it); point at
        # the next step. The identity card goes with the measurement.
        self.header.setText('No run selected — pick one in the Workspace list.')
        self.header.setToolTip('')
        self.selection_line.setText('')
        self._set_enabled(False)
        self.pending.setText('')
        self.library_note.setText('')
        self.file_value_note.setText('')
        self.legend.hide()

    def _sample_runs(self, sample_id: str) -> Dict[str, Tuple[str, ...]]:
        """The sample's runs per kind, in sidebar order (`sidebar_measurement_order`)."""
        out: Dict[str, List[str]] = {kind: [] for kind in self._grids}
        for iid in sidebar_measurement_order(self.controller):
            if self.controller.sample_id_of(iid) == sample_id:
                kind = self.controller.workspace.measurements[iid].kind
                out.setdefault(kind, []).append(iid)
        return {kind: tuple(ids) for kind, ids in out.items()}

    def _selected_samples(self) -> List[str]:
        """The focused run's sample, then each other sample a highlighted run belongs to."""
        out: List[str] = []
        for iid in (self.item_id, *self._selected_ids):
            sid = None if iid is None else self.controller.sample_id_of(iid)
            if sid is not None and sid not in out:
                out.append(sid)
        return out

    def _panel_targets(self, field: str) -> List[str]:
        """The samples a panel edit of `field` is written to: each selected sample whose
        panel shows the field, which a sample's runs decide (`panel_fields`)."""
        out = []
        for sid in self._selected_samples():
            runs = self._sample_runs(sid)
            if field in panel_fields(k for k in self._grids if runs[k]):
                out.append(sid)
        return out

    # -------------------------------------------------------------- panel ---
    def _build_panel(self, keys: Tuple[str, ...]) -> None:
        """Lay the panel's rows out in two field columns, so it stays short."""
        while self._panel_layout.count():
            widget = self._panel_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._panel_rows = {}
        self._panel_keys = tuple(keys)
        half = (len(keys) + 1) // 2
        for i, key in enumerate(keys):
            block, r = (0, i) if i < half else (1, i - half)
            base = 6 * block
            row = self._build_panel_row(key)
            self._panel_rows[key] = row
            self._panel_layout.addWidget(row.label, r, base)
            self._panel_layout.addWidget(row.mark, r, base + 1)
            self._panel_layout.addWidget(row.editor, r, base + 2)
            self._panel_layout.addWidget(row.unit, r, base + 3)
            self._panel_layout.addWidget(row.picker, r, base + 4)
        for c in (2, 8):
            self._panel_layout.setColumnStretch(c, 1)
        self._panel_layout.setColumnMinimumWidth(5, 18)
        self.panel.setVisible(bool(keys))

    def _build_panel_row(self, key: str) -> _PanelRow:
        spec = _spec(key)
        row = _PanelRow(key)
        row.label = QtWidgets.QLabel(spec.sample_label or spec.label)
        row.label.setToolTip(_ROW_TOOLTIPS.get(key, ''))
        row.mark = QtWidgets.QLabel()
        row.mark.setFixedSize(MARK_SIZE, MARK_SIZE)
        if spec.editor == 'solvent':
            row.editor = self._build_solvent_editor(row)
            row.label.setToolTip(_SOLVENT_TIP)
        elif spec.editor == 'combo':
            combo = QtWidgets.QComboBox()
            for shown, stored in _COMBO_CHOICES.get(key, ()):
                combo.addItem(shown, stored)
            combo.activated.connect(lambda index, k=key: self._on_panel_combo(k, index))
            if key == 'chain_type':
                combo.setToolTip(_CHAIN_TYPE_TIP)
                row.label.setToolTip(_CHAIN_TYPE_TIP)
            row.editor = combo
        else:
            edit = QtWidgets.QLineEdit()
            edit.editingFinished.connect(lambda k=key: self._on_panel_edited(k))
            # Enter moves to the next field that takes focus, past the labels and marks.
            edit.returnPressed.connect(lambda e=edit: e.focusNextChild())
            row.editor = edit
        if spec.quantity:
            combo = QtWidgets.QComboBox()
            combo.addItems(U.unit_options(spec.quantity))
            combo.setCurrentText(self._unit(spec.quantity))
            combo.setToolTip(_UNIT_TIP)
            combo.currentTextChanged.connect(
                lambda u, q=spec.quantity: self._on_unit_combo(q, u))
            row.unit = combo
        else:
            row.unit = ThemedLabel(spec.unit or '', role='muted')
        row.picker = SourcePicker('From…', title=f'{spec.label} recorded by a file',
                                  prompt='Fill the sample\'s value from what a file recorded:')
        row.picker.picked.connect(lambda source, k=key: self._on_panel_offer_picked(k, source))
        row.picker.hide()
        return row

    def _build_solvent_editor(self, row: _PanelRow) -> QtWidgets.QWidget:
        """The solvent: a CLOSED dropdown over the library's solvents, grouped into its
        measured and estimated lists (`gui.solvent_picker`), plus an Other… entry that
        reveals a text box for a solvent the library does not carry.

        Closed rather than editable, because that is what lets the program store a
        solvent name verbatim: a picked value is canonical by construction. A name entered
        through Other… that the library does not carry is its own sample and gets no
        library index or viscosity, which is the way to enter one's own values."""
        combo = QtWidgets.QComboBox()
        populate_solvent_combo(combo, include_blank=True, include_other=True)
        combo.setToolTip(_SOLVENT_TIP)
        combo.activated.connect(self._on_solvent_picked)
        other = QtWidgets.QLineEdit()
        other.setPlaceholderText('Solvent name')
        other.setToolTip(
            'The solvent name is stored exactly as typed (Manual §6.3). A solvent the '
            'library does not carry leaves the refractive index and viscosity to you.')
        other.hide()
        other.editingFinished.connect(self._on_solvent_typed)
        holder = QtWidgets.QWidget()
        box = QtWidgets.QHBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        box.addWidget(combo, 1)
        box.addWidget(other, 1)
        holder.setFocusProxy(combo)
        row.other = other
        self._solvent_combo = combo
        return holder

    # -------------------------------------------------------------- grids ---
    def _grid_columns(self, kind: str) -> Tuple[str, ...]:
        """Every column a grid of `kind` carries, shown or not: the file name, the fields
        (`grid_fields`), the viscosity used where the kind reads one, and a file-value
        column per sample property the kind reads."""
        reads = _kind_reads(kind)
        columns = (FILE_COLUMN,) + grid_fields(kind)
        if 'viscosity_Pa_s' in reads:
            columns += (ETA_USED_COLUMN,)
        columns += tuple(f + FILE_VALUE_SUFFIX for f in _sample.SAMPLE_PROPERTY_FIELDS
                         if f in reads)
        return columns

    def _build_grid_rows(self, grid: _Grid, runs: Tuple[str, ...],
                         columns: Tuple[str, ...]) -> None:
        table = grid.table
        was = self._suppress
        self._suppress = True
        try:
            table.clear()
            table.setColumnCount(len(columns))
            table.setRowCount(len(runs))
            # The text here sizes the columns; every refresh re-sets it and the header's
            # tooltip (`_refresh_headers`), which follow the sample shown.
            for c, key in enumerate(columns):
                table.setHorizontalHeaderItem(
                    c, QtWidgets.QTableWidgetItem(self._header_text(key)))
            for r in range(len(runs)):
                table.setVerticalHeaderItem(r, QtWidgets.QTableWidgetItem(''))
                for c in range(len(columns)):
                    table.setItem(r, c, QtWidgets.QTableWidgetItem(''))
        finally:
            self._suppress = was
        grid.columns, grid.runs = tuple(columns), tuple(runs)
        table.resizeColumnsToContents()          # the headers' widths; values grow them
        self._build_columns_menu(grid)
        shown = bool(runs)
        grid.title_row.setVisible(shown)
        table.setVisible(shown)

    def _build_columns_menu(self, grid: _Grid) -> None:
        menu = grid.columns_button.menu()
        menu.clear()
        grid.actions = {}
        for key in grid.columns:
            if not _spec(key).optional_column:
                continue
            action = menu.addAction(_spec(key).label)
            action.setCheckable(True)
            action.toggled.connect(
                lambda on, k=grid.kind, f=key: self._on_optional_toggled(k, f, on))
            grid.actions[key] = action
        grid.columns_button.setVisible(bool(grid.actions))

    def _column_quantity(self, key: str) -> Optional[str]:
        """The quantity whose display unit a column's header picks, None for a fixed one."""
        if key == ETA_USED_COLUMN:
            return _spec('viscosity_Pa_s').quantity
        if key == FILE_COLUMN:
            return None
        if key.endswith(FILE_VALUE_SUFFIX):
            return _spec(key[:-len(FILE_VALUE_SUFFIX)]).quantity
        return _spec(key).quantity

    def _header_text(self, key: str) -> str:
        """A column's header: its label with its unit, a picked unit marked ▾; a file-value
        column's label says "file" before the unit of the field it shows."""
        if key == FILE_COLUMN:
            return 'File'
        if key == ETA_USED_COLUMN:
            return f'η used ({self._unit(self._column_quantity(key))} ▾)'
        field = key[:-len(FILE_VALUE_SUFFIX)] if key.endswith(FILE_VALUE_SUFFIX) else key
        spec = _spec(field)
        if spec.quantity:
            unit = f'{self._unit(spec.quantity)} ▾'
        else:
            unit = spec.unit or ''
        qualifiers = ', '.join(q for q in ('file' if field != key else '', unit) if q)
        return f'{spec.label} ({qualifiers})' if qualifiers else spec.label

    @staticmethod
    def _fit_height(table: QtWidgets.QTableWidget) -> None:
        """Size the grid to its content, so the body scrolls rather than the grid."""
        header = table.horizontalHeader()
        height = (2 * table.frameWidth()
                  + max(header.height(), header.sizeHint().height())
                  + table.verticalHeader().length()
                  + table.horizontalScrollBar().sizeHint().height())
        table.setFixedHeight(height)

    # ------------------------------------------------------------ refresh ---
    def _refresh(self) -> None:
        """Repaint everything the tab shows from the controller's views: the header, the
        panel, both grids and their columns, the legend, the notes and the pending state."""
        if self.item_id is None:
            return
        # A commit can merge the shown sample into another, and a load or a removal change
        # its runs: then the tab is pointed at the focused run afresh.
        sid = self.controller.sample_id_of(self.item_id)
        if sid != self._sample_id or self._sample_runs(sid) != {
                kind: grid.runs for kind, grid in self._grids.items()}:
            self.set_measurement(self.item_id)
            return
        sample = self.controller.sample_view(self._sample_id)
        runs = {iid: self.controller.measurement_view(iid)
                for grid in self._grids.values() for iid in grid.runs}
        supplies = {iid: self.controller.library_supply(iid) for iid in runs}
        # The library's list for the sample's solvent, which tells its two marks apart.
        self._estimate_list = (
            self.controller.library_supply(self.item_id).library_tier == 'estimate')
        was = self._suppress
        self._suppress = True
        try:
            self._refresh_header()
            panel_text = self._refresh_panel(sample)
            for grid in self._grids.values():
                self._refresh_grid(grid, sample, runs, supplies, panel_text)
        finally:
            self._suppress = was
        self._refresh_legend()
        self._refresh_pending()

    def _refresh_header(self) -> None:
        lm = self.controller.workspace.measurements[self.item_id]
        sample = self.controller.sample_view(self._sample_id)
        counts = []
        for grid, one, many in ((self._grids['dls'], 'DLS run', 'DLS runs'),
                                (self._grids['sls'], 'SLS series', 'SLS series')):
            if grid.runs:
                counts.append(f'{len(grid.runs)} {one if len(grid.runs) == 1 else many}')
        self.header.setText(
            f'<b>{sample.display_name}</b> &mdash; {", ".join(counts)} &middot; '
            f'{measurement_display_name(lm)}')
        self.header.setToolTip(
            measurement_hover_card(lm, run_name=self.controller.current_run_name))
        self._refresh_selection_line()

    def _refresh_selection_line(self) -> None:
        sids = self._selected_samples() if self.item_id is not None else []
        if len(sids) < 2:
            self.selection_line.setText('')
            return
        names = [self.controller.sample_view(s).display_name for s in sids]
        shown = ', '.join(names[:3]) + (', …' if len(names) > 3 else '')
        self.selection_line.setText(
            f'Sample edits reach the {len(names)} selected samples: {shown}')

    def _unit(self, quantity: str) -> str:
        """The display unit of `quantity`, its human-scale default until one is chosen."""
        if quantity not in self._units:
            self._units[quantity] = U.default_unit(quantity)
        return self._units[quantity]

    # ---- the cells ----
    def _display_text(self, key: str, v, sigma: Optional[float] = None,
                      origin: Optional[str] = None) -> str:
        """`v`, a canonical value of field `key`, as shown in the current unit.

        With `sigma`, the library's display uncertainty of a value it supplies, the value is
        rounded at the place the uncertainty supports, KEEPING the trailing zeros that
        place implies (1.3300, not 1.33); the value a fit receives is the unrounded one. A
        mean count rate the program set (`origin` neither None nor 'user') is a computed
        quantity with no ±, shown at the Settings no-uncertainty significant figures; a
        value the user typed is echoed as entered. A dropdown field shows its choice's
        label."""
        if v is None:
            return ''
        spec = _spec(key)
        if sigma is not None and isinstance(v, (int, float)):
            if spec.quantity:
                # Converting the σ through from_canonical holds for a PURE-SCALE quantity
                # only, which every field the library supplies is (`LIBRARY_FIELDS`: the
                # viscosity, and the solvent index, which has no unit).
                q = spec.quantity
                unit = self._unit(q)
                return format_value_at_uncertainty(
                    U.from_canonical(q, float(v), unit),
                    U.from_canonical(q, float(sigma), unit))
            return format_value_at_uncertainty(float(v), sigma)
        if spec.quantity and isinstance(v, (int, float)):
            shown = U.from_canonical(spec.quantity, float(v), self._unit(spec.quantity))
            if key == _sample.COUNT_RATE_FIELD and origin not in (None, 'user'):
                return format_fixed_sig(shown, self.controller.settings.no_uncertainty_sig_figs)
            return _fmt_num(shown)
        if isinstance(v, float):
            return _fmt_num(v)
        for shown, stored in _COMBO_CHOICES.get(key, ()):
            if stored == v:
                return shown
        return str(v)

    def _condition_text(self, condition) -> str:
        """The condition a tag states, for a reader: solvent, temperature in the current
        unit, wavelength; '' for none."""
        if not condition:
            return ''
        parts = list(condition) + [None] * 3
        out = []
        if parts[0]:
            out.append(str(parts[0]))
        if parts[1] is not None:
            unit = self._unit('temperature')
            out.append(f'{_fmt_num(U.from_canonical("temperature", float(parts[1]), unit))} '
                       f'{unit}')
        if parts[2] is not None:
            out.append(f'{float(parts[2]):g} nm')
        return f'Condition: {", ".join(out)}.' if out else ''

    def _origin_mark(self, view: FieldView, offers: Sequence[Any]) -> Optional[str]:
        """The mark of a stored value: 'held' for an empty field something offers a value
        for, else its working tag's origin's (`MARK_FOR_ORIGIN`), the solvent library's
        estimated list told apart; none for a typed, an untagged or an empty value."""
        tag = view.working_tag
        if tag is not None and tag.origin == 'library':
            return 'library_estimate' if self._estimate_list else 'library'
        if _empty(view.working):
            return 'held' if offers else None
        return None if tag is None else MARK_FOR_ORIGIN.get(tag.origin)

    def _value_cell(self, key: str, view: FieldView, offers: Sequence[Any] = (),
                    offer_lines: Sequence[str] = ()) -> _Cell:
        """A stored value's cell: its text, its mark and a tooltip naming its origin, the
        condition its tag states and, for a held field, what is offered."""
        tag = view.working_tag
        mark = self._origin_mark(view, offers)
        origin = None if tag is None else tag.origin
        condition = '' if tag is None else self._condition_text(tag.condition)
        tip = mark_tooltip(mark, condition, offer_lines if mark == 'held' else ())
        return _Cell(text=self._display_text(key, view.working, origin=origin), mark=mark,
                     tooltip=tip if mark else '', pending=view.pending)

    def _library_cell(self, key: str, view: FieldView, found: LibraryValue,
                      solvent: Optional[str], lead: str = '', panel: bool = False) -> _Cell:
        """A value the solvent library supplies: greyed and read-only, its value rounded at
        its display uncertainty, "(extrapolated)" outside the record's range, or why it has
        none; the tooltip names the library's list (the mark's sentence), the condition and
        the library's facts there."""
        mark = self._origin_mark(view, ())
        if view.working is None:
            text = _REFUSED_CELL_TEXT.get(found.reason, '')
        else:
            text = self._display_text(key, view.working, found.sigma)
            if found.extrapolation:
                text = f'{text} {_EXTRAPOLATED_MARK}'
        facts = self._lib_tooltip(key, found, solvent, panel=panel)
        condition = self._condition_text(view.working_tag.condition)
        tip = mark_tooltip(mark, ' '.join(t for t in (lead, condition, facts) if t))
        return _Cell(text=text, mark=mark, tooltip=tip, pending=view.pending,
                     editable=False, greyed=True)

    def _refresh_panel(self, sample) -> Dict[str, str]:
        """Fill the panel from the sample's view; returns each row's text."""
        solvent = sample.fields['solvent_name'].working
        texts = {}
        for key, row in self._panel_rows.items():
            view = sample.fields.get(key) or FieldView(None, None, None, None, False)
            cell = self._panel_cell(key, view, solvent, sample)
            self._apply_panel_row(row, cell, view)
            texts[key] = cell.text
        return texts

    def _panel_cell(self, key: str, view: FieldView, solvent, sample) -> _Cell:
        tag = view.working_tag
        found = (self.controller.sample_library_value(sample.sample_id, key)
                 if tag is not None and tag.origin == 'library' else None)
        if found is not None:
            cell = self._library_cell(key, view, found, solvent, lead=_LIBRARY_VISCOSITY_TIP,
                                      panel=True)
            stated = self._stated_line(key, view.offers)
            if stated:
                cell = dataclasses.replace(cell, tooltip=f'{cell.tooltip}\n{stated}')
            return cell
        offers = view.offers
        lines = [self._offer_line(key, o) for o in offers]
        cell = self._value_cell(key, view, offers, lines)
        if key == 'name' and _empty(view.working):
            cell = dataclasses.replace(cell, placeholder=sample.display_name)
        if key == 'solvent_blank_intensity_90deg':
            inert = self.controller.sample_has_measured_blank(self._sample_id)
            tip = self._typed_blank_tip(inert, view.working)
            cell = dataclasses.replace(
                cell, editable=not inert, greyed=inert,
                tooltip='\n'.join(t for t in (cell.tooltip, tip) if t))
        return cell

    def _offer_parts(self, key: str, offer) -> Tuple[str, str]:
        """An offer as (its value with its unit, the display name of its run)."""
        spec = _spec(key)
        unit = self._unit(spec.quantity) if spec.quantity else (spec.unit or '')
        value = f'{self._display_text(key, offer.value)} {unit}'.strip()
        return value, measurement_display_name(
            self.controller.workspace.measurements[offer.item_id])

    def _stated_line(self, key: str, offers: Sequence[Any]) -> str:
        """What the sample's files stated for a field the library supplies, which no fit
        uses: up to three distinct values as shown, then how many more; '' for none."""
        shown: List[str] = []
        for offer in offers:
            value, _run = self._offer_parts(key, offer)
            if value not in shown:
                shown.append(value)
        if not shown:
            return ''
        more = f' and {len(shown) - 3} more' if len(shown) > 3 else ''
        return f"Its files state {', '.join(shown[:3])}{more}, which no fit uses."

    def _offer_line(self, key: str, offer) -> str:
        """One offer as a tooltip line: the value with its unit, and its run."""
        value, run = self._offer_parts(key, offer)
        return f'{value} from {run}'

    def _typed_blank_tip(self, inert: bool, stored) -> str:
        """The typed 90° blank's state: not in use while the sample holds a measured blank,
        which always wins (`Workspace.solvent_reference_for`), else the controller's
        validation of it. A value typed earlier is kept, inert, because removing the
        sample's last measured blank makes it the blank in use again."""
        if inert:
            tip = ('This sample has a measured c = 0 solvent blank, which always wins, '
                   'so this field is not in use.')
            if stored:
                tip += (' The value shown is kept but inert; it would become the blank '
                        "again only if the sample's last measured blank were removed.")
            return tip
        problem = self.controller.validate_typed_blank(self._sample_id)
        return problem or 'No measured blank in this sample: this value will be used.'

    def _apply_panel_row(self, row: _PanelRow, cell: _Cell, view: FieldView) -> None:
        editor = row.editor
        if row.field == 'solvent_name':
            self._show_solvent(view.working)
            target = self._solvent_combo
        elif isinstance(editor, QtWidgets.QComboBox):
            found = editor.findData(view.working)
            editor.setCurrentIndex(found if found >= 0 else 0)
            target = editor
        else:
            editor.setText(cell.text)
            editor.setModified(False)
            editor.setReadOnly(not cell.editable)
            editor.setPlaceholderText(cell.placeholder)
            editor.setToolTip(cell.tooltip)
            target = editor
        target.setProperty('pending', cell.pending)
        target.setProperty('greyed', cell.greyed)
        if cell.pending:
            target.setStyleSheet(edited_style(self))
        elif cell.greyed:
            target.setStyleSheet(f'color:{theme_token(self, "muted")};')
        else:
            target.setStyleSheet('')
        row.mark.setProperty('mark', cell.mark)
        row.mark.setToolTip(cell.tooltip)
        if cell.mark:
            row.mark.setPixmap(mark_icon(self, cell.mark).pixmap(MARK_SIZE, MARK_SIZE))
        row.mark.setVisible(bool(cell.mark))
        if isinstance(row.unit, QtWidgets.QComboBox):
            row.unit.setCurrentText(self._unit(_spec(row.field).quantity))
        offers = [] if (view.working_tag is not None
                        and view.working_tag.origin == 'library') else list(view.offers)
        entries = []
        for offer in offers:
            value, run = self._offer_parts(row.field, offer)
            entries.append({'source': offer.item_id, 'value': value, 'label': f'from {run}'})
        row.picker.set_offers(entries)
        row.picker.setVisible(bool(offers))

    def _refresh_grid(self, grid: _Grid, sample, runs, supplies,
                      panel_text: Dict[str, str]) -> None:
        if not grid.runs:
            return
        table = grid.table
        nominal = sample.fields['temperature_K']
        solvent = sample.fields['solvent_name'].working
        offers = {f: sample.fields[f].offers for f in _sample.SAMPLE_PROPERTY_FIELDS
                  if f in sample.fields}
        for r, iid in enumerate(grid.runs):
            run, supply = runs[iid], supplies[iid]
            head = table.verticalHeaderItem(r)
            head.setText(_FOCUS_GLYPH if iid == self.item_id else '')
            for c, key in enumerate(grid.columns):
                cell = self._grid_cell(key, iid, run, supply, nominal, solvent, offers)
                self._apply_item(table.item(r, c), cell)
        self._refresh_columns(grid, sample, runs, supplies, panel_text)
        self._refresh_headers(grid)
        for c in range(len(grid.columns)):
            # Grow a column to fit what it now shows; a width the user widened is kept.
            wanted = max(table.sizeHintForColumn(c),
                         table.horizontalHeader().sectionSizeHint(c))
            if wanted > table.columnWidth(c):
                table.setColumnWidth(c, wanted)
        self._sync_current_row(grid)
        self._fit_height(table)

    def _refresh_headers(self, grid: _Grid) -> None:
        """Each column header's text and passive tooltip, re-set on every refresh so both
        follow the sample shown. While the sample's blanks can be compared, the Solvent
        blank column adds how far they differ: the controller's figure
        (`solvent_blank_disagreement`, the largest factor, larger over smaller, between the
        sample's first-loaded blank and each later one) by the house rule for a value with
        no uncertainty (`format_fixed_sig` at the Settings precision), a value and never a
        verdict. A factor because the figure is symmetric: it says neither blank is the
        higher. Where the controller has no figure (one blank, or none comparable) nothing
        is added, since no figure is not agreement."""
        differ = None
        if any(_spec(key).editor == 'blank' for key in grid.columns):
            ratio = self.controller.solvent_blank_disagreement(self._sample_id)
            if ratio is not None:
                differ = format_fixed_sig(ratio,
                                          self.controller.settings.no_uncertainty_sig_figs)
        for c, key in enumerate(grid.columns):
            text = self._header_text(key)
            if key.endswith(FILE_VALUE_SUFFIX):
                tip = _FILE_VALUE_TIP
            elif key in _COLUMN_TOOLTIPS:
                tip = _COLUMN_TOOLTIPS[key]
            else:
                tip = _ROW_TOOLTIPS.get(key, '')
            if differ is not None and _spec(key).editor == 'blank':
                # The figure compares each later blank with the first loaded (the sample's
                # reference), never two later ones, so the header names the first.
                text = f'{text} (blanks within a factor of {differ} of the first)'
                tip = (f'{tip}\n\nWhich blank a series uses moves its excess Rayleigh ratio, '
                       'Mw, A₂ and Rg.')
            head = grid.table.horizontalHeaderItem(c)
            head.setText(text)
            head.setToolTip(tip)

    def _grid_cell(self, key: str, iid: str, run, supply, nominal: FieldView, solvent,
                   offers) -> _Cell:
        """One grid cell of run `iid`: a pseudo-column's or a field's."""
        if key == FILE_COLUMN:
            lm = self.controller.workspace.measurements[iid]
            return _Cell(text=os.path.splitext(source_file_name(lm))[0], editable=False,
                         tooltip=measurement_hover_card(
                             lm, run_name=self.controller.current_run_name))
        if key == ETA_USED_COLUMN:
            used = supply.fields['viscosity_Pa_s']
            found = supply.values['viscosity_Pa_s']
            if used.working_tag is None or used.working_tag.origin != 'library':
                return _Cell(editable=False)
            return self._library_cell('viscosity_Pa_s', used, found, solvent)
        if key.endswith(FILE_VALUE_SUFFIX):
            field = key[:-len(FILE_VALUE_SUFFIX)]
            mine = [o for o in offers.get(field, ()) if o.item_id == iid]
            if not mine:
                return _Cell(editable=False)
            # What the run's file stated: the file's value, marked as such.
            return _Cell(text=self._display_text(field, mine[0].value), mark='file',
                         tooltip=mark_tooltip('file'), editable=False)
        view = run.fields.get(key) or FieldView(None, None, None, None, False)
        tag = view.working_tag
        if key in VENDOR_SOLVENT_RECORD_KEYS:
            line = self._recorded_index_line(view, run.records)
            if tag is not None and tag.origin == 'library':
                cell = self._library_cell(key, view, supply.values[key], solvent)
            else:
                cell = self._value_cell(key, view)
            if line:
                cell = dataclasses.replace(
                    cell, tooltip='\n'.join(t for t in (cell.tooltip, line) if t))
            return cell
        if tag is not None and tag.origin == 'library':
            return self._library_cell(key, view, supply.values[key], solvent)
        if key == 'temperature_K' and view.working is None and nominal.working is not None:
            return _Cell(text=self._display_text(key, nominal.working), tooltip=_NOMINAL_TIP,
                         pending=view.pending, greyed=True)
        if key == _sample.COUNT_RATE_FIELD:
            # Each offer by its value and what it is, in the words the From… list shows.
            choices = run.count_rate_offers
            unit = self._unit(_spec(key).quantity)
            lines = [f'{self._display_text(key, o["value"], origin=o["source"])} {unit} '
                     f'({o["label"]})' for o in choices]
            cell = self._value_cell(key, view, choices, lines)
            facts = self._count_rate_facts(view, run.records)
            if facts:
                cell = dataclasses.replace(
                    cell, tooltip='\n'.join(t for t in (cell.tooltip, facts) if t))
            return cell
        if _spec(key).editor == 'blank':
            return self._populate_blank_cell(iid, run, view)
        cell = self._value_cell(key, view)
        if key in _COMBO_CHOICES:
            cell = dataclasses.replace(cell, choices=_COMBO_CHOICES[key])
        return cell

    def _count_rate_facts(self, view: FieldView, records: Mapping[str, Any]) -> str:
        """What a run's records and tag add beside its mean count rate: for a replicate
        average, how many runs it averaged and how far apart their rates lie; for a linked
        trace's value, which of its means it is; and the rate the instrument file itself
        recorded, where the cell holds another, since comparing the two is what catches a
        clipped trace section or a trace paired with the wrong angle. '' when they add
        nothing."""
        tag = view.working_tag
        origin = '' if tag is None else tag.origin
        family = origin.split(':')[0]
        if family == 'replicate':
            n = len(records.get('replicate_count_rates_cps') or ())
            spread = records.get('replicate_count_rate_spread')
            apart = ('' if spread is None else
                     f', which lie {format_fixed_sig(100.0 * float(spread), 2)} % apart')
            return f"The mean of the {n} averaged runs' committed count rates{apart}."
        parts = []
        if family == 'trace':
            method = 'outlier-clipped mean' if origin.endswith('sigma_clipped') else 'mean'
            parts.append(f"The linked count-rate trace's {method}.")
        vendor = records.get('vendor_mean_count_rate_cps')
        if vendor is not None and family != 'vendor':
            unit = self._unit(_spec(_sample.COUNT_RATE_FIELD).quantity)
            shown = self._display_text(_sample.COUNT_RATE_FIELD, vendor, origin='vendor')
            parts.append(f'The file itself recorded {shown} {unit}.')
        return ' '.join(parts)

    def _recorded_index_line(self, view: FieldView, records: Mapping[str, Any]) -> str:
        """The solvent index the run's instrument file itself recorded
        (`core.workspace.VENDOR_SOLVENT_RECORD_KEYS`), where the cell shows another (the
        library's, or a value typed since), which no fit uses; '' where the file recorded
        none or the cell is the file's own."""
        recorded = records.get(VENDOR_SOLVENT_RECORD_KEYS['solvent_refractive_index'])
        tag = view.working_tag
        if recorded is None or (tag is not None and tag.origin == 'file'):
            return ''
        return (f"The file itself recorded {self._display_text('solvent_refractive_index', recorded)}"
                ', which no fit uses.')

    def _populate_blank_cell(self, iid: str, run, view: FieldView) -> _Cell:
        """A series' solvent-blank cell: a dropdown over its sample's blanks, the first
        entry the automatic pairing, each blank by the same folder/file name its tooltip
        and the export use. Empty and read-only on a blank itself (it references nothing)
        and where the sample has no blank (nothing to choose)."""
        conc = run.fields['concentration_g_per_mL'].working
        blanks = self.controller.workspace.blank_candidates(self._sample_id)
        if (conc is not None and conc == 0) or not blanks:
            return _Cell(editable=False)
        labels = blank_labels(blanks)
        choices = [(_BLANK_AUTO, None)]
        for b in blanks:
            # A label that already ends in the id (blanks only the id tells apart) is not
            # suffixed twice.
            label, suffix = labels[b.item_id], f'[{b.item_id}]'
            choices.append((label if label.endswith(suffix) else f'{label}  {suffix}',
                            b.item_id))
        shown = next((text for text, stored in choices if stored == view.working),
                     _BLANK_AUTO)
        mark = self._origin_mark(view, ())
        tip = '\n'.join(t for t in (mark_tooltip(mark) if mark else '',
                                    self._refresh_blank_tooltip(iid)) if t)
        return _Cell(text=shown, mark=mark, tooltip=tip, pending=view.pending,
                     choices=tuple(choices))

    def _refresh_blank_tooltip(self, iid: str) -> str:
        """The blank in use for series `iid` and how it was chosen, from the WORKING
        selection, so the tooltip can never contradict the choice beside it."""
        status = self.controller.solvent_blank_status(iid, use_working=True)
        how = {'user': 'your choice',
               'auto:sources': 'automatic — the blank every one of its averaged series '
                               'uses',
               'auto:same-file': 'automatic — the blank from this series\' own file',
               'auto:sample': 'automatic — the sample reference blank',
               'auto:average': 'automatic — the average of the blank it would otherwise '
                               'use'}.get(status['source'], status['source'])
        tip = (f'In use: {status["label"] or "none"} ({how}).'
               if status['item_id'] else 'No solvent blank in this sample.')
        if status['note']:
            tip += f' Note: {status["note"]}.'
        return tip

    def _apply_item(self, item: QtWidgets.QTableWidgetItem, cell: _Cell) -> None:
        """Paint one grid cell: text, mark, tooltip, the pending tint (and its italic, the
        cue that does not ride on colour), the muted brush of a greyed cell, editability
        and its dropdown choices."""
        item.setText(cell.text)
        item.setData(_MARK_ROLE, cell.mark)
        item.setData(QtCore.Qt.ItemDataRole.DecorationRole,
                     mark_icon(self, cell.mark) if cell.mark else None)
        item.setToolTip(cell.tooltip)
        item.setData(_GREYED_ROLE, cell.greyed)
        item.setData(_CHOICES_ROLE, list(cell.choices) or None)
        flags = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
        if cell.editable:
            flags |= QtCore.Qt.ItemFlag.ItemIsEditable
        item.setFlags(flags)
        font = item.font()
        font.setItalic(cell.pending)
        item.setFont(font)
        if cell.pending:
            item.setBackground(theme_color(self, 'edited_bg'))
            item.setForeground(theme_color(self, 'edited_fg'))
        elif cell.greyed:
            item.setData(QtCore.Qt.ItemDataRole.BackgroundRole, None)
            item.setForeground(theme_color(self, 'muted'))
        else:
            item.setData(QtCore.Qt.ItemDataRole.BackgroundRole, None)
            item.setData(QtCore.Qt.ItemDataRole.ForegroundRole, None)

    def _refresh_columns(self, grid: _Grid, sample, runs, supplies,
                         panel_text: Dict[str, str]) -> None:
        """Show or hide the columns that come and go: an optional field's while no run
        holds a value and the user has not shown it; the viscosity used while the library
        supplies the sample's viscosity and some run's displays otherwise than the
        panel's; a file-value column while some run's file states a value that displays
        otherwise than the sample's (`_file_values_differ`)."""
        table = grid.table
        for c, key in enumerate(grid.columns):
            if key == FILE_COLUMN:
                shown = True
            elif key == ETA_USED_COLUMN:
                view = sample.fields['viscosity_Pa_s']
                shown = (view.working_tag is not None
                         and view.working_tag.origin == 'library'
                         and any(table.item(r, c).text() != panel_text.get('viscosity_Pa_s')
                                 for r in range(len(grid.runs))))
            elif key.endswith(FILE_VALUE_SUFFIX):
                shown = self._file_values_differ(grid, sample,
                                                 key[:-len(FILE_VALUE_SUFFIX)])
            elif _spec(key).optional_column:
                holds = any(not _empty(runs[iid].fields[key].working)
                            for iid in grid.runs if key in runs[iid].fields)
                action = grid.actions.get(key)
                if action is not None:
                    action.setEnabled(not holds)
                    action.setChecked(holds or self._optional_shown.get((grid.kind, key),
                                                                        False))
                shown = holds or self._optional_shown.get((grid.kind, key), False)
            else:
                shown = True
            table.setColumnHidden(c, not shown)

    def _file_values_differ(self, grid: _Grid, sample, field: str) -> bool:
        """Whether a run of `grid` has a file that states a value of the sample property
        `field` that differs from the sample's. Where the solvent library supplies the
        field, a stated value differs when it lies outside the library's display
        uncertainty at the sample's condition, so a file that prints the library's number
        to fewer digits is not called different (the cell's tooltip names what the files
        state either way); where the library has no value there, any stated value differs.
        Otherwise the two are compared as shown."""
        view = sample.fields.get(field)
        if view is None:
            return False
        stated = [o for o in view.offers if o.item_id in grid.runs]
        if not stated:
            return False
        tag = view.working_tag
        if tag is not None and tag.origin == 'library':
            if view.working is None:
                return True
            found = self.controller.sample_library_value(sample.sample_id, field)
            if found is not None and found.sigma is not None:
                return any(isinstance(o.value, (int, float))
                           and abs(float(o.value) - float(view.working)) > found.sigma
                           for o in stated)
        own = self._display_text(field, view.working)
        return any(self._display_text(field, o.value) != own for o in stated)

    def _sync_current_row(self, grid: _Grid) -> None:
        """Put the grid's current row on the focused run (none when it is not in this
        grid) without touching the user's cell selection."""
        table = grid.table
        row = grid.runs.index(self.item_id) if self.item_id in grid.runs else -1
        current = table.currentIndex()
        if row < 0:
            index = QtCore.QModelIndex()
        else:
            index = table.model().index(row, max(current.column(), 0))
        if index != current:
            table.selectionModel().setCurrentIndex(
                index, QtCore.QItemSelectionModel.SelectionFlag.NoUpdate)

    def _refresh_legend(self) -> None:
        """Show each mark the current sample's cells carry, with its word."""
        marks = set()
        for row in self._panel_rows.values():
            if row.mark.property('mark'):
                marks.add(row.mark.property('mark'))
        for grid in self._grids.values():
            for r in range(grid.table.rowCount()):
                for c in range(grid.table.columnCount()):
                    if grid.table.isColumnHidden(c):
                        continue
                    mark = grid.table.item(r, c).data(_MARK_ROLE)
                    if mark:
                        marks.add(mark)
        for mark, (icon, word) in self._legend_items.items():
            on = mark in marks
            if on:
                icon.setPixmap(mark_icon(self, mark).pixmap(MARK_SIZE, MARK_SIZE))
            icon.setVisible(on)
            word.setVisible(on)

    # ------------------------------------------------------------- edits ---
    def _parse(self, key: str, text: str) -> Tuple[Any, bool]:
        """A typed entry as the stored value: a string field as typed, None for a blank,
        a number in the field's display unit converted to its canonical one; (None, False)
        for an entry that is not a number."""
        spec = _spec(key)
        text = (text or '').strip()
        if spec.editor in ('text', 'solvent'):
            return (text or None), True
        if text == '':
            return None, True
        try:
            entered = float(text)
        except ValueError:
            return None, False
        if spec.quantity:
            return U.to_canonical(spec.quantity, entered, self._unit(spec.quantity)), True
        return entered, True

    def _accepts(self, key: str, value: Any, sample_ids: Sequence[str]) -> bool:
        """The two entries refused early, each with a box saying why, rather than at Run:
        a zero dn/dc, which collapses the Kc/ΔR ordinate (the data model refuses it at
        construction whatever enters it), and a typed 90° blank the controller's one predicate
        refuses for a target sample (`Controller.validate_typed_blank`, the same
        computation that refuses at construction)."""
        if key == 'dn_dc_mL_per_g' and value == 0:
            QtWidgets.QMessageBox.warning(
                self, 'dn/dc cannot be zero',
                'A dn/dc of zero would make the optical constant K zero and collapse '
                'the whole Kc/ΔR ordinate, so no molecular weight could come from it.'
                '\n\nIf you do not have a value, leave the cell BLANK instead. Every '
                'analysis still runs; Rg and the form-factor sizes are exact, and '
                'only Mw and the absolute A₂ are flagged as being on an arbitrary '
                'optical scale.')
            return False
        if key == 'solvent_blank_intensity_90deg' and value is not None:
            for sid in sample_ids:
                problem = self.controller.validate_typed_blank(sid, value)
                if problem:
                    QtWidgets.QMessageBox.warning(
                        self, 'Solvent blank intensity cannot be used', problem)
                    return False
        return True

    def _write_panel(self, key: str, value: Any) -> None:
        """Write a panel value to every target sample (`_panel_targets`), then repaint."""
        targets = self._panel_targets(key)
        if not self._accepts(key, value, targets):
            self._refresh()
            return
        for sid in targets:
            self.controller.set_sample_property(sid, key, value)
        self._refresh()

    def _on_panel_edited(self, key: str) -> None:
        """A panel text box was submitted or left. Only an entry the user changed is
        written, so leaving a box untouched never retags a program-set value as typed."""
        row = self._panel_rows.get(key)
        if self._suppress or row is None or self.item_id is None:
            return
        editor = row.editor
        if not editor.isModified():
            return
        editor.setModified(False)
        value, ok = self._parse(key, editor.text())
        if not ok:
            self._refresh()               # not a number: the box reverts, nothing written
            return
        self._write_panel(key, value)

    def _on_panel_combo(self, key: str, index: int) -> None:
        """A panel dropdown (chain type) was picked by the user."""
        row = self._panel_rows.get(key)
        if self._suppress or row is None or self.item_id is None:
            return
        self._write_panel(key, row.editor.itemData(index))

    def _on_grid_item_changed(self, grid: _Grid, item: QtWidgets.QTableWidgetItem) -> None:
        """A grid cell was edited. A field's cell writes its run; typed into one cell of a
        selection of cells in its column, it writes each selected cell's run, a label then
        numbered in sidebar order. A dropdown cell writes its own run only."""
        if self._suppress or self.item_id is None:
            return
        row, column = item.row(), item.column()
        if not (0 <= row < len(grid.runs) and 0 <= column < len(grid.columns)):
            return
        key = grid.columns[column]
        if key not in grid_fields(grid.kind):
            return
        iid = grid.runs[row]
        choices = item.data(_CHOICES_ROLE)
        if choices:
            stored = [s for shown, s in choices if shown == item.text()]
            if not stored:
                self._refresh()
                return
            self.controller.set_param(iid, key, stored[0])
            self._refresh()
            return
        value, ok = self._parse(key, item.text())
        if not ok:
            self._refresh()               # not a number: the cell reverts, nothing written
            return
        editable = QtCore.Qt.ItemFlag.ItemIsEditable
        selected = [(it.row(), it.column()) for it in grid.table.selectedItems()
                    if it.column() == column and it.flags() & editable]
        targets = [iid]
        if (row, column) in selected and len(selected) > 1:
            targets = [grid.runs[r] for r, _c in sorted(selected)]
        if key == 'label' and len(targets) > 1 and value is not None:
            self._number_labels(targets, value)
        else:
            for target in targets:
                self.controller.set_param(target, key, value)
        self._refresh()

    def _number_labels(self, item_ids: Sequence[str], text: str) -> None:
        """A label typed into several runs' cells lands on each as that label plus a running
        number in sidebar order, zero-padded to the width of the count (`batch 02` before
        `batch 10`, so exported files sort in that order): `label` is what tells two runs
        apart, and one label on several runs would name them alike and collide their
        exported file names. An empty label is not numbered; it clears each."""
        order = sidebar_measurement_order(self.controller)
        ids = sorted(item_ids, key=lambda i: order.get(i, len(order)))
        width = len(str(len(ids)))
        for n, iid in enumerate(ids, start=1):
            self.controller.set_param(iid, 'label', f'{text} {n:0{width}d}')

    def _on_grid_selection(self, grid: _Grid) -> None:
        """A selection lying within one row of another run (a click, an arrow key) asks the
        shell to focus that run; a selection spanning rows never moves the focus, and
        neither does one a column header's click or drag makes (`_GridHeader.selecting`),
        which is a column's gesture even where the column is one run's cell."""
        if self._suppress or grid.table.horizontalHeader().selecting:
            return
        rows = {it.row() for it in grid.table.selectedItems()}
        if len(rows) != 1:
            return
        row = rows.pop()
        if 0 <= row < len(grid.runs) and grid.runs[row] != self.item_id:
            self.run_focus_requested.emit(grid.runs[row])

    def _on_header_clicked(self, grid: _Grid, logical: int) -> None:
        """A click on a header whose unit is picked opens the unit menu."""
        if not 0 <= logical < len(grid.columns):
            return
        quantity = self._column_quantity(grid.columns[logical])
        if quantity is None:
            return
        menu = QtWidgets.QMenu(self)
        menu.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.setToolTipsVisible(True)
        for unit in U.unit_options(quantity):
            action = menu.addAction(unit)
            action.setToolTip(_UNIT_TIP)
            action.setCheckable(True)
            action.setChecked(unit == self._unit(quantity))
            action.triggered.connect(
                lambda _on=False, q=quantity, u=unit: self._on_unit_chosen(q, u))
        header = grid.table.horizontalHeader()
        menu.popup(header.mapToGlobal(
            QtCore.QPoint(header.sectionViewportPosition(logical), header.height())))

    def _on_unit_combo(self, quantity: str, unit: str) -> None:
        if self._suppress:
            return
        self._on_unit_chosen(quantity, unit)

    def _on_unit_chosen(self, quantity: str, unit: str) -> None:
        """The user picked another display unit for `quantity`: every cell and header of it
        on the tab is shown in it (the stored canonical value is unchanged, so nothing is
        marked pending)."""
        self._units[quantity] = unit
        self._refresh()

    def _on_optional_toggled(self, kind: str, field: str, on: bool) -> None:
        if self._suppress:
            return
        self._optional_shown[(kind, field)] = on
        self._refresh()

    def _on_panel_offer_picked(self, key: str, item_id: str) -> None:
        """Adopt the value run `item_id`'s file stated for the sample field `key` into the
        focused sample's working tier (`Controller.adopt_offer`): pending until Update."""
        if self.item_id is None:
            return
        self.controller.adopt_offer(self._sample_id, item_id, key)
        self._refresh()

    def _on_count_rate_source_picked(self, source: str) -> None:
        """Adopt an offered mean count rate into the focused run's working tier. A
        deliberate user action, so it may replace a typed value; it reaches the sample
        only through Update."""
        if self.item_id is None:
            return
        if self.controller.apply_mean_count_rate_offer(self.item_id, source):
            self._refresh()

    # ---- the solvent ----
    def _show_solvent(self, name) -> None:
        """Display the stored solvent `name`: a name the library carries selects its row
        (matched caselessly, so a file's ``Water`` finds ``water``); anything else shows as
        Other… with the name in the text box, so a free-text solvent survives a refresh.
        ``_solvent_other_mode`` covers the moment between choosing Other… and typing."""
        row = self._panel_rows.get('solvent_name')
        if row is None:
            return
        combo, other = self._solvent_combo, row.other
        # Hiding a focused text box emits editingFinished, which would re-enter the commit
        # path; suppressed for the duration, restored rather than cleared.
        was = self._suppress
        self._suppress = True
        try:
            i = index_of_solvent(combo, name)
            free_text = isinstance(name, str) and name.strip() and i < 0
            if self._solvent_other_mode or free_text:
                combo.setCurrentIndex(combo.findData(OTHER_DATA))
                other.setText(name if free_text else '')
                other.show()
            else:
                combo.setCurrentIndex(i if i >= 0 else 0)
                other.clear()
                other.hide()
        finally:
            self._suppress = was

    def select_solvent(self, name) -> None:
        """Choose `name` as if the user had worked the solvent control: a library solvent
        through the dropdown, anything else through the Other… box, a blank clears it. The
        public entry for driving the control from outside the widget, so a script takes
        the same routing a click does."""
        if self.item_id is None or 'solvent_name' not in self._panel_rows:
            return
        i = index_of_solvent(self._solvent_combo, name)
        self._solvent_other_mode = False
        self._commit_solvent(self._solvent_combo.itemData(i) if i >= 0 else name)

    def _on_solvent_picked(self, index: int) -> None:
        """A row of the solvent dropdown was activated by the user (``activated`` fires on a
        user's pick only, never on a programmatic one)."""
        if self._suppress or self.item_id is None:
            return
        row = self._panel_rows['solvent_name']
        if self._solvent_combo.itemData(index) == OTHER_DATA:
            # Nothing to write yet: the name is what they are about to type, and leaving
            # the box empty keeps the stored solvent.
            self._solvent_other_mode = True
            row.other.clear()
            row.other.show()
            row.other.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
            return
        self._solvent_other_mode = False
        self._commit_solvent(self._solvent_combo.itemData(index))

    def _on_solvent_typed(self) -> None:
        """The Other… box was submitted or left. Empty, it clears the solvent only when it
        was showing a stored free-text name; after choosing Other… and typing nothing it
        changes nothing, since leaving the box fires this too."""
        if self._suppress or self.item_id is None:
            return
        other = self._panel_rows['solvent_name'].other
        if self._solvent_other_mode and not other.text().strip():
            self._solvent_other_mode = False
            self._refresh()
            return
        self._solvent_other_mode = False
        self._commit_solvent(other.text())

    def _commit_solvent(self, name) -> None:
        """Write the solvent name, verbatim, to every target sample; the solvent decides
        who supplies the index and the viscosity (`core.sample.library_supplies`)."""
        value = (name or '').strip() or None
        current = self.controller.sample_view(self._sample_id).fields['solvent_name'].working
        if current == value and len(self._panel_targets('solvent_name')) < 2:
            self._refresh()
            return
        self._write_panel('solvent_name', value)

    # ------------------------------------------------------- commit/discard ---
    def _on_update(self) -> None:
        self.update_edits()

    def update_edits(self) -> bool:
        """The Update button's path, also the Update of the shell's ask before a load, a
        move or a merge (`gui.widgets.settle_pending_edits`): ask the merge confirm, then
        commit. True when the edits were applied; False when a running analysis refused it
        or the confirm was cancelled, every edit then left pending."""
        # A background run reads COMMITTED values mid-flight: committing under it would
        # change the numbers it is computing from.
        if runner().is_busy:
            busy_notice(self.update_button)
            return False
        # An identity edit can merge samples and drop a stored hand-entered or picked
        # value or a differing sample property with them, or carry one over: asked first,
        # before anything commits; Cancel leaves every edit pending.
        if not confirm_sample_ask(self, self.controller, self.controller.commit_merge_ask()):
            return False
        self.controller.commit()
        self._refresh()
        self.committed.emit()          # the shell refreshes the sidebar after any merge
        return True

    def _on_discard(self) -> None:
        self.discard_edits()

    def discard_edits(self) -> bool:
        """Discard every pending edit (`Controller.discard`): runs, samples and the
        calibrations back to their committed values. It moves no measurement and merges
        nothing, so there is nothing to ask. The Discard button's path, also the Discard
        of the shell's ask before a load, a move or a merge; True when the edits were
        dropped, False when a running analysis refused it."""
        if runner().is_busy:
            busy_notice(self.discard_button)
            return False
        self.controller.discard()
        self._refresh()
        return True

    def _on_clear_all(self) -> None:
        self.clear_all_edits()

    def clear_all_edits(self) -> bool:
        """Blank the properties of every selected sample (`Controller.clear_sample`) after a
        confirm, defaulting to No, that names the samples and the fields. True when they
        were cleared."""
        if self.item_id is None:
            return False
        if runner().is_busy:
            busy_notice(self.clear_all_button)
            return False
        sids = self._selected_samples()
        names = ', '.join(self.controller.sample_view(s).display_name for s in sids)
        fields = ', '.join(_fl.field_label(f) for f in _sample.SAMPLE_PROPERTY_FIELDS)
        confirm = QtWidgets.QMessageBox.question(
            self, 'Clear all',
            f'Clear the properties of {names} ({fields})? Their identity and name, and '
            'every run\'s own values, are kept. Nothing is applied until you press Update, '
            'and Discard restores the previous values.',
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No)
        if confirm != QtWidgets.QMessageBox.StandardButton.Yes:
            return False
        for sid in sids:
            self.controller.clear_sample(sid)
        self._refresh()
        return True

    # ------------------------------------------------------------- notes ---
    def _refresh_pending(self) -> None:
        dirty = self.item_id is not None and self.controller.is_dirty()
        self.pending.setText(PENDING_UPDATE if dirty else '')
        self.discard_button.setEnabled(
            self.item_id is not None and self.controller.can_discard())
        # Every mutation path and focus change routes through here, so the passive notes
        # refresh from the same hook.
        self._refresh_library_note()
        self._refresh_file_value_note()
        self._refresh_plausibility()
        self._refresh_trace_divergence()
        self._refresh_count_rate_offers()

    def _library_box(self, key: str, name: Optional[str]) -> str:
        """The library's validity range for `key` and the solvent `name`, as a clause
        ('valid 400–800 nm, 15–60 °C'); '' where the library has none to state."""
        try:
            info = self.controller.solvent_property_info(name)
        except (ValueError, TypeError, AttributeError):
            return ''
        if key == 'solvent_refractive_index':
            return (f"valid {info['n_lambda_min_nm']:g}–{info['n_lambda_max_nm']:g} nm, "
                    f"{info['n_temp_min_C']:g}–{info['n_temp_max_C']:g} °C")
        if not info.get('has_viscosity'):
            return ''
        return f"valid {info['eta_temp_min_C']:g}–{info['eta_temp_max_C']:g} °C"

    @staticmethod
    def _library_refusal(key: str, reason: Optional[str]) -> str:
        """Why the library supplies no value of `key`, as a clause naming the field
        (`core.sample.library_value`'s reason)."""
        field = _fl.field_label(key).lower()
        if reason == 'no value':
            return f'the {field} has no library value at this condition'
        if reason == 'need a temperature':
            return f'the {field} needs a temperature'
        if reason == 'need both temperature and wavelength':
            return f'the {field} needs a temperature and a wavelength'
        return f'the {field} is not available'

    def _lib_tooltip(self, key: str, found: LibraryValue, solvent: Optional[str],
                     panel: bool = False) -> str:
        """The facts of a value the library supplies, after the mark's sentence that names
        the library's list: this property's validity range and the PER-CONDITION
        uncertainty the cell is rounded at, then what that ± is (`TOLERANCE_PM_HINT`);
        outside the range the extrapolation note, which names the range, in place of the
        range and the uncertainty at the range's nearest edge; or, where the library has no
        value, why. A run's cell is the value its fits
        compose, so with none they read none; the `panel`'s is the value at the sample's
        nominal temperature, while each run's fit composes the library's at the run's own
        temperature, so the panel never says the fits read none. The way to one's own
        values is the ? badge's and the library note's, so the composed tooltip stays within
        a tooltip's length. No citations; the sources are the Theory-and-Equations-Guide's."""
        if found.value is None:
            refusal = self._library_refusal(key, found.reason)
            refusal = f'{refusal[0].upper()}{refusal[1:]}'
            if panel:
                runs = ("each run's fit takes the library's at the run's own temperature, "
                        "or none without one.")
                if found.reason == 'need a temperature':
                    return f'The sample has no nominal temperature; {runs}'
                return f"At the sample's nominal temperature, {refusal[0].lower()}{refusal[1:]}; {runs}"
            return f'{refusal}, so the fits read none.'
        where = "at the range's nearest edge" if found.extrapolation else 'at this'
        if key == 'solvent_refractive_index':
            unc = f'±{found.sigma:.2g} {where}' + ('' if found.extrapolation else ' T/λ')
        else:
            # The library's σ is absolute; the tooltip shows it relative (σ / η).
            unc = (f'±{found.sigma / found.value * 100:.2g}% {where}'
                   + ('' if found.extrapolation else ' T'))
        first = found.extrapolation or self._library_box(key, solvent)
        first = f'{first[0].upper()}{first[1:]}' if first else ''
        return ' · '.join(t for t in (first, unc, TOLERANCE_PM_HINT) if t)

    def _shown_fields(self) -> set:
        """Every field the panel or a shown grid has a row or column for."""
        shown = set(self._panel_keys)
        for grid in self._grids.values():
            if grid.runs:
                shown.update(grid.columns)
        return shown

    def _refresh_library_note(self) -> None:
        """The note on who supplies the solvent index and viscosity, at the focused run's
        condition (`Controller.library_supply`), for the fields the tab shows: said only
        where actionable -- the library supplies the solvent but has no value here (why,
        and the way to one's own), it supplies a value extrapolated outside its validated
        range (the range, and the way to one's own), the solvent is on its estimated list,
        or the solvent is not in the library and a value is still missing."""
        if self.item_id is None:
            self.library_note.setText('')
            return
        supply = self.controller.library_supply(self.item_id)
        shown = [k for k in LIBRARY_FIELDS if k in self._shown_fields()]
        if supply.supplies:
            refused = [k for k in shown if supply.values[k].value is None]
            extrapolated = [k for k in shown if supply.values[k].value is not None
                            and supply.values[k].extrapolation]
            if refused:
                why = '; '.join(self._library_refusal(k, supply.values[k].reason)
                                for k in refused)
                self.library_note.setText(
                    f'For {supply.solvent} the solvent library supplies the index and the '
                    f"viscosity, but {why}, so this run's fits read none. {_OWN_VALUES_HINT}")
            elif extrapolated:
                what = '; '.join(f'the {_fl.field_label(k).lower()} is '
                                 f'{supply.values[k].extrapolation}' for k in extrapolated)
                self.library_note.setText(
                    f'For {supply.solvent} the solvent library supplies the index and the '
                    f'viscosity, but {what}. {_OWN_VALUES_HINT}')
            elif supply.library_tier == 'estimate':
                self.library_note.setText(
                    f'{supply.solvent} is among the solvent library\'s estimated '
                    f'properties: its index and viscosity come from weaker data. '
                    f'Utilities ▸ Solvent Explorer shows their uncertainty.')
            else:
                self.library_note.setText('')
            return
        missing = [_fl.field_label(k).lower() for k in shown
                   if supply.fields[k].working is None]
        if supply.solvent and missing:
            self.library_note.setText(
                f'{supply.solvent} is not in the solvent library, so its values are yours: '
                f'enter its {" and ".join(missing)}.')
            return
        self.library_note.setText('')

    def _refresh_file_value_note(self) -> None:
        """One sentence while any file-value column is shown."""
        shown = any(key.endswith(FILE_VALUE_SUFFIX) for grid in self._grids.values()
                    if grid.runs for key in self._visible_columns(grid))
        self.file_value_note.setText(
            'A “(file)” column shows what a run\'s file stated where it differs from the '
            'sample\'s value; no fit uses it.' if shown else '')

    def _refresh_plausibility(self) -> None:
        """A passive ⓘ note when the focused run's working temperature or solvent index is
        outside its physical plausibility band (a likely unit slip): non-blocking, the
        value is used as entered. The band is defined once
        (core.data_models.implausible_metadata_reasons), shared with the load warning."""
        run = run_view_or_none(self.controller, self.item_id)
        if run is None:
            set_flag(self.plausibility_note, '', problem=False)
            return
        temperature = run.fields['temperature_K'].working
        if temperature is None:
            temperature = self.controller.sample_view(
                self._sample_id).fields['temperature_K'].working
        reasons = implausible_metadata_reasons(
            temperature, run.fields['solvent_refractive_index'].working)
        msg = ('Check for a unit slip — ' + '; '.join(reasons)
               + '. Used exactly as entered.') if reasons else ''
        set_flag(self.plausibility_note, msg, problem=False)

    def _refresh_trace_divergence(self) -> None:
        """A passive ⓘ note when the focused run's working mean count rate disagrees with
        its linked count-rate trace's own mean, both in the display unit: a disclosure,
        never a refusal; the value is used as entered."""
        view = run_view_or_none(self.controller, self.item_id)
        if view is None or view.kind != 'dls':
            set_flag(self.trace_divergence_note, '', problem=False)
            return
        st = self.controller.mean_count_rate_status(self.item_id, use_working=True)
        if st['usable'] is False:
            # A value the fit never sees (a legacy 0.0, a typed 0): say what the fit does
            # with it rather than compare it against a trace as if it were used.
            set_flag(self.trace_divergence_note, st['note'], problem=True)
            return
        if not st['diverges']:
            set_flag(self.trace_divergence_note, '', problem=False)
            return
        unit = self._unit('intensity')
        shown = U.from_canonical('intensity', st['value'], unit)
        trace = U.from_canonical('intensity', st['trace_mean_cps'], unit)
        pct = st['rel_diff']
        pct_txt = f' ({pct * 100:+.0f} %)' if pct is not None else ''
        set_flag(self.trace_divergence_note,
                 f'Mean count rate differs from the linked trace: '
                 f'{_fmt_num(shown)} vs {_fmt_num(trace)} {unit}{pct_txt}. '
                 f'Used exactly as entered.',
                 problem=False)

    def _refresh_count_rate_offers(self) -> None:
        """The focused run's mean count rate source and what could fill it; hidden for a
        run that is not DLS, where the field does not exist. Writes nothing."""
        run = run_view_or_none(self.controller, self.item_id)
        if run is None or run.kind != 'dls':
            self.count_rate_picker.set_offers([])
            self._count_rate_row.hide()
            return
        self._count_rate_row.show()
        unit = self._unit('intensity')
        self.count_rate_picker.set_offers(
            list(run.count_rate_offers),
            value_format=lambda v: '{0} {1}'.format(
                _fmt_num(U.from_canonical('intensity', v, unit)), unit))
        view = run.fields[_sample.COUNT_RATE_FIELD]
        # A cleared value keeps its 'user' tag, so a source is named only beside a value.
        source = (view.working_tag.origin
                  if view.working_tag is not None and view.working is not None else None)
        self.count_rate_source_label.setText(
            'Mean count rate source: {0}'.format(COUNT_RATE_SOURCE_WORDS[source]) if source
            else 'Mean count rate: not set')

    def _set_enabled(self, on: bool) -> None:
        self.panel.setEnabled(on)
        for grid in self._grids.values():
            grid.table.setEnabled(on)
        self.update_button.setEnabled(on)
        self.clear_all_button.setEnabled(on)
        self.discard_button.setEnabled(on and self.controller.can_discard())
        self.count_rate_picker.setEnabled(on)

    def changeEvent(self, ev: QtCore.QEvent) -> None:           # noqa: N802 -- Qt override
        # A theme switch delivers PaletteChange: the marks, the pending tint and the muted
        # brush are re-resolved in the new theme's colours (a stylesheet colour would
        # freeze). `hasattr` guards a PaletteChange that arrives before the build finishes.
        if (ev.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, 'legend')
                and self.item_id is not None):
            self._refresh()
        super().changeEvent(ev)

    # ======================================================================
    # The tab's public reads and gestures: each drives the handler a user's gesture
    # drives, so a script works the tab as a user would.
    # ======================================================================
    def panel_field_keys(self) -> Tuple[str, ...]:
        """The sample panel's rows shown, in order."""
        return self._panel_keys

    def _visible_columns(self, grid: _Grid) -> Tuple[str, ...]:
        return tuple(key for c, key in enumerate(grid.columns)
                     if not grid.table.isColumnHidden(c))

    def grid_column_keys(self, kind: str) -> Tuple[str, ...]:
        """The `kind` grid's columns shown, in order: fields by their key, and the
        pseudo-columns `FILE_COLUMN`, `ETA_USED_COLUMN` and '<field>' + `FILE_VALUE_SUFFIX`;
        empty while the grid is hidden (the sample has no run of that kind)."""
        grid = self._grids[kind]
        return self._visible_columns(grid) if grid.runs else ()

    def grid_run_ids(self, kind: str) -> Tuple[str, ...]:
        """The `kind` grid's runs, one per row, in order."""
        return self._grids[kind].runs

    def focused_run_id(self) -> Optional[str]:
        """The run the tab is focused on, the one the grids mark with ▸."""
        return self.item_id

    def focus_marked_run_ids(self) -> Tuple[str, ...]:
        """Every run whose grid row carries the focus glyph."""
        out = []
        for grid in self._grids.values():
            for r, iid in enumerate(grid.runs):
                if grid.table.verticalHeaderItem(r).text() == _FOCUS_GLYPH:
                    out.append(iid)
        return tuple(out)

    def _grid_item(self, field: str, item_id: str) -> QtWidgets.QTableWidgetItem:
        for grid in self._grids.values():
            if item_id in grid.runs and field in grid.columns:
                return grid.table.item(grid.runs.index(item_id), grid.columns.index(field))
        raise KeyError((field, item_id))                 # no such cell on the tab

    def _grid_of(self, item_id: str) -> _Grid:
        for grid in self._grids.values():
            if item_id in grid.runs:
                return grid
        raise KeyError(item_id)                          # no such run on the tab

    def cell_state(self, field: str, item_id: Optional[str] = None) -> CellState:
        """What a cell shows: the panel's row for `field` when `item_id` is None, else run
        `item_id`'s cell in column `field` (a field, or a pseudo-column's key). KeyError
        for a cell the tab does not show."""
        if item_id is None:
            row = self._panel_rows[field]
            editor = row.editor
            if field == 'solvent_name':
                editor = self._solvent_combo
                text = (row.other.text() if not row.other.isHidden()
                        else editor.currentText())
                editable = editor.isEnabled()
            elif isinstance(editor, QtWidgets.QComboBox):
                text, editable = editor.currentText(), editor.isEnabled()
            else:
                text = editor.text()
                editable = editor.isEnabled() and not editor.isReadOnly()
            return CellState(text=text, mark=row.mark.property('mark') or None,
                             tooltip=row.mark.toolTip(),
                             pending=bool(editor.property('pending')),
                             editable=editable, greyed=bool(editor.property('greyed')))
        item = self._grid_item(field, item_id)
        return CellState(text=item.text(), mark=item.data(_MARK_ROLE) or None,
                         tooltip=item.toolTip(), pending=item.font().italic(),
                         editable=bool(item.flags() & QtCore.Qt.ItemFlag.ItemIsEditable),
                         greyed=bool(item.data(_GREYED_ROLE)))

    def cell_paint(self, field: str, item_id: Optional[str] = None) -> CellPaint:
        """How a cell is painted (`CellPaint`), read off the widget as `cell_state` reads
        its text: a panel row's from its editor's stylesheet, a grid cell's from its item's
        brushes and font. KeyError for a cell the tab does not show."""
        if item_id is None:
            row = self._panel_rows[field]
            target = self._solvent_combo if field == 'solvent_name' else row.editor
            sheet = target.styleSheet().replace(' ', '')
            bg = re.search(r'(?<![-\w])background:([^;]+);', sheet)
            fg = re.search(r'(?<![-\w])color:([^;]+);', sheet)
            return CellPaint(
                background=None if bg is None else QtGui.QColor(bg.group(1)).name(),
                foreground=None if fg is None else QtGui.QColor(fg.group(1)).name(),
                italic='font-style:italic' in sheet)
        item = self._grid_item(field, item_id)
        bg = item.data(QtCore.Qt.ItemDataRole.BackgroundRole)
        fg = item.data(QtCore.Qt.ItemDataRole.ForegroundRole)
        return CellPaint(
            background=None if bg is None else QtGui.QBrush(bg).color().name(),
            foreground=None if fg is None else QtGui.QBrush(fg).color().name(),
            italic=item.font().italic())

    def cell_choices(self, field: str, item_id: Optional[str] = None) -> Tuple[str, ...]:
        """The entries a dropdown cell offers, as shown; empty for a typed cell."""
        if item_id is None:
            row = self._panel_rows[field]
            combo = self._solvent_combo if field == 'solvent_name' else row.editor
            if not isinstance(combo, QtWidgets.QComboBox):
                return ()
            return tuple(combo.itemText(i) for i in range(combo.count()))
        choices = self._grid_item(field, item_id).data(_CHOICES_ROLE) or ()
        return tuple(shown for shown, _stored in choices)

    def column_header(self, kind: str, key: str) -> str:
        """The header text of the `kind` grid's column `key`."""
        grid = self._grids[kind]
        return grid.table.horizontalHeaderItem(grid.columns.index(key)).text()

    def column_tooltip(self, kind: str, key: str) -> str:
        grid = self._grids[kind]
        return grid.table.horizontalHeaderItem(grid.columns.index(key)).toolTip()

    def panel_label(self, field: str) -> str:
        """The panel row's label for `field`."""
        return self._panel_rows[field].label.text()

    def panel_unit(self, field: str) -> str:
        """The unit the panel shows beside `field`: the picked one, or the fixed one."""
        unit = self._panel_rows[field].unit
        return unit.currentText() if isinstance(unit, QtWidgets.QComboBox) else unit.text()

    def display_unit(self, quantity: str) -> str:
        return self._unit(quantity)

    def selected_cells(self, kind: str) -> Tuple[Tuple[str, str], ...]:
        """The `kind` grid's selected cells, as (run, column key), in row-major order."""
        grid = self._grids[kind]
        return tuple((grid.runs[it.row()], grid.columns[it.column()])
                     for it in sorted(grid.table.selectedItems(),
                                      key=lambda it: (it.row(), it.column())))

    def optional_columns(self, kind: str) -> Dict[str, Tuple[bool, bool]]:
        """The `kind` grid's Columns ▾ entries: field -> (checked, enabled)."""
        return {key: (action.isChecked(), action.isEnabled())
                for key, action in self._grids[kind].actions.items()}

    def panel_offer_sources(self, field: str) -> Tuple[str, ...]:
        """The runs whose offers the panel row's From… lists; empty while it is hidden."""
        picker = self._panel_rows[field].picker
        return () if picker.isHidden() else picker.offered_sources()

    def count_rate_sources(self) -> Tuple[str, ...]:
        """The sources the count-rate row's From… lists; empty while the row is hidden."""
        if self._count_rate_row.isHidden():
            return ()
        return self.count_rate_picker.offered_sources()

    def count_rate_source_text(self) -> str:
        return self.count_rate_source_label.text()

    def header_text(self) -> str:
        return self.header.text()

    def header_tooltip(self) -> str:
        return self.header.toolTip()

    def selection_text(self) -> str:
        return self.selection_line.text()

    def note_texts(self) -> Dict[str, str]:
        """Each note's text: 'library', 'file_value', 'plausibility', 'trace_divergence'."""
        return {'library': self.library_note.text(),
                'file_value': self.file_value_note.text(),
                'plausibility': self.plausibility_note.text(),
                'trace_divergence': self.trace_divergence_note.text()}

    def legend_marks(self) -> Tuple[str, ...]:
        """The marks the legend shows, in its order; empty while it is hidden."""
        if self.legend.isHidden():
            return ()
        return tuple(m for m, (icon, _w) in self._legend_items.items() if not icon.isHidden())

    def pending_text(self) -> str:
        return self.pending.text()

    def discard_enabled(self) -> bool:
        return self.discard_button.isEnabled()

    # ---- gestures ----
    def edit_panel(self, field: str, text: str) -> None:
        """Type `text` into the panel row of `field` and finish the entry, or pick the
        dropdown entry shown as `text`. The solvent: while its Other… box is shown, `text`
        is typed into the box, as a user would; otherwise a name on the list is picked and
        any other name goes through Other…. ValueError for a dropdown entry that does not
        exist."""
        row = self._panel_rows[field]
        if field == 'solvent_name' and not row.other.isHidden():
            row.other.setText(text)
            row.other.setModified(True)
            row.other.editingFinished.emit()
            return
        if field == 'solvent_name':
            combo = self._solvent_combo
            index = combo.findText(text) if text else 0
            if index < 0:
                index = combo.findData(OTHER_DATA)
                combo.setCurrentIndex(index)
                combo.activated.emit(index)
                row.other.setText(text)
                row.other.setModified(True)
                row.other.editingFinished.emit()
                return
            combo.setCurrentIndex(index)
            combo.activated.emit(index)
            return
        editor = row.editor
        if isinstance(editor, QtWidgets.QComboBox):
            index = editor.findText(text)
            if index < 0:
                raise ValueError(f'{field!r} offers no entry {text!r}.')
            editor.setCurrentIndex(index)
            editor.activated.emit(index)
            return
        if editor.isReadOnly() or not editor.isEnabled():
            raise ValueError(f'The {field!r} row is not editable.')
        editor.setText(text)
        editor.setModified(True)
        editor.editingFinished.emit()

    def _select_only(self, grid: _Grid, items: Sequence[QtWidgets.QTableWidgetItem]) -> None:
        """Select exactly `items` in one step, the first current, as a click on one cell or
        a drag across several makes the selection the grid ends with."""
        table = grid.table
        selection = QtCore.QItemSelection()
        for item in items:
            index = table.indexFromItem(item)
            selection.select(index, index)
        table.selectionModel().select(
            selection, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect)
        table.selectionModel().setCurrentIndex(
            table.indexFromItem(items[0]), QtCore.QItemSelectionModel.SelectionFlag.NoUpdate)

    def _type_into(self, item: QtWidgets.QTableWidgetItem, text: str) -> None:
        if not item.flags() & QtCore.Qt.ItemFlag.ItemIsEditable:
            raise ValueError('That cell is not editable.')
        choices = item.data(_CHOICES_ROLE)
        if choices and text not in [shown for shown, _s in choices]:
            raise ValueError(f'The cell offers no entry {text!r}.')
        if item.text() == text and not choices:
            # Typed text the cell already shows: the delegate's `typed_unchanged` path.
            grid = next(g for g in self._grids.values() if g.table is item.tableWidget())
            self._on_grid_item_changed(grid, item)
            return
        item.setText(text)

    def edit_cell(self, item_id: str, field: str, text: str) -> None:
        """Click run `item_id`'s cell in column `field` and type `text` into it (a dropdown
        cell: pick the entry shown as `text`)."""
        grid = self._grid_of(item_id)
        self._select_only(grid, [self._grid_item(field, item_id)])
        self._type_into(self._grid_item(field, item_id), text)

    def edit_column(self, field: str, item_ids: Sequence[str], text: str) -> None:
        """Select the cells of column `field` in the runs `item_ids` (one grid) and type
        `text` into the first of them."""
        self.select_cells([(i, field) for i in item_ids])
        self.type_into(item_ids[0], field, text)

    def select_cells(self, cells: Sequence[Tuple[str, str]]) -> None:
        """Select exactly `cells`, each (run, column key), in one grid, the first current,
        as a drag or ctrl-clicks leave them."""
        grids = {self._grid_of(iid).kind for iid, _key in cells}
        if len(grids) != 1:
            raise ValueError('A selection of cells lies in one grid.')
        self._select_only(self._grids[grids.pop()],
                          [self._grid_item(key, iid) for iid, key in cells])

    def type_into(self, item_id: str, field: str, text: str) -> None:
        """Type `text` into run `item_id`'s cell in column `field`, keeping the grid's
        selection, as typing into a cell of a selection does (a dropdown cell: pick the
        entry shown as `text`)."""
        self._type_into(self._grid_item(field, item_id), text)

    def adopt_panel_offer(self, field: str, item_id: str) -> None:
        """Pick run `item_id`'s offer in the panel row's From…. ValueError when the picker
        does not list it."""
        picker = self._panel_rows[field].picker
        if picker.isHidden() or item_id not in picker.offered_sources():
            raise ValueError("The row's From… lists no offer of that run.", field, item_id)
        picker.picked.emit(item_id)

    def adopt_count_rate(self, source: str) -> None:
        """Pick `source` in the count-rate row's From…, for the focused run. ValueError
        when the row does not list it."""
        if source not in self.count_rate_sources():
            raise ValueError(f'The count-rate From… lists no {source!r}.')
        self.count_rate_picker.picked.emit(source)

    def select_run_row(self, item_id: str) -> None:
        """Click run `item_id`'s row header, selecting its row."""
        grid = self._grid_of(item_id)
        grid.table.selectRow(grid.runs.index(item_id))

    def set_display_unit(self, quantity: str, unit: str) -> None:
        """Pick `unit` for `quantity` from a header's unit menu."""
        if unit not in U.unit_options(quantity):
            raise ValueError(f'{quantity!r} has no unit {unit!r}.')
        self._on_unit_chosen(quantity, unit)

    def show_optional_column(self, kind: str, field: str, shown: bool = True) -> None:
        """Tick or untick `field` in the `kind` grid's Columns ▾ menu (a no-op on an entry
        the menu holds disabled, a column holding a value)."""
        action = self._grids[kind].actions[field]
        if action.isEnabled():
            action.setChecked(shown)

    def press_update(self) -> bool:
        """Press Update; False when it is disabled, a running analysis refused it or the
        confirm was cancelled."""
        return self.update_button.isEnabled() and self.update_edits()

    def press_discard(self) -> bool:
        return self.discard_button.isEnabled() and self.discard_edits()

    def press_clear_all(self) -> bool:
        return self.clear_all_button.isEnabled() and self.clear_all_edits()
