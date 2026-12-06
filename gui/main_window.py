"""
gui/main_window.py
==================

The application shell. It owns the single `Controller`, a left-hand sidebar that
navigates the loaded measurements (auto-grouped into samples), and a `QTabWidget`
with the six agreed modules:

    Data | DLS | SLS | Cross-Sample | Utilities | Settings

Design (settled with the user)
------------------------------
* Sidebar = the live workspace: samples (a load groups by the identity its files state,
  and joins an earlier load's sample only on a full one: polymer, solvent, temperature and
  wavelength) with their measurements beneath. Loading and selection are global;
  picking a measurement points every module at it.
* The modules have different SCOPES, and the sidebar adapts:
    - sample-scoped (Data, DLS, SLS, Utilities): sidebar is the navigator;
    - aggregate (Cross-Sample): sidebar will become an include/exclude list;
    - global (Settings): sidebar is irrelevant and is disabled.
* Data owns parameter editing + commit; the analysis modules read committed
  parameters and never edit them. Committing can change a sample's identity and
  merge samples, so the Data module signals the shell to refresh the sidebar.

All six modules are built and wired here. The navigation and the
load -> confirm -> analyze loop run end to end through the controller.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from app.version import __version__
from app.controller import Controller
from app.loading import load_dls_files, load_sls_files
from core.naming import (UNCONFIRMED_SAMPLE, is_replicate_average,
                         measurement_display_name, measurement_hover_card,
                         sample_display_name)
from core.workspace import (RESULT_QUANTITY_TITLES, SessionRefused, replicate_rh_key,
                            replicate_source_set)
# The generic DLS fallback (`_try_generic_dls`) parses here, behind its units prompt;
# the instrument parsers and the load itself are `app/loading.py`'s.
from parsers.base_parser import MalformedDataError, ParseError
from parsers.generic_dls import GenericDLSParser

_DELAY_UNITS = ['s', 'ms', 'us', 'ns']
_DATA_FORMS = [('g2(τ) − 1', 'g2m1'), ('g2(τ)', 'g2'), ('g1(τ)', 'g1')]

from gui.data_module import DataModule
from gui.dls.module import DLSModule
from gui.dls.averaging import ask_average_method, show_average_summary
from gui.sls.module import SLSModule
from gui.cross_module import CrossSampleModule
from gui.utilities_module import UtilitiesModule
from gui.settings_module import SettingsModule
from gui.export_helper import (
    EXPORT_STATUS_MS, export_to_csv, open_start_dir, remember_open_dir,
    trace_suggested_name)
from gui.help import install_tooltip_gate, set_tooltips_enabled, section_header
from gui.theme import ThemedLabel, color as theme_color, retheme, is_dark
from gui.widgets import (roomy_tabs, EmptyState, show_parse_notes, committed_run_value,
                         confirm_sample_ask, confirm_replacing_picks, question_with_details,
                         settle_pending_edits)
from gui.worker import RunSlot, finished_notice, runner, run_when_idle
from plotting.plots import (
    set_palette, set_plot_units, set_onscreen_plot_theme, apply_figure_theme)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg


class _WheelGuard(QtCore.QObject):
    """Application event filter: wheel events on QComboBox / QTabBar are
    suppressed so the scroll wheel only scrolls, never cycles options or tabs."""

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.Wheel:
            if isinstance(obj, (QtWidgets.QComboBox, QtWidgets.QTabBar)):
                event.ignore()
                return True
        return False


# Object name of the scroll area each module tab rides in (`MainWindow._scrollable`).
MODULE_SCROLL = 'module_scroll'

# What a load does with the samples, on both load buttons, as the grouping gestures below
# say theirs (`Controller.add_loaded`).
_LOAD_TIP = ('The files picked together are one load, grouped by what they state. A later '
             'load joins an earlier sample only when its files state the solute, solvent, '
             'temperature and wavelength (Manual §7.1).')
# What each of the sidebar's grouping gestures does, as its menu tooltip.
_MOVE_TO_NEW_TIP = (
    'From one sample, the new one copies its identity, solvent viscosity and chain type, '
    "a deliberate split. The moved runs take the new sample's properties (Manual §7.1).")
_MOVE_TO_EXISTING_TIP = (
    "The moved runs take the picked sample's identity and properties and keep none of "
    "their old sample's (Manual §7.1).")
_MERGE_INTO_TIP = (
    "Where the two samples differ, the target's properties win, and typed results outrank "
    "picked or computed ones (Manual §7.1.2).")
# A move or merge whose sample the Update in that ask merged away has nothing left to act on.
_GESTURE_OVERTAKEN = ('Update merged a sample this needed into another, so nothing more was '
                      'done; choose again from the sidebar.')


class _MinimumHolder(QtWidgets.QWidget):
    """Holds one module inside its tab's scroll area with NO layout of its own, so the
    scroll area sizes the module from its minimum rather than its preferred height
    (`MainWindow._scrollable` says why). Qt's scroll area asks the content's LAYOUT
    whether it has height-for-width, so a layout here would pass the module's on.

    The module fills the holder on every resize, and the holder reports the module's
    own minimum and preferred sizes. A module whose size hint changes posts a layout
    request to this holder, and `event` passes it on as the holder's own geometry
    change."""

    def __init__(self, module: QtWidgets.QWidget) -> None:
        super().__init__()
        self._module = module
        module.setParent(self)

    def minimumSizeHint(self) -> QtCore.QSize:   # noqa: N802 -- Qt override
        return self._module.minimumSizeHint().expandedTo(self._module.minimumSize())

    def sizeHint(self) -> QtCore.QSize:          # noqa: N802 -- Qt override
        return self._module.sizeHint()

    def resizeEvent(self, event) -> None:        # noqa: N802 -- Qt override
        self._module.setGeometry(self.rect())
        super().resizeEvent(event)

    def event(self, event) -> bool:
        # A module whose minimum moves after build (a group shown on a sample switch)
        # posts its layout request here. With no layout to take it, pass it on as this
        # holder's own geometry change, which the scroll area does take.
        if event.type() == QtCore.QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().event(event)


class MainWindow(QtWidgets.QMainWindow):
    """The shell: sidebar navigator + module tabs over one shared controller."""

    def __init__(self) -> None:
        super().__init__()
        self._wheel_guard = _WheelGuard(self)
        QtWidgets.QApplication.instance().installEventFilter(self._wheel_guard)
        self.setWindowTitle(f'DLS Buddy {__version__}')
        self.resize(1280, 760)

        self.controller = Controller()
        self.current_item: Optional[str] = None
        # The single ACTIVE SAMPLE: sample_of(current_item), the sample every
        # sample-scoped tab follows. Driveable from the tree or any tab's dropdown.
        self.active_sample_id: Optional[str] = None
        self._syncing_sample = False        # re-entrancy guard for _focus_sample
        # item_id -> its measurement leaf in the tree, kept so the selection mirror can
        # repaint rows without a full rebuild (rebuilt each _refresh_sidebar).
        self._leaf_items: Dict[str, QtWidgets.QTreeWidgetItem] = {}
        # A session file this build refused to read (see _maybe_reopen_session). The PATH
        # is the durable no-overwrite guard for the whole run; the flag only tracks whether
        # the one-per-launch notice still owes the user.
        self._refused_session_path: Optional[str] = None
        self._refused_session_reason = ''
        # What a session an earlier build saved held (`SessionRefused.report`), shown
        # with the notice for the user to rebuild it from; '' for any other refusal.
        self._refused_session_report = ''
        self._refused_session_notice_pending = False

        self._build_ui()
        self._apply_ui_density()
        self._maybe_reopen_session()     # restore the last session if the user opted in
        self._refresh_sidebar()
        if self.current_item is not None:
            self._set_current(self.current_item)
            self.cross_module.refresh()
        self._on_tab_changed(self.tabs.currentIndex())
        # If any saved setting was invalid and reverted to its default on load, tell the
        # user once -- so a hand-edit that didn't take is visible, not silently ignored.
        # Deferred one event-loop tick so the dialog is parented to the shown window.
        if self.controller.settings_load_problems:
            QtCore.QTimer.singleShot(0, self._report_settings_problems)
        # Same deferral, same reason: a refused session must be reported, not swallowed.
        if self._refused_session_notice_pending:
            QtCore.QTimer.singleShot(0, self._report_refused_session)

    def _report_settings_problems(self) -> None:
        """Surface the invalid-settings reversions collected at load. Mirrors the
        load-notes pattern in `_finish_load`: a non-blocking notice that names each field, its
        rejected value, and the default now in effect."""
        problems = self.controller.settings_load_problems
        if not problems:
            return
        QtWidgets.QMessageBox.warning(
            self, 'Some settings were reset',
            'Some saved settings were invalid and reverted to defaults. Set them again '
            'in the Settings tab if needed.\n\n  ' + '\n  '.join(problems))
        self.controller.settings_load_problems = []   # shown once per launch

    # ------------------------------------------------------------------ UI ---
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QHBoxLayout(central)

        # ---- sidebar (in a draggable splitter so its width is user-adjustable) --
        side_widget = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(side_widget)
        side.setContentsMargins(0, 0, 0, 0)

        self.load_button = QtWidgets.QPushButton('Load DLS correlogram…')
        self.load_button.setToolTip(_LOAD_TIP)
        self.load_button.clicked.connect(self._on_load_dls)
        side.addWidget(self.load_button)

        self.load_sls_button = QtWidgets.QPushButton('Load SLS intensities…')
        self.load_sls_button.setToolTip(_LOAD_TIP)
        self.load_sls_button.clicked.connect(self._on_load_sls)
        side.addWidget(self.load_sls_button)

        self.load_trace_button = QtWidgets.QPushButton('Load count-rate trace…')
        # A trace joins no sample, so no pending edit stops it; its accepted formats are
        # the nuance this tooltip carries.
        self.load_trace_button.setToolTip(
            'Count-rate (intensity vs time) traces: an ALV .ASC, a Brookhaven '
            'count-rate CSV, or a plain two-column text file (Manual §7.3).')
        self.load_trace_button.clicked.connect(self._on_load_trace)
        side.addWidget(self.load_trace_button)

        side.addWidget(section_header(
            'Workspace', 'Your loaded data, grouped into samples:',
            bullets=[
                'Click a run to load it into the tabs.',
                'Click a <b>heading</b> (sample, DLS or SLS) to select everything '
                'under it.',
                '<b>Ctrl</b>-click runs of several samples to edit their '
                'Data-tab sample panels together.',
                '<b>Right-click</b> a selection or a heading for its actions.',
                'Load a sample\'s files <b>together</b>: a later load joins it '
                'only on a full identity.',
                'A <b>count-rate trace</b> sits under its run, or in '
                '<b>Traces</b> at the bottom. <b>Right-click</b> it for its actions.',
                'More: Manual §7.1.',
            ]))
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumWidth(140)
        # Don't truncate long sample/measurement names: let the column grow to its
        # content and show a horizontal scrollbar when it exceeds the panel width
        # (the splitter also lets the user widen the panel). Full text on the tooltip.
        self.tree.setTextElideMode(QtCore.Qt.TextElideMode.ElideNone)
        self.tree.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        # Extended selection lets the user Ctrl/Shift-pick several measurements to
        # remove at once; the active measurement for the tabs follows the current
        # (focused) item.
        self.tree.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        self.tree.itemClicked.connect(self._on_tree_clicked)
        self.tree.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_tree_context_menu)
        del_shortcut = QtGui.QShortcut(
            QtGui.QKeySequence(QtCore.Qt.Key.Key_Delete), self.tree)
        del_shortcut.activated.connect(self._on_delete_key)
        side.addWidget(self.tree, 1)

        self.sidebar_note = ThemedLabel('', role='hint', size=11)
        self.sidebar_note.setWordWrap(True)
        side.addWidget(self.sidebar_note)

        # ---- module tabs ---------------------------------------------------
        self.tabs = roomy_tabs(QtWidgets.QTabWidget())   # roomier tabs so labels don't clip

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.splitter.addWidget(side_widget)
        self.splitter.addWidget(self.tabs)
        self.splitter.setStretchFactor(0, 0)   # sidebar keeps its width
        self.splitter.setStretchFactor(1, 1)   # tabs take the extra space
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setSizes([260, 900])
        outer.addWidget(self.splitter)

        self.data_module = DataModule(self.controller)
        self.dls_module = DLSModule(self.controller)
        self.sls_module = SLSModule(self.controller)
        self.data_module.committed.connect(self._on_committed)
        self.data_module.run_focus_requested.connect(self._on_run_focus_requested)
        self.sls_module.committed.connect(self._on_committed)

        self.cross_module = CrossSampleModule(self.controller)
        self.utilities_module = UtilitiesModule(self.controller)
        self.utilities_module.workspaceChanged.connect(self._on_workspace_changed)
        self.settings_module = SettingsModule(self.controller)
        self.settings_module.applied.connect(self._on_settings_applied)
        # Sidebar selection mirror: repaint the tree's "selected in the active tab" marks
        # whenever a sample-scoped analysis tab's own selection changes.
        self.dls_module.selectionChanged.connect(self._on_selection_changed)
        self.sls_module.selectionChanged.connect(self._on_selection_changed)
        self.utilities_module.selectionChanged.connect(self._on_selection_changed)
        # Cross-Sample selects in-tab (its own Sample combo, not the tree), but it
        # read-only MIRRORS the focused sample onto the tree so the two stay coherent.
        self.cross_module.selectionChanged.connect(self._on_selection_changed)
        # Unified active sample: a user pick in ANY tab's sample dropdown
        # sets the single active sample, which the shell fans out to every tab + the
        # sidebar. One source of truth, driveable from the tree or any combo.
        self.sls_module.sampleFocusRequested.connect(self._focus_sample)
        # Deriving static points creates measurements, so the sidebar and the
        # Data table rebuild exactly as they do after the synthetic generator.
        self.sls_module.workspaceChanged.connect(self._on_workspace_changed)
        # Mode-Resolved's "Open in Mode Map": focus the sample, switch to the
        # DLS tab, and bring its Mode Map sub-tab forward -- navigation to the
        # one surface that OWNS mode definition, never a duplicated view.
        self.sls_module.modeMapFocusRequested.connect(self._focus_mode_map)
        self.utilities_module.sampleFocusRequested.connect(self._focus_sample)
        self.cross_module.sampleFocusRequested.connect(self._focus_sample)

        # Each tab is wrapped in a resizable scroll area: when the window is shrunk
        # below a module's natural height the content scrolls instead of pinning a
        # tall minimum on the whole window (so it can be resized down freely).
        self._tab_modules = [
            self.data_module, self.dls_module, self.sls_module,
            self.cross_module, self.utilities_module, self.settings_module]
        titles = ['Data', 'DLS', 'SLS', 'Cross-Sample', 'Utilities', 'Settings']
        # Map each tab's scroll-area wrapper back to its module, so the active
        # module is resolved by WIDGET, not tab index — tabs are user-reorderable
        # so index order is no longer fixed.
        self._module_by_wrapper: Dict[QtWidgets.QWidget, QtWidgets.QWidget] = {}
        # The data-scoped tabs show a shared empty-state CTA over their content when the
        # workspace has no measurements: an empty tab is onboarding. Utilities
        # (its Synthetic Generator + Traces MAKE data from nothing) and Settings (global)
        # are excluded — they stay usable with an empty workspace.
        self._empty_tab_modules = {
            self.data_module, self.dls_module, self.sls_module, self.cross_module}
        # QStackedWidgets whose page 0 is the empty-state CTA and page 1 the module content,
        # flipped by _refresh_empty_state on every workspace change.
        self._empty_stacks: list[QtWidgets.QStackedWidget] = []
        for module, title in zip(self._tab_modules, titles, strict=True):
            wrapper = self._wrap_tab(module)
            self._module_by_wrapper[wrapper] = module
            self.tabs.addTab(wrapper, title)
        self.tabs.setMovable(True)               # drag to reorder main tabs
        self.tabs.currentChanged.connect(self._on_tab_changed)
        # The (theme, plot_match_theme) pair `_apply_theme` last applied; None before.
        self._applied_theme: Optional[tuple] = None
        self._apply_theme(self.controller.settings.theme)   # honor saved theme
        set_palette(self.controller.settings.plot_palette)  # and saved plot palette
        set_plot_units(self.controller.settings.plot_units)  # and saved plot units
        app = QtWidgets.QApplication.instance()
        if app is not None:
            install_tooltip_gate(app)                       # global tooltip on/off
        set_tooltips_enabled(self.controller.settings.show_tooltips)

        self.statusBar().showMessage('Load data to begin.')
        # Global busy affordance: while a background analysis runs, show a busy
        # cursor (BusyCursor, not WaitCursor — the window stays interactive) and
        # a status-bar message. One analysis in flight app-wide.
        runner().busy_changed.connect(self._on_busy_changed)
        self._average_slot = RunSlot()       # a busy replicate average is refused

    @QtCore.Slot(bool, str)
    def _on_busy_changed(self, busy: bool, description: str) -> None:
        app = QtWidgets.QApplication.instance()
        if busy:
            app.setOverrideCursor(QtCore.Qt.CursorShape.BusyCursor)
            self.statusBar().showMessage(
                f'Running {description} in the background — the window stays '
                'usable; results appear when it finishes.')
        else:
            app.restoreOverrideCursor()
            finished_notice(self, description)

    def _busy_guard(self) -> bool:
        """True (with a status notice) when an analysis is in flight. Workspace-
        mutating actions call this first and back off, because the worker reads
        committed parameters, settings, and workspace rows mid-computation."""
        if runner().is_busy:
            self.statusBar().showMessage(
                'Busy — wait for the running analysis to finish.', 3000)
            return True
        return False

    def _show_module(self, module: QtWidgets.QWidget) -> None:
        """Make the tab holding `module` current (by widget, since tabs reorder)."""
        for wrapper, mod in self._module_by_wrapper.items():
            if mod is module:
                self.tabs.setCurrentWidget(wrapper)
                return

    @staticmethod
    def _scrollable(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
        """Wrap a module in a frameless, resizable scroll area so the window can be
        shrunk below the module's natural height (content scrolls).

        The module rides in a `_MinimumHolder`, so the page scrolls only below the
        module's MINIMUM height. A resizable scroll area whose content has
        height-for-width (any word-wrapped label) holds that content at its PREFERRED
        height instead, and a tab page counts every sub-tab, shown or not, so one tall
        sub-tab would make every sibling scroll.
        """
        sa = QtWidgets.QScrollArea()
        sa.setObjectName(MODULE_SCROLL)
        sa.setWidgetResizable(True)            # child fills the viewport when it fits
        sa.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        sa.setWidget(_MinimumHolder(widget))
        return sa

    def _wrap_tab(self, module: QtWidgets.QWidget) -> QtWidgets.QWidget:
        """Build the tab's top-level widget. For a data-scoped module (see
        `_empty_tab_modules`) this is a `QStackedWidget` whose page 0 is a shared
        empty-state CTA and page 1 the scroll-wrapped module, flipped by
        `_refresh_empty_state`. Other modules get the plain scroll wrapper."""
        content = self._scrollable(module)
        if module not in self._empty_tab_modules:
            return content
        stack = QtWidgets.QStackedWidget()
        stack.addWidget(EmptyState())          # page 0: onboarding CTA
        stack.addWidget(content)               # page 1: the module content
        self._empty_stacks.append(stack)
        return stack

    def _refresh_empty_state(self) -> None:
        """Show the empty-state CTA (page 0) on the data tabs when the workspace has no
        measurements, else the module content (page 1). Called from `_refresh_sidebar`
        (the single chokepoint hit by every workspace mutation)."""
        has_data = bool(self.controller.workspace.measurements)
        for stack in self._empty_stacks:
            stack.setCurrentIndex(1 if has_data else 0)

    # ------------------------------------------------------------- loading ---
    # The load itself is `app/loading.py`'s; the slots here keep the file dialog, the busy
    # guard and the dialogs, and `_try_generic_dls` is the loader's generic DLS fallback
    # callback, since its units prompt is a dialog.

    def _try_generic_dls(self, path: str):
        """Generic two-column DLS fallback. Returns the previews (arrays converted),
        [] if the file is not a plain numeric table, or None when there is nothing to
        load and the user has already been dealt with inline -- they cancelled the
        prompt, or the unit / data-form they entered was rejected.

        A MalformedDataError PROPAGATES to the caller (`app/loading.load_dls_files`),
        which batches it with the instrument routes into one end-of-load dialog. The
        reverted round added that caller-side handler WITHOUT narrowing the catches
        here, so it was dead code
        (both reviewers found it independently): MalformedDataError is a ParseError, and
        `except ParseError` below would have swallowed it first.
        """
        try:
            previews = GenericDLSParser().parse(path)
        except (ParseError, FileNotFoundError):
            # Measured: GenericDLSParser.parse() builds its preview from _raw_ fields only,
            # so __post_init__'s require_finite_data never sees a column and no
            # MalformedDataError is reachable here. Narrowing this arm would add an
            # unreachable branch, so it is not narrowed.
            return []
        if not previews:
            return []
        form = self._ask_generic_dls_form()
        if form is None:
            return None                      # canceled
        unit, data_form, baseline_B, beta = form
        for p in previews:
            p.delay_time_unit, p.data_form = unit, data_form
            p.baseline_B, p.beta = baseline_B, beta
            try:
                p.apply_data_conversion()
            except MalformedDataError:
                raise                        # MUST precede the ParseError arm below
            except ParseError as exc:
                # What still reaches here is a verdict on what the user CHOSE in the box
                # rather than on the file alone: a data form with no unit set, a g2 with no
                # usable baseline_B, a g1 with no beta, and a g1 whose COLUMN cannot be a
                # normalized g1 (the peak band). That last one does read the data column,
                # but it compares the column against the DECLARED form, so it is a
                # complaint about the same choice as the other three.

                # _ask_generic_dls_form deliberately passes None for BOTH `baseline_B` and
                # `beta_v` when the user types a non-number, so DELETING this arm would turn
                # a typo in a dialog field into an uncaught exception out of a Qt slot, i.e.
                # a crash. All of these are about the box the user is standing in front of,
                # so they stay an inline message.
                QtWidgets.QMessageBox.warning(self, 'Could not read generic file', str(exc))
                return None
        return previews

    def _ask_generic_dls_form(self):
        """Prompt for a generic DLS file's delay-time unit and data form (and beta /
        baseline if needed). Returns (unit, data_form, baseline_B, beta) or None."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle('Generic DLS file')
        form = QtWidgets.QFormLayout(dlg)
        info = QtWidgets.QLabel(
            'Reading this file as a plain two-column DLS correlogram. Set its '
            'delay-time unit and how column 2 is expressed.')
        info.setWordWrap(True)
        form.addRow(info)
        unit = QtWidgets.QComboBox()
        unit.addItems(_DELAY_UNITS)
        unit.setCurrentText('us')
        form.addRow('Delay-time unit', unit)
        dform = QtWidgets.QComboBox()
        dform.addItems([label for label, _ in _DATA_FORMS])
        # The parser rejects a file on the strength of this choice, and one confusion it
        # cannot decide for you is a low-coherence g2 declared as g1 (as beta -> 0 the two
        # are indistinguishable by any magnitude test). Preventing the mix-up here is the
        # remedy; see G1_PEAK_CEILING in parsers/base_parser.py.
        dform.setToolTip(
            'g₂(τ) − 1 — already baseline-subtracted; what most instruments export.\n'
            'g₂(τ) — un-subtracted; supply the baseline B below.\n'
            'g₁(τ) — the NORMALIZED field autocorrelation: it must start at about 1 and '
            'decay towards 0. If your column starts above 1, it is g₂, not g₁.')
        form.addRow('Column 2 is', dform)
        beta = QtWidgets.QLineEdit('0.8')
        beta.setToolTip('An instrument property (Theory Guide §2.2.1). '
                        'Read only for the g₁ data form. The 0.8 shown is a placeholder, '
                        'not a measurement: replace it with your instrument’s own value.')
        form.addRow('β (only if g1)', beta)
        base = QtWidgets.QLineEdit('')
        base.setPlaceholderText('only if g2')
        base.setToolTip("The long-time limit of column 2, in that column's own units. "
                        'Read only for the g₂ data form.')
        form.addRow('Baseline B (only if g2)', base)
        box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(dlg.accept)
        box.rejected.connect(dlg.reject)
        form.addRow(box)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        data_form = dict(_DATA_FORMS)[dform.currentText()]
        baseline_B = beta_v = None
        if data_form == 'g2':
            try:
                baseline_B = float(base.text())
            except ValueError:
                baseline_B = None            # apply_data_conversion will report it
        if data_form == 'g1':
            try:
                beta_v = float(beta.text())
            except ValueError:
                beta_v = None                # apply_data_conversion will report it
        return unit.currentText(), data_form, baseline_B, beta_v

    @QtCore.Slot()
    def _on_load_dls(self) -> None:
        if self._busy_guard() or not self._settle_pending_edits('Loading files'):
            return
        # Multiple files may be selected at once; each is auto-detected independently.
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, 'Open DLS correlogram(s)', open_start_dir(self.controller),
            'Correlogram files (*.csv *.txt *.ASC *.asc *.dat *.xlsx);;All files (*.*)')
        if not paths:
            return
        remember_open_dir(self.controller, paths[0])
        report = load_dls_files(self.controller, paths,
                                generic_fallback=self._try_generic_dls,
                                choose_sample=self._sample_chooser())
        baseline_fallbacks = report.baseline_fallbacks
        if baseline_fallbacks:
            QtWidgets.QMessageBox.warning(
                self, 'Baseline setting not applied',
                'The baseline chosen in Settings could not be used for '
                f'{len(baseline_fallbacks)} correlogram(s), so a different one '
                'normalized them. The default fits absorb the difference; the '
                'linear cumulant method does not.'
                '\n\n  ' + '\n  '.join(baseline_fallbacks))
        self._finish_load(report.first_id, report.n_files, report.n_meas,
                          report.unreadable, 'DLS correlogram',
                          parse_notes=report.parse_notes, malformed=report.malformed,
                          refused=report.refused)

    @QtCore.Slot()
    def _on_load_sls(self) -> None:
        if self._busy_guard() or not self._settle_pending_edits('Loading files'):
            return
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, 'Open SLS intensities', open_start_dir(self.controller),
            'SLS intensity files (*.csv *.txt *.dat);;All files (*.*)')
        if not paths:
            return
        remember_open_dir(self.controller, paths[0])
        report = load_sls_files(self.controller, paths,
                                choose_sample=self._sample_chooser())
        self._finish_load(report.first_id, report.n_files, report.n_meas,
                          report.unreadable, 'SLS intensity export',
                          parse_notes=report.parse_notes, malformed=report.malformed,
                          refused=report.refused)

    def _sample_chooser(self):
        """The `choose_sample` callback for one load gesture (`app.loading`): asked by the
        controller for a measurement whose solute, solvent and temperature match several
        samples, which a deliberate split or the Synthetic Generator makes, it returns the
        sample to join.

        One `QMessageBox.question` per candidate but the last, each naming every
        candidate: Yes joins the one asked about, No moves to the next, and the last is
        joined without a question. The headless answer, Yes, therefore joins the first
        in creation order, which is also the controller's choice without a callback. The
        answer is kept for the gesture, keyed by the candidate set, so a file of many
        runs asks once rather than once per run."""
        answers: Dict[tuple, str] = {}

        def choose(candidates):
            key = tuple(candidates)
            if key in answers:
                return answers[key]
            names = {sid: self.controller.sample_view(sid).display_name
                     for sid in candidates}
            listed = '\n'.join(f'  • {names[sid]}' for sid in candidates)
            chosen = candidates[-1]
            for i, sid in enumerate(candidates[:-1]):
                rest = candidates[i + 1:]
                later = (f'join {names[rest[0]]}' if len(rest) == 1
                         else 'ask about the next sample')
                resp = QtWidgets.QMessageBox.question(
                    self, 'Join which sample?',
                    f'A loaded run\'s solute, solvent and temperature match '
                    f'{len(candidates)} samples:\n\n{listed}\n\n'
                    f'Join {names[sid]}?\n'
                    f'  Yes — join {names[sid]}.\n'
                    f'  No — {later}.',
                    QtWidgets.QMessageBox.StandardButton.Yes
                    | QtWidgets.QMessageBox.StandardButton.No,
                    QtWidgets.QMessageBox.StandardButton.Yes)
                if resp == QtWidgets.QMessageBox.StandardButton.Yes:
                    chosen = sid
                    break
            answers[key] = chosen
            return chosen

        return choose

    def _finish_load(self, first_id, n_files: int, n_meas: int,
                     unreadable: list, kind_desc: str, parse_notes: list = (),
                     malformed: list = (), refused: list = ()) -> None:
        """Shared post-load: select the first new measurement, refresh, report.

        `parse_notes` are passive load-time notices (the file loaded; here is something
        about it), `(file name, note)` pairs from `collect_parse_notes`, each shown with
        its remedy. They are rendered here, on the funnel both loaders already call, rather
        than in each loader: the two routes are otherwise free to drift apart on whether
        the channel exists at all, and a shared parameter makes that structurally harder to
        recreate than a helper each caller must remember.

        `malformed` are files a parser RECOGNISED and then diagnosed -- `'<file>: <why>'`
        lines, the same shape as `baseline_fallbacks`. Deliberately NOT
        merged into `unreadable`: "no supported format matched this file" tells the user
        to check the format, while "row 7's data cell is blank" tells them where to look
        inside a file the program understood perfectly well. Collapsing the second into the
        first throws the better diagnosis away.

        `refused` are files the operating system would not let the program read --
        `'<file>: <OS message>'` lines -- kept apart from `unreadable` for the same reason:
        no format was tried on them, so naming a format would name a cause the program
        did not see."""
        if first_id is not None:
            self._set_current(first_id)
            # Through the shared refresh, not the sidebar alone: a format that ships
            # its own count-rate trace (ALV .ASC) adds one at load, and it has to
            # reach the Traces list or it cannot be plotted.
            self._on_workspace_changed()
            self._show_module(self.data_module)             # Data tab: confirm params first
            self.statusBar().showMessage(
                f'Loaded {n_meas} run(s) from {n_files} file(s). Confirm '
                'parameters in the Data tab and press Update; identity and sample '
                'properties set on one run apply to the whole sample.')
        # Before the `unreadable` box: this one names a position to fix, so it is the more
        # actionable of the two.
        if malformed:
            QtWidgets.QMessageBox.warning(
                self, 'Some files could not be read',
                f'{len(malformed)} file(s) were recognised, but contain data the program '
                f'cannot use. Nothing from them was loaded.\n\n  '
                + '\n\n  '.join(malformed)
                + '\n\nFix the file at the position named above, re-export it, or re-load it with the settings the message suggests.')
        if refused:
            QtWidgets.QMessageBox.warning(
                self, 'Some files could not be opened',
                f'{len(refused)} file(s) could not be opened: the operating system '
                f'refused to let the program read them. Nothing from them was '
                f'loaded.\n\n  ' + '\n\n  '.join(refused))
        if unreadable:
            files = '\n  '.join(unreadable)
            QtWidgets.QMessageBox.warning(
                self, 'Some files not loaded',
                f'Could not read {len(unreadable)} file(s) as a {kind_desc} in any '
                f'supported format:\n  {files}\n\nSee Manual §3.1 for the '
                'supported formats.')
        # Last, deliberately: the "not loaded" warning is the actionable one, and this is
        # informational. Same ordering the SLS route had before this moved onto the funnel.
        if parse_notes:
            show_parse_notes(self, parse_notes)

    # ------------------------------------------------------------- sidebar ---
    def _refresh_sidebar(self) -> None:
        """Rebuild the samples/measurements tree from the workspace."""
        # Updates stay off through the rebuild and the mirror: with the tree visible,
        # the mirror's per-leaf setFont makes the ResizeToContents header relayout once
        # per leaf, which dominated the rebuild's cost. The finally re-enables them on
        # every exit, so an exception cannot leave the tree frozen.
        self.tree.setUpdatesEnabled(False)
        try:
            # Block signals during the rebuild so clear()/add don't fire
            # itemSelectionChanged and re-enter _set_current mid-rebuild.
            self.tree.blockSignals(True)
            self.tree.clear()
            self._leaf_items = {}
            for s in self.controller.samples():
                name = sample_display_name(s)
                parent = QtWidgets.QTreeWidgetItem([name])
                parent.setToolTip(0, name)                     # full name if clipped
                parent.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                # A role marker (a tuple) distinguishes structural nodes from measurement
                # leaves (whose role is the bare item_id string). This drives the
                # header-aware context menu and "click a header → select its children".
                parent.setData(0, QtCore.Qt.ItemDataRole.UserRole,
                               ('sample', s.sample_id))
                # Status annotation: an unconfirmed sample (identity not yet set in the Data
                # tab) reads amber, so it's obvious which samples still need confirming.
                # PREFIX, not equality: `sample_display_name` appends whatever identity IS
                # set, so a real load reads `(unconfirmed sample: 323.15 K)` and equality
                # stopped tinting the case every file load produces while still firing on
                # the all-empty case the fixtures use. `UNCONFIRMED_SAMPLE[:-1]` is the
                # prefix that builder guarantees, composing the richer form from it.
                if name.startswith(UNCONFIRMED_SAMPLE[:-1]):
                    parent.setForeground(0, theme_color(self.tree, 'pending'))
                self.tree.addTopLevelItem(parent)
                parent.setExpanded(True)
                # Group the two measurement kinds under labeled, non-selectable headers
                # so DLS and SLS are visually delineated within a sample.
                if s.dls_item_ids:
                    dls_group = self._group_header(parent, 'DLS',
                                                   ('group', 'dls', s.sample_id))
                    for iid in s.dls_item_ids:
                        leaf = self._add_meas_item(dls_group, iid)
                        self._leaf_items[iid] = leaf
                        # A count-rate trace recorded beside this run hangs off it. Done
                        # here rather than inside _add_meas_item because the SLS branch
                        # below shares that builder and must not gain trace children.
                        for t in self.controller.traces_for_measurement(iid):
                            self._add_trace_leaf(leaf, t)
                        leaf.setExpanded(True)
                sls = ([(s.solvent_reference_item_id, 'solvent ref')]
                       if s.solvent_reference_item_id else [])
                sls += [(iid, '') for iid in s.sls_item_ids]
                # Extra c = 0 blanks beyond the single reference slot: show them so they
                # stay visible (never silently dropped -- A5). Marked 'extra', never
                # 'unused': a series can be referenced against it, its own file's blank among
                # the automatic rules (`Controller.solvent_blank_status`).
                sls += [(iid, 'extra blank')
                        for iid in s.extra_solvent_reference_item_ids]
                if sls:
                    sls_group = self._group_header(parent, 'SLS',
                                                   ('group', 'sls', s.sample_id))
                    for iid, marker in sls:
                        self._leaf_items[iid] = self._add_meas_item(sls_group, iid, marker)
            self._add_trace_nodes()
            self.tree.blockSignals(False)

            if self.current_item in self._leaf_items:
                self._leaf_items[self.current_item].setSelected(True)
            self._apply_selection_mirror()   # tint rows selected in the active tab
        finally:
            self.tree.setUpdatesEnabled(True)
        self._refresh_empty_state()      # CTA vs content on the data tabs

    # ------------------------------------------------ selection mirror ---
    def _active_module(self) -> Optional[QtWidgets.QWidget]:
        """The module behind the current tab (tabs are reorderable, so resolve by
        widget, not index)."""
        return self._module_by_wrapper.get(self.tabs.currentWidget())

    def _leaf_base_color(self, item_id: str):
        """A measurement leaf's NON-selected foreground: the derived-average green for a
        replicate average (as `_add_meas_item` sets), otherwise the default palette."""
        lm = self.controller.workspace.measurements.get(item_id)
        is_avg = is_replicate_average(lm)
        return theme_color(self.tree, 'marker_active') if is_avg else QtGui.QBrush()

    @QtCore.Slot()
    def _on_selection_changed(self) -> None:
        """A sample-scoped tab changed its own selection → repaint the mirror."""
        self._apply_selection_mirror()

    def _apply_selection_mirror(self) -> None:
        """Read-only reflect the ACTIVE tab's selected measurements onto the sidebar:
        selected leaves read `marker_selected` + bold, the rest revert to their base.
        A light per-row repaint (no tree rebuild) so expansion/scroll/selection survive.
        Cross-Sample reports its focused sample's measurements here (a read-only
        mirror); tabs with no selection concept (Data/Settings) simply clear the marks."""
        module = self._active_module()
        getter = getattr(module, 'selected_item_ids', None)
        selected = set(getter()) if callable(getter) else set()
        for iid, item in self._leaf_items.items():
            on = iid in selected
            item.setForeground(0, theme_color(self.tree, 'marker_selected')
                               if on else self._leaf_base_color(iid))
            font = item.font(0)
            font.setBold(on)
            item.setFont(0, font)

    def _group_header(self, parent, text: str,
                      role) -> QtWidgets.QTreeWidgetItem:
        """A bold, non-selectable header row that groups a sample's measurements by
        kind (DLS / SLS) in the navigator. `role` is a tuple marker
        used by the context menu and click-to-select-children handling."""
        node = QtWidgets.QTreeWidgetItem([text])
        node.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)   # header, not selectable
        node.setData(0, QtCore.Qt.ItemDataRole.UserRole, role)
        font = node.font(0)
        font.setBold(True)
        node.setFont(0, font)
        node.setForeground(0, theme_color(self.tree, 'marker_group'))
        parent.addChild(node)
        node.setExpanded(True)
        return node

    def _add_meas_item(self, parent, item_id: str,
                       marker: str = '') -> QtWidgets.QTreeWidgetItem:
        """A measurement leaf under a DLS/SLS group. The kind and the sample live on
        the headers above it, so the leaf shows the within-sample axes and the name,
        from the one builder every surface shares (`core.naming`) -- and the same
        hover card, whose first line is the full name if the leaf is clipped."""
        lm = self.controller.workspace.measurements[item_id]
        is_avg = is_replicate_average(lm)
        # The 'solvent ref' / 'extra blank' marker is the SAMPLE's fact, not the
        # measurement's, so the caller supplies it; the builder adds 'avg of N'.
        marks = (marker,) if marker else ()
        text = measurement_display_name(lm, markers=marks)
        item = QtWidgets.QTreeWidgetItem([text])
        item.setToolTip(0, measurement_hover_card(lm, markers=marks,
                                                  run_name=self.controller.current_run_name))
        item.setData(0, QtCore.Qt.ItemDataRole.UserRole, item_id)
        if is_avg:                                     # muted, to read as derived
            item.setForeground(0, theme_color(self.tree, 'marker_active'))
        parent.addChild(item)
        return item

    def _add_trace_leaf(self, parent, t):
        """One count-rate trace row, under whatever parent it belongs to.

        One builder for BOTH placements -- nested under the DLS measurement a trace
        is linked to, and flat in the Traces list when it is standalone -- so the
        two can never grow different labels, roles or flags. The role stays
        ('trace', tid) in both cases: attachment is a workspace fact, re-read when a
        menu is built, and a second copy of it in the tree would go stale on the
        first detach.
        """
        label = t.sample_label or t.trace_id
        leaf = QtWidgets.QTreeWidgetItem([f'{label}  [{t.trace_id}]'])
        leaf.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)  # focused via itemClicked
        leaf.setData(0, QtCore.Qt.ItemDataRole.UserRole, ('trace', t.trace_id))
        leaf.setToolTip(0, leaf.text(0))
        parent.addChild(leaf)
        return leaf

    def _unattached_traces(self) -> list:
        """Traces not shown under a measurement leaf.

        A trace whose measurement_id no longer resolves counts as unattached rather
        than being hidden: a dangling reference must never make data disappear from
        the navigator.
        """
        live = self.controller.workspace.measurements
        return [t for t in self.controller.traces()
                if not t.measurement_id or t.measurement_id not in live]

    def _add_trace_nodes(self) -> None:
        """Add a flat top-level 'Traces' node listing the STANDALONE count-rate
        traces -- those not linked to a DLS measurement. A linked trace nests under
        its measurement's leaf instead (see _refresh_sidebar)."""
        traces = self._unattached_traces()
        if not traces:
            return
        node = QtWidgets.QTreeWidgetItem(['Traces'])
        node.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)      # header, not selectable
        node.setData(0, QtCore.Qt.ItemDataRole.UserRole, ('traces',))
        font = node.font(0)
        font.setBold(True)
        node.setFont(0, font)
        node.setForeground(0, theme_color(self.tree, 'marker_group'))
        self.tree.addTopLevelItem(node)
        node.setExpanded(True)
        for t in traces:
            self._add_trace_leaf(node, t)

    def _descendant_trace_ids(self, item) -> list:
        """Every trace id at or below `item` (role ('trace', tid))."""
        out = []
        role = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if isinstance(role, tuple) and role[0] == 'trace':
            out.append(role[1])
        for i in range(item.childCount()):
            out += self._descendant_trace_ids(item.child(i))
        return out

    def load_trace_files(self) -> None:
        """Load count-rate trace(s) via the Utilities module's shared loader (which
        refreshes its list and emits workspaceChanged → the sidebar rebuilds)."""
        self.utilities_module.load_traces_dialog()

    @QtCore.Slot()
    def _on_load_trace(self) -> None:
        """The global load surface for count-rate traces.

        Delegates rather than owning the loader: its tail repaints the Utilities
        module's own list, so moving the body here would only make the shell reach
        across a module boundary and then call back. No busy guard -- the loader
        already carries one, and a second would show two notices.
        """
        self.load_trace_files()

    def _attach_trace(self, tid: str) -> None:
        """Attach a stored trace to a DLS measurement.

        A proposal the user can override, in the same spirit as sample grouping: it
        never changes a committed result. Extracted as a named method (rather than
        inlined in the context menu) because menu.exec() cannot be driven headless,
        so this is the test seam.
        """
        if self._busy_guard():        # mutates working params; a fit may be reading
            return
        rows = []                                    # (display text, item_id)
        for s in self.controller.samples():
            for iid in s.dls_item_ids:
                leaf = self._leaf_items.get(iid)
                text = leaf.text(0) if leaf is not None else iid
                # The id is IN the label, not just alongside it: the picker gets
                # its choice back as text, so two measurements displaying alike --
                # the same angle from the same filename, loaded twice or run as
                # replicates -- would otherwise collapse to one entry and attach to
                # whichever came last. Same `[id]` convention as the trace leaves.
                rows.append((f'{sample_display_name(s)} — {text}  [{iid}]', iid))
        if not rows:
            return
        # editable=False is load-bearing: QInputDialog.getItem defaults to True,
        # which would let the user type free text over a canonical pick.
        label, ok = QtWidgets.QInputDialog.getItem(
            self, 'Attach trace',
            'Attach this count-rate trace to which DLS run?',
            [r[0] for r in rows], 0, False)
        if not ok:
            return
        self.controller.attach_trace(tid, dict(rows)[label])
        self._on_workspace_changed()

    def _detach_trace(self, tid: str) -> None:
        """Detach a trace from its DLS measurement (it becomes standalone)."""
        if self._busy_guard():        # mutates working params; a fit may be reading
            return
        self.controller.detach_trace(tid)
        self._on_workspace_changed()

    def _export_trace(self, tid: str) -> None:
        """Export one raw count-rate trace as Origin-style (t, cps) columns."""
        status = export_to_csv(
            self, self.controller,
            trace_suggested_name(self.controller, tid),
            lambda p: self.controller.export_trace(tid, p))
        if status:
            self.statusBar().showMessage(status, EXPORT_STATUS_MS)

    def _remove_traces(self, tids: list) -> None:
        if self._busy_guard():        # before the confirm: a Yes must never be a no-op
            return
        n = len(tids)
        # defaultButton=No: Qt otherwise auto-defaults AND focuses the first accept-role
        # button, so Enter would remove without the user having read the question. Every
        # destructive confirm in this program pins the safe answer (see also
        # settings_module's two Cancel defaults and data_module.clear_all_edits).
        resp = QtWidgets.QMessageBox.question(
            self, 'Remove trace',
            f'Remove {n} trace{"s" if n > 1 else ""} from the workspace? '
            'The source files on disk are not touched.',
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No)
        if resp != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.utilities_module.remove_traces(tids)   # emits workspaceChanged → refresh

    @QtCore.Slot()
    def _on_tree_selection(self) -> None:
        # The active measurement follows the CURRENT (focused) item so that
        # multi-selecting for removal doesn't scramble which one the tabs show.
        item = self.tree.currentItem()
        if item is None:
            return
        role = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not isinstance(role, str):     # a header / sample / traces node
            return
        self._set_current(role)
        # Tell the Data tab the full highlighted set: a sample-panel edit reaches the
        # sample of each highlighted measurement.
        self.data_module.set_selected_ids(
            self._measurement_ids(self.tree.selectedItems()))

    @QtCore.Slot('QTreeWidgetItem*', int)
    def _on_tree_clicked(self, item, _col) -> None:
        """Left-click on a structural header (sample / DLS / SLS) selects all the
        measurements beneath it; a Traces node / trace leaf
        opens the Traces tab. Headers are not selectable themselves, so this
        rides the itemClicked signal rather than the selection-changed one."""
        role = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not isinstance(role, tuple):
            return
        kind = role[0]
        if kind in ('sample', 'group'):
            self._select_descendants(item)
            # Clicking a sample / DLS / SLS header makes that sample the active sample
            # — the tree is now a real sample navigator for every tab. The
            # sample id is role[1] for 'sample', role[2] for a ('group', kind, sid) node.
            # select_leaf=False: _select_descendants already highlighted the whole sample;
            # don't collapse that to the single representative leaf.
            # prefer_kind routes a DLS/SLS sub-header click to that kind's record.
            self._focus_sample(role[-1], select_leaf=False,
                               prefer_kind=(role[1] if kind == 'group' else None))
        elif kind == 'trace':
            self._show_module(self.utilities_module)
            self.utilities_module.focus_trace(role[1])
        elif kind == 'traces':
            self._show_module(self.utilities_module)

    @QtCore.Slot(str)
    def _on_run_focus_requested(self, item_id: str) -> None:
        """A run's row chosen in a Data-tab grid: exactly what a click on that run's leaf in
        the sidebar does -- the leaf selected and current, every tab pointed at the run,
        and the Data tab told the one highlighted run."""
        self._select_leaf(item_id)
        self._set_current(item_id)
        self.data_module.set_selected_ids([item_id])

    def _select_descendants(self, header) -> None:
        """Select every measurement leaf under `header` and hand the set to the Data
        tab, whose sample-panel edits reach the sample of each."""
        leaves = self._descendant_measurement_items(header)
        self.tree.blockSignals(True)
        self.tree.clearSelection()
        for it in leaves:
            it.setSelected(True)
        self.tree.blockSignals(False)
        self.data_module.set_selected_ids(
            [it.data(0, QtCore.Qt.ItemDataRole.UserRole) for it in leaves])

    def _descendant_measurement_items(self, item) -> list:
        """Every measurement-leaf QTreeWidgetItem at or below `item` (role is a str)."""
        out = []
        if isinstance(item.data(0, QtCore.Qt.ItemDataRole.UserRole), str):
            out.append(item)
        for i in range(item.childCount()):
            out += self._descendant_measurement_items(item.child(i))
        return out

    def _descendant_measurement_ids(self, item) -> list:
        return [it.data(0, QtCore.Qt.ItemDataRole.UserRole)
                for it in self._descendant_measurement_items(item)]

    @staticmethod
    def _measurement_ids(items) -> list:
        """The item_ids of any measurement items in `items` (skips headers and trace
        nodes, whose role is a tuple, not the bare item_id string)."""
        out = []
        for it in items:
            iid = it.data(0, QtCore.Qt.ItemDataRole.UserRole)
            if isinstance(iid, str):
                out.append(iid)
        return out

    @QtCore.Slot('QPoint')
    def _on_tree_context_menu(self, pos: QtCore.QPoint) -> None:
        clicked = self.tree.itemAt(pos)
        if clicked is None:
            return
        # A structural node (sample / DLS / SLS / Traces header) gets its own
        # remove-all / load menu; measurement leaves
        # keep the existing grouping/averaging/remove menu.
        role = clicked.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if isinstance(role, tuple):
            self._header_context_menu(clicked, role, pos)
            return
        selected = self.tree.selectedItems()
        # Act on the selection, unless the right-click landed outside it -- then
        # act on just the clicked item (standard file-manager behavior).
        if clicked not in selected:
            items = [clicked]
        else:
            items = selected
        ids = self._measurement_ids(items)
        if not ids:
            return
        n = len(ids)
        menu = QtWidgets.QMenu(self)

        # --- grouping: move into a new / existing sample, or merge the sample ---
        # Each asks about pending edits first; a menu shows its actions' tooltips only
        # once told to.
        menu.setToolTipsVisible(True)
        act_new_sample = menu.addAction('Move to new sample')
        act_new_sample.setToolTip(_MOVE_TO_NEW_TIP)
        others = self._other_samples(ids)
        move_menu = menu.addMenu('Move to existing sample')
        move_menu.menuAction().setToolTip(_MOVE_TO_EXISTING_TIP)
        move_menu.setEnabled(bool(others))
        sample_acts: Dict[object, str] = {}
        for s in others:
            sample_acts[move_menu.addAction(sample_display_name(s))] = s.sample_id
        # A merge joins the selection's ONE sample to another, so it is offered only
        # when the selection sits inside one sample.
        source = self._selection_sample(ids)
        merge_menu = menu.addMenu('Merge into…')
        merge_menu.menuAction().setToolTip(_MERGE_INTO_TIP)
        merge_acts: Dict[object, str] = {}
        if source is not None:
            for s in self.controller.samples():
                if s.sample_id != source:
                    merge_acts[merge_menu.addAction(sample_display_name(s))] = s.sample_id
        merge_menu.setEnabled(bool(merge_acts))

        # --- DLS replicate averaging (needs >= 2 DLS measurements) ---
        act_avg_corr = act_avg_res = None
        if n >= 2 and self._all_dls(ids):
            menu.addSeparator()
            act_avg_corr = menu.addAction(
                f'Average correlation functions → new run ({n})')
            # Calculation nuance, so a passive tooltip.
            act_avg_corr.setToolTip(
                'Averaged channel by channel. If every averaged run has a count rate, '
                'the new run takes their mean (Theory Guide §6.4; Manual §7.1.5).')
            act_avg_res = menu.addAction(f'Average derived results… ({n})')

        # --- SLS replicate averaging (needs >= 2 SLS series) ---
        act_avg_sls = None
        if n >= 2 and self._all_sls(ids):
            menu.addSeparator()
            act_avg_sls = menu.addAction(f'Average SLS series → new run ({n})')
            # Calculation nuance, so a passive tooltip.
            act_avg_sls.setToolTip(
                'Averaged angle by angle, one new run per '
                'concentration, each angle with the standard error of its mean '
                '(Theory Guide §6.4). The SLS fits then read the average '
                'in place of the series it averaged.')

        menu.addSeparator()
        touched_sids = {self.controller.sample_id_of(i) for i in ids}
        touched_sids.discard(None)
        total_in_samples = sum(
            len(s.dls_item_ids) + len(s.sls_item_ids)
            + (1 if s.solvent_reference_item_id else 0)
            + len(s.extra_solvent_reference_item_ids)
            for sid in touched_sids
            for s in [self.controller.workspace.samples.get(sid)] if s
        )
        ns = len(touched_sids)
        act_remove_sample = menu.addAction(
            f'Remove sample{"s" if ns > 1 else ""}… ({total_in_samples} runs)')
        act_remove = menu.addAction(
            f'Remove run{"s" if n > 1 else ""} ({n})')

        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if chosen is act_new_sample:
            self._move_to_new_sample(ids)
        elif chosen in sample_acts:
            self._move_to_sample(ids, sample_acts[chosen])
        elif chosen in merge_acts:
            self._merge_into(source, merge_acts[chosen])
        elif act_avg_corr is not None and chosen is act_avg_corr:
            self._average_corr(ids)
        elif act_avg_res is not None and chosen is act_avg_res:
            self._average_results(ids)
        elif act_avg_sls is not None and chosen is act_avg_sls:
            self._average_sls(ids)
        elif chosen is act_remove_sample:
            self._remove_sample_for(ids)
        elif chosen is act_remove:
            self._remove_measurements(ids)

    def _header_context_menu(self, item, role, pos: QtCore.QPoint) -> None:
        """Right-click menu for a structural node. The sample header removes the
        whole sample; a DLS/SLS header removes only that kind; the Traces node loads
        or clears traces."""
        menu = QtWidgets.QMenu(self)
        kind = role[0]
        if kind == 'traces':
            act_load = menu.addAction('Load count-rate trace…')
            tids = self._descendant_trace_ids(item)
            # "unattached", not "all": this node now holds only the standalone
            # traces, so an unqualified label would promise more than the count.
            act_clear = menu.addAction(f'Remove all unattached traces ({len(tids)})')
            act_clear.setEnabled(bool(tids))
            chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
            if chosen is act_load:
                self._on_load_trace()
            elif chosen is act_clear and tids:
                self._remove_traces(tids)
            return
        if kind == 'trace':
            tid = role[1]
            trace = self.controller.workspace.traces.get(tid)
            attached = getattr(trace, 'measurement_id', None)
            has_dls = any(m.kind == 'dls'
                          for m in self.controller.workspace.measurements.values())
            # Disabled rather than hidden: a greyed row still teaches that the
            # concept exists and that this trace is not in that state.
            act_attach = menu.addAction(
                'Re-attach to a DLS run…' if attached else 'Attach to a DLS run…')
            act_attach.setEnabled(has_dls)
            act_detach = menu.addAction('Detach from its DLS run')
            act_detach.setEnabled(bool(attached))
            menu.addSeparator()
            act_export = menu.addAction('Export trace…')
            menu.addSeparator()
            act_remove = menu.addAction('Remove trace')
            chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
            if chosen is act_attach:
                self._attach_trace(tid)
            elif chosen is act_detach:
                self._detach_trace(tid)
            elif chosen is act_export:
                self._export_trace(tid)
            elif chosen is act_remove:
                self._remove_traces([tid])
            return
        ids = self._descendant_measurement_ids(item)
        if kind == 'sample':
            act = menu.addAction(
                f'Remove sample… ({len(ids)} runs)')
            chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
            if chosen is act and ids:
                self._remove_sample_for(ids)        # removes the whole sample
            elif chosen is act and not self._busy_guard():
                # A sample a move emptied holds no measurement to remove with it.
                self.controller.remove_sample(role[1])
                self._set_current(self.current_item)
                self._on_workspace_changed()
        elif kind == 'group':
            label = 'DLS' if role[1] == 'dls' else 'SLS'
            act = menu.addAction(f'Remove all {label} runs ({len(ids)})')
            chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
            if chosen is act and ids:
                self._remove_measurements(ids)      # only this kind, not the sample

    def _other_samples(self, ids: list) -> list:
        """Samples the selection could be moved into: every sample except the one
        the selection already sits entirely within (moving there would be a no-op)."""
        current = {self.controller.sample_id_of(i) for i in ids}
        return [s for s in self.controller.samples()
                if current != {s.sample_id}]

    def _all_dls(self, ids: list) -> bool:
        ms = self.controller.workspace.measurements
        return all(ms[i].kind == 'dls' for i in ids if i in ms)

    def _all_sls(self, ids: list) -> bool:
        ms = self.controller.workspace.measurements
        return all(ms[i].kind == 'sls' for i in ids if i in ms)

    def _selection_sample(self, ids: list) -> Optional[str]:
        """The one sample every measurement in `ids` belongs to, else None."""
        sids = {self.controller.sample_id_of(i) for i in ids}
        return sids.pop() if len(sids) == 1 else None

    def _grouping_refresh(self) -> None:
        """Common tail after a grouping change (a merge, a move, a commit): redraw the
        sidebar, re-point the tabs and rebuild Cross-Sample. The per-sample state the tabs
        keep stays under its sample's id, which an identity edit never changes; a merge
        drops the merged-away sample's state with its fits rather than carrying it into
        the target, so the target keeps its own ticks or its defaults."""
        self._refresh_sidebar()
        self._set_current(self.current_item)
        self.cross_module.refresh()

    def _confirm_sample_ask(self, ask) -> bool:
        """The shared confirm (gui.widgets) on the controller's `SampleAsk`; kept as a
        thin method so the sidebar handlers read like their siblings."""
        return confirm_sample_ask(self, self.controller, ask)

    def _settle_pending_edits(self, action: str) -> bool:
        """The shared ask (`gui.widgets.settle_pending_edits`) before a load, a move or a
        merge while Data-tab edits are pending, its Update and Discard the Data tab's own
        paths. True when the gesture may go on."""
        return settle_pending_edits(self, self.controller, action,
                                    self.data_module.update_edits,
                                    self.data_module.discard_edits)

    def _overtaken(self, *sample_ids: str) -> bool:
        """True, with a status line, when a sample a move or merge names is gone: the Update
        its pending-edits ask applied merged it into another (`Controller.commit` merges an
        edited sample into the one whose identity it took), so the gesture has nothing left
        to act on."""
        if all(sid in self.controller.workspace.samples for sid in sample_ids):
            return False
        self.statusBar().showMessage(_GESTURE_OVERTAKEN)
        return True

    def _move_to_new_sample(self, ids: list) -> None:
        """Move the selection into a sample made for it: one with the identity of the
        sample the selection sits in (a deliberate split of one identity), or with no
        identity when the selection spans samples, so none is picked for the user."""
        if self._busy_guard() or not self._settle_pending_edits('Moving runs'):
            return
        like = self._selection_sample(ids)
        sid = self.controller.new_sample(like=like)
        ask = self._sample_ask_or_refusal(lambda: self.controller.move_ask(ids, sid),
                                          'Cannot move runs')
        if ask is None or not self._confirm_sample_ask(ask):
            # Cancel applies nothing: the sample made to answer the ask goes again.
            self.controller.remove_sample(sid)
            return
        self.controller.move_runs(ids, sid)
        self._grouping_refresh()

    def _move_to_sample(self, ids: list, sample_id: str) -> None:
        if (self._busy_guard() or not self._settle_pending_edits('Moving runs')
                or self._overtaken(sample_id)):
            return
        ask = self._sample_ask_or_refusal(lambda: self.controller.move_ask(ids, sample_id),
                                          'Cannot move runs')
        if ask is None or not self._confirm_sample_ask(ask):
            return
        self.controller.move_runs(ids, sample_id)
        self._grouping_refresh()

    def _merge_into(self, source: str, target: str) -> None:
        """Merge sample `source` into `target` (`Controller.merge_samples`), after the
        shared confirm on what the merge drops (`Controller.merge_ask`)."""
        if (self._busy_guard() or not self._settle_pending_edits('Merging samples')
                or self._overtaken(source, target)):
            return
        ask = self._sample_ask_or_refusal(lambda: self.controller.merge_ask(source, target),
                                          'Cannot merge samples')
        if ask is None or not self._confirm_sample_ask(ask):
            return
        self.controller.merge_samples(source, target)
        self._grouping_refresh()

    def _sample_ask_or_refusal(self, ask, title: str):
        """The `SampleAsk` a move or merge asks (`ask()`), or None after showing the
        controller's refusal: a move or merge of two samples measured at two wavelengths is
        refused before anything changes (`core.workspace.cross_wavelength_refusal`), and the
        ask runs the same refusal the act would."""
        try:
            return ask()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, title, str(exc))
            return None

    def _average_corr(self, ids: list) -> None:
        """Create a new averaged-correlogram measurement from the selection.
        This runs SYNCHRONOUSLY on the main thread: it only averages arrays (fast)
        and then mutates workspace.measurements + samples — structural changes the
        main thread iterates for the sidebar, so they must not happen on the worker.
        The busy guard keeps it from overlapping a background fit."""
        if self._busy_guard():
            return
        try:
            new_id = self.controller.average_dls_correlograms(ids)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(
                self, 'Cannot average correlograms', str(e))
            return
        self.current_item = new_id
        self._refresh_sidebar()
        self._set_current(new_id)
        self.cross_module.refresh()

    def _average_sls(self, ids: list) -> None:
        """Average the selected repeat SLS series into new measurements, one per
        concentration (`Controller.average_sls_series`), then show what was averaged in
        the controller's own words. SYNCHRONOUS on the main thread, as `_average_corr`:
        it averages arrays and adds runs to the workspace, which the main thread iterates
        for the sidebar; the busy guard keeps it from overlapping a background fit."""
        if self._busy_guard():
            return
        try:
            summary = self.controller.average_sls_series(ids)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Cannot average SLS series', str(e))
            return
        new_ids = summary['item_ids']
        if new_ids:
            self.current_item = new_ids[0]
            self._set_current(new_ids[0])
        self._on_workspace_changed()
        QtWidgets.QMessageBox.information(self, 'SLS replicate average', summary['text'])

    def _average_results(self, ids: list) -> None:
        """Fit each selected replicate, report mean +/- SD/sqrt(N), write Rh to
        the sample. The method prompt stays before dispatch (dialogs are
        main-thread); the N replicate fits run on the worker."""
        # Refused before the prompts: a confirmed action must run.
        if self._average_slot.hold(target=None, queue=False,
                                   notice=lambda: self._busy_guard()):
            return
        controller = self.controller
        request = ask_average_method(self, controller,
                                     self.dls_module.average_prompt_sources())
        if request is None:
            return
        method = request.method
        # Ask-first (Settings checkbox) before a Run that would replace a pick of
        # another source; a pick of this same average is refreshed, never asked about.
        # With it off, the summary still discloses the replacement (tier rule:
        # SampleResult docstring). Best-effort resolution: a selection spanning
        # samples raises its own ValueError inside the run, so skip the ask here.
        if (controller.settings.confirm_run_replaces_pick
                and controller.dls_average_writes_rh(method)):
            sids = {controller.sample_id_of(i) for i in ids}
            if len(sids) == 1:
                frac = committed_run_value(controller, ids[0], 'mw_fraction')
                picks = controller.picks_a_run_would_replace(
                    sids.pop(), frac, ('rh',),
                    source=replicate_rh_key(replicate_source_set(method, frac)))
                if not confirm_replacing_picks(self, 'Averaging',
                                               [(RESULT_QUANTITY_TITLES[q], label) for q, label in picks]):
                    return

        def done(summary: dict, _token) -> None:
            show_average_summary(self, summary,
                                 self.controller.settings.no_uncertainty_sig_figs)
            self._refresh_sidebar()
            self.cross_module.refresh()

        def fail(exc: BaseException, _token) -> None:
            if not isinstance(exc, ValueError):
                raise exc
            # A refusal withdraws the average it would have replaced
            # (`Controller._withdraw_on_refusal`), so what `done` refreshes is refreshed.
            self._refresh_sidebar()
            self.cross_module.refresh()
            QtWidgets.QMessageBox.warning(
                self, 'Cannot average derived results', str(exc))

        self._average_slot.submit(
            lambda: controller.average_dls_results(ids, method, **request.run_kwargs()),
            done, fail, target=None, queue=False,
            notice=lambda: self._busy_guard(),
            description='replicate averaging', paint=False)

    @QtCore.Slot()
    def _on_delete_key(self) -> None:
        ids = self._measurement_ids(self.tree.selectedItems())
        if ids:
            self._remove_measurements(ids)

    def _remove_measurements(self, item_ids: list) -> None:
        if self._busy_guard():
            return
        n = len(item_ids)
        # defaultButton=No — see _remove_traces. Removal has no undo (the Data tab's Discard
        # drops only edits not yet applied, and restores nothing removed), so an accidental
        # Enter here costs hand-entered parameters and every fit attached to them.
        # A destructive confirm names what and how many: removing a measurement also
        # deletes the count-rate traces attached to it, and
        # a trace is data the user may have loaded deliberately.
        n_traces = sum(len(self.controller.traces_for_measurement(iid))
                       for iid in item_ids)
        trace_clause = (
            f' Their {n_traces} linked count-rate trace'
            f'{"s are" if n_traces > 1 else " is"} deleted too.'
            if n_traces else '')
        # A removed blank silently re-pairs the series it served, so the confirm names
        # each series that switches (Controller.blank_switches_on_removal).
        switch_text = self.controller.blank_switch_message(
            self.controller.blank_switches_on_removal(item_ids))
        resp = QtWidgets.QMessageBox.question(
            self, 'Remove from workspace',
            f'Remove {n} run{"s" if n > 1 else ""} from the workspace? '
            'Their analysis results are cleared too, and so are the sample-level '
            'R\u2095 rows built from them (replicate average, \u0393 vs q\u00b2, '
            'D vs c) \u2014 press Run again to rebuild those from what is left.'
            f'{trace_clause} The source files on disk are '
            'not touched.' + (f'\n\n{switch_text}' if switch_text else ''),
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No)
        if resp != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.controller.remove_measurements(item_ids)
        remaining = list(self.controller.workspace.measurements.keys())
        if self.current_item not in remaining:
            self.current_item = remaining[0] if remaining else None
        self._set_current(self.current_item)
        # Through the shared refresh: the removal CASCADES to linked traces, so the
        # Traces list holds rows for traces that no longer exist until it repaints.
        self._on_workspace_changed()
        self.cross_module.refresh()

    def _remove_sample_for(self, ids: list) -> None:
        """Remove every measurement in the sample(s) that contain `ids`."""
        if self._busy_guard():
            return
        ws = self.controller.workspace
        sample_ids = {self.controller.sample_id_of(i) for i in ids}
        sample_ids.discard(None)
        all_meas: list = []
        labels: list = []
        for sid in sample_ids:
            s = ws.samples.get(sid)
            if s is None:
                continue
            labels.append(sample_display_name(s))
            all_meas += list(s.dls_item_ids) + list(s.sls_item_ids)
            if s.solvent_reference_item_id:
                all_meas.append(s.solvent_reference_item_id)
            all_meas += list(s.extra_solvent_reference_item_ids)
        if not all_meas:
            return
        label_str = ' + '.join(labels) if labels else 'sample'
        n = len(all_meas)
        # The cascade to linked count-rate traces is named here exactly as the sibling
        # `_remove_measurements` confirm names it: same data-loss event, same disclosure.
        n_traces = sum(len(self.controller.traces_for_measurement(iid))
                       for iid in all_meas)
        trace_clause = (
            f' Their {n_traces} linked count-rate trace'
            f'{"s are" if n_traces > 1 else " is"} deleted too.'
            if n_traces else '')
        # defaultButton=No — see _remove_traces. The largest of the three: this removes a
        # whole sample at once.
        resp = QtWidgets.QMessageBox.question(
            self, 'Remove sample',
            f'Remove "{label_str}" and all {n} of its runs from the '
            f'workspace? Analysis results are cleared too, and so are the sample-level '
            f'R\u2095 rows built from them.{trace_clause} Source files '
            'on disk are not touched.',
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No)
        if resp != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.controller.remove_measurements(all_meas)
        remaining = list(self.controller.workspace.measurements.keys())
        if self.current_item not in remaining:
            self.current_item = remaining[0] if remaining else None
        self._set_current(self.current_item)
        # Through the shared refresh, as `_remove_measurements` does: the removal
        # CASCADES to linked traces, and a per-action refresh list left the Traces
        # list holding a phantom row for a trace that no longer existed.
        self._on_workspace_changed()

    def _set_current(self, item_id: Optional[str]) -> None:
        """Focus a measurement (from the sidebar). Every sample-scoped tab follows the
        resulting active sample: Data/DLS to the measurement, SLS/Utilities/
        Cross to its sample — with a named empty-state where the sample has no data for
        that tab."""
        self.current_item = item_id
        self.active_sample_id = (self.controller.sample_id_of(item_id)
                                 if item_id is not None else None)
        self.data_module.set_measurement(item_id)
        self.dls_module.set_measurement(item_id)
        self.sls_module.set_measurement(item_id)
        self.utilities_module.set_measurement(item_id)
        self.cross_module.set_focused_sample(self.active_sample_id)

    def _representative_item(self, sid: Optional[str],
                             prefer_kind: Optional[str] = None) -> Optional[str]:
        """A measurement to focus for sample `sid` so the measurement-granular tabs
        (Data/DLS) have something to show. Defaults to DLS-first, but `prefer_kind`
        ('dls'/'sls') puts that kind first — so clicking a sample's SLS sub-header lands
        on its SLS record, not a DLS one."""
        if sid is None:
            return None
        s = self.controller.workspace.samples.get(sid)
        if s is None:
            return None
        dls = list(s.dls_item_ids)
        sls = list(s.sls_item_ids)
        if s.solvent_reference_item_id:
            sls.append(s.solvent_reference_item_id)
        order = (sls + dls) if prefer_kind == 'sls' else (dls + sls)
        return order[0] if order else None

    @QtCore.Slot(str)
    def _focus_mode_map(self, sid: str) -> None:
        """Route the SLS tab's "Open in Mode Map" to the DLS tab's Mode Map
        sub-tab, focused on the same sample's DLS side."""
        self._focus_sample(sid, prefer_kind='dls')
        self._show_module(self.dls_module)
        self.dls_module.focus_mode_map()

    def _focus_sample(self, sid: str, *, select_leaf: bool = True,
                      prefer_kind: Optional[str] = None) -> None:
        """Make `sid` the single active sample and fan it out to every tab + the sidebar.
        The entry point for a sample/group header click and for any tab dropdown's
        `sampleFocusRequested` — one path, so the tree and every combo stay in lock-step.
        Guarded against re-entrancy (a fan-out that nudges a combo must not loop back).

        `select_leaf` (default True, the combo path) lights the representative leaf in the
        tree; a header click passes False because `_select_descendants` has already
        highlighted the whole sample — don't collapse that to one.
        `prefer_kind` ('dls'/'sls') picks which kind the representative measurement is
        drawn from (a DLS/SLS sub-header click lands on that kind's record)."""
        if self._syncing_sample:
            return
        sid = sid or None
        self._syncing_sample = True
        try:
            rep = self._representative_item(sid, prefer_kind)
            self.current_item = rep
            self.active_sample_id = sid
            # Measurement-granular tabs follow the representative measurement.
            self.data_module.set_measurement(rep)
            self.dls_module.set_measurement(rep)
            # Sample-scoped tabs follow the sample (named empty-state if incompatible);
            # set_current_sample_id inside these does NOT emit, so no signal loop.
            self.sls_module.show_active_sample(sid)
            self.utilities_module.show_active_sample(sid)
            self.cross_module.set_focused_sample(sid)
            if select_leaf:
                self._select_leaf(rep)           # light the tree without a full rebuild
                self.data_module.set_selected_ids([rep] if rep else [])
            elif rep is not None:
                # Header click: _select_descendants already highlighted the whole sample;
                # keep that multi-selection but move the keyboard-nav "current" item onto
                # the representative leaf (NoUpdate = don't disturb the selection) so
                # `tree.currentItem()` doesn't lag `current_item`.
                leaf = self._leaf_items.get(rep)
                if leaf is not None:
                    self.tree.blockSignals(True)
                    self.tree.setCurrentItem(
                        leaf, 0,
                        QtCore.QItemSelectionModel.SelectionFlag.NoUpdate)
                    self.tree.blockSignals(False)
            self._refresh_empty_state()
            self._apply_selection_mirror()
        finally:
            self._syncing_sample = False

    def _select_leaf(self, item_id: Optional[str]) -> None:
        """Select `item_id`'s leaf in the tree (and make it current) WITHOUT a full
        rebuild or firing `_on_tree_selection` — used when a combo/header drives the
        active sample."""
        self.tree.blockSignals(True)
        self.tree.clearSelection()
        leaf = self._leaf_items.get(item_id) if item_id is not None else None
        if leaf is not None:
            leaf.setSelected(True)
            self.tree.setCurrentItem(leaf)
        self.tree.blockSignals(False)

    def _refresh_cross(self) -> None:
        """Rebuild Cross-Sample, then point its focused sample at the active sample so it
        follows the sidebar/tabs."""
        self.cross_module.refresh()
        self.cross_module.set_focused_sample(self.active_sample_id)

    @QtCore.Slot()
    def _on_committed(self) -> None:
        # Committing (an Update) may have changed a sample's identity and merged
        # samples, so the tabs' per-sample state follows the merges, then the sidebar is
        # redrawn and the current focus re-fanned out, so the analysis tabs repopulate
        # against the freshly committed parameters (without it the Γ-q²/D-c measurement
        # tables stay empty until a sidebar re-click), and Cross-Sample's pairable set is
        # rebuilt.
        # The loader's "…press Update" line is done with once the user has pressed it.
        self.statusBar().clearMessage()
        self._grouping_refresh()

    @QtCore.Slot()
    def _on_workspace_changed(self) -> None:
        """Something changed the workspace -> rebuild every panel that reads it.

        THE single refresh for a workspace mutation, and the reason it is one
        function: relocating trace membership to the sidebar left three actions
        refreshing the sidebar alone, so the Traces list and the Data tab went on
        showing state that no longer existed -- a trace missing from the plot list,
        a phantom row for a deleted one, and a stale mean count rate still wearing
        its "from the linked trace" dot. An action calls this rather than choosing
        panels for itself; there is no per-action list left to be incomplete.
        """
        self.cross_module.refresh()
        if self.current_item is None:
            for s in self.controller.samples():
                ids = list(s.dls_item_ids) + list(s.sls_item_ids)
                if s.solvent_reference_item_id:
                    ids.append(s.solvent_reference_item_id)
                if ids:
                    self._set_current(ids[0])
                    break
        # One sidebar refresh, after any auto-selection, instead of one before AND
        # one after (the marker is painted from self.current_item either way).
        self._refresh_sidebar()
        # The two panels that read trace state and are not the sidebar. Both are
        # idempotent, so an action that already refreshed one may still call this.
        self.utilities_module.refresh_traces()
        self.data_module.set_measurement(self.current_item)
        # The third panel that reads trace state: the Derived Intensity sub-tab lists
        # unattached traces, so a trace loaded, removed, attached or detached must
        # reach it too (idempotent, like the two above).
        self.sls_module.derived.show_active_sample(self.active_sample_id)

    # ------------------------------------------------------ sidebar scope ---
    @QtCore.Slot(int)
    def _on_tab_changed(self, index: int) -> None:
        """Adapt the sidebar to the active tab's scope."""
        # Tabs hold scroll-area wrappers and are reorderable, so resolve the active
        # module by the current WIDGET rather than assuming a fixed index order.
        w = self._module_by_wrapper.get(self.tabs.widget(index))
        # The global Settings tab needs no sample: disable the sidebar. (The Solvent
        # Explorer — also global — lives as a Utilities sub-tab; Utilities' sample-
        # scoped sidebar simply stays active while it is shown, harmlessly — the
        # Explorer ignores selection by design.)
        loading = w is not self.settings_module
        self.tree.setEnabled(loading)
        self.load_button.setEnabled(loading)
        self.load_sls_button.setEnabled(loading)
        self.load_trace_button.setEnabled(loading)
        if w is self.cross_module:
            # Deferred while a run is in flight: refresh() auto-selects labeled
            # Rg/Rh/Mw/A2 picks, which WRITES SampleResult fields the worker may
            # be reading — run it now, or once the current job completes. Then point
            # its focused sample at the active sample.
            run_when_idle(self._refresh_cross)
        if w is self.settings_module:
            self.sidebar_note.setText('Settings are global — no sample needed.')
        elif w is self.cross_module:
            self.sidebar_note.setText(
                'Cross-Sample is aggregate: tick samples to include in the views. '
                'Clicking a sample in the Workspace (or the in-tab dropdown) sets the '
                'focused sample here too.')
        else:
            self.sidebar_note.setText(
                'Load data, then click a sample or a run to work on it '
                'in every tab.')
        # Re-point the sidebar mirror at whichever tab is now active.
        self._apply_selection_mirror()

    # --------------------------------------------------------------- theme ---
    @staticmethod
    def _build_palette(dark: bool) -> QtGui.QPalette:
        """An EXPLICIT light or dark palette (never inherited from the OS), so the
        chosen theme overrides the system color scheme rather than tracking it."""
        pal = QtGui.QPalette()
        C = QtGui.QColor
        R = QtGui.QPalette.ColorRole
        G = QtGui.QPalette.ColorGroup
        if dark:
            base, alt, win, txt = C(35, 35, 38), C(45, 45, 48), C(53, 53, 53), C(220, 220, 220)
            disabled = C(120, 120, 120)
            mid, midlight, darkc = C(120, 120, 120), C(90, 90, 90), C(25, 25, 28)
        else:
            base, alt, win, txt = C(255, 255, 255), C(233, 233, 233), C(240, 240, 240), C(20, 20, 20)
            disabled = C(160, 160, 160)
            mid, midlight, darkc = C(150, 150, 150), C(200, 200, 200), C(120, 120, 120)
        pal.setColor(R.Window, win)
        pal.setColor(R.WindowText, txt)
        pal.setColor(R.Base, base)
        pal.setColor(R.AlternateBase, alt)
        pal.setColor(R.Text, txt)
        pal.setColor(R.Button, win)
        pal.setColor(R.ButtonText, txt)
        pal.setColor(R.ToolTipBase, base)
        pal.setColor(R.ToolTipText, txt)
        # Mid/Midlight/Dark were previously unset, so Fusion fell back to OS defaults
        # (e.g. a low-contrast mid-gray the "?" badge relied on). Set them per theme.
        pal.setColor(R.Mid, mid)
        pal.setColor(R.Midlight, midlight)
        pal.setColor(R.Dark, darkc)
        pal.setColor(R.Highlight, C(38, 110, 180))
        pal.setColor(R.HighlightedText, C(255, 255, 255))
        for role in (R.WindowText, R.Text, R.ButtonText):
            pal.setColor(G.Disabled, role, disabled)
        return pal

    def _apply_theme(self, theme: str) -> None:
        """Apply the theme globally (Fusion style + palette). 'light'/'dark' use an
        explicit palette that OVERRIDES the OS color scheme; 'system' follows it."""
        app = QtWidgets.QApplication.instance()
        if app is None:
            return
        app.setStyle('Fusion')
        # On Qt 6.8+ this forces the OS color scheme so even style-hint-aware
        # widgets honor the choice (and 'system' restores following the OS).
        hints = app.styleHints()
        if hasattr(hints, 'setColorScheme'):
            cs = QtCore.Qt.ColorScheme
            hints.setColorScheme({'light': cs.Light, 'dark': cs.Dark}.get(
                theme, cs.Unknown))
        if theme == 'dark':
            app.setPalette(self._build_palette(dark=True))
        elif theme == 'light':
            app.setPalette(self._build_palette(dark=False))
        else:  # 'system' — follow the OS / Qt default
            app.setPalette(app.style().standardPalette())
        # Deterministically re-apply token colors to themed labels + "?" badges (they
        # don't reliably auto-refresh from a stylesheet — see gui.theme.retheme).
        retheme(self)
        self._apply_plot_theme()
        self._applied_theme = (theme, self.controller.settings.plot_match_theme)

    def _apply_plot_theme(self) -> None:
        """Theme the ON-SCREEN plots to match the app theme when the user opted in and
        the theme is dark; otherwise keep them white (the default). Export always stays
        white (handled in the plot save path). rcParams drive future redraws; the
        one-shot walk re-themes canvases already on screen."""
        plot_dark = self.controller.settings.plot_match_theme and is_dark(self)
        set_onscreen_plot_theme(plot_dark)
        for canvas in self.findChildren(FigureCanvasQTAgg):
            apply_figure_theme(canvas.figure, plot_dark)
            canvas.draw_idle()

    # UI density -> point-size delta from the platform default.
    _DENSITY_DELTA = {'compact': -1, 'comfortable': 0, 'large': 2}
    # The platform-default base font size, captured ONCE per process (class-level, not
    # per-instance) before any density adjustment — so 'comfortable' == the untouched
    # default and compact/large are relative to it even if a second MainWindow is built.
    _base_font_pt: Optional[int] = None

    def _apply_ui_density(self) -> None:
        """Set the application-wide font size from the ui_density setting, relative to
        the platform default captured once at startup (so 'comfortable' leaves the
        default untouched). Applied app-wide via QApplication.setFont, at startup and on
        every settings Apply."""
        app = QtWidgets.QApplication.instance()
        if app is None:
            return
        font = app.font()
        if MainWindow._base_font_pt is None:
            pt = font.pointSize()
            MainWindow._base_font_pt = pt if pt > 0 else 9   # fallback for a pixel-size font
        delta = self._DENSITY_DELTA.get(self.controller.settings.ui_density, 0)
        font.setPointSize(max(6, MainWindow._base_font_pt + delta))
        app.setFont(font)

    # ---- last-session autosave / reopen ----
    @staticmethod
    def _managed_session_path() -> str:
        """The app-managed autosave file, beside settings.json (moves with the settings
        location — never a hard-coded/assumed drive path)."""
        from app.settings import SettingsState
        return str(SettingsState.default_path().parent / 'last_session.lsjson')

    @staticmethod
    def _is_same_file(a: Optional[str], b: Optional[str]) -> bool:
        """True if `a` and `b` name the same file on disk.

        The no-overwrite guard in `closeEvent` protects a filesystem WRITE, so it has to
        test file identity, not string equality: the two paths reach it by different
        routes -- one from `_managed_session_path()`, the other from a `settings.json`
        field the user may have hand-edited -- and the same file can be spelled with
        either slash, either case, a trailing separator, or relatively. A string compare
        misses all of those and overwrites the file we told the user we were keeping.

        `os.path.samefile` is the exact test but raises when either side is absent, and
        the guard must answer for paths that may not exist yet. So: try `samefile` first
        (it resolves hard links and junctions, which this repo does use), and fall back to
        a normalized textual comparison when either file is missing -- the case where
        there is nothing to destroy anyway.
        """
        if not a or not b:
            return False
        try:
            return os.path.samefile(a, b)
        except OSError:                            # either side absent / unreadable
            def _norm(p: str) -> str:
                return os.path.normcase(os.path.abspath(p)).rstrip('\\/')
            return _norm(a) == _norm(b)

    def _maybe_reopen_session(self) -> None:
        """On startup, restore the last auto-saved session when the setting is on and the
        file loads. Fail-soft: any problem leaves an empty workspace (Batch-4 empty-state).

        A session this build cannot READ is a different case from a corrupt one, and it is
        not allowed to be silent. The autosave file is the only persistence the program has
        (there is no File▸Open — `load_session`/`save_session` have one call site each,
        here and in `closeEvent`), so a refused session is the user's only copy of that
        work. It is recorded in `_refused_session_path` so that: (1) the user is ASKED at
        startup what to do with it, and (2) `closeEvent` will not overwrite that file
        unless they said it may. Refusing a file and then destroying it unasked would be
        worse than either alone; refusing it and never letting go is what the first version
        of this did, and it disabled the autosave permanently. See
        `_report_refused_session`.
        """
        s = self.controller.settings
        if not s.reopen_last_session:
            return
        path = s.last_session_path or self._managed_session_path()
        if not os.path.exists(path):
            return
        try:
            self.controller.load_session(path)
        except json.JSONDecodeError:
            # A DAMAGED file, not a rejected one. Listed BEFORE ValueError on purpose:
            # JSONDecodeError subclasses ValueError, so the refusal branch below would
            # otherwise swallow every corrupt file and announce it as a version mismatch --
            # and, worse, queue a modal dialog for it. Fail silently, as before.
            return
        except ValueError as exc:
            # The format/version refusal from Workspace.from_dict -- a session written by a
            # different build, not a damaged file. Keep it and say so; a session an earlier
            # build saved (`SessionRefused`) carries the report of what it held.
            self._refused_session_path = path
            self._refused_session_reason = str(exc)
            self._refused_session_report = (exc.report if isinstance(exc, SessionRefused)
                                            else '')
            self._refused_session_notice_pending = True
            return
        except Exception:                          # noqa: BLE001 — anything else: start empty
            return
        ids = list(self.controller.workspace.measurements.keys())
        self.current_item = ids[0] if ids else None
        if ids:                                    # over the empty window's 'Load data…'
            self.statusBar().showMessage(
                f'Reopened the last session: {len(ids)} run(s).')

    def _report_refused_session(self) -> None:
        """Tell the user their previous session could not be reopened, and let them decide
        what happens to the file.

        A plain notice was the first shape of this, and it left no way out: the file stays
        unreadable, so the notice returns on every launch and the autosave stays disabled
        for that path forever unless the user finds and deletes the file themselves
        (measured over three launches). Asking instead ends the loop — answering "no" lets
        the next exit write a current-version session, and the launch after that is silent.

        A question box with Yes and No, not nicer button labels: **Yes must be the
        non-destructive one**, since Yes is the default answer and what the Enter key does,
        and the question sentence therefore has to carry the meaning that the buttons
        cannot.

        A session an earlier build saved comes with a report of what it held, the files
        and the values to rebuild it from, which a static question box cannot carry; that
        one question is asked by `question_with_details`, the same buttons and default
        with the report as the box's detailed text.
        """
        path = self._refused_session_path
        if not (path and self._refused_session_notice_pending):
            return
        # Clear the ASKED-YET flag before the dialog, never the path: the path is the
        # no-overwrite guard, and the queued singleShot must not re-ask if anything else
        # spins the event loop while this dialog is up.
        self._refused_session_notice_pending = False
        title = 'Previous session not reopened'
        keep = ('Keep the previous session file?\n'
                '  Yes — keep it; this version will not auto-save over it.\n'
                '  No — let this version replace it when you quit.\n\n'
                f'  {path}')
        if self._refused_session_report:
            # The summary first, which file and why (the version it was saved as, in the
            # refusal's message); the report of what it held is the box's detailed text.
            text = (f'{os.path.basename(path)} could not be reopened. '
                    f'{self._refused_session_reason}\n\n'
                    f'Show Details… lists what it held: the files to load again and the '
                    f'values to type again.\n\n{keep}')
        else:
            text = (f'{self._refused_session_reason}\n\n'
                    f'This usually means the session was saved by a different version of '
                    f'the program. Your data files are unaffected — load them again to carry '
                    f'on.\n\n{keep}')
        if self._refused_session_report:
            resp = question_with_details(
                self, title, text, self._refused_session_report,
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.Yes)
        else:
            resp = QtWidgets.QMessageBox.question(
                self, title, text,
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.Yes)
        if resp != QtWidgets.QMessageBox.StandardButton.No:
            # Keep it; dismissing the box that carries the report answers Yes too
            # (`question_with_details` makes the default its escape button).
            return
        # Replace: drop the guard and nothing else. No unlink here -- closeEvent still
        # refuses to save an EMPTY workspace, so choosing this and quitting straight away
        # leaves the file untouched and asks again next launch. Nothing is destroyed until
        # there is something to put in its place.
        self._refused_session_path = None

    def closeEvent(self, event) -> None:
        """Auto-save the workspace on exit when reopen-last-session is on and there is
        data to save (never clobber the stored session with an empty one). Fail-soft —
        an autosave problem must never block closing.

        A background fit in flight does NOT skip the save: skipping would trade the whole
        session for the one in-flight result, silently. The residual this leaves: a
        dispatched fit writes result fields from the WORKER thread, so a save landing
        mid-write can persist a value beside the previous run's label or SE, and a
        concurrent dict insertion can raise inside `to_dict` -- caught below, leaving the
        previous file standing. Losing the whole session is the larger loss, and the save
        does not wait for the worker to go idle. The `measurements` half of the predicate
        is the documented empty-workspace intent: a workspace holding only count-rate
        traces is not auto-saved.
        """
        try:
            s = self.controller.settings
            if s.reopen_last_session and self.controller.workspace.measurements:
                path = self._managed_session_path()
                # Never overwrite a session this build REFUSED to read at startup, unless
                # the user said we may (_report_refused_session clears the path on "no").
                # The empty-workspace guard above does not cover it: the moment the user
                # loads anything, measurements is non-empty and this would destroy the only
                # copy of the work we just promised to preserve. The comparison identifies
                # FILES, not strings (_is_same_file): the two sides arrive by different
                # routes, so the same file can be spelled two ways and a string compare
                # would miss.
                if self._is_same_file(path, self._refused_session_path):
                    super().closeEvent(event)
                    return
                self.controller.save_session(path)
                s.last_session_path = path
                self.controller.settings.save()
        except Exception:                          # noqa: BLE001 — best effort on exit
            pass
        super().closeEvent(event)

    @QtCore.Slot(object)
    def _on_settings_applied(self, moved=None) -> None:
        """Settings changed: re-theme, re-palette, and re-seed the module controls
        whose field moved (`moved`, the field names; None from Restore defaults, every
        one); existing results are untouched. The palette applies to plots drawn
        afterwards (the Utilities trace re-renders here)."""
        s = self.controller.settings
        # The theme path re-runs only when its inputs moved, or under 'system', where
        # each Apply re-reads the OS colour scheme.
        if s.theme == 'system' or self._applied_theme != (s.theme, s.plot_match_theme):
            self._apply_theme(s.theme)
        self._apply_ui_density()                                # font size (5.5)
        set_palette(self.controller.settings.plot_palette)
        set_plot_units(self.controller.settings.plot_units)     # plot-axis units
        set_tooltips_enabled(self.controller.settings.show_tooltips)
        self._refresh_sidebar()      # re-pick tree marker colors for the new theme
        self.dls_module.reseed_from_settings(moved)
        self.sls_module.reseed_from_settings(moved)
        self.utilities_module.reseed_from_settings()
        # NB: the Solvent Explorer (a Utilities sub-tab) is intentionally NOT reseeded
        # here or by Utilities' reseed — default_solvent is a build-time seed ("seed,
        # never override"), so an unrelated Settings Apply must not yank the user's
        # active solvent/condition. It re-themes itself via its own changeEvent.
        self.cross_module.refresh()                             # redraw scaling axes
        self.sls_module.set_measurement(self.current_item)      # redraw SLS axes
        self.dls_module.set_measurement(self.current_item)      # redraw DLS overlays (new palette)
