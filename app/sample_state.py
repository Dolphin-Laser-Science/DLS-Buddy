"""
app/sample_state.py
===================

Per-sample user state the controller keeps beside the workspace: the SLS data mask
(`SLSMask`) with the key of a series that has no concentration (`SeriesId`, `SeriesKey`)
and the rows the controller reads it into (`SLSSeriesRow`, `SLSMaskEntry`, `SLSAngleEntry`,
with `mask_entry_state`, the two lists' one state rule),
the inputs a Γ-vs-q² or D-vs-c Run read (`DlsRunInputs`) and the Mode Map's
picked families and recorded mode sets (`ModeFamilyPicks` through `RecordedModeSet`), with
the session conversions they carry; `BlankSwitch`, the plan a removal's, a merge's or a
move's confirm is built from for a series whose solvent blank the gesture would change;
`SampleAsk`, what a merge's or a move's confirm asks about; and `rekey_entries`, the one
rule an entry keyed by a sample id follows that sample into another. Also the small
rules that state is read by: when two angles or concentrations are one to the mask, the
solvent-value provenance a run built from other runs carries, and the identity a DDLS
pair is refused on. The controller imports them. Qt-free (invariant 5).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass, field
from typing import (Any, Dict, FrozenSet, List, Mapping, MutableMapping, NamedTuple,
                    Optional, Sequence, Tuple, Union)

from app.analysis_region import RegionState
from core.data_models import round_angle_for_identity, round_concentration_for_identity
from core.workspace import notes_from_json, notes_to_json, VENDOR_SOLVENT_RECORD_KEYS
from core.sample import Tag, run_condition
from core.notes import Note
from analysis.dls import DEFAULT_AMPLITUDE_FLOOR, MIN_DECAY_COMPLETENESS
from analysis.dls.angular import gamma_q2_identity


def rekey_entries(table: MutableMapping, old, new, pos: Optional[int], *,
                  fresh_target: bool = False) -> None:
    """Move every entry of `table` keyed by the sample id `old` to the same key naming
    `new`, in place: `pos` is where the sample id sits in a tuple key, None when the key
    is the sample id itself. A key already present under `new` keeps its entry and the
    moving one is dropped: the target's state wins a collision, the direction of every
    per-sample store a merge carries. `fresh_target` is for a `new` that did not exist
    before the carry, in a table nothing prunes when a sample goes (the GUI's per-sample
    dicts): an entry already naming `new` is a removed sample's, so it is dropped first
    and the moving one takes its place. The values are moved as they are, never read."""
    def names(sid, key) -> bool:
        if pos is None:
            return key == sid
        return isinstance(key, tuple) and len(key) > pos and key[pos] == sid

    if fresh_target:
        for key in [k for k in list(table) if names(new, k)]:
            del table[key]
    for key in [k for k in list(table) if names(old, k)]:
        moved = new if pos is None else (*key[:pos], new, *key[pos + 1:])
        value = table.pop(key)
        if moved not in table:
            table[moved] = value


# ===========================================================================
# Per-sample SLS data mask
# ===========================================================================

def _close(a: float, b: float, rel: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    """Tolerant float match for angles/concentrations (they originate from the
    same parsed values, but compare with a tolerance to be safe)."""
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def _same_angle(a: float, b: float) -> bool:
    """Two angles (degrees) are one angle to the SLS mask exactly when they are one to the
    fits: by `core.data_models.round_angle_for_identity`, the one angle identity."""
    return round_angle_for_identity(a) == round_angle_for_identity(b)


def _same_concentration(a: float, b: float) -> bool:
    """Two concentrations (g/mL) are one to the SLS mask exactly when they are one to the
    fits: by `core.data_models.round_concentration_for_identity`."""
    return round_concentration_for_identity(a) == round_concentration_for_identity(b)


@dataclass(frozen=True)
class SeriesId:
    """The key of an SLS series that has no concentration entered: its item id.

    Every other series is keyed by its concentration. Two series without one cannot
    share that key, since their unknown concentrations may differ, and a missing
    concentration is never the blank (c == 0), so each such series is keyed by the
    measurement it is. Frozen, so it compares and hashes by the id and can key a stored
    result or a dict entry."""
    item_id: str


#: The key of one SLS series on a single-concentration path and in the mask: a float is
#: the series' concentration in g/mL, the key of every series that has one; a `SeriesId`
#: is a series with no concentration entered.
SeriesKey = Union[float, SeriesId]


class SLSSeriesRow(NamedTuple):
    """One SLS series of a (sample, fraction) as `Controller.sls_series_rows` lists it, in
    the order `run_rayleigh` returns its results: its key (`SeriesKey`, the concentration
    or its `SeriesId`), its item id, and whether the SLS fits read it."""
    key: SeriesKey
    item_id: str
    read: bool


def mask_entry_state(clicked: Sequence[bool]) -> str:
    """The state of an entry of the SLS tab's Data Mask lists that the fits read, from
    whether a click on the plot hides each point counted under it (`clicked`, one flag per
    point): 'shown' when none is hidden or none is counted, 'hidden' when every one is,
    'partly' when some are. The one rule of both lists, which show 'shown' ticked,
    'partly' partly ticked and 'hidden' unticked."""
    if not any(clicked):
        return 'shown'
    return 'hidden' if all(clicked) else 'partly'


class SLSMaskEntry(NamedTuple):
    """One entry of the SLS tab's Concentrations list, as `Controller.sls_mask_entries`
    lists them. `key` is what its tick writes (`Controller.show_series`): a concentration
    for a concentration that holds one series and that the data model accepts, else the
    series' `SeriesId` (a concentration holding several series, one the data model refuses,
    or none entered). `concentration` is the entered value in g/mL, None for a series with
    none; `name` is the series' name, None for an entry of a concentration holding one
    series. `state` is 'hidden' while the SLS fits do not read its series, and otherwise
    reads the series' points at the angles the Angles list leaves (`mask_entry_state`):
    'shown' while no click on the plot hides one, 'partly' while clicks hide some, 'hidden'
    when they hide all."""
    key: SeriesKey
    concentration: Optional[float]
    name: Optional[str]
    state: str


class SLSAngleEntry(NamedTuple):
    """One entry of the SLS tab's Angles list, as `Controller.sls_angle_entries` lists
    them. `angle` is what its tick writes (`Controller.show_angle`), in degrees; `state` is
    'hidden' when the angle is hidden whole, and otherwise reads the points at the angle of
    the series the fits read (`mask_entry_state`): 'shown' while no click on the plot hides
    one, 'partly' while clicks hide some, 'hidden' when they hide all."""
    angle: float
    state: str


@dataclass
class SLSMask:
    """A non-destructive SLS data mask for one sample: hidden whole angles, whole
    series, and individual (series, angle) points. Applied as exclusions before
    analysis; the loaded data is never altered. Persisted in the session so masking
    decisions survive a save/reload.

    A series with a concentration is keyed by it (`masked_concentrations`,
    `masked_points`); a series without one is keyed by its item id (`masked_series`,
    `masked_series_points`), never matched against a concentration. `is_series_masked`,
    `is_point_masked` and `is_masked` take either key (`SeriesKey`). Every series, with a
    concentration or without one, can also be hidden whole by its own tick, its item id in
    `masked_series`; `hides_series` answers for one series by both routes. An angle matches
    by the one angle identity and a concentration by the one concentration identity
    (`_same_angle`, `_same_concentration`), so the mask hides what the fits group as one.
    """
    masked_angles: set = field(default_factory=set)
    masked_concentrations: set = field(default_factory=set)
    masked_points: set = field(default_factory=set)   # {(concentration, angle)}
    # {item_id}: series hidden by their own tick, with or without a concentration
    masked_series: set = field(default_factory=set)
    masked_series_points: set = field(default_factory=set)   # {(item_id, angle)}

    def is_empty(self) -> bool:
        return not (self.masked_angles or self.masked_concentrations
                    or self.masked_points or self.masked_series
                    or self.masked_series_points)

    def is_concentration_masked(self, c: float) -> bool:
        return any(_same_concentration(c, mc) for mc in self.masked_concentrations)

    def is_angle_masked(self, angle: float) -> bool:
        return any(_same_angle(angle, ma) for ma in self.masked_angles)

    def is_series_masked(self, key: SeriesKey) -> bool:
        """True if the key is hidden whole, for every series at it: a concentration hidden
        whole, or the one series a `SeriesId` names, by its item id. A series with a
        concentration can also be hidden alone by its own tick, which this does not see:
        `hides_series` answers for one series."""
        if isinstance(key, SeriesId):
            return key.item_id in self.masked_series
        return self.is_concentration_masked(key)

    def hides_series(self, key: Optional[SeriesKey], item_id: str) -> bool:
        """True if the mask hides the one series `item_id` whole: by its own tick (its item
        id in `masked_series`, written for any series, with or without a concentration), or
        by its key (`is_series_masked`). `key` is the series' key; None, an entered
        concentration the data model refuses, tests the item id alone."""
        if item_id in self.masked_series:
            return True
        return key is not None and self.is_series_masked(key)

    def is_point_masked(self, key: SeriesKey, angle: float) -> bool:
        """True if the one (series, angle) point is hidden, keyed as `is_series_masked`."""
        if isinstance(key, SeriesId):
            return any(pid == key.item_id and _same_angle(angle, pa)
                       for (pid, pa) in self.masked_series_points)
        return any(_same_concentration(key, pc) and _same_angle(angle, pa)
                   for (pc, pa) in self.masked_points)

    def is_masked(self, key: SeriesKey, angle: float) -> bool:
        """True if this (series, angle) datum is excluded by the mask at the key: its angle,
        its series hidden whole as `is_series_masked` sees it, or its point. A series with
        a concentration hidden alone by its own tick is `hides_series`'s to answer."""
        return (self.is_angle_masked(angle) or self.is_series_masked(key)
                or self.is_point_masked(key, angle))

    def to_dict(self) -> Dict[str, Any]:
        return {
            'masked_angles': sorted(self.masked_angles),
            'masked_concentrations': sorted(self.masked_concentrations),
            'masked_points': [list(p) for p in sorted(self.masked_points)],
            'masked_series': sorted(self.masked_series),
            'masked_series_points': [list(p) for p in sorted(self.masked_series_points)],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'SLSMask':
        return cls(
            masked_angles=set(d.get('masked_angles', [])),
            masked_concentrations=set(d.get('masked_concentrations', [])),
            masked_points={tuple(p) for p in d.get('masked_points', [])},
            # A saved mask without the series keys hides nothing by item id.
            masked_series=set(d.get('masked_series', [])),
            masked_series_points={tuple(p) for p in d.get('masked_series_points', [])},
        )


# ===========================================================================
# The inputs a Γ-vs-q² or D-vs-c Run read
# ===========================================================================

@dataclass(frozen=True)
class DlsRunInputs:
    """What a successful Γ-vs-q² or D-vs-c Run read beyond the committed params and the
    Settings, kept per (pooled kind, sample, fraction) so the same line can be fitted again
    after its result is gone: a session reload, or a Settings switch that took the run.

    `ticked` is the set the Run was asked to fit (its `include_ids`), None when it was asked
    for every eligible run; `region` the analysis region it read, None with the box
    unticked, kept whole so that only a touched part reaches a re-derivation, as at the Run
    (`RegionState.window` / `span`); `fitted` the runs it fitted; `stamp_digest` the
    `digest` of the freshness stamp it stored. The candidate builder re-derives the line
    only while the same stamp, taken now, has the same digest, so a committed edit or a
    Settings change since the Run leaves it as stale as the stored run would be. `line` is
    the line of rates a Γ-vs-q² Run reported D from (`core.data_models.RATE_LINES`),
    so the line re-derived is the fit that was run; it is not in the stamp, since it is
    the tab's input, as the region is. A D-vs-c Run, whose line has no such switch,
    keeps 'origin', which nothing reads.

    User state, like a mask: saved with the session and carried by a pure re-key; kept by
    the estimator clear, which keeps the run drawn, and dropped with the run and its Summary
    row by a clear that takes them."""
    ticked: Optional[FrozenSet[str]]
    region: Optional[RegionState]
    fitted: Tuple[str, ...]
    stamp_digest: str
    line: str = 'origin'

    @staticmethod
    def digest(stamp) -> str:
        """SHA-256 of `repr(stamp)`, the stamp's text: the form a session file can hold.
        A stamp built from the same committed params and Settings has the same text after
        a save and reload, every value being a float, int, string, None or a flat list.
        One that comes back as another type (a numpy float) has another text, so its run
        reads as stale: the builder re-derives its default, never a different line."""
        return hashlib.sha256(repr(stamp).encode('utf-8')).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            'ticked': None if self.ticked is None else sorted(self.ticked),
            'region': None if self.region is None else dataclasses.asdict(self.region),
            'fitted': list(self.fitted),
            'stamp_digest': self.stamp_digest,
            'line': self.line,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'DlsRunInputs':
        ticked = d.get('ticked')
        region = d.get('region')
        known = {f.name for f in dataclasses.fields(RegionState)}
        return cls(
            ticked=None if ticked is None else frozenset(ticked),
            region=(None if region is None else
                    RegionState(**{k: v for k, v in region.items() if k in known})),
            fitted=tuple(d.get('fitted', ())),
            stamp_digest=d.get('stamp_digest', ''),
            # Absent-tolerant: inputs saved before the switch existed were read by a Run
            # that fitted the line through the origin, the only line there was.
            line=d.get('line', 'origin'),
        )


@dataclass
class BlankSwitch:
    """One surviving SLS series whose solvent blank a removal, a merge or a move would
    change, or a re-derivation did.

    Planned by `Controller.blank_switches_on_removal`, `Controller.blank_switches_on_merge`
    and `Controller.blank_switches_on_move` before the act, recorded by
    `Controller.derive_static_points` after its own, and composed by
    `Controller.blank_switch_message`. The labels are the roster-unique `blank_labels`
    entries, each blank named against the roster it sits on while the confirm is read
    (a re-derivation's: its roster before the act, and after it for the blank it ends on).
    `from_item_id` and `from_label` are None when the series had no blank, which a merge,
    a move or a re-derivation can give it and a removal cannot; `to_item_id` and
    `to_label` are None when no blank remains; `to_source` is the resolver's tag after the
    act ('user' / 'auto:sources' / 'auto:same-file' / 'auto:sample' / 'auto:average',
    `core.workspace.resolve_series_blank`'s). An averaging of SLS series reports the
    switches it made too (`Controller.average_sls_series`).
    """
    item_id: str
    series_name: str
    from_item_id: Optional[str]
    from_label: Optional[str]
    to_item_id: Optional[str]
    to_label: Optional[str]
    to_source: str


@dataclass
class SampleAsk:
    """What the confirm before a merge or a move asks about, planned before the act by the
    same computation the act runs: the stored values a merge would drop (`losses`, each a
    `core.workspace.MergeLoss`: a deliberate-tier result, a per-sample calibration, or a
    sample field the target holds differently) and the series whose solvent blank the
    gesture would switch (`blank_switches`, as `BlankSwitch`). Returned by
    `Controller.merge_ask`, `Controller.move_ask` and `Controller.commit_merge_ask`; a move
    drops nothing, so its `losses` is empty. The confirm asks when either list holds
    anything, and Cancel applies nothing."""
    losses: List[Any]
    blank_switches: List[BlankSwitch]


@dataclass
class ModeFamilyPicks:
    """One user-picked mode family on a sample's mode map.

    `picks` is VALUE-keyed -- {(angle_deg, gamma_s_inv)} -- never a grid or
    point index, since a pick is a snapshot of the values picked, never a live
    view of the map: membership tests go
    through `_close` on BOTH coordinates, so a re-extraction that moves a
    mode's decay rate ORPHANS the pick (it matches nothing, which the family
    fit notes) rather than silently re-aiming it at a different mode.

    `polarization_state` is the state this family is bound to ('VV' | 'VH' |
    None = the one unpolarized class), fixed by its first pick: the mode map
    facets by polarization (doctrine rule 1), so a family can never span
    states. Because None is a REAL member of that closed set, binding is
    carried by the explicit `bound` flag, never inferred from the state field
    -- `x is not None` was unarmed for exactly the member spelled None.
    `role` designates the family for the
    fast/slow amplitude report ('' | 'fast' | 'slow') -- a display
    designation, not data.
    """
    label: str
    picks: set = field(default_factory=set)     # {(angle_deg, gamma_s_inv)}
    polarization_state: Optional[str] = None
    role: str = ''                              # '' | 'fast' | 'slow'
    bound: bool = False                         # True once the first pick fixed the state

    def is_empty(self) -> bool:
        return not self.picks

    def has_pick(self, angle_deg: float, gamma_s_inv: float) -> bool:
        return any(_close(angle_deg, pa) and _close(gamma_s_inv, pg)
                   for (pa, pg) in self.picks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'label': self.label,
            'picks': [list(p) for p in sorted(self.picks)],
            'polarization_state': self.polarization_state,
            'role': self.role,
            'bound': self.bound,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'ModeFamilyPicks':
        picks = {tuple(p) for p in d.get('picks', [])}
        return cls(
            label=d.get('label', ''),
            picks=picks,
            polarization_state=d.get('polarization_state'),
            role=d.get('role', ''),
            # Absent-tolerant legacy inference: a pre-`bound` session's family
            # with picks WAS bound (binding happens at first pick), so infer it
            # from the picks rather than defaulting a loaded family to unbound
            # -- which would make it match nothing forever.
            bound=bool(d.get('bound', bool(picks))),
        )


@dataclass
class ModeMapPicks:
    """Every mode family the user has picked on one (sample, fraction) map.

    `families` is ordered (creation order = the stable colour/marker index the
    GUI assigns). `source_method` records which extraction source the picks
    were made against -- provenance, not a filter.

    `manual_bounds` is per-run user state for the DISTRIBUTION sources:
    item_id -> [(lo_rh_nm, hi_rh_nm), ...] integration intervals replacing the
    automatic lobe split for that run (validated at set time; recorded on the
    extracted points as 'manual' provenance). Ignored by the parametric
    'double' source, whose amplitudes come from the model.

    `line` is the map's one choice of the line every family's D is read from
    (`core.data_models.RATE_LINES`), set by the user's switch and never moved by a
    Settings change after it; None until then, when every family fit reads the Settings
    seed in force at that fit (`Controller.mode_map_line`).
    """
    families: list = field(default_factory=list)    # List[ModeFamilyPicks]
    source_method: str = 'double'
    manual_bounds: dict = field(default_factory=dict)   # item_id -> [(lo, hi), ...]
    line: Optional[str] = None

    def is_empty(self) -> bool:
        return not (self.families or self.manual_bounds)

    def family(self, label: str) -> Optional[ModeFamilyPicks]:
        for f in self.families:
            if f.label == label:
                return f
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'families': [f.to_dict() for f in self.families],
            'source_method': self.source_method,
            'manual_bounds': {iid: [list(b) for b in bs]
                              for iid, bs in self.manual_bounds.items()},
            'line': self.line,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'ModeMapPicks':
        return cls(
            families=[ModeFamilyPicks.from_dict(f)
                      for f in d.get('families', [])],
            source_method=d.get('source_method', 'double'),
            manual_bounds={iid: [tuple(b) for b in bs]
                           for iid, bs in d.get('manual_bounds', {}).items()},
            # Absent-tolerant: a map saved before the switch existed had its families
            # fitted through the origin, the only line there was, so it reads as set there.
            # A null is a map whose switch the user had not set, which stays unset.
            line=d.get('line', 'origin'),
        )


def _nan_to_none(x: Optional[float]) -> Optional[float]:
    """JSON-safe float: the session writer sanitizes non-finite floats to null
    anyway (allow_nan=False), so serialize NaN as None deliberately rather than
    relying on the sanitizer, and read None back as NaN."""
    return None if (x is None or not math.isfinite(x)) else float(x)


def _none_to_nan(x: Optional[float]) -> float:
    return float('nan') if x is None else float(x)


@dataclass(frozen=True)
class RecordedModePoint:
    """One amplitude datum of one recorded mode -- a snapshot, never live state.

    Frozen, so the structure enforces the snapshot rule (a recorded mode set is a
    snapshot with its provenance, never a live view, and re-deriving it is the
    user's deliberate act): recording copies the VALUES off the mode map at record
    time -- amplitude, decay rate, the source run's committed concentration, the inversion's
    regularization, size grid and residual weighting, the integration
    bounds and the leading lag channels the map skipped -- so a later
    re-fit, re-pick or parameter edit cannot re-aim what a partition already
    consumed. `item_id`
    is provenance and MAY dangle after the source run is deleted; the snapshot
    survives and its provenance line says so (never cascade-deleted).
    """
    angle_deg: float
    gamma_s_inv: float
    amplitude_fraction: float
    concentration_g_per_mL: Optional[float]   # the run's committed value at record time
    item_id: str
    low_amplitude: bool
    amplitude_floor: float
    # The lag-window verdict, snapshotted with everything else (see ModePoint). A session
    # written before this flag existed reads back `decay_incomplete=False` with a NaN
    # completeness -- unflagged because no verdict was ever reached on it, not because one
    # was reached and passed. NaN is what the criterion itself returns for "unanswerable".
    decay_incomplete: bool = False
    decay_completeness: float = float('nan')
    min_decay_completeness: float = MIN_DECAY_COMPLETENESS
    # The grid-end verdict (`ModePoint.grid_end`), snapshotted with everything else. A
    # session written before it existed reads back False: no verdict was reached on it.
    grid_end: bool = False
    alpha: Optional[float] = None              # CONTIN regularization (None otherwise)
    alpha_selection_method: str = ''           # 'gcv'|'lcurve'|'ftest'|'user'|''
    # The robust-GCV gamma beside a 'gcv' token ('gcv' names a family, so the pair is the
    # provenance). None when the selector was not GCV, and on a session written before the
    # field existed -- "this record names no gamma", not a claim about which functional ran.
    gcv_gamma: Optional[float] = None
    rh_min_nm: float = float('nan')            # the size grid the inversion ran on
    rh_max_nm: float = float('nan')
    n_grid: int = 0
    # Which residual weight built the inversion these amplitudes came from, and what that
    # weight read (`ModePoint`'s three, snapshotted with everything else). A session
    # written before they existed reads back '' on all three -- "this record names no
    # weighting form", which is the truth about it, not a claim that the older weight ran.
    weighting: str = ''
    sample_time_provenance: str = ''           # 'instrument' | 'axis' | ''
    run_duration_form: str = ''                # 'finite' | 'infinite' | ''
    bounds_lo_rh_nm: float = float('nan')      # integration lobe (distribution sources)
    bounds_hi_rh_nm: float = float('nan')
    bounds_source: str = ''                    # 'auto' | 'manual' | ''
    # The mode's POSITION (`ModePoint`'s two, snapshotted with everything else): a
    # distribution lobe's geometric mean, the Gamma every derived quantity reads; the
    # node `gamma_s_inv` above stays the identity. A session written before they existed
    # reads back NaN on both, and `plotted_gamma_s_inv` then reads the node -- which is
    # what that record held.
    mean_gamma_s_inv: float = float('nan')
    mean_rh_nm: float = float('nan')
    # The leading lag channels the point's map was extracted without
    # (`ModeMapRun.skip_initial_channels`), copied off the map, never off Settings, which
    # can move after the map ran. None on a session written before the field existed, and
    # on a map assembled without it -- "this record names none".
    skip_initial_channels: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'angle_deg': self.angle_deg,
            'gamma_s_inv': self.gamma_s_inv,
            'amplitude_fraction': self.amplitude_fraction,
            'concentration_g_per_mL': self.concentration_g_per_mL,
            'item_id': self.item_id,
            'low_amplitude': self.low_amplitude,
            'amplitude_floor': self.amplitude_floor,
            'decay_incomplete': self.decay_incomplete,
            'decay_completeness': _nan_to_none(self.decay_completeness),
            'min_decay_completeness': self.min_decay_completeness,
            'grid_end': self.grid_end,
            'alpha': self.alpha,
            'alpha_selection_method': self.alpha_selection_method,
            'gcv_gamma': self.gcv_gamma,
            'rh_min_nm': _nan_to_none(self.rh_min_nm),
            'rh_max_nm': _nan_to_none(self.rh_max_nm),
            'n_grid': self.n_grid,
            'weighting': self.weighting,
            'sample_time_provenance': self.sample_time_provenance,
            'run_duration_form': self.run_duration_form,
            'bounds_lo_rh_nm': _nan_to_none(self.bounds_lo_rh_nm),
            'bounds_hi_rh_nm': _nan_to_none(self.bounds_hi_rh_nm),
            'bounds_source': self.bounds_source,
            'mean_gamma_s_inv': _nan_to_none(self.mean_gamma_s_inv),
            'mean_rh_nm': _nan_to_none(self.mean_rh_nm),
            'skip_initial_channels': self.skip_initial_channels,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'RecordedModePoint':
        return cls(
            angle_deg=float(d['angle_deg']),
            gamma_s_inv=float(d['gamma_s_inv']),
            amplitude_fraction=float(d['amplitude_fraction']),
            concentration_g_per_mL=d.get('concentration_g_per_mL'),
            item_id=d.get('item_id', ''),
            low_amplitude=bool(d.get('low_amplitude', False)),
            # The engine's own floor, never a second copy of it: a session written
            # before the field existed reloads at the floor the extraction used.
            amplitude_floor=float(d.get('amplitude_floor', DEFAULT_AMPLITUDE_FLOOR)),
            decay_incomplete=bool(d.get('decay_incomplete', False)),
            decay_completeness=_none_to_nan(d.get('decay_completeness')),
            min_decay_completeness=float(
                d.get('min_decay_completeness', MIN_DECAY_COMPLETENESS)),
            grid_end=bool(d.get('grid_end', False)),
            alpha=d.get('alpha'),
            alpha_selection_method=d.get('alpha_selection_method', ''),
            gcv_gamma=d.get('gcv_gamma'),
            rh_min_nm=_none_to_nan(d.get('rh_min_nm')),
            rh_max_nm=_none_to_nan(d.get('rh_max_nm')),
            n_grid=int(d.get('n_grid', 0)),
            weighting=d.get('weighting', ''),
            sample_time_provenance=d.get('sample_time_provenance', ''),
            run_duration_form=d.get('run_duration_form', ''),
            bounds_lo_rh_nm=_none_to_nan(d.get('bounds_lo_rh_nm')),
            bounds_hi_rh_nm=_none_to_nan(d.get('bounds_hi_rh_nm')),
            bounds_source=d.get('bounds_source', ''),
            mean_gamma_s_inv=_none_to_nan(d.get('mean_gamma_s_inv')),
            mean_rh_nm=_none_to_nan(d.get('mean_rh_nm')),
            skip_initial_channels=d.get('skip_initial_channels'),
        )


@dataclass(frozen=True)
class RecordedMode:
    """One mode family inside a recorded set: label, role, frozen points."""
    label: str
    role: str                                  # '' | 'fast' | 'slow' (copied at record time)
    points: Tuple[RecordedModePoint, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {'label': self.label, 'role': self.role,
                'points': [p.to_dict() for p in self.points]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'RecordedMode':
        return cls(label=d.get('label', ''), role=d.get('role', ''),
                   points=tuple(RecordedModePoint.from_dict(p)
                                for p in d.get('points', [])))


@dataclass(frozen=True)
class RecordedModeSet:
    """A recorded mode decomposition -- the snapshot the SLS side consumes
    read-only, a snapshot with its provenance rather than a live view (the DLS side
    owns mode definition; this object is what crosses the tab boundary).

    It never auto-tracks upstream changes: re-running a fit or editing a mask
    does not touch it, and re-recording is a deliberate user action producing
    a NEW entry. `sample_id`/`fraction` are deliberately NOT inside -- the
    store key is their single home (the SLSMask precedent), so a merge's
    carry cannot leave a stale copy disagreeing with the key.
    """
    set_id: str                                # unique, never reused
    label: str
    source_method: str                         # 'double' | 'contin' | 'nnls'
    polarization_state: Optional[str]          # ONE state (record refuses a mix)
    recorded: str                              # ISO-8601 date string, stamped at record
    modes: Tuple[RecordedMode, ...]
    # The record's notes (`core.notes.Note`): a family that matched no point, points
    # without a concentration, the map's region.
    notes: Tuple[Note, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            'set_id': self.set_id, 'label': self.label,
            'source_method': self.source_method,
            'polarization_state': self.polarization_state,
            'recorded': self.recorded,
            'modes': [m.to_dict() for m in self.modes],
            'notes': notes_to_json(self.notes),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'RecordedModeSet':
        return cls(
            set_id=d.get('set_id', ''),
            label=d.get('label', ''),
            source_method=d.get('source_method', 'double'),
            polarization_state=d.get('polarization_state'),
            recorded=d.get('recorded', ''),
            modes=tuple(RecordedMode.from_dict(m) for m in d.get('modes', [])),
            notes=notes_from_json(d.get('notes', [])),
        )


def _carry_solvent_provenance(values: Mapping[str, Any], sources, fields
                              ) -> Tuple[Dict[str, Tag], Dict[str, Any]]:
    """The tag and the file's record a run built from other runs carries for each solvent
    field in `fields` (run fields with a file record, `VENDOR_SOLVENT_RECORD_KEYS`):
    `values` holds the value the new run takes for each and its solvent, temperature and
    wavelength, `sources` the runs it was built from (`core.workspace.LoadedMeasurement`).
    Each is taken from the sources whose committed value it holds. Their tag is carried
    when they agree on it, keeping the condition its value was computed for; when their
    tags share one origin but not one condition (runs from two temperature buckets moved
    into one sample), that origin is carried at the new run's own condition, the one
    `add_loaded` tags its other values with (`core.sample.run_condition`); otherwise the
    caller's own origin tags it. So the new run's stored value says where it came from as
    its runs' do; like theirs, it composes only while the solvent is one the library does
    not carry (`core.sample.library_supplies`). A record must be what every such run's file
    said.
    Returns `(tags, records)`, keyed as a run's tags and records."""
    tags: Dict[str, Tag] = {}
    records: Dict[str, Any] = {}
    condition = run_condition(values.get('solvent_name'), values.get('temperature_K'),
                              values.get('wavelength_nm'))
    for field_name in fields:
        took = [lm for lm in sources
                if lm.committed_params.get(field_name) == values.get(field_name)]
        said_tags = {lm.committed_tags.get(field_name) for lm in took}
        if len(said_tags) == 1 and None not in said_tags:
            tags[field_name] = said_tags.pop()
        elif None not in said_tags and len({t.origin for t in said_tags}) == 1:
            tags[field_name] = Tag(next(iter(said_tags)).origin, condition)
        key = VENDOR_SOLVENT_RECORD_KEYS[field_name]
        said = {lm.records.get(key) for lm in took}
        if len(said) == 1 and None not in said:
            records[key] = said.pop()
    return tags, records


def _ddls_identity(m):
    """The identity DDLS refuses a pair set on (`Controller.run_ddls`): Γ vs q²'s whole
    sample key, with the Mw fraction beside it, since fractions are analysed apart."""
    return (gamma_q2_identity(m), m.mw_fraction)
