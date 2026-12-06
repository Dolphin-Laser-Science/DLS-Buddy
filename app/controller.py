"""
app/controller.py
=================

The controller: the framework-agnostic layer between the (future) GUI and the
analysis engine. It owns the `Workspace`, mediates parameter edits with
commit/working semantics, orchestrates analysis runs, and reads/writes session
files. It imports the engine (that is its job); it imports NOTHING from any GUI
toolkit, so the same controller works under PySide6, under a script, or in tests.

Why this layer exists
---------------------
The architectural invariant is that no analysis logic lives in the GUI. The
controller is how that is enforced: widgets call controller methods like
`run_zimm(sample_id)` and display what comes back; they never call the engine
directly. Keeping the controller pure-Python also means the GUI framework can be
swapped later by rewriting only the widget shell.

Commit / working model
----------------------
Each run holds its own fields, and each sample its identity and properties
(`core.sample`), in a working tier (what the user is editing) and a committed tier
(what analysis composes the engine's measurement from). The controller exposes:
  - set_param / set_sample_property   : edit a run's or a sample's working tier
    (edit_param routes one field to its owner, for a script or a test)
  - set_calibration_field             : edit the working calibration
  - is_dirty / dirty_keys             : has anything changed since the last commit?
  - commit                            : adopt working -> committed; a sample whose new
                                        full identity collides with another's merges
                                        into it
  - discard                           : drop every pending edit (working <- committed)
  - clear_sample                      : blank a sample's properties (kept in working)
Grouping is the user's: a load groups only by what its files state, so a run joins a
sample whose identity matches it when it is loaded, any such sample on a full stated
identity and only one its own load made on a partial one (`add_loaded`); it moves only by
`move_runs`, and two samples become one only by `merge_samples` or an identity edit that
collides onto a full identity. Analysis always runs on committed values, so a half-edited
table never silently changes a result. The GUI highlights dirty fields and shows a
pending-update indicator from these queries; the analysis itself only runs on commit.

Threading
---------
Enabled (2026-07): the GUI dispatches every heavy `run_*` call to a single worker
thread via `gui/worker.py`, so a CONTIN sweep / DDLS Monte-Carlo / replicate
average no longer freezes the window. The controller itself stays thread-agnostic
and Qt-free — each expensive call is one method with no widget interaction — and
the GUI enforces one analysis in flight at a time (it never reads the mutated
result state until the worker hands it back on the main thread).

Change history
--------------
2026-06-13  controller.py v1: workspace management, commit/working parameter
            state, calibration state, DLS + SLS analysis orchestration, JSON
            session save/load (self-contained + reload-from-source).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import tempfile
from typing import (AbstractSet, Any, Callable, Dict, Iterable, List, Optional, Sequence,
                    Set, Tuple)

import numpy as np

from core.workspace import (
    Workspace, LoadedMeasurement, MergeLoss, MergePlan, Sample, SampleRhRow,
    replicate_rh_key, replicate_source_method, replicate_source_set,
    POOLED_LINE_KINDS, RESULT_QUANTITIES, RESULT_VALUE_FIELDS, RESULT_QUANTITY_TITLES,
    reset_result_quantity, set_result_key, result_key_matches, mode_family_source_set,
    IDENTITY_NAME_KEYS, sample_group_key, identity_is_full, LoadScope, absent,
    composed_fields, library_supplied_value,
)
from core.sample import (IDENTITY_FIELDS, RECORD_KEYS, RUN_FIELDS, SAMPLE_FIELDS,
                         SAMPLE_OFFERS_KEY, LibrarySupply, LibraryValue, SampleView, RunView,
                         Offer, Tag, check_tag, owner_of, run_condition, sample_condition)
from core.naming import measurement_display_name, sample_display_name
from core.notes import (Note,
                        has_note)
from core.data_models import normalize_chain_type
from physics import solvents as solvents_lib
from app.settings import SettingsState
from app.calibration import CalibrationState
from app.sample_state import (DlsRunInputs, ModeMapPicks,
                              RecordedModeSet, SampleAsk,
                              SLSMask, _ddls_identity)
from app.session_json import _json_restore, _json_sanitize
from app.result_store import ResultStore, ShownRun, _is_stored_fit_source_id
from app.fit_requirements import _composed_values, _distinct_wavelengths
from app.result_notes import (_input_flagged, _row_suffix, _pooled_points_dependent,
                              _REGRESSION_SE_FIELDS, _withhold_regression_ses)
from analysis import dls as dls_engine
from analysis.dls.angular import conc_extrap_identity, gamma_q2_identity
from app.controller_dls import _DLSOrchestration
from app.controller_mode_map import _ModeMap
from app.controller_replicates import _ReplicateAveraging
from app.controller_sls import _SLSOrchestration
from app.controller_cross_sample import _CrossSample, _SIBLING_MARK, _sibling_source_id
from app.controller_exports import _Exports
from app.controller_generator import _SyntheticGenerator
from app.controller_traces import _TraceStore


#: The sample's one wavelength, which every run is composed with: part of the condition a
#: loaded run value is tagged with (`_split_loaded_params`), and of the identity a load
#: names its sample by (`Controller._sample_a_load_joins`).
_WAVELENGTH_FIELD = 'wavelength_nm'
#: The one run field a value typed on one run also writes to the sample's other runs: the
#: solvent's refractive index at the sample's one wavelength, so a typed one reaches every
#: run of the sample (`Controller.set_param`).
_SHARED_INDEX_FIELD = 'solvent_refractive_index'
#: The suffix that names a field's origin in a flat parameter dict (`add_loaded`).
_SOURCE_SUFFIX = '_source'


def _split_loaded_params(kind: str, params: Dict[str, Any], origin: str):
    """`add_loaded`'s split of a flat parameter dict, by the rule its docstring states:
    ``(run values, run tags, sample values, sample tags, records)``. The sample's values
    are the identity as given and every other field given a value or an origin, the set a
    load that makes the sample stores. Every tag is checked (`core.sample.check_tag`) here,
    so a dict refused for one stores nothing. KeyError for a key no owner stores."""
    roster = RUN_FIELDS[kind]
    origins: Dict[str, str] = {}
    run_values: Dict[str, Any] = {}
    sample_values: Dict[str, Any] = {}
    records: Dict[str, Any] = {}
    for key, value in params.items():
        if key in RECORD_KEYS:
            records[key] = value
            continue
        stem = key[:-len(_SOURCE_SUFFIX)] if key.endswith(_SOURCE_SUFFIX) else None
        if stem is not None and (stem in roster or stem in SAMPLE_FIELDS):
            origins[stem] = value
            continue
        owner = owner_of(kind, key)
        if owner != 'sample':
            run_values[key] = value
        if owner != 'run':
            sample_values[key] = value
    solvent, temperature = params.get('solvent_name'), params.get('temperature_K')

    def tags(values: Dict[str, Any], fields, condition) -> Dict[str, Tag]:
        out: Dict[str, Tag] = {}
        for name in list(values) + [f for f in origins if f in fields and f not in values]:
            given = origins.get(name)
            if given is None and values.get(name) is None:
                continue
            tag_origin = origin if given is None else given
            out[name] = Tag(tag_origin, None if tag_origin == 'user' else condition)
            check_tag(name, out[name])
        return out

    run_tags = tags(run_values, roster,
                    run_condition(solvent, temperature, params.get(_WAVELENGTH_FIELD)))
    sample_values = {k: v for k, v in sample_values.items()
                     if k in IDENTITY_FIELDS or v is not None or k in origins}
    sample_tags = tags(sample_values, SAMPLE_FIELDS, sample_condition(solvent, temperature))
    return run_values, run_tags, sample_values, sample_tags, records


#: Each pooled line's identity form, the one its engine records an identity mix by.
_POOLED_IDENTITY = {'gamma_q2': gamma_q2_identity, 'conc_extrap': conc_extrap_identity}


#: Every fit's identity form that reads a name the committed signature leaves out: the
#: two pooled lines' and DDLS's (`Controller.identity_mixed`).
_IDENTITY_FORMS = {**_POOLED_IDENTITY, 'ddls': _ddls_identity}

#: The composed fields `Controller.committed_signature` leaves out: the identity names,
#: which group and name a run but enter no fit as a number, and the sample's chain type,
#: which no fit of a run reads.
_UNSIGNED_FIELDS = IDENTITY_NAME_KEYS | {'chain_type'}
#: By a run's kind, the fields of its committed signature no fit of that kind reads, which
#: the values a fit reads (`Controller._fit_input_signature`) leave out: a run's label,
#: which names it, and a DLS run's solute refractive index, which only the report-only
#: reweighting of a distribution reads, while an SLS series keeps its indices.
_UNREAD_BY_A_FIT = {'dls': frozenset({'label', 'solute_refractive_index'}),
                    'sls': frozenset({'label'})}


def _rh_record(result) -> Optional[tuple]:
    """The Rh a stored result holds, read so a merge can tell after the workspace merge
    whose Rh the kept sample holds: its value, tier, key and label, None for no result.
    The reading rests on a premise: the workspace merge moves a quantity's whole field
    family or none of it (`core.workspace._quantity_fields`), so the kept sample holds the
    source's Rh exactly when its Rh reads as the source's did and not as its own did, the
    target winning a tie."""
    if result is None:
        return None
    return (result.rh_nm, result.rh_source, result.rh_kind, result.rh_source_id,
            result.rh_label)


# ===========================================================================
# Controller
# ===========================================================================


class Controller(_DLSOrchestration, _ModeMap, _ReplicateAveraging, _SLSOrchestration, _CrossSample,
                 _Exports, _SyntheticGenerator, _TraceStore):
    """Owns the workspace and orchestrates everything the GUI asks for."""

    def __init__(self) -> None:
        self.workspace = Workspace()
        # Global user preferences (seed defaults + appearance), loaded from the
        # settings.json at the repo root (or defaults if absent). "Seed, never
        # override": GUI controls initialize from these, analysis methods fall back
        # to them when the caller passes None; the per-run value still wins.
        # load_with_report also returns any invalid saved settings that were reverted to
        # defaults, so the GUI can tell the user at startup (the controller stays Qt-free and
        # holds only the plain list). Empty on the ordinary absent/valid-file cases.
        self.settings, self.settings_load_problems = SettingsState.load_with_report()
        # Session-wide calibration (the default for every sample). Its geometry is
        # SEEDED from settings -- i.e. it is the starting value for a fresh session;
        # the user still edits it in the SLS calibration panel per their instrument.
        self.calibration_working = CalibrationState(
            standard_geometry=self.settings.standard_geometry)
        self.calibration_committed = CalibrationState(
            standard_geometry=self.settings.standard_geometry)
        # Optional per-sample calibration overrides, keyed by sample_id. A sample
        # with an entry uses it; otherwise it falls back to the session default.
        self.sample_calibration_working: Dict[str, CalibrationState] = {}
        self.sample_calibration_committed: Dict[str, CalibrationState] = {}
        # Per-sample SLS data masks (live analysis filters; persisted in sessions).
        self.sls_masks: Dict[str, SLSMask] = {}
        # The inputs each Γ-vs-q² / D-vs-c Run read, keyed like its result ((kind, sid,
        # fraction)): user state like a mask, kept by the estimator clear (which keeps the
        # run drawn) and dropped with the run by the others, persisted in sessions, and
        # dropped with the cached fits a merge or a move drops, both samples'. Read by the
        # Rh builder, which re-derives the Run's own line from them (`_recipe_dls_run`),
        # and by the tab's first focus.
        self.dls_run_inputs: Dict[tuple, DlsRunInputs] = {}
        # Sample ids whose user confirmed running SLS with NO MEASURED solvent blank.
        # DELIBERATELY TRANSIENT -- it is an acknowledgement of a disclosure, not data,
        # so it is never written to a session and a reloaded session asks again. Empty
        # by default, which is what keeps `_rayleigh_for_sample` refusing for every
        # headless caller and every existing test.
        self._unmeasured_blank_ack: Set[str] = set()
        # Per-(sample, fraction) mode-map family picks (user state; persisted in
        # sessions exactly like the masks). Value-keyed -- see ModeFamilyPicks.
        self.mode_picks: Dict[tuple, ModeMapPicks] = {}
        # Recorded mode sets -- frozen snapshots-with-provenance the SLS side
        # consumes read-only (selection flow (a)). Keyed like the picks;
        # creation-ordered lists; persisted in sessions; carried through
        # merges; NEVER auto-updated by a re-fit (the snapshot ruling).
        self.mode_sets: Dict[tuple, List[RecordedModeSet]] = {}
        # The stored analysis results, their run stamps and the Cross-Sample candidate memos
        # have one owner, `ResultStore` (`app/result_store.py`), and every removal goes
        # through it. Each attribute below is the store's own dict, bound here once and never
        # rebound, so a removal is seen through every name.
        self._store = ResultStore()
        # last analysis results, keyed for the GUI to fetch and plot
        self.results: Dict[tuple, Any] = self._store.results
        # The _form_factor_run_signature each stored form-factor fit was computed under, keyed
        # exactly like its self.results entry ('form_factor', sid, model, frac). The Cross-Sample
        # candidate builders READ the stored form-factor fit (never re-fit on the GUI thread)
        # and offer it only while FRESH -- its stamped signature still equals the current one.
        # See run_form_factor (stamps it), _form_factor_solutions (gates on it).
        self._form_factor_run_sig: Dict[tuple, tuple] = self._store.form_factor_run_sig
        # The DLS analogue, for the user's Γ-vs-q² / D-vs-c runs: the `_dls_run_stamp`
        # each stored run was computed under, keyed like its self.results entry
        # (('gamma_q2' | 'conc_extrap'), sid, frac). The Rh candidate builder READS a fresh
        # stored run -- the fit over the user's ticked points, under their Settings, with
        # its flags -- instead of re-deriving one that ignores all three. See
        # run_gamma_q2 (stamps it), _stored_dls_run (gates on it).
        self._dls_run_sig: Dict[tuple, tuple] = self._store.dls_run_sig
        # The same store holds each cumulant fit's stamp under ('cumulants', item_id), so
        # tier 1 promotes the user's own fresh fit (`_stored_cumulant_fit`); the purges
        # reach it by its key. The fit number inside the stamp is never reused, like
        # `_distribution_stamp_counter`, so a re-Run that moves no input still misses the memo.
        self._cumulant_fit_counter = 0
        # Advanced by every skip, cumulant or order clear, read through
        # `dls_clear_generation`.
        self._dls_clear_generation = 0
        # What the DLS sub-tabs draw of a run, kept beside the results so a clear, a
        # merge or a removal reaches it with the run (`shown_run`): the tab stamp of a
        # stored result, keyed like it; a run a Settings clear superseded while its tab
        # keeps drawing it; and a refused run's failure line.
        self._tab_stamps: Dict[tuple, tuple] = self._store.tab_stamps
        self._superseded_runs: Dict[tuple, tuple] = self._store.superseded
        self._run_failure_lines: Dict[tuple, str] = self._store.run_failures
        # Memoized SLS candidate/A2 computations for the Cross-Sample tab, keyed by the
        # full sls_run_signature: refresh() re-runs the same
        # Zimm/Debye/Guinier fits 3-5x per fraction (auto-select + source panel), so this
        # collapses them to one until an input changes. See _sls_cached.
        self._sls_candidate_cache: Dict[tuple, Any] = self._store.sls_candidate_cache
        # Memoized DLS Rh-candidate computations for the Cross-Sample tab, keyed by the
        # full dls_run_signature: the same auto-select + source-panel
        # refresh that hammers the SLS cache also calls dls_rh_candidates 3-5x per
        # fraction, each re-running a cumulant fit per measurement + a Γ-q² per
        # concentration + a D-vs-c per angle. See _dls_cached / dls_run_signature.
        self._dls_candidate_cache: Dict[tuple, Any] = self._store.dls_candidate_cache
        # The stamp of each stored distribution result (CONTIN/NNLS/lognormal), keyed by
        # its results key ('distribution', item_id, method): (a never-reused version
        # number, `_distribution_input_signature` at the Run), as the cumulant fits'.
        # dls_run_signature uses the number — NOT id(res) — to detect a re-fit: a freed result's id can be
        # reused by a later re-run (CPython ABA), which would let a stale Cross-Sample
        # signature falsely match and serve outdated peak candidates. A strictly
        # increasing counter is never reused, so a re-run always moves the signature.
        self._distribution_stamp_counter = 0
        self._distribution_stamps: Dict[tuple, tuple] = self._store.distribution_stamps
        # The key a program-stored value held when a passive refresh or a refused Run
        # cleared it, by (sample_id, fraction, quantity) (`_clear_program_value`).
        self._cleared_values: Dict[tuple, tuple] = {}
        # Each 'computed' or 'picked' value `load_session` read, by (sample_id, fraction,
        # quantity): its stored key and the inputs its own fit reads at the load, which the
        # passive refresh's keep and a pick's state compare (`_held_since_load`). In memory
        # only, like the record above: both empty at the next load and lose a removed
        # sample's entries, a merge keeps the entry that describes its merged slot
        # (`_keep_records_of_merged_slots`), and an entry goes once its quantity is written
        # again (`_forget_cleared_value`), the program clears it (`_clear_program_value`)
        # or a Run of the fit its key names runs (`_end_reload_doubt`).
        self._load_snapshot: Dict[tuple, tuple] = {}

    # ----------------------------------------------------------------------
    # Loading measurements
    # ----------------------------------------------------------------------
    def add_loaded(
        self, kind: str, raw: Dict[str, List[float]], params: Dict[str, Any],
        source_path: Optional[str] = None, *, sample_id: Optional[str] = None,
        offers: Optional[Sequence[Dict[str, Any]]] = None, origin: str = 'user',
        choose_sample: Optional[Callable[[List[str]], Optional[str]]] = None,
        load: Optional[LoadScope] = None,
    ) -> str:
        """Register one run, attached to its sample; returns the run's new item_id.

        `params` is a flat dict, split by owner (`core.sample.owner_of`): a run field goes
        to the run's working and committed tiers; the identity (polymer, solvent,
        temperature, wavelength) selects the sample, and the temperature is also the run's
        own; a
        sample-owned value is written to the sample only when this call makes it; a record
        key (`core.sample.RECORD_KEYS`) goes to the run's records; a ``<field>_source`` key
        names that field's origin; any other key raises KeyError.

        Every value given is tagged ``Tag(origin, condition)``: `origin` is 'user' for a
        flat dict a caller types, 'file' from the loader and 'generator' from the
        Synthetic Generator, and a ``<field>_source`` key overrides it for its field. A
        value the program set carries the condition it was stated at, the params' solvent
        and temperature (`core.sample.sample_condition`) and for a run field the params'
        wavelength too (`core.sample.run_condition`); a typed value carries none. A field
        given as None is left untagged, nobody having filled it, unless its
        ``<field>_source`` key names an origin.

        The sample is `sample_id` when given, whose committed polymer, solvent and
        wavelength must match the stated ones (`sample_group_key`), else ValueError: a run
        measured at one wavelength never joins a sample at another. Otherwise a load
        groups only by what its files state (`Workspace.samples_a_load_may_join`): a run
        whose stated identity is full (`identity_is_full`) joins the sample whose
        committed identity matches it, and a run whose identity is partial joins only a
        matching sample its own load made. `load` is that load, one press of a load
        button (`app.loading`), which collects the samples this call makes; a call with
        none is a load of one run, so a partial identity always makes a sample, and a
        caller that means several runs to group by a partial identity passes one scope to
        each. With no sample to join a new one is made from the params, with one the run
        joins it, and with several, which only a deliberate split or the Synthetic
        Generator makes, `choose_sample(candidates)` picks, the first in creation order
        when it returns None or is not given. A joining run takes its sample's values, so
        a sample-owned value `params` states must equal the sample's committed one, else
        ValueError naming both (a flat dict disagreeing with the sample it joins is a
        caller's bug); a None one states nothing.

        `offers` are the sample-owned values the run's file stated, each ``{'field',
        'value', 'condition'}``, kept on the run's records (`core.sample.SAMPLE_OFFERS_KEY`)
        and never applied: they are listed by `sample_offers` and adopted by
        `adopt_offer`. Nothing is written for the solvent library: for a solvent it carries,
        the composition reads its viscosity and index live (`core.sample.library_supplies`),
        and a stored value is kept, unused. Nothing is analysed until commit."""
        if kind not in RUN_FIELDS:
            raise ValueError(f'Unknown run kind {kind!r}.')
        run_values, run_tags, sample_values, sample_tags, records = _split_loaded_params(
            kind, params, origin)
        sid = self._sample_a_load_joins(sample_values, sample_id, choose_sample, load)
        item_id = self.workspace.new_item_id()
        if sid is None:
            sid = self.workspace.mint_sample(sample_values, sample_tags)
            if load is not None:
                load.made.add(sid)
        if offers is not None:
            records[SAMPLE_OFFERS_KEY] = [dict(o) for o in offers]
        lm = LoadedMeasurement(
            item_id=item_id, kind=kind, raw=raw,
            working_params=dict(run_values), committed_params=dict(run_values),
            source_path=source_path,
            working_tags=dict(run_tags), committed_tags=dict(run_tags), records=records)
        self.workspace.attach_run(lm, sid)
        return item_id

    def _sample_a_load_joins(self, sample_values: Dict[str, Any], sample_id: Optional[str],
                             choose_sample, load: Optional[LoadScope]) -> Optional[str]:
        """The sample `add_loaded` attaches its run to, None when the load makes one: the
        named sample, else one the run may join (`Workspace.samples_a_load_may_join`: any
        matching sample on a full stated identity, on a partial one only a matching sample
        `load` made). Raises ValueError for a named sample whose polymer, solvent or
        wavelength the run contradicts and for a joining run whose sample-owned value
        differs from its sample's (`add_loaded`)."""
        ws = self.workspace
        polymer, solvent = sample_values.get('polymer_name'), sample_values.get('solvent_name')
        wavelength = sample_values.get(_WAVELENGTH_FIELD)
        if sample_id is not None:
            s = ws.samples[sample_id]
            stated = sample_group_key(polymer, solvent, None, wavelength)
            held = sample_group_key(s.polymer_name, s.solvent_name, None, s.wavelength_nm)
            for i, (name, value) in ((0, ('polymer_name', polymer)),
                                     (1, ('solvent_name', solvent)),
                                     (3, (_WAVELENGTH_FIELD, wavelength))):
                if value is not None and stated[i] != held[i]:
                    raise ValueError(
                        f'The run states {name} {value!r}, but sample {sample_id} holds '
                        f'{s.committed.get(name)!r}: a run joins the sample its identity '
                        f'names.')
            target = sample_id
        else:
            candidates = ws.samples_a_load_may_join(
                (polymer, solvent, sample_values.get('temperature_K'), wavelength), load)
            if not candidates:
                return None
            target = candidates[0]
            if len(candidates) > 1 and choose_sample is not None:
                chosen = choose_sample(list(candidates))
                if chosen is not None:
                    if chosen not in candidates:
                        raise ValueError(f'{chosen!r} is not one of the samples the run '
                                         f'matches: {candidates}.')
                    target = chosen
        held_values = ws.samples[target].committed
        for key, value in sample_values.items():
            if key in IDENTITY_FIELDS or value is None:
                continue
            if value != held_values.get(key):
                raise ValueError(
                    f'The run states {key} {value!r}, but sample {target}, which it joins, '
                    f'holds {held_values.get(key)!r}: a joining run takes its sample\'s '
                    f'values, so the params must agree with them or leave them out.')
        return target

    # ----------------------------------------------------------------------
    # Parameter editing (working set) + change tracking
    # ----------------------------------------------------------------------
    def set_param(self, item_id: str, key: str, value: Any) -> None:
        """Edit one of a run's own fields in its working tier, tagged as typed
        (`Tag('user')`, kept on a cleared value too); runs nothing.

        A run field only (`core.sample.RUN_FIELDS`): KeyError for any other key, since a
        sample's identity and properties, its wavelength among them, are edited with
        `set_sample_property`. A typed solvent refractive index also writes every other run
        of the sample (`_SHARED_INDEX_FIELD`), all of them measured at its one wavelength.
        A typed index is stored whatever the solvent; while the solvent library supplies the
        sample's solvent it is kept, unused, the composition reading the library's
        (`core.sample.library_supplies`), and the Data tab does not offer the edit."""
        lm = self.workspace.measurements[item_id]
        if key not in RUN_FIELDS[lm.kind]:
            raise KeyError(f'{key!r} is not a {lm.kind} run field: a sample\'s identity and '
                           f'properties are edited with set_sample_property.')
        targets = [item_id]
        if key == _SHARED_INDEX_FIELD and lm.sample_id in self.workspace.samples:
            targets += [iid for iid in self._item_ids_in_sample(lm.sample_id)
                        if iid != item_id]
        for iid in targets:
            self.workspace.set_run_field(iid, key, value, Tag('user'))

    def set_sample_property(self, sample_id: str, field: str, value: Any) -> None:
        """Edit one of a sample's fields (`core.sample.SAMPLE_FIELDS`: its identity, its
        properties or its display name) in its working tier, tagged as typed
        (`Tag('user')`, kept on a cleared value too); the one entry point for a
        sample-level edit, and it runs nothing. KeyError for a field a sample does not
        store. An identity edit moves no run: a sample whose committed identity comes to
        equal another's full identity merges into it at `commit` (`_commit_merges`).

        An edit of the solvent, the temperature or the wavelength writes nothing else: for a
        solvent the library carries, the composition evaluates its viscosity and index at
        the new condition (`core.sample.library_supplies`), and any other solvent's stored
        values stay as stored. A typed viscosity is stored whatever the solvent; while the
        library supplies the sample's solvent it is kept, unused, and the Data tab does not
        offer the edit."""
        self.workspace.set_sample_field(sample_id, field, value, Tag('user'))

    def edit_param(self, item_id: str, key: str, value: Any) -> None:
        """Edit one field of a run, routed to the field's owner (`core.sample.owner_of`),
        for a script or a test that need not know the owner: a run field to the run
        (`set_param`), an identity or sample-owned field to the run's sample
        (`set_sample_property`), and the temperature, the one field a run and its sample
        both store, sample-wide: as the sample's nominal temperature and as every run of
        the sample's own."""
        lm = self.workspace.measurements[item_id]
        owner = owner_of(lm.kind, key)
        if owner == 'run':
            self.set_param(item_id, key, value)
        elif owner == 'sample':
            self.set_sample_property(lm.sample_id, key, value)
        else:
            for iid in self._item_ids_in_sample(lm.sample_id):
                self.set_param(iid, key, value)
            self.set_sample_property(lm.sample_id, key, value)

    # -- Solvent Explorer wrappers (display-only calculator; GUI holds no physics) --
    # All forward to physics.solvents and let ValueError surface for the tab to show.
    # The engine's display-only PER-CONDITION uncertainty (σ_n(λ,T) /
    # σ_η,rel(T)) is returned for the readout / confidence band; per invariant #8 it
    # is NEVER propagated into any analysis SE (these values never reach a
    # measurement — the Explorer is a standalone calculator).
    _SOLVENT_CURVE_POINTS = 121

    def solvent_value_n(self, name: str, wavelength_nm: float,
                        temperature_C: float):
        """(n, absolute PER-CONDITION display uncertainty) at one condition (σ_n(λ,T),
        so the readout's ± matches the band at the selected dot). Raises
        ``ValueError`` (unknown solvent / out-of-range λ or T) for the tab to display."""
        n = solvents_lib.refractive_index_solvent(name, wavelength_nm, temperature_C)
        return n, solvents_lib.solvent_uncertainty_n(name, wavelength_nm, temperature_C)

    def solvent_value_eta(self, name: str, temperature_C: float):
        """(η in Pa·s, absolute PER-CONDITION display uncertainty in Pa·s) at one
        temperature; the relative σ_η,rel(T) is turned into an absolute ± here for
        the readout. Raises ``ValueError`` (unknown / no-viscosity / out-of-range T)."""
        eta = solvents_lib.viscosity_solvent(name, temperature_C)
        return eta, solvents_lib.solvent_uncertainty_eta(name, temperature_C) * eta

    def solvent_property_info(self, name: str) -> dict:
        """Library metadata record for ``name`` (validity boxes, tier, box-wide
        uncertainties, has_viscosity). A thin pass-through so the GUI reads solvent
        descriptors through the controller boundary rather than importing
        physics.solvents directly. Raises ``ValueError``/``TypeError``
        for an unknown or invalid name."""
        return solvents_lib.solvent_property_info(name)

    def available_solvents(self, tier: str = 'primary') -> list:
        """The library's solvent names at ``tier`` (for the Data-tab dropdown). Thin
        pass-through keeping physics.solvents behind the controller boundary."""
        return solvents_lib.available_solvents(tier)

    def _solvent_sample_box(self, lo: float, hi: float, compute):
        """Grid ``compute`` over ``[lo, hi]`` (SOLVENT_CURVE_POINTS), keeping only the
        points where it evaluates. The per-point guard drops an exact box-edge point
        nudged out by a float round-trip; callers validate the fixed axis up front so a
        genuine out-of-range condition raises before the grid rather than emptying it."""
        xs, ys = [], []
        for x in np.linspace(lo, hi, self._SOLVENT_CURVE_POINTS):
            try:
                ys.append(compute(float(x)))
                xs.append(float(x))
            except ValueError:
                continue
        return np.asarray(xs), np.asarray(ys)

    def solvent_curve_n_vs_T(self, name: str, wavelength_nm: float):
        """(T_C[], n[], band_half[]) across the record's refractive-index temperature
        box at the selected wavelength. ``band_half`` is the PER-CONDITION absolute
        σ_n(λ, T[i]) — tightest near the reference temperature, growing
        toward the box edges, never exceeding the box-wide ``n_uncertainty``. Raises
        ``ValueError`` if the wavelength is outside the box (so the tab hides the RI
        curve but can still draw η)."""
        info = solvents_lib.solvent_property_info(name)
        t0, t1 = info['n_temp_min_C'], info['n_temp_max_C']
        # Validate the wavelength up front (its error is the meaningful one).
        solvents_lib.refractive_index_solvent(name, wavelength_nm, 0.5 * (t0 + t1))
        temps, ns = self._solvent_sample_box(
            t0, t1, lambda t: solvents_lib.refractive_index_solvent(name, wavelength_nm, t))
        band = np.array([solvents_lib.solvent_uncertainty_n(name, wavelength_nm, t)
                         for t in temps])
        return temps, ns, band

    def solvent_curve_n_vs_lambda(self, name: str, temperature_C: float):
        """(lambda_nm[], n[], band_half[]) across the refractive-index wavelength box
        at the selected temperature. ``band_half`` is the PER-CONDITION absolute
        σ_n(λ[i], T). Raises ``ValueError`` if the temperature is outside
        the box."""
        info = solvents_lib.solvent_property_info(name)
        l0, l1 = info['n_lambda_min_nm'], info['n_lambda_max_nm']
        solvents_lib.refractive_index_solvent(name, 0.5 * (l0 + l1), temperature_C)
        lams, ns = self._solvent_sample_box(
            l0, l1, lambda lam: solvents_lib.refractive_index_solvent(name, lam, temperature_C))
        band = np.array([solvents_lib.solvent_uncertainty_n(name, lam, temperature_C)
                         for lam in lams])
        return lams, ns, band

    def solvent_curve_eta_vs_T(self, name: str):
        """(T_C[], eta[], band_half[]) across the viscosity temperature box (η in
        Pa·s). ``band_half`` is the PER-CONDITION σ_η,rel(T[i]) · η[i]:
        relative, so it widens with η, and the relative width itself varies where
        the source supports a shape (flat for bulk-grade sources). Raises
        ``ValueError`` if the solvent carries no viscosity block."""
        info = solvents_lib.solvent_property_info(name)
        if not info.get('has_viscosity'):
            raise ValueError(f"Viscosity data is not available for {name!r}.")
        temps, etas = self._solvent_sample_box(
            info['eta_temp_min_C'], info['eta_temp_max_C'],
            lambda t: solvents_lib.viscosity_solvent(name, t))
        rel = np.array([solvents_lib.solvent_uncertainty_eta(name, t) for t in temps])
        return temps, etas, rel * etas

    def sample_id_of(self, item_id: str) -> Optional[str]:
        """Public: the sample currently containing this measurement (or None)."""
        return self._sample_id_of(item_id)

    def sample_display_fields(self, sample_id: str) -> Optional[Tuple[str, str, float]]:
        """Verbatim-cased (polymer, solvent, temperature_K) for display use (e.g.
        suggested export filenames), or None for an unknown sample id.

        The Sample dataclass stores the committed names verbatim -- only the
        grouping key casefolds -- so this is the case-preserving counterpart to
        the casefolded sample id."""
        s = self.workspace.samples.get(sample_id)
        if s is None:
            return None
        return (s.polymer_name, s.solvent_name, s.temperature_K)

    def _sample_id_of(self, item_id: str) -> Optional[str]:
        """The sample this run belongs to (`LoadedMeasurement.sample_id`), or None for an
        unknown run."""
        return self.workspace.sample_id_of(item_id)

    def _item_ids_in_sample(self, sample_id: str) -> List[str]:
        """Every run of the sample, its DLS runs, SLS series and blanks in slot order."""
        return self.workspace.samples[sample_id].member_item_ids()

    def sample_chain_type(self, sample_id: str) -> Optional[str]:
        """The sample's committed chain-type label ('linear'/'branched'/None): a property
        of the sample, stored once on it. Canonicalized leniently -- an unexpected stored
        value reads as None rather than raising (a read must never break the architecture
        computation). Qt-free."""
        s = self.workspace.samples.get(sample_id)
        raw = None if s is None else s.committed.get('chain_type')
        if raw is None:
            return None
        try:
            return normalize_chain_type(raw)
        except ValueError:
            return None

    def dirty_keys(self, item_id: str) -> List[str]:
        """Which fields of this measurement changed since the last commit."""
        return self.workspace.measurements[item_id].dirty_keys()

    def is_dirty(self) -> bool:
        """True if any measurement OR any calibration has un-committed edits."""
        if self.workspace.any_dirty():
            return True
        if self.calibration_working != self.calibration_committed:
            return True
        if set(self.sample_calibration_working) != set(self.sample_calibration_committed):
            return True
        for sid, cw in self.sample_calibration_working.items():
            if cw != self.sample_calibration_committed.get(sid):
                return True
        return False

    def committed_signature(self, item_ids) -> tuple:
        """A hashable signature of the *committed* values `item_ids` are analyzed with.
        Two signatures compare equal iff none of those runs' fit-affecting values changed:
        each run's composed fields (`core.workspace.composed_fields`, the one composition:
        its own fields and its sample's names and properties, the temperature, the
        viscosity and the solvent index as a fit reads them), beside the fields of its kind
        the measurement does not carry (`_composed_values`: the label, the typed blank, the
        blank link). No measurement is built, so a run the data model would refuse is
        signed the same way. So a sample property edit moves the signature of each run of
        the sample whose kind reads that field, as a run edit moves its own: a dn/dc edit
        moves an SLS series' signature and not a DLS run's, a viscosity edit the reverse,
        and a viscosity stored for a solvent the library carries moves none, the library's
        value being the one composed. A run's records and the tags beside its values are
        not read: they enter no fit. The identity names (`IDENTITY_NAME_KEYS`) are left out
        too: they group and name a run but enter no fit as a number, so a rename moves no
        signature built on this one, unless a solvent rename changes who supplies the
        viscosity and the index (`core.sample.library_supplies`), whose composed values then
        move it. So is the sample's chain type (`_UNSIGNED_FIELDS`): it tags the sample's
        architecture, and no fit of a run reads it. `label` stays, and a DLS run's solute
        index: a tab's note may name a run by its label, and a tab may draw what the index
        reweights, so a tab's out-of-date mark moves on either; a stored result's stamp,
        which neither enters, reads `_fit_input_signature` instead. A fit that
        compares its runs' identity carries whether they differ as a term of its own
        (`identity_mixed`, its forms in `_IDENTITY_FORMS`).

        The GUI records this when it caches a fit and re-checks it on redisplay, so a
        result shown after the user commits a parameter edit is flagged stale — the
        window the coarse `is_dirty()` note misses, since committing clears `is_dirty`
        while leaving the displayed fit computed from the old values. The signature
        embeds each item_id, so a tab's `_run_signature` can recover the input set from a
        stored signature without a side table."""
        def _hashable(v):
            return tuple(v) if isinstance(v, list) else v

        out = []
        for iid in sorted(item_ids):
            lm = self.workspace.measurements.get(iid)
            if lm is None:
                out.append((iid, None))
                continue
            values = _composed_values(lm, self.workspace.samples.get(lm.sample_id))
            out.append((iid, tuple(sorted(
                (k, _hashable(v)) for k, v in values.items()
                if k not in _UNSIGNED_FIELDS))))
        return tuple(out)

    def _fit_input_signature(self, item_ids) -> tuple:
        """The values a fit reads of the runs `item_ids`: their committed signature
        (`committed_signature`, its shape and its item ids) without the fields no fit of
        each run's kind reads (`_UNREAD_BY_A_FIT`: a run's label, a DLS run's solute
        index), the kind read off the run each entry's item id names. A stamp of a stored
        result built on it stays equal across an edit of one of those fields, as across a
        rename, and moves on every value a fit reads."""
        out = []
        for iid, values in self.committed_signature(item_ids):
            lm = self.workspace.measurements.get(iid)
            if values is not None and lm is not None:
                values = tuple(kv for kv in values if kv[0] not in _UNREAD_BY_A_FIT[lm.kind])
            out.append((iid, values))
        return tuple(out)

    def identity_mixed(self, kind: str, item_ids) -> Optional[bool]:
        """Whether the runs `item_ids` differ in the identity the fit `kind` compares
        ('gamma_q2' | 'conc_extrap' | 'ddls'), read off the measurements they are composed
        into (`Workspace.build`) through that fit's own identity form (`_IDENTITY_FORMS`):
        a pooled line's engine form (`analysis.dls.angular`), the computation behind its
        `mixed_sample_identity` note, and DDLS's (`_ddls_identity`), the one `run_ddls`
        refuses a pair set on, so this and the fit agree on a run set. The names are the
        sample's, one per sample; the temperature is each run's own actual one (its
        sample's nominal one where it has none). None when a run is gone or composes no
        measurement: no fit of that set runs, and a stamp holding None differs from any a
        fit stored."""
        form = _IDENTITY_FORMS[kind]
        seen = set()
        for iid in item_ids:
            try:
                seen.add(form(self.workspace.build(iid)))
            except (KeyError, TypeError, ValueError, AttributeError):
                return None
        return len(seen) > 1

    def sls_run_signature(self, sample_id: str,
                          fraction: Optional[str] = None) -> tuple:
        """A hashable signature of everything an SLS fit for (sample, fraction) depends
        on: the committed params of its SLS measurements + the shared solvent reference,
        the fraction's data mask, the effective (per-sample or session) calibration with
        the wavelengths of the SLS samples it serves, the
        settings-seeded fit inputs (SE estimator + the qRg validity limit), and
        the sample's stored Mw *with its provenance* (the calibration-free A₂ reads the
        value, and reads the source + calibration flag and whether a computation may read
        the value to decide whether it may divide by it at all — see
        `run_calibration_free_a2`). Two signatures compare
        equal iff a re-run would read identical inputs — so the SLS tab can redisplay a
        cached fit and flag it stale exactly when recomputing would change it.
        `committed_signature` alone would miss the mask, calibration, the two settings
        inputs (`se_estimator`; `guinier_qrg_max`, the limit every qRg regime verdict
        reads), and the stored Mw — the inputs the SLS fits read beyond the measurement
        params. If a future fit path reads another `self.settings.*` value or workspace
        field, add it here or the redisplay could show a fit against a stale input.

        BASE vs EXTRAS checklist — when you ADD an input here, decide which side of the
        split it belongs to. The narrow base (`_form_factor_run_signature`) is the part a
        FORM-FACTOR fit reads; the extras this method appends (`guinier_qrg_max`, stored Mw)
        are read only by other SLS fits or MUTATED by a consumer (the Cross-Sample auto-
        select writes the stored Mw). If a form-factor fit READS the new input, it must go in
        the base; if not — especially if a consumer mutates it mid-refresh — keep it out of
        the base or the freshness gate will drop fresh form-factor fits (the v1.11.0 bug; see
        `_form_factor_run_signature`).

        It is no stored result's stamp: it keys the Cross-Sample SLS candidate memo and the
        SLS tab's out-of-date mark. So its runs are signed by `committed_signature`, which
        keeps each series' label, where the base signs only the values a fit reads: a tab's
        note may name a series by its label, as a DLS sub-tab's mark keeps it."""
        # The calibration-free A₂ reads the sample's stored Mw when none is passed (the
        # SLS tab always lets it), so a changed Mw must flag a cached 'calfree' fit stale
        # (an SLS run does NOT store Mw, so this stays stable across run→redisplay; only a
        # manual/Cross-Sample Mw edit moves it). Conservative for the other methods, which
        # don't read the stored Mw — the safe direction for a stale guard.
        sample = self.workspace.samples.get(sample_id)
        # `calibrated` joins the value and source because that fit reads the stored Mw's
        # PROVENANCE too, refusing an arbitrary-scale one; every writer co-writes the value
        # and/or source, so it never moves this signature alone and cannot drop a fresh fit.
        # EXTRAS, never the base: it is consumer-mutated by the Cross-Sample auto-select, the
        # disqualifier `_form_factor_run_signature` names. Two more are read off the stored
        # value's own fields and notes: whether a computation may read it (`computable_mw`;
        # a Berry 1/a² off a non-positive intercept has a usable one's value), and whether
        # it is a flagged input, which fails that fit's absolute A₂.
        r = None if sample is None else sample.result_for(fraction)
        mw_sig = ((None, None, None, None, None) if r is None else
                  (r.effective_mw(), r.mw_source, r.calibrated, r.computable_mw() is not None,
                   _input_flagged(r, 'mw')))
        # The base's runs, re-signed with their labels (the docstring's last paragraph); its
        # first term embeds their item ids, as every signature built on the runs' does.
        base = self._form_factor_run_signature(sample_id, fraction)
        signed = self.committed_signature([entry[0] for entry in base[0]])
        return (signed,) + base[1:] + (self.settings.guinier_qrg_max, mw_sig)

    def _form_factor_run_signature(self, sample_id: str,
                                   fraction: Optional[str] = None) -> tuple:
        """The subset of `sls_run_signature` a FORM-FACTOR fit actually reads: the values a
        fit reads of the series and the shared solvent ref (`_fit_input_signature`, the
        Mie/core-shell contrast RIs among them; a series' label is not one, so a Label edit
        leaves a stored fit fresh), the mask, the
        effective calibration with the wavelengths of the SLS samples it serves, and the SE
        estimator. Deliberately EXCLUDES the stored Mw and
        `guinier_qrg_max` — a form-factor fit reads neither, and the stored Mw is MUTATED by the
        Cross-Sample auto-select during the very refresh that displays the pooled candidate, so
        gating form-factor freshness on the full `sls_run_signature` would spuriously mark a
        just-run fit stale. This is the signature stamped on / gated against a stored form-factor
        fit (see run_form_factor / _form_factor_solutions).

        LOAD-BEARING INVARIANT (the reason this signature is narrower than `sls_run_signature`,
        not equal to it): *a freshness signature must contain EXACTLY what the fit reads — no
        less, and no more that a CONSUMER of the result mutates.* Too little (drop an input the
        fit reads) → a stale fit is offered as fresh. Too much (include an input only a consumer
        touches) → a genuinely fresh fit is dropped. The v1.11.0 bug was the "no
        more" half: the gate keyed on the full `sls_run_signature`, whose stored-Mw component the
        Cross-Sample auto-select writes DURING the reading refresh, so a just-run fit was marked
        stale mid-refresh. Fix: gate on this narrow base, which excludes exactly the consumer-
        mutated Mw (and `guinier_qrg_max`, which a form-factor fit never reads). When editing
        either signature, re-check both halves for every input."""
        series = [lm for lm in self.workspace.sample_measurements(sample_id, 'sls')
                  if lm.committed_params.get('mw_fraction') == fraction]
        ids = [lm.item_id for lm in series]
        # Each series is referenced against ITS OWN blank (solvent_reference_for), so the
        # signature carries every blank the fraction resolves to -- de-duplicated, in
        # load order -- not the sample slot alone: a load-order or pairing change that
        # moves a series onto a different blank must stale the fit.
        ids += list(dict.fromkeys(self._blank_ids_for(series)))
        mask = self.sls_masks.get((sample_id, fraction))
        mask_sig = () if (mask is None or mask.is_empty()) else (
            tuple(sorted(mask.masked_angles)),
            tuple(sorted(mask.masked_concentrations)),
            tuple(sorted(tuple(p) for p in mask.masked_points)),
            tuple(sorted(mask.masked_series)),
            tuple(sorted(tuple(p) for p in mask.masked_series_points)))
        cal = self._calibration_for_sample(sample_id)
        # Beside the calibration, the wavelengths of the samples it serves: a calibration
        # that holds a reading applies no k_c over two of them (`_calibration_withheld`),
        # so loading a sample at another wavelength moves every one of its fits, a
        # form-factor fit's included. Without a reading no k_c is applied either way.
        scope_sig = (self._calibration_scope_wavelengths_nm(sample_id, 'committed')
                     if cal.calibrant_intensity is not None else ())
        cal_sig = (tuple(sorted(cal.to_dict().items())), scope_sig)
        return (self._fit_input_signature(ids), mask_sig, cal_sig, self.settings.se_estimator)

    def dls_run_signature(self, sample_id: str,
                          fraction: Optional[str] = None) -> tuple:
        """A hashable signature of every input `dls_rh_candidates` reads for
        (sample, fraction). Two signatures compare equal iff a re-run would produce
        the identical candidate list — so `_dls_cached` can serve a memoized list and
        MISS exactly when a recompute would change it. Enumerated to be a *complete*
        invalidation key (an incomplete one would serve a stale Rh — worse than no
        cache), the inputs are:

        - the committed params of the fraction's DLS measurements (feed the tier-1
          cumulant, tier-2 Γ-q², tier-3 D-vs-c fits — all via `Workspace.build`);
        - `settings.skip_initial_channels`, `settings.cumulant_method`,
          `settings.cumulant_fit_cutoff`, `settings.cumulant_weighting` and
          `settings.se_estimator`, which the tiers read: tier 1's cumulant fit takes the
          first four, and the Gamma-q2 / D-vs-c fits behind tiers 2 and 3 take all five
          -- the estimator moves the candidate's ±
          (and, through the user's opt-in, the ± promoted onto the sample), so it is a key
          like the SLS one. It used to be left out on the stated ground that tiers 2/3
          were called without it, which was the very omission that let an HC3 ± be
          promoted over the user's OLS choice; `cumulant_fit_cutoff` joined the key with
          the setting itself rather than after the same lesson a second time;
        - EVERY durable `sample_rh_rows` row for this (sample, fraction) that the
          candidate list surfaces but does not compute — replicate averages AND
          mode-family rows, keyed on source_kind so a new kind can never sit
          outside the signature: a
          kind-naming filter here is a KEEP list, and it went stale in the same
          edit that taught the candidates to read 'mode_family'; the gamma_q2/
          conc_extrap rows also enter — over-inclusion, which only costs a miss),
          each beside whether it is still fresh (`_stored_rh_row`): the builder offers a
          row only while it is, and a run it rests on may have left this sample, so an
          edit there moves no committed value read above;
        - the user's stored Gamma-q2 / D-vs-c runs for this (sample, fraction) with their
          freshness stamps (`_dls_run_state`): tiers 2/3 READ a fresh stored run instead
          of re-deriving, so (re)running one on the DLS tab -- which moves no committed
          param -- must MISS here, exactly as the form-factor run-state does for SLS;
          each stored stamp beside whether it is still fresh, since its identity term
          (`identity_mixed`) reads the names the committed signature leaves out;
        - the inputs each of those Runs read (`dls_run_inputs`) and whether its stamp's
          digest still matches: without a fresh stored run, tiers 2/3 re-derive the
          Run's own line from them (`_recipe_dls_run`);
        - the version number of each distribution result (CONTIN/NNLS/lognormal) this
          sample's measurements have in `self.results`, beside whether the fit is still
          fresh (`_stored_distribution_fit`) — the peak-picker candidates read it only
          while it is, so a Settings seed or a sample property it read, moved, misses.
          The version number (not `id(res)`) is the change key: a freed result's id can be
          reused by a later re-run (CPython ABA), which would let a stale signature
          falsely match; the strictly-increasing `_distribution_stamps` counter is
          never reused, so a re-fit always moves the signature and misses;
        - `settings.cumulant_order`, which every tier re-derives at, and the stamp of
          each of these measurements' stored Correlogram cumulant fits: tier 1 READS a
          fresh one instead of re-deriving, and a re-Run moves no committed param or
          Setting, so the stamp's never-reused fit number is what makes it miss.

        The raw correlogram data is not keyed: it is immutable once loaded, and a
        reload clears every cache."""
        lms = [lm for lm in self.workspace.sample_measurements(sample_id, 'dls')
               if lm.committed_params.get('mw_fraction') == fraction]
        dls_ids = [lm.item_id for lm in lms]
        committed = self.committed_signature(dls_ids)
        # Durable Rh rows this list surfaces (replicate averages, mode families —
        # and any future kind, unconditionally). Capture the fields that reach the
        # candidate so an edited/removed/added row misses; source_kind is in the
        # tuple so two kinds' rows can never alias. A row's notes reach it as the
        # label's suffix and its overlap clause, keyed as that rendered text and that
        # clause's condition so no Note is ever compared.
        rep = tuple(sorted(
            (r.source_kind, r.source_set, r.rh_nm, r.rh_se,
             bool(r.is_apparent), r.from_label, r.se_estimator, _row_suffix(r),
             has_note(r, 'average_beside_sources'), self._stored_rh_row(r) is not None)
            for r in list(self.workspace.sample_rh_rows.values())    # a snapshot: the worker writes
            if r.sample_id == sample_id and r.fraction == fraction))
        # distribution results feeding the peak-picker candidates (only this
        # sample's measurements).
        dls_id_set = set(dls_ids)
        dist = tuple(sorted(
            (k[1], k[2], self._distribution_stamps.get(k, (0,))[0],
             self._stored_distribution_fit(k[1], k[2]) is not None)
            for k in list(self.results)                              # a snapshot: the worker writes
            if isinstance(k, tuple) and len(k) == 3 and k[0] == 'distribution'
            and k[1] in dls_id_set))
        cumulant_fits = tuple(sorted(
            (iid, self._dls_run_sig.get(('cumulants', iid)))
            for iid in dls_ids if ('cumulants', iid) in self.results))
        recipes = tuple(
            (kind, recipe, recipe is not None and recipe.stamp_digest == DlsRunInputs.digest(
                self._dls_run_stamp(recipe.fitted, kind)))
            for kind in POOLED_LINE_KINDS
            for recipe in (self.dls_run_inputs.get((kind, sample_id, fraction)),))
        return (committed, self.settings.skip_initial_channels,
                self.settings.cumulant_method, self.settings.cumulant_fit_cutoff,
                self.settings.cumulant_weighting, self.settings.cumulant_order,
                self.settings.se_estimator, rep, dist,
                self._dls_run_state(sample_id, fraction), recipes, cumulant_fits)

    # ----------------------------------------------------------------------
    # Stored Γ-vs-q² / D-vs-c runs: freshness stamps (the form-factor pattern)
    # ----------------------------------------------------------------------
    def _dls_run_stamp(self, item_ids, kind: Optional[str] = None) -> tuple:
        """Everything a stored Γ-vs-q² / D-vs-c run was computed from: the values a fit
        reads of the measurements it FITTED, their sample's properties among them
        (`_fit_input_signature`, so a label edit leaves the run fresh; their item_ids ride
        inside, as that signature embeds them; the run's saved inputs keep its digest,
        `DlsRunInputs.stamp_digest`) plus the six Settings the run seeds
        -- the cumulant order among them, since the points fit at it -- and, given the run's
        `kind`, whether those runs differ in that line's identity (`identity_mixed`), the
        one name-borne input its result records. Written beside the result by the run
        (`run_gamma_q2` / `run_concentration_extrapolation`), with its kind, and compared
        by `_stored_dls_run` the same way -- the DLS analogue of `_form_factor_run_sig`.
        Without a kind (the load snapshot's `_loaded_value_signature`) the term is absent.
        The fitted set, not the whole fraction: a new measurement loaded beside a run
        leaves that run exactly what the Summary table still shows. The analysis region a
        checked run read is not here: it is the tab's input, not a Setting, and moving it
        later flags the tab's display stale without withdrawing a promoted value; the run
        keeps it in its inputs (`dls_run_inputs`), which re-derive the line it fitted."""
        stamp = (self._fit_input_signature(item_ids), self.settings.skip_initial_channels,
                 self.settings.cumulant_method, self.settings.cumulant_fit_cutoff,
                 self.settings.cumulant_weighting, self.settings.cumulant_order,
                 self.settings.se_estimator)
        if kind is None:
            return stamp
        return stamp + (self.identity_mixed(kind, item_ids),)

    def _stored_dls_run(self, kind: str, sample_id: str, fraction: Optional[str]):
        """The user's stored run of `kind` ('gamma_q2' | 'conc_extrap') for (sample,
        fraction) while it is FRESH -- its stamp still equals what the same inputs give
        now -- else None. A stale run (a committed edit, a Settings change since) is not
        offered; the candidate builder re-derives instead, and the DLS tab flags the run
        stale on its own surface. Unstamped (a result published without its stamp) reads
        as stale, the safe direction. The result itself is runtime state: a reopened
        session has none, and the builder re-derives the Run's own line from the inputs
        it read (`dls_run_inputs`, `_recipe_dls_run`) while they are as fresh by the same
        rule, so the promoted number is the one its persisted Summary Table 2 row keeps."""
        key = (kind, sample_id, fraction)
        res = self.results.get(key)
        stamp = self._dls_run_sig.get(key)
        if res is None or stamp is None:
            return None
        item_ids = [entry[0] for entry in stamp[0]]
        if not self._holds_fitted_runs(sample_id, fraction, item_ids):
            return None
        return res if stamp == self._dls_run_stamp(item_ids, kind) else None

    def _holds_fitted_runs(self, sample_id: str, fraction: Optional[str],
                           item_ids) -> bool:
        """Whether every run a pooled line fitted is still a DLS run of (sample,
        fraction), the set `_pooled_run_inputs` draws from. The stamp cannot say so: it
        carries the fitted runs' composed values, and which sample holds a run is not
        among them, so a move into a sample with the same values (both ids surviving)
        leaves it unchanged. Read by both arms, the stored run (`_stored_dls_run`) and the
        re-derived one (`_recipe_dls_run`)."""
        if sample_id not in self.workspace.samples:
            return False
        held = {lm.item_id for lm in self.workspace.sample_measurements(sample_id, 'dls')
                if lm.committed_params.get('mw_fraction') == fraction}
        return set(item_ids) <= held

    def _recipe_dls_run(self, kind: str, sample_id: str, fraction: Optional[str]):
        """The `kind` line a Run of (sample, fraction) fitted, fitted again from the inputs
        it read (`dls_run_inputs`): `(result, fitted measurements)`, else None. Only while
        those inputs are fresh -- the digest of the stamp the Run stored equals that of
        the same stamp taken now (`_stored_dls_run`'s rule), and the line fits exactly the
        runs the Run fitted -- through the Run's own front half (`_pooled_run_inputs`) with
        its ticks and region, and its engine, a Γ-vs-q² line at the line of rates the Run
        read D from (`DlsRunInputs.line`), so the re-derived run is the fit that was run. A
        refusal yields None, so the builder re-derives its default (candidate isolation).
        Fits on the calling thread."""
        recipe = self.dls_run_inputs.get((kind, sample_id, fraction))
        if (recipe is None
                or not self._holds_fitted_runs(sample_id, fraction, recipe.fitted)
                or recipe.stamp_digest != DlsRunInputs.digest(
                    self._dls_run_stamp(recipe.fitted, kind))):
            return None
        engine = (dls_engine.analyze_gamma_q2 if kind == 'gamma_q2'
                  else dls_engine.extrapolate_diffusion_vs_concentration)
        # The D-vs-c line has no such switch, so its engine takes no `line`.
        line_kw = {'line': recipe.line} if kind == 'gamma_q2' else {}
        try:
            _points, fitted, meas, kw, notes = self._pooled_run_inputs(
                sample_id, fraction, recipe.ticked, recipe.region, kind, {})
            if {lm.item_id for lm in fitted} != set(recipe.fitted):
                return None
            res = self._with_notes(engine(meas, **kw, **line_kw), notes)
            if _pooled_points_dependent(fitted):
                _withhold_regression_ses(res, _REGRESSION_SE_FIELDS[type(res)], fitted)
        except Exception:  # noqa: BLE001 — candidate isolation
            return None
        return res, fitted

    def _stored_run_measurements(self, kind: str, sample_id: str,
                                 fraction: Optional[str]) -> List[LoadedMeasurement]:
        """The measurements a stored Γ-q² / D-vs-c run FITTED, read off its stamp, in
        stamp order; one the workspace no longer holds is skipped. Empty when the run is
        absent or unstamped."""
        stamp = self._dls_run_sig.get((kind, sample_id, fraction))
        if not stamp:
            return []
        return [self.workspace.measurements[entry[0]] for entry in stamp[0]
                if entry[0] in self.workspace.measurements]

    def _dls_run_state(self, sample_id: str, fraction: Optional[str]) -> tuple:
        """The stored Γ-q² / D-vs-c runs for (sample, fraction) as sorted (kind, stamp,
        fresh) triples -- folded into `dls_run_signature` so a first run, a re-run or a
        cleared run moves the candidate memo the way `_form_factor_run_state` does for
        SLS, and so does a rename that flips a run's identity mix, which no committed
        param records (`identity_mixed`). Iterates a snapshot of `self.results` (the run
        writes it on the worker thread)."""
        pairs = [(key[0], self._dls_run_sig.get(key),
                  self._stored_dls_run(key[0], sample_id, fraction) is not None)
                 for key in list(self.results)
                 if isinstance(key, tuple) and len(key) == 3
                 and key[0] in POOLED_LINE_KINDS
                 and key[1] == sample_id and key[2] == fraction]
        return tuple(sorted(pairs, key=lambda p: p[0]))

    # ---- what the DLS sub-tabs draw of a run ----
    # Each DLS sub-tab draws the run it ran from here, under the key the run writes
    # (('cumulants', item_id), ('distribution', item_id, method), ('gamma_q2', sample_id,
    # fraction), ('ddls', sample_id), ...): the run the tab landed, recorded in its tab
    # stamp beside the stored result, else the run a Settings clear superseded. No
    # candidate builder, memo or `_dls_run_state` reads a superseded run or a tab stamp.
    def shown_run(self, key: tuple) -> Optional[ShownRun]:
        """The run the DLS sub-tab that ran `key` draws, or None (`ResultStore.shown`)."""
        return self._store.shown(key)

    def shown_runs(self, kind: str) -> Dict[tuple, ShownRun]:
        """Every run of the result kind `kind` a DLS sub-tab draws, by key."""
        return self._store.shown_of_kind(kind)

    def record_shown_run(self, key: tuple, result, sig, extras=None) -> None:
        """A DLS sub-tab's run of `key` landed `result`, dispatched under the tab's own
        signature `sig`, with `extras` what else the tab draws of it
        (`ResultStore.record_shown`)."""
        self._store.record_shown(key, result, sig, extras)

    def forget_shown_run(self, key: tuple) -> None:
        """A DLS sub-tab's run of `key` was refused or could not start: what the tab drew
        of the key goes, its superseded run included. A stored result stays
        (`ResultStore.forget_shown`); a refusal inside a controller run has withdrawn it
        already."""
        self._store.forget_shown(key)

    def held_run(self, key: tuple) -> Optional[tuple]:
        """What is stored under `key`, for `restore_held_run` (`ResultStore.held`)."""
        return self._store.held(key)

    def restore_held_run(self, key: tuple, held: Optional[tuple]) -> None:
        """Put back what `held_run` read under `key` (`ResultStore.restore`)."""
        self._store.restore(key, held)

    def failure_line(self, key: tuple) -> Optional[str]:
        """Why the DLS sub-tab's last Run of `key` was refused, else None."""
        return self._store.failure(key)

    def replace_run_failures(self, kinds: Iterable[str], failures: Dict[tuple, str]) -> None:
        """A DLS sub-tab's Run replaces every failure line of the result kinds it runs
        (`kinds`) with this Run's (`failures`, keyed like the results)."""
        self._store.replace_failures(kinds, failures)

    def commit(self) -> None:
        """Adopt every pending edit as committed, the calibrations' included, then merge
        each sample whose new identity, a full one, collides with another's
        (`_commit_merges`). Runs no analysis.

        A run whose Mw fraction the commit changes leaves its old fraction, which is swept
        as a removal sweeps it (`_sweep_runs_left`): its Table 2 rows go with their stored
        runs, a cached mode map re-fits its families without the run, and the 'computed'
        values promoted from them are cleared; a picked or typed value stays, and the
        fraction a DLS run joins keeps what it holds, while an SLS run sweeps every fraction
        of its sample, the one it joins included. An SLS replicate average the fits read
        that leaves its sources' fraction ticks them again there, as removing it does
        (`_sources_to_retick`). The sweep runs before the merges, so a row a merge carries
        in is never swept.

        The merges are planned before the commit from the working identities
        (`_commit_merges`), the computation `commit_merge_ask` previews, and applied
        after it through `merge_samples`, so the Update's ask names exactly what it
        drops. A sample whose identity the commit changes (`_identity_edited`) loses its
        blankless-run acknowledgement, collision or not: consent given for one identity
        is not carried to another, and re-giving it costs one dialog."""
        merges = self._commit_merges()
        self._unmeasured_blank_ack -= self._identity_edited()
        refiled = [lm.item_id for lm in self.workspace.measurements.values()
                   if 'mw_fraction' in lm.dirty_keys()]
        owners = self._owners_of_runs(refiled)          # each run's old fraction
        retick = self._sources_to_retick(refiled)       # read there, before the commit
        self.workspace.commit()
        # A calibration stores no k_c: it is computed where it is used, at the wavelength
        # of the SLS data it serves (`committed_k_c`), so a commit copies the fields.
        self.calibration_committed = CalibrationState(
            **self.calibration_working.to_dict())
        # Per-sample overrides: rebuild committed from working (drops any disabled).
        self.sample_calibration_committed = {
            sid: CalibrationState(**cw.to_dict())
            for sid, cw in self.sample_calibration_working.items()}
        self._retick_sources(retick)
        self._sweep_runs_left(refiled, owners)
        for source, target in merges:
            self.merge_samples(source, target)

    def discard(self) -> None:
        """Drop every pending edit: each run's and each sample's working tier and tags,
        and the working calibrations, back to their committed state. Moves no run and
        merges nothing: a merge or a move is a confirmed gesture, undone by moving runs
        back."""
        self.workspace.discard()
        self.calibration_working = CalibrationState(
            **self.calibration_committed.to_dict())
        self.sample_calibration_working = {
            sid: CalibrationState(**cc.to_dict())
            for sid, cc in self.sample_calibration_committed.items()}

    def can_discard(self) -> bool:
        """True when `discard` has anything to drop: a run or a sample holds a pending
        edit, or a calibration does (`is_dirty`)."""
        return self.is_dirty()

    def clear_sample(self, sample_id: str) -> None:
        """Blank the sample's properties (`core.sample.SAMPLE_PROPERTY_FIELDS`) in its
        working tier, each tagged as the user's, so the blank reads as the user's; its
        identity and name stay. Pending until commit, and dropped by
        `discard`. A run's own cells are cleared one by one (`set_param`)."""
        self.workspace.clear_sample(sample_id)

    # ----------------------------------------------------------------------
    # Calibration editing
    # ----------------------------------------------------------------------
    def set_calibration_field(self, key: str, value: Any,
                              sample_id: Optional[str] = None) -> None:
        """Edit a calibration field. With sample_id and a per-sample override
        active, edits that sample's calibration; otherwise the session default.

        Raises ValueError for a standard refractive index that is not a positive
        finite number, a standard temperature that is not finite, or a dark count that
        is not finite, leaving the stored value as it was; a blank (None) standard index
        returns the field to the library, and a blank dark count is 0, readings already
        net of it. The calibration has no wavelength field: it is the SLS data's."""
        cal = self._working_calibration(sample_id)
        if not hasattr(cal, key):
            raise KeyError(f"{key!r} is not a calibration field.")
        if key == 'dark_count_rate':
            # The dark count enters every excess as well as k_c (`compute_excess_rayleigh_
            # ratio`), so a non-finite one would leave every fit offered and refusing.
            if value is None:
                value = 0.0
            elif not math.isfinite(value):
                raise ValueError(
                    f"dark_count_rate must be a finite number, got {value!r}.")
        if key == 'standard_temperature_C':
            # Checked at entry, where every caller meets it, as the index and the dark
            # count are: a non-finite temperature gives a NaN or infinite Rayleigh ratio,
            # and with it a k_c the run would mark calibrated. A library-tagged index
            # follows the temperature by construction (`CalibrationState.standard_index`).
            if value is None or not math.isfinite(value):
                raise ValueError(
                    f"standard_temperature_C must be a finite number, got {value!r}.")
        if key == 'standard_refractive_index':
            # A typed value is the user's: tagged so, and never re-proposed away
            # (invariant 3). A CLEARED field goes back to the library -- the one way
            # to resume tracking after typing -- which stores no number: the library's
            # value is evaluated where it is used, at the SLS data's wavelength and the
            # standard's temperature, and is blank only where the form gives none.
            if value is None:
                cal.standard_refractive_index = None
                cal.standard_refractive_index_source = 'library'
            else:
                # Checked at entry, where every caller meets it, so a value the index
                # correction cannot use never reaches a commit.
                if not (math.isfinite(value) and value > 0):
                    raise ValueError(
                        f"standard_refractive_index must be a positive finite number, "
                        f"got {value!r}.")
                cal.standard_refractive_index = value
                cal.standard_refractive_index_source = 'user'
            return
        setattr(cal, key, value)

    def preview_k_c(self, sample_id: Optional[str] = None) -> Optional[float]:
        """k_c from the working calibration in scope (sample override or session), at the
        wavelength in scope (`calibration_wavelength_nm`): None with no calibrant
        intensity, with no wavelength in scope (no SLS data loaded), or where the
        calibration serves SLS samples at more than one wavelength
        (`calibration_withheld`). Raises where the constant cannot be computed, so the
        panel shows the reason before the commit."""
        cal = self._working_calibration(sample_id)
        lam = self._calibration_wavelength_nm(sample_id, 'working')
        if lam is None or self._calibration_withheld(sample_id, 'working'):
            return None
        return cal.compute_k_c(lam)

    def committed_k_c(self, sample_id: Optional[str] = None) -> Optional[float]:
        """k_c from the committed calibration in scope, at the wavelength in scope, under
        the same rule as `preview_k_c`, a raise reading as no k_c: the constant the SLS
        run of `sample_id` applies (`_paired_rayleigh_for_sample`)."""
        cal = self._committed_calibration(sample_id)
        lam = self._calibration_wavelength_nm(sample_id, 'committed')
        if lam is None or self._calibration_withheld(sample_id, 'committed'):
            return None
        try:
            return cal.compute_k_c(lam)
        except (TypeError, ValueError):
            # Uncomputable (an unspecified geometry, a reading the constant refuses):
            # the result is flagged uncalibrated rather than the run crashing; the
            # preview has already shown the reason. Fail-loud on the preview, degrade
            # gracefully on the run.
            return None

    def calibration_standard_index(self, sample_id: Optional[str] = None
                                   ) -> Optional[float]:
        """The standard refractive index the working calibration in scope uses at the
        wavelength in scope (`CalibrationState.standard_index`): a typed one as typed, a
        library-tagged one the library's there, None with no wavelength in scope or where
        the library gives no number. What the panel's index field shows."""
        return self._working_calibration(sample_id).standard_index(
            self._calibration_wavelength_nm(sample_id, 'working'))

    def calibration_wavelength_nm(self, sample_id: Optional[str] = None) -> Optional[float]:
        """The SLS data's wavelength the working calibration in scope is evaluated at
        (`_calibration_wavelength_nm`), or None with none in scope. What the panel's
        read-only wavelength line shows."""
        return self._calibration_wavelength_nm(sample_id, 'working')

    def calibration_scope_wavelengths_nm(self, sample_id: Optional[str] = None
                                         ) -> Tuple[float, ...]:
        """The distinct wavelengths of the SLS samples the working calibration in scope
        serves (`_calibration_scope_wavelengths_nm`), empty with no SLS data."""
        return self._calibration_scope_wavelengths_nm(sample_id, 'working')

    def session_calibration_unused(self) -> bool:
        """Whether SLS data is loaded and the session calibration serves none of it, every
        sample with SLS data having its own (working) calibration."""
        return bool(self.samples_with_sls()) and not self._calibration_scope(None, 'working')

    def calibration_withheld(self, sample_id: Optional[str] = None) -> bool:
        """Whether the working calibration in scope applies no k_c because it serves SLS
        samples at more than one wavelength (`_calibration_withheld`)."""
        return self._calibration_withheld(sample_id, 'working')

    def preview_calibration_note(self, sample_id: Optional[str] = None) -> Optional[str]:
        """Every note the working calibration in scope owes the user, one per line, or
        None. Mirrors preview_k_c; the GUI surfaces it next to k_c.

        Began as the toluene-temperature extrapolation note alone; the
        siblings joined it on the same surface, because each is a precondition of
        the calibration the k_c line alone cannot show: the Rayleigh ratio's wavelength
        extrapolation at the SLS data's wavelength, a blank, off-library or extrapolated
        standard index, and a calibration that serves SLS samples at more than one
        wavelength, which applies no k_c to any of them (`_calibration_withheld`).
        Disclosures, never gates: the fields stay the user's to set, and every run
        still computes.
        """
        cal = self._working_calibration(sample_id)
        lam = self._calibration_wavelength_nm(sample_id, 'working')
        parts = [
            cal.temperature_extrapolation_note(),
            cal.wavelength_extrapolation_note(lam),
            cal.standard_index_note(lam),
            self._withheld_calibration_note(sample_id),
        ]
        lines = [p for p in parts if p]
        return '\n'.join(lines) if lines else None

    def _sls_data_wavelengths_nm(self, sample_id: Optional[str]) -> List[float]:
        """The distinct wavelengths (committed) the SLS measurements are composed with,
        each its sample's: the sample's own when one is named, else every SLS
        measurement's in the session. Distinct and usable as `_distinct_wavelengths`
        judges them, the one rule; each an identity form, a bucket label to compare and
        list, never a wavelength to compute with."""
        ws = self.workspace
        if sample_id is not None and sample_id in ws.samples:
            items = list(ws.sample_measurements(sample_id, 'sls'))
        else:
            items = [lm for lm in ws.measurements.values() if lm.kind == 'sls']
        return list(_distinct_wavelengths(
            composed_fields(lm, ws.samples.get(lm.sample_id))['wavelength_nm']
            for lm in items))

    def _calibration_scope(self, sample_id: Optional[str], tier: str) -> List[str]:
        """The SLS samples the calibration in scope of `sample_id` serves, in creation
        order, `tier` ('working' | 'committed') naming the overrides read: a per-sample
        override's, its sample; the session calibration's, every sample with SLS data
        and no override."""
        store = (self.sample_calibration_committed if tier == 'committed'
                 else self.sample_calibration_working)
        if sample_id is not None and sample_id in store:
            return [sample_id]
        ws = self.workspace
        return [sid for sid in ws.samples
                if sid not in store and ws.sample_measurements(sid, 'sls')]

    def _calibration_scope_wavelengths_nm(self, sample_id: Optional[str],
                                          tier: str) -> Tuple[float, ...]:
        """The distinct (committed) wavelengths of the samples `_calibration_scope`
        names, by `_distinct_wavelengths`, the one rule: identity forms, to count and
        list."""
        return _distinct_wavelengths(
            lam for sid in self._calibration_scope(sample_id, tier)
            for lam in self._sls_data_wavelengths_nm(sid))

    def _sample_sls_wavelength_nm(self, sample_id: Optional[str]) -> Optional[float]:
        """The committed wavelength `sample_id`'s SLS series are composed with
        (`composed_fields`, the sample's one wavelength), as stated, or None where the
        sample has no SLS series or the wavelength is not one `_distinct_wavelengths`
        accepts."""
        ws = self.workspace
        if sample_id is None or sample_id not in ws.samples:
            return None
        for lm in ws.sample_measurements(sample_id, 'sls'):
            lam = composed_fields(lm, ws.samples.get(lm.sample_id))['wavelength_nm']
            return float(lam) if _distinct_wavelengths([lam]) else None
        return None

    def _calibration_wavelength_nm(self, sample_id: Optional[str],
                                   tier: str) -> Optional[float]:
        """The wavelength the calibration in scope of `sample_id` is evaluated at: the
        named sample's own when it has SLS data, else the one wavelength of the samples
        the calibration serves (the first of them's, as stated), else None -- no SLS
        data in scope, or samples at more than one."""
        own = self._sample_sls_wavelength_nm(sample_id)
        if own is not None:
            return own
        if len(self._calibration_scope_wavelengths_nm(sample_id, tier)) != 1:
            return None
        for sid in self._calibration_scope(sample_id, tier):
            lam = self._sample_sls_wavelength_nm(sid)
            if lam is not None:
                return lam
        return None

    def _calibration_withheld(self, sample_id: Optional[str], tier: str) -> bool:
        """True when the calibration in scope of `sample_id` holds a calibrant reading and
        serves SLS samples at more than one wavelength."""
        # One calibrant reading belongs to one laser: k_c is the standard's Rayleigh ratio
        # at the measurement wavelength over its intensity on the same detector (Theory-
        # and-Equations-Guide §1.7), and the program cannot tell which laser a reading was
        # taken on. So a calibration that holds a reading and serves SLS samples at more
        # than one wavelength applies no k_c to any of them: they take the uncalibrated
        # path (Mw and absolute A2 flagged, Rg and 2 A2 Mw unaffected) until the samples
        # measured on the other laser get their own calibration (Per-sample calibration)
        # with that laser's reading.
        cal = (self._committed_calibration(sample_id) if tier == 'committed'
               else self._working_calibration(sample_id))
        return (cal.calibrant_intensity is not None
                and len(self._calibration_scope_wavelengths_nm(sample_id, tier)) > 1)

    def _withheld_calibration_note(self, sample_id: Optional[str]) -> Optional[str]:
        """The panel's line for a working calibration that applies no k_c because it serves
        SLS samples at more than one wavelength (`_calibration_withheld`): the wavelengths
        and the remedy, the same whichever of its samples is in focus. None otherwise."""
        if not self._calibration_withheld(sample_id, 'working'):
            return None
        names = [f'{lam:g}' for lam in
                 self._calibration_scope_wavelengths_nm(sample_id, 'working')]
        listed = ', '.join(names[:-1]) + ' and ' + names[-1]
        return (
            f"This calibration serves SLS samples measured at {listed} nm, and one "
            f"calibrant reading belongs to one laser, so no k_c is applied to any of them: "
            f"their Mw and absolute A2 are flagged uncalibrated (Rg and 2 A2 Mw are "
            f"unaffected). Give the samples measured on the other laser their own "
            f"calibration (Per-sample calibration) with that laser's reading.")

    # ---- per-sample calibration override (session-wide is the default) ----
    def has_sample_calibration(self, sample_id: str) -> bool:
        """True if this sample carries its own calibration (working) override."""
        return sample_id in self.sample_calibration_working

    def enable_sample_calibration(self, sample_id: str) -> None:
        """Give the sample its own calibration, seeded from the session default."""
        if sample_id not in self.sample_calibration_working:
            self.sample_calibration_working[sample_id] = CalibrationState(
                **self.calibration_working.to_dict())

    def disable_sample_calibration(self, sample_id: str) -> None:
        """Drop the sample's override; it returns to the session calibration."""
        self.sample_calibration_working.pop(sample_id, None)
        self.sample_calibration_committed.pop(sample_id, None)

    def _working_calibration(self, sample_id: Optional[str]) -> CalibrationState:
        if sample_id is not None and sample_id in self.sample_calibration_working:
            return self.sample_calibration_working[sample_id]
        return self.calibration_working

    def _committed_calibration(self, sample_id: Optional[str]) -> CalibrationState:
        if sample_id is not None and sample_id in self.sample_calibration_committed:
            return self.sample_calibration_committed[sample_id]
        return self.calibration_committed

    def _calibration_for_sample(self, sample_id: str) -> CalibrationState:
        """Resolver used by analysis: committed per-sample override, else session."""
        return self.sample_calibration_committed.get(
            sample_id, self.calibration_committed)

    def calibration_fields(self, sample_id: Optional[str] = None) -> Dict[str, Any]:
        """The in-scope working calibration (per-sample override or session) as a
        dict, for the GUI to populate its fields."""
        return self._working_calibration(sample_id).to_dict()

    # ----------------------------------------------------------------------
    # Grouping: merge and move, and the confirm each asks
    # ----------------------------------------------------------------------
    def merge_samples(self, source: str, target: str) -> MergePlan:
        """Merge sample `source` into `target`; returns the losses `merge_ask` names.

        The workspace merges first (`Workspace.merge_samples`): the source's runs move,
        the stored results merge by tier, the sample's fields keep the target's value
        each, the source's Table-2 rows move to the target, a row under a key the target
        files already dropped, and the source is deleted. What the merge must know of the two samples' picks and
        of the source's rows is read before it (`_picks_before_merge`), since it moves
        the source's pick and files or drops the source's rows. Then every controller
        store keyed by the source follows it into the target, a Mode Map family of a name
        the kept sample already uses carried apart under a free `' (n)'`, since a merge
        pools no family; each pick on the kept sample stays on the result it was made
        from or names none there (`_carry_merged_stores`); and the load snapshot and the
        cleared-value record keep, slot by slot, the record that describes what the
        merged slot holds (`_keep_records_of_merged_slots`). Everything else the source
        owned goes with it (`_purge_sample_stores`): its cached fits, run stamps and memo
        entries, since a
        cached fit is a function of the membership the merge changed; the inputs its
        pooled Runs read, which move only with their fits; and its blankless-run
        acknowledgement, consent to a disclosure rather than work, dropped and never
        carried. The target's cached fits, run stamps and memo entries are dropped too,
        as a move drops both samples': each read the target's runs before the merge, and
        a Mode Map family re-fit before the next Run would otherwise read the target's
        map from before it, which holds none of the source's points, and drop a
        carried-in family's row. The inputs the target's pooled Runs read go with its
        fits, as the source's do, so no surface offers "as run in the DLS tab" a Run no
        tab draws, re-derived from them. A store keyed by a sample id added to the
        controller later joins this carry or this purge; left out, it would keep entries
        under an id no sample holds. Raises KeyError for an unknown sample and ValueError when
        `source` is `target`. The confirm (`merge_ask`) is read before all of it and
        names the same values: a pick re-keyed here keeps its value."""
        before = self._picks_before_merge(source, target)
        plan = self.workspace.merge_samples(source, target)
        self._carry_merged_stores(source, target, before)
        self._keep_records_of_merged_slots(source, target)
        self._purge_sample_stores({source})
        for k in [k for k in self.dls_run_inputs if k[1] == target]:
            del self.dls_run_inputs[k]
        self._store.prune_owners(lambda owner: owner != target)
        return plan

    def _picks_before_merge(self, source: str, target: str) -> Dict[Optional[str], tuple]:
        """What a merge of `source` into `target` reads of the two samples before the
        workspace merge moves the source's pick and files or drops its Table-2 rows, per
        fraction the source holds a result, a row or mode-map picks in: the source's Rh
        and the target's (`_rh_record`); the source's mode-family rows, by source set;
        the keys of the stored results a pick can name whose rows the target files, its
        own and the source's that the workspace merge drops beside them; and the keys of
        the source's rows of such results that the target files none of, which the
        workspace merge moves onto the target (`_summary_row_key`, each). Empty for an
        unknown sample or a sample merged into itself, which the workspace merge refuses.
        Read by `_carry_merged_stores`."""
        ws = self.workspace
        src, dst = ws.samples.get(source), ws.samples.get(target)
        if src is None or dst is None or source == target:
            return {}
        rows = [r for r in ws.sample_rh_rows.values() if r.sample_id in (source, target)]
        filed = {(r.source_kind, r.source_set) for r in rows if r.sample_id == target}
        fractions = (set(src.fraction_results)
                     | {r.fraction for r in rows if r.sample_id == source}
                     | {frac for (sid, frac) in self.mode_picks if sid == source})
        before: Dict[Optional[str], tuple] = {}
        for frac in fractions:
            here = [r for r in rows if r.fraction == frac]
            structural = [(r, self._summary_row_key(r)) for r in here
                          if r.source_kind != 'mode_family']
            claimed = {k for r, k in structural if (r.source_kind, r.source_set) in filed}
            incoming = {k for r, k in structural if r.sample_id == source
                        and (r.source_kind, r.source_set) not in filed}
            claimed.discard(None)
            incoming.discard(None)
            family_rows = {r.source_set: r for r in here
                           if r.sample_id == source and r.source_kind == 'mode_family'}
            before[frac] = (_rh_record(src.fraction_results.get(frac)),
                            _rh_record(dst.fraction_results.get(frac)),
                            family_rows, claimed, incoming)
        return before

    def _carry_merged_stores(self, source: str, target: str,
                             before: Dict[Optional[str], tuple]) -> None:
        """Follow a merge of `source` into `target` in every controller store that is user
        state: the SLS masks, the mode-map picks and recorded sets, and the per-sample
        calibration overrides. A colliding MASK is merged as a set union (a mask means
        "don't trust this point", and the honest merge of two don't-trust lists is both
        lists; over-masking a coincident point stays visible and reversible). A colliding
        CALIBRATION keeps the target's -- one sample holds one calibration, so a winner is
        structurally forced -- and the loser is NAMED in the ask
        (`_calibration_merge_losses`).

        Then each pick on the kept sample stays on the result it was made from, or names
        none there, as the target's own pick and the source's moved one each read
        (`before`, from `_picks_before_merge`, the workspace merge having run since):

        - A merge pools no mode family. An incoming family whose label a kept family holds,
          whatever either is bound to, takes the first free `' (n)'`
          (`_free_family_label`); so does one whose label the kept sample's own pick holds
          as a removed family's name, so that pick stays unlisted and the next Mode Map
          Run names it, and the free label skips any label such a pick holds. A renamed
          family's rows and the source's pick of it follow it (`_rekey_mode_family`). An
          incoming family left empty beside a kept family of its name, every pick value
          of it claimed by a kept family, is not carried, and its rows go.
        - The source's pick of a family already gone, or of one not carried, landing where
          a kept family holds its label, is re-keyed to a label no family holds, its value
          and label kept, so it stays unlisted and the next Mode Map Run names it.
        - The source's pick of a stored result under a structural key (a replicate
          average's, a pooled line's stored Run's) whose row the target also files takes
          that key's sibling-sample form under the source's id (`_sibling_source_id`), its
          kind kept; so does the target's own pick under such a key, where the target
          files no row of it and the source brings one, under the target's id. Sample ids
          are never reused, and a sample is offered no candidate under its own id in that
          form (`_sibling_source_id`), so the pick names no result on the kept sample and
          reads unlisted. A Run of its kind replaces it as it replaces any other pick, and
          names the pick it replaced once it lands; it asks first only when the Settings
          confirm `confirm_run_replaces_pick` is on, which it is not by default.

        A pick of a family or a row that came along unrenamed follows it unchanged."""
        for (sid, frac) in [k for k in self.sls_masks if k[0] == source]:
            mask = self.sls_masks.pop((sid, frac))
            existing = self.sls_masks.get((target, frac))
            if existing is None:
                self.sls_masks[(target, frac)] = mask
            else:
                existing.masked_angles |= mask.masked_angles
                existing.masked_concentrations |= mask.masked_concentrations
                existing.masked_points |= mask.masked_points
                existing.masked_series |= mask.masked_series
                existing.masked_series_points |= mask.masked_series_points
        kept = self.workspace.samples.get(target)
        results = kept.fraction_results if kept is not None else {}
        # Where the kept sample holds the source's Rh now, read before a pick is re-keyed.
        ours = {frac for frac, (source_rh, target_rh, *_keys) in before.items()
                if _rh_record(results.get(frac)) == source_rh != target_rh}
        carried: Dict[Optional[str], Set[str]] = {}    # the source families' last labels

        def _relabel(fam, frac, taken, *, pick=True) -> None:
            """File the incoming family `fam` under the first free label, its rows with
            it and, with `pick`, the source's pick of it."""
            old = fam.label
            fam.label = self._free_family_label(target, frac, old, taken)
            self._rekey_mode_family(target, frac, old, fam.label,
                                    before[frac][2] if frac in before else {},
                                    pick=pick and frac in ours)

        # Mode-map picks carry family by family, and a merge pools no family: two
        # families of one name on two samples share only the name, which says nothing of
        # the mode each holds, so an incoming family whose label the kept map holds takes
        # the first free ' (n)', its rows and the source's pick of it with it, whatever
        # either is bound to. A family of a new label appends. A duplicated ROLE keeps the
        # TARGET's designation (a display designation, not data -- one deterministic
        # winner, like the calibration).
        for (sid, frac) in [k for k in self.mode_picks if k[0] == source]:
            mp = self.mode_picks.pop((sid, frac))
            existing_mp = self.mode_picks.get((target, frac))
            # An incoming label the kept sample's own pick holds as a removed family's
            # name: a family filed under it would capture the pick. The source's own pick
            # holds none, its families being live.
            held_labels = set() if frac in ours else {
                f.label for f in mp.families
                if self._label_a_pick_holds(target, frac, f.label)}
            if existing_mp is None:
                for fam in mp.families:
                    if fam.label in held_labels:
                        _relabel(fam, frac, {f.label for f in mp.families})
                self.mode_picks[(target, frac)] = mp
                carried[frac] = {f.label for f in mp.families}
                continue
            # The map keeps the TARGET's line of rates where the user set it, else the
            # source's: a set line is the user's, and an unset one follows the seed.
            if existing_mp.line is None:
                existing_mp.line = mp.line
            # Manual bounds carry with the merge (this branch iterated only
            # the families and silently dropped them, reverting the next
            # map Run to the automatic split). item_ids are globally
            # unique, so a same-key collision means the same run --
            # target-wins, the store family's standing direction.
            for iid, bs in mp.manual_bounds.items():
                existing_mp.manual_bounds.setdefault(iid, bs)
            for fam in mp.families:
                held = existing_mp.family(fam.label)
                # Single ownership survives the merge: a pick value some
                # TARGET-side family already claims is dropped from the
                # incoming family before it lands, whatever the labels --
                # else two families silently fit the same extracted mode.
                # The target's claim wins (the same target-wins direction
                # as the calibration and the role below).
                fam.picks = {p for p in fam.picks
                             if not any(o.has_pick(p[0], p[1])
                                        for o in existing_mp.families)}
                # The (picks, bound, state) invariant survives the merge: an emptied
                # family arrives UNBOUND, free to bind at its next pick.
                if not fam.picks:
                    fam.bound = False
                    fam.polarization_state = None
                taken = ({f.label for f in existing_mp.families}
                         | {f.label for f in mp.families})
                if held is not None and not fam.picks:
                    # Emptied beside a kept family of its name, it is not carried: its
                    # rows, filed apart from that family's first, go as a removed
                    # family's do (`remove_mode_family`), and the source's pick of it is
                    # left to the pass below.
                    _relabel(fam, frac, taken, pick=False)
                    self.remove_mode_family(target, frac, fam.label)
                    continue
                if fam.role and any(f.role == fam.role
                                    for f in existing_mp.families):
                    fam.role = ''                # target's holder wins
                if held is not None or fam.label in held_labels:
                    _relabel(fam, frac, taken)
                existing_mp.families.append(fam)
                carried.setdefault(frac, set()).add(fam.label)
        # The source's pick of a family already gone, or of one not carried, names no
        # family it lands beside: a kept family of its label would capture it at the next
        # Mode Map Run. Its key takes a label no family holds, its value and label kept,
        # so the Run names it.
        for frac in ours:
            r = results.get(frac)
            kept_mp = self.mode_picks.get((target, frac))
            if (r is None or kept_mp is None or r.rh_source != 'picked'
                    or r.rh_kind != 'dls_mode_family'):
                continue
            hit = next(((f.label, line) for f in kept_mp.families
                        if f.label not in carried.get(frac, ())
                        for line in dls_engine.RATE_LINES
                        if result_key_matches(r, 'rh', 'dls_mode_family',
                                              mode_family_source_set(f.label, frac, line))),
                       None)
            if hit is not None:
                label, line = hit
                gone = self._free_family_label(target, frac, label,
                                               {f.label for f in kept_mp.families})
                set_result_key(r, 'rh', 'dls_mode_family',
                               mode_family_source_set(gone, frac, line))
        # A pick of a stored result under a key whose row on the kept sample is now another
        # sample's would name that result: the source's pick where the target files the
        # row, the target's own where the row moved in from the source. It takes the key's
        # sibling-sample form under the id of the sample it was picked on.
        for frac, (_src, _dst, _rows, claimed, incoming) in before.items():
            r = results.get(frac)
            if r is None or r.rh_source != 'picked':
                continue
            picked_on, taken = (source, claimed) if frac in ours else (target, incoming)
            if (r.rh_kind, r.rh_source_id) in taken:
                set_result_key(r, 'rh', r.rh_kind,
                               _sibling_source_id(picked_on, r.rh_source_id))
        # Recorded mode sets carry by LIST-APPEND: set_ids are unique and
        # the entries frozen, so there are no merge semantics to invent --
        # a collision simply shows both sets in the (creation-ordered)
        # list, each with its own provenance.
        for (sid, frac) in [k for k in self.mode_sets if k[0] == source]:
            sets = self.mode_sets.pop((sid, frac))
            self.mode_sets.setdefault((target, frac), []).extend(sets)
        for store in (self.sample_calibration_working,
                      self.sample_calibration_committed):
            cal = store.pop(source, None)
            if cal is not None:
                store.setdefault(target, cal)

    def _purge_sample_stores(self, gone: AbstractSet[str]) -> None:
        """Drop every entry a controller store keeps for the samples `gone`, user state and
        cache alike: the SLS masks, the mode-map picks and recorded sets, the per-sample
        calibrations, the inputs each pooled Run read, the stored results with their run
        stamps, what the DLS sub-tabs draw of them and both candidate memos
        (`ResultStore.prune_owners`), the load snapshot and the cleared-value record, and
        the blankless-run acknowledgement. The one purge behind a merge's source, a sample
        a removal empties and `remove_sample`."""
        if not gone:
            return
        self.sls_masks = {k: v for k, v in self.sls_masks.items() if k[0] not in gone}
        self.mode_picks = {k: v for k, v in self.mode_picks.items() if k[0] not in gone}
        self.mode_sets = {k: v for k, v in self.mode_sets.items() if k[0] not in gone}
        for store in (self.sample_calibration_working,
                      self.sample_calibration_committed):
            for sid in [s for s in store if s in gone]:
                store.pop(sid)
        for k in [k for k in self.dls_run_inputs if k[1] in gone]:
            del self.dls_run_inputs[k]
        # A results key is ('kind', owner_id, ...), the owner a sample id for a
        # per-sample result (SLS, Γ-q², the mode map) or an item id for a per-measurement
        # one (DLS); the store prunes the stamps and both memos by the same owner test.
        self._store.prune_owners(lambda owner: owner not in gone)
        for record in (self._load_snapshot, self._cleared_values):
            for k in [k for k in record if k[0] in gone]:
                del record[k]
        self._unmeasured_blank_ack -= set(gone)

    def _keep_records_of_merged_slots(self, old_sid: str, new_sid: str) -> None:
        """After `old_sid` merged into `new_sid`, keep for each (fraction, quantity) slot
        either sample holds a record of the load-snapshot or cleared-value record that
        describes what the merged slot now holds, read off the slot itself: a load
        snapshot (`_load_snapshot`) describes a 'computed' or 'picked' value by its stored
        key, a cleared-value record (`_cleared_values`) an empty slot; a kept snapshot still
        holds the inputs its fit read at the load, so a source whose runs the merge changed
        no longer compares equal (`_held_since_load`). The target's record is
        kept when it does, as `_merge_fraction_results` keeps the target's value on a
        tie; otherwise the old sample's moves in when it does (its value won the slot);
        otherwise neither is kept. The old sample's other records go with it."""
        target = self.workspace.samples.get(new_sid)
        records = (self._load_snapshot, self._cleared_values)
        slots = {k[1:] for record in records for k in record if k[0] in (old_sid, new_sid)}
        for frac, q in slots:
            r = None if target is None else target.fraction_results.get(frac)
            value = None if r is None else getattr(r, RESULT_VALUE_FIELDS[q])
            empty = absent(value)
            computed_key = (None if empty or getattr(r, f'{q}_source') not in (
                'computed', 'picked') else
                (getattr(r, f'{q}_kind'), getattr(r, f'{q}_source_id')))
            for record in records:
                snapshot = record is self._load_snapshot
                mine = record.get((new_sid, frac, q))
                theirs = record.pop((old_sid, frac, q), None)
                keep_mine, take_theirs = (
                    entry is not None and (
                        computed_key is not None and tuple(entry[:2]) == computed_key
                        if snapshot else empty)
                    for entry in (mine, theirs))
                if keep_mine:
                    continue
                record.pop((new_sid, frac, q), None)
                if take_theirs:
                    record[(new_sid, frac, q)] = theirs

    # ---- the confirm a merge, a move or a colliding commit asks (BEFORE the act) ----
    def _identity_edited(self) -> Set[str]:
        """The samples whose identity the next commit changes: `sample_group_key` of the
        committed and of the working polymer, solvent, nominal temperature and wavelength
        differ, so a rename only in case or a temperature or wavelength within its bucket
        changes none."""
        return {sid for sid, s in self.workspace.samples.items()
                if sample_group_key(*(s.working.get(f) for f in IDENTITY_FIELDS))
                != sample_group_key(*(s.committed.get(f) for f in IDENTITY_FIELDS))}

    def _commit_merges(self) -> List[Tuple[str, str]]:
        """The merges the next commit makes, as (source, target) pairs in the order it
        applies them, planned from the samples' working identities: the computation behind
        both `commit` and `commit_merge_ask`.

        A sample merges when the commit changes its identity (`_identity_edited`) onto a
        full identity (`identity_is_full`) another sample will hold. Of the samples that
        will share that identity, the target is the first, in creation order, whose
        identity the commit leaves as it is, else the first of them all; every other
        sample whose identity changed merges into it. A sample whose identity the commit
        leaves alone merges into nothing, so two samples a deliberate split made of one
        identity stay apart, and so do two samples that come to share a partial identity,
        as two loads of it made them."""
        ws = self.workspace
        edited = self._identity_edited()
        groups: Dict[tuple, List[str]] = {}
        for sid, s in ws.samples.items():
            key = sample_group_key(*(s.working.get(f) for f in IDENTITY_FIELDS))
            groups.setdefault(key, []).append(sid)
        merges: List[Tuple[str, str]] = []
        for key, sids in groups.items():
            changed = [sid for sid in sids if sid in edited]
            # An identity edit merges only onto a full identity, the rule a load joins by
            # (`identity_is_full`): a blank two samples share is no evidence that they are
            # one material at one wavelength, so typing one field into two samples a
            # load kept apart, each still missing another, leaves them two samples. They
            # are made one by giving both the full identity, or by Merge into….
            if len(sids) < 2 or not changed or not identity_is_full(key):
                continue
            target = ([sid for sid in sids if sid not in changed] or changed)[0]
            merges.extend((sid, target) for sid in changed if sid != target)
        return merges

    def _planned_workspace(self, *, commit: bool = False,
                           merges: Sequence[Tuple[str, str]] = (),
                           moves: Optional[Tuple[List[str], str]] = None):
        """A copy of the workspace with a gesture applied, and the losses its merges
        name: `(workspace, [MergeLoss])`. The act's own primitives run on the copy
        (`Workspace.commit`, then each `Workspace.merge_samples` in order, then
        `Workspace.move_runs(*moves)`), so an ask computed from it and the act agree by
        construction, a second merge into one target included. The raw arrays and the
        traces, which no gesture writes, are shared with the live workspace rather than
        copied."""
        ws = self.workspace
        memo: Dict[int, Any] = {id(lm.raw): lm.raw for lm in ws.measurements.values()}
        memo[id(ws.traces)] = ws.traces
        planned = copy.deepcopy(ws, memo)
        if commit:
            planned.commit()
        losses: List[MergeLoss] = []
        for source, target in merges:
            losses.extend(planned.merge_samples(source, target).losses)
        if moves is not None:
            planned.move_runs(*moves)
        return planned, losses

    def _calibration_merge_losses(self, merges: Sequence[Tuple[str, str]],
                                  planned: Workspace) -> List[MergeLoss]:
        """The per-sample calibration overrides the merges, in order, would drop.

        A merged sample holds ONE calibration, so a collision is resolved target-wins by
        construction, a first arrival filling a target that had none; the hand-entered
        loser is NAMED in the ask (the deliberate exception to the results-only ask,
        because a discarded override silently rescales the absolute Mw). Mirrors
        `_carry_merged_stores`' apply exactly: the same pairs, the same order. Each
        override's k_c is computed at the merged sample's wavelength, read off `planned`
        (`_planned_workspace`, the gesture applied): a merge across two stated
        wavelengths is refused (`core.workspace.cross_wavelength_refusal`), so it is the
        one wavelength both calibrations would serve. A k_c with no finite value (no
        calibrant reading, no usable wavelength, a constant the inputs cannot give) is
        named in words, which the ask prints as they are."""
        store = self.sample_calibration_working

        def _kc(sid, merged):
            cal = store.get(sid)
            sample = planned.samples.get(merged)
            lam = None if sample is None else sample.wavelength_nm
            try:
                v = (cal.compute_k_c(float(lam))
                     if cal is not None and _distinct_wavelengths([lam]) else None)
            except (TypeError, ValueError):
                v = None
            if v is None or not math.isfinite(v):
                return 'cannot be computed'
            return float(v)

        losses: List[MergeLoss] = []
        holder = {target: target for _source, target in merges if target in store}
        for source, target in merges:
            if source not in store:
                continue
            kept = holder.get(target)
            if kept is None:
                holder[target] = source
                continue
            losses.append(MergeLoss(
                sample_id=source, fraction=None, quantity='calibration',
                value=_kc(source, target), tier='user', label='per-sample calibration',
                kind='merge', kept_sample_id=kept, kept_value=_kc(kept, target),
                kept_tier='user'))
        return losses

    def _sample_ask(self, *, commit: bool = False,
                    merges: Sequence[Tuple[str, str]] = (),
                    moves: Optional[Tuple[List[str], str]] = None) -> SampleAsk:
        """The confirm a gesture asks: the stored values its merges drop (the workspace's
        losses and the per-sample calibrations) and the series whose solvent blank it
        switches, both read off one planned copy (`_planned_workspace`). A commit's blank
        switches read the series' working blank pick now, as the commit will commit it."""
        planned, losses = self._planned_workspace(commit=commit, merges=merges, moves=moves)
        return SampleAsk(losses=losses + self._calibration_merge_losses(merges, planned),
                         blank_switches=self._blank_switches_planned(
                             planned, use_working=commit))

    def merge_ask(self, source: str, target: str) -> SampleAsk:
        """What merging `source` into `target` asks about, read before the act by the
        computation `merge_samples` runs: the deliberate-tier results, the per-sample
        calibration and the sample fields the merge drops, and the series whose blank it
        switches."""
        return self._sample_ask(merges=[(source, target)])

    def move_ask(self, item_ids, sample_id: str) -> SampleAsk:
        """What moving `item_ids` into `sample_id` asks about: the series whose solvent
        blank the move switches (a move carries nothing and drops no value the user
        picked or typed, so `losses` is empty). Raises ValueError where the act would
        (`Workspace.move_runs`, runs at two stated wavelengths), since the ask runs the
        act on a planned copy."""
        return self._sample_ask(moves=(list(item_ids), sample_id))

    def commit_merge_ask(self) -> SampleAsk:
        """What the next commit asks about, read on the GUI main thread before `commit()`:
        the values its merges drop (`_commit_merges`, planned from the working identities
        the commit adopts, onto a full identity only) and the series whose blank the commit
        switches, by a merge or by a concentration it commits. Empty for the ordinary
        commit."""
        return self._sample_ask(commit=True, merges=self._commit_merges())

    def sample_ask_message(self, ask: SampleAsk) -> str:
        """Dialog body for the confirm before a merge drops stored values or a merge or a
        move switches a series' solvent blank.

        One spelling for EVERY asking surface (the GUI sites that read `merge_ask`,
        `move_ask` or `commit_merge_ask` before their mutating call). Names per value what
        is kept and what is dropped: a result keeps the higher provenance and the
        surviving sample wins a tie; a sample field keeps the target's; each parenthetical
        says whose value it WAS ("from ..."), never where it ends up, each sample by its
        display name. Then each blank switch, in the removal confirm's sentences
        (`blank_switch_message`). The GUI shows this with Yes/Cancel, Cancel as the
        default, and Cancel applies nothing.
        """
        titles = {**RESULT_QUANTITY_TITLES, 'calibration': 'Calibration (k_c)'}
        tiers = {'user': 'hand-entered', 'picked': 'picked'}
        origins = {'user': 'typed', None: 'no source'}

        def as_text(value):
            if value is None:
                return 'blank'
            if isinstance(value, float):
                return f'{value:g}'
            return str(value)

        def name(sid):
            s = self.workspace.samples.get(sid)
            return sid if s is None else sample_display_name(s)

        lines = []
        for x in ask.losses:
            if x.kind == 'property':
                lines.append(
                    f'  • {x.quantity}: keeps {as_text(x.kept_value)} '
                    f'({origins.get(x.kept_tier, x.kept_tier)}, '
                    f'from {name(x.kept_sample_id)}) — drops {as_text(x.value)} '
                    f'({origins.get(x.tier, x.tier)}, from {name(x.sample_id)})')
                continue
            qty = titles.get(x.quantity, x.quantity)
            frac = f" [fraction {x.fraction!r}]" if x.fraction is not None else ''
            if x.kind == 'move':
                lines.append(
                    f'  • {qty}{frac}: {as_text(x.value)} '
                    f'({tiers.get(x.tier, x.tier)}, from {name(x.sample_id)}) '
                    f'moves to {name(x.kept_sample_id)}')
                continue
            lines.append(
                f'  • {qty}{frac}: keeps {as_text(x.kept_value)} '
                f'({tiers.get(x.kept_tier, x.kept_tier)}, '
                f'from {name(x.kept_sample_id)}) — drops {as_text(x.value)} '
                f'({tiers.get(x.tier, x.tier)}, from {name(x.sample_id)})')
        parts = []
        if lines:
            parts.append('This change merges samples that hold stored values:\n\n'
                         + '\n'.join(lines))
        switches = self.blank_switch_message(ask.blank_switches)
        if switches:
            parts.append(switches if lines else
                         'This change moves runs:\n\n' + switches)
        return '\n\n'.join(parts + ['Cancel applies nothing.'])

    def new_sample(self, like: Optional[str] = None) -> str:
        """Make a new sample with no run and return its id, the target of "Move to new
        sample" (`move_runs`). Kept on the controller so the widget never reaches into the
        workspace (invariant: the GUI talks only to the controller).

        With `like`, the new sample takes that sample's committed identity (polymer,
        solvent, nominal temperature, wavelength), its viscosity and its chain type, with
        their tags, in both tiers: the deliberate split of one identity
        into two samples, which a later identity edit onto a full identity could not make
        (it would collide and merge back at commit). It takes neither dn/dc, the solute and shell indices nor the
        typed blank, and not the name: those belong to the material, which a deliberate
        split usually changes (another batch, another fraction, another solute), so a copied
        value would be wrong for the very runs the split serves, while an empty one is
        flagged until typed. The viscosity is the solvent's, which the split keeps, and the
        chain type follows the polymer. Without `like` the sample has no field."""
        if like is None:
            return self.workspace.mint_sample()
        source = self.workspace.samples[like]
        kept = IDENTITY_FIELDS + ('viscosity_Pa_s', 'chain_type')
        identity = {f: source.committed[f] for f in kept if f in source.committed}
        tags = {f: source.committed_tags[f] for f in kept if f in source.committed_tags}
        return self.workspace.mint_sample(identity, tags)

    def move_runs(self, item_ids, sample_id: str) -> None:
        """Move runs into `sample_id`, carrying nothing (`Workspace.move_runs`): each takes
        its new sample's identity and properties when it is next composed, and a sample the
        move empties persists, so its runs can be moved back (`remove_sample` deletes it).

        Each (sample, fraction) a run leaves is swept as a removal sweeps it
        (`_sweep_runs_left`): its Table 2 rows go with their stored runs and the inputs its
        pooled Runs read, a cached mode map re-fits its families without the runs, and the
        'computed' values promoted from them are cleared; a picked or typed value stays.
        The destination is not swept: it keeps its rows and values, as a run already in
        `sample_id` leaves nothing. Then the source and destination samples' cached fits,
        run stamps and candidate memo entries are pruned, since a fit of either read a
        membership the move changed, with the inputs their pooled Runs read, so no surface
        offers "as run in the DLS tab" a Run no tab draws, re-derived from them; and both
        samples' blankless-run acknowledgements are dropped. Their other user state (a
        mask, mode-map picks, a calibration) stays where it is, but for one change the
        mask's own rule makes: an SLS replicate average the fits read, moved away from its
        sources, ticks those it leaves behind again (`_sources_to_retick`), as removing it
        does. Raises KeyError for an unknown run or sample, and ValueError where
        `Workspace.move_runs` refuses runs at two stated wavelengths, before anything
        moves."""
        ids = list(item_ids)
        ws = self.workspace
        touched = {ws.measurements[iid].sample_id for iid in ids
                   if iid in ws.measurements} | {sample_id}
        leaving = [iid for iid in ids
                   if iid in ws.measurements and ws.measurements[iid].sample_id != sample_id]
        owners = self._owners_of_runs(leaving)
        retick = self._sources_to_retick({iid for iid in ids if iid in ws.measurements})
        ws.move_runs(ids, sample_id)
        self._retick_sources(retick)
        # Before the prune below, so a cached map re-fits its families without the runs
        # before the prune drops it, as a removal's sweep re-fits it.
        self._sweep_runs_left(leaving, owners)
        touched.discard(None)
        for k in [k for k in self.dls_run_inputs if k[1] in touched]:
            del self.dls_run_inputs[k]
        self._store.prune_owners(lambda owner: owner not in touched)
        self._unmeasured_blank_ack -= touched

    def remove_sample(self, sample_id: str) -> None:
        """Remove a sample with every run it holds, through the removal path
        (`remove_measurements`, which purges what the controller keeps for each run and for
        the sample its removal empties); an empty sample, which a move can leave, is
        deleted with its stores (`_purge_sample_stores`). Raises KeyError for an unknown
        sample."""
        ids = self.workspace.samples[sample_id].member_item_ids()
        if ids:
            self.remove_measurements(ids)
        if sample_id in self.workspace.samples:
            self.workspace.remove_sample(sample_id)
            self._purge_sample_stores({sample_id})

    def samples(self) -> List[Sample]:
        return list(self.workspace.samples.values())

    # ---- the read-only views and a file's offers ----
    def sample_view(self, sample_id: str) -> SampleView:
        """A frozen view of one sample's fields, each with both tiers, both tags, whether
        an edit is pending and the offers its runs' files make (`Workspace.sample_view`):
        with `measurement_view`, the read of a stored value, a tag or a pending state
        outside the controller."""
        return self.workspace.sample_view(sample_id)

    def measurement_view(self, item_id: str) -> RunView:
        """A frozen view of one run's fields (`Workspace.measurement_view`), with the mean count
        rates the program can offer a DLS run (`mean_count_rate_offers`). Not named
        `run_*`, the prefix of the controller's analysis entry points."""
        return self.workspace.measurement_view(
            item_id, count_rate_offers=self.mean_count_rate_offers(item_id))

    def library_supply(self, item_id: str) -> LibrarySupply:
        """What the solvent library supplies run `item_id`, at its sample's working solvent
        (`Workspace.library_supply`): whether the library carries the solvent and on which
        list, each of the viscosity and the solvent index as the run composes them in both
        tiers, and the library's evaluation of each at the run's working condition, with its
        display uncertainty, the note where it extrapolates, or the reason it has none. The
        read at a run's own condition; the sample's is `sample_library_value`.

        The solvent decides (`core.sample.library_supplies`): a solvent the library carries,
        either list, matched by name however it was entered, supplies both, evaluated live
        at each run's own condition; any other solvent's values are the user's, as stored.
        KeyError for an unknown run."""
        return self.workspace.library_supply(item_id)

    def sample_library_value(self, sample_id: str, field: str) -> Optional[LibraryValue]:
        """What the solvent library says for the sample's `field`
        (`core.sample.LIBRARY_FIELDS`) at the sample's working condition, its nominal
        temperature among it (`core.workspace.library_supplied_value`, the one evaluation
        behind the composition and the views): the value, unrounded, its display
        uncertainty, the note where it extrapolates, or the reason it has none. None where
        the library does not supply the sample's working solvent. The read at the sample's
        condition; a run's own is `library_supply`'s. KeyError for an unknown sample, and, where the library supplies the solvent, for a
        field it does not supply (`core.sample.library_value`)."""
        sample = self.workspace.samples[sample_id]
        return library_supplied_value(field, sample, sample.working.get('temperature_K'),
                                      tier='working')

    def sample_offers(self, sample_id: str, field: str) -> List[Offer]:
        """The values the files of the sample's runs stated for the sample field `field`,
        listed where the condition each stated matches the sample's working condition
        (`Workspace.sample_offers`). A load never applies one; `adopt_offer` does."""
        return self.workspace.sample_offers(sample_id, field)

    def adopt_offer(self, sample_id: str, item_id: str, field: str) -> None:
        """Adopt the value run `item_id`'s file stated for the sample field `field` into the
        sample's working tier, tagged ``Tag('picked', the offer's condition)``: the user's
        choice of a file's value, pending until commit. KeyError when that run offers no
        value for `field` at the sample's condition (`sample_offers`)."""
        for offer in self.workspace.sample_offers(sample_id, field):
            if offer.item_id == item_id:
                self.workspace.set_sample_field(sample_id, field, offer.value,
                                                Tag('picked', offer.condition))
                return
        raise KeyError(f'{measurement_display_name(self.workspace.measurements[item_id])!r} '
                       f'offers no {field!r} for its sample at the sample\'s condition.')

    # ----------------------------------------------------------------------
    # Global settings (seed defaults + appearance)
    # ----------------------------------------------------------------------
    def apply_settings(self, settings: SettingsState, persist: bool = True) -> None:
        """Adopt new global settings and (by default) persist them to settings.json.

        Settings only *seed* future runs/controls -- existing results are untouched.
        A write failure (e.g. a read-only location) must not crash the app."""
        self.settings = settings
        if persist:
            try:
                settings.save()
            except OSError:
                pass

    # ----------------------------------------------------------------------
    # Cumulant-method switch: identify + clear results that depend on it
    # ----------------------------------------------------------------------
    def _cumulant_dependent_cache_keys(self, *, order_only: bool = False) -> List[tuple]:
        """Result-cache keys whose value depends on the chosen cumulant method:
        every per-measurement cumulant fit, every DDLS result (each of its VV/VH
        correlograms is a cumulant fit from the seed home, at the Settings method and
        order), plus Gamma-vs-q^2 / D-vs-c results that derived their per-point Gamma
        from the cumulant (gamma_source).

        `order_only` narrows the set to what reads the Settings cumulant ORDER: the
        Gamma-vs-q^2, D-vs-c and DDLS results, which fit every point at it. A
        per-measurement cumulant fit ran at the Correlogram tab's own order box and is
        kept. Every order-cleared kind is also method-cleared, so a change of the order
        and another input together clears the wider set alone.

        Clearing a DDLS result takes nothing from the DDLS tab: its shape models are
        computed from the fit the tab shows (`ddls_shape`'s `result`), which the clear
        keeps as superseded and the tab marks out of date."""
        return [k for k, v in self.results.items()
                if self._is_cumulant_dependent(k, v, order_only=order_only)]

    @staticmethod
    def _is_cumulant_dependent(key: tuple, value, *, order_only: bool) -> bool:
        """Whether `value`, a result or a DLS sub-tab's entry stored under `key`, depends on
        the chosen cumulant method, or with `order_only` on the Settings cumulant order:
        the test `_cumulant_dependent_cache_keys` applies. A failure line is asked with
        `value` None."""
        if key[0] == 'cumulants':
            return not order_only
        if key[0] == 'ddls':
            return True
        return (key[0] in POOLED_LINE_KINDS
                and getattr(value, 'gamma_source', None) == 'cumulant')

    def _retire_shown_runs(self, in_scope: Callable[[tuple, Any], bool]) -> None:
        """Remove the DLS sub-tabs' superseded runs and failure lines a Settings clear
        covers, each one `in_scope(key, result)` accepts (a failure line is asked with
        result None), so the clear takes a run and its line together and a run superseded
        by an earlier clear goes when a later one covers it. The DDLS tab's superseded fit
        is kept through every clear: its shape models are computed from the fit it
        shows."""
        for key, (res, _sig, _extras) in list(self._superseded_runs.items()):
            if key[0] != 'ddls' and in_scope(key, res):
                self._store.forget_shown(key)
        for key in [k for k in self._run_failure_lines if in_scope(k, None)]:
            self._store.forget_shown(key)

    def _cumulant_dependent_pooled_results(self) -> set:
        """(kind, sample_id, fraction) of every Gamma-vs-q^2 and D-vs-c result a change of
        a cumulant input clears: a stored run whose Gamma came from the cumulant, and a
        Summary Table 2 row of either kind whose run is cumulant-sourced or not stored.
        ONE enumeration behind the Settings confirm's count and the clear, with no order
        scope of its own: every pooled run fits at the Settings method and order, so a
        change of either clears this same set.

        A reopened session holds the row without the run (runs are runtime state), and the
        row does not record its Gamma source, so it is cleared although that source is
        unknown: over-inclusion is the safe direction -- one Run restores a row that did
        not need it, while a stale mean feeds ρ and the Summary export (the argument
        `_sweep_runs_left` makes). A Gamma-source field on `SampleRhRow` would tell the
        two apart, at the price of a session-schema change for a case one re-run repairs."""
        out = {k for k in self._cumulant_dependent_cache_keys()
               if k[0] in POOLED_LINE_KINDS}
        # A row with a stored run is decided by that run, above; a row without one goes.
        out |= {(r.source_kind, r.sample_id, r.fraction)
                for r in self.workspace.sample_rh_rows.values()
                if r.source_kind in POOLED_LINE_KINDS
                and (r.source_kind, r.sample_id, r.fraction) not in self.results}
        return out

    def cumulant_dependent_result_count(self, *, order_only: bool = False) -> int:
        """How many cumulant-derived results currently exist (cumulant fits,
        cumulant Gamma-vs-q^2 / D-vs-c, DDLS, cumulant replicate averages). Used to
        decide whether switching the cumulant method needs a clear-and-warn. A
        Gamma-vs-q^2 or D-vs-c result is counted once, by its run, its Summary Table 2
        row or both (`_cumulant_dependent_pooled_results`), so a reopened session's rows
        are counted.

        `order_only` counts only what reads the Settings cumulant order -- the scope a
        change of that order clears (`_cumulant_dependent_cache_keys`)."""
        n = 0
        if not order_only:
            n += sum(1 for r in self.workspace.dls_result_rows.values()
                     if r.method == 'cumulant')
        n += len(self._cumulant_dependent_pooled_results())
        n += sum(1 for k in self._cumulant_dependent_cache_keys(order_only=order_only)
                 if k[0] == 'ddls')
        n += sum(1 for r in self.workspace.sample_rh_rows.values()
                 if r.source_kind == 'replicate_avg'
                 and replicate_source_method(r.source_set) == 'cumulant')
        return n

    def _cumulant_dependent_picks(self, *, order_only: bool = False) -> List[tuple]:
        """(sample_id, fraction, SampleResult) for every PICKED sample Rh whose
        producing analysis a cumulant-method switch invalidates.

        ONE enumeration behind both the Settings confirm's count and the clear
        below, so the dialog and the deed cannot disagree. Matched on the result
        KEY, never on row membership, cache membership or value identity: a pick
        can outlive its Table-2 row (a declined re-run removes the row and spares
        the pick), and the results cache is ephemeral and is not the pick's
        producer. A keyless pick (pre-key session) is spared, fail-closed --
        `result_key_matches` doctrine, the safe branch is "don't clear".

        A cumulant replicate average picked from another sample of the material carries
        that sample's id and `_SIBLING_MARK` before its key (`_sibling_source_id`), so
        it is matched by the part of its key after the mark.

        Picked Gamma-vs-q^2 / D-vs-c values clear by KIND:
        nothing durable records which gamma source fed a pick, and every pick the
        app can mint is cumulant-fed (`gamma_source` is not user-selectable), so
        kind implies dependence. If gamma_source ever becomes user-selectable, the
        minted source_id gains the token and this test sharpens with it.

        `order_only` keeps only the picks whose producer read the Settings cumulant
        order: a cumulant replicate average, every picked Gamma-vs-q^2 / D-vs-c value
        (stored run and re-derivation alike fit at it), and a single-run cumulant Rh the
        candidate builder RE-DERIVED at it. A single-run pick of the user's own
        Correlogram fit, which ran at its order box, is told apart by its source id
        (`_stored_fit_source_id`) and kept."""
        picks = []
        for sid, s in self.workspace.samples.items():
            for frac, r in s.fraction_results.items():
                if r.rh_source != 'picked' or r.rh_nm is None:
                    continue
                key = r.rh_source_id or ''
                replicate = (r.rh_kind == 'dls_replicate_avg'
                             and replicate_rh_key(replicate_source_set('cumulant', frac))[1]
                             in (key, key.partition(_SIBLING_MARK)[2]))
                pooled = r.rh_kind in ('dls_gamma_q2', 'dls_conc_extrap')
                single = r.rh_kind == 'dls_cumulant'
                if order_only:
                    single = single and not _is_stored_fit_source_id(r.rh_source_id)
                dependent = replicate or pooled or single
                if dependent:
                    picks.append((sid, frac, r))
        return picks

    def cumulant_dependent_picked_count(self, *, order_only: bool = False) -> int:
        """How many PICKED sample Rh values a cumulant-method switch would clear.
        Read by the Settings confirm so it can name them before the clear runs --
        and it must gate the dialog alongside `cumulant_dependent_result_count`,
        whose rows/cache can be empty while a dangling pick persists. `order_only`
        is the Settings-order scope, as there."""
        return len(self._cumulant_dependent_picks(order_only=order_only))

    def clear_cumulant_dependent_results(self, *, order_only: bool = False) -> int:
        """Drop every cumulant-derived result -- the cumulant fits, the cumulant
        Gamma-vs-q^2 / D-vs-c runs, DDLS and the cumulant replicate averages -- so the
        workspace stays consistent after the cumulant method changes. NEVER touches
        distributions, SLS, traces, single/double/KWW (cumulant is only their seed), a
        hand-entered (user) Rh, or a picked Rh of an unaffected kind (distribution peak).
        Returns the number of result-cache entries removed.

        THE REPLICATE-AVERAGE HALF IS DELEGATED TO `_clear_replicate_rh`, the exact
        inverse of the write. A cumulant replicate average is identified by its keyed
        Table-2 row and the value promoted from it, never by its display prose: the
        same value carries two spellings -- one written by the promotion, one by a
        passive Cross-Sample refresh -- so a prose test finds only the one it was
        written against.

        A PICKED Rh whose producing analysis is invalidated here is cleared with it
        (step 5): the switch is a deliberate act, and the Settings dialog confirms
        first, with Cancel backing the whole switch out -- the tier rule lives in
        the `SampleResult` docstring.

        `order_only` clears only what reads the Settings cumulant ORDER -- the scope of
        a change to that order: the Gamma-vs-q^2, D-vs-c and DDLS results, the cumulant
        replicate averages, and the picks those and the tier-1 re-derivation produced. It
        never reaches the Correlogram tab's own fits (they ran at its order box). The same
        enumerations, narrowed, so the Settings confirm's count stays the set cleared.

        The Gamma-vs-q^2 and D-vs-c results are one set in both scopes, their runs and
        their Summary Table 2 rows together (`_cumulant_dependent_pooled_results`), so a
        reopened session's rows, whose runs are not stored, are counted and cleared too.
        """
        # The pooled results, read before step 1 pops the runs a row is decided by.
        pooled = self._cumulant_dependent_pooled_results()
        # 1. result cache (cumulant fits, DDLS, cumulant-sourced gamma_q2 / conc_extrap),
        #    each with its run stamps; the DDLS fit kept as superseded, which the DDLS tab
        #    goes on drawing. Then the DLS sub-tabs' entries in the same scope.
        dead = self._cumulant_dependent_cache_keys(order_only=order_only)
        for k in dead:
            if k[0] == 'ddls':
                self._store.supersede(k)
            else:
                self._store.drop(k)
        self._retire_shown_runs(
            lambda k, v: self._is_cumulant_dependent(k, v, order_only=order_only))
        # 2. per-measurement cumulant Summary rows (fitted at their own order box, so a
        #    Settings-order change leaves them)
        if not order_only:
            self.workspace.dls_result_rows = {
                key: r for key, r in self.workspace.dls_result_rows.items()
                if r.method != 'cumulant'}
        # 3. the Summary Table 2 rows of the pooled results read above (gamma_q2 /
        #    conc_extrap), a stored run's and a reopened session's alike. The cumulant
        #    REPLICATE rows are handled in step 4, which deletes the row and the
        #    promotion together.
        self.workspace.sample_rh_rows = {
            key: r for key, r in self.workspace.sample_rh_rows.items()
            if (r.source_kind, r.sample_id, r.fraction) not in pooled}
        # ...and the inputs those Runs read, keyed alike: the run and its row are gone, so
        # setting the value back must not re-derive it as though it had been run -- what
        # a surface shows as run must have come from a Run.
        for key in pooled:
            self.dls_run_inputs.pop(key, None)
        # 4. cumulant replicate averages: row + promoted Rh, via the inverse of the
        #    write. `source_set` is `replicate_source_set(method, fraction)`, so its
        #    method (`replicate_source_method`) plus `row.fraction` recompose the key
        #    (`upsert_sample_rh_row`).
        stale_reps = [(r.sample_id, r.fraction, replicate_source_method(r.source_set))
                      for r in self.workspace.sample_rh_rows.values()
                      if r.source_kind == 'replicate_avg'
                      and replicate_source_method(r.source_set) == 'cumulant']
        for sid, frac, method in stale_reps:
            if sid in self.workspace.samples:
                # Clears a 'computed' promotion of this row; never a hand-entered
                # ('user') Rh, nor a 'computed' one written by another path that
                # shares the field but not the row -- see `_clear_replicate_rh`.
                # A PICKED promotion is step 5's job, matched on its key.
                self._clear_replicate_rh(sid, frac, method)
            else:
                # An orphaned row (its sample merged away before `prune_result_rows`
                # ran) has no SampleResult to clear, and `_clear_replicate_rh` would
                # raise on the lookup. Drop the row, which is all there is to drop.
                self.workspace.remove_sample_rh_row(
                    sid, 'replicate_avg', replicate_source_set(method, frac))
        # 5. picked promotions whose producing analysis was invalidated go with it
        #    (the deliberate-act arm of the tier rule -- SampleResult docstring; the
        #    Settings dialog confirmed before this ran). Key-matched, so it also
        #    catches a pick whose Table-2 row was already removed by a declined
        #    re-run, which step 4's row-driven loop can never visit.
        for _sid, _frac, r in self._cumulant_dependent_picks(order_only=order_only):
            reset_result_quantity(r, 'rh')
        self._dls_clear_generation += 1
        return len(dead)

    # ----------------------------------------------------------------------
    # Skipped-lag-channels change: identify + clear every DLS-derived result
    # ----------------------------------------------------------------------
    # The result-cache kinds a change of the skipped lag channels invalidates: every DLS
    # fit of a correlogram, and every result built on one -- the live Mode Map run and what
    # is read off its points among them. The scope, every result the change makes stale, has
    # its home in `clear_skip_dependent_results`' docstring.
    _SKIP_DEPENDENT_KINDS = ('cumulants', 'single_exp', 'double_exp', 'kww', 'distribution',
                             'gamma_q2', 'conc_extrap', 'ddls',
                             'mode_map', 'mode_map_fallbacks', 'mode_family',
                             'mode_amplitude')
    # The Summary Table 2 row kinds the same change clears.
    _SKIP_DEPENDENT_ROW_KINDS = ('gamma_q2', 'conc_extrap', 'mode_family', 'replicate_avg')

    def _skip_dependent_cache_keys(self) -> List[tuple]:
        """Result-cache keys whose value depends on the Settings skipped lag channels:
        every per-measurement DLS fit of every method, the Gamma-vs-q^2 and D-vs-c runs
        whatever their Gamma source, DDLS, and the live Mode Map run with the mode-family
        fits and amplitude report read off its points. A superset of
        `_cumulant_dependent_cache_keys` in either of its scopes."""
        return [k for k in self.results if k[0] in self._SKIP_DEPENDENT_KINDS]

    def _skip_dependent_rh_rows(self) -> List[SampleRhRow]:
        """Every Summary Table 2 row a skip change clears: the Gamma-vs-q^2, D-vs-c and
        mode-family rows, and the replicate averages of every method. ONE enumeration
        behind the Settings confirm's count and the clear."""
        return [r for r in self.workspace.sample_rh_rows.values()
                if r.source_kind in self._SKIP_DEPENDENT_ROW_KINDS]

    def _skip_dependent_pooled_results(self) -> set:
        """(kind, sample_id, fraction) of every Gamma-vs-q^2 and D-vs-c result a skip
        change clears: a stored run, its Summary Table 2 row, or both. A reopened session
        holds the row without the run (runs are runtime state), and the clear removes it
        all the same, so the count reads the union the clear acts on."""
        out = {k for k in self._skip_dependent_cache_keys()
               if k[0] in POOLED_LINE_KINDS}
        out |= {(r.source_kind, r.sample_id, r.fraction)
                for r in self._skip_dependent_rh_rows()
                if r.source_kind in POOLED_LINE_KINDS}
        return out

    def skip_dependent_result_count(self) -> int:
        """How many DLS-derived results a change of the skipped lag channels clears: every
        Summary row of every method, the Gamma-vs-q^2 and D-vs-c results, the DDLS
        results, the live Mode Map runs and their mode-family rows, and the replicate
        averages of every method -- read off the enumerations the clear acts on. The
        Settings confirm reads it, beside `skip_dependent_picked_count`, before
        `clear_skip_dependent_results` runs. A per-measurement fit is counted by its
        Summary row, as the cumulant arm counts it, and a map run stands for the family
        fits and amplitude report read off it."""
        keys = self._skip_dependent_cache_keys()
        n = len(self.workspace.dls_result_rows)
        n += len(self._skip_dependent_pooled_results())
        n += sum(1 for k in keys if k[0] in ('ddls', 'mode_map'))
        n += sum(1 for r in self._skip_dependent_rh_rows()
                 if r.source_kind in ('mode_family', 'replicate_avg'))
        return n

    def _skip_dependent_picks(self) -> List[tuple]:
        """(sample_id, fraction, SampleResult) for every PICKED sample Rh whose producer a
        change of the skipped lag channels invalidates: every DLS kind. ONE enumeration
        behind the Settings confirm's count and the clear.

        Matched on the key's kind, so a DLS kind minted later is cleared by default --
        over-inclusion is the safe direction. A pick taken from a mode family goes too:
        the change clears the row it was taken from, and the
        estimator switch, which moves only its ±, already clears it. A keyless pick and a
        hand-entered Rh are spared as `_cumulant_dependent_picks` spares them."""
        picks = []
        for sid, s in self.workspace.samples.items():
            for frac, r in s.fraction_results.items():
                if r.rh_source != 'picked' or r.rh_nm is None:
                    continue
                if (r.rh_kind or '').startswith('dls_'):
                    picks.append((sid, frac, r))
        return picks

    def skip_dependent_picked_count(self) -> int:
        """How many PICKED sample Rh values a change of the skipped lag channels would
        clear. Gates the Settings confirm alongside `skip_dependent_result_count`, whose
        rows and cache can be empty while a dangling pick persists."""
        return len(self._skip_dependent_picks())

    def clear_skip_dependent_results(self) -> int:
        """Drop every DLS-derived result after the Settings skipped lag channels change,
        exactly the set the Settings confirm counts: every DLS fit reads that setting, so
        every result built from a fit of a correlogram is stale. Returns the number of
        result-cache entries removed.

        CLEARED: the per-measurement fits of every method and their Summary rows; the
        Gamma-vs-q^2 and D-vs-c runs whatever their Gamma source, with every Summary
        Table 2 row of theirs; DDLS; the live Mode Map run, which `run_mode_map` extracted
        at the old setting, with what is read off its points -- the mode-family fits and
        their Table 2 rows (`run_mode_family_fits`) and the amplitude report
        (`mode_amplitude_report`); the replicate averages of every method, row and
        promotion together (`_clear_replicate_rh`, as the cumulant arm does); and every
        picked Rh of a DLS kind, a mode family's included (`_skip_dependent_picks`). Until
        the map is re-run, recording a mode set refuses for want of one (`record_mode_set`).

        KEPT, each for a stated reason:
        - The recorded mode sets, and the partition and per-mode static results computed
          from one (`run_mode_partition`, `run_mode_static`): they read the recorded
          snapshot, never the live map, and a recorded set is the user's frozen record.
        - The mode families picked on the map (`mode_picks`): the user's assignments, kept
          as such. They are matched by value, and the new setting moves the modes, so on
          the double-exponential source a re-run map orphans them, which the Families panel
          shows; a distribution source re-matches only where its peaks stay on the grid.
        - SLS, and every hand-entered value.

        The scope contains the cumulant arm's in either scope, so a skip change made with
        another cumulant input clears this set alone, after one confirm.

        What the DLS sub-tabs draw follows the same scope: a cleared run goes with its
        superseded copy and its failure line (`_retire_shown_runs`), so setting the value
        back cannot redraw it; the DDLS fit is kept as superseded, which the DDLS tab goes
        on drawing, marked out of date."""
        # 1. result cache, with each result's run stamps (the DDLS fit kept as
        #    superseded), then the DLS sub-tabs' entries of a cleared kind
        dead = self._skip_dependent_cache_keys()
        for k in dead:
            if k[0] == 'ddls':
                self._store.supersede(k)
            else:
                self._store.drop(k)
        self._retire_shown_runs(lambda k, _v: k[0] in self._SKIP_DEPENDENT_KINDS)
        # 2. the Summary rows, every method
        self.workspace.dls_result_rows = {}
        # 3. the Summary Table 2 rows of a cleared kind: a pooled run's (stored run or not)
        #    and a mode family's outright; a replicate average's row and the Rh promoted
        #    from it together, via the inverse of the write, an orphaned row (its sample
        #    merged away) dropped alone -- the cumulant arm's step 4.
        for r in self._skip_dependent_rh_rows():
            if r.source_kind != 'replicate_avg':
                self.workspace.remove_sample_rh_row(r.sample_id, r.source_kind,
                                                    r.source_set)
                continue
            method = replicate_source_method(r.source_set)
            if r.sample_id in self.workspace.samples:
                self._clear_replicate_rh(r.sample_id, r.fraction, method)
            else:
                self.workspace.remove_sample_rh_row(
                    r.sample_id, 'replicate_avg', replicate_source_set(method, r.fraction))
        #    The inputs each pooled Run read go with its run and row, as in the cumulant
        #    arm, so setting the value back re-derives no line as though it had been run.
        for key in [k for k in self.dls_run_inputs if k[0] in POOLED_LINE_KINDS]:
            del self.dls_run_inputs[key]
        # 4. picked promotions of a DLS kind, key-matched (the cumulant arm's step 5)
        for _sid, _frac, r in self._skip_dependent_picks():
            reset_result_quantity(r, 'rh')
        self._dls_clear_generation += 1
        return len(dead)

    @property
    def dls_clear_generation(self) -> int:
        """How many skip, cumulant or order clears have run
        (`clear_skip_dependent_results`, `clear_cumulant_dependent_results`): every call
        advances it by one, whatever it removed, and it is never reset or reused, so a
        reader compares it for inequality. The DLS module reads it after a Settings apply
        to re-show its sub-tabs only when such a clear ran.
        `clear_se_dependent_results` leaves it where it was."""
        return self._dls_clear_generation

    # ----------------------------------------------------------------------
    # SE-estimator switch: identify + clear results whose ± depends on it
    # ----------------------------------------------------------------------
    # Cached analyses that carry a regression standard error routed through the
    # selectable covariance estimator (uncertainty.linear_fit / multilinear_fit).
    # Switching HC3 <-> OLS changes only the ±, never the point estimate.
    _SE_BEARING_KINDS = ('zimm', 'debye', 'guinier', 'cal_free_a2', 'single_angle_ladder',
                         'form_factor',
                         'gamma_q2', 'conc_extrap', 'mode_family', 'mode_static', 'ddls')

    def se_dependent_result_count(self) -> int:
        """How many cached results carry a regression SE whose value depends on the
        chosen covariance estimator (HC3 vs classical OLS). Used to decide whether
        switching the estimator needs a clear-and-warn. Point estimates (Mw, Rg, D,
        Rh) are unaffected — only the ± changes."""
        return sum(1 for k in self.results if k[0] in self._SE_BEARING_KINDS)

    def _se_dependent_picks(self) -> List[tuple]:
        """(sample_id, fraction, quantity, SampleResult) for every PICKED sample
        value whose ± was routed through the selectable covariance estimator.

        ONE enumeration behind both the Settings confirm's count and the clear
        below. The predicate is the estimator tag itself -- `<q>_se_estimator` is
        set exactly when the ± came through the HC3/OLS dispatch -- so no kind map
        can drift out of step with the writers: it includes a picked Zimm/Berry/
        Debye/Guinier/form-factor value and a picked regression-sourced Rh, and it
        spares a replicate-average SEM, a distribution peak, a ±-withheld pick and
        every hand-entered value (their tag is None) by the same test.

        Deliberately BLANKET: any estimator switch clears every
        estimator-routed pick, without comparing the tag to the incoming
        estimator -- so a pick whose tag already names the target (possible when
        a session tagged on one machine is opened under another machine's
        settings) is cleared too. The simpler always-clears rule was chosen over
        a tag-aware spare; this is broader than invariant 8 strictly requires,
        and the Settings tab's estimator-switch confirm words the count accordingly
        ("estimator-routed")."""
        picks = []
        for sid, s in self.workspace.samples.items():
            for frac, r in s.fraction_results.items():
                for q in RESULT_QUANTITIES:
                    if (getattr(r, f'{q}_source') == 'picked'
                            and getattr(r, f'{q}_se_estimator') is not None):
                        picks.append((sid, frac, q, r))
        return picks

    def se_dependent_picked_count(self) -> int:
        """How many PICKED sample values an estimator switch would clear. Read by
        the Settings confirm so it can name them before the clear runs -- and it
        must gate the dialog alongside `se_dependent_result_count`, whose cache is
        empty after a session reload while the picks persist."""
        return len(self._se_dependent_picks())

    def clear_se_dependent_results(self) -> int:
        """Drop cached SE-bearing analyses (Zimm/Berry, Debye, Guinier, calibration-
        free A2, Γ-vs-q², D-vs-c, DDLS) so they recompute under the newly-selected
        covariance estimator, and clear every PICKED sample value whose ± the
        de-selected estimator produced. A pick is inert to the passive refresh
        that would re-tag its ±, so keeping it would freeze a ± from a de-selected
        estimator on the workspace indefinitely (invariant 8 Clause A); the switch
        is a deliberate act and the Settings dialog confirms first, Cancel backing
        the whole switch out -- the tier rule lives in the `SampleResult`
        docstring. Hand-entered values and 'computed' point estimates are
        untouched (a 'computed' ± re-tags on the next run or refresh).
        Returns the number of cache entries removed.

        A run a DLS sub-tab draws (Γ-vs-q², D-vs-c, DDLS) is kept as superseded: the tab
        goes on drawing it, marked out of date, since only its ± moves."""
        dead = [k for k in self.results if k[0] in self._SE_BEARING_KINDS]
        for k in dead:
            self._store.supersede(k)                 # the result with its run stamps
        for _sid, _frac, q, r in self._se_dependent_picks():
            reset_result_quantity(r, q)
        return len(dead)

    def remove_measurements(self, item_ids) -> None:
        """Remove one or more measurements from the workspace and purge every bit
        of state keyed to them: their cached results, and -- for any sample the removal
        empties, which goes with them (`Workspace.remove_measurement`) -- everything
        the controller keeps for that sample (`_purge_sample_stores`). A sample a MOVE
        emptied is not touched here: it persists until `remove_sample`. Safe to call with
        item_ids that no longer exist.

        A SURVIVING sample's (sample, fraction) that lost a run is swept as every gesture
        that takes runs away sweeps it (`_sweep_runs_left`): its Table 2 rows go with their
        stored runs, a cached mode map re-fits its families without the runs, and the
        'computed' values promoted from them are cleared; a picked or typed value is never
        touched.

        Removing an SLS replicate average the fits read ticks each of its surviving
        sources again (`show_series`), so the fits read them in its place."""
        ids = {iid for iid in item_ids if iid in self.workspace.measurements}
        if not ids:
            return
        # Read BEFORE the removal takes each run out of its sample: the sweep needs them.
        owners = self._owners_of_runs(ids)
        # A read SLS average leaving its sample ticks its sources again
        # (`_sources_to_retick`, `_retick_sources`).
        retick = self._sources_to_retick(ids)
        vanished = set()
        for iid in ids:
            emptied = self.workspace.remove_measurement(iid)
            if emptied is not None:
                vanished.add(emptied)
        self._retick_sources(retick)
        # A results key is ('kind', owner_id, ...); owner_id is an item_id for
        # per-measurement results (DLS) or a sample_id for per-sample results (SLS).
        # The store drops each removed run's results with their stamps here, and a
        # vanished sample's with its memo entries in the purge. A surviving sample that
        # merely lost a measurement keeps its memo entries: its signature no longer
        # matches them, so they miss; dropping a vanished one keeps the memo bounded.
        self._store.prune_owners(lambda owner: owner not in ids)
        # Every store a vanished sample keeps. Picks on a SURVIVING sample are untouched
        # (value-keyed; the sweep's map prune is what makes them match nothing), and so are
        # its recorded mode sets even when a source run named in a point's item_id was
        # just deleted -- the snapshot ruling: the set DANGLES its removed sources ('N
        # source run(s) removed' in mode_set_provenance), never cascade-deletes.
        self._purge_sample_stores(vanished)
        self._sweep_runs_left(ids, owners)

    def _owners_of_runs(self, item_ids) -> Tuple[Set[tuple], Set[tuple]]:
        """The (sample, fraction) each run of `item_ids` belongs to, as two sets: its DLS
        runs' and its SLS runs'. The fraction is the run's committed `mw_fraction`; an id
        no run holds is skipped. Read by a gesture that takes runs from a sample BEFORE it
        acts, since the act moves the runs out, for the sweep after it
        (`_sweep_runs_left`)."""
        dls_owners: Set[tuple] = set()
        sls_owners: Set[tuple] = set()
        for iid in item_ids:
            lm = self.workspace.measurements.get(iid)
            if lm is None:
                continue
            owner = (self._sample_id_of(iid), lm.committed_params.get('mw_fraction'))
            if lm.kind == 'dls':
                dls_owners.add(owner)
            elif lm.kind == 'sls':
                sls_owners.add(owner)
        return dls_owners, sls_owners

    def _sweep_runs_left(self, item_ids, owners: Tuple[Set[tuple], Set[tuple]]) -> None:
        """Clear what each (sample, fraction) of `owners` (`_owners_of_runs`, read before
        the act) kept that was built from the runs `item_ids`, which have left it: removed,
        moved to another sample, or committed into another Mw fraction. It sweeps a sample
        that stands after the runs leave it; a sample the gesture deletes, a merge's source
        or one a removal empties, is purged whole instead (`_purge_sample_stores`). A sample
        the runs join is not swept, nor is a fraction DLS runs join: each value it keeps
        still describes the runs it was built from.

        For a fraction that lost a DLS run: the inputs its pooled Runs read; the points of
        the runs in any cached mode map, the map then re-fitting its families
        (`run_mode_family_fits`), since its picks, which are user state, would otherwise
        match points of runs that are gone; and every Table 2 row of the fraction with its
        stored run and an equal 'computed' Rh (`_drop_table2_rows`), a mode-family row
        dropped only where no cached map re-fitted it (a reopened session holds the rows,
        not the map). Dropped rather than re-fitted, unlike the mode map: an average or a pooled line is
        the user's selection of runs, and a new promotion is reserved for a deliberate Run.
        Every row of the fraction goes, whether or not a run that left was in its
        selection, which the row does not record: one Run restores a row that did not need
        it, while a stale mean feeds ρ, the scaling plots and the Summary export.

        For a sample that lost an SLS run: every 'computed' Mw, Rg and A2 of every fraction
        it holds a result in, the run's own and the one an Update files it into included,
        each recorded as a cleared value so an emptied cell can name what the runs left lack
        (`_clear_computed_sls`), since every SLS fit reads the whole series and its c = 0
        blank, and a blank serves the series of every fraction of its sample: the blank
        roster ignores the fraction (`Workspace.solvent_reference_for`). A picked or typed
        value is never touched."""
        dls_owners, sls_owners = owners
        # The inputs of a pooled Run go with any DLS run that leaves its (sample,
        # fraction), the Run asked for every eligible one (`ticked` None) included: the row
        # drop below takes its stored run and its Table 2 row, and a new promotion is
        # reserved for a deliberate Run, which surviving inputs would re-list.
        for k in [k for k in self.dls_run_inputs if (k[1], k[2]) in dls_owners]:
            del self.dls_run_inputs[k]
        gone = set(item_ids)
        # Prune the points, note the drop, and re-fit the families: the value-keyed picks
        # would otherwise go on matching the points of runs that left, and a fit read them.
        for key in [k for k in self.results
                    if isinstance(k, tuple) and len(k) == 3
                    and k[0] == 'mode_map']:
            res = self.results[key]
            keep = tuple(p for p in res.points if p.item_id not in gone)
            if len(keep) != len(res.points):
                n_dropped = len(res.points) - len(keep)
                # Every other field is the old map's record (its source, the skipped
                # channels its runs were extracted under), carried by `replace`.
                self.results[key] = dataclasses.replace(
                    res, points=keep,
                    notes=res.notes + (Note('removed_run_modes_dropped', ('points',),
                                            {'n': n_dropped}),))
                self.run_mode_family_fits(key[1], key[2])
        for sid, frac in dls_owners:
            if sid is None or sid not in self.workspace.samples:
                continue                     # a vanished sample's stores are purged whole
            kinds = ['replicate_avg', 'gamma_q2', 'conc_extrap']
            if ('mode_map', sid, frac) not in self.results:
                # The mode-family row is spared only where a cached map re-fitted it above;
                # with none (a reopened session) nothing would re-derive it.
                kinds.append('mode_family')
            self._drop_table2_rows(sid, frac, kinds)
        for sid in {sid for sid, _frac in sls_owners}:
            sample = self.workspace.samples.get(sid)
            for frac in list(sample.fraction_results) if sample is not None else ():
                self._clear_computed_sls(sid, frac)

    # ----------------------------------------------------------------------
    # Session save / load (self-contained JSON + source paths)
    # ----------------------------------------------------------------------
    def save_session(self, file_path: str) -> str:
        payload = self.workspace.to_dict()
        payload['calibration'] = self.calibration_committed.to_dict()
        payload['sample_calibrations'] = {
            sid: cc.to_dict()
            for sid, cc in self.sample_calibration_committed.items()}
        # The WORKING copies too: every measurement's
        # working_params is serialized, so a half-typed parameter edit comes back with
        # its pending highlight, while a calibrant intensity typed and not yet Updated
        # -- or a per-sample override just enabled -- was gone with no notice. The
        # calibration is the field that sets the absolute Rayleigh scale behind every
        # Mw; pending state is pending state. Additive keys, absent-tolerant on load.
        payload['calibration_working'] = self.calibration_working.to_dict()
        payload['sample_calibrations_working'] = {
            sid: cw.to_dict()
            for sid, cw in self.sample_calibration_working.items()}
        # Masks are keyed by (sample_id, fraction); serialize as a list since JSON
        # object keys can't be tuples.
        payload['sls_masks'] = [
            {'sample_id': sid, 'fraction': frac, 'mask': m.to_dict()}
            for (sid, frac), m in self.sls_masks.items() if not m.is_empty()]
        # Mode-map picks, same list shape (additive, absent-tolerant on load).
        # `is_empty` = no families at all: a labeled-but-unpicked family is
        # still user state (its label and role survive the reload).
        payload['mode_picks'] = [
            {'sample_id': sid, 'fraction': frac, 'picks': mp.to_dict()}
            for (sid, frac), mp in self.mode_picks.items() if not mp.is_empty()]
        # Recorded mode sets: one list entry per set (additive, absent-tolerant
        # on load) -- the snapshot IS the persistent object; the partitions and
        # per-mode fits computed from it recompute on demand.
        payload['mode_sets'] = [
            {'sample_id': sid, 'fraction': frac, 'set': s.to_dict()}
            for (sid, frac), sets in self.mode_sets.items() for s in sets]
        # The inputs each pooled Run read, the same list shape (additive, absent-tolerant
        # on load): what lets the Rh builder re-derive the run the user saw after a reload.
        # A snapshot of the items, since a Run on the worker writes the store.
        payload['dls_run_inputs'] = [
            {'kind': kind, 'sample_id': sid, 'fraction': frac, **r.to_dict()}
            for (kind, sid, frac), r in list(self.dls_run_inputs.items())]
        # ATOMIC: serialize to a sibling temp file and os.replace() it into position.
        # `open(file_path, 'w')` truncates BEFORE json.dump streams, so any failure during
        # the dump -- a full disk, a value the sanitizer does not cover, the process being
        # killed -- would leave a TRUNCATED file where the session was. The session file is
        # the program's only persistence, and the two layers above are both fail-silent, so
        # a partial write is a silent total loss of the user's work. os.replace is atomic on
        # Windows and POSIX, and a failed dump leaves the PREVIOUS session intact. Same
        # directory on purpose: os.replace is only atomic within one filesystem.
        directory = os.path.dirname(os.path.abspath(file_path)) or '.'
        fd, tmp_path = tempfile.mkstemp(suffix='.tmp', prefix='.session-',
                                        dir=directory)
        try:
            # No encoding= here, nor on load_session's open(), so both use the locale
            # encoding (cp1252 on Windows). Safe ONLY because json.dump below defaults to
            # ensure_ascii=True and escapes every non-ASCII character before it reaches the
            # file -- labels really do carry em dashes, +/- and roots. Passing
            # ensure_ascii=False to shrink the file would emit raw non-ASCII bytes and
            # corrupt sessions on any non-UTF-8 locale.
            with os.fdopen(fd, 'w') as fh:
                # Non-finite floats go out as the `_NONFINITE_KEY` sentinel, the tokens
                # forbidden (allow_nan=False): strict JSON that round-trips a NaN.
                # Write compact (no indent): the payload embeds raw correlogram/trace
                # arrays of thousands of floats, and indent=2 puts each on its own line,
                # inflating the file ~1.5x. A session is a self-contained data artifact,
                # not meant for hand-editing; pretty-print on demand with
                # `python -m json.tool <session>.lsjson`. load_session reads via
                # json.load, so compact and indented files parse identically.
                json.dump(_json_sanitize(payload), fh, separators=(',', ':'),
                          allow_nan=False)
            os.replace(tmp_path, file_path)
        except BaseException:
            # BaseException, not Exception: a KeyboardInterrupt mid-dump must not leave
            # the temp file behind either. The original file is already safe -- it has
            # not been touched at this point.
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return file_path

    def load_session(self, file_path: str) -> None:
        """Replace the controller's state with a session file's, all or nothing.

        A file this build refuses leaves the controller untouched: a version-2, -3 or -4
        session raises `core.workspace.SessionRefused`, whose `report` lists what it held
        for the user to rebuild it from (the GUI shows it), and any other unreadable file
        a ValueError (`Workspace.from_dict`), a stored calibration that does not hold
        exactly this build's fields among them (`CalibrationState.from_dict`)."""
        with open(file_path) as fh:
            payload = _json_restore(json.load(fh))
        # Build the whole new state in LOCALS first, and only assign it to self after
        # every parse step succeeds — so a malformed or schema-mismatched session can't
        # leave a HALF-loaded controller (a new workspace beside stale/default calibration
        # + masks). The GUI reopen-last-session path relies on this "all or nothing":
        # on any parse failure self is untouched, so its fail-soft catch truly starts empty.
        workspace = Workspace.from_dict(payload)
        calibration_committed = CalibrationState.from_dict(
            payload.get('calibration', {}))
        sample_calibration_committed = {
            sid: CalibrationState.from_dict(d)
            for sid, d in payload.get('sample_calibrations', {}).items()}
        raw_masks = payload.get('sls_masks', [])
        if isinstance(raw_masks, list):     # current (sample, fraction) format
            sls_masks = {
                (e['sample_id'], e.get('fraction')): SLSMask.from_dict(e['mask'])
                for e in raw_masks}
        else:                               # back-compat: {sample_id: mask}
            sls_masks = {
                (sid, None): SLSMask.from_dict(d)
                for sid, d in raw_masks.items()}
        # Mode-map picks: additive, absent-tolerant (a pre-pick session loads
        # with none), parsed into the local before the atomic assign.
        mode_picks = {
            (e['sample_id'], e.get('fraction')):
                ModeMapPicks.from_dict(e['picks'])
            for e in payload.get('mode_picks', [])}
        mode_sets: Dict[tuple, List[RecordedModeSet]] = {}
        for e in payload.get('mode_sets', []):
            mode_sets.setdefault(
                (e['sample_id'], e.get('fraction')), []).append(
                RecordedModeSet.from_dict(e['set']))
        # The pooled Runs' inputs: additive, absent-tolerant (a session written before
        # them loads with none, and the Rh builder re-derives its default as it did).
        dls_run_inputs = {
            (e['kind'], e['sample_id'], e.get('fraction')): DlsRunInputs.from_dict(e)
            for e in payload.get('dls_run_inputs', [])}
        # The working copies: read when the file carries them, else rebuilt from the
        # committed ones (a session written before they were persisted has no pending
        # calibration state to restore).
        if 'calibration_working' in payload:
            calibration_working = CalibrationState.from_dict(
                payload['calibration_working'])
        else:
            calibration_working = CalibrationState(**calibration_committed.to_dict())
        if 'sample_calibrations_working' in payload:
            sample_calibration_working = {
                sid: CalibrationState.from_dict(d)
                for sid, d in payload['sample_calibrations_working'].items()}
        else:
            sample_calibration_working = {
                sid: CalibrationState(**cc.to_dict())
                for sid, cc in sample_calibration_committed.items()}
        # All parsed cleanly — commit the new state atomically.
        self.workspace = workspace
        self.calibration_committed = calibration_committed
        self.calibration_working = calibration_working
        self.sample_calibration_committed = sample_calibration_committed
        self.sample_calibration_working = sample_calibration_working
        self.sls_masks = sls_masks
        self.mode_picks = mode_picks
        self.mode_sets = mode_sets
        self.dls_run_inputs.clear()
        self.dls_run_inputs.update(dls_run_inputs)
        # The results, their stamps and both memos belong to the old workspace.
        self._store.clear()
        # A blankless-run acknowledgement is never persisted, so a reloaded session must
        # ask again -- and these sample ids belong to the OLD workspace anyway.
        self._unmeasured_blank_ack.clear()
        # Every 'computed' or 'picked' value just read, with its stored key and the inputs
        # its own fit reads now, so a value not yet re-derived since this load can be told
        # from one whose inputs moved after it (`_held_since_load`): the passive refresh
        # keeps such a 'computed' value, and a pick reads current, so a plain reload marks
        # nothing. The previous session's cleared values go with its results.
        self._cleared_values.clear()
        self._load_snapshot.clear()
        for sid, sample in self.workspace.samples.items():
            for frac, r in sample.fraction_results.items():
                for q in RESULT_QUANTITIES:
                    if (getattr(r, f'{q}_source') in ('computed', 'picked')
                            and getattr(r, RESULT_VALUE_FIELDS[q]) is not None):
                        kind = getattr(r, f'{q}_kind')
                        source_id = getattr(r, f'{q}_source_id')
                        self._load_snapshot[(sid, frac, q)] = (
                            kind, source_id,
                            self._loaded_value_signature(sid, frac, q, kind, source_id))

    def source_paths(self) -> Dict[str, Optional[str]]:
        """item_id -> original file path, for an optional reload-from-source.

        Intentional scaffolding for the Planned reload-from-source feature (see
        CLAUDE.md "Planned"): the per-measurement ``source_path`` field is already
        populated and serialized, and this aggregator is the accessor that feature
        will consume. Kept deliberately though currently uncalled -- not dead code.
        """
        return {i: m.source_path for i, m in self.workspace.measurements.items()}
