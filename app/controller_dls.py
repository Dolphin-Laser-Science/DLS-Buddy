"""
app/controller_dls.py
=====================

The controller's DLS orchestration: the per-correlogram fits (cumulants, the
exponential models and the distribution inversions) with their Settings seeds and
analysis regions, the pooled Γ-vs-q² and D-vs-c lines, dynamic depolarized light
scattering (DDLS), what each DLS analysis needs before it can run, what a refused run
withdraws and why a stored value was cleared, and the DLS Summary snapshots, peaks
and rows.

`_DLSOrchestration` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from typing import (Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional,
                    Sequence, Tuple, Union)

import numpy as np

from core.workspace import (MeasurementResultRow, SampleRhRow, replicate_rh_key,
                            extrapolation_result_key, replicate_source_method,
                            replicate_source_set, pooled_rh_key,
                            POOLED_LINE_KINDS, RESULT_VALUE_FIELDS, SERIES_MARK,
                            reset_result_quantity,
                            result_key_matches, pooled_line_runs, stokes_einstein_inputs,
                            sample_group_key, identity_is_full, rate_line_clause)
from core.notes import (WHERE, WHERE_UNIT, Note, basis_pair, find_notes, no_pm_notes,
                        render)
from core.naming import measurement_display_name, measurement_name
from core.data_models import (finite_positive, polarization_state as _polarization_state,
                              round_angle_for_identity, round_concentration_for_identity)
from app.analysis_region import REGION_LABEL, RegionState, region_fit_kwargs
from app.analysis_region import region_notes as _region_notes
from app.sample_state import DlsRunInputs, SeriesId, SeriesKey, _ddls_identity
from app.fit_requirements import (DLS_FIT_REQUIREMENTS, DLS_UNIVERSAL_REQUIREMENTS, FitAvailability,
                                  MissingInput, _DLS_REQ_CONCENTRATION_EACH, _DLS_REQ_VISCOSITY,
                                  _DLSFitState, _availability, _composed_values,
                                  _ddls_paired_angles, _named_polarization_states,
                                  _series_identity, _value_in, ddls_pairing)
from app.cross_sample import FIT_ELIGIBLE_QUALITIES, _rh_value_promotable, _TIER3_METHOD_ORDER
from app.result_store import (_LADDER_KIND, _STORED_FIT_SUFFIX, _stored_fit_source_id,
                              _is_stored_fit_source_id, _form_factor_kinds)
from app.result_notes import (_left_out_note, _lifted_notes, _passive_note_objects, _refusal_causes,
                              _relayed_notes, _rh_row_notes, _row_flag_notes, _row_flag_text,
                              _row_notes, _row_passive_lines, _with_where,
                              _averages_beside_their_sources, _shared_run_notes,
                              _pooled_points_dependent, _average_overlap_notes,
                              _DDLS_LINE_SE_FIELDS,
                              _REGRESSION_SE_FIELDS, _withhold_regression_ses)
from analysis import dls as dls_engine
from analysis.dls import DEFAULT_AMPLITUDE_FLOOR
from analysis.dls.cumulants import pdi_check as _dls_pdi_check
from analysis import depolarization as depol_engine
from analysis import optical_model as optical
from analysis import form_factor as ff
from physics import constants as phys


def _ddls_stand_ins(sample_lms) -> Dict[str, List[str]]:
    """Each replicate average among a sample's DLS runs that sits beside its own sources,
    mapped to the sources it stands in for in a DDLS fit: those in ITS OWN (angle,
    polarization) bucket (`Controller.run_ddls`'s docstring); a source re-tagged or
    re-angled since is fitted as itself. Shared by `run_ddls` and `ddls_fit_runs`, so the
    runs the fit builds and the runs its availability judges are one set."""
    by_id = {lm.item_id: lm for lm in sample_lms}

    def _bucket(lm):
        p = lm.committed_params
        angle = p.get('angle_deg')
        return (None if angle is None else round_angle_for_identity(angle),
                _polarization_state(p.get('analyzer_geometry')))

    return {avg.item_id: [s for s in avg.derived_from
                          if s in by_id and _bucket(by_id[s]) == _bucket(avg)]
            for avg in _averages_beside_their_sources(sample_lms)}


def _pooled_run_keys() -> frozenset:
    """Every (kind, source_id) `pooled_rh_key` writes for the user's own stored pooled
    Run: each pooled kind at each line of `core.data_models.RATE_LINES` it takes."""
    keys = set()
    for kind in POOLED_LINE_KINDS:
        for line in dls_engine.RATE_LINES:
            with contextlib.suppress(ValueError):      # a line the kind has no switch for
                keys.add(pooled_rh_key(kind, line))
    return frozenset(keys)


# The keys of the user's own stored pooled Runs, at either line of a Γ-vs-q² Run.
_POOLED_RUN_KEYS = _pooled_run_keys()


def _is_stored_run_key(pooled: str, kind, source_id) -> bool:
    """Whether (`kind`, `source_id`) is a key of the user's own stored `pooled` run
    ('gamma_q2' or 'conc_extrap'), in either line's form (`_POOLED_RUN_KEYS`): the stored
    run is one slot whichever line it was run in."""
    return kind == pooled_rh_key(pooled)[0] and (kind, source_id) in _POOLED_RUN_KEYS


class SourceSelection(NamedTuple):
    """The selection a stored value's source_id names, read back by `_source_selection`:
    the concentration of a per-series SLS fit or a re-derived Γ-vs-q² line, the angle of a
    single-angle ladder or a re-derived D-vs-c line, and the runs of a per-run DLS fit, a
    stored pooled run or a per-series SLS fit, whose series is named by its run beside its
    concentration, or alone where it has none. The empty selection (every field unset)
    names none."""
    concentration: Optional[float] = None
    angle: Optional[float] = None
    item_ids: Tuple[str, ...] = ()


def _source_selection(kind, source_id, run_item_ids: Sequence[str] = ()) -> SourceSelection:
    """The selection a (kind, source_id) key names: the inverse of the source_id formats
    the controller writes, never of a label. `_per_series_source_id`'s
    `{kind}:{conc}#series={item_id}` (Debye, Guinier, the kind written with or without its
    `sls_` prefix) gives the concentration and the series' run; the `{kind}:{conc}` or
    `{kind}@{index}:{conc}` an older session stored (the concentration alone, or with its
    place in the list) the concentration; and its `{kind}:series={item_id}`, or the older
    `{kind}@{index}:series={item_id}`, the series' run with no concentration; reading an
    older form never makes it match a candidate (`result_key_matches` compares keys
    whole); `_ladder_source_id`'s `ladder@{angle}` the angle;
    a re-derived `gamma_q2@{c}` the concentration and `conc_extrap@{angle}` the angle; the
    `@run` form of either (`pooled_rh_key`, a free-intercept Γ-vs-q² Run's marked form
    included) the stored run's item ids, handed in as `run_item_ids` while the
    run is stored; a distribution peak's `{method}@{item_id}#rh{Rh}` (its lobe's maximum
    grid point, `_distribution_peak_rh_candidates`) or the `{method}@{item_id}#{j}` an
    older session stored (its place in the scan), a cumulant's item id and
    `_stored_fit_source_id`'s suffixed one the run. Any other form, a whole-fraction
    fit's (Zimm, Berry, a form factor), a replicate average's, a mode family's, a
    `gamma_q2@None` naming no concentration, or a keyless value, gives the empty
    selection."""
    def _finite_float(text: str) -> Optional[float]:
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    if not isinstance(kind, str) or not isinstance(source_id, str):
        return SourceSelection()
    head, at, tail = source_id.partition('@')
    if kind in ('sls_debye', 'sls_guinier'):
        name, colon, conc = source_id.partition(':')
        stem, older, index = name.partition('@')
        named = (colon and stem in (kind, kind[len('sls_'):])
                 and (not older or index.isdigit()))
        series, is_series, item_id = conc.partition('series=')
        if named and is_series and not series and item_id:
            return SourceSelection(item_ids=(item_id,))
        conc, of_series, item_id = conc.partition(SERIES_MARK)
        value = _finite_float(conc) if named else None
        if value is not None and not of_series:
            return SourceSelection(concentration=value)
        if value is not None and item_id and not older:
            return SourceSelection(concentration=value, item_ids=(item_id,))
    elif kind == _LADDER_KIND:
        value = _finite_float(tail) if at and head == 'ladder' else None
        if value is not None:
            return SourceSelection(angle=value)
    elif kind == 'dls_cumulant':
        item_id = (source_id[:-len(_STORED_FIT_SUFFIX)]
                   if _is_stored_fit_source_id(source_id) else source_id)
        if item_id and '@' not in item_id:
            return SourceSelection(item_ids=(item_id,))
    elif kind == 'dls_distribution_peak':
        item_id, hash_, peak = tail.rpartition('#')
        named = peak.isdigit() or (peak.startswith('rh')
                                   and _finite_float(peak[len('rh'):]) is not None)
        if at and head and item_id and hash_ and named:
            return SourceSelection(item_ids=(item_id,))
    elif kind in ('dls_gamma_q2', 'dls_conc_extrap'):
        prefix = 'gamma_q2' if kind == 'dls_gamma_q2' else 'conc_extrap'
        if (kind, source_id) in _POOLED_RUN_KEYS:
            return SourceSelection(item_ids=tuple(run_item_ids))
        value = _finite_float(tail) if at and head == prefix else None
        if value is not None:
            return (SourceSelection(concentration=value) if prefix == 'gamma_q2'
                    else SourceSelection(angle=value))
    return SourceSelection()

# Per-method FIT DETAILS -- every quantity of a parametric fit that is not already a
# headline column -- as `(storage key, display name, getter, unit, note-target key)`. Read
# by BOTH the snapshot writer and the Summary columns, so a quantity cannot be saved without
# being shown or shown without being saved. `_collect_fit_details` below is the contract's
# normative home: what each element means, why this is a sibling of `_DLS_PARAM_SPECS`
# rather than part of it, and what is stored versus rendered.
DLS_DETAIL_SPECS = {
    'cumulant': [
        ('gamma', 'Γ', lambda r: r.gamma_s_inv, 's⁻¹', 'gamma_s_inv'),
        ('mu2', 'μ₂', lambda r: r.mu2_s_inv2, 's⁻²', 'mu2_s_inv2'),
        ('mu3', 'μ₃', lambda r: r.mu3_s_inv3, 's⁻³', 'mu3_s_inv3'),
        ('mu4', 'μ₄', lambda r: r.mu4_s_inv4, 's⁻⁴', 'mu4_s_inv4'),
        ('order', 'order', lambda r: r.order, '', 'order'),
        ('method', 'method', lambda r: r.method, '', 'method'),
        # `baseline_b` and not `baseline`, and the distinction is load-bearing rather than
        # cosmetic: on the nonlinear arm this is a FITTED parameter, while every entry
        # below is the caller's PINNED offset handed back unchanged. They are different
        # quantities that share a word and behave differently under a solver: a fitted B
        # reproduces only to the solver's stopping tolerance, a pinned offset exactly.
        ('baseline_b', 'baseline B', lambda r: r.baseline, '', 'baseline'),
    ],
    'single': [
        ('gamma', 'Γ', lambda r: r.mode.gamma_s_inv, 's⁻¹', None),
        ('beta', 'β', lambda r: r.beta, '', 'beta'),
        ('baseline', 'baseline', lambda r: r.baseline, '', 'baseline'),
        ('converged', 'converged', lambda r: r.success, '', 'success'),
    ],
    'double': [
        ('frac_fast', 'fast frac', lambda r: r.mode1.amplitude_fraction, '', None),
        ('frac_slow', 'slow frac', lambda r: r.mode2.amplitude_fraction, '', None),
        ('baseline', 'baseline', lambda r: r.baseline, '', 'baseline'),
        ('converged', 'converged', lambda r: r.success, '', 'success'),
    ],
    'kww': [
        ('stretch', 'stretch s', lambda r: r.stretch, '', 'stretch'),
        ('tau_c', 'τ<sub>c</sub>', lambda r: r.tau_c_s, 's', 'tau_c_s'),
        ('mean_tau', '⟨τ⟩', lambda r: r.mean_tau_s, 's', 'mean_tau_s'),
        # The SECOND size this arm reports. One decay, two ways of reporting it: the
        # Summary headline carries the tau_c size, so without this one the mean-tau size
        # is on no durable surface at all and a reloaded session cannot show it.
        ('rh_mean_tau', 'R<sub>h</sub>(⟨τ⟩)', lambda r: r.rh_from_mean_tau_nm,
         'nm, apparent', None),
        ('baseline', 'baseline', lambda r: r.baseline, '', 'baseline'),
        ('converged', 'converged', lambda r: r.success, '', 'success'),
    ],
}


def _collect_fit_details(method: str, res) -> Dict[str, Any]:
    """The detail quantities of one parametric fit, keyed by their display names.

    This docstring is the normative home of `DLS_DETAIL_SPECS`'s contract.

    EACH ENTRY is `(storage key, display name, getter, unit, note-target key)`.

    THE STORAGE KEY is what `fit_details` is keyed by in the session, and it is a stable
    ASCII token that is NOT the display name. The two were one string at first, which
    welded the session format to a user-visible label: renaming a column -- a wording
    edit that ought to be cheap -- would have made every saved value for that quantity
    unreachable, falling back to a blank cell with no error and no version bump to
    notice. Display names are now free to change; storage keys are not, since renaming
    one strands every value saved under it, so a change to one has to be deliberate.
    (No migration was owed: the display-name form existed only between two commits on
    one unreleased version, so no session outside this repository was ever written with
    it.)

    A SIBLING of `_DLS_PARAM_SPECS` rather than an extension of it, deliberately: that
    dict's getters are fed into the replicate-averaging path's numeric mean, and `method`
    and `converged` here are a string and a bool. Same shape, different consumer.

    THE FOURTH ELEMENT is the RESULT ATTRIBUTE the column shows, which is how a passive
    note reaches the cell it explains: each `core.notes.Note` names the attribute it is
    about (`Note.about`), and a note whose first such attribute matches this key lands on
    this column. `None` means no note can target it -- the value is nested (an exponential
    mode's Gamma) and no note builder names it. A note tagged '' (about the whole fit, as
    the dead-channel note is), or tagged an attribute no column shows, falls back to the
    method's headline cell: never dropped, and never guessed onto a neighbour.

    WHAT IS STORED is the fit result's own value -- the raw `method` string, the raw
    `success` bool -- never the painted '... (failed)' or 'yes'/'no'. Rendering is the
    table's job, which is what lets a test assert the saved row equals the result.

    Driven entirely by `DLS_DETAIL_SPECS`, so adding a quantity there is the only edit
    needed to have it saved: there is no second list here to keep in step. A method with
    no detail spec (every distribution method -- their cells are resolved peaks, which
    have no fixed parameter set) collects nothing and gets an empty mapping.

    A getter that raises is a quantity this result does not carry -- a shape the caller
    should never produce, since the spec is written against the arm's own result class,
    but a snapshot writer is the wrong place to lose a whole row of good numbers over one
    missing attribute. The quantity is left out and the rest are stored.
    """
    out: Dict[str, Any] = {}
    for key, _name, getter, _unit, _target in DLS_DETAIL_SPECS.get(method, ()):
        try:
            value = getter(res)
        except AttributeError:
            continue
        # numpy scalars serialize as their own type through the session's JSON writer;
        # store the plain Python value so a reloaded row compares equal to the fit.
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        out[key] = value
    return out


# What a fit USED, the inputs a Summary row records as values and the Summary export
# prints (`core.workspace.MeasurementResultRow`'s docstring holds the rule that a user's
# setting is never a cause), each read off the result's own typed field.
_FIT_INPUT_FIELDS = ('fit_cutoff', 'n_skipped', 'weighting')


def _plain_fit_input(value: Any) -> Any:
    """One recorded fit input as a plain Python value, so a reloaded record compares equal
    to the fit: a numpy scalar as its Python number, anything else as it is."""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _fit_inputs(res) -> Dict[str, Any]:
    """`MeasurementResultRow.fit_inputs` for a fit: each of `_FIT_INPUT_FIELDS` the result
    carries, as a plain Python value; a field the method has none of is left out."""
    out: Dict[str, Any] = {}
    for name in _FIT_INPUT_FIELDS:
        value = getattr(res, name, None)
        if value is None:
            continue
        out[name] = _plain_fit_input(value)
    return out


def _merged_fit_inputs(mappings: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """`SampleRhRow.fit_inputs` of a record several fits stand behind, from each fit's
    mapping in turn (`_fit_inputs`' shape): per key, the one value where every mapping that
    has the key agrees, and where they differ the distinct values in the order met as one
    text joined ', ', a number in its `g` form, as the pooled exports join the recorded
    weightings. A key no mapping has is absent, so no fits give {}."""
    seen: Dict[str, List[Any]] = {}
    for mapping in mappings:
        for name, value in mapping.items():
            values = seen.setdefault(name, [])
            if value not in values:
                values.append(value)

    def text(value: Any) -> str:
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return format(value, 'g') if number else str(value)

    return {name: values[0] if len(values) == 1 else ', '.join(text(v) for v in values)
            for name, values in seen.items()}


def _recorded_fit_inputs(*, fit_cutoff: Optional[float] = None,
                         n_skipped: Optional[int] = None,
                         weightings: Iterable[str] = ()) -> Dict[str, Any]:
    """`SampleRhRow.fit_inputs` of one line fitted over pooled points: the amplitude
    cutoff and the leading channels skipped that it echoes, each left out where None, and
    the residual weighting each point recorded, its distinct non-empty forms merged as
    `_merged_fit_inputs` merges several fits (absent where no point recorded one)."""
    cutoff_key, skipped_key, weighting_key = _FIT_INPUT_FIELDS
    echoed = {name: _plain_fit_input(value)
              for name, value in ((cutoff_key, fit_cutoff), (skipped_key, n_skipped))
              if value is not None}
    return _merged_fit_inputs([echoed, *({weighting_key: w} for w in weightings if w)])


def _pooled_fit_inputs(res) -> Dict[str, Any]:
    """`SampleRhRow.fit_inputs` of a pooled Γ vs q² or D vs c result `res`, from what it
    echoes (`_recorded_fit_inputs`): the cutoff its per-point cumulants were asked for, under
    a cumulant `gamma_source` only, the channels every point was handed to skip, and the
    weightings its points recorded (`point_weightings`)."""
    cumulant = getattr(res, 'gamma_source', None) == 'cumulant'
    return _recorded_fit_inputs(
        fit_cutoff=getattr(res, 'cumulant_fit_cutoff', None) if cumulant else None,
        n_skipped=getattr(res, 'skip_initial_channels', None),
        weightings=getattr(res, 'point_weightings', ()))


def _entered_run_ids(points, kind: str) -> frozenset:
    """The runs of a point table (`_DLSOrchestration._dls_run_points_with_fits`) whose rate a
    pooled line of `kind` ('gamma_q2' or 'conc_extrap') keeps, by the engine's own drop test,
    `finite_positive` on the Γ or the D it fits. The table's fits are the ones the engine is
    handed (`_shared_point_fits`), so this is the engine's set; a caller's own engine
    arguments, which make the engine fit again, are the one case it can differ. The set that
    chooses the temperature a line's viscosity is read at (`core.workspace.pooled_line_runs`)
    and the runs a line's region record counts (`region_notes`)."""
    rate = 'gamma_s_inv' if kind == 'gamma_q2' else 'd_app_m2_s'
    return frozenset(pt['item_id'] for pt in points if finite_positive(pt[rate]))


#: The Settings cumulant residual-weighting POLICY tokens and the engine request each maps
#: to: 'sourced' is `weighting=None`, each arm's own sourced default; 'uniform' is the
#: unweighted opt-in on either arm. A policy, never an engine token, so a later weighting
#: joins here without migrating a persisted setting.
CUMULANT_WEIGHTING_POLICIES = {'sourced': None, 'uniform': 'uniform'}


def _cumulant_weighting_request(policy: str) -> Optional[str]:
    """The `fit_cumulants` weighting request for a Settings policy token.

    Takes the TOKEN rather than reading the settings, so every reader names
    `self.settings.cumulant_weighting` in its own body -- the form the staleness census
    (`test_every_run_signature_carries_the_settings_its_engine_path_reads`) can see. An
    unrecognised value -- a hand-edited settings.json -- raises naming the setting, the
    landing a hand-edited `cumulant_method` gets at the engine; never a silent fall-back
    to 'sourced'."""
    if policy not in CUMULANT_WEIGHTING_POLICIES:
        raise ValueError(
            f"Settings cumulant_weighting must be one of "
            f"{sorted(CUMULANT_WEIGHTING_POLICIES)}, got {policy!r}. Choose the residual "
            f"weighting in Settings.")
    return CUMULANT_WEIGHTING_POLICIES[policy]


#: The Settings distribution residual-weighting POLICY tokens and the engine request each
#: maps to: 'sourced' is `weighting=None`, the distribution arms' own sourced default;
#: 'g1-squared' is the older constant-variance form on all three arms. A policy, never an
#: engine token, so a later weighting joins here without migrating a persisted setting --
#: which this control is built to take (the whitened form is specified and parked).
DISTRIBUTION_WEIGHTING_POLICIES = {'sourced': None, 'g1-squared': 'g1-squared'}


def distribution_weighting_request(policy: str) -> Optional[str]:
    """The distribution fits' weighting request for a Settings policy token.

    PUBLIC, unlike its cumulant sibling: the DLS tab's per-run weighting control maps its
    choice through this function, so the widget and the Settings seed cannot disagree about
    what a token means. Takes the TOKEN rather than reading the settings. Its one reader
    of the Setting is the seed home `_seed_distribution_kwargs`, a helper the staleness
    census cannot see into (its walk is one level deep), so what keeps a shown result
    honest is each tab's own `_run_signature`: the Distribution tab and the Mode Map each
    ride their own per-run control there (`DistributionFitFields.fit_kwargs`).
    An unrecognised value -- a hand-edited settings.json -- raises naming the setting, the
    landing a hand-edited `cumulant_method` gets at the engine; never a silent fall-back
    to 'sourced'."""
    if policy not in DISTRIBUTION_WEIGHTING_POLICIES:
        raise ValueError(
            f"Settings distribution_weighting must be one of "
            f"{sorted(DISTRIBUTION_WEIGHTING_POLICIES)}, got {policy!r}. Choose the "
            f"residual weighting in Settings.")
    return DISTRIBUTION_WEIGHTING_POLICIES[policy]


# The candidate kinds whose list a session reload empties: each reads a fit the session does
# not save (a form-factor fit, its across-shape value included, by the `sls_ff_` prefix; a
# distribution inversion's peaks; a single-angle ladder), listed again only once re-run.
_RELOAD_EMPTIED_KINDS = ('dls_distribution_peak', _LADDER_KIND)
_RELOAD_EMPTIED_PREFIX = 'sls_ff_'
# The kinds the builders re-derive from what the session saves: its data, its recorded mode
# sets and its Summary rows, so such a source not listed is one the data cannot produce.
_RELOAD_REBUILT_KINDS = (*(extrapolation_result_key(m)[0] for m in _TIER3_METHOD_ORDER),
                         'sls_debye', 'sls_guinier', 'sls_mode_guinier',
                         replicate_rh_key('')[0], 'dls_mode_family')
# The kinds split by source id: the user's own stored run, an `@run` id (a free-intercept
# Γ-vs-q² Run's marked one included), is runtime state a reload empties; every other id of
# the kind is re-derived.
_RELOAD_SPLIT_KINDS = ('dls_cumulant', 'dls_gamma_q2', 'dls_conc_extrap')


def _fit_key(sample_id: str, source_id) -> Tuple[str, Any]:
    """The sample whose fit a stored key names and the key as that sample's own fit carries
    it: a key picked from another sample of the material, that sample's id before
    `_SIBLING_MARK` and its own key after it (`app.controller_cross_sample._sibling_source_id`,
    `_source_sample_id`), and every other key, a keyless one included, `sample_id`'s and
    itself. Only a pick carries the mark, so a reader of 'computed' keys gets them back."""
    # That module imports this one, so its home is read when the key is.
    from app.controller_cross_sample import _SIBLING_MARK, _source_sample_id
    if isinstance(source_id, str) and _SIBLING_MARK in source_id:
        return (_source_sample_id(sample_id, source_id),
                source_id.partition(_SIBLING_MARK)[2])
    return sample_id, source_id


def _reload_empties_its_list(kind, source_id) -> Optional[bool]:
    """Does reloading a session empty the candidate list the source (`kind`, `source_id`)
    would be found in? True for a source whose list reads a fit the session does not save
    (`_RELOAD_EMPTIED_KINDS`, a form-factor kind, an `@run` id of a split kind) and for a
    keyless value, whose source no list can name: absence from the list after a reload is no
    evidence about the data. False for a source the builders re-derive from what the session
    saves (`_RELOAD_REBUILT_KINDS`, any other id of a split kind): its absence proves the
    data can no longer produce it. None for a kind classified neither way, which the passive
    refresh treats as False and the census test refuses. The cumulant is split by its
    source id, never its kind: the user's own Correlogram fit (`_stored_fit_source_id`) is
    gone after a reload while the fit re-derived at the Settings order is not."""
    if not kind:
        return True
    if not isinstance(kind, str):
        return None
    if kind in _RELOAD_SPLIT_KINDS:
        return _is_stored_fit_source_id(source_id) or (kind, source_id) in _POOLED_RUN_KEYS
    if kind in _RELOAD_EMPTIED_KINDS or kind.startswith(_RELOAD_EMPTIED_PREFIX):
        return True
    if kind in _RELOAD_REBUILT_KINDS:
        return False
    return None


class _DLSOrchestration:
    """`Controller`'s DLS analyses and the DLS Summary rows they write: a mixin with no
    `__init__` and no state of its own."""

    # ----------------------------------------------------------------------
    # DLS analysis orchestration
    # ----------------------------------------------------------------------
    def _seed_cumulant_kwargs(self, kw: dict) -> dict:
        """Seed one `fit_cumulants` call's kwargs from Settings -- the ONE home.

        Every controller path that fits a cumulant seeds from here: the Correlogram tab's
        own fit, the tier-1 Rh candidate, the Gamma-vs-q^2 / D-vs-c points and pooled fits,
        DDLS and replicate averaging. They share no other code, so a Settings value one of
        them read and another missed is how the promoted number and the shown number came
        to be two fits of one correlogram (enforced by
        `test_every_dls_fit_call_site_reads_its_inputs_from_their_one_home`).

        `setdefault` throughout, because Settings SEED and never override: an explicit
        caller value -- the Correlogram tab's order box, an API call, a test -- still wins.
        The ORDER is seeded here too: every path without an order control of its own fits
        at the Settings order, so the Settings order means one thing on all of them. The
        weighting is looked up only when the caller gave none, so an explicit value never
        runs through the policy mapping and its refusal of an unknown token.

        Returns the kwargs under `fit_cumulants`' own names, `order` included."""
        kw.setdefault('order', self.settings.cumulant_order)
        kw.setdefault('skip_initial_channels', self.settings.skip_initial_channels)
        kw.setdefault('method', self.settings.cumulant_method)
        kw.setdefault('fit_cutoff', self.settings.cumulant_fit_cutoff)
        if 'weighting' not in kw:
            kw['weighting'] = _cumulant_weighting_request(self.settings.cumulant_weighting)
        return kw

    @staticmethod
    def _pooled_cumulant_kwargs(seeds: dict) -> dict:
        """`_seed_cumulant_kwargs`' values under the names the Gamma-vs-q^2 and D-vs-c
        engines take them by -- a renaming, never a second seed."""
        return dict(skip_initial_channels=seeds['skip_initial_channels'],
                    cumulant_method=seeds['method'],
                    cumulant_fit_cutoff=seeds['fit_cutoff'],
                    cumulant_weighting=seeds['weighting'],
                    cumulant_order=seeds['order'])

    def analysis_region_kwargs(self, item_id: str, method: str,
                               region: Optional[RegionState]) -> Dict:
        """The engine kwargs one `method` fit of measurement `item_id` reads from the DLS
        analysis region -- the one reading every surface and path shares
        (`app/analysis_region.py` states the rule).

        Reads the measurement's raw correlogram and the Settings the fit itself reads
        (the skipped channels, and the cumulant method, which decides between the two
        baseline inputs), so the channels a span is counted over are the fit's own. A
        measurement no longer in the workspace -- a ticked id can outlive it between a
        removal and the selection's prune -- gets the window alone, so a staleness check
        compares rather than raises. `region` None is the unticked box: nothing."""
        lm = self.workspace.measurements.get(item_id)
        if lm is None:
            return region_fit_kwargs(np.zeros(0), np.zeros(0), method,
                                     None if region is None else RegionState(
                                         region.tau_min_s, region.tau_max_s,
                                         window_touched=region.window_touched))
        return region_fit_kwargs(
            np.asarray(lm.raw['delay_times_s'], dtype=float),
            np.asarray(lm.raw['correlogram'], dtype=float), method, region,
            cumulant_method=self.settings.cumulant_method,
            skip_initial_channels=self.settings.skip_initial_channels)

    @staticmethod
    def region_notes(region: Optional[RegionState], sent) -> Tuple[Note, ...]:
        """The notes a checked run records (`app.analysis_region.region_notes`), from the
        region kwargs `sent` to each run whose fit entered the result: () for an unticked
        box, which runs on each run's own defaults -- the silent default."""
        return _region_notes(region, sent)

    def _region_inputs(self, lms, method: str,
                       region: Optional[RegionState]) -> Dict[str, Dict]:
        """{item_id: that measurement's region kwargs} for a checked path, {} unticked."""
        if region is None:
            return {}
        return {lm.item_id: self.analysis_region_kwargs(lm.item_id, method, region)
                for lm in lms}

    def _cumulant_fit_stamp(self, item_id: str, seeds: dict) -> tuple:
        """What a stored per-measurement cumulant fit read from OUTSIDE its own tab: the
        values a fit reads of the measurement, its sample's included
        (`_fit_input_signature`, so a label edit leaves the fit fresh), and the Settings
        seeds the fit took -- the skipped channels, method, cutoff and weighting request.
        Not the order or the region, which were the tab's own (its order box, its handles)
        and are not a Setting that could move under it."""
        return (self._fit_input_signature([item_id]), seeds['skip_initial_channels'],
                seeds['method'], seeds['fit_cutoff'], seeds['weighting'])

    def _stored_cumulant_fit(self, item_id: str):
        """The user's own Correlogram cumulant fit of `item_id` while it is FRESH -- its
        stamp still equals what the same committed params and Settings give now -- else
        None. The `_stored_dls_run` shape, one measurement wide: stale when a commit or a
        Settings change moved an input the fit read, and unstamped reads as stale.
        A Settings value the seed home refuses (a hand-edited weighting) reads as stale
        too, so the builder re-derives and isolates that refusal as before."""
        key = ('cumulants', item_id)
        res = self.results.get(key)
        stamp = self._dls_run_sig.get(key)
        if res is None or stamp is None:
            return None
        try:
            now = self._cumulant_fit_stamp(item_id, self._seed_cumulant_kwargs({}))
        except ValueError:
            return None
        return res if stamp[1] == now else None

    @contextlib.contextmanager
    def _withdraw_on_refusal(self, key: Optional[tuple] = None, *,
                             table1: Optional[Tuple[str, str]] = None,
                             table2: Optional[tuple] = None,
                             replicate: Optional[tuple] = None,
                             also: Sequence[tuple] = (),
                             sls_sample: Optional[tuple] = None):
        """A refused run withdraws what it would have replaced: the rule's one written
        home, and the context every run that stores a result executes in. On any
        exception raised inside it, it withdraws, then re-raises; it never swallows the
        refusal.

        What goes: the previous result and its run stamps under `key`, and under each
        further key in `also` (a run that stores more than one result); for a pooled
        line's key, the inputs its previous Run read (`dls_run_inputs`), which would
        otherwise re-derive the withdrawn result's value after a reload; the durable Summary
        row(s) the path writes -- `table1` (item_id, method) for Summary Table 1, `table2`
        (sample_id, source_kind, fraction) for every Table 2 row of that kind and fraction
        (a mode-family run writes one per family), `replicate` (sample_id, fraction,
        method) for a replicate average; and a 'computed' sample Rh promoted from a
        withdrawn Table 2 row, keyed to the artifact (`_drop_table2_rows`). A hand-entered
        or picked Rh is never touched. `sls_sample` (sample_id, fraction), for the SLS run
        that writes the sample's Mw, Rg and A2: every 'computed' one of the three goes,
        each recorded as a cleared value (`_clear_computed_sls`); a 'user' or 'picked'
        value is never touched.

        Nothing is remembered or flagged: what a surface shows after Run comes from that
        Run. A replicate average's refusal names the average it cleared in its own
        message, as the averaging dialog
        does when an average clears; elsewhere the row goes without a notice.
        Over-inclusion is the safe direction: one Run restores what did not need
        withdrawing, where a stale value feeds rho and the Summary export
        (`_sweep_runs_left`'s argument).
        """
        try:
            yield
        except Exception as exc:
            if key is not None:
                self._store.drop(key)             # the result first, then its stamps
                if key[0] in POOLED_LINE_KINDS:
                    self.dls_run_inputs.pop(key, None)
            for extra in also:
                self._store.drop(extra)
            if sls_sample is not None:
                self._clear_computed_sls(*sls_sample)
            if table1 is not None:
                self.workspace.replace_dls_rows_for(*table1)
            if table2 is not None:
                sid, kind, frac = table2
                self._drop_table2_rows(sid, frac, (kind,))
            if replicate is not None:
                sid, frac, method = replicate
                if sid in self.workspace.samples:
                    cleared = self._clear_replicate_rh(sid, frac, method)
                    # The averaging warning shows the refusal's own text, so the sentence
                    # rides on it; a one-message refusal only, so its type and any notes
                    # it carries are untouched.
                    if (cleared and len(exc.args) == 1
                            and isinstance(exc.args[0], str)):
                        exc.args = (f'{exc.args[0]} {cleared}',)
                else:
                    # An orphaned row has no SampleResult to clear (the shape
                    # `clear_cumulant_dependent_results` step 4 drops).
                    self.workspace.remove_sample_rh_row(
                        sid, 'replicate_avg', replicate_source_set(method, frac))
            raise

    def _clear_program_value(self, sample_id: str, fraction: Optional[str],
                             quantity: str) -> None:
        """Clear one program-stored quantity of (sample, fraction) and record the key it
        held, (`<q>_kind`, `<q>_source_id`), as that quantity's cleared value, which
        `cleared_value_reason` reads to name the cause. The one clear a passive refresh
        or a refused Run makes of a value the program chose; the caller has checked the
        tier. The quantity's load snapshot goes with the value, so a value written later
        is never compared against a load it did not come from (`_held_since_load`).
        In memory only: never written to a session."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        self._cleared_values[(sample_id, fraction, quantity)] = (
            getattr(r, f'{quantity}_kind'), getattr(r, f'{quantity}_source_id'))
        self._load_snapshot.pop((sample_id, fraction, quantity), None)
        reset_result_quantity(r, quantity)

    def _clear_computed_sls(self, sample_id: Optional[str],
                            fraction: Optional[str]) -> None:
        """Clear every 'computed' Mw, Rg and A2 of (sample, fraction) that holds a value,
        each recorded as a cleared value (`_clear_program_value`), so an emptied cell can
        name what the fit now lacks (`cleared_value_reason`); a 'user' or 'picked' one is
        never touched, and a sample no longer held has nothing to clear. Its role: the clear
        of an SLS fit's values once the Run or the runs they came from no longer stand."""
        if sample_id not in self.workspace.samples:
            return
        r = self.workspace.samples[sample_id].result_for(fraction)
        for q in ('mw', 'rg', 'a2'):
            if (getattr(r, f'{q}_source') == 'computed'
                    and getattr(r, RESULT_VALUE_FIELDS[q]) is not None):
                self._clear_program_value(sample_id, fraction, q)

    def _drop_table2_rows(self, sample_id: Optional[str], fraction: Optional[str],
                          kinds: Iterable[str]) -> None:
        """Drop every Summary Table 2 row of (sample, fraction) whose kind is in `kinds`,
        with the run stored under its key and a 'computed' sample Rh promoted from it,
        keyed to the artifact: the stored Rh is cleared only when it equals the row's
        (`rh_nm == row.rh_nm`), so a 'computed' Rh another path wrote stays, and a picked
        or typed Rh is never touched. A replicate-average row goes through
        `_clear_replicate_rh`, which applies the same predicate. Its role: the drop of
        Table 2 rows once the Run or the runs they came from no longer stand; a row whose
        sample is no longer held goes with nothing else to clear."""
        kinds = set(kinds)
        held = sample_id in self.workspace.samples
        for row in [r for r in self.workspace.sample_rh_rows.values()
                    if r.sample_id == sample_id and r.fraction == fraction
                    and r.source_kind in kinds]:
            if row.source_kind == 'replicate_avg' and held:
                self._clear_replicate_rh(sample_id, fraction,
                                         replicate_source_method(row.source_set))
                continue
            self._store.drop((row.source_kind, sample_id, fraction))
            self.workspace.remove_sample_rh_row(sample_id, row.source_kind, row.source_set)
            if held:
                r = self.workspace.samples[sample_id].result_for(fraction)
                if r.rh_source == 'computed' and r.rh_nm == row.rh_nm:
                    reset_result_quantity(r, 'rh')

    def _forget_cleared_value(self, sample_id: str, fraction: Optional[str],
                              quantity: str) -> None:
        """Drop the cleared-value record and the load snapshot of (sample, fraction,
        quantity): the quantity was written again, so no cleared value is its state, and
        the value it now holds is not the one `load_session` read, even under that load's
        key and inputs, so neither the passive keep nor a pick's state compares it with the
        load (`_held_since_load`). Every writer of a quantity calls it."""
        self._cleared_values.pop((sample_id, fraction, quantity), None)
        self._load_snapshot.pop((sample_id, fraction, quantity), None)

    def _end_reload_doubt(self, sample_id: Optional[str], fraction: Optional[str],
                          names_the_slot: Callable[[Any, Any], bool]) -> None:
        """Drop the load snapshot of every value of `fraction` whose stored key, read as its
        own sample's (`_fit_key`), names a fit of `sample_id` that a Run is replacing,
        `names_the_slot(kind, key)` being that Run's test of a key. The fit runs again, so
        the value, 'computed' or 'picked', no longer has the reload's benefit of the doubt
        (`_held_since_load`), whether or not the Run lists its key again, a pick of it on
        another sample of the material included. A Run of such a fit calls it first in its
        refusal context (`_withdraw_on_refusal`), since a refused Run withdraws the fit it
        would have replaced. In memory only."""
        for at, loaded in list(self._load_snapshot.items()):
            if at[1] != fraction:
                continue
            holder, own = _fit_key(at[0], loaded[1])
            if holder == sample_id and names_the_slot(loaded[0], own):
                del self._load_snapshot[at]

    def _distribution_input_signature(self, item_id: str, method: str) -> tuple:
        """What a stored `method` inversion of `item_id` read from outside its own tab: the
        values a fit reads of the measurement, its sample's included
        (`_fit_input_signature`, so a label edit leaves the fit fresh), and the Settings
        seeds an inversion takes (the Rh grid, the residual weighting, the skipped channels
        and, for CONTIN, the α Settings), read from their one home
        `_seed_distribution_kwargs` so the two cannot drift. The `_cumulant_fit_stamp`
        shape, for a distribution peak's value."""
        seeds = self._seed_distribution_kwargs({}, method)
        return (self._fit_input_signature([item_id]), tuple(sorted(seeds.items())))

    def _stored_distribution_fit(self, item_id: str, method: str):
        """The user's own `method` inversion of `item_id` while it is FRESH -- its stamp
        still equals what the same committed values and Settings give now -- else None. The
        `_stored_cumulant_fit` shape: stale when a commit or a Settings change moved an
        input the fit read, and unstamped reads as stale. A Settings value the seed home
        refuses reads as stale too. A stale fit stays stored, which the Distribution
        sub-tab draws out of date; only the Rh builder stops offering its peaks."""
        key = ('distribution', item_id, method)
        res = self.results.get(key)
        stamp = self._distribution_stamps.get(key)
        if res is None or stamp is None:
            return None
        try:
            now = self._distribution_input_signature(item_id, method)
        except ValueError:
            return None
        return res if stamp[1] == now else None

    def _loaded_value_signature(self, sample_id: str, fraction: Optional[str],
                                quantity: str, kind, source_id) -> Optional[tuple]:
        """The inputs the fit behind a stored value reads, by the value's key (`kind`,
        `source_id`): `_form_factor_run_signature` for an SLS Mw, Rg or A2; for an Rh, the
        cumulant fit stamp (`_cumulant_fit_stamp`) or the distribution peak's
        (`_distribution_input_signature`) of the run its key names, and for every other key,
        a keyless one included, `_dls_run_stamp` over the fraction's DLS runs. None when a
        Settings value the seed homes refuse leaves nothing to compare. The cumulant stamp
        is read only for the user's own Correlogram fit (an `@run` key), which ran at its
        tab's order box, so the Settings order it leaves out is not one of that fit's
        inputs; a re-derived cumulant's key never reaches the comparison
        (`_reload_empties_its_list`). A key picked from another sample of the material is
        read as that sample's own, against its runs (`_fit_key`); None when the workspace
        no longer holds that sample, or a run the key names (`_source_selection`: a
        distribution peak's, the user's own cumulant fit's), whose key no Run lists again,
        so such a value never reads as held since the load."""
        sample_id, source_id = _fit_key(sample_id, source_id)
        if sample_id not in self.workspace.samples:
            return None
        runs = _source_selection(kind, source_id).item_ids
        if any(item_id not in self.workspace.measurements for item_id in runs):
            return None
        if quantity != 'rh':
            return self._form_factor_run_signature(sample_id, fraction)
        try:
            if kind == 'dls_cumulant' and runs:
                return self._cumulant_fit_stamp(runs[0], self._seed_cumulant_kwargs({}))
            if kind == 'dls_distribution_peak' and runs:
                return self._distribution_input_signature(runs[0],
                                                          source_id.partition('@')[0])
        except ValueError:
            return None
        return self._dls_run_stamp(
            [lm.item_id for lm in self.workspace.sample_measurements(sample_id, 'dls')
             if lm.committed_params.get('mw_fraction') == fraction])

    def _held_since_load(self, sample_id: str, fraction: Optional[str],
                         quantity: str) -> bool:
        """Whether the stored value of `quantity` is one `load_session` read and nothing has
        moved under it since: a session reload empties the list its source would be found in
        (`_reload_empties_its_list`), and the load read it with the same stored key and the
        same inputs to its own fit as now (`_load_snapshot`, `_loaded_value_signature`).
        The stored fields are compared as stored, so a keyless value from a session written
        before keys existed holds on an unchanged reload. False for a value written since
        the load (its writer drops the snapshot), one whose fit a Run has run again since
        (`_end_reload_doubt`), one whose inputs moved since, and one whose source the
        builders re-derive from what the session saves. A pick from another
        sample of the material is classified by its own key there (`_fit_key`). THE one
        comparison behind the passive refresh's keep of a 'computed' value
        (`_keeps_loaded_value`) and a pick's state while its list is empty
        (`Controller.pick_state`)."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        kind = getattr(r, f'{quantity}_kind')
        source_id = getattr(r, f'{quantity}_source_id')
        if not _reload_empties_its_list(kind, _fit_key(sample_id, source_id)[1]):
            return False
        loaded = self._load_snapshot.get((sample_id, fraction, quantity))
        if loaded is None:
            return False
        now = self._loaded_value_signature(sample_id, fraction, quantity, kind, source_id)
        return now is not None and loaded == (kind, source_id, now)

    # The one exception to a passive refresh's clear; `_reload_empties_its_list` draws
    # its dividing line.
    def _keeps_loaded_value(self, sample_id: str, fraction: Optional[str], quantity: str,
                            cands) -> bool:
        """Whether a passive refresh with nothing auto-selectable keeps the program-stored
        value of `quantity` rather than clearing it: only when its own source is not among
        `cands`, by its key, and the value is held since the load (`_held_since_load`: a
        reload empties its source's list, and the load read it with the same key and the
        same inputs to its own fit as now). Any other value is cleared: one written in this
        session, one whose inputs moved since the load, and one whose source the builders
        re-derive from what the session saves, whose absence proves the data can no longer
        produce it even on an unchanged reload (a session saved after a mask with no
        refresh between)."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        if any(result_key_matches(r, quantity, c.kind, c.source_id) for c in cands):
            return False
        return self._held_since_load(sample_id, fraction, quantity)

    def cleared_value_reason(self, sample_id: str, fraction: Optional[str],
                             quantity: str) -> Tuple[MissingInput, ...]:
        """Why the program-stored `quantity` of (sample, fraction) was cleared, as far as the
        program can prove it: the fit-requirement roster's missing inputs for the fit the
        cleared key names (`_clear_program_value`), over the selection or runs that key
        names. SLS kinds read `sls_fit_availability`: Zimm, Berry and a form factor over the
        whole fraction, Debye and Guinier at the key's concentration (the fit there, whichever
        series the key also names) or, for a series with no concentration, its `SeriesId`, a
        ladder at its angle.
        DLS kinds read `dls_fit_availability` over the key's runs (a cumulant's or a peak's
        run, a stored `@run` line's runs, a re-derived line's runs at its concentration or
        angle), and those runs' missing viscosity, `_DLS_REQ_VISCOSITY`, which the
        universal rows leave out.

        An empty tuple when nothing was cleared, when the roster names nothing, and, without
        reading the roster, when the key's selection is empty or its form is one
        `_source_selection` does not invert (a replicate average, a mode family, a `@run`
        whose run is gone), when an SLS key's fraction holds no series (each removed, moved
        or refiled), or when a Debye or Guinier key names no series of the fraction
        (its run gone, or its concentration cleared or typed since): over no runs
        the roster reads zero counts as missing angles and
        concentrations, a cause the surface must not name: it names only a cause the
        program can prove."""
        held = self._cleared_values.get((sample_id, fraction, quantity))
        if held is None or sample_id not in self.workspace.samples:
            return ()
        kind, source_id = held
        if not isinstance(kind, str):
            return ()
        if kind.startswith('sls_') and not self.sls_series_keys(sample_id, fraction):
            # The fraction holds no series now (each removed, moved or refiled): the roster
            # there counts zero angles and concentrations, a cause not to name.
            return ()
        if kind in ('sls_zimm', 'sls_berry'):
            return self.sls_fit_availability(sample_id, fraction)[kind[len('sls_'):]].missing
        if kind.startswith('sls_ff_'):
            model = next((m for m in ff.FORM_FACTOR_MODELS if kind in _form_factor_kinds(m)),
                         None)
            entry = (None if model is None else
                     self.sls_fit_availability(sample_id, fraction).get(('form_factor', model)))
            return () if entry is None else entry.missing
        run_kind = {'dls_gamma_q2': 'gamma_q2', 'dls_conc_extrap': 'conc_extrap'}.get(kind)
        stored = ([lm.item_id for lm in self._stored_run_measurements(
            run_kind, sample_id, fraction)] if run_kind else [])
        sel = _source_selection(kind, source_id, stored)
        sls_key = {'sls_debye': 'debye', 'sls_guinier': 'guinier',
                   _LADDER_KIND: 'ladder'}.get(kind)
        if sls_key is not None:
            series: Optional[SeriesKey] = sel.concentration
            if sls_key != 'ladder' and sel.item_ids and series is None:
                # A series with no concentration, read at its `SeriesId` while it is loaded.
                if sel.item_ids[0] not in self.workspace.measurements:
                    return ()
                series = SeriesId(sel.item_ids[0])
            if series is None and sel.angle is None:
                return ()
            if sls_key != 'ladder' and _series_identity(series) not in {
                    _series_identity(k) for k in self.sls_series_keys(sample_id, fraction)}:
                # The key names no series of the fraction now (its concentration cleared or
                # typed since): the roster there counts zero angles, a cause not to name.
                return ()
            return self.sls_fit_availability(
                sample_id, fraction, concentration=series,
                angle=sel.angle)[sls_key].missing
        dls_key = {'dls_cumulant': ('correlogram', 'cumulant'),
                   'dls_gamma_q2': 'gamma_q2', 'dls_conc_extrap': 'conc_extrap'}.get(kind)
        if kind == 'dls_distribution_peak' and isinstance(source_id, str):
            dls_key = ('distribution', source_id.partition('@')[0])
        if dls_key not in DLS_FIT_REQUIREMENTS:
            return ()
        ids = list(sel.item_ids)
        if sel.concentration is not None or sel.angle is not None:
            # A re-derived line's runs, as the Rh builder groups them: the fraction's
            # non-VH runs with a concentration, at the key's concentration or angle.
            ids = []
            for lm in self.workspace.sample_measurements(sample_id, 'dls'):
                p = lm.committed_params
                if (p.get('mw_fraction') != fraction
                        or _polarization_state(p.get('analyzer_geometry')) == 'VH'
                        or p.get('concentration_g_per_mL') is None):
                    continue
                try:
                    at = (round_concentration_for_identity(p['concentration_g_per_mL'])
                          == sel.concentration if sel.concentration is not None
                          else round_angle_for_identity(p.get('angle_deg')) == sel.angle)
                except (TypeError, ValueError):
                    continue
                if at:
                    ids.append(lm.item_id)
        ids = [i for i in ids if i in self.workspace.measurements]
        if not ids:
            return ()
        missing = self.dls_fit_availability(ids)[dls_key].missing
        lms = [self.workspace.measurements[i] for i in ids]
        viscosity = _availability((_DLS_REQ_VISCOSITY,), _DLSFitState(
            runs=tuple(self._composed_values_of(lm) for lm in lms),
            names=tuple(measurement_display_name(lm) for lm in lms))).missing
        return missing + tuple(m for m in viscosity if m not in missing)

    def run_cumulants(self, item_id: str, order: Optional[int] = None, **kw):
        key = ('cumulants', item_id)
        # A refused re-Run leaves no fit for tier 1 to promote (`_withdraw_on_refusal`).
        with self._withdraw_on_refusal(key, table1=(item_id, 'cumulant')):
            # The user's own fit of this run (`{item_id}@run`) runs again, stored or
            # refused, so a loaded value of it is no longer held since the load.
            for sid, fraction in self._owners_of_runs([item_id])[0]:
                self._end_reload_doubt(sid, fraction, lambda kind, own: (
                    kind == 'dls_cumulant' and own == _stored_fit_source_id(item_id)))
            m = self.workspace.build(item_id)
            if order is not None:               # an explicit order (the tab's box) wins
                kw['order'] = order
            # Settings-seeded from the one home -- `setdefault`, so an explicit caller value
            # still wins. The committed mean count rate and the parser's per-channel sample
            # times -- the inputs the nonlinear arm's sourced residual weight reads -- ride
            # on `m` itself (`Workspace.build`), so nothing is threaded here for
            # them; `CumulantResult.weighting` and `.sample_time_provenance` disclose what
            # entered.
            self._seed_cumulant_kwargs(kw)
            res = dls_engine.fit_cumulants(m, **kw)
            # STAMP-BEFORE-PUBLISH, as run_gamma_q2: the tier-1 candidate reads the fit
            # only while its stamp matches.
            self._cumulant_fit_counter += 1
            self._store.put(key, res, stamps={'dls_run_sig': (
                self._cumulant_fit_counter, self._cumulant_fit_stamp(item_id, kw))})
            self._snapshot_parametric(item_id, 'cumulant', res)
            # A pick of this fit (`{item_id}@run`) takes the tier-1 candidate the Rh builder
            # lists for it (`_cumulant_rh_candidate`) and stays picked, the tier rule's Run
            # arm (`SampleResult`'s docstring); a non-finite Rh, a run with no viscosity,
            # as the no-value bundle. Only while the builder reads this fit
            # (`_stored_cumulant_fit`) for a run it lists at all (not VH); no other value
            # moves (`refresh_only`).
            lm = self.workspace.measurements[item_id]
            sid = self._sample_id_of(item_id)
            if (sid is not None and self._stored_cumulant_fit(item_id) is res
                    and _polarization_state(
                        lm.committed_params.get('analyzer_geometry')) != 'VH'):
                fraction = lm.committed_params.get('mw_fraction')
                cand = self._cumulant_rh_candidate(
                    lm, res, _stored_fit_source_id(item_id), no_value=True)
                self._write_run_value(
                    sid, fraction, 'rh', (cand.kind, cand.source_id),
                    lambda _r, tier: self.set_sample_rh(sid, cand, fraction,
                                                       explicit=tier == 'picked'),
                    usable=_rh_value_promotable(cand.value), refresh_only=True)
            return res

    def run_single_exponential(self, item_id: str, **kw):
        key = ('single_exp', item_id)
        with self._withdraw_on_refusal(key, table1=(item_id, 'single')):
            m = self.workspace.build(item_id)
            kw.setdefault('skip_initial_channels', self.settings.skip_initial_channels)
            res = dls_engine.fit_single_exponential(m, **kw)
            self.results[key] = res
            self._snapshot_parametric(item_id, 'single', res)
            return res

    def run_double_exponential(self, item_id: str, **kw):
        key = ('double_exp', item_id)
        with self._withdraw_on_refusal(key, table1=(item_id, 'double')):
            m = self.workspace.build(item_id)
            kw.setdefault('skip_initial_channels', self.settings.skip_initial_channels)
            res = dls_engine.fit_double_exponential(m, **kw)
            self.results[key] = res
            self._snapshot_parametric(item_id, 'double', res)
            return res

    def run_kww(self, item_id: str, **kw):
        key = ('kww', item_id)
        with self._withdraw_on_refusal(key, table1=(item_id, 'kww')):
            m = self.workspace.build(item_id)
            kw.setdefault('skip_initial_channels', self.settings.skip_initial_channels)
            res = dls_engine.fit_kww(m, **kw)
            self.results[key] = res
            self._snapshot_parametric(item_id, 'kww', res)
            return res

    def _seed_distribution_kwargs(self, kw: dict, method: str) -> dict:
        """Seed one distribution inversion's kwargs from Settings -- the ONE home.

        Every controller path that runs a CONTIN/NNLS/lognormal inversion seeds
        from here, so a Settings value the inversion reads cannot reach one path
        and silently miss another -- a real hazard rather than a theoretical one,
        because those paths share no other code (enforced by
        `test_every_inversion_call_site_seeds_from_the_one_home`).

        `setdefault` throughout, because Settings SEED and never override: an
        explicit caller kwarg -- the Distribution tab's per-run fields, an API
        call, a test -- still wins over the seed.

        The method split mirrors the fitter dispatch below: the alpha sweep and
        its selection method are CONTIN's alone, and NNLS/lognormal would refuse
        them. The residual weighting is NOT in that split: all three arms take
        `weighting`, and a weight that reached only CONTIN would give the same
        measurement two analyses depending on which arm the user picked.

        The amplitude floor has no Settings entry: the Distribution sub-tab and the Mode
        Map each hand their own box's value, and a caller that passes none (the API, a
        test) gets the engine's sourced default, `DEFAULT_AMPLITUDE_FLOOR`. Every arm
        records it on its result.
        """
        kw.setdefault('amplitude_floor', DEFAULT_AMPLITUDE_FLOOR)
        kw.setdefault('rh_min_nm', self.settings.rh_grid_min_nm)
        kw.setdefault('rh_max_nm', self.settings.rh_grid_max_nm)
        kw.setdefault('n_grid', self.settings.rh_grid_points)
        kw.setdefault('skip_initial_channels', self.settings.skip_initial_channels)
        # Not `setdefault`: its default is evaluated eagerly, so the mapping's refusal of an
        # unrecognised token fired even when the caller's own choice was about to win.
        if 'weighting' not in kw:
            kw['weighting'] = distribution_weighting_request(
                self.settings.distribution_weighting)
        if method not in ('nnls', 'lognormal'):
            kw.setdefault('alpha_min', self.settings.lcurve_alpha_min)
            kw.setdefault('alpha_max', self.settings.lcurve_alpha_max)
            kw.setdefault('alpha_method', self.settings.contin_alpha_method)
            kw.setdefault('ftest_prob_reject',
                          self.settings.contin_ftest_prob_reject)
            kw.setdefault('gcv_gamma', self.settings.contin_gcv_gamma)
        return kw

    def run_distribution(self, item_id: str, method: str = 'contin', **kw):
        key = ('distribution', item_id, method)
        with self._withdraw_on_refusal(key, table1=(item_id, method)):
            # The fit a loaded peak value names runs again, stored or refused, under either
            # key form and whether or not this fit lists its key again.
            for sid, fraction in self._owners_of_runs([item_id])[0]:
                self._end_reload_doubt(sid, fraction, lambda kind, own: (
                    kind == 'dls_distribution_peak' and isinstance(own, str)
                    and own.startswith(f'{method}@')
                    and _source_selection(kind, own).item_ids == (item_id,)))
            m = self.workspace.build(item_id)
            self._seed_distribution_kwargs(kw, method)
            if method == 'nnls':
                res = dls_engine.fit_nnls(m, **kw)
            elif method == 'lognormal':
                res = dls_engine.fit_lognormal(m, **kw)
            else:
                res = dls_engine.fit_contin(m, **kw)
            # STAMP-BEFORE-PUBLISH, as `run_cumulants`: the Rh builder reads the fit only
            # while the stamp's inputs match (`_stored_distribution_fit`). The never-reused
            # version number in front makes a re-fit move `dls_run_signature` even when no
            # input moved, and guards the candidate memo against `id()` reuse.
            self._distribution_stamp_counter += 1
            try:
                inputs = self._distribution_input_signature(item_id, method)
            except ValueError:
                # A Settings value the seed home refuses, outranked here by the caller's
                # explicit one: the fit ran, but nothing is left to compare, so it reads
                # as stale and is not offered.
                inputs = None
            self._store.put(key, res, stamps={'distribution_stamps': (
                self._distribution_stamp_counter, inputs)})
            self._snapshot_distribution(item_id, method, res)
            lm = self.workspace.measurements[item_id]
            sid = self._sample_id_of(item_id)
            fraction = lm.committed_params.get('mw_fraction')
            # A pick of one of this fit's peaks whose key the Run still lists takes the
            # candidate the Rh builder lists for it (`_distribution_peak_rh_candidates`)
            # and stays picked, the tier rule's Run arm (`SampleResult`'s docstring); a
            # pick the Run no longer lists is left as it was, and the tab names it
            # (`picks_a_run_unlisted`). Only for a run the builder lists at all (not VH);
            # no other value moves (`refresh_only`).
            if sid is not None and _polarization_state(
                    lm.committed_params.get('analyzer_geometry')) != 'VH':
                for cand in self._distribution_peak_rh_candidates(item_id, method, res):
                    self._write_run_value(
                        sid, fraction, 'rh', (cand.kind, cand.source_id),
                        lambda _r, tier, cand=cand: self.set_sample_rh(
                            sid, cand, fraction, explicit=tier == 'picked'),
                        usable=_rh_value_promotable(cand.value), refresh_only=True)
            return res

    def reweight_distribution(self, item_id: str, distribution, weighting: str,
                              model: Optional[str] = None, *,
                              on_invalid: str = 'flag', **cutoffs):
        """Re-express an intensity distribution as volume/surface/number-weighted.

        `distribution` is an already-computed intensity fit (from ``run_distribution``),
        as the Distribution tab holds it: a ``ContinResult`` or a bare
        ``DistributionResult`` (NNLS, lognormal). The engine is handed the distribution
        itself; a ``ContinResult``'s record of how its alpha was chosen and its notes,
        which hold the alpha cautions and the distribution's own notes, are handed beside
        it, for the reweighted result to record (``source_*``). The optics (the run's
        medium refractive index and wavelength, and its sample's hand-entered solute
        refractive index) are read off the measurement the run is composed into
        (`Workspace.build`), so the reweighting uses exactly the numbers the distribution
        was fit with. Pure pass-through to ``analysis.optical_model`` (controller-mediated;
        the engine stays Qt-free).
        Report-only -- the result carries no ± (invariant 8), so it is deliberately NOT
        cached in ``self.results`` alongside the SE-bearing fits and does not enter
        ``_SE_BEARING_KINDS``; the GUI holds it and passes it to export.

        Raises ``OpticalModelError`` for a non-spherical model, RDG/Mie without a solute RI,
        or ``on_invalid='refuse'`` with out-of-range bins, and ValueError when the run no
        longer composes a measurement.
        """
        m = self.workspace.build(item_id)
        dist = getattr(distribution, 'distribution', distribution)
        return optical.reweight_distribution(
            dist, weighting, model,
            n_medium=m.solvent_refractive_index,
            wavelength_nm=m.wavelength_nm,
            n_solute=m.solute_refractive_index,
            on_invalid=on_invalid,
            alpha_selection_method=getattr(distribution, 'alpha_selection_method', None),
            gcv_gamma=getattr(distribution, 'gcv_gamma', None),
            ftest_prob_reject=getattr(distribution, 'ftest_prob_reject', None),
            source_notes=(tuple(distribution.notes) if dist is not distribution else None),
            **cutoffs)

    # ---- what each DLS analysis needs before it can run (DLS_FIT_REQUIREMENTS) ----

    def dls_fit_availability(self, item_ids: Iterable[str], *,
                             exclude_angles: Iterable[float] = ()
                             ) -> Dict[Union[str, Tuple[str, str]], FitAvailability]:
        """Which DLS analyses the runs `item_ids` can run, and for each one they cannot,
        every input they lack: one `FitAvailability` per `DLS_FIT_REQUIREMENTS` key, each
        judged over the runs named. A tab that fits runs one at a time asks once per run;
        a pooled tab asks once for its ticked set; DDLS asks for `ddls_fit_runs`, with the
        paired angles its ticks leave out (`exclude_angles`, as `run_ddls` takes them).
        A pure read of the committed values each run is composed with
        (`_composed_values`): no run is built, no data value is read and no fit is run, so
        an analysis offered here can still refuse at Run when its measured values cannot
        support it. Over no runs a condition holds and a count reads zero."""
        lms = [self.workspace.measurements[i] for i in item_ids]
        state = _DLSFitState(runs=tuple(self._composed_values_of(lm) for lm in lms),
                             names=tuple(measurement_display_name(lm) for lm in lms),
                             exclude_angles=tuple(float(a) for a in exclude_angles))
        return {key: _availability(requirements, state)
                for key, requirements in DLS_FIT_REQUIREMENTS.items()}

    def _composed_values_of(self, lm) -> Dict[str, Any]:
        """The committed values run `lm` is composed with, its sample's included
        (`_composed_values`), read without building it."""
        return _composed_values(lm, self.workspace.samples.get(lm.sample_id))

    def _line_stokes_einstein(self, sample_id: str, runs):
        """The Stokes-Einstein inputs of a pooled line of `sample_id` whose entered runs are
        `runs` (`LoadedMeasurement`s, in their order), for the engines that take them as
        one argument (DDLS, the mode family): the engine's own
        `pooled_stokes_einstein_inputs` over each run's temperature and viscosity as
        composed with its sample (`core.workspace.stokes_einstein_inputs`), read without
        building it, each handed the line's one viscosity
        (`core.workspace.pooled_line_runs`). Each run keeps its own temperature, None where
        it composes none, so a span of temperatures is recorded by the engine's rule and a
        missing one is named as such; no run differs in viscosity or lacks one while
        another carries one."""
        ws = self.workspace
        return dls_engine.pooled_stokes_einstein_inputs(pooled_line_runs(
            ws.samples[sample_id],
            [stokes_einstein_inputs(lm, ws.samples.get(lm.sample_id)) for lm in runs]))

    def _ddls_pairing(self, sample_id: str):
        """(the sample's DLS runs, the sources each replicate average stands in for, the
        DDLS pairing): `app.fit_requirements.ddls_pairing` over every run's committed
        values (`_composed_values_of`), building nothing, a source a replicate average
        stands in for excepted (`_ddls_stand_ins`). The one pairing `run_ddls`, the runs it
        builds (`ddls_fit_runs`, `ddls_paired_runs`) and the correlogram summary read."""
        sample_lms = self.workspace.sample_measurements(sample_id, 'dls')
        stand_in_for = _ddls_stand_ins(sample_lms)
        superseded = {s for srcs in stand_in_for.values() for s in srcs}
        pairing = ddls_pairing(
            [(lm.item_id, self._composed_values_of(lm)) for lm in sample_lms], superseded)
        return sample_lms, stand_in_for, pairing

    def ddls_paired_runs(self, sample_id: str, exclude_angles=()) -> List[str]:
        """The item ids `run_ddls` builds for this sample with `exclude_angles` left out, in
        workspace order: the VV and VH runs with nothing missing at each angle holding both
        (`_ddls_pairing`), a source a replicate average stands in for excepted; [] when the
        exclusions leave no paired angle. Read from the committed params `run_ddls` builds
        its runs from, so DDLS's identity term (`identity_mixed('ddls', ...)`) reads the set
        its refusal compares."""
        _lms, _stand_ins, pairing = self._ddls_pairing(sample_id)
        return pairing.runs_at(a for a in pairing.paired if not _value_in(a, exclude_angles))

    def ddls_fit_runs(self, sample_id: str, exclude_angles=()) -> List[str]:
        """The item ids DDLS's availability is judged over: the runs of the ticked pairs
        (`ddls_paired_runs` with `exclude_angles`), which are the runs `run_ddls` builds,
        so a run in no ticked pair, one that cannot be built included, never switches the
        fit off. When the ticks leave no paired angle, the runs of every pair, so the
        "a paired angle ticked" row names that cause; when no pair is complete, the runs
        that pair by their tags alone (`DDLSPairing.tagged_runs`), so the rows name the
        inputs they lack."""
        _lms, _stand_ins, pairing = self._ddls_pairing(sample_id)
        return (self.ddls_paired_runs(sample_id, exclude_angles)
                or self.ddls_paired_runs(sample_id) or pairing.tagged_runs())

    def dls_sample_rows(self, sample_id: str, kind: str,
                        fraction: Optional[str] = None):
        """Metadata-only enumeration for the Γ vs q² / D vs c tables — **no fitting**.
        One dict per DLS measurement of the sample, so the tabs
        can populate cheaply on load/commit without silently computing an analysis. The
        Γ/D values themselves are produced only by an explicit Run (see `run_gamma_q2` /
        `run_concentration_extrapolation`, whose results carry per-point values).

        `kind` is 'gamma_q2' (rows sorted by angle) or 'conc_extrap' (sorted by
        concentration). Each dict: item_id, angle_deg, concentration_g_per_mL,
        mw_fraction, reason, missing, ok, auto_tick. `reason` explains eligibility so the
        GUI can gray a row and say *why*:
          'ok'               — buildable (parameters confirmed); tickable.
          'unbuilt'          — parameters not confirmed yet (`Workspace.build` fails).
          'no_concentration' — on the 'conc_extrap' kind, a buildable run with no
                               concentration, which the extrapolation cannot place
                               (`DLS_FIT_REQUIREMENTS['conc_extrap']`).
          'other_fraction'   — a different Mw fraction than the focused one (a single fit
                               must not mix fractions), shown grayed rather than hidden.
        `missing` is what the roster says the row lacks, for its tooltip: the universal
        rows for an unbuilt run (empty when only its loaded arrays refuse to build), the
        concentration for a 'no_concentration' one, () otherwise.
        `ok == (reason == 'ok')`. Non-ok rows sort after the ok rows.

        `auto_tick` is what the tabs' first-focus tick and Select all take: every ok row
        except a replicate average beside its own sources among the ok rows
        (`_averages_beside_their_sources`), so the default input set holds no average
        beside its own sources; two averages that share a run both stay ticked, and the
        pooled fit withholds its ± over them (`_pooled_points_dependent`). The average's
        row stays ok -- enabled and tickable, a user's tick kept on refocus -- because the
        default is a default, not a refusal.
        """
        lms = self.workspace.sample_measurements(sample_id, 'dls')
        rows = []
        for lm in lms:
            p = lm.committed_params
            lm_frac = p.get('mw_fraction')
            # Combination doctrine rule 1 (partition), core/data_models.py:
            # fraction=None is the literal untagged series, never a wildcard.
            missing: Tuple[MissingInput, ...] = ()
            if lm_frac != fraction:
                reason = 'other_fraction'
            else:
                try:
                    self.workspace.build(lm.item_id)
                    reason = 'ok'
                except Exception:  # noqa: BLE001 — unbuilt is the disclosed reason
                    reason = 'unbuilt'
                    missing = _availability(
                        DLS_UNIVERSAL_REQUIREMENTS,
                        _DLSFitState(runs=(self._composed_values_of(lm),))).missing
                if reason == 'ok' and kind == 'conc_extrap':
                    lacks = _DLS_REQ_CONCENTRATION_EACH.judge(_DLSFitState(runs=(p,)))
                    if lacks is not None:
                        reason, missing = 'no_concentration', (lacks,)
            rows.append({
                'item_id': lm.item_id,
                'angle_deg': p.get('angle_deg'),
                'concentration_g_per_mL': p.get('concentration_g_per_mL'),
                'mw_fraction': lm_frac,
                'reason': reason,
                'missing': missing,
                'ok': reason == 'ok',
            })
        ok_ids = {r['item_id'] for r in rows if r['ok']}
        beside = {lm.item_id for lm in _averages_beside_their_sources(
            [lm for lm in lms if lm.item_id in ok_ids])}
        for r in rows:
            r['auto_tick'] = r['ok'] and r['item_id'] not in beside

        def _sort_key(r):
            ok_rank = 0 if r['ok'] else 1
            if kind == 'gamma_q2':
                v = r['angle_deg']
            else:
                v = r['concentration_g_per_mL']
            return (ok_rank, v if v is not None else float('inf'))
        rows.sort(key=_sort_key)
        return rows

    def dls_pending_temperature_siblings(self, sample_id: str) -> int:
        """Count the DLS runs of other samples with the polymer, solvent and wavelength of
        `sample_id` whose sample has **no temperature confirmed**: a sample's identity holds
        its nominal temperature, so a sample with none is a sample of its own (see
        `sample_group_key`) and its runs are invisible from this sample's tabs. The GUI
        surfaces this as a one-line note so the user knows why some siblings are missing,
        and that confirming their temperature brings them here.

        A sibling is counted only where that advice is true: confirming its temperature
        would merge it into this sample, which an identity edit does only onto a full
        identity (`Controller._commit_merges`), so this sample's identity must be full
        (`identity_is_full`), its temperature confirmed with the rest. Two samples two
        loads made of one partial identity count none. A sample at another wavelength is never
        counted: confirming its temperature would not make it this one. Returns 0 if the
        sample is unknown."""
        s = self.workspace.samples.get(sample_id)
        if s is None or not identity_is_full(
                (s.polymer_name, s.solvent_name, s.temperature_K, s.wavelength_nm)):
            return 0
        # Answers "same polymer, solvent and wavelength?" through THE identity predicate,
        # the temperature left out of both sides, so no second normalization of a name or
        # a wavelength can disagree with the joins'.
        want = sample_group_key(s.polymer_name, s.solvent_name, None, s.wavelength_nm)
        n = 0
        for sid, other in self.workspace.samples.items():
            if (sid == sample_id or other.temperature_K is not None
                    or sample_group_key(other.polymer_name, other.solvent_name, None,
                                        other.wavelength_nm) != want):
                continue
            n += len(other.dls_item_ids)
        return n

    def _dls_run_points(self, sample_id: str, fraction: Optional[str],
                        region: Optional[RegionState] = None):
        """The per-point table of `_dls_run_points_with_fits`, without the fits."""
        return self._dls_run_points_with_fits(sample_id, fraction, region=region)[0]

    def _dls_run_points_with_fits(self, sample_id: str, fraction: Optional[str],
                                  region: Optional[RegionState] = None):
        """Per-measurement cumulant points for one fraction of a sample, computed at
        **Run** time (not on focus). One cumulant fit per buildable measurement at the
        Settings order, on each measurement's own region inputs when a checked run passes
        `region` -- the same fit the line uses, input for input -- yielding Γ, q², D_app,
        and a `quality` tag the GUI shows so the user can vet/untick a bad point in
        place. Failure-tolerant: a fit that raises is tagged 'fit_failed' and its reason
        rides the point (`fit_error`), so a checked run can say why it left it out.

        `quality`: 'ok' | 'fit_failed' (Γ non-finite) | 'nonpositive_gamma' (Γ ≤ 0) |
        'nonpositive_q' (q ≤ 0) | 'high_pdi' (PDI > the cumulant validity limit — fit ran
        but is unreliable) | 'flagged' (the fit converged and its `rh_reliable` is down for
        a cause the other tags do not name: an undecayed window, the size range) |
        'unbuilt' (its committed parameters build no measurement, so nothing was fitted;
        the build's failure rides `fit_error` and `refusal`, for a Run that asked for it
        to name it). At order 1 the fit reports no PDI, so no point is judged on
        one: it is tagged on its other criteria alone. `notes` holds the point fit's
        precondition notes, () when it raised; `refusal` the notes a refusal named its
        cause by (`RefusedInputs`), () otherwise.
        Returns (points, fits): the list of dicts aligned with the fraction's
        measurements, and {item_id: (the `fit_point` arguments, the `PointFit`)} for each
        run whose fit returned -- what a pooled engine is handed in place of fitting the
        run again when its own arguments for it are the same (`_shared_point_fits`).
        Returned, never stored: the candidate builder calls this while a fit may be in
        flight on the worker.

        `d_app` comes from `d_from_gamma`, the same helper the engines use, and NOT from
        an inline `gamma / q2`. This table is where the user decides whether to trust a
        point, so it must agree with the fit it belongs to: the engine drops a
        non-positive-Γ measurement from the D-vs-c extrapolation, and tagging such a point
        `'ok'` here would show it as a healthy ticked row carrying a NEGATIVE D — the
        vetting surface contradicting the fit. `'nonpositive_gamma'` is its own tag rather
        than folded into `'fit_failed'`
        because the fit did converge; what it returned is unphysical, so the row shows the
        negative D under that tag, which says the line leaves the point out.

        This does NOT make the engine's own drop redundant: the engine still has to
        handle a point it is handed, whoever calls it. Both layers, deliberately: this one
        so the user SEES the bad point before running, that one so the answer is right
        whoever calls it."""
        points = []
        fits: Dict[str, tuple] = {}
        for lm in self.workspace.sample_measurements(sample_id, 'dls'):
            p = lm.committed_params
            # Combination doctrine rule 1 (partition), core/data_models.py:
            # fraction=None is the literal untagged series, never a wildcard.
            if p.get('mw_fraction') != fraction:
                continue
            try:
                m = self.workspace.build(lm.item_id)
            except Exception as exc:  # noqa: BLE001 — a point with no fit, its cause kept
                quality = 'unbuilt'
                points.append({
                    'item_id': lm.item_id, 'angle_deg': p.get('angle_deg'),
                    'concentration_g_per_mL': p.get('concentration_g_per_mL'),
                    'gamma_s_inv': float('nan'), 'q2_m2': float('nan'),
                    'd_app_m2_s': float('nan'), 'quality': quality,
                    'fit_error': str(exc), 'notes': (),
                    'refusal': _refusal_causes(exc)})
                continue
            fit_error = ''
            point_notes: Tuple[Note, ...] = ()
            refusal: Tuple[Note, ...] = ()
            try:
                region_kw = self.analysis_region_kwargs(lm.item_id, 'cumulant', region)
                seeds = self._seed_cumulant_kwargs(dict(region_kw))
                # The engine's per-point fit, on the seed home's values under its names
                # and the run's own region inputs: the fit the pooled line runs on it.
                args = dict(gamma_source='cumulant', tau_min_s=None, tau_max_s=None,
                            **self._pooled_cumulant_kwargs(seeds), fit_kw=region_kw)
                fit = dls_engine.fit_point(m, **args)
                gamma, pdi = float(fit.gamma), float(fit.pdi)
                point_notes = fit.preconditions
                flagged = bool(fit.success) and not fit.rh_reliable
                fits[lm.item_id] = (args, fit)
            except Exception as exc:  # noqa: BLE001 — NaN gamma is the disclosed failure
                gamma, pdi = float('nan'), float('nan')
                fit_error = str(exc)
                refusal = _refusal_causes(exc)
                flagged = False
            try:
                q = float(phys.scattering_vector_q_m(
                    m.angle_deg, m.wavelength_nm, m.solvent_refractive_index))
            except Exception:  # noqa: BLE001 — NaN q is the disclosed failure
                q = float('nan')
            if not math.isfinite(gamma):
                quality = 'fit_failed'
            elif gamma <= 0.0:
                quality = 'nonpositive_gamma'
            elif not (math.isfinite(q) and q > 0.0):
                quality = 'nonpositive_q'
            elif not _dls_pdi_check(pdi)[0]:
                # The engine's own polydispersity rule, PDI above the limit -- never the PDI
                # cell's wider `pdi_valid`, which also rejects an order-1 fit's missing PDI
                # and the ~ -1e-15 a clean exponential returns; neither is a PDI past it.
                quality = 'high_pdi'
            elif flagged:
                # Converged, its Rh flagged for a cause no tag above names: the table says
                # so and the line still takes the point, its verdict on the line's own.
                quality = 'flagged'
            else:
                quality = 'ok'
            q2 = q * q if math.isfinite(q) else float('nan')
            # One computation, shared with the engines -- `d_from_gamma` gives Gamma / q^2
            # with Gamma's sign, so a `nonpositive_gamma` row shows the negative D its rate
            # gives (the line leaves it out by its own predicate), and NaN for a q outside
            # the representable range or a quotient that over/underflows: the table and
            # the fit read one D, so no gap between what is shown and what is fitted.
            d_app = (dls_engine.d_from_gamma(gamma, q)
                     if quality in FIT_ELIGIBLE_QUALITIES else float('nan'))
            points.append({
                'item_id': lm.item_id,
                'angle_deg': p.get('angle_deg'),
                'concentration_g_per_mL': p.get('concentration_g_per_mL'),
                'gamma_s_inv': gamma if math.isfinite(gamma) else float('nan'),
                'q2_m2': q2,
                'd_app_m2_s': d_app,
                'quality': quality,
                'fit_error': fit_error,
                # The point's own cumulant preconditions, for the row that shows it: the
                # table names a point's cause by code, never by a sentence of its own.
                'notes': point_notes,
                # The notes a refused fit named its cause by, for the record of a run a
                # checked region leaves out; the table does not show them.
                'refusal': refusal,
            })
        return points, fits

    @staticmethod
    def _shared_point_fits(fits, item_ids, kw) -> Optional[list]:
        """The table's `PointFit`s for `item_ids` (`_dls_run_points_with_fits`), to hand a
        pooled engine called with `kw` as its `point_fits`, when each is the fit that
        engine would run: the table's `fit_point` arguments for the run equal the ones
        the engine passes for it -- the source, the shared window, the five cumulant
        inputs and the run's own inputs. None when any run's differ (a caller's
        `gamma_source`, window or cumulant input, a `fit_kwargs` the table did not read)
        or a run has no table fit; the engine then fits from its own inputs. Each surface
        shows the same value either way; only the number of fits moves."""
        per_run = kw.get('fit_kwargs')
        per_run = [None] * len(item_ids) if per_run is None else list(per_run)
        if len(per_run) != len(item_ids):
            return None
        shared = []
        for iid, own in zip(item_ids, per_run, strict=True):
            table = fits.get(iid)
            # Absent from `kw`, a pooled engine's source is its default, 'cumulant'.
            line = dict(gamma_source=kw.get('gamma_source', 'cumulant'),
                        tau_min_s=kw.get('tau_min_s'), tau_max_s=kw.get('tau_max_s'),
                        skip_initial_channels=kw.get('skip_initial_channels'),
                        cumulant_method=kw.get('cumulant_method'),
                        cumulant_fit_cutoff=kw.get('cumulant_fit_cutoff'),
                        cumulant_weighting=kw.get('cumulant_weighting'),
                        cumulant_order=kw.get('cumulant_order'),
                        fit_kw=dict(own or {}))
            if table is None or table[0] != line:
                return None
            shared.append(table[1])
        return shared

    @staticmethod
    def _too_few_usable_message(points, include_ids, kind):
        """A clear error when the fit is left with < 2 usable points *because* ticked
        measurements were dropped for a fit-quality reason (failed cumulant / q ≤ 0) or
        could not be built — the run-enable gate counts buildable rows, but the run drops
        unfittable ones, so without this the engine would raise a bare "needs at least two"
        that looks wrong to a user who ticked enough. Returns None when nothing was
        dropped, so the engine's own message applies (genuinely too few ticked)."""
        considered = [pt for pt in points
                      if include_ids is None or pt['item_id'] in include_ids]
        dropped = [pt for pt in considered
                   if pt['quality'] not in FIT_ELIGIBLE_QUALITIES]
        if not dropped:
            return None
        word = 'angles' if kind == 'gamma_q2' else 'concentrations'
        # The wording below ENUMERATES the tags that are not in FIT_ELIGIBLE_QUALITIES
        # ('unbuilt', and 'fit_failed' / 'nonpositive_q'). If a tag is ever moved out of
        # that tuple, this sentence starts naming a cause that did not occur — the defect
        # class this whole change exists to remove. Reword here in the same edit.
        n_unbuilt = sum(1 for pt in dropped if pt['quality'] == 'unbuilt')
        n_failed = len(dropped) - n_unbuilt
        causes = ([f'{n_failed} failed their cumulant fit or had a non-physical '
                   f'scattering vector'] if n_failed else []) + (
            [f'{n_unbuilt} could not be built from their committed parameters']
            if n_unbuilt else [])
        return (f'Only {len(considered) - len(dropped)} of the ticked runs '
                f'could be fit — {" and ".join(causes)}, leaving fewer than two usable '
                f'{word}. Untick or fix the flagged rows (hover them for the reason).')

    @staticmethod
    def _mixed_polarization_message(meas):
        """A clear refusal when one fit would pool more than one analyzer geometry.

        Combination doctrine rule 1's backstop (core/data_models.py), and the refusal
        is KEPT because a pooled VV/VH line is a category error -- the number would
        estimate nothing -- and the user's real decision
        surface is the tick boxes (untick one geometry, or run DDLS; the message names
        both). An ask-and-proceed dialog was considered and rejected: its "proceed"
        branch computes a number with no use case, and consent cannot make a
        meaningless number meaningful.

        `mw_fraction` and `analyzer_geometry` are deliberately NOT in the sample key, so
        one sample legitimately holds a DPLS set's VV and VH runs — and the angular /
        concentration fits filter on fraction but never on geometry, so both entered one
        line. Gamma_VH = Gamma_VV + 6 D_r is a PHYSICAL difference (invariant 7:
        polarized and depolarized are never conflated), so the pooled line has the wrong
        slope and a spurious intercept, and its Rh is exported as an ordinary apparent
        one. Refusing beats filtering to a chosen geometry: the choice would be the
        program's rather than the user's, and their other runs would vanish unremarked.

        The predicate compares POLARIZATION STATE, not the label (`_polarization_state`,
        the one shared mapping). Only VV and VH select a polarization; 'VU' means no
        analyzer in the beam and an absent tag means the user has not said, and on an
        instrument with no analyzer those are the same physical run -- so counting raw
        labels refused a half-tagged VU sample, costing it both multi-angle analyses
        with a Gamma_VH message that was untrue of it. Mapping every non-VV/VH label to
        one value keeps every real refusal ({VV, VH}, and {VV, ...} where the other
        run's polarization is simply unproven). Returns None when there is nothing to
        refuse, like `_too_few_usable_message` above.
        """
        geoms = {_polarization_state(m.analyzer_geometry) for m in meas}
        if len(geoms) < 2:
            return None
        named = _named_polarization_states(geoms)
        return (f'The ticked runs mix polarizations ({named}), which are never pooled '
                f'into one fit: Γ_VH = Γ_VV + 6·D_r is a physical difference, not '
                f'scatter, so one line through both fits neither. Tick a single '
                f'geometry, or use the DDLS analysis to get D_r from the VV/VH pair.')

    @staticmethod
    def _runs_polarization(lms) -> Optional[str]:
        """The polarization state every run of `lms` is tagged with, 'VV' or 'VH' (the
        shared `polarization_state` of each run's committed analyzer geometry), else None:
        an untagged or VU run among them, a mix, or no runs. THE one reading of the state
        of a pooled line's or a replicate average's runs: a line or an average of VH runs
        writes no Summary row, offers no candidate and stores no Rh (`run_gamma_q2`,
        `run_concentration_extrapolation`, `_stored_run_rh_candidate`,
        `average_dls_results`), and its tab labels it (`dls_run_polarization`)."""
        states = {_polarization_state(lm.committed_params.get('analyzer_geometry'))
                  for lm in lms}
        return next(iter(states)) if len(states) == 1 else None

    def dls_measurement_polarization(self, item_id: str) -> Optional[str]:
        """The polarization state of one DLS measurement ('VV' | 'VH', else None), read
        off its committed analyzer geometry as a pooled line's runs are
        (`_runs_polarization`): a run fitted on its own whose state is 'VH' gives no sample
        Rh (the Rh builder's and the promotions' VH rule), so its tabs, its Summary row
        and its exports label its sizes as depolarized. None for an id not loaded."""
        lm = self.workspace.measurements.get(item_id)
        return self._runs_polarization([lm]) if lm is not None else None

    def dls_run_polarization(self, kind: str, sample_id: str,
                             fraction: Optional[str] = None) -> Optional[str]:
        """The polarization state of the user's stored `kind` run ('gamma_q2' |
        'conc_extrap') of (sample, fraction), read off the committed parameters of the
        runs it fitted (`_runs_polarization`): 'VH' for a line through depolarized rates,
        which its tab and its export label as one. The runs are the stamp's, or, where a
        clear dropped the stamp and kept the run drawn (the estimator clear), the run's
        saved inputs' (`DlsRunInputs.fitted`); None when neither is held. Any other kind
        raises ValueError."""
        if kind not in POOLED_LINE_KINDS:
            raise ValueError(f"kind must be one of {POOLED_LINE_KINDS}, got {kind!r}.")
        lms = self._stored_run_measurements(kind, sample_id, fraction)
        ran = self.dls_run_inputs.get((kind, sample_id, fraction))
        if not lms and ran is not None:
            lms = [self.workspace.measurements[i] for i in ran.fitted
                   if i in self.workspace.measurements]
        return self._runs_polarization(lms)

    def _withdraw_depolarized_run_rh(self, kind: str, sample_id: str,
                                     fraction: Optional[str]) -> None:
        """What a `kind` Run through VH-tagged runs leaves of the stored run it replaced:
        no Summary Table-2 row (the one an earlier Run of this key wrote goes), and no
        'computed' sample Rh keyed to the stored run, which is withdrawn as a cleared value
        (`_clear_program_value`). A pick stays, as the replicate average's clear spares
        one (`_clear_replicate_rh`), and so does a value of any other source."""
        self.workspace.remove_sample_rh_row(sample_id, kind, f'{fraction}')
        self._withdraw_stored_run_rh(kind, sample_id, fraction)

    def _withdraw_stored_run_rh(self, kind: str, sample_id: str,
                                fraction: Optional[str]) -> None:
        """Withdraw a 'computed' sample Rh keyed to the stored `kind` run of (sample,
        fraction) in either line's key (`_POOLED_RUN_KEYS`), as a cleared value
        (`_clear_program_value`): the stored run is one slot whichever line it was run in,
        so a Run that leaves no usable Rh there leaves none of the run it replaced. A pick
        stays, and so does a value of any other source."""
        r = self.workspace.samples[sample_id].fraction_results.get(fraction)
        if (r is not None and r.rh_nm is not None and r.rh_source == 'computed'
                and _is_stored_run_key(kind, r.rh_kind, r.rh_source_id)):
            self._clear_program_value(sample_id, fraction, 'rh')

    def _pooled_run_inputs(self, sample_id: str, fraction: Optional[str], include_ids,
                           region: Optional[RegionState], kind: str, kw: dict):
        """The shared front half of `run_gamma_q2` / `run_concentration_extrapolation`:
        the per-point table, the fitted measurements, their per-measurement region
        inputs and the seeded engine kwargs -- ONE computation, so the table the user
        vets and the line it belongs to are one fit, input for input (at the Settings
        order, and on the region's inputs when the box is checked).

        Returns (points, fitted LoadedMeasurements, built measurements, engine kwargs,
        notes). A ticked run a CHECKED region leaves unfittable -- the window holds too
        few of its channels, say -- is left out of the line and named in a note, as the
        Correlogram tab records such a run rather than failing the whole set; so is a run
        asked for (ticked, or every run under `include_ids=None`) whose committed
        parameters build no measurement, as the Mode Map names one. A replicate
        average fitted beside its own sources is named in a note too
        (`_averages_beside_their_sources`); the fit runs. Each fitted run's table fit is
        handed to the engine (`point_fits`) when the engine would run the same fit on it
        (`_shared_point_fits`), so a run is fitted once."""
        points, fits = self._dls_run_points_with_fits(sample_id, fraction, region)
        usable = {pt['item_id'] for pt in points
                  if pt['quality'] in FIT_ELIGIBLE_QUALITIES}
        # Combination doctrine rule 1 (partition), core/data_models.py: fraction=None
        # is the literal untagged series, never a wildcard, so a mixed-fraction fit
        # is unconstructible here (the refusal lives in the structure, not a dialog).
        fitted = [lm for lm in self.workspace.sample_measurements(sample_id, 'dls')
                  if lm.committed_params.get('mw_fraction') == fraction
                  and (include_ids is None or lm.item_id in include_ids)
                  and lm.item_id in usable]
        # Each run handed with the line's one viscosity (`pooled_line_runs`), its own
        # temperature kept, the viscosity read at an entered run's temperature: a run the
        # line drops for its rate is handed, so the engine names the drop, and never sets
        # the temperature the line's viscosity is read at.
        entered = _entered_run_ids(points, kind)
        meas = pooled_line_runs(self.workspace.samples[sample_id],
                                [self.workspace.build(lm.item_id) for lm in fitted],
                                entered=[lm.item_id in entered for lm in fitted])
        if len(meas) < 2:
            msg = self._too_few_usable_message(points, include_ids, kind)
            if msg:
                raise ValueError(msg)
        msg = self._mixed_polarization_message(meas)
        if msg:
            raise ValueError(msg)
        seeds = self._seed_cumulant_kwargs({})
        for name, value in self._pooled_cumulant_kwargs(seeds).items():
            kw.setdefault(name, value)
        kw.setdefault('estimator', self.settings.se_estimator)
        notes: List[Note] = []
        by_id = {lm.item_id: lm for lm in self.workspace.sample_measurements(sample_id, 'dls')}
        # A run asked for that cannot be built is named; one not asked for never is.
        notes.extend(_left_out_note(measurement_name(by_id[pt['item_id']]), pt['refusal'])
                     for pt in points
                     if pt['quality'] == 'unbuilt' and pt['item_id'] in by_id
                     and (include_ids is None or pt['item_id'] in include_ids))
        # An average ticked beside its own sources is the user's choice and the fit runs;
        # the result says what it pooled, over the runs it actually fits.
        values = (('d_m2_s', 'rh_nm', *dls_engine.FREE_LINE_VALUES) if kind == 'gamma_q2'
                  else ('d0_m2_s', 'rh0_nm', 'kd_mL_per_g'))
        notes.extend(_average_overlap_notes(
            _averages_beside_their_sources(fitted), {lm.item_id: lm for lm in fitted},
            values))
        # Two averages built from a common run, named with the runs they share.
        notes.extend(_shared_run_notes(fitted, values, self.current_run_name))
        if region is not None:
            inputs = self._region_inputs(fitted, 'cumulant', region)
            kw['fit_kwargs'] = [inputs[lm.item_id] for lm in fitted]
            for pt in points:
                if ((include_ids is None or pt['item_id'] in include_ids)
                        and pt['quality'] == 'fit_failed' and pt.get('fit_error')
                        and pt['item_id'] in by_id):
                    notes.append(_left_out_note(measurement_name(by_id[pt['item_id']]),
                                                pt.get('refusal', ())))
            # Counted over the runs whose rate the line keeps (`_entered_run_ids`): a run
            # fitted to a rate at or below zero gives the line nothing.
            notes.extend(self.region_notes(
                region, [inputs[lm.item_id] for lm in fitted if lm.item_id in entered]))
        shared = self._shared_point_fits(fits, [lm.item_id for lm in fitted], kw)
        if shared is not None:
            kw.pop('fit_kwargs', None)
            kw['point_fits'] = shared
        return points, fitted, meas, kw, notes

    @staticmethod
    def _with_notes(res, notes: List[str]):
        """`res` with `notes` appended to its own, in order."""
        if notes:
            res.notes = tuple(res.notes) + tuple(n for n in notes if n)
        return res

    def run_gamma_q2(self, sample_id: str, fraction: Optional[str] = None,
                     include_ids=None, region: Optional[RegionState] = None,
                     line: Optional[str] = None, **kw):
        """Gamma vs q^2 across the DLS angles of a sample (optionally one fraction).

        `include_ids` (a set of measurement item_ids) restricts the fit to the ticked
        measurements, so the user can choose a subset / drop outliers and recompute.
        `None` = every eligible measurement.

        `region` is the DLS analysis region when the tab's "use the Correlogram tab's
        delay window and baseline" box is ticked, None when it is not: each point is then
        fitted on that measurement's own reading of it (`analysis_region_kwargs`), and the
        result's notes and Summary row say so.

        `line` is the line of rates D is read from (`core.data_models.RATE_LINES`),
        the tab's switch; None is the Settings seed (`SettingsState.dls_rate_line`). The
        result, the saved inputs (`DlsRunInputs.line`) and the Summary row record it, the
        row's From text naming a free intercept (`rate_line_clause`), and a free-intercept
        Run's Rh is keyed apart from a forced one's (`pooled_rh_key`), so a Run in one
        position is another source than a pick made in the other.

        A line through depolarized rates, every fitted run VH-tagged (`_runs_polarization`),
        is fitted, stored and returned as any line is, and writes no Summary row, offers no
        Rh candidate and stores no Rh on the sample, the row and a 'computed' Rh an earlier
        Run of this key wrote going with it (`_withdraw_depolarized_run_rh`): the rule the
        Mode Map's VH families follow (`run_mode_family_fits`). `dls_run_polarization`
        says so to its tab.

        The result also carries `all_points` — every eligible measurement's per-point
        Γ/q²/D_app + quality, so the tab can fill its table and gray
        the excluded points from the run itself rather than a separate on-focus fit. Only
        fit-usable ticked points (quality 'ok'/'high_pdi', finite) enter the line fit."""
        key = ('gamma_q2', sample_id, fraction)
        # The front half's refusals (a one-run tick set, a mixed polarization) withdraw
        # too: the context wraps the whole run (`_withdraw_on_refusal`).
        with self._withdraw_on_refusal(key, table2=(sample_id, 'gamma_q2', fraction)):
            # The stored run is one slot in either line, so it runs again here, stored,
            # unusable or refused, whichever line a loaded value's key names.
            self._end_reload_doubt(sample_id, fraction, lambda kind, own: _is_stored_run_key(
                'gamma_q2', kind, own))
            caller_kw = bool(kw)
            line = self.settings.dls_rate_line if line is None else line
            points, fitted, meas, kw, notes = self._pooled_run_inputs(
                sample_id, fraction, include_ids, region, 'gamma_q2', kw)
            res = self._with_notes(dls_engine.analyze_gamma_q2(meas, line=line, **kw), notes)
            if _pooled_points_dependent(fitted):
                _withhold_regression_ses(res, _REGRESSION_SE_FIELDS[type(res)], fitted)
            res.all_points = points
            # STAMP-BEFORE-PUBLISH, as run_form_factor: the Cross-Sample candidate builder
            # reads the result only while its stamp matches, so the stamp must be visible
            # before the result is (worker thread writes, main thread reads; `put`'s order).
            fitted_ids = tuple(lm.item_id for lm in fitted)
            stamp = self._dls_run_stamp(fitted_ids, 'gamma_q2')
            self._store.put(key, res, stamps={'dls_run_sig': stamp})
            # Then the inputs it read (`dls_run_inputs`): a reader that finds them finds
            # this run stored and fresh, so never re-derives from them; one before finds
            # the previous run or its inputs. Engine arguments of the caller's own are not
            # among them, so such a Run keeps none rather than inputs that cannot redo it.
            if caller_kw:
                self.dls_run_inputs.pop(key, None)
            else:
                self.dls_run_inputs[key] = DlsRunInputs(
                    ticked=None if include_ids is None else frozenset(include_ids),
                    region=region, fitted=fitted_ids,
                    stamp_digest=DlsRunInputs.digest(stamp), line=res.line)
            if self._runs_polarization(fitted) == 'VH':
                # Depolarized rates give no Rh to the sample (the docstring); the candidate
                # builder lists none either (`_stored_run_rh_candidate`).
                self._withdraw_depolarized_run_rh('gamma_q2', sample_id, fraction)
                return res
            # Gamma -> q->0 is APPARENT (q-extrapolated only; single c folded out). The
            # angle count is the engine's FITTED count, not the ticked one: the engine drops
            # an unusable decay rate and says so, and the label must not count it
            # (`GammaQ2Result.n_angles_fitted`, the count's one home).
            n_fitted = res.n_angles_fitted
            rh_basis, rh_n = basis_pair(res, 'rh_se')
            self.workspace.upsert_sample_rh_row(SampleRhRow(
                sample_id=sample_id, source_kind='gamma_q2', source_set=f'{fraction}',
                rh_nm=getattr(res, 'rh_nm', None), rh_se=getattr(res, 'rh_se', None),
                is_apparent=True, rh_type_label='apparent',
                from_label=(f'Γ vs q² ({n_fitted} angles{rate_line_clause(res.line)}'
                            f'{", " + REGION_LABEL if region is not None else ""})'),
                # ^ the FITTED angles: a dropped one rides as NaN
                fraction=fraction,
                # The estimator only beside a real ±, as a candidate carries it.
                se_estimator=(getattr(res, 'se_estimator', None)
                              if getattr(res, 'rh_se', None) is not None else None),
                rh_se_basis=rh_basis, rh_se_n=rh_n,
                notes=_rh_row_notes(res), line=res.line,
                # What its points' fits used, read off the result's own echoes.
                fit_inputs=_pooled_fit_inputs(res)))
            # The sample's Rh: the candidate the builder lists for this run, at the tier
            # rule's Run arm (`_write_run_value`) under the run's own key, so a pick of
            # this stored run is refreshed and a pick of a re-derived line, one
            # concentration's, is another source. An unusable Rh, non-finite or outside
            # the size range, refreshes a pick of this run alone, a NaN as the no-value
            # bundle (`_pooled_run_rh_candidate`).
            cand = self._stored_run_rh_candidate('gamma_q2', sample_id, fraction,
                                                 no_value=True)
            if cand is not None:
                usable = _rh_value_promotable(cand.value)
                self._write_run_value(
                    sample_id, fraction, 'rh', (cand.kind, cand.source_id),
                    lambda _r, tier: self.set_sample_rh(sample_id, cand, fraction,
                                                       explicit=tier == 'picked'),
                    usable=usable)
                if not usable:
                    # The other line's 'computed' Rh too: one stored-run slot, two keys.
                    self._withdraw_stored_run_rh('gamma_q2', sample_id, fraction)
            return res

    def run_concentration_extrapolation(self, sample_id: str,
                                        fraction: Optional[str] = None,
                                        include_ids=None,
                                        region: Optional[RegionState] = None, **kw):
        """D vs c -> c->0 across the DLS concentrations of a sample (apparent D per
        measurement is angle-independent, so a multi-angle set still extrapolates).

        `include_ids` (a set of measurement item_ids) restricts the fit to the ticked
        measurements, so the user can choose a subset / drop outliers and recompute.
        `None` = every eligible measurement. `region` as in `run_gamma_q2`.

        As with `run_gamma_q2`, the result carries `all_points` (every eligible
        measurement's per-point D_app + quality); only fit-usable
        ticked points enter the extrapolation. A line through depolarized rates writes
        no Summary row, offers no candidate and stores no Rh, as `run_gamma_q2`'s."""
        key = ('conc_extrap', sample_id, fraction)
        # The whole run withdraws on a refusal, the front half's included -- see
        # run_gamma_q2.
        with self._withdraw_on_refusal(key, table2=(sample_id, 'conc_extrap', fraction)):
            # The stored run runs again here, as in run_gamma_q2.
            self._end_reload_doubt(sample_id, fraction, lambda kind, own: _is_stored_run_key(
                'conc_extrap', kind, own))
            # The same front half as run_gamma_q2 -- same partition rule, same refusal of a
            # mixed-polarization set, same seeds -- so the two cannot drift apart.
            caller_kw = bool(kw)
            points, fitted, meas, kw, notes = self._pooled_run_inputs(
                sample_id, fraction, include_ids, region, 'conc_extrap', kw)
            res = self._with_notes(
                dls_engine.extrapolate_diffusion_vs_concentration(meas, **kw), notes)
            if _pooled_points_dependent(fitted):
                _withhold_regression_ses(res, _REGRESSION_SE_FIELDS[type(res)], fitted)
            res.all_points = points
            # STAMP-BEFORE-PUBLISH, then the inputs it read -- see run_gamma_q2.
            fitted_ids = tuple(lm.item_id for lm in fitted)
            stamp = self._dls_run_stamp(fitted_ids, 'conc_extrap')
            self._store.put(key, res, stamps={'dls_run_sig': stamp})
            if caller_kw:
                self.dls_run_inputs.pop(key, None)
            else:
                self.dls_run_inputs[key] = DlsRunInputs(
                    ticked=None if include_ids is None else frozenset(include_ids),
                    region=region, fitted=fitted_ids,
                    stamp_digest=DlsRunInputs.digest(stamp))
            if self._runs_polarization(fitted) == 'VH':
                # Depolarized rates give no Rh to the sample, as in `run_gamma_q2`.
                self._withdraw_depolarized_run_rh('conc_extrap', sample_id, fraction)
                return res
            # D vs c -> c->0 is APPARENT: each D is one angle's, never q-extrapolated
            # (invariant 7); the row reads it off the result, one source for both fields.
            rh_basis, rh_n = basis_pair(res, 'rh0_se')
            self.workspace.upsert_sample_rh_row(SampleRhRow(
                sample_id=sample_id, source_kind='conc_extrap', source_set=f'{fraction}',
                rh_nm=getattr(res, 'rh0_nm', None), rh_se=getattr(res, 'rh0_se', None),
                is_apparent=res.is_apparent,
                rh_type_label='apparent' if res.is_apparent else 'thermodynamic',
                # `res.n_concentrations`, not `len(meas)`: the field now counts
                # concentrations FITTED, so a supplied-count here would label the same run
                # 5 in Cross-Sample and 4 in the DLS tab after a drop.
                from_label=(f'D vs c ({res.n_concentrations} concentrations'
                            f'{", " + REGION_LABEL if region is not None else ""})'),
                fraction=fraction,
                se_estimator=(getattr(res, 'se_estimator', None)
                              if getattr(res, 'rh0_se', None) is not None else None),
                rh_se_basis=rh_basis, rh_se_n=rh_n,
                notes=_rh_row_notes(res, 'rh0_nm', 'rh0_se'),
                fit_inputs=_pooled_fit_inputs(res)))
            # The sample's Rh, under the run's own key as run_gamma_q2 writes its own: a
            # pick of a re-derived line, one angle's, is another source.
            cand = self._stored_run_rh_candidate('conc_extrap', sample_id, fraction,
                                                 no_value=True)
            if cand is not None:
                self._write_run_value(
                    sample_id, fraction, 'rh', (cand.kind, cand.source_id),
                    lambda _r, tier: self.set_sample_rh(sample_id, cand, fraction,
                                                       explicit=tier == 'picked'),
                    usable=_rh_value_promotable(cand.value))
            return res

    # ---- DLS Summary snapshot writers (durable display scalars) ----
    def _snapshot_parametric(self, item_id: str, method: str, res) -> None:
        """Write one MeasurementResultRow for a parametric fit (Summary Table 1).
        Per-measurement DLS is always apparent (single q, single c).

        The branches below dispatch on the method string, one per parametric arm, and each
        knows which attribute holds the headline size and which object's notes are its
        verdict. A fifth parametric method should not add a fifth branch: give
        `analysis/dls/__init__.py` a `headline_sizes(res)` that returns each headline size
        with the object whose notes are its verdict, and drive this function from it. The
        rows this writes are the check: the four arms' Summary rows on the ALV files in
        `test-data/Synthetic/Clean/` and on the multi-angle latex replicates in
        `test-data/Real/ALV/Latex NPs (multi-angle)/` are equal before and after."""
        self.workspace.replace_dls_rows_for(item_id, method)
        row = MeasurementResultRow(item_id=item_id, method=method, is_apparent=True)
        # The reliability flag travels WITH the number into the durable row, so it reaches
        # the Summary table and the export instead of stopping at the DLS panel: the
        # precondition notes behind a flagged value (`_row_flag_notes`) ride the row's
        # `notes`, from which its flag is derived. NOT on `row.label`, which is short
        # provenance feeding the export's `From` column. EVERY arm, not just the cumulant,
        # and not gated on a finite Rh: a flagged no-decay correlogram returns a NaN Rh
        # WITH the note explaining it, which the Summary row must show too.
        if method == 'cumulant':
            row.rh_nm, row.pdi = res.rh_nm, res.pdi
            flag_notes = _row_flag_notes(res)
        elif method == 'single':
            row.rh_nm = res.mode.rh_nm
            flag_notes = _row_flag_notes(res.mode)
        elif method == 'double':
            # Two numbers, one row: each mode's notes say which mode they are about, and a
            # cause both modes share is stated once for both -- the same convention the DLS
            # status line uses, so a reader meets one wording on both surfaces.
            row.rh_fast_nm, row.rh_slow_nm = res.mode1.rh_nm, res.mode2.rh_nm
            fast = _row_flag_notes(res.mode1, ('mode1',))
            slow = _row_flag_notes(res.mode2, ('mode2',))
            both = [n for n in fast if any(n.code == m.code and n.values == m.values
                                            for m in slow)]
            flag_notes = (
                *(_with_where(replace(n, about=('mode1', 'mode2')), 'both modes')
                  for n in both),
                *(_with_where(n, 'fast mode') for n in fast if n not in both),
                *(_with_where(n, 'slow mode') for n in slow
                  if not any(n.code == b.code and n.values == b.values for b in both)))
        elif method == 'kww':
            # KWW's verdict is result-level by design: one decay, two ways of reporting it.
            row.rh_nm = res.rh_from_tau_c_nm
            flag_notes = _row_flag_notes(res)
        else:
            flag_notes = ()
        # The fit's remaining quantities and its passive notes, driven from the one detail
        # spec so the saved row and the Summary columns cannot disagree about what a method
        # reports. Both are what makes a RELOADED session a full record of the fit rather
        # than the headline the tab's glance tables show.
        row.fit_details = _collect_fit_details(method, res)
        # A fit of one correlogram forms no ± (invariant 8): beside a finite Rh the row says
        # so, about its `rh_se`, the row's one ± field, which a double-exponential row's two
        # radii share (`MeasurementResultRow.headline_rh_nm`).
        row.notes = _row_notes(flag_notes, res) + no_pm_notes(
            ('rh_se', row.headline_rh_nm, row.rh_se, 'one_correlogram'))
        row.fit_inputs = _fit_inputs(res)
        self.workspace.upsert_dls_result_row(row)

    def _snapshot_distribution(self, item_id: str, method: str, res) -> None:
        """Write one MeasurementResultRow per resolved peak (Summary Table 1)."""
        self.workspace.replace_dls_rows_for(item_id, method)
        dist = getattr(res, 'distribution', res)     # CONTIN wraps its DistributionResult
        # A seed-shaped (unconverged) result writes no rows: find_distribution_peaks
        # itself refuses it (the one home for that rule), so `peaks` comes back empty.
        try:
            peaks = dls_engine.find_distribution_peaks(dist)
        except Exception:  # noqa: BLE001 — unresolvable fit writes no rows
            peaks = []
        # The CONTIN sweep-edge flags travel on the rows exactly as the parametric rows
        # above carry theirs -- the Summary table and its rh_note export must not show a
        # flagged peak as clean -- and so does the PASSIVE tier beside them: all three
        # distribution fitters emit the dead-channel note, and without it the Summary
        # showed a cumulant cell marked and the CONTIN cell beside it silent about the same
        # correlogram. Those notes are fit-level, so they land on the method's headline;
        # each peak's own size verdict (`DistributionPeak.notes`) rides its own row beside
        # them, so a flagged peak's Summary row is flagged and its neighbour's is not.
        fit_flags = find_notes(res, kind='precondition')
        # A peak's Rh is its POSITION, the lobe's geometric mean (`DistributionPeak.
        # mean_rh_nm`), never the node with the most weight; the label says which, so a row
        # written before this change (the node, 'NNLS peak 1') reads as what it is on reload.
        inputs = _fit_inputs(dist)
        for j, pk in enumerate(peaks):
            rh = float(pk.mean_rh_nm)
            # An inversion of one correlogram is a fit of one correlogram: no ±, as above.
            self.workspace.upsert_dls_result_row(MeasurementResultRow(
                item_id=item_id, method=method, peak_index=j,
                rh_nm=rh, int_fraction=float(pk.weight_fraction),
                is_apparent=True, label=f'{method.upper()} peak {j + 1} (geometric mean)',
                notes=(_row_notes((*fit_flags, *pk.notes), res)
                       + no_pm_notes(('rh_se', rh, None, 'one_correlogram'))),
                fit_inputs=dict(inputs)))

    def distribution_peaks(self, result, *, with_notes: bool = False):
        """Resolved peaks of a distribution result as (rh_nm, gamma_s_inv,
        weight_fraction) tuples, Rh-ascending, each peak at its POSITION: its lobe's
        geometric mean (`DistributionPeak.mean_rh_nm` / `mean_gamma_s_inv`), not the node
        with the most weight, so the peak table and the plot labels show one number per
        peak. `with_notes` adds each peak's own precondition notes as a fourth member
        (`DistributionPeak.notes`, its size verdict), for the peak table's marker. A thin
        wrapper so the GUI can label peaks without importing the analysis layer
        (invariant 5)."""
        dist = getattr(result, 'distribution', result)
        try:
            peaks = dls_engine.find_distribution_peaks(dist)
        except Exception:  # noqa: BLE001 — label helper, no peaks
            return []
        return [(float(p.mean_rh_nm), float(p.mean_gamma_s_inv), float(p.weight_fraction),
                 *((tuple(p.notes),) if with_notes else ()))
                for p in peaks]

    def weighted_distribution_peaks(self, weighted_result, *, with_notes: bool = False):
        """Resolved peaks of a reweighted distribution as (rh_nm, weight_fraction) tuples
        (Rh-ascending, fraction in the chosen weighting), each at its lobe's geometric mean
        over the reweighted weights (`WeightedPeak.mean_rh_nm`). `with_notes` adds each
        peak's own precondition notes as a third member (`WeightedPeak.notes`, its size
        verdict), for the peak table's marker. Thin wrapper so the GUI labels the
        reweighted view without importing the analysis layer (invariant 5)."""
        try:
            peaks = optical.find_weighted_peaks(weighted_result)
        except Exception:  # noqa: BLE001 — label helper, no peaks
            return []
        return [(float(p.mean_rh_nm), float(p.weight_fraction),
                 *((tuple(p.notes),) if with_notes else ()))
                for p in peaks]

    # ---- DLS Summary tab: read-back accessors over the snapshot store ----
    def _measurement_label(self, item_id: str) -> str:
        """A DLS measurement's display name, from `core.naming` -- the one builder every
        surface shares (axes, then the name: '90° · 3'). Qt-free.

        No sample prefix: every consumer here carries the sample in its own column.
        An id this workspace does not hold IS the subject of the answer, so it is
        returned as itself.
        """
        lm = self.workspace.measurements.get(item_id)
        if lm is None:
            return item_id
        return measurement_display_name(lm)

    def current_run_name(self, item_id: str) -> Optional[str]:
        """The current name of the run `item_id` (`core.naming.measurement_name`, its
        collision number included), None when the workspace holds no such run: the
        mapping a surface hands `core.notes.render` and the hover card, so a run name a
        stored record wrote prints as that run reads now (`core.naming.stored_run_name`).
        """
        lm = self.workspace.measurements.get(item_id)
        return measurement_name(lm) if lm is not None else None

    def dls_summary_measurement_rows(
            self, ticked_only_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Table-1 data: one dict per measurement that has any snapshot rows,
        folding all methods/peaks into display fields. Restricted to
        `ticked_only_ids` when given. Sorted by sample then measurement label."""
        allow = set(ticked_only_ids) if ticked_only_ids is not None else None
        by_item: Dict[str, Dict[str, Any]] = {}
        for row in self.workspace.dls_result_rows.values():
            if allow is not None and row.item_id not in allow:
                continue
            sid = self._sample_id_of(row.item_id)
            rec = by_item.get(row.item_id)
            if rec is None:
                rec = {
                    'item_id': row.item_id,
                    'sample_id': sid,
                    'sample_label': self._sample_label(sid) if sid else '',
                    'measurement_label': self._measurement_label(row.item_id),
                    'cumulant_rh': None, 'cumulant_rh_note': '',
                    'pdi': None, 'single_rh': None, 'kww_rh': None,
                    'double_fast': None, 'double_slow': None,
                    'peaks': {},     # method -> [(rh_nm, int_fraction), ...]
                    'peak_notes': {},  # method -> its flag's clauses ('' = unflagged)
                    # The durable fit details and passive notices, per parametric
                    # method, exactly as the saved row holds them. Carried whether or
                    # not the table is currently showing details: the controller answers
                    # what was computed, and what to DISPLAY is the GUI's decision
                    # (invariant 5 -- no display state reaches back into this layer).
                    'details': {},   # method -> {display name: value}
                    'notes': {},     # method -> {note target: [sentence, ...]}
                    # Read now, never stored on the row: the run's tag can change.
                    'polarization_state': self.dls_measurement_polarization(row.item_id),
                }
                by_item[row.item_id] = rec
            # `getattr` defaults, not direct access: a row loaded from a session written
            # before these fields existed has neither, and reads as "no details".
            #
            # NOT gated on the detail-spec roster. The details are parametric-only because
            # only those arms have a fixed parameter set, but the NOTES are every method's
            # -- a distribution fit emits the same dead-channel notice, and gating both
            # halves on one roster silently dropped it.
            if getattr(row, 'fit_details', None):
                rec['details'][row.method] = dict(row.fit_details)
            passive = _row_passive_lines(row)
            if passive:
                rec['notes'][row.method] = passive
            if row.method == 'cumulant':
                rec['cumulant_rh'], rec['pdi'] = row.rh_nm, row.pdi
                rec['cumulant_rh_note'] = _row_flag_text(row, self.current_run_name)
            elif row.method == 'single':
                rec['single_rh'] = row.rh_nm
            elif row.method == 'kww':
                rec['kww_rh'] = row.rh_nm
            elif row.method == 'double':
                rec['double_fast'], rec['double_slow'] = row.rh_fast_nm, row.rh_slow_nm
            else:                    # distribution method -> a peak
                rec['peaks'].setdefault(row.method, []).append(
                    (row.peak_index, row.rh_nm, row.int_fraction))
                # One note per method, the first flagged peak's met here (each peak carries
                # its own verdict), so the Summary cell can flag the way the parametric
                # cells beside it do.
                note = _row_flag_text(row, self.current_run_name)
                if note and not rec['peak_notes'].get(row.method):
                    rec['peak_notes'][row.method] = note
        # Sort each method's peaks by peak_index, drop the index after sorting.
        for rec in by_item.values():
            for method, lst in rec['peaks'].items():
                lst.sort(key=lambda t: t[0])
                rec['peaks'][method] = [(rh, frac) for _i, rh, frac in lst]
        return sorted(by_item.values(),
                      key=lambda r: (r['sample_label'], r['measurement_label']))

    def dls_summary_sample_rows(self) -> List[Dict[str, Any]]:
        """Table-2 data: every sample-level Rh row as a display dict, sorted by
        sample then source."""
        out = []
        for row in self.workspace.sample_rh_rows.values():
            out.append({
                'sample_id': row.sample_id,
                'sample_label': self._sample_label(row.sample_id, row.fraction)
                if row.sample_id in self.workspace.samples else row.sample_id,
                'source_kind': row.source_kind,
                'rh_nm': row.rh_nm, 'rh_se': row.rh_se,
                'rh_type_label': row.rh_type_label, 'from_label': row.from_label,
                # The estimator behind rh_se travels with it onto the on-screen table,
                # as `export_dls_summary` already sends it into the file: an OLS ± must
                # never show without saying so (invariant 8 clause A).
                'se_estimator': row.se_estimator,
                # What the ± rests on, its basis and count, which the ± cell prints after
                # it (`core.notes.se_basis` reads the pair off the row as off the stored row).
                'rh_se_basis': row.rh_se_basis, 'rh_se_n': row.rh_se_n,
                # The row's verdict, read off its notes as the Table-1 cells' is: the
                # notes for the cell's marker, their clauses as the export's `rh_note`.
                'notes': row.notes,
                'rh_note': _row_flag_text(row, self.current_run_name),
            })
        return sorted(out, key=lambda r: (r['sample_label'], r['source_kind']))

    # --- depolarized light scattering (dynamic) ---
    def ddls_correlogram_summary(self, sample_id: str) -> List[Dict[str, Any]]:
        """The sample's DLS correlograms with their polarization tag, for the UI.

        Returns one dict per correlogram: item_id, angle_deg, geometry ('VV'/'VH'/
        'VU'/None), `missing` (what the roster's universal rows say the run lacks, () when
        it builds) and `paired` (True if its angle has both a VV and a VH among the runs
        with nothing missing, so a pair with an unbuildable half is no pair), each read off
        the one DDLS pairing (`_ddls_pairing`). Sorted by angle then geometry. The DDLS
        sub-tab renders this and shows which angles will actually pair.

        Combination doctrine rule 2 (disclosure), core/data_models.py: pairing
        eligibility is disclosed on the row, mirroring which angles run_ddls pairs. A
        replicate average's sources still show here when run_ddls fits the average in
        their place; the fit's notes name them.
        """
        sample_lms, _stand_ins, pairing = self._ddls_pairing(sample_id)
        rows: List[Dict[str, Any]] = []
        for lm, run in zip(sample_lms, pairing.runs, strict=True):
            # Read angle/geometry straight from committed params -- do NOT build() the full
            # measurement, which would demand wavelength/polymer/solvent the user has not
            # supplied yet. A measurement with no angle cannot pair for DDLS, so it is
            # skipped from the summary until it is set.
            p = lm.committed_params
            angle = p.get('angle_deg')
            if angle is None:
                continue
            rows.append({
                'item_id': lm.item_id, 'angle_deg': float(angle),
                'geometry': p.get('analyzer_geometry'), 'missing': run.missing,
                'paired': not run.missing and run.angle in pairing.paired,
            })
        rows.sort(key=lambda r: (r['angle_deg'], r['geometry'] or ''))
        return rows

    def run_ddls(self, sample_id: str, rod_length_nm: Optional[float] = None,
                 cumulant_order: Optional[int] = None, exclude_angles=(),
                 region: Optional[RegionState] = None, line: Optional[str] = None):
        """Pair a sample's VV/VH correlograms and extract D_t and the rotational D_r.

        Each correlogram is fitted from the cumulant seed home -- at the Settings order
        unless `cumulant_order` is given -- and, when the tab's "use the Correlogram
        tab's delay window and baseline" box is ticked, on its own reading of `region`
        (the result's notes then say so). `line` is the VV line's position
        (`core.data_models.RATE_LINES`), the tab's switch; None is the Settings seed
        (`SettingsState.dls_rate_line`), as `run_gamma_q2` reads it. DDLS saves nothing.

        The runs are paired by angle from their committed parameters, building nothing
        (`_ddls_pairing`): an angle pairs when it holds a VV and a VH run with nothing
        missing. Only the runs of the ticked pairs (`exclude_angles` left out) are built,
        each in the pooled paths' try-and-name form: a run whose build refuses is left out
        and named by a `run_left_out` record, and an angle it leaves without one of its
        channels pairs no more. A run in no pair -- VV or VH alone at its angle, untagged
        or VU, or missing an input -- is never built, so it cannot stop the fit; `info`
        lists it. Each built run is fitted with the cumulant engine to its field decay
        rate and enters as its own point at its own q (`assemble_ddls_rate_points`), and
        `analyze_ddls` reads D_t off the VV runs and D_r off the VH runs.

        A replicate average STANDS IN for its sources: when the sample holds an average
        and any of its own sources, the sources in the average's own (angle,
        polarization) bucket are left out, the average is fitted in their place, and the
        result's notes name what was dropped when the average entered the fit. An average
        is not independent of the runs it was made from, so fitting both would count them
        twice, and this fit has no tick list for the user to choose between them; the
        average is the curve their gesture asked for (`_averages_beside_their_sources`).
        Its parameters are a snapshot, so a source tagged or re-angled after averaging
        (files load untagged) sits in another bucket and is fitted as itself. Two averages
        built from a common run (`_averages_sharing_a_run`) both enter: neither stands in
        for the other, and an `averages_share_runs` record names the two and the runs they
        share.

        Returns (DDLSResult, info) where info records the angles paired and fitted, the
        VV-only and VH-only angles, the untagged or VU correlograms (item id, geometry)
        and the runs missing an input (`incomplete`), all among the runs a replicate
        average does not stand in for, and the runs fitted per angle and channel. Raises
        ValueError if no angle has both a VV and a VH (nothing to pair).

        The cross-bucket identity check below REFUSES a mixed set (e.g. two
        concentrations split across angles) where `analyze_gamma_q2` merely warns
        on the same mix. Its Mw-fraction half is a category error (a mean over two
        fractions estimates nothing) and refuses for that reason. Its concentration
        and temperature half is the one place a combined-runs fit refuses that mix:
        Gamma vs q^2 and D vs c compute it and add the `mixed_sample_identity` note,
        and by the combination doctrine's own criterion the mix is degraded, not
        meaningless. No reason specific to DDLS is recorded for the difference; the
        refusal stays until the refuse-versus-disclose re-examination decides it.
        """
        key = ('ddls', sample_id)
        with self._withdraw_on_refusal(key):
            line = self.settings.dls_rate_line if line is None else line
            sample_lms, stand_in_for, pairing = self._ddls_pairing(sample_id)
            by_id = {lm.item_id: lm for lm in sample_lms}
            # THE pairing rule, shared with ddls_correlogram_summary (the UI preview) and the
            # runs the fit's availability is judged over (`ddls_fit_runs`).
            if not pairing.paired:
                # No pair is complete. Where runs pair by their tags alone, the first such
                # run's own build refusal names the input it lacks, the cause the fit's
                # availability names over the same runs (`ddls_fit_runs`).
                for item_id in pairing.tagged_runs():
                    self.workspace.build(item_id)
                raise ValueError(
                    "No angle has both a VV and a VH correlogram. Tag each correlogram's "
                    "polarization (VV/VH) in the Data tab; DDLS pairs them by angle.")
            # Drop user-excluded outlier angles.
            ticked = {a for a in pairing.paired if not _value_in(a, exclude_angles)}
            if not ticked:
                raise ValueError('All paired angles are excluded — nothing to fit.')

            vv: Dict[float, list] = {}
            vh: Dict[float, list] = {}
            angle_geom = []
            # Each correlogram's own fit inputs: the seeds, plus its reading of a checked
            # region. Keyed by the built measurement's identity, which the buckets hold.
            seeds_for: Dict[int, dict] = {}
            region_for: Dict[int, dict] = {}     # each run's region kwargs, for its notes
            base_seeds = {} if cumulant_order is None else {'order': int(cumulant_order)}
            item_of: Dict[int, str] = {}     # built measurement -> its item_id, for the notes
            left_out: List[Note] = []

            def _committed_name(lm) -> str:
                """A run's name in the notes, from its committed angle and tag."""
                p = lm.committed_params
                return f'{p["angle_deg"]:g} deg {p.get("analyzer_geometry") or "untagged"}'

            for iid in pairing.runs_at(ticked):
                lm = by_id[iid]
                try:
                    m = self.workspace.build(iid)
                except Exception as exc:  # noqa: BLE001 — a run left out, its cause named
                    left_out.append(_left_out_note(_committed_name(lm), _refusal_causes(exc)))
                    continue
                item_of[id(m)] = iid
                region_for[id(m)] = self.analysis_region_kwargs(iid, 'cumulant', region)
                seeds_for[id(m)] = self._seed_cumulant_kwargs({**base_seeds, **region_for[id(m)]})
                a = round_angle_for_identity(m.angle_deg)
                state = _polarization_state(m.analyzer_geometry)
                angle_geom.append((a, state))
                (vv if state == 'VV' else vh).setdefault(a, []).append(m)

            # The ticked angles that still hold both channels once their runs are built,
            # each an angle identity bucket as the pairing's are.
            paired_angles = sorted(_ddls_paired_angles(angle_geom) & ticked)
            if not paired_angles:
                raise ValueError(
                    'No ticked angle has both a VV and a VH run that could be built, so DDLS '
                    'has nothing to fit. '
                    + ' '.join(f'{render(n, surface="export")}.' for n in left_out))

            paired = [m for a in paired_angles for m in (vv[a] + vh[a])]

            # ONE identity question over every run entering the fit -- the same
            # `{m.sample_key for m in ...}` comparison analyze_gamma_q2 makes of its angle set,
            # so both multi-angle analyses answer "is this one sample?" the same way. It spans
            # the buckets rather than sitting in one because every run feeds a single D_t/D_r
            # fit: a per-bucket check says nothing about that fit, is vacuous for the common
            # bucket of one, and never compares VV against VH. Angle is absent by construction
            # (it MUST differ here); mw_fraction rides alongside sample_key because fractions
            # are analysed independently.
            keys = {_ddls_identity(m) for m in paired}
            if len(keys) > 1:
                raise ValueError(
                    "The paired VV/VH correlograms are not all from one sample and "
                    "condition, so DDLS cannot combine them: their sample identity "
                    "(polymer, solvent, concentration, temperature) or Mw fraction differs. "
                    "The sidebar groups a concentration series as ONE sample, so a second "
                    "concentration reaches this analysis looking like a replicate. Re-tag or "
                    "remove the odd run in the Data tab.")

            def _run_name(m) -> str:
                return f'{m.angle_deg:g} deg {m.analyzer_geometry or "untagged"}'

            def _rate_field(m) -> str:
                """The result array a run's decay rate feeds."""
                return ('gamma_vh_s_inv' if _polarization_state(m.analyzer_geometry) == 'VH'
                        else 'gamma_vv_s_inv')

            # Every run fitted from its own inputs, each its own point. Under a checked
            # region a run whose fit refuses the inputs the region gives it (a delay window
            # holding too few of its channels) is left out and named in a note, as the
            # Correlogram tab records such a run, rather than failing the whole set;
            # unchecked, a refusal raises as it always has.
            assembly = depol_engine.assemble_ddls_rate_points(
                {a: [(m, seeds_for[id(m)]) for m in vv[a]] for a in paired_angles},
                {a: [(m, seeds_for[id(m)]) for m in vh[a]] for a in paired_angles},
                paired_angles, tolerate_refusals=region is not None)
            points = list(assembly.points)
            angles_left_out = list(assembly.angles_left_out)
            replicates: Dict[float, tuple] = {}
            relayed: List[tuple] = []     # (run name, its passive notes), each fit that entered
            for i, a in enumerate(paired_angles):
                for refused, unusable, bucket in (
                        (assembly.vv_refused[i], assembly.vv_unusable[i], vv[a]),
                        (assembly.vh_refused[i], assembly.vh_unusable[i], vh[a])):
                    left_out.extend(_left_out_note(_run_name(m), causes) for m, causes in refused)
                    # A fit that returned but did not enter is named with the refusals, so the
                    # notes account for every run supplied, as the Gamma-vs-q^2 fits name a
                    # dropped Gamma.
                    if unusable:
                        left_out.append(Note('unusable_rate_dropped', (_rate_field(unusable[0]),), {
                            'n_dropped': len(unusable), 'n': len(bucket), 'points': 'runs',
                            'quantity': 'Γ', WHERE: tuple(_run_name(m) for m in unusable)}))
                if float(a) in angles_left_out:
                    continue
                vv_in, vh_in = assembly.vv_entered[i], assembly.vh_entered[i]
                relayed.extend((_run_name(m), _lifted_notes(_passive_note_objects(f),
                                                            (_rate_field(m),)))
                               for m, f in vv_in + vh_in)
                replicates[a] = (len(vv_in), len(vh_in))     # the runs whose rate entered
            if angles_left_out:
                left_out.insert(0, Note('unusable_rate_dropped',
                                        ('vv_angles_deg', 'vh_angles_deg'), {
                    'n_dropped': len(angles_left_out), 'n': len(paired_angles),
                    'points': 'angles', 'quantity': 'VV Γ',
                    WHERE: tuple(angles_left_out), WHERE_UNIT: 'deg'}))
            if not points:
                raise ValueError(
                    'No paired angle has a VV run that could be fitted, so DDLS has nothing '
                    'to fit. ' + ' '.join(f'{render(n, surface="export")}.' for n in left_out))
            fitted_angles = list(replicates)

            # T and eta from the runs that entered the fit, in sample order, each handed the
            # line's one viscosity (`_line_stokes_einstein`).
            entered = {item_of[id(m)]: m for m in assembly.entered_runs}
            entered_lms = [lm for lm in sample_lms if lm.item_id in entered]
            # The cumulant request every run's fit was seeded with (`base_seeds` through
            # the one seed home, which a run's region kwargs leave unchanged), recorded
            # once and never refitted.
            request = self._pooled_cumulant_kwargs(self._seed_cumulant_kwargs(dict(base_seeds)))
            res = depol_engine.analyze_ddls(
                points, line=line, rod_length_nm=rod_length_nm,
                estimator=self.settings.se_estimator,
                stokes_einstein=self._line_stokes_einstein(sample_id, entered_lms),
                **request)
            # A stand-in is named only when the average itself entered the fit; its sources
            # are left out of the fit, an average not being independent of them.
            entered_ids = set(entered)
            extra: List[Optional[Note]] = []
            extra.extend([
                Note('average_replaces_sources', (), {
                    'average': measurement_name(by_id[avg_id]),
                    'sources': tuple(measurement_name(by_id[s]) for s in srcs)})
                for avg_id, srcs in stand_in_for.items() if srcs and avg_id in entered_ids])
            # Two entered averages built from a common run each carry its data, each its own
            # point: computed, and the shared runs named.
            extra.extend(_shared_run_notes(entered_lms, (), self.current_run_name))
            extra.extend(left_out)
            extra.extend(self.region_notes(region,
                                           [region_for[id(m)] for m in assembly.entered_runs]))
            # Each entered fit's passive notes, relayed as replicate averaging relays them:
            # this result is the only surface showing D_t and D_r. Notes, not verdicts.
            extra.extend(_relayed_notes(relayed))
            res.notes = tuple(res.notes) + tuple(n for n in extra if n)
            # A line's regression ± only where its points are independent (CLAUDE.md
            # invariant 8): two averages built from a common run are two points of their
            # channel's line, so that line reports no ±, as every pooled line withholds it
            # (`_withhold_regression_ses`); the values stand, and the other channel's line
            # keeps its own. A channel read at one angle level reports none already.
            fitted_lines = {'VV': res.method == 'multi-angle',
                            'VH': res.d_r_method == 'vh_line'}
            for channel, on_line in fitted_lines.items():
                on_channel = [lm for lm in entered_lms if _polarization_state(
                    entered[lm.item_id].analyzer_geometry) == channel]
                if on_line and _pooled_points_dependent(on_channel):
                    _withhold_regression_ses(res, _DDLS_LINE_SE_FIELDS[channel], on_channel)
            # What pairs nowhere, among the runs no average stands in for, by the pairing.
            pairable = [r for r in pairing.runs if r.item_id not in pairing.superseded]
            complete = [r for r in pairable if not r.missing]
            vv_at = {r.angle for r in complete if r.state == 'VV'}
            vh_at = {r.angle for r in complete if r.state == 'VH'}
            info = {
                'paired_angles': fitted_angles,
                'vv_only': sorted(vv_at - vh_at),
                'vh_only': sorted(vh_at - vv_at),
                'untagged': [(r.item_id, by_id[r.item_id].committed_params.get(
                    'analyzer_geometry')) for r in complete if r.state is None],
                'incomplete': [r.item_id for r in pairable if r.missing],
                'replicates': replicates,
                'n_replicate_angles': sum(1 for (nv, nh) in replicates.values()
                                          if nv > 1 or nh > 1),
            }
            self.results[key] = res
            return res, info

    def ddls_shape(self, sample_id: str, model: str = 'both',
                   result=None) -> Dict[str, Any]:
        """Particle dimensions from a DDLS D_t, D_r (model-dependent).

        Runs the shape inverse on `result` -- the fit the DDLS tab shows, which the tab
        passes -- or, when none is given, on the sample's stored DDLS result: the
        **sphere** model (R from D_r, with a sphericity check vs Rh), the **rod** model
        (L, d from the Tirado inversion), and the **ellipsoid** model (a, b from the Perrin
        inversion). `model` selects 'sphere', 'rod', 'ellipsoid', or 'both'/'all'
        (default 'both' = sphere+rod+ellipsoid). Returns a dict with the requested result
        objects. NB: `out['ellipsoid']` is a **list** (a given D_t/D_r admits up to three
        ellipsoids -- 1 prolate + 2 oblate), whereas 'sphere'/'rod' are single objects;
        the two display/export call sites special-case it. These are dimensions of an
        ASSUMED shape, not measurements -- the result objects carry that caveat.

        It never runs DDLS itself: a re-run here would fit on the defaults -- no region,
        every angle back in -- and put shapes from that fit beside the D_t/D_r the tab
        shows. With neither a `result` nor a stored fit it raises, naming the Run. It
        also raises if D_t/D_r are non-positive or the solvent viscosity is missing (the
        shape models need it; the decay rates do not).
        """
        res = result if result is not None else self.results.get(('ddls', sample_id))
        if res is None:
            raise ValueError(
                'No DDLS fit for this sample yet — press Run on the DDLS tab; the shape '
                'models are computed from that fit.')
        # Finite as well as above zero (`finite_positive`): a bare `> 0` admits +inf, which
        # would sail past this purpose-written message into the physics layer and surface
        # as its generic refusal instead.
        if not (finite_positive(res.d_t_m2_s) and finite_positive(res.d_r_rad2_s)):
            raise ValueError(
                "Shape models need positive, finite D_t and D_r; the DDLS result has a "
                "non-physical one — check the VV/VH pairing.")
        # THE (T, eta) that produced this result, read off the result itself rather than
        # re-scanned here. The old scan walked every DLS measurement of the sample and took
        # the first viscosity it found -- including a VU or untagged run that run_ddls had
        # skipped as unpairable -- so the shape radii and the DDLS Rh_t could be computed
        # at different viscosities and disagree, reporting a sphere as non-spherical.
        t_k, eta = res.temperature_K, res.viscosity_Pa_s
        if eta is None:
            raise ValueError(
                "The shape models need the solvent viscosity; set it in the Data tab.")
        out: Dict[str, Any] = {}
        # The estimator tag crosses the boundary WITH the SEs it produced: the shape ±
        # derive from `d_t_se` and `d_r_se`, so the DDLS result's `se_estimator` is theirs
        # too, and D_r's ± kind and each line's count the sphere's radii ±'s; the export/GUI
        # label an OLS ± only if the tag arrives (invariant 8 clause A).
        est = getattr(res, 'se_estimator', 'hc3')
        if model in ('sphere', 'both', 'all'):
            out['sphere'] = depol_engine.sphere_dimensions_from_diffusion(
                res.d_t_m2_s, res.d_r_rad2_s, temperature_K=t_k, viscosity_Pa_s=eta,
                d_t_se=res.d_t_se, d_r_se=res.d_r_se, se_estimator=est,
                d_r_se_kind=res.d_r_se_kind, n_vv_points=res.n_vv_points,
                n_vh_points=res.n_vh_points)
        if model in ('rod', 'both', 'all'):
            out['rod'] = depol_engine.rod_dimensions_from_diffusion(
                res.d_t_m2_s, res.d_r_rad2_s, temperature_K=t_k, viscosity_Pa_s=eta,
                d_t_se=res.d_t_se, d_r_se=res.d_r_se, se_estimator=est)
        if model in ('ellipsoid', 'both', 'all'):
            # A LIST (0-3 ellipsoids fit a given D_t/D_r); callers iterate it. Isolated
            # in its own guard so a numeric edge in the (newer, heavier) ellipsoid
            # inverse can't discard the rod/sphere results that computed fine.
            try:
                out['ellipsoid'] = depol_engine.ellipsoid_dimensions_from_diffusion(
                    res.d_t_m2_s, res.d_r_rad2_s, temperature_K=t_k, viscosity_Pa_s=eta,
                    d_t_se=res.d_t_se, d_r_se=res.d_r_se, se_estimator=est)
            except Exception:                        # noqa: BLE001 — degrade, don't lose rod/sphere
                out['ellipsoid'] = []
        return out
