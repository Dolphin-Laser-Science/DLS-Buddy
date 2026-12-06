"""
app/controller_cross_sample.py
==============================

The controller's Cross-Sample analyses: the DLS Rh and SLS Rg, Mw and A₂ candidates
each sample offers, with their default picks, the hand-entered Rh and Rg, ρ = Rg/Rh,
and the scaling and branching-architecture plots.

A sample is one material measured at one wavelength, so DLS and SLS of one material from
instruments at two wavelengths are two samples. Each sample's candidate lists therefore also
offer the candidates of every other sample of the same polymer, solvent and nominal
temperature, labelled with that sample's name and never the passive default
(`_CrossSample._sibling_candidates`): one pick pairs the two for ρ.

`_CrossSample` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from core.workspace import (LoadedMeasurement, SampleRhRow, set_result_key, set_value_notes,
                            replicate_rh_key, extrapolation_result_key, pooled_rh_key,
                            POOLED_LINE_KINDS, DELIBERATE_TIERS, RESULT_QUANTITY_TITLES,
                            RESULT_QUANTITIES, RESULT_VALUE_FIELDS, SERIES_MARK, absent,
                            mw_off_nonpositive_intercept, pooled_line_runs,
                            result_key_matches, sample_group_key, rate_line_clause)
from core.notes import Note, basis_n_max, basis_pair, has_note, no_pm, pm_held, render
from core.naming import measurement_name, sample_display_name, stored_display_name
from core.data_models import (RATE_LINE_NAMES, RATE_LINES, finite_positive,
                              polarization_state as _polarization_state,
                              round_angle_for_identity, round_concentration_for_identity,
                              round_wavelength_for_identity)
from core.formatting import format_fixed_sig
from core.shape_statement import (ACROSS_SHAPES, SHAPE_TEXT_SIG, best_solution, in_play,
                                  zone_interval, zone_label)
from app.sample_state import DlsRunInputs, SeriesId, SeriesKey
from app.analysis_region import INVERSION_METHODS
from app.fit_requirements import _concentration_count, _series_key
from app.cross_sample import (ArchitectureData, ArchitectureRow, SampleRho, ScalingData, _fmt_r2,
                              _SeriesChoice, _series_choices, _scale_provenance, _ff_rg_offered,
                              _ff_mw_offered, FIT_ELIGIBLE_QUALITIES, _rh_value_promotable,
                              _peak_below_amplitude_floor,
                              _TIER3_METHOD_ORDER, _stored_range)
from app.result_store import (_LADDER_KIND, _stored_fit_source_id, _is_stored_fit_source_id,
                              _form_factor_kinds)
from app.controller_dls import (_entered_run_ids, _fit_inputs, _pooled_fit_inputs,
                                _source_selection)
from app.result_notes import (_GAMMA_Q2_FLAGS, _candidate_no_pm, _clause_suffix, _flag_notes,
                              _flag_suffix, _formed_inputs_note, _input_flagged, _pm_notes,
                              _guinier_suffix, _lifted_notes, _PLOTTED_SCALE_FIELD,
                              _plotted_scale_notes,
                              _precondition_notes, _relayed_notes, _replicate_rh_notes,
                              _row_flag_text, _row_suffix, _scale_clauses,
                              _value_notes, _verdict_codes,
                              _averages_beside_their_sources, _shared_run_notes,
                              _pooled_points_dependent, _REGRESSION_SE_FIELDS,
                              _withhold_regression_ses)
from analysis import dls as dls_engine
from analysis import sls as sls_engine
from analysis import form_factor as ff
from analysis import utilities as util
from analysis import mode_partition
from analysis.utilities import compute_rho, ResultCandidate, select_default_candidate, fit_power_law
from analysis import uncertainty as unc


#: The mark between another sample's id and its candidate's own key in the key of a
#: candidate offered from that sample (`_sibling_source_id`).
_SIBLING_MARK = '>'


def _sibling_source_id(sample_id: str, source_id: Optional[str]) -> Optional[str]:
    """The key of a candidate offered from sample `sample_id`, another sample of the same
    material (`_CrossSample._sibling_candidates`): its own key there, prefixed by that
    sample's id and `_SIBLING_MARK`. So a pick of it never matches a fit of the sample
    that holds the pick (a Run of this sample's own Zimm never refreshes a Zimm value
    picked from the other sample). A merge writes the same form for a pick of a stored
    result whose row, under the pick's key, is now another sample's on the kept sample
    (`Controller._carry_merged_stores`), under the id of the sample the pick was made on:
    the merged-away sample's, or the kept sample's own, which no candidate of the kept
    sample carries (its own carry no mark, its siblings' another sample's id). Such a key
    is only ever picked, since the default picker skips the candidate and a merge
    re-keys only a pick, so a reader of computed or cleared keys never meets one.
    `app.controller_dls._source_selection` would misread it (a distribution peak's as the
    other sample's run, a cumulant's as an id no run holds), so a caller of it that reads
    picks keeps the mark away first: `_CrossSample._pick_fix` answers "only a new pick"
    for a key holding `_SIBLING_MARK` before `_CrossSample._pick_run_fields` parses one,
    and the load snapshot's readers (`Controller._loaded_value_signature`, which
    `Controller._held_since_load` reads, and `Controller._end_reload_doubt`, a Run's drop
    of the snapshot of a fit run again) read the key as its own sample's
    (`app.controller_dls._fit_key`); `Controller.cleared_value_reason` reads cleared
    values only. A reader of picks reads the key's own part, the text
    after the mark, as the cumulant switch's enumeration does
    (`Controller._cumulant_dependent_picks`), or the other sample's id, the text before
    it (`_source_sample_id`); a
    suffix test such as `_is_stored_fit_source_id` reads the key whole, the suffix
    surviving the prefix. A keyless candidate stays keyless."""
    return None if source_id is None else f'{sample_id}{_SIBLING_MARK}{source_id}'


def _source_sample_id(holder_id: str, source_id: Optional[str]) -> str:
    """The sample a stored Mw or A2 came from, read off its key `source_id`: the
    other sample's id that `_sibling_source_id` wrote before `_SIBLING_MARK` for a value
    picked from that sample, else `holder_id`, the sample holding the value (its own
    fit's key, which for an Mw or an A2 never carries the mark, or no key). The id may
    name a sample the workspace no longer holds: removing a sample, or merging it away,
    leaves a pick from it in place. A key that carries `holder_id` itself before the mark
    reads as `holder_id`, the sample the value came from, in both ways such a key arises:
    a merge re-keyed the holder's own pick of its own result
    (`Controller._carry_merged_stores`), or the value was picked from the holder on
    another sample that was then merged into it."""
    if isinstance(source_id, str) and _SIBLING_MARK in source_id:
        return source_id.partition(_SIBLING_MARK)[0]
    return holder_id


def _fmt_deg(angle_deg: Optional[float]) -> str:
    """Angle for a provenance label: '90°' (or '?°' if unknown)."""
    if angle_deg is None:
        return '?°'
    return f"{float(angle_deg):g}°"


def _fmt_conc(conc_g_per_mL: Optional[float]) -> str:
    """Concentration for a provenance label, in mg/mL ('0.5 mg/mL')."""
    if conc_g_per_mL is None:
        return 'c = ?'
    return f"{float(conc_g_per_mL) * 1e3:g} mg/mL"


# Human-readable name for each form-factor model, for the model-dependent flag/label, in
# the program's on-screen spelling of each model. Keyed by the ff model constant.
_FORM_FACTOR_LABELS = {
    ff.SPHERE: 'sphere', ff.DEBYE: 'Gaussian coil', ff.ELLIPSOID: 'ellipsoid',
    ff.MIE: 'Mie sphere', ff.CORE_SHELL: 'core-shell',
}

def _ff_solution_descriptor(model: str, sol) -> str:
    """The shape of one zone of a shape fit the data do not determine, so the user can map
    an offered zone to their external (EM/SAXS/…) picture: its short name, as
    `core.shape_statement.zone_label` composes it. '' for a zone of a fit whose shape the
    data determine (sphere/coil/Mie always are)."""
    if not getattr(sol, 'degenerate', False):
        return ''
    if model in (ff.ELLIPSOID, ff.CORE_SHELL):
        return zone_label(sol, SHAPE_TEXT_SIG)
    return f"Rg {format_fixed_sig(getattr(sol, 'rg_nm', float('nan')), SHAPE_TEXT_SIG)} nm"


def _ff_source_id(model: str, sol) -> str:
    """The identity of ONE offered form-factor value: the model, and for a zone of an
    undetermined shape fit the UNROUNDED shape parameters at its point that tell the zones
    apart -- the ellipsoid's side of a sphere at its point (prolate / oblate), axial ratio and
    Rg, then its interval's two ends (`core.shape_statement.zone_interval`, 'None' for an
    open end) where it has one, since the two zones split at the sphere both have their
    point there when the best fit is a sphere; the core-shell's core and outer radii and Rg.

    A fit whose shape is not determined (`degenerate`) offers each zone in play as a pick of
    the same model, so the model name alone names all of them at once; the parameters are
    appended exactly then. A fit whose shape the data determine offers its zone's point
    alone, under the model name. A stored key keeps this form, so a stored pick of a fit
    whose verdict has changed stops matching and is picked again.
    Built from the parameters and nothing else: not the descriptor, which is display prose
    and rounds (two branches differing below its rounding would share one id), and not the
    fit's notes, since a re-analysis that toggles a precondition would then move the id
    and dangle the pick. `repr` keeps every digit and writes no space.

    A collision is UNREACHABLE through the one consumer that compares keys, because every
    offered member of an ambiguous set carries `auto_selectable=False`, so
    `select_default_candidate` never returns one and only an explicit pick can store one --
    which `_is_current` excludes before it compares anything; the auto-selectable
    candidates of a fit, its zone's point or its across-zone values, carry the model's own
    key and `ff_<model>_consensus`."""
    if not getattr(sol, 'degenerate', False):
        return f'ff_{model}'
    rg = float(getattr(sol, 'rg_nm', float('nan')))
    if model == ff.ELLIPSOID:
        branch = 'prolate' if getattr(sol, 'is_prolate', False) else 'oblate'
        params = (branch, repr(float(getattr(sol, 'axial_ratio', float('nan')))), repr(rg))
        interval = zone_interval(sol)
        if interval is not None:
            params += tuple('None' if end is None else repr(float(end)) for end in interval)
    elif model == ff.CORE_SHELL:
        params = (repr(float(getattr(sol, 'r_core_nm', float('nan')))),
                  repr(float(getattr(sol, 'r_outer_nm', float('nan')))), repr(rg))
    else:
        params = (repr(rg),)
    return f"ff_{model}@{':'.join(params)}"


def _per_series_source_id(kind: str, series: SeriesKey, item_id: str) -> str:
    """The identity of ONE per-series SLS fit (Debye / Guinier) of the series `item_id`
    keyed `series`: `{kind}:{conc}#series={item_id}` for a series with a concentration,
    `{conc}` written in its identity form (`round_concentration_for_identity`, the
    rounding the sample key applies), and `{kind}:series={item_id}` for a `SeriesId`, a
    series with none, whose key is its item id.

    Keyed on the series itself, never on its position in a list. Only the first series
    the fits read at a concentration is fitted (`Controller._series_by_concentration`),
    so within a (sample, fraction) one key names one fit, the one a Run at that
    concentration computes while that series is the one read there, and a mask or a
    removal that shifts the other series leaves it as it was: a Run refreshes a pick of it
    (`Controller._refresh_per_series_pick`). The key names the measurement as well as the
    concentration: when another series becomes the one read there (the picked one
    unticked or removed, or a merge or a move bringing one that sorts first), its fit is
    listed under its own key, so a pick of the first names no candidate, keeps its value
    and is refreshed by no Run. A key of another form (the position-keyed or the
    concentration-only form an older session stored) names no candidate and fails closed:
    nothing preselected and nothing refreshed."""
    if isinstance(series, SeriesId):
        return f'{kind}:series={series.item_id}'
    return f'{kind}:{round_concentration_for_identity(series)}{SERIES_MARK}{item_id}'


def _mode_guinier_source_id(set_id: str, mode_label: str, ckey, item_id: str) -> str:
    """The identity of ONE mode's amplitude-Guinier fit,
    `mode_guinier|<set>|<mode>|<c>#series=<item_id>`: the recorded mode set's id, the
    mode's label, the concentration's identity form (`round_concentration_for_identity`)
    and the item id of the series the partition read there (`SERIES_MARK`). Only the first
    series the fits read at a concentration is partitioned, so a pick of it names the fit a
    Run there computes while that series is the one read; when another becomes the one
    read (the picked one unticked or removed, or behind one a merge or a move brought that
    sorts first), its fit is listed under its own key, so the pick names no candidate,
    keeps its value and is refreshed by no Run, as a Debye or Guinier pick
    (`_per_series_source_id`). A key of another form (the concentration-only
    `mode_guinier|<set>|<mode>|<c>` an older session stored) names no candidate and fails
    closed: nothing preselected and nothing refreshed. Read back only by
    `_mode_guinier_source_fields`."""
    return f'mode_guinier|{set_id}|{mode_label}|{ckey}{SERIES_MARK}{item_id}'


def _mode_guinier_source_fields(source_id: str
                                ) -> Optional[Tuple[str, str, str, Optional[str]]]:
    """(set id, mode label, concentration key, the series' item id) of a key
    `_mode_guinier_source_id` composed, the item id None for the concentration-only form
    an older session stored, which names no candidate and no Run refreshes
    (`_mode_guinier_source_id`), or None for a key of another form. The set id
    (`Workspace.new_item_id`, no bar) ends at its bar and the concentration key starts
    after the last one, so a mode label holding a bar reads whole."""
    head, _bar, rest = source_id.partition('|')
    set_id, _bar, rest = rest.partition('|')
    mode, _bar, tail = rest.rpartition('|')
    ckey, mark, item_id = tail.partition(SERIES_MARK)
    return ((set_id, mode, ckey, item_id if mark else None)
            if head == 'mode_guinier' and mode else None)


def _ladder_source_id(angle_deg: float) -> str:
    """The identity of ONE single-angle ladder fit: its ANGLE.

    A sample may carry several ladders at once -- one per angle the user ran -- and each is
    offered as its own explicit pick, never chosen by the picker, so the angle is exactly what
    tells them apart. It is also the whole of the stored result's identity within a
    (sample, fraction): `results[('single_angle_ladder', sid, angle, fraction)]`.

    `:g` matches `_fmt_deg`, so the id and the label name the same angle in the same
    spelling; a ladder re-run at the same angle mints the same id, which is the point (the
    user's pick survives the re-run)."""
    return f'ladder@{float(angle_deg):g}'


#: The words of a pick's mark where no Run updates it: only a new pick does.
_ONLY_A_NEW_PICK = 'only a new pick'


def _pick_words_line(line: str) -> str:
    """The `{line}` part of a pick's words (`_PICK_RUN_WORDS`) for a key in the line of
    rates `line` (`core.data_models.RATE_LINES`): '' for the line whose labels name none
    (`rate_line_clause`'s decision), else its name in parentheses (`RATE_LINE_NAMES`); the
    parentheses stay here, since the clause's punctuation cannot sit inside the noun
    phrase. One spelling for every pick keyed by a line: a pooled line's, a mode family's."""
    return f' ({RATE_LINE_NAMES[line]})' if rate_line_clause(line) else ''

#: The act that updates a pick, by the pick's kind, as a noun phrase in the program's words:
#: the tier rule's Run arm (`core.workspace.SampleResult`'s docstring), a Run of a pick's
#: own source refreshing it. A template its key's own parts fill (`_CrossSample._pick_run_fields`); a
#: pick of a kind not here, or of a key its kind's Run never lists (a line re-derived at one
#: concentration or angle, the cumulant re-fitted at the Settings order, a shape zone keyed
#: by its parameters, a series the fits no longer read, a key an older session stored,
#: another sample's value), is updated only by a new pick (`_CrossSample._pick_fix`).
_PICK_RUN_WORDS: Dict[str, str] = {
    **{extrapolation_result_key(m)[0]: f'the {m.capitalize()} Run on the SLS tab'
       for m in _TIER3_METHOD_ORDER},
    'sls_debye': 'the Debye Run {at} on the SLS tab',
    'sls_guinier': 'the Guinier Run {at} on the SLS tab',
    **{kind: f'the {label} form factor Run on the SLS tab'
       for m, label in _FORM_FACTOR_LABELS.items() for kind in _form_factor_kinds(m)},
    _LADDER_KIND: 'the single-angle ladder Run at {angle} on the SLS tab',
    'sls_mode_guinier': "the Amplitude Guinier Run on mode '{mode}' at {conc} on the SLS tab",
    'dls_cumulant': 'the Cumulant Run for {run} on the DLS tab',
    'dls_distribution_peak': 'the {method} Run for {run} on the DLS tab',
    'dls_gamma_q2': 'the Γ vs q²{line} Run on the DLS tab',
    'dls_conc_extrap': 'the D vs c Run on the DLS tab',
    'dls_mode_family': 'the Mode Map{line} Run on the DLS tab',
    replicate_rh_key('')[0]: "the sidebar's Average derived results…",
}


def _ladder_candidate_label(res) -> str:
    """The picker/export provenance label for one single-angle ladder fit — SINGLE source
    shared by the Mw and A2 candidate builders (the `_ff_candidate_label` pattern: one physical
    fit must not get two divergent labels).

    It names the ANGLE because at one angle the q → 0 extrapolation was never done
    (invariant 7): the Mw is Mw·P(q) and the slope is 2·A2 only where P(q) ≈ 1, so "apparent"
    here is a property of the angle the user chose, and a reader of the label — in the picker,
    on `SampleResult.mw_label`, or in the Cross-Sample export's source column — must be able to
    see which angle that was."""
    return (f"Single-angle ladder at θ = {_fmt_deg(getattr(res, 'angle_deg', None))}, "
            f"{int(getattr(res, 'n_conc', 0))} concentrations "
            f"(apparent{_scale_clauses(res)}, R² = {_fmt_r2(float(res.r_squared))})")


def _ff_candidate_label(name: str, sol, degenerate: bool, descriptor: str, r2: float,
                        n_offered: int = 1) -> str:
    """The picker/export provenance label for one form-factor value — SINGLE source shared
    by the Rg and Mw candidate builders, so one physical fit never gets two divergent
    labels. A zone of an undetermined shape fit reads by its shape + 'user-selected among N
    zones the data allow', N the `n_offered` zones in play (neutral wording, no verdict); a
    fit whose shape is determined keeps the model-dependent-only text."""
    regime = 'apparent' if sol.is_apparent else 'thermodynamic'
    if degenerate:
        n = int(n_offered)
        zones = '1 zone' if n == 1 else f'{n} zones'
        return (f"{name.capitalize()} P(q) {descriptor} — user-selected among {zones} the "
                f"data allow ({regime}, R² = {_fmt_r2(r2)}) — model-dependent ({name} P(q))")
    return (f"{name.capitalize()} P(q) fit over {sol.n_angles} angles "
            f"({regime}, R² = {_fmt_r2(r2)}) — model-dependent ({name} P(q))")


def _result_model_dependent(res, quantity: str) -> bool:
    """Whether a SampleResult contributes a MODEL-DEPENDENT (form-factor) value to a cross-sample
    analysis of `quantity`: its Mw is a form-factor Mw (feeds every Mw axis), or — on the 'rg'
    axis — its Rg is a form-factor Rg. Rh (DLS) and A2 are never model-dependent. Single-sourced
    so the scaling caption/export and the architecture export/caption apply ONE definition of the
    honesty axis, and a change here reaches every surface at once."""
    md = bool(getattr(res, 'mw_model_dependent', False))
    if quantity == 'rg':
        md = md or bool(getattr(res, 'rg_model_dependent', False))
    return md


def _result_degenerate(res, quantity: str) -> bool:
    """Whether a SampleResult contributes a DEGENERATE form-factor value to a cross-sample analysis
    of `quantity`: its Mw came from a degenerate fit (feeds every Mw axis), or -- on the 'rg' axis --
    its Rg did. The sibling of `_result_model_dependent`: a degenerate value is always also
    model-dependent, but flagged one tier stronger (the shape assumption is one the data cannot pin
    down). Rh (DLS) and A2 are never degenerate. Single-sourced so the scaling caption/export and the
    architecture export/caption apply ONE definition (a change here reaches every surface at once)."""
    dg = bool(getattr(res, 'mw_degenerate', False))
    if quantity == 'rg':
        dg = dg or bool(getattr(res, 'rg_degenerate', False))
    return dg


def _result_apparent(res, quantity: str) -> bool:
    """Whether a SampleResult contributes an APPARENT value to a cross-sample analysis of
    `quantity` ('rg' | 'rh' | 'a2'): its Mw is apparent (feeds every Mw axis), or its value of
    `quantity` is. A value derived from an apparent input is apparent, so the scaling
    exponent and the architecture readout over such a point are. The sibling of
    `_result_model_dependent`, single-sourced for the same reason: the scaling and
    architecture captions and exports apply ONE definition."""
    return (bool(getattr(res, 'mw_apparent', None))
            or bool(getattr(res, f'{quantity}_apparent', None)))


def _scaling_point_source(res, quantity: str) -> str:
    """The plain-language provenance of ONE plotted scaling point: where its Mw came from,
    and where the plotted y value (Rg / Rh / A2) came from.

    The stored `<q>_label` verbatim, never a re-derivation — the same rule the picker and the
    architecture export's `Rg source` / `Rh source` columns follow, and the reason a
    single-angle ladder's angle reaches the file at all: the angle lives in the label
    (`_ladder_candidate_label`), not in a flag. A value with no label yet (nothing selected,
    or a pre-key session) names its source tier instead of printing an empty cell, so the
    column never reads as "no provenance" when the real answer is "hand-entered".
    """
    y_field = {'rg': 'rg', 'rh': 'rh', 'a2': 'a2'}[quantity]
    y_name = {'rg': 'Rg', 'rh': 'Rh', 'a2': 'A2'}[quantity]

    def _one(prefix: str, q: str) -> str:
        label = getattr(res, f'{q}_label', '') or ''
        return f"{prefix}: {label or (getattr(res, f'{q}_source', '') or 'unknown')}"

    return f"{_one('Mw', 'mw')}; {_one(y_name, y_field)}"


def _result_arbitrary_scale(res, quantity: str) -> bool:
    """Whether a SampleResult contributes an ARBITRARY-SCALE value to a cross-sample analysis of
    `quantity`: its Mw is on an arbitrary scale (Mw is the X axis of EVERY scaling plot, so its
    flag feeds them all), or -- on the 'a2' axis -- its plotted A2 is. Rg and Rh carry no scale
    flags at all: both are slope/intercept ratios in which the unknown scale cancels, so neither
    can put its own axis on an arbitrary scale.

    The OR is load-bearing, not a convenience: replacing the Mw term with A2's on the A2 axis
    would drop the caveat from an uncalibrated Mw plotted against a trusted A2 -- which is
    exactly what a one-line "use A2's flag on the A2 axis" fix does.

    Third sibling of `_result_model_dependent` / `_result_degenerate` and single-sourced for the
    same reason: the scaling caption and the scaling export apply ONE definition of
    "a plotted value whose scale is unknown", so a change here reaches both at once. Calls the
    SampleResult accessors rather than re-spelling the predicate, so the arbitrary-scale test
    has one body (`is_arbitrary_scale`) and cannot drift between its readers.
    """
    arb = bool(res.mw_is_arbitrary_scale())
    if quantity == 'a2':
        arb = arb or bool(res.a2_is_arbitrary_scale())
    return arb


def _mw_lacks_concentration(res) -> bool:
    """Was a SampleResult's Mw formed with no concentration entered? Its `no_concentration`
    scale gate (`SampleResult.scale_notes`, the one reader of the scale flags), so a
    hand-entered Mw, never on an arbitrary scale, never is. Such an Mw is off by its own
    sample's concentration, a factor no other sample shares: THE trigger of every
    cross-sample verdict a missing concentration fails (`_exponent_verdict`,
    `_factor_verdict`). A calibration or dn/dc factor common to every point is not one."""
    return has_note(res.scale_notes(), 'no_concentration')


def _mw_left_out_note(res) -> Tuple[Note, ...]:
    """The `mw_left_out` record a scaling or architecture readout names a fraction by: its
    stored Mw is a number read off a non-positive intercept, which its note names, so
    `SampleResult.computable_mw` leaves it out whatever its sign (a Berry 1/a² is
    positive). Empty for every other fraction, one with no Mw among them, whose count
    alone says it was left out."""
    mw = res.effective_mw()
    if (mw is not None and math.isfinite(mw)
            and mw_off_nonpositive_intercept(res, RESULT_VALUE_FIELDS['mw'])):
        return (Note('mw_left_out'),)
    return ()


# One point entering a cross-sample verdict: its SampleResult, the wavelength each of its
# values was measured at (`_CrossSample._scale_state_wavelengths`) and its label.
_Entered = Tuple[Any, Dict[str, Any], str]


def _on_different_scales(entered: Sequence[_Entered], quantity: str) -> bool:
    """Do the points entering one cross-sample verdict carry different scale states?
    `entered` holds each point's SampleResult with, for each value it can plot, the
    wavelength that value was measured at, in its identity form, or that value's own
    unknown (`_CrossSample._scale_state_wavelengths`, keyed `mw` and `y` as
    `_plotted_scale_notes` lifts the Mw's and the A2's gates), and the point's label. A
    point's state is the set of
    scale gates of the values it plots on a `quantity`-vs-Mw axis pair
    (`_plotted_scale_notes`: its Mw's always, its A2's on the 'a2' axis), each gate paired
    with its value's wavelength, so a value carries a wavelength only beside a gate. More
    than one distinct state fails: one point's calibration or dn/dc factor is then not the
    others', so it moves that point alone in log Mw (or log A2). The factor a gate stands
    for is also each wavelength's own, since a missing k_c is each laser's and the optical
    constant K goes as dn/dc squared over the wavelength to the fourth, so two
    uncalibrated values measured at two wavelengths differ. A gate missing on every point
    at one wavelength is taken as common, and a hand-entered Mw carries no gate and so no
    wavelength. A value that records no wavelength (its source sample had no SLS series
    when it was stored, or a session saved before the record) carries its own
    unknown, so it matches neither a known wavelength nor any other value's unknown. A
    missing concentration is left out of the gates, since it is a factor unique to each
    point whatever the others carry, failed by its own rule (`_mw_lacks_concentration`).
    THE comparison every exponent and branching-factor verdict makes (`_exponent_verdict`,
    `_factor_verdict`)."""
    states = {frozenset((n.code, n.about, wavelengths[n.about[0]])
                        for n in _plotted_scale_notes(res, quantity)
                        if n.code != 'no_concentration')
              for res, wavelengths, _label in entered}
    return len(states) > 1


def _flagged_points(entered: Sequence[_Entered], quantity: str) -> Tuple[str, ...]:
    """The label of each point in `entered` that read a flagged input (`_input_flagged`):
    its Mw, or its value on the `quantity` axis ('rg', 'rh' or 'a2'). One per point."""
    return tuple(label for res, _wavelengths, label in entered
                 if _input_flagged(res, 'mw') or _input_flagged(res, quantity))


def _exponent_verdict(fit, named: Sequence[str], entered: Sequence[_Entered],
                      quantity: str):
    """`fit`, a `fit_power_law` result, with its exponent's verdict over the points it
    fitted, `entered` those points on the `quantity` axis (`_Entered`):
    `named` is the label of each fitted point whose Mw `_mw_lacks_concentration`. Any one
    fails the exponent (`exponent_reliable`), one `exponent_no_concentration` note about it
    naming those points; so do points whose scale states differ (`_on_different_scales`:
    their scale gates, or beside a gate the wavelengths their values were measured at), one
    `exponent_mixed_scale` note naming none, since the plot's arbitrary-scale lines name
    each point and its gate. So does a fitted point that read a flagged input, its Mw or
    its value on the axis (`_flagged_points`), one `inputs_flagged` note counting those
    points and naming them. A line with fewer than two points at distinct Mw fitted no
    exponent, which its `fit_valid` and its `too_few_samples` note say, so nothing is
    failed there. The scaling plots and both linear reference laws read it."""
    named = tuple(named) if fit.fit_valid else ()
    mixed = fit.fit_valid and _on_different_scales(entered, quantity)
    flagged = _flagged_points(entered, quantity) if fit.fit_valid else ()
    # The blank is each point's own Mw verdict, which `flagged` reads.
    reliable = sls_engine.compose_reliability(blank_measured=True,
                                              concentration_supplied=not named,
                                              method=(not mixed, not flagged))
    notes = _relayed_notes([(label, (Note('exponent_no_concentration', ('exponent',)),))
                            for label in named])
    if mixed:
        notes += (Note('exponent_mixed_scale', ('exponent',)),)
    notes += _formed_inputs_note('exponent', 'points', flagged, len(entered))
    return replace(fit, exponent_reliable=reliable, notes=fit.notes + notes)


def _factor_verdict(res, factor: str, named: Sequence[str], entered: Sequence[_Entered]):
    """A branching factor's result, g's (`factor` 'g') or h's ('h'), with its verdict:
    `named` is the label of each sample whose Mw `_mw_lacks_concentration`, the branched
    point's own or one its linear reference law was fitted over, and `entered` those same
    points, the branched ones and the law's (`_Entered`).
    Any one named fails it (`g_reliable` or `h_reliable`), one
    `contraction_no_concentration` note about the factor naming those samples; so do
    points whose scale states differ (`_on_different_scales`: their scale gates, or beside
    a gate the wavelengths their values were measured at), one `contraction_mixed_scale`
    note naming none. So does a point that read a flagged input, its Mw or its radius
    (`_flagged_points`), the reference law's and the branched one alike, one
    `inputs_flagged` note counting those points and naming them; the law's own
    `exponent_reliable` is never read. Its arm number is a function of it, so a
    precondition that fails the factor fails the arm number too:
    `effective_arms_reliable` is False where the factor's verdict is, beside its own
    cause (a g or h above 1), and each such note fails it. The branching density, a
    reading of the same g, carries no verdict of its own and is read under the arm
    number's."""
    quantity = 'rg' if factor == 'g' else 'rh'
    mixed = _on_different_scales(entered, quantity)
    flagged = _flagged_points(entered, quantity)
    # The blank is each point's own Mw verdict, which `flagged` reads.
    reliable = sls_engine.compose_reliability(blank_measured=True,
                                              concentration_supplied=not named,
                                              method=(not mixed, not flagged))
    notes = _relayed_notes([(label, (Note('contraction_no_concentration', (factor,),
                                          {'factor': factor}),))
                            for label in named])
    if mixed:
        notes += (Note('contraction_mixed_scale', (factor,), {'factor': factor}),)
    notes += _formed_inputs_note(factor, 'points', flagged, len(entered))
    return replace(res, **{f'{factor}_reliable': reliable},
                   effective_arms_reliable=res.effective_arms_reliable and reliable,
                   notes=res.notes + notes)


def _one_radius_pm(entered: Sequence[_Entered], quantity: str) -> Tuple[Dict[str, Any], bool]:
    """What a branching factor's engine call is handed of the ± of the branched radius it
    is read from, `quantity` 'rg' or 'rh', and whether that radius carries a range:
    `entered` holds each branched fraction at the Mw (`_Entered`). Beside
    two or more fractions their spread is the ±, so nothing is handed. One fraction hands
    its stored ± as stored, with its basis pair (`core.notes.basis_pair`) and its
    estimator, as `compute_sample_rho` copies a radius's; one whose ± is a profile range
    (`SampleResult.holds_range`) hands none, and the caller names the factor's absent ±
    for the range."""
    if len(entered) != 1:
        return {}, False
    res = entered[0][0]
    if res.holds_range(quantity):
        return {}, True
    prefix = f'{quantity}_branched_'
    return {prefix + 'se': getattr(res, f'{quantity}_se', None),
            prefix + 'basis': basis_pair(res, f'{quantity}_se'),
            prefix + 'n_max': basis_n_max(res, f'{quantity}_se'),
            prefix + 'estimator': getattr(res, f'{quantity}_se_estimator', None)}, False


def _dls_rh_promotable(result, rh_field: str = 'rh_nm') -> bool:
    """Whether a DLS Rh may be the PASSIVE default (and a replicate average written):
    a flag WARNS, it does not withhold -- the flag-not-refuse rule of CLAUDE.md
    invariant 4. A precondition the fit names (a PDI past the cumulant's validity, an
    undecayed lag window) travels on the
    label through `_flag_suffix` and the value promotes; only a precondition that leaves
    the number UNUSABLE blocks it -- a non-finite Rh (no viscosity, a failed fit) or one
    outside the technique's own size range (the ISO ceiling, the size floor), read
    with the engine's one size check so the two never drift. This helper is that value
    half; the distribution-peak candidates (`Controller.dls_rh_candidates`) keep three cases
    of their own beside it, at their site: a lobe whose maximum is the grid's end node, the
    inversion's form of a number outside the range its fit covers; a peak below its fit's
    amplitude floor, which fails the requirement for evaluating a mode's contribution that
    the floor applies; and every peak of a CONTIN fit whose alpha selection is flagged, a
    regularization choice the fit itself names. Each is offered on its label and never
    silently chosen. A peak flagged for any other cause promotes with its flag, as the
    cumulant does."""
    return _rh_value_promotable(getattr(result, rh_field, None))


def _no_fall_through(cands) -> None:
    """Take one quantity's tier-2 candidates out of the passive default whenever any of its
    candidates with a finite value sits at tier 3, auto-selectable or not, so a quantity
    whose tier-3 values are all withheld has no passive value rather than a
    single-concentration one. The rule's home: `Controller._sls_rg_candidates_uncached`'s
    docstring. Applied to the full list, form-factor candidates included; no label text,
    since a label says what a value is, not how the default treats it."""
    if any(c.tier == 3 and c.value is not None and math.isfinite(c.value) for c in cands):
        for c in cands:
            if c.tier == 2:
                c.auto_selectable = False


def _scale_causes_of(c) -> FrozenSet[str]:
    """The scale causes a candidate's value carries, read off its three flags (the causes
    `is_arbitrary_scale` reads): each flag that is False names one; True or None (no
    verdict) names none."""
    return frozenset(name for name, flag in (
        ('calibration', c.calibrated), ('dn_dc', c.dn_dc_supplied),
        ('concentration', c.concentration_supplied)) if flag is False)


def _fewer_scale_causes_first(cands) -> None:
    """Take a candidate out of the passive default whenever an auto-selectable candidate of
    its tier with a finite value carries a strict subset of its scale causes
    (`_scale_causes_of`). R² cannot choose between the two, since it does not move when the
    ordinate is multiplied by a constant, so the choice would fall to noise or load order.
    So a value on a known scale outranks every arbitrary one, and a value off only by a
    factor every series shares (a calibration, a dn/dc) outranks one also off by its own
    missing concentration. Every cause alike; the candidate stays offered, its scale on its
    label, and one no other undercuts keeps the default. The rule's home:
    `Controller._sls_rg_candidates_uncached`'s docstring."""
    peers = [(c.tier, _scale_causes_of(c)) for c in cands
             if c.auto_selectable and c.value is not None and math.isfinite(c.value)]
    for c in cands:
        mine = _scale_causes_of(c)
        if mine and any(tier == c.tier and theirs < mine for tier, theirs in peers):
            c.auto_selectable = False


class _CrossSample:
    """`Controller`'s Cross-Sample candidates, picks, ρ and plots: a mixin with no
    `__init__` and no state of its own."""

    # ----------------------------------------------------------------------
    # Cross-sample: rho = Rg/Rh (Rh source selection)
    # ----------------------------------------------------------------------
    # Rg flows into the SampleResult from the SLS Zimm/Berry run (thermodynamic).
    # Rh has several possible DLS sources, so it is chosen from candidates: the
    # default is a labeled, deterministic pick (most-extrapolated first), and the
    # GUI can override it or accept a hand-entered value. See ResultCandidate /
    # select_default_candidate in analysis.utilities for the selection contract.

    def default_candidate(self, candidates: Sequence[ResultCandidate]) -> Optional[ResultCandidate]:
        """The candidate the deterministic default rule picks, or None if none is eligible."""
        return select_default_candidate(candidates)

    def candidates_for(self, quantity: str, sample_id: str,
                       fraction: Optional[str] = None) -> List[ResultCandidate]:
        """The candidates Cross-Sample lists for `quantity` ('mw', 'rg', 'a2' or 'rh') of
        (sample, fraction): THE one map from a quantity to its builder
        (`sls_mw_candidates`, `sls_rg_candidates`, `sls_a2_candidates`,
        `dls_rh_candidates`)."""
        builder = {'rh': self.dls_rh_candidates, 'mw': self.sls_mw_candidates,
                   'rg': self.sls_rg_candidates, 'a2': self.sls_a2_candidates}[quantity]
        return builder(sample_id, fraction)

    # ---- a pick whose source has moved: current, out of date or no longer listed ----
    def pick_state(self, sample_id: str, fraction: Optional[str],
                   quantity: str) -> Optional[str]:
        """Whether the user's pick of `quantity` on (sample, fraction) still holds what its
        source gives: 'current' when the list Cross-Sample shows (`candidates_for`) holds
        its key (`result_key_matches`) with its value and its verdict, the failed checks
        behind its flag (`_verdict_codes`, read off the notes stored with the pick and off
        the candidate's alike, never off a label); 'out_of_date' when the list holds its
        key with another value or another verdict; 'unlisted' when the list does not hold
        its key, save a value `load_session` read whose source a reload leaves unlisted
        until its fit runs again, its inputs unchanged since the load (`_held_since_load`),
        which reads 'current'. None for a value that is not a pick or holds no number (None or non-finite).

        Computed when asked, never stored or saved: a pick changes only on a Run of its
        source or the user's own pick (`SampleResult`'s docstring), and this reads it
        against what is current without moving it, or any value formed from it."""
        sample = self.workspace.samples.get(sample_id)
        r = None if sample is None else sample.fraction_results.get(fraction)
        field = RESULT_VALUE_FIELDS[quantity]
        if r is None or getattr(r, f'{quantity}_source') != 'picked':
            return None
        value = getattr(r, field)
        if absent(value):
            return None
        listed = [c for c in self.candidates_for(quantity, sample_id, fraction)
                  if result_key_matches(r, quantity, c.kind, c.source_id)]
        if not listed:
            return ('current' if self._held_since_load(sample_id, fraction, quantity)
                    else 'unlisted')
        verdict = _verdict_codes(r, field)
        if any(c.value == value and _verdict_codes(c.notes, 'value') == verdict
               for c in listed):
            return 'current'
        return 'out_of_date'

    def pick_marks(self, sample_id: str, fraction: Optional[str]) -> Tuple[Note, ...]:
        """The marks of (sample, fraction)'s picks that no longer hold what their source
        gives (`pick_state`), one note about each such value's field: `pick_out_of_date` or
        `pick_unlisted`, its `fix` the act that updates it (`_pick_fix`). What
        Cross-Sample's source block shows beside the notes the values carry; () when every
        pick is current. Computed when shown, never stored on the result or saved."""
        sample = self.workspace.samples.get(sample_id)
        r = None if sample is None else sample.fraction_results.get(fraction)
        out: List[Note] = []
        for q in RESULT_QUANTITIES:
            state = self.pick_state(sample_id, fraction, q)
            if state not in ('out_of_date', 'unlisted'):
                continue
            about = (RESULT_VALUE_FIELDS[q],)
            fix = self._pick_fix(sample_id, fraction, q, getattr(r, f'{q}_kind'),
                                 getattr(r, f'{q}_source_id'))
            out.append(Note('pick_out_of_date', about, {'fix': fix})
                       if state == 'out_of_date'
                       else Note('pick_unlisted', about, {'fix': fix}))
        return tuple(out)

    def _pick_fix(self, sample_id: str, fraction: Optional[str], quantity: str,
                  kind, source_id) -> str:
        """The act that updates a pick of the key (`kind`, `source_id`): the Run that
        refreshes it as a noun phrase in the program's words (`_PICK_RUN_WORDS`, filled by
        `_pick_run_fields`), or "only a new pick" where no Run refreshes it. THE one
        composition of a pick mark's words."""
        words = _PICK_RUN_WORDS.get(kind) if isinstance(kind, str) else None
        fields = (None if words is None or not isinstance(source_id, str)
                  or _SIBLING_MARK in source_id
                  else self._pick_run_fields(sample_id, fraction, quantity, kind, source_id))
        return _ONLY_A_NEW_PICK if fields is None else words.format(**fields)

    def _pick_run_fields(self, sample_id: str, fraction: Optional[str], quantity: str,
                         kind: str, source_id: str) -> Optional[Dict[str, str]]:
        """The parts of the key (`kind`, `source_id`) its `_PICK_RUN_WORDS` template names,
        or None when its kind's Run never lists that key, so no Run refreshes the pick: a
        Zimm or Berry key other than its own; a Debye, Guinier or mode's amplitude-Guinier
        key naming a series the fits no longer read at its concentration, or of an older
        session's form, which no Run writes
        (`_per_series_source_id`, `_mode_guinier_source_id`); a shape zone keyed by its
        parameters (`_ff_source_id`); a cumulant re-fitted at the Settings order (a bare
        run id); a distribution peak's older form; a run or a mode's recorded set the
        workspace no longer holds; a line re-derived at one concentration or angle; a mode
        family the map no longer holds (`_mode_family_rows`)."""
        def run_name(item_id):
            lm = self.workspace.measurements.get(item_id)
            return None if lm is None else measurement_name(lm)

        if kind in (extrapolation_result_key(m)[0] for m in _TIER3_METHOD_ORDER):
            return {} if (kind, source_id) in [
                extrapolation_result_key(m) for m in _TIER3_METHOD_ORDER] else None
        if kind in ('sls_debye', 'sls_guinier'):
            # A key in the form the builders mint (the Mw's with the kind, the Rg's with
            # the method), naming the series the fits read at its key. That series is read
            # off the committed series and the mask (`sls_series_read_at`), never off the
            # Rayleigh ratios, which a sample with no blank cannot build.
            stem = kind if quantity == 'mw' else kind[len('sls_'):]
            selection = _source_selection(kind, source_id)
            if len(selection.item_ids) != 1:
                return None
            (item_id,) = selection.item_ids
            series = _series_key(selection.concentration, item_id)
            if (_per_series_source_id(stem, series, item_id) != source_id
                    or self.sls_series_read_at(sample_id, fraction, series) != item_id):
                return None
            return {'at': (f'for {run_name(item_id)}' if isinstance(series, SeriesId)
                           else f'at {_fmt_conc(series)}')}
        if kind.startswith('sls_ff_'):
            return {} if source_id == kind[len('sls_'):] else None
        if kind == _LADDER_KIND:
            # `ladder@<angle>`, the one spelling `_ladder_source_id` has ever written.
            angle = _source_selection(kind, source_id).angle
            return None if angle is None else {'angle': _fmt_deg(angle)}
        if kind == 'sls_mode_guinier':
            fields = _mode_guinier_source_fields(source_id)
            if fields is None:
                return None
            set_id, mode, ckey, item_id = fields
            held = any(rset.set_id == set_id
                       for rset in self.mode_sets.get((sample_id, fraction), []))
            try:
                conc = float(ckey)
            except ValueError:
                conc = None
            # The key names the series the partition reads there, as a Debye or Guinier
            # key does; the concentration-only form an older session stored names none.
            read = (conc is not None and item_id is not None
                    and self.sls_series_read_at(sample_id, fraction, conc) == item_id)
            return {'mode': mode, 'conc': _fmt_conc(conc)} if held and read else None
        if kind == 'dls_cumulant':
            runs = _source_selection(kind, source_id).item_ids
            name = (run_name(runs[0]) if runs and _is_stored_fit_source_id(source_id)
                    else None)
            return None if name is None else {'run': name}
        if kind == 'dls_distribution_peak':
            method, _at, rest = source_id.partition('@')
            runs = _source_selection(kind, source_id).item_ids
            name = run_name(runs[0]) if runs and '#rh' in rest else None
            return None if name is None else {'method': method.upper(), 'run': name}
        if kind in ('dls_gamma_q2', 'dls_conc_extrap'):
            pooled = kind[len('dls_'):]
            for line in RATE_LINES:
                try:
                    key = pooled_rh_key(pooled, line)
                except ValueError:          # a line the kind has no switch for
                    continue
                if key == (kind, source_id):
                    return {'line': _pick_words_line(line)}
            return None
        if kind == 'dls_mode_family':
            # A family the map holds, in the line the key names, whichever line the map
            # fits in now: the Mode Map Run in that line rewrites its row and refreshes the
            # pick (`run_mode_map`), as the pooled line's Run in the key's line does.
            line = self._mode_family_rows(sample_id, fraction).get(source_id)
            return None if line is None else {'line': _pick_words_line(line)}
        return {}

    def dls_rh_candidates(self, sample_id: str,
                          fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available DLS-derived Rh values for a sample/fraction, each with provenance:
        the sample's own (memoized by `_dls_cached` under `dls_run_signature` — see
        `_dls_rh_candidates_uncached` for the computation), then those of every other
        sample of its material (`_sibling_candidates`)."""
        # A new list, so a caller sorting/filtering in place can't poison the memo — the
        # load-bearing "cache never changes a result" rule (mirrors sls_rg_candidates).
        return (list(self._own_dls_rh_candidates(sample_id, fraction))
                + self._sibling_candidates(sample_id, fraction,
                                           self._own_dls_rh_candidates))

    def _own_dls_rh_candidates(self, sample_id: str,
                               fraction: Optional[str]) -> List[ResultCandidate]:
        """The sample's own Rh candidates, memoized (`_dls_cached`); never mutated."""
        return self._dls_cached(
            sample_id, fraction,
            lambda: self._dls_rh_candidates_uncached(sample_id, fraction))

    def _material_siblings(self, sample_id: str) -> List[str]:
        """Every other sample of `sample_id`'s material, in creation order: the same
        committed polymer, solvent and nominal temperature, compared through
        `core.workspace.sample_group_key` with the wavelength left out of both sides, so
        at any wavelength, its own included (a deliberate split's). Empty for an unknown
        sample."""
        s = self.workspace.samples.get(sample_id)
        if s is None:
            return []
        want = sample_group_key(s.polymer_name, s.solvent_name, s.temperature_K, None)
        return [sid for sid, other in self.workspace.samples.items()
                if sid != sample_id and sample_group_key(
                    other.polymer_name, other.solvent_name, other.temperature_K,
                    None) == want]

    def _sibling_candidates(self, sample_id: str, fraction: Optional[str],
                            own: Callable[[str, Optional[str]], List[ResultCandidate]]
                            ) -> List[ResultCandidate]:
        """The candidates every other sample of `sample_id`'s material offers for one
        quantity at `fraction` (`_material_siblings`), each read through `own`, that
        sample's own memoized builder, and copied with its label ending "— from <that
        sample's display name>", its key prefixed by that sample's id
        (`_sibling_source_id`) and `auto_selectable` False.

        Never the passive default: a value measured on another sample is the user's
        choice to pair with this one, so the default picker
        (`analysis.utilities.select_default_candidate`) skips every one. Built outside
        this sample's memo, whose key is this sample's signature alone: each call reads
        the other sample's own memo under its own signature, so a Run or an edit of that
        sample is offered as it stands, never a stale copy. A pick of one stores like any
        pick, its key naming the other sample; no Run of either sample refreshes it, so it
        lasts until the user picks again, a Run of the holding sample writes its own value
        (after the confirm naming the picks it replaces), or a Settings switch clears it."""
        out: List[ResultCandidate] = []
        for sid in self._material_siblings(sample_id):
            name = sample_display_name(self.workspace.samples[sid])
            for c in own(sid, fraction):
                out.append(replace(c, label=f'{c.label} — from {name}',
                                   source_id=_sibling_source_id(sid, c.source_id),
                                   auto_selectable=False))
        return out

    def _stored_run_rh_candidate(self, kind: str, sample_id: str,
                                 fraction: Optional[str], *,
                                 rederive: bool = False,
                                 no_value: bool = False) -> Optional[ResultCandidate]:
        """The Rh candidate of the user's stored `kind` run ('gamma_q2' | 'conc_extrap')
        for (sample, fraction), "as run in the DLS tab", or None when no fresh run is
        stored (`_stored_dls_run`) or its Rh is not finite. With `rederive` (the Rh
        builder), a missing or stale result gives way to the Run's own line fitted again
        from the inputs it read, while they are fresh (`_recipe_dls_run`): the run a
        reload or a Settings round trip took from the store, listed as the stored one is.
        THE one computation behind the Rh builder's tier-2 / tier-3 run candidate and
        the value the Run writes onto the sample (`run_gamma_q2`,
        `run_concentration_extrapolation`), which reads the stored result alone and fits
        nothing, so the Run may call it on the worker thread; the candidate is built by
        `_pooled_run_rh_candidate` either way, its `no_value` passed through. A run whose
        fitted runs are all VH-tagged (`_runs_polarization`) gives None whatever
        `no_value` says: depolarized rates offer no Rh, the rule the builder's VH exclusion
        and the Mode Map's VH families follow."""
        if kind in POOLED_LINE_KINDS:
            res = self._stored_dls_run(kind, sample_id, fraction)
            if res is not None:
                fitted = self._stored_run_measurements(kind, sample_id, fraction)
            else:
                run = self._recipe_dls_run(kind, sample_id, fraction) if rederive else None
                if run is None:
                    return None
                res, fitted = run
            if self._runs_polarization(fitted) == 'VH':
                return None
            return self._pooled_run_rh_candidate(kind, res, fitted, no_value=no_value)
        raise ValueError(f"kind must be 'gamma_q2' or 'conc_extrap', got {kind!r}.")

    @staticmethod
    def _pooled_run_rh_candidate(kind: str, res,
                                 fitted: Sequence[LoadedMeasurement], *,
                                 no_value: bool = False) -> Optional[ResultCandidate]:
        """The Rh candidate of a user's `kind` run ('gamma_q2', else 'conc_extrap', the
        caller's check), `res`, over the measurements it fitted, "as run in the DLS tab"
        (`gamma_q2@run` / `conc_extrap@run`; a free-intercept Γ-vs-q² Run's key and label
        name its line, `pooled_rh_key`, `rate_line_clause`), or None when its Rh is not
        finite: one label,
        one mixed-set and beside-its-sources rule, one flag treatment for the stored run
        and for its line re-derived from its inputs. With `no_value` (the Run's own
        write, never the builder, which lists no NaN), a non-finite Rh gives the no-value
        bundle instead of None: the same label, notes and key, the value NaN and no ±.

        The run is the user's: offered as run, including a set that pooled several
        concentrations into one q² line (Γ vs q²) or several angles into one D-vs-c line,
        since the fit does not police the ticks. The PASSIVE default keeps the partition
        the builder's re-derivation enforces: such a run is offered, never silently
        chosen, its label stating the count and not the rule
        (`_sls_rg_candidates_uncached`'s docstring); so is a run that pooled a replicate
        average beside its own sources."""
        beside = bool(_averages_beside_their_sources(list(fitted)))
        if kind == 'gamma_q2':
            if not (no_value or np.isfinite(res.rh_nm)):
                return None
            concs = {(round_concentration_for_identity(c) if c is not None else None)
                     for c in (lm.committed_params.get('concentration_g_per_mL')
                               for lm in fitted)}
            mixed = len(concs) > 1
            n_fit = res.n_angles_fitted          # the angles fitted, its one home
            r2 = float(res.r_squared)
            se_basis, se_n = basis_pair(res, 'rh_se')
            se_n_max = basis_n_max(res, 'rh_se')
            # The line the Run read D from: named on the label in the Summary row's own
            # words, and keyed apart, so a pick of one position is another source.
            return ResultCandidate(
                value=float(res.rh_nm),
                label=(f"Γ vs q² → q→0 over {n_fit} angles"
                       + (f" at {len(concs)} concentrations" if mixed else '')
                       + (" with a replicate average beside its own sources"
                          if beside else '')
                       + f"{rate_line_clause(res.line)}, as run in the DLS tab "
                       f"(apparent, R² = {_fmt_r2(r2)})"
                       f"{_flag_suffix(res, _GAMMA_Q2_FLAGS)}"),
                kind=pooled_rh_key('gamma_q2', res.line)[0], is_apparent=True, tier=2,
                quality=(r2 if np.isfinite(r2) else None), quality_kind='r_squared',
                source_id=pooled_rh_key('gamma_q2', res.line)[1],
                value_se=(unc.se_or_none(getattr(res, 'rh_se', None))
                          if np.isfinite(res.rh_nm) else None),
                value_se_estimator=getattr(res, 'se_estimator', None),
                value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
                notes=_flag_notes(res, _GAMMA_Q2_FLAGS, pm='rh_se'),
                auto_selectable=_dls_rh_promotable(res) and not mixed and not beside,
                fit_inputs=_pooled_fit_inputs(res))
        if not (no_value or np.isfinite(res.rh0_nm)):
            return None
        n_angles = int(sls_engine.angle_levels(
            [a for a in (lm.committed_params.get('angle_deg') for lm in fitted)
             if a is not None]).size)
        mixed = n_angles > 1
        r2 = float(res.r_squared)
        se_basis, se_n = basis_pair(res, 'rh0_se')
        se_n_max = basis_n_max(res, 'rh0_se')
        return ResultCandidate(
            value=float(res.rh0_nm),
            label=(f"D vs c → c→0 over {res.n_concentrations} concentrations"
                   + (f" at {n_angles} angles" if mixed else '')
                   + (" with a replicate average beside its own sources"
                      if beside else '')
                   + f", as run in the DLS tab "
                   f"({'apparent' if res.is_apparent else 'thermodynamic'}, "
                   f"R² = {_fmt_r2(r2)})"
                   f"{_flag_suffix(res)}"),
            kind=pooled_rh_key('conc_extrap')[0], is_apparent=bool(res.is_apparent), tier=3,
            quality=(r2 if np.isfinite(r2) else None), quality_kind='r_squared',
            source_id=pooled_rh_key('conc_extrap')[1],
            value_se=(unc.se_or_none(getattr(res, 'rh0_se', None))
                      if np.isfinite(res.rh0_nm) else None),
            value_se_estimator=getattr(res, 'se_estimator', None),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            notes=_flag_notes(res, 'rh_reliable', pm='rh0_se'),
            auto_selectable=(_dls_rh_promotable(res, 'rh0_nm') and not mixed
                             and not beside),
            fit_inputs=_pooled_fit_inputs(res))

    # ---- what a replicate-average or mode-family Table 2 row was computed from ----
    def _run_input_digests(self, item_ids, source: Optional[str] = None) -> Dict[str, str]:
        """Each run's inputs now, one digest per run, by item id, through
        `DlsRunInputs.digest`, the form a session file can hold: its entry of the values a
        fit reads (`_fit_input_signature`). For a Mode Map extracted by an inversion
        (`source` in `INVERSION_METHODS`) it is the signature that run's own inversion by
        that method is stamped with (`_distribution_input_signature`), which adds the
        distribution seeds the program seeds such an extraction with: the Settings, which a
        tab's own fields can outrank, so a change to one of them moves the map's record as it
        moves the run's distribution fit. Under None or the parametric 'double' source the
        record holds no Setting, though a double-exponential extraction reads the skipped
        channels. A run the workspace no longer holds is signed as gone. Kept per run so a
        record taken over several runs can be narrowed to some of them later. Raises
        ValueError where the seed home refuses a Settings value."""
        if source in INVERSION_METHODS:
            return {iid: DlsRunInputs.digest(self._distribution_input_signature(iid, source))
                    for iid in sorted(set(item_ids))}
        return {entry[0]: DlsRunInputs.digest(entry)
                for entry in self._fit_input_signature(item_ids)}

    def _family_map_source(self, sample_id: str, fraction: Optional[str]) -> Optional[str]:
        """The extraction source the (sample, fraction)'s mode-family rows are compared
        under: the one its picks record (`ModeMapPicks.source_method`), which a session
        saves, so it holds after a reopen, where the map itself is gone. None where no picks
        are held, under which no seed is compared."""
        picks = self.mode_picks.get((sample_id, fraction))
        return None if picks is None else picks.source_method

    def _rh_row_stamp(self, item_ids, digests=None,
                      source: Optional[str] = None) -> Tuple[Tuple[str, ...], str]:
        """The stamp a 'replicate_avg' or 'mode_family' Table 2 row records,
        `(stamp_runs, stamp_digest)`: the runs, sorted, and one digest over their per-run
        digests (`_run_input_digests` under `source`, a mode family's map's), taken now, or
        read off `digests` where the caller holds them from the moment the row's inputs
        were read (a mode map's, at its Run). A run that `digests` lacks enters as
        unsigned, so the row reads as stale. Raises ValueError where the seed home refuses
        a Settings value."""
        runs = tuple(sorted(set(item_ids)))
        if digests is None:
            digests = self._run_input_digests(runs, source)
        return runs, DlsRunInputs.digest(tuple((iid, digests.get(iid)) for iid in runs))

    def _stored_rh_row(self, row: SampleRhRow) -> Optional[SampleRhRow]:
        """A replicate-average or mode-family Table 2 row while it is FRESH -- its stamp
        still equals what the same runs give now -- else None. A mode family's runs are
        read under its map's source (`_family_map_source`), so a distribution Setting a
        CONTIN or NNLS extraction is seeded with, moved, withdraws it as it withdraws the
        same runs' peaks. A
        row holding no stamp reads as stale, in memory and after a save and reopen: one
        saved before rows recorded what they were computed from, and one a mode-family fit
        wrote while its runs' inputs differed from its map's. So does a Settings value the
        seed home refuses. A stale row stays in Table 2; only the Rh builder stops offering
        it until its average or its Mode Map is Run again. The `_stored_distribution_fit`
        shape, for a row."""
        if not (row.stamp_runs and row.stamp_digest):
            return None
        source = (self._family_map_source(row.sample_id, row.fraction)
                  if row.source_kind == 'mode_family' else None)
        try:
            now = self._rh_row_stamp(row.stamp_runs, source=source)[1]
        except ValueError:
            return None
        return row if now == row.stamp_digest else None

    @staticmethod
    def _mode_family_rh_candidate(row: SampleRhRow, *,
                                  no_value: bool = False) -> Optional[ResultCandidate]:
        """The Rh candidate of one mode family's durable Table 2 row, or None when its Rh
        is not finite. THE one computation behind the Rh builder's mode-family candidate
        and the value a Mode Map Run refreshes a pick of that row to (`run_mode_map`). It
        reads the row alone. With `no_value` (the Run's refresh, never the builder), a
        row with no finite Rh gives the no-value bundle instead of None: the same label,
        its cause among the row's notes, the value NaN and no ±.

        Apparent AND mode-resolved -- one relaxation mode's size, not the sample's -- so it
        is OFFERED, never auto-selected: flags travel with the value (the row's notes on
        the label through `_row_suffix`, the Γ-vs-q² candidates' clauses), an average
        fitted beside its own sources is named as the pooled lines' stored-run labels name
        it, and the pick is the user's."""
        finite = row.rh_nm is not None and bool(np.isfinite(row.rh_nm))
        if not (finite or no_value):
            return None
        return ResultCandidate(
            value=float(row.rh_nm) if finite else float('nan'),
            label=(f'{row.from_label}'
                   + (' with a replicate average beside its own sources'
                      if has_note(row, 'average_beside_sources') else '')
                   + f' — apparent, mode-resolved{_row_suffix(row)}'),
            kind='dls_mode_family', is_apparent=True, tier=1,
            source_id=row.source_set,
            value_se=unc.se_or_none(row.rh_se) if finite else None,
            value_se_estimator=row.se_estimator,
            value_se_basis=row.rh_se_basis, value_se_n=row.rh_se_n,
            notes=_replicate_rh_notes(row),
            auto_selectable=False, fit_inputs=dict(row.fit_inputs))

    @staticmethod
    def _cumulant_rh_candidate(lm: LoadedMeasurement, res, source_id: str, *,
                               no_value: bool = False) -> Optional[ResultCandidate]:
        """The tier-1 Rh candidate of one run's cumulant fit `res`, under `source_id`:
        the user's own Correlogram fit (`_stored_fit_source_id`, labelled as theirs) or
        the builder's re-fit at the Settings order (the bare item id); None when its Rh
        is not finite. THE one computation behind the Rh builder's tier-1 candidate and
        the value a Correlogram Run refreshes a pick of its own fit to (`run_cumulants`).
        With `no_value` (that refresh, never the builder), a non-finite Rh gives the
        no-value bundle instead of None: the same label, its cause among the notes, the
        value NaN. A single correlogram carries no ± (invariant 8), its `no_pm` record
        saying so beside a finite value.

        A flagged Rh carries its flag onto the label (`_flag_suffix`) and still promotes
        -- a flag warns, it does not withhold (CLAUDE.md invariant 4); only
        an UNUSABLE number, outside the technique's size range, is offered but never
        silently chosen (`_dls_rh_promotable`)."""
        if not (no_value or np.isfinite(res.rh_nm)):
            return None
        p = lm.committed_params
        how = 'as fitted in the DLS tab, ' if _is_stored_fit_source_id(source_id) else ''
        return ResultCandidate(
            value=float(res.rh_nm),
            label=(f"Cumulant Rh at {_fmt_deg(p.get('angle_deg'))}, "
                   f"{_fmt_conc(p.get('concentration_g_per_mL'))} "
                   f"({how}apparent, single angle){_flag_suffix(res)}"),
            kind='dls_cumulant', is_apparent=True, tier=1,
            quality=(-float(res.rms_error) if np.isfinite(res.rms_error) else None),
            quality_kind='neg_rms', source_id=source_id,
            notes=(_flag_notes(res, 'rh_reliable')
                   + _candidate_no_pm(float(res.rh_nm), 'one_correlogram')),
            auto_selectable=_dls_rh_promotable(res), fit_inputs=_fit_inputs(res))

    def _distribution_peak_rh_candidates(self, item_id: str, method: str,
                                         res) -> List[ResultCandidate]:
        """The Rh candidates of one stored `method` inversion `res` of `item_id`, one per
        resolved peak with a finite position: THE one computation behind the Rh builder's
        peak candidates and the values a Distribution Run refreshes a pick of its own
        fit's peaks to (`run_distribution`). [] when the peak scan refuses the fit (a
        failed, seed-shaped fit can never become a ρ source).

        A peak is keyed by the Rh of its lobe's maximum grid point, every digit
        (`{method}@{item_id}#rh{repr}`), never by its place in the scan: the same grid
        mints the same point bit for bit, so a new or vanished lobe elsewhere leaves the
        key on its lobe. A re-fit that merges the lobe with a neighbour while keeping its
        highest grid point lists the key on the merged lobe, which a Run's refresh then
        takes, as the plot the user re-ran shows. A grid that no longer holds the peak's
        highest grid point, or a maximum moved to another point, makes the key name no
        candidate, so a pick of it is kept and named (`picks_a_run_unlisted`)."""
        dist = getattr(res, 'distribution', res)   # ContinResult wraps it; NNLS is bare
        try:
            peaks = dls_engine.find_distribution_peaks(dist)
        except Exception:  # noqa: BLE001 — candidate isolation
            return []
        # A CONTIN fit whose alpha selection carries a reliability note -- pinned to a
        # sweep edge, no corner, or an F-test precondition that failed -- is OFFERED
        # but never silently chosen (same treatment as the out-of-range cumulant Rh):
        # the flag would otherwise stop at the DLS panel while the peak went on into
        # rho = Rg/Rh. The roll-up is read, not the two edge flags, because a failed
        # precondition is a flagged result exactly as an edge pick is.
        alpha_notes = _precondition_notes(res, 'alpha_reliable')   # () for NNLS/lognormal
        flag_note = '; '.join(render(n) for n in alpha_notes)
        suffix = f' — {flag_note}' if flag_note else ''
        p = self.workspace.measurements[item_id].committed_params
        ang = p.get('angle_deg')
        conc = p.get('concentration_g_per_mL')
        rms = float(dist.rms_error)
        cands: List[ResultCandidate] = []
        for j, pk in enumerate(peaks):
            # The candidate is the peak's POSITION, its lobe's geometric mean, the value
            # the Distribution sub-tab and the Summary show for it; never the node with
            # the most weight, which is quantized to the Rh grid and keys it instead.
            rh_peak = float(pk.mean_rh_nm)
            if not np.isfinite(rh_peak):
                continue
            # The peak's own size verdict (the grid end, the technique's size range on
            # its position, decay completeness) travels on the label, as the cumulant
            # candidates carry theirs; only an unusable number, a grid-end lobe or a lobe
            # below its fit's amplitude floor is kept from the passive default
            # (`_dls_rh_promotable`'s docstring). The label
            # states every precondition the peak's Summary row states (`_row_flag_text`),
            # the amplitude floor's among them, which fails no flag and so stays off the
            # value's notes.
            at_grid_end = any(n.code == 'grid_end' for n in pk.notes)
            cands.append(ResultCandidate(
                value=rh_peak,
                label=(f"{method.upper()} peak {j + 1}: geometric-mean Rh = "
                       f"{rh_peak:.3g} nm "
                       f"({format_fixed_sig(pk.weight_fraction * 100)}% of intensity) at "
                       f"{_fmt_deg(ang)}, {_fmt_conc(conc)} (apparent){suffix}"
                       f"{_clause_suffix(_row_flag_text(pk))}"),
                kind='dls_distribution_peak', is_apparent=True,
                tier=(1 if pk.is_dominant else 0),
                quality=(-rms if np.isfinite(rms) else None),
                quality_kind='neg_rms',
                source_id=f'{method}@{item_id}#rh{repr(float(pk.rh_nm))}',
                # An inversion of one correlogram is a fit of one correlogram: no ±.
                notes=(_value_notes(alpha_notes)
                       + _flag_notes(pk, 'rh_reliable')
                       + _candidate_no_pm(rh_peak, 'one_correlogram')),
                auto_selectable=bool(not flag_note and _rh_value_promotable(rh_peak)
                                     and not at_grid_end
                                     and not _peak_below_amplitude_floor(pk)),
                fit_inputs=_fit_inputs(dist)))
        return cands

    def _dls_rh_candidates_uncached(self, sample_id: str,
                                    fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available DLS-derived Rh values for a sample/fraction, each with provenance.

        Three kinds, in increasing physical preference (higher tier = preferred):
          tier 1  per-measurement cumulant Rh -- apparent (single q, single c);
          tier 2  Gamma vs q^2 -> q->0        -- apparent (q-extrapolated), needs
                                                 >= 2 angles at one concentration;
          tier 3  D vs c -> c->0              -- apparent (c-extrapolated, each D one
                                                 angle's), needs >= 2 distinct
                                                 concentrations.
        A tier ranks the extrapolation and is never derived from `is_apparent`, which the
        default pick does not read (`select_default_candidate`).
        A fit that fails or is non-finite is simply skipped (it does not appear as
        a candidate).

        A FLAGGED cumulant or pooled-fit Rh promotes with its flag on the label
        (`_flag_suffix`; a flag warns, it does not withhold, CLAUDE.md invariant 4); only
        an UNUSABLE one -- non-finite, or outside the technique's size range
        (`_dls_rh_promotable`) -- is offered but never the passive default, so the flag
        never travels into rho = Rg/Rh unseen. A distribution peak flagged for its own size
        verdict promotes with its flag, as the cumulant does, except a peak whose position
        is unusable by the same test, a lobe peaking on the grid's end node, and a peak
        below its fit's amplitude floor (a mode below the floor fails the requirement for
        evaluating a mode's contribution that the floor applies); those, and every peak of
        a CONTIN fit whose alpha selection is flagged, are offered and never the passive
        default (`_dls_rh_promotable`'s docstring).

        Tiers 2 and 3 offer THE USER'S OWN RUN when one is stored and fresh
        (`_stored_dls_run`) -- the fit over the points they ticked on the DLS tab,
        under their Settings estimator, carrying its flags -- so the promoted number
        is the one Summary Table 2 shows. A run the store no longer holds (a session
        reload, an estimator switched away and back) is fitted again from the inputs
        it read, its ticks and region, while those are as fresh by the same rule
        (`_recipe_dls_run`), and listed exactly as the stored run is. Only without
        either do they re-derive live, and then over the same fit-eligible points the
        run path uses (`_dls_run_points` + `FIT_ELIGIBLE_QUALITIES`) with the same
        estimator, so one unfittable angle cannot poison the whole tier away, and over
        the run path's default ticks, which leave out a replicate average beside its
        own sources. A stored run that pooled one is offered as run but never the
        passive default, the rule a concentration- or angle-mixed run already follows.
        The user's run is listed in the line of rates it ran at (`pooled_rh_key`), a
        free-intercept one named so on its label; a line the builder re-derives always
        fits the line through the origin, whatever the Settings seed
        (`SettingsState.dls_rate_line`), which starts the tabs' switches and nothing
        else. A stored run through VH-tagged runs is not listed
        (`_stored_run_rh_candidate`), as no VH run enters a tier.
        The form-factor candidates set this read-the-stored-run-gated-on-freshness shape.

        Distribution-model (CONTIN/NNLS) peaks are also offered, but only from
        results the user has ALREADY computed in the DLS tab (a CONTIN L-curve is
        too expensive to run on every refresh). Each resolved population is one
        candidate; the dominant peak competes as a default (tier 1, like the
        cumulant), and secondary peaks sit at tier 0, below every other kind, so a
        minor population is chosen only when no other value can be -- this is the
        peak picker for a multi-population sample.

        Replicate-averaged Rh (parametric replicate averaging, which carries the
        only honest single-sample dynamic SE -- invariant 8) is offered from the
        durable `sample_rh_rows` store: one candidate per averaged (method, fraction),
        apparent, and PREFERRED over a single cumulant (a finite positive quality beats
        the single-fit `-rms` within tier 1) so an auto-refresh's default pick never
        clobbers a value the user deliberately averaged. A mode family's row is offered
        from the same store. Each such row is offered only while it is fresh
        (`_stored_rh_row`): its runs still give the inputs it was computed from, so after
        a committed edit to a value a fit reads of one of them (a label edit is not one),
        or a change to a Setting a CONTIN or NNLS map's extraction is seeded with, it
        stays in Summary Table 2 and leaves the list until its average or its Mode Map is
        Run again. A row holding no stamp is not offered either. The Gamma-q^2 / D-c store ROWS
        are not read here: tiers 2/3 read the stored RESULT behind them (which carries
        the flags and R^2 the row does not) or re-derive live, never both, so nothing is
        double-counted.
        """
        # Combination doctrine rule 1 (partition), core/data_models.py, enforced
        # structurally: a passive path never writes a durable value rule 1 would
        # refuse, so partition tags (fraction, VH) filter the input set up front.
        # VH is excluded from EVERY tier because Gamma_VH = q^2 D_t + 6 D_r yields no
        # hydrodynamic radius on its own -- the physics behind the interactive fits'
        # refusal (_mixed_polarization_message). Exclusion rather than refusal because
        # this path has no user to tell and feeds auto_select_rh, so offering nothing
        # is the only honest answer. VV, VU and untagged carry Gamma = q^2 D_t; pooled.
        lms = [lm for lm in self.workspace.sample_measurements(sample_id, 'dls')
               if lm.committed_params.get('mw_fraction') == fraction
               and _polarization_state(
                   lm.committed_params.get('analyzer_geometry')) != 'VH']
        cands: List[ResultCandidate] = []

        # tier 1 -- per-measurement cumulant Rh (apparent, single point). THE USER'S OWN
        # Correlogram fit while it is fresh (`_stored_cumulant_fit`), labelled as theirs
        # and promoted as it ran -- its own order box and its own region -- so the Rh the
        # panel shows is the Rh that travels. Only without one does the builder
        # re-derive, from the one seed home at the Settings order and each run's own
        # defaults (no region: a passive refresh has no box to tick). The candidate is
        # `_cumulant_rh_candidate`'s, the one a Correlogram Run refreshes a pick to.
        for lm in lms:
            stored = self._stored_cumulant_fit(lm.item_id)
            if stored is not None:
                res, source_id = stored, _stored_fit_source_id(lm.item_id)
            else:
                try:
                    res = dls_engine.fit_cumulants(
                        self.workspace.build(lm.item_id), **self._seed_cumulant_kwargs({}))
                except Exception:  # noqa: BLE001 — candidate isolation
                    continue
                source_id = lm.item_id
            cand = self._cumulant_rh_candidate(lm, res, source_id)
            if cand is not None:
                cands.append(cand)

        # replicate-averaged Rh from the durable Summary store (apparent, but the only
        # single-sample dynamic Rh with an honest SE). Preferred over a single cumulant
        # (quality 1.0 > the single-fit -rms in tier 1) so an auto-refresh never
        # overwrites a value the user deliberately averaged. Only 'replicate_avg' rows
        # are read here, each while it is fresh (`_stored_rh_row`); the
        # gamma_q2/conc_extrap rows are re-derived live below.
        # A snapshot: the worker thread may write a row while this reads the rows.
        for row in list(self.workspace.sample_rh_rows.values()):
            if (row.sample_id != sample_id or row.fraction != fraction
                    or row.source_kind != 'replicate_avg'):
                continue
            if row.rh_nm is None or not np.isfinite(row.rh_nm):
                continue
            if self._stored_rh_row(row) is None:
                continue
            rep_kind, rep_source_id = replicate_rh_key(row.source_set)
            # Its verdict from the row's notes, as the mode-family row's below; a row
            # written before the count note existed carries it in its From text instead
            # (and its notes name each run), so its label shows it as stored. Its notes
            # are the Run's own (`_replicate_rh_notes`), whatever the label says: such a
            # row holds no stamp and is not listed (`_stored_rh_row`).
            flagged = has_note(row, 'replicates_flagged')
            suffix = _row_suffix(row) if flagged else ''
            # The ± the row holds, or, beside none, why (its `no_pm` record's words).
            absent = _pm_notes(row, 'rh_se')
            pm = (render(absent[0], surface='export') if absent
                  else '± SD/√N' if unc.se_or_none(row.rh_se) is not None else 'no ±')
            cands.append(ResultCandidate(
                value=float(row.rh_nm),
                label=f'{row.from_label} — apparent ({pm}){suffix}',
                kind=rep_kind, is_apparent=bool(row.is_apparent), tier=1,
                quality=1.0, quality_kind='replicate_average',
                source_id=rep_source_id,
                value_se=unc.se_or_none(row.rh_se),
                value_se_basis=row.rh_se_basis, value_se_n=row.rh_se_n,
                notes=_replicate_rh_notes(row),
                fit_inputs=dict(row.fit_inputs)))

        # Mode-family Rh from the durable store: apparent AND mode-resolved, so OFFERED and
        # never auto-selected (`_mode_family_rh_candidate`). Read from the store like the
        # replicate rows, and while fresh by the same test (re-deriving needs picks + a
        # cached map a passive refresh may not have). VH families never wrote a row, so the
        # VH exclusion above holds by construction.
        # A snapshot: the worker thread may write a row while this reads the rows.
        for row in list(self.workspace.sample_rh_rows.values()):
            if (row.sample_id != sample_id or row.fraction != fraction
                    or row.source_kind != 'mode_family'):
                continue
            if self._stored_rh_row(row) is None:
                continue
            cand = self._mode_family_rh_candidate(row)
            if cand is not None:
                cands.append(cand)

        # distribution-model peaks (CONTIN, NNLS and the lognormal fit) from results already
        # computed in the DLS tab -- one candidate per resolved population (the peak picker),
        # each fit while it is fresh (`_stored_distribution_fit`). A snapshot of the keys,
        # as `_form_factor_solutions` iterates: one thread may write the results while this
        # reads them on the other.
        sample_dls_ids = {lm.item_id for lm in lms}
        for key in list(self.results):
            if not (isinstance(key, tuple) and len(key) == 3
                    and key[0] == 'distribution'):
                continue
            item_id, method = key[1], key[2]
            if item_id not in sample_dls_ids:
                continue
            res = self._stored_distribution_fit(item_id, method)
            if res is None:
                continue
            # A failed (seed-shaped) fit yields no peaks -- the scanner refuses it, so it
            # can never become a rho source here.
            cands.extend(self._distribution_peak_rh_candidates(item_id, method, res))

        # The pooled tiers see only the points the RUN path would fit: the same per-point
        # quality ladder, the same eligibility tuple. Fitting the raw set let one dead
        # channel poison the whole tier to NaN, and the default Rh then fell silently
        # from the q->0 extrapolation to a single-angle apparent cumulant.
        # Each live line is handed the table's fit of each run it pools when it would run
        # the same one (`_shared_point_fits`).
        points, table_fits = self._dls_run_points_with_fits(sample_id, fraction)
        usable = {pt['item_id'] for pt in points
                  if pt['quality'] in FIT_ELIGIBLE_QUALITIES}
        fitted_lms = [lm for lm in lms if lm.item_id in usable]
        # And the run path's DEFAULT set: a replicate average beside its own sources is
        # left out, read off the DLS tab's own first-focus tick (`dls_sample_rows`'
        # `auto_tick`) -- one computation, so the two cannot differ on a set whose sources
        # build but fail their fits.
        beside = {r['item_id'] for r in self.dls_sample_rows(sample_id, 'gamma_q2', fraction)
                  if r['ok'] and not r['auto_tick']}
        fitted_lms = [lm for lm in fitted_lms if lm.item_id not in beside]
        meas = [self.workspace.build(lm.item_id) for lm in fitted_lms]

        # tier 2 -- Gamma vs q^2 -> q->0 (apparent). The user's stored run first
        # (`_stored_run_rh_candidate`, which says how the passive default treats it).
        stored = self._stored_run_rh_candidate('gamma_q2', sample_id, fraction,
                                               rederive=True)
        if stored is not None:
            cands.append(stored)
        else:
            # Re-derived live, PER CONCENTRATION: mixing concentrations would fold the
            # concentration dependence into the q^2 fit. Needs >= 2 angles at that c.
            # Concentration is OPTIONAL for DLS: measurements with none group under
            # the `None` key -- a multi-angle set at an unknown concentration is still
            # a valid q->0 Rh (analyze_gamma_q2 is q-based, never reads concentration;
            # the label reads 'c = ?'). The sort key keeps that group last without
            # comparing None to a float.
            by_conc: Dict[Optional[float], List[Any]] = {}
            for lm, m in zip(fitted_lms, meas, strict=True):
                c = m.concentration_g_per_mL
                by_conc.setdefault(
                    round_concentration_for_identity(c) if c is not None else None,
                    []).append((lm.item_id, m))
            entered = _entered_run_ids(points, 'gamma_q2')
            for c, runs in sorted(by_conc.items(), key=lambda kv: (kv[0] is None, kv[0])):
                # Each line's runs handed with its one viscosity (`pooled_line_runs`), read
                # at the temperature of a run whose rate the line keeps (`_entered_run_ids`).
                ms = pooled_line_runs(self.workspace.samples[sample_id],
                                      [m for _iid, m in runs],
                                      entered=[iid in entered for iid, _m in runs])
                if sls_engine.angle_levels([m.angle_deg for m in ms]).size < 2:
                    continue
                try:
                    kw = self._pooled_cumulant_kwargs(self._seed_cumulant_kwargs({}))
                    # Through the origin whatever the seed: no Run of the user's is behind it.
                    gq = dls_engine.analyze_gamma_q2(
                        ms, estimator=self.settings.se_estimator, line='origin',
                        point_fits=self._shared_point_fits(
                            table_fits, [iid for iid, _m in runs], kw), **kw)
                except Exception:  # noqa: BLE001 — candidate isolation
                    continue
                pooled = [self.workspace.measurements[iid] for iid, _m in runs]
                gq = self._with_notes(gq, list(_shared_run_notes(
                    pooled, ('d_m2_s', 'rh_nm'), self.current_run_name)))
                # The default set holds no average beside its sources, but it can hold two
                # averages that share a run: not independent points, so no regression ±,
                # as on the Run's own line.
                if _pooled_points_dependent(pooled):
                    _withhold_regression_ses(gq, _REGRESSION_SE_FIELDS[type(gq)], pooled)
                if not np.isfinite(gq.rh_nm):
                    continue
                r2 = float(gq.r_squared)
                n_fit = gq.n_angles_fitted       # the angles fitted, its one home
                se_basis, se_n = basis_pair(gq, 'rh_se')
                se_n_max = basis_n_max(gq, 'rh_se')
                cands.append(ResultCandidate(
                    value=float(gq.rh_nm),
                    label=(f"Γ vs q² → q→0 at {_fmt_conc(c)} over "
                           f"{n_fit} angles "
                           f"(apparent, R² = {_fmt_r2(r2)})"
                           f"{_flag_suffix(gq, _GAMMA_Q2_FLAGS)}"),
                    kind='dls_gamma_q2', is_apparent=True, tier=2,
                    quality=(r2 if np.isfinite(r2) else None), quality_kind='r_squared',
                    source_id=f'gamma_q2@{c}',
                    value_se=unc.se_or_none(getattr(gq, 'rh_se', None)),
                    value_se_estimator=getattr(gq, 'se_estimator', None),
                    value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
                    notes=_flag_notes(gq, _GAMMA_Q2_FLAGS, pm='rh_se'),
                    auto_selectable=_dls_rh_promotable(gq),
                    fit_inputs=_pooled_fit_inputs(gq)))

        # tier 3 -- D vs c -> c->0 (apparent: each D one angle's). The user's stored run
        # first, under tier 2's rule (q-dependence would fold into a run pooling several
        # angles).
        stored = self._stored_run_rh_candidate('conc_extrap', sample_id, fraction,
                                               rederive=True)
        if stored is not None:
            cands.append(stored)
        else:
            # Re-derived live, PER ANGLE, so any q-dependence is not folded into the
            # concentration fit. Needs >= 2 distinct concentrations at that angle.
            entered_c = _entered_run_ids(points, 'conc_extrap')
            by_angle: Dict[float, List[Any]] = {}
            for lm, m in zip(fitted_lms, meas, strict=True):
                by_angle.setdefault(round_angle_for_identity(m.angle_deg), []).append(
                    (lm.item_id, m))
            for a, runs in sorted(by_angle.items()):
                # Concentration is the x-axis here, so a measurement without one can't
                # be a point on the series -- drop it before counting/fitting (unlike
                # tier 2).
                runs_c = [(iid, m) for iid, m in runs if m.concentration_g_per_mL is not None]
                ms_c = pooled_line_runs(self.workspace.samples[sample_id],
                                        [m for _iid, m in runs_c],
                                        entered=[iid in entered_c for iid, _m in runs_c])
                if len({round_concentration_for_identity(m.concentration_g_per_mL)
                        for m in ms_c}) < 2:
                    continue
                try:
                    kw = self._pooled_cumulant_kwargs(self._seed_cumulant_kwargs({}))
                    ce = dls_engine.extrapolate_diffusion_vs_concentration(
                        ms_c, estimator=self.settings.se_estimator,
                        point_fits=self._shared_point_fits(
                            table_fits, [iid for iid, _m in runs_c], kw), **kw)
                except Exception:  # noqa: BLE001 — candidate isolation
                    continue
                pooled = [self.workspace.measurements[iid] for iid, _m in runs_c]
                ce = self._with_notes(ce, list(_shared_run_notes(
                    pooled, ('d0_m2_s', 'rh0_nm', 'kd_mL_per_g'), self.current_run_name)))
                # Tier 2's rule: two averages sharing a run leave the line no regression ±.
                if _pooled_points_dependent(pooled):
                    _withhold_regression_ses(ce, _REGRESSION_SE_FIELDS[type(ce)], pooled)
                if not np.isfinite(ce.rh0_nm):
                    continue
                r2 = float(ce.r_squared)
                se_basis, se_n = basis_pair(ce, 'rh0_se')
                se_n_max = basis_n_max(ce, 'rh0_se')
                cands.append(ResultCandidate(
                    value=float(ce.rh0_nm),
                    label=(f"D vs c → c→0 at {_fmt_deg(a)} over "
                           f"{ce.n_concentrations} concentrations "
                           f"({'apparent' if ce.is_apparent else 'thermodynamic'}, "
                           f"R² = {_fmt_r2(r2)})"
                           f"{_flag_suffix(ce)}"),
                    kind='dls_conc_extrap', is_apparent=bool(ce.is_apparent), tier=3,
                    quality=(r2 if np.isfinite(r2) else None), quality_kind='r_squared',
                    source_id=f'conc_extrap@{a}',
                    value_se=unc.se_or_none(getattr(ce, 'rh0_se', None)),
                    value_se_estimator=getattr(ce, 'se_estimator', None),
                    value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
                    notes=_flag_notes(ce, 'rh_reliable', pm='rh0_se'),
                    auto_selectable=_dls_rh_promotable(ce, 'rh0_nm'),
                    fit_inputs=_pooled_fit_inputs(ce)))

        return cands

    def set_sample_rh(self, sample_id: str, candidate: ResultCandidate,
                      fraction: Optional[str] = None, *, explicit: bool = False) -> None:
        """Store a chosen DLS-derived Rh candidate as the sample/fraction's Rh.

        An explicit selection (the GUI picked this candidate), so it overrides any
        previously stored value, including a hand-entered one. Records the
        provenance label and apparent/thermodynamic status for rho. `explicit=True`
        marks the source 'picked' (a deliberate user choice, which a later passive
        auto-select refresh must NOT clobber back to the default); the default fill
        (`auto_select_*`) leaves it 'computed'.
        """
        r = self.workspace.samples[sample_id].result_for(fraction)
        r.rh_nm = float(candidate.value)
        r.rh_source = 'picked' if explicit else 'computed'
        r.rh_apparent = bool(candidate.is_apparent)
        r.rh_label = candidate.label
        r.rh_se = candidate.value_se
        r.rh_se_estimator = candidate.value_se_estimator  # copied provenance (invariant-8 Clause A)
        r.rh_se_basis, r.rh_se_n = candidate.value_se_basis, candidate.value_se_n  # and its basis
        r.rh_se_n_max = candidate.value_se_n_max   # ... and its largest count
        r.rh_fit_inputs = dict(candidate.fit_inputs)   # ... and what its fits used
        set_result_key(r, 'rh', candidate.kind, candidate.source_id)
        set_value_notes(r, 'rh', candidate.notes)
        self._forget_cleared_value(sample_id, fraction, 'rh')

    def auto_select_rh(self, sample_id: str,
                       fraction: Optional[str] = None) -> Optional[ResultCandidate]:
        """Pick and store the default Rh for a sample (most-extrapolated first).

        Never overwrites a hand-entered Rh ('user') or an explicit pick ('picked');
        returns the stored-or-chosen candidate, or None if no DLS Rh is available. The
        default is labeled -- the GUI shows where the value came from; never silent.
        With nothing to pick, clears a stored value the program chose unless it is a
        loaded one whose source a reload leaves unlisted until its fit is re-run, its
        inputs unchanged since the load, as the SLS refreshers do
        (`_sls_rg_candidates_uncached` states the rule).
        """
        r = self.workspace.samples[sample_id].result_for(fraction)
        cands = self.dls_rh_candidates(sample_id, fraction)
        if r.rh_source in DELIBERATE_TIERS and r.rh_nm is not None:
            return None                      # respect a manual override or explicit pick
        chosen = select_default_candidate(cands)
        if chosen is not None:
            self.set_sample_rh(sample_id, chosen, fraction)
        elif (r.rh_nm is not None
              and not self._keeps_loaded_value(sample_id, fraction, 'rh', cands)):
            self._clear_program_value(sample_id, fraction, 'rh')
        return chosen

    def set_manual_rh(self, sample_id: str, rh_nm: float,
                      is_apparent: bool = False,
                      fraction: Optional[str] = None) -> None:
        """Record a hand-entered Rh (e.g. from external characterization).

        Marked provenance 'user' so a re-selection does not silently replace it.
        `is_apparent` lets the user say whether their value is an infinite-dilution
        (thermodynamic) Rh or a single-condition (apparent) one; default
        thermodynamic, since a hand-entered Rh is usually the best available value.
        """
        # isfinite too: this is a hand-typed field and float(text) accepts 'inf'.
        if not (math.isfinite(rh_nm) and rh_nm > 0):
            raise ValueError(f"rh_nm must be a positive finite number, got {rh_nm!r}.")
        r = self.workspace.samples[sample_id].result_for(fraction)
        r.rh_nm = float(rh_nm)
        r.rh_source = 'user'
        r.rh_apparent = bool(is_apparent)
        r.rh_label = 'user-entered'
        r.rh_se = None                    # a hand-entered value carries no statistical SE
        r.rh_se_estimator = None          # ... and no estimator provenance; clear any stale tag
        r.rh_se_basis, r.rh_se_n, r.rh_se_n_max = '', None, None   # ... and no basis
        r.rh_fit_inputs = {}              # ... and no fit behind it
        # No record produced it, so there is no source_id to name -- 'user' is the whole key.
        set_result_key(r, 'rh', 'user', None)
        # A typed value names no failed check, and says why it has no ±.
        set_value_notes(r, 'rh', (no_pm('rh_se', 'entered_by_hand'),))
        self._forget_cleared_value(sample_id, fraction, 'rh')

    def _form_factor_run_state(self, sample_id: str,
                               fraction: Optional[str] = None) -> tuple:
        """The stored form-factor fits for this (sample, fraction) as sorted
        ``(model, stamped-signature)`` pairs — folded into the candidate cache key
        (`_sls_cached`) so a (re)stored fit invalidates the memo. Two cases the live
        `sls_run_signature` alone would miss: (1) first-running a NEW model (inputs unchanged,
        so the live signature is unchanged) adds a pair -> key changes -> MISS; (2) re-running a
        model to REFRESH a stale fit re-stamps its signature old->new (the live signature is
        also unchanged since the intervening mask edit) -> its pair changes -> MISS -> the
        now-fresh candidate reappears. Pairs the FRESHNESS the builder gates on into the key."""
        # self.results holds MIXED-arity keys (e.g. ('zimm', sid, frac) is a 3-tuple), so match
        # the 4-tuple ('form_factor', sid, model, frac) shape by length. Iterate a SNAPSHOT
        # (`list(...)`): run_form_factor writes self.results on the worker thread while this
        # reads on the main thread, so a live iteration could raise "dictionary changed size".
        pairs = [(key[2], self._form_factor_run_sig.get(key))
                 for key in list(self.results)
                 if len(key) == 4 and key[0] == 'form_factor'
                 and key[1] == sample_id and key[3] == fraction]
        return tuple(sorted(pairs, key=lambda p: p[0]))   # sort by model (never compare sigs)

    def _sls_cached(self, kind: str, sample_id: str, fraction: Optional[str], compute):
        """Memoize an SLS candidate/A2 computation for (sample, fraction) under the full
        `sls_run_signature` plus the form-factor run-state. The Cross-Sample refresh calls the
        candidate + A2 functions several times per fraction and each re-runs the same
        Zimm/Debye/Guinier fits (form-factor fits are READ, not re-run — see
        `_form_factor_solutions`); this returns the first result until an input changes. Keyed on
        the run signature, so a mask/commit/calibration/estimator/Mw change simply MISSES — no
        explicit invalidation needed. The form-factor run-state (models + their stamped
        signatures) is in the key too, so (re)running a form-factor fit on the SLS tab — which
        does not move the live signature — also MISSES and surfaces/refreshes/expires its pooled
        candidate. `sls_run_signature` itself is left untouched (it drives the SLS tab's own
        staleness hint — adding form-factor state there would spuriously flag a sibling model's
        cached SLS payload stale). The estimator is IN the key, so this cache is deliberately NOT
        swept by `clear_se_dependent_results` (redundant; keying on the signature is the single
        invalidation mechanism). The recorded-mode-set state is in the key for the same
        reason as the form-factor run-state and via the same reasoning as its exclusion
        from `sls_run_signature`: the Rg candidates READ the recorded sets (the per-mode
        amplitude-Guinier branch), while no ordinary SLS fit does -- keying the live
        signature on them would spuriously flag every cached Zimm/Debye payload stale the
        moment a set is recorded. The single-angle ladder ROSTER is in the key for the third
        time on the same reasoning (running a ladder moves no committed input), carrying only
        the angles because the ladder's value is re-derived rather than read. Bounded: only
        the current signature is kept per (kind, sample, fraction)."""
        sig = self.sls_run_signature(sample_id, fraction)
        key = (kind, sample_id, fraction, sig,
               self._form_factor_run_state(sample_id, fraction),
               self._mode_set_state(sample_id, fraction),
               # The ladder ROSTER (`_ladder_angles`), for the form-factor run-state's reason:
               # running a ladder on the SLS tab moves no committed input, so the live
               # signature is unchanged and a memoized list would keep hiding the new
               # candidate. Only the angles, not a freshness stamp -- the ladder's value is
               # re-derived, so there is nothing stored here to go stale.
               tuple(self._ladder_angles(sample_id, fraction)))
        cache = self._sls_candidate_cache
        if key in cache:
            return cache[key]
        val = compute()
        for stale in [k for k in cache if k[:3] == (kind, sample_id, fraction)]:
            del cache[stale]                 # evict the same slot under an older signature
        cache[key] = val
        return val

    def _dls_cached(self, sample_id: str, fraction: Optional[str], compute):
        """Memoize the DLS Rh-candidate computation for (sample, fraction) under the
        full `dls_run_signature` — the DLS analog of `_sls_cached`. The Cross-Sample
        refresh calls `dls_rh_candidates` several times per fraction (auto-select +
        the source panel) and each re-runs a cumulant fit per measurement, a Γ-q² per
        concentration, and a D-vs-c per angle; this returns the first result until an
        input changes. Keyed on the run signature, so a commit / param edit / seed
        change / new distribution fit / replicate-row change simply MISSES — no
        explicit invalidation needed (measurement removal purges the slot in
        `remove_measurements`, only to keep the cache bounded). Bounded: only the
        current signature is kept per (sample, fraction)."""
        sig = self.dls_run_signature(sample_id, fraction)
        key = (sample_id, fraction, sig)
        cache = self._dls_candidate_cache
        if key in cache:
            return cache[key]
        val = compute()
        for stale in [k for k in cache if k[:2] == (sample_id, fraction)]:
            del cache[stale]                 # evict the same slot under an older signature
        cache[key] = val
        return val

    @staticmethod
    def _offers_cross_sample_candidates(rayleigh_results) -> bool:
        """May a sample's SLS fits be offered to the Cross-Sample tab?

        ONE predicate, keyed on the record and applied where the candidates are
        GATHERED -- not a check repeated at each of the twenty `ResultCandidate(` mint
        sites, where the twenty-first would be the one that forgets it.

        A fit computed without a measured solvent blank is not offered. It stays on the
        SLS tab, flagged and exportable, and a user who wants its value in a scaling
        plot enters it by hand -- the existing route for a number the program does not
        vouch for. The reason is the feature's own purpose: it exists for a quick look
        BEFORE a real run, and `plot_scaling` carries no scale disclosure at all (flags
        are GUI-owned overlays, never drawn into a figure), so a badge on one input is
        easy to lose by the time it is a point on a scaling line. A sample's
        measured-blank fits are offered exactly as before.
        """
        return all(bool(getattr(r, 'blank_measured', True)) for r in rayleigh_results)

    def _per_series_place(self, choice: _SeriesChoice) -> str:
        """Where a per-series Debye or Guinier label says its fit was made: 'at 0.4 mg/mL'
        for a series with a concentration, 'on ‹name›, no concentration,' for one without,
        whose concentration is never formatted. The name is the one stored text keeps
        (`stored_display_name`), since the label becomes the sample's `rg_label` or
        `mw_label`."""
        c = choice.rayleigh.concentration_g_per_mL
        if c is not None:
            return f"at {_fmt_conc(c)}"
        name = stored_display_name(self.workspace.measurements[choice.item_id])
        return f"on {name}, no concentration,"

    def _per_series_rg_candidate(self, method: str, res, choice: _SeriesChoice, *,
                                 decided: bool = False) -> ResultCandidate:
        """The tier-2 Rg candidate of one per-series fit `res`, Debye or Guinier (`method`
        'debye' or 'guinier'), of the series `choice` (`_series_choices` over the masked
        non-zero list), keyed on that series and its concentration
        (`_per_series_source_id`). THE one computation behind the Rg builder's per-series
        candidates and the value a Debye or Guinier Run refreshes a pick of its series to
        (`_refresh_per_series_pick`). Built
        whatever its value; the builder lists a finite one. `decided` marks a Guinier fit
        beside an offered Debye one, which is never the passive default; the label states
        the fit's own facts and not that rule (`_sls_rg_candidates_uncached`'s docstring
        states both)."""
        debye = method == 'debye'
        r2 = float(res.r_squared)
        suffix = _flag_suffix(res, 'rg_reliable')
        series = _series_key(choice.rayleigh.concentration_g_per_mL, choice.item_id)
        se_basis, se_n = basis_pair(res, 'rg_apparent_se' if debye else 'rg_se')
        se_n_max = basis_n_max(res, 'rg_apparent_se' if debye else 'rg_se')
        return ResultCandidate(
            value=float(res.rg_apparent_nm if debye else res.rg_nm),
            label=(f"{'Debye ' if debye else 'Guinier '}{self._per_series_place(choice)} "
                   f"over {res.n_angles} angles (apparent, R² = {_fmt_r2(r2)}){suffix}"),
            kind=f'sls_{method}', is_apparent=True, tier=2,
            quality=(r2 if np.isfinite(r2) else None),
            quality_kind='r_squared',
            source_id=_per_series_source_id(method, series, choice.item_id),
            value_se=unc.se_or_none(getattr(res, 'rg_apparent_se' if debye else 'rg_se',
                                            None)),
            value_se_estimator=getattr(res, 'se_estimator', None),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            notes=_flag_notes(res, 'rg_reliable',
                              pm='rg_apparent_se' if debye else 'rg_se'),
            auto_selectable=not suffix and not decided)

    def _per_series_mw_candidate(self, method: str, res, choice: _SeriesChoice, *,
                                 decided: bool = False) -> ResultCandidate:
        """The Mw sibling of `_per_series_rg_candidate`: the same fit, series, place and
        rules, its scale stated in the label's parenthetical (`_scale_clauses`) and carried
        as fields, a non-scale failure as its clause (`_guinier_suffix`). Its key is spelled
        with the kind (`sls_debye:…`) where the Rg's is spelled with the method
        (`debye:…`); `_source_selection` reads both."""
        kind = f'sls_{method}'
        r2 = float(res.r_squared)
        suffix = _guinier_suffix(res)
        series = _series_key(choice.rayleigh.concentration_g_per_mL, choice.item_id)
        se_basis, se_n = basis_pair(res, 'mw_apparent_se')
        se_n_max = basis_n_max(res, 'mw_apparent_se')
        return ResultCandidate(
            value=float(res.mw_apparent_g_per_mol),
            label=(f"{'Debye ' if method == 'debye' else 'Guinier '}"
                   f"{self._per_series_place(choice)} over {res.n_angles} angles "
                   f"(apparent{_scale_clauses(res)}, R² = {_fmt_r2(r2)}){suffix}"),
            kind=kind, is_apparent=True, tier=2,
            quality=(r2 if np.isfinite(r2) else None),
            quality_kind='r_squared',
            source_id=_per_series_source_id(kind, series, choice.item_id),
            value_se=unc.se_or_none(getattr(res, 'mw_apparent_se', None)),
            value_se_estimator=getattr(res, 'se_estimator', None),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            **_scale_provenance(res),
            notes=_flag_notes(res, 'mw_reliable', pm='mw_apparent_se'),
            auto_selectable=not suffix and not decided)

    def sls_rg_candidates(self, sample_id: str,
                          fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available SLS-derived Rg values for a sample, each with provenance: its own
        (memoized by `_sls_cached` under the run signature — see
        `_sls_rg_candidates_uncached`), then those of every other sample of its material
        (`_sibling_candidates`)."""
        # A new list, so a caller can't mutate (sort/filter in place) the cached list and
        # poison the memo — the load-bearing "cache never changes a result" rule.
        return (list(self._own_sls_rg_candidates(sample_id, fraction))
                + self._sibling_candidates(sample_id, fraction,
                                           self._own_sls_rg_candidates))

    def _own_sls_rg_candidates(self, sample_id: str,
                               fraction: Optional[str]) -> List[ResultCandidate]:
        """The sample's own Rg candidates, memoized (`_sls_cached`); never mutated."""
        return self._sls_cached(
            'rg', sample_id, fraction,
            lambda: self._sls_rg_candidates_uncached(sample_id, fraction))

    def _sls_rg_candidates_uncached(self, sample_id: str,
                                    fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available SLS-derived Rg values for a sample, each with provenance.

        Two kinds (higher tier = preferred):
          tier 3  Zimm / Berry double extrapolation -- thermodynamic, needs >= 2
                  concentrations. Zimm is the passive default and Berry takes it only
                  when the Zimm value is not auto-selectable, here and in the Mw and A2
                  builders, carried by `_TIER3_METHOD_ORDER`. Never R²
                  -- the two ordinates differ and Berry fits one more column, so its R²
                  wins by construction;
          tier 2  Debye or Guinier at one concentration -- apparent, needs >= 2
                  angles at that concentration -- one of each per series key, fitted on
                  the series the SLS tab fits there (`_series_by_concentration`): the
                  first series the fits read at a concentration, an unused repeat
                  offering none, and a series with no concentration on its own, its Mw
                  on an arbitrary concentration scale. The Debye fit decides each
                  concentration's default: Guinier is offered beside it and auto-selected
                  only where that concentration has no Debye value, never by R² across
                  the two ordinates (the Mw builder follows the same rule). So a Debye Rg
                  past the qRg limit leaves that concentration with no passive Rg
                  default whatever Guinier's own verdict: Guinier reads Rg low, so its
                  qRg can pass where the sample's does not.
        THE withhold rule of the SLS passive defaults, here and in the Mw and A2
        builders, at every tier:
          * a candidate whose verdict fails for a cause other than its scale is offered,
            that cause on its label, and never auto-selected. The test is the label's own
            suffix (`_non_scale_clauses`), so an uncalibrated run, a missing standard
            index, a missing dn/dc or a missing concentration never withholds, and an
            ill-conditioned design, a non-positive intercept or a measurement past the
            qRg limit withholds each quantity whose verdict it fails (the qRg limit fails
            Rg and Mw, never A2; a non-positive intercept fails Mw and A2, never Rg) (a
            blankless series offers no candidate at all, `_offers_cross_sample_candidates`);
          * no fall-through, per quantity: when a quantity has any finite tier-3
            candidate, its tier-2 candidates are offered but never auto-selected
            (`_no_fall_through`), so a quantity whose tier-3 values are all withheld has
            no passive value rather than a single-concentration one;
          * fewer scale causes first, within a tier: a scale-bearing candidate is offered
            but not auto-selected while an auto-selectable candidate of its tier carries a
            strict subset of its scale causes (`_fewer_scale_causes_first`),
            since R² cannot choose between the two. A known scale outranks every
            arbitrary one, and a shared calibration or dn/dc factor alone outranks it plus
            a missing concentration; a value no other undercuts keeps the default, flagged.
        An explicit Run still writes its value with its clause (`run_zimm`), an Mw no
        computation may read onto a pick of its own fit alone (`_sls_run_value_usable`),
        but a passive refresh that finds nothing auto-selectable clears the value the sample
        stores unless the user typed or picked it (`_clear_program_value`), a Run's
        included, so no value the program stored outlives the inputs it came from (a pick
        does, kept and marked: `pick_state`) and a quantity
        with nothing auto-selectable holds nothing until the user picks (the Rh
        refresher clears the same way). It keeps one value only: a loaded one whose own
        source is not listed because a session reload empties
        the list it would be found in, and whose own fit's inputs are unchanged since
        `load_session` read it (`_keeps_loaded_value`).
        Those sources read a fit the session does not save: a form-factor fit, its
        across-shape value included, a distribution peak, a single-angle ladder and the
        user's own stored run (an `@run` id, a free-intercept Run's marked one included);
        a value from a session written before keys
        existed is kept the same way. A source the builders re-derive from what the
        session saves (Zimm, Berry, Debye, Guinier, the mode-resolved Guinier, a cumulant
        re-derived at the Settings order, a Γ-vs-q² or D-vs-c line at one concentration or
        angle, a replicate average, a mode family) that is not listed is one the data can
        no longer produce, so its value is cleared even on an unchanged reload
        (`_reload_empties_its_list` draws that dividing line). Every clear records the
        key the value held, from which `cleared_value_reason` names the cause the program
        can prove. The withhold lives on the candidates, never in
        `select_default_candidate`, so the stored default and the Cross-Sample picker's
        mark stay one choice.
        No label names any of these rules: a label says what a value is, never how the
        default treats it, so a withheld value carries its facts and its own verdict's
        cause and nothing more, the Guinier value beside a Debye one and the DLS Rh
        builder's stored runs included (`_no_fall_through` withholds the same way).
        Rg is scale-independent, so these are valid even when the run is
        uncalibrated. A fit that fails or is non-finite is simply skipped. The
        sample must have a solvent reference (c = 0) for the Rayleigh ratios; with
        none, no SLS candidate is produced.
        """
        cands: List[ResultCandidate] = []
        try:
            pairs = self._masked_rayleigh_pairs(sample_id, fraction)
        except Exception:  # noqa: BLE001 — no reference, no candidates
            return cands
        rr = [r for _iid, r in pairs]
        if not self._offers_cross_sample_candidates(rr):
            return cands
        nonzero = [(iid, r) for iid, r in pairs if r.concentration_g_per_mL != 0]
        n_conc = _concentration_count(r.concentration_g_per_mL for _iid, r in nonzero)

        # tier 3 -- thermodynamic Zimm / Berry (need >= 2 concentrations)
        if n_conc >= 2:
            for method in ('zimm', 'berry'):
                try:
                    res = sls_engine.zimm_analysis(
                        rr, method=method, estimator=self.settings.se_estimator,
                        qrg_max_valid=self.settings.guinier_qrg_max)
                except Exception:  # noqa: BLE001 — candidate isolation
                    continue
                if not np.isfinite(res.rg_nm):
                    continue
                r2 = float(res.r_squared)
                extrap_kind, extrap_source_id = extrapolation_result_key(method)
                # The size's own verdict travels with it (`rg_reliable`: a degenerate
                # design condemns the Rg it just condemned Mw/A2 for) -- offered,
                # labelled, never the passive default (this docstring's withhold rule).
                suffix = _flag_suffix(res, 'rg_reliable')
                se_basis, se_n = basis_pair(res, 'rg_se')
                se_n_max = basis_n_max(res, 'rg_se')
                cands.append(ResultCandidate(
                    value=float(res.rg_nm),
                    label=(f"{method.capitalize()} extrapolation, "
                           f"{res.n_concentrations} concentrations "
                           f"(thermodynamic, R² = {_fmt_r2(r2)}){suffix}"),
                    kind=extrap_kind, is_apparent=False, tier=3,
                    # Zimm first at tier 3, Berry when Zimm is not auto-selectable (the
                    # rule and its reason: `_sls_rg_candidates_uncached`'s docstring).
                    quality=_TIER3_METHOD_ORDER[method], quality_kind='zimm_first',
                    source_id=extrap_source_id,
                    value_se=unc.se_or_none(getattr(res, 'rg_se', None)),
                    value_se_estimator=getattr(res, 'se_estimator', None),
                    value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
                    notes=_flag_notes(res, 'rg_reliable', pm='rg_se'),
                    auto_selectable=not suffix))

        # tier 2 -- apparent Debye / Guinier, one per series key, on the series the SLS tab
        # fits there (`_series_by_concentration`'s rule): an unused repeat offers none, and
        # the identity is keyed on the fitted series and its concentration
        # (`_per_series_source_id`).
        for choice in _series_choices(nonzero).values():
            r = choice.rayleigh
            # The Debye fit decides this series' default; Guinier's label states its own
            # facts and not that rule (both: this docstring).
            debye_offered = False
            try:
                d = sls_engine.debye_analysis(
                    r, estimator=self.settings.se_estimator,
                    qrg_max_valid=self.settings.guinier_qrg_max)
                if np.isfinite(d.rg_apparent_nm):
                    cands.append(self._per_series_rg_candidate('debye', d, choice))
                    debye_offered = True
            except Exception:  # noqa: BLE001 — candidate isolation
                pass
            try:
                # The Settings qRg limit is seeded here as on every other Guinier call
                # site (run_guinier, run_mode_static). The size's verdict `rg_reliable`
                # folds the regime verdict in (an out-of-regime fit fails a precondition
                # of the method) beside the design's conditioning, so one flag and one
                # wording travel with the value: offered, never the silent default.
                g = sls_engine.guinier_analysis(
                    r, estimator=self.settings.se_estimator,
                    qrg_max_valid=self.settings.guinier_qrg_max)
                if np.isfinite(g.rg_nm):
                    cands.append(self._per_series_rg_candidate(
                        'guinier', g, choice, decided=debye_offered))
            except Exception:  # noqa: BLE001 — candidate isolation
                pass

        # tier 2 -- per-mode amplitude-Guinier from every recorded mode set
        # (apparent, MODE-RESOLVED; Sedlak 1996 Eq. 7). Live-computed off the
        # same masked Rayleigh series (no durable row store: the snapshot is
        # the durable object, and this whole function is memoized under a key
        # that includes _mode_set_state). auto_selectable=False: offered in
        # the picker, never the passive default -- and since the per-mode Rh rows
        # sit at tier 1, a per-mode rho needs only a picker, not new plumbing.
        for rset in self.mode_sets.get((sample_id, fraction), []):
            # The series the partition reads at each concentration identity, the first
            # the fits read (`_series_by_concentration`'s rule), so a repeat acquisition
            # mints no second candidate there, and the key names that series and the
            # concentration (`_mode_guinier_source_id`). A series with no concentration
            # pairs with no recorded mode point (`_partition_inputs`).
            for ckey, choice in _series_choices(nonzero).items():
                if isinstance(ckey, SeriesId):
                    continue
                r = choice.rayleigh
                c = r.concentration_g_per_mL
                inputs = self._partition_inputs(rset, ckey)
                if not inputs:
                    continue
                try:
                    part = mode_partition.partition_rayleigh(r, inputs)
                except Exception:  # noqa: BLE001 — candidate isolation
                    continue
                for pm in part.per_mode:
                    try:
                        ag = mode_partition.amplitude_guinier(
                            pm.rayleigh.q2_nm2,
                            pm.rayleigh.excess_rayleigh_cm_inv,
                            angles_deg=pm.rayleigh.angles_deg,
                            source_item_ids=self._mode_point_ids(
                                rset, pm.label, ckey, r.angles_deg),
                            estimator=self.settings.se_estimator,
                            qrg_max_valid=self.settings.guinier_qrg_max,
                            # See the run arm above: the second of the two callers that
                            # must fill this, and the reason the sweep drives both.
                            blank_measured=bool(
                                getattr(pm.rayleigh, 'blank_measured', True)),
                            mode_counts=getattr(pm.rayleigh, 'mode_counts', None))
                    except Exception:  # noqa: BLE001 — candidate isolation
                        continue
                    if not np.isfinite(ag.rg_app_nm):
                        continue
                    cands.append(self._mode_guinier_rg_candidate(
                        rset, pm.label, ckey, choice.item_id, c, ag))

        # model-DEPENDENT form-factor Rg (sphere/coil/ellipsoid/Mie/core-shell) -- SAME tier as
        # the agnostic sibling (thermodynamic across c -> tier 3 like Zimm; apparent single c ->
        # tier 2 like Guinier), but flagged model_dependent so it never auto-wins a tie against a
        # slope-based Rg (select_default_candidate). Which zones of a shape fit are offered,
        # and how, is `_form_factor_candidates`'.
        for model, sols in self._form_factor_solutions_by_model(sample_id, fraction).items():
            cands.extend(self._form_factor_candidates(model, sols, 'rg'))

        _no_fall_through(cands)
        return cands

    @staticmethod
    def _mode_guinier_rg_candidate(rset, mode_label: str, ckey, item_id: str, c: float,
                                   ag) -> ResultCandidate:
        """The tier-2 Rg candidate of one mode's amplitude-Guinier fit `ag`
        (`mode_partition.amplitude_guinier`), mode `mode_label` of the recorded set `rset`
        at the concentration `c`, partitioned from the series `item_id`, keyed on the
        concentration's identity `ckey` (`round_concentration_for_identity`) and that
        series (`_mode_guinier_source_id`). THE one computation behind the Rg builder's
        mode-resolved candidates and the value an amplitude-Guinier Run refreshes a pick
        of that mode to (`run_mode_static`). Built whatever its value; the builder lists a
        finite one. Apparent, mode-resolved and never the passive default: offered in the
        picker only. Its ± and estimator travel together, withheld together."""
        r2 = float(ag.r_squared)
        se_basis, se_n = basis_pair(ag, 'rg_se')
        se_n_max = basis_n_max(ag, 'rg_se')
        return ResultCandidate(
            value=float(ag.rg_app_nm),
            label=(f"Amplitude Guinier, mode '{mode_label}' of "
                   f"'{rset.label}' at {_fmt_conc(c)} (apparent, "
                   f"mode-resolved, R² = {_fmt_r2(r2)})"
                   f"{_flag_suffix(ag, 'rg_reliable')}"),
            kind='sls_mode_guinier', is_apparent=True, tier=2,
            quality=(r2 if np.isfinite(r2) else None),
            quality_kind='r_squared',
            source_id=_mode_guinier_source_id(rset.set_id, mode_label, ckey, item_id),
            value_se=unc.se_or_none(ag.rg_se),
            value_se_estimator=(ag.se_estimator if ag.rg_se is not None else None),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            notes=_flag_notes(ag, 'rg_reliable', pm='rg_se'),
            auto_selectable=False)

    @classmethod
    def _form_factor_candidates(cls, model: str, sols: Sequence, quantity: str
                                ) -> List[ResultCandidate]:
        """The `quantity` ('rg' or 'mw') candidates one stored form-factor fit of `model`
        offers, from its results `sols` in list order (a shape fit's zones).

        A fit whose shape the data determine (its best zone not `degenerate`, and every
        sphere, coil and Mie fit): its zone's point, an ordinary candidate with its own
        profile range or ±, keyed `ff_<model>`. Any other shape fit: its value across the
        zones in play (`_form_factor_across_candidate`), the ordinary candidate, and each
        zone in play an explicit pick with its range withheld; a zone out of play is never
        offered. A zone with no value to list (`_ff_rg_offered`, `_ff_mw_offered`) is
        skipped."""
        offered, build = ((_ff_rg_offered, cls._form_factor_rg_candidate) if quantity == 'rg'
                          else (_ff_mw_offered, cls._form_factor_mw_candidate))
        best = best_solution(sols)
        if best is None:
            return []
        if not getattr(best, 'degenerate', False):
            return [build(model, best)] if offered(best) else []
        out: List[ResultCandidate] = []
        if getattr(best, f'{quantity}_across_shapes', None) is not None and offered(best):
            out.append(cls._form_factor_across_candidate(model, best, quantity))
        listed = [s for s in in_play(sols) if offered(s)]
        out.extend(build(model, sol, n_offered=len(listed)) for sol in listed)
        return out

    @staticmethod
    def _form_factor_across_candidate(model: str, best, quantity: str) -> ResultCandidate:
        """The ordinary candidate of an undetermined shape fit for `quantity` ('rg' or
        'mw'): the best zone's value with its range across every zone in play
        (`<quantity>_across_shapes`), keyed `ff_<model>_consensus`, the key a stored pick of
        it holds. Ranked as any form-factor candidate, the best fit's R² its quality; its
        verdict and, for Mw, its scale are the best zone's, on its label and as its notes.
        A range the fit never formed (its `no_pm` record about the across range) is no
        range: the candidate carries none, and that record says why, where a side None
        of a formed range is a side the profile left open."""
        name = _FORM_FACTOR_LABELS.get(model, model)
        across = f'{quantity}_across_shapes'
        value, lower, upper = getattr(best, across)
        formed = pm_held(best, across)
        r2 = float(getattr(best, 'r_squared', float('nan')))
        regime = 'apparent' if best.is_apparent else 'thermodynamic'
        flag = 'rg_reliable' if quantity == 'rg' else 'mw_reliable'
        suffix = _flag_suffix(best, flag)
        label = (f"{name.capitalize()} P(q) {ACROSS_SHAPES} ({regime}, "
                 f"R² = {_fmt_r2(r2)}) — model-dependent ({name} P(q))")
        scale = {}
        if quantity == 'mw':
            label += _scale_clauses(best)
            scale = _scale_provenance(best)
        return ResultCandidate(
            value=float(value), label=label + suffix, kind=f'sls_ff_{model}_consensus',
            is_apparent=bool(best.is_apparent), tier=(2 if best.is_apparent else 3),
            quality=(r2 if np.isfinite(r2) else None), quality_kind='r_squared',
            source_id=f'ff_{model}_consensus', value_se=None, value_se_estimator=None,
            value_range=(lower, upper) if formed else None, **scale, model_dependent=True,
            model=name, notes=_flag_notes(best, flag, pm=across), degenerate=False,
            auto_selectable=not suffix,
            value_noise_choice=getattr(best, 'noise_choice', None))

    def _form_factor_solutions_by_model(self, sample_id: str, fraction: Optional[str]
                                        ) -> Dict[str, List]:
        """`_form_factor_solutions` grouped by model, each fit's results in list order."""
        by_model: Dict[str, List] = {}
        for model, sol in self._form_factor_solutions(sample_id, fraction):
            by_model.setdefault(model, []).append(sol)
        return by_model

    @staticmethod
    def _form_factor_rg_candidate(model: str, sol, n_offered: int = 1) -> ResultCandidate:
        """Build the model-dependent Rg `ResultCandidate` for one form-factor result
        `_ff_rg_offered` lists. Its verdict travels as the Zimm candidates' does: the clause of
        a failed `rg_reliable` on its label (`_flag_suffix`) and as its notes, never the
        passive default. No scale clause: an Rg survives a missing calibration.

        A zone of an UNDETERMINED shape fit (`degenerate`) is flagged `degenerate=True`, made
        non-auto-selectable (offered but never the silent default), and labelled by its shape
        + 'user-selected among N zones the data allow', N its `n_offered` (neutral wording, no
        verdict). The zone of a fit whose shape is determined keeps the model-dependent-only
        label.

        Uncertainty (invariant 8): the zone of a determined fit copies its profile range
        (`rg_range`, `value_range`), and below the size floor it carries no ±. A zone of an
        undetermined fit carries neither: its own range
        is conditional on its zone being the right one and under-reports the dominant size
        uncertainty (which zone), so it is WITHHELD -- the across-zone range is that fit's
        ordinary candidate, and a pick of one zone mirrors a hand-entered Rg (no statistical
        SE). The degenerate flag carries the ambiguity, and its `no_pm` record says the data
        do not determine the shape; a determined zone with no ± carries its own record's."""
        name = _FORM_FACTOR_LABELS.get(model, model)
        r2 = float(getattr(sol, 'r_squared', float('nan')))
        degenerate = bool(getattr(sol, 'degenerate', False))
        descriptor = _ff_solution_descriptor(model, sol)
        suffix = _flag_suffix(sol, 'rg_reliable')
        se_basis, se_n = ('', None) if degenerate else basis_pair(sol, 'rg_se')
        se_n_max = None if degenerate else basis_n_max(sol, 'rg_se')
        return ResultCandidate(
            value=float(sol.rg_nm),
            label=_ff_candidate_label(name, sol, degenerate, descriptor, r2,
                                      n_offered) + suffix,
            kind=f'sls_ff_{model}', is_apparent=bool(sol.is_apparent),
            tier=(2 if sol.is_apparent else 3),
            quality=(r2 if np.isfinite(r2) else None),
            quality_kind='r_squared', source_id=_ff_source_id(model, sol),
            value_se=(None if degenerate else unc.se_or_none(getattr(sol, 'rg_se', None))),
            value_se_estimator=(None if degenerate else getattr(sol, 'se_estimator', None)),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            value_range=(None if degenerate else getattr(sol, 'rg_range', None)),
            model_dependent=True, model=name,
            notes=(_flag_notes(sol, 'rg_reliable')
                   + _candidate_no_pm(float(sol.rg_nm), 'shape_not_determined')
                   if degenerate
                   else _flag_notes(sol, 'rg_reliable', pm=('rg_se', 'rg_range'))),
            degenerate=degenerate, auto_selectable=not degenerate and not suffix,
            solution_descriptor=descriptor,
            value_noise_choice=getattr(sol, 'noise_choice', None))

    @staticmethod
    def _form_factor_mw_candidate(model: str, sol, n_offered: int = 1) -> ResultCandidate:
        """Build the model-dependent Mw `ResultCandidate` for one form-factor result
        `_ff_mw_offered` lists, a converged one with a finite Mw, whatever its scale or verdict
        (the withhold rule, `_sls_rg_candidates_uncached`'s docstring). Its verdict travels as
        the Zimm candidates' does: the clause of a failed `mw_reliable` on its label
        (`_flag_suffix`) and as its notes, never the passive default. `_flag_suffix` leaves the
        scale out, so the label states it the ladder's way, `_scale_clauses` after the base
        label the Rg candidate shares (`_ff_candidate_label`). Uncertainty (invariant 8): the
        zone of a determined fit copies its ± (`mw_se`) or its profile range (`mw_range`) as
        the fit stores them. Below the size floor Mw is not treated as Rg is: the size
        carries no ±, but a sphere, coil or Mie fit forms its Mw ± from the fit with the
        size held at its bound (`analysis.sls._held_size_ses`), and this copies it as it
        copies any; an ellipsoid or core-shell zone carries no range of Mw there. A zone of an
        undetermined fit is flagged, made non-auto-selectable and labelled by its shape, its
        range WITHHELD for the reason its Rg's is (see `_form_factor_rg_candidate`), and the
        fit's across-zone Mw is its ordinary candidate (`_form_factor_across_candidate`)."""
        name = _FORM_FACTOR_LABELS.get(model, model)
        r2 = float(getattr(sol, 'r_squared', float('nan')))
        degenerate = bool(getattr(sol, 'degenerate', False))
        descriptor = _ff_solution_descriptor(model, sol)
        suffix = _flag_suffix(sol, 'mw_reliable')
        se_basis, se_n = ('', None) if degenerate else basis_pair(sol, 'mw_se')
        se_n_max = None if degenerate else basis_n_max(sol, 'mw_se')
        return ResultCandidate(
            value=float(sol.mw_g_per_mol),
            label=(_ff_candidate_label(name, sol, degenerate, descriptor, r2, n_offered)
                   + _scale_clauses(sol) + suffix),
            kind=f'sls_ff_{model}', is_apparent=bool(sol.is_apparent),
            tier=(2 if sol.is_apparent else 3),
            quality=(r2 if np.isfinite(r2) else None),
            quality_kind='r_squared', source_id=_ff_source_id(model, sol),
            value_se=(None if degenerate else unc.se_or_none(getattr(sol, 'mw_se', None))),
            value_se_estimator=(None if degenerate else getattr(sol, 'se_estimator', None)),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            value_range=(None if degenerate else getattr(sol, 'mw_range', None)),
            **_scale_provenance(sol),
            model_dependent=True, model=name,
            notes=(_flag_notes(sol, 'mw_reliable')
                   + _candidate_no_pm(float(sol.mw_g_per_mol), 'shape_not_determined')
                   if degenerate
                   else _flag_notes(sol, 'mw_reliable', pm=('mw_se', 'mw_range'))),
            degenerate=degenerate, auto_selectable=not degenerate and not suffix,
            solution_descriptor=descriptor,
            value_noise_choice=getattr(sol, 'noise_choice', None))

    @staticmethod
    def _ladder_mw_candidate(res) -> ResultCandidate:
        """Build the apparent-Mw `ResultCandidate` for one single-angle ladder fit.

        Mirrors `_form_factor_mw_candidate` — one builder per offered fit — with
        two deliberate differences:

        * `auto_selectable=False`, ALWAYS. The ladder is "made selectable, never chosen for
          you": the angle is the user's choice, and nothing here may pick one for them. It is
          therefore never the passive default (`select_default_candidate` filters it out), even
          when it is the only candidate the sample has.
        * `is_apparent=True` / tier 2, always (invariant 7 — one angle, no q → 0 extrapolation),
          so a thermodynamic Zimm/Berry Mw always outranks it.

        Like every SLS Mw under the withhold rule, an uncalibrated or dn/dc-less ladder is
        OFFERED: the two scale flags travel as real fields and the label carries
        `_scale_clauses`, so the picker badges it and the user can still pick it
        deliberately. `model_dependent` stays False — the ladder is a slope/intercept,
        assuming no shape.
        """
        r2 = float(getattr(res, 'r_squared', float('nan')))
        se_basis, se_n = basis_pair(res, 'mw_apparent_se')
        se_n_max = basis_n_max(res, 'mw_apparent_se')
        return ResultCandidate(
            value=float(res.mw_apparent_g_per_mol),
            label=(_ladder_candidate_label(res)
                   + _flag_suffix(res, 'mw_reliable')),
            kind=_LADDER_KIND, is_apparent=True, tier=2,
            quality=(r2 if np.isfinite(r2) else None),
            quality_kind='r_squared',
            source_id=_ladder_source_id(res.angle_deg),
            value_se=unc.se_or_none(getattr(res, 'mw_apparent_se', None)),
            value_se_estimator=getattr(res, 'se_estimator', None),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            **_scale_provenance(res),
            notes=_flag_notes(res, 'mw_reliable', pm='mw_apparent_se'),
            auto_selectable=False)

    @staticmethod
    def _ladder_a2_candidate(res) -> ResultCandidate:
        """The A2 sibling of `_ladder_mw_candidate` — same fit, same label, same rules.

        A2 = slope/2 of the very line whose intercept gives Mw, so it inherits the angle
        contingency in full: it is 2·A2 only where P(q) ≈ 1, which is why it is apparent
        (tier 2) beside the thermodynamic Zimm/Berry A2 (tier 3). Its ± is the linear
        pass-through `slope_se/2` the engine already computed, copied as provenance
        (invariant 8 clause A), and its reliability sentence reads `a2_reliable` — the flag
        the engine writes for A2 — not Mw's.

        The calibration-free 2·A2·Mw product the same fit carries is NOT enrolled: it is a
        different quantity from A2 (a product, not a second virial coefficient), the picker
        has no axis for it, and offering it beside A2 would put two incomparable numbers under
        one heading."""
        r2 = float(getattr(res, 'r_squared', float('nan')))
        se_basis, se_n = basis_pair(res, 'a2_apparent_se')
        se_n_max = basis_n_max(res, 'a2_apparent_se')
        return ResultCandidate(
            value=float(res.a2_apparent_mol_mL_per_g2),
            label=(_ladder_candidate_label(res)
                   + _flag_suffix(res, 'a2_reliable')),
            kind=_LADDER_KIND, is_apparent=True, tier=2,
            quality=(r2 if np.isfinite(r2) else None),
            quality_kind='r_squared',
            source_id=_ladder_source_id(res.angle_deg),
            value_se=unc.se_or_none(getattr(res, 'a2_apparent_se', None)),
            value_se_estimator=getattr(res, 'se_estimator', None),
            value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
            **_scale_provenance(res),
            notes=_flag_notes(res, 'a2_reliable', pm='a2_apparent_se'),
            auto_selectable=False)

    def _ladder_angles(self, sample_id: str,
                       fraction: Optional[str] = None) -> List[float]:
        """The angles this (sample, fraction) has a STORED single-angle ladder for, sorted —
        the picker's ladder roster.

        The roster is the stored results (`results[('single_angle_ladder', sid, angle,
        fraction)]`, written by `run_single_angle_ladder`), because the ANGLE is the user's
        choice and the picker must not make it: one candidate per ladder the user actually ran,
        several angles coexisting as separate explicit picks.

        The VALUE, however, is re-derived from the current masked series by the candidate
        builders, exactly as the Zimm / Debye / Guinier candidates beside it are — the
        divergence from `_form_factor_solutions`, which reads its stored fit and gates it on a
        freshness stamp. The reason is cost, and it is the reason that stamp exists: a
        form-factor fit is a heavy multi-start solve dispatched to the worker thread and must
        never be re-run on a Cross-Sample refresh, while a ladder is one two-column least
        squares over a handful of points, cheaper than the Debye fit already recomputed in the
        same loop. Re-deriving removes the staleness question outright — there is no stored
        value here that could be offered against inputs it never saw — at the price of the
        picker's number tracking the current mask while the SLS tab still shows the fit as run
        (which that tab flags stale on its own surface).

        Iterates a SNAPSHOT (`list(...)`): `run_single_angle_ladder` writes `self.results` on
        the worker thread while this reads on the main thread, so a live iteration could raise
        "dictionary changed size". `self.results` holds MIXED-arity keys, so the 4-tuple shape
        is matched by length AND by `key[0]` (`('guinier', sid, conc, frac)` and
        `('form_factor', sid, model, frac)` are 4-tuples too)."""
        angles = {float(key[2]) for key in list(self.results)
                  if len(key) == 4 and key[0] == 'single_angle_ladder'
                  and key[1] == sample_id and key[3] == fraction}
        return sorted(angles)

    def _ladder_fits(self, sample_id: str, fraction: Optional[str],
                     nonzero_rayleigh) -> List:
        """One freshly-derived `SingleAngleLadderResult` per angle on the roster
        (`_ladder_angles`), in angle order; angles whose ladder no longer fits are dropped.

        The engine raises where the current data cannot support the fit — fewer than two
        non-zero concentrations carry the angle, or dropping the non-positive Kc/dR points
        leaves fewer than two — which is exactly the "no honest candidate" case, so it is
        swallowed per angle the way the Debye/Guinier loop swallows its own. Its
        `RuntimeWarning` for a dropped non-positive point is left to fire, exactly as the
        Debye and Guinier fits in the same builder leave theirs (`debye_analysis` warns on the
        same drop and nothing suppresses it): `warnings.catch_warnings` mutates a PROCESS-GLOBAL
        filter list, so suppressing here on the main thread would also swallow a warning a
        worker-thread fit raised in the same window -- a cost the sibling fits do not pay and
        this one has no reason to."""
        out: List = []
        for angle in self._ladder_angles(sample_id, fraction):
            try:
                out.append(sls_engine.single_angle_ladder(
                    nonzero_rayleigh, angle,
                    estimator=self.settings.se_estimator))
            except Exception:  # noqa: BLE001 — ladder-angle isolation
                continue
        return out

    def _form_factor_solutions(self, sample_id: str,
                               fraction: Optional[str] = None) -> List[tuple]:
        """The ``(model, result)`` pairs from the form-factor fits the user has run for this
        (sample, fraction) — READ from the stored result the SLS-tab fit already computed on the
        worker thread, NOT re-fit here (so a Cross-Sample refresh never runs a heavy multi-start
        fit on the GUI thread — the read-stored design).

        A stored fit is offered ONLY while FRESH: its stamped `_form_factor_run_signature` still
        equals the current one. A stale fit (the user edited the mask / calibration /
        SE-estimator or a value a fit reads after running it; a series' Label is not one) is
        silently excluded until re-run on the SLS tab — which is also where it is
        flagged stale. This makes the honesty guarantee exact: a pooled form-factor size saw the
        SAME inputs as the Zimm candidates beside it (identical signature), rather than being
        recomputed each refresh. Ellipsoid / core-shell store a LIST -> one tuple per zone.

        A plain O(models) dict read (no memo needed): iterates a `list(self.results)` snapshot
        (run_form_factor writes it on the worker thread; this reads on the main thread)."""
        current = self._form_factor_run_signature(sample_id, fraction)
        out: List[tuple] = []
        for key in list(self.results):
            if not (len(key) == 4 and key[0] == 'form_factor'
                    and key[1] == sample_id and key[3] == fraction):
                continue
            if self._form_factor_run_sig.get(key) != current:
                continue                          # stale (or unstamped) -> not offered
            res = self.results.get(key)
            if res is None:
                continue
            model = key[2]
            for sol in (res if isinstance(res, list) else [res]):
                out.append((model, sol))
        return out

    def set_sample_rg(self, sample_id: str, candidate: ResultCandidate,
                      fraction: Optional[str] = None, *, explicit: bool = False) -> None:
        """Store a chosen SLS-derived Rg candidate as the sample/fraction's Rg.

        An explicit selection -- overrides any previously stored value, including a
        hand-entered one. Records provenance and apparent/thermodynamic status.
        `explicit=True` marks the source 'picked' (a deliberate user choice a later
        passive auto-select must not clobber); the default fill leaves it 'computed'.
        """
        r = self.workspace.samples[sample_id].result_for(fraction)
        r.rg_nm = float(candidate.value)
        r.rg_source = 'picked' if explicit else 'computed'
        r.rg_apparent = bool(candidate.is_apparent)
        r.rg_label = candidate.label
        r.rg_se = candidate.value_se
        r.rg_se_estimator = candidate.value_se_estimator  # copied provenance (invariant-8 Clause A)
        r.rg_se_basis, r.rg_se_n = candidate.value_se_basis, candidate.value_se_n  # and its basis
        r.rg_se_n_max = candidate.value_se_n_max   # ... and its largest count
        r.rg_range_lower, r.rg_range_upper = _stored_range(candidate.value_range)
        r.rg_noise_choice = candidate.value_noise_choice  # copied provenance, as the estimator
        r.rg_model_dependent = bool(candidate.model_dependent)  # orthogonal axis (not rg_apparent)
        r.rg_model = candidate.model
        r.rg_degenerate = bool(candidate.degenerate)  # one tier stronger than model_dependent
        set_result_key(r, 'rg', candidate.kind, candidate.source_id)
        set_value_notes(r, 'rg', candidate.notes)
        self._forget_cleared_value(sample_id, fraction, 'rg')

    def auto_select_rg(self, sample_id: str,
                       fraction: Optional[str] = None) -> Optional[ResultCandidate]:
        """Pick and store the default Rg for a sample (most-extrapolated first).

        Never overwrites a hand-entered Rg ('user') or an explicit pick ('picked');
        returns the chosen candidate, or None if no SLS Rg is available. Labeled,
        never silent. With nothing to pick, clears a stored value the program chose
        unless it is a loaded one whose source a reload leaves unlisted until its fit is
        re-run, its inputs unchanged since the load (`_sls_rg_candidates_uncached` states
        the rule).
        """
        r = self.workspace.samples[sample_id].result_for(fraction)
        if r.rg_source in DELIBERATE_TIERS and r.rg_nm is not None:
            return None
        cands = self.sls_rg_candidates(sample_id, fraction)
        chosen = select_default_candidate(cands)
        if chosen is not None:
            self.set_sample_rg(sample_id, chosen, fraction)
        elif (r.rg_nm is not None
              and not self._keeps_loaded_value(sample_id, fraction, 'rg', cands)):
            self._clear_program_value(sample_id, fraction, 'rg')
        return chosen

    def set_manual_rg(self, sample_id: str, rg_nm: float,
                      is_apparent: bool = False,
                      fraction: Optional[str] = None) -> None:
        """Record a hand-entered Rg (e.g. from external characterization).

        Marked provenance 'user' so a re-selection or a later Zimm run does not
        silently replace it. `is_apparent` defaults to thermodynamic (a hand-entered
        Rg is usually the best available value).
        """
        # isfinite too: hand-typed field, as for set_manual_rh.
        if not (math.isfinite(rg_nm) and rg_nm > 0):
            raise ValueError(f"rg_nm must be a positive finite number, got {rg_nm!r}.")
        r = self.workspace.samples[sample_id].result_for(fraction)
        r.rg_nm = float(rg_nm)
        r.rg_source = 'user'
        r.rg_apparent = bool(is_apparent)
        r.rg_label = 'user-entered'
        r.rg_se = None                    # a hand-entered value carries no statistical SE
        r.rg_se_estimator = None          # ... and no estimator provenance; clear any stale tag
        r.rg_se_basis, r.rg_se_n, r.rg_se_n_max = '', None, None   # ... and no basis
        r.rg_range_lower = r.rg_range_upper = None   # ... and no range
        r.rg_noise_choice = None          # ... and no shape fit's noise choice
        r.rg_model_dependent = False      # a hand-entered Rg assumes no shape; clear any stale flag
        r.rg_model = ''
        r.rg_degenerate = False           # ... and any degenerate flag
        set_result_key(r, 'rg', 'user', None)
        # A typed value names no failed check, and says why it has no ±.
        set_value_notes(r, 'rg', (no_pm('rg_se', 'entered_by_hand'),))
        self._forget_cleared_value(sample_id, fraction, 'rg')

    def sls_mw_candidates(self, sample_id: str,
                          fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available SLS-derived Mw values for a sample, each with provenance: its own
        (memoized by `_sls_cached` under the run signature — see
        `_sls_mw_candidates_uncached`), then those of every other sample of its material
        (`_sibling_candidates`)."""
        # A new list — see sls_rg_candidates (don't let a caller poison the memo).
        return (list(self._own_sls_mw_candidates(sample_id, fraction))
                + self._sibling_candidates(sample_id, fraction,
                                           self._own_sls_mw_candidates))

    def _own_sls_mw_candidates(self, sample_id: str,
                               fraction: Optional[str]) -> List[ResultCandidate]:
        """The sample's own Mw candidates, memoized (`_sls_cached`); never mutated."""
        return self._sls_cached(
            'mw', sample_id, fraction,
            lambda: self._sls_mw_candidates_uncached(sample_id, fraction))

    def _sls_mw_candidates_uncached(self, sample_id: str,
                                    fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available SLS-derived Mw values for a sample, each with provenance.

        tier 3  Zimm / Berry (thermodynamic, needs >= 2 concentrations);
        tier 2  Debye or Guinier per series key (apparent), on the series the SLS tab
                fits there, as in the Rg builder.
        Unlike Rg, **Mw is calibration-dependent** -- an uncalibrated run gives an
        arbitrary-scale Mw, flagged in the label, and so does a series with no
        concentration entered (the placeholder c, `no_concentration`). For scaling plots
        the trustworthy Mw is usually the hand-entered one (e.g. characterized in water);
        that is offered separately as the 'user' value and preferred by the defaults. An Mw
        whose verdict fails for a cause other than its scale names that cause on its
        label and is never the passive default, at either tier, and the tier-2 values
        are never the default beside a finite tier-3 one: the withhold rule
        `_sls_rg_candidates_uncached`'s docstring states. Its scale alone withholds it
        only beside a candidate of its tier with fewer scale causes
        (`_fewer_scale_causes_first`).
        """
        cands: List[ResultCandidate] = []
        try:
            pairs = self._masked_rayleigh_pairs(sample_id, fraction)
        except Exception:  # noqa: BLE001 — no reference, no candidates
            return cands
        rr = [r for _iid, r in pairs]
        if not self._offers_cross_sample_candidates(rr):
            return cands
        nonzero = [(iid, r) for iid, r in pairs if r.concentration_g_per_mL != 0]
        n_conc = _concentration_count(r.concentration_g_per_mL for _iid, r in nonzero)

        if n_conc >= 2:
            for method in ('zimm', 'berry'):
                try:
                    res = sls_engine.zimm_analysis(
                        rr, method=method, estimator=self.settings.se_estimator,
                        qrg_max_valid=self.settings.guinier_qrg_max)
                except Exception:  # noqa: BLE001 — candidate isolation
                    continue
                if not np.isfinite(res.mw_g_per_mol):
                    continue
                r2 = float(res.r_squared)
                extrap_kind, extrap_source_id = extrapolation_result_key(method)
                suffix = _flag_suffix(res, 'mw_reliable')
                se_basis, se_n = basis_pair(res, 'mw_se')
                se_n_max = basis_n_max(res, 'mw_se')
                cands.append(ResultCandidate(
                    value=float(res.mw_g_per_mol),
                    label=(f"{method.capitalize()} extrapolation, "
                           f"{res.n_concentrations} concentrations (thermodynamic"
                           f"{_scale_clauses(res)}, R² = {_fmt_r2(r2)}){suffix}"),
                    kind=extrap_kind, is_apparent=False, tier=3,
                    # Zimm first at tier 3 (`_sls_rg_candidates_uncached` states the rule).
                    quality=_TIER3_METHOD_ORDER[method], quality_kind='zimm_first',
                    source_id=extrap_source_id,
                    value_se=unc.se_or_none(getattr(res, 'mw_se', None)),
                    value_se_estimator=getattr(res, 'se_estimator', None),
                    value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
                    **_scale_provenance(res),
                    notes=_flag_notes(res, 'mw_reliable', pm='mw_se'),
                    auto_selectable=not suffix))

        for choice in _series_choices(nonzero).values():
            r = choice.rayleigh
            # Both calls seed the Settings qRg limit like every other qRg-verdict site (the
            # seeding scan cannot see through `fn`, so this pair is seeded by hand). Each
            # fit's Mw verdict gates its own passive default through its label's suffix
            # (`_guinier_suffix`): a Debye Mw past the qRg limit carries that clause like
            # any other non-scale cause. The Debye fit decides this series' default, as in
            # the Rg builder, and Guinier's label states its own facts and not that rule
            # (that builder's docstring states both).
            debye_offered = False
            for method, fn, extra in (
                    ('debye', sls_engine.debye_analysis,
                     {'qrg_max_valid': self.settings.guinier_qrg_max}),
                    ('guinier', sls_engine.guinier_analysis,
                     {'qrg_max_valid': self.settings.guinier_qrg_max})):
                try:
                    res = fn(r, estimator=self.settings.se_estimator, **extra)
                except Exception:  # noqa: BLE001 — candidate isolation
                    continue
                if not np.isfinite(res.mw_apparent_g_per_mol):
                    continue
                cands.append(self._per_series_mw_candidate(
                    method, res, choice, decided=method == 'guinier' and debye_offered))
                if method == 'debye':
                    debye_offered = True

        # The single-angle ladders the user has RUN, one candidate each: apparent,
        # angle-labeled, and never the passive default. Placed after
        # the per-concentration loop so the picker lists it below Debye/Guinier at the same
        # tier, and offered whatever its scale flags say, as every SLS Mw is (see
        # `_ladder_mw_candidate`).
        for lad in self._ladder_fits(sample_id, fraction, [r for _iid, r in nonzero]):
            if np.isfinite(lad.mw_apparent_g_per_mol):
                cands.append(self._ladder_mw_candidate(lad))

        # model-DEPENDENT form-factor Mw, offered under the withhold rule like the rest:
        # its scale on its label, a non-scale failure as its clause and never the default
        # (`_form_factor_mw_candidate`). Same tier as the agnostic sibling; flagged
        # model_dependent so it never auto-wins a tie. Mw is offered as Rg is
        # (`_form_factor_candidates`).
        for model, sols in self._form_factor_solutions_by_model(sample_id, fraction).items():
            cands.extend(self._form_factor_candidates(model, sols, 'mw'))
        _no_fall_through(cands)
        _fewer_scale_causes_first(cands)
        return cands

    def set_sample_mw(self, sample_id: str, candidate: ResultCandidate,
                      fraction: Optional[str] = None, *, explicit: bool = False) -> None:
        """Store a chosen SLS-derived Mw candidate as the sample/fraction's Mw
        (explicit pick; overrides any previous value, including a hand-entered one).
        `explicit=True` marks the source 'picked' (a deliberate user choice a later
        passive auto-select must not clobber); the default fill leaves it 'computed'."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        r.mw_g_per_mol = float(candidate.value)
        r.mw_source = 'picked' if explicit else 'computed'
        r.mw_apparent = bool(candidate.is_apparent)
        r.mw_label = candidate.label
        r.mw_se = candidate.value_se
        r.mw_se_estimator = candidate.value_se_estimator  # copied provenance (invariant-8 Clause A)
        r.mw_se_basis, r.mw_se_n = candidate.value_se_basis, candidate.value_se_n  # and its basis
        r.mw_se_n_max = candidate.value_se_n_max   # ... and its largest count
        r.mw_range_lower, r.mw_range_upper = _stored_range(candidate.value_range)
        r.mw_noise_choice = candidate.value_noise_choice  # copied provenance, as the estimator
        r.mw_model_dependent = bool(candidate.model_dependent)  # orthogonal axis (not mw_apparent)
        r.mw_model = candidate.model
        r.mw_degenerate = bool(candidate.degenerate)  # one tier stronger than model_dependent
        # Carry the calibration flag as a real field off the candidate -- never
        # parse it back out of the human-readable label string.
        r.calibrated = candidate.calibrated
        r.standard_index_known = candidate.standard_index_known
        r.dn_dc_supplied = candidate.dn_dc_supplied
        r.concentration_supplied = candidate.concentration_supplied
        # ... and the wavelength the gates stand at: the source sample's, as it is now.
        r.mw_wavelength_nm = self._recorded_wavelength_nm(
            _source_sample_id(sample_id, candidate.source_id))
        set_result_key(r, 'mw', candidate.kind, candidate.source_id)
        notes = tuple(candidate.notes)
        if candidate.concentration_supplied is False:
            # Stored with the value as well as in its flag: a build that predates the flag
            # drops it and would read this Mw as absolute, but refuses whole a file holding
            # a note code it does not know, never half-reading it. It is the note
            # `SampleResult.scale_notes` composes from the flag, so a block showing both
            # draws it once.
            notes += (Note('no_concentration', ('value',)),)
        set_value_notes(r, 'mw', notes)
        self._forget_cleared_value(sample_id, fraction, 'mw')

    def auto_select_mw(self, sample_id: str,
                       fraction: Optional[str] = None) -> Optional[ResultCandidate]:
        """Pick and store the default Mw (most-extrapolated first); never overwrites
        a hand-entered Mw ('user') or an explicit pick ('picked'). With nothing to pick,
        clears a stored value the program chose unless it is a loaded one whose source a
        reload leaves unlisted until its fit is re-run, its inputs unchanged since the load
        (`_sls_rg_candidates_uncached` states the rule). Returns the chosen candidate, or
        None."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        if r.mw_source in DELIBERATE_TIERS and r.mw_g_per_mol is not None:
            return None
        cands = self.sls_mw_candidates(sample_id, fraction)
        chosen = select_default_candidate(cands)
        if chosen is not None:
            self.set_sample_mw(sample_id, chosen, fraction)
        elif (r.mw_g_per_mol is not None
              and not self._keeps_loaded_value(sample_id, fraction, 'mw', cands)):
            self._clear_program_value(sample_id, fraction, 'mw')
        return chosen

    def sls_a2_candidates(self, sample_id: str,
                          fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available SLS-derived A2 values for a sample, each with provenance: its own
        (memoized by `_sls_cached` under the run signature — see
        `_sls_a2_candidates_uncached`), then those of every other sample of its material
        (`_sibling_candidates`)."""
        # A new list — see sls_rg_candidates (don't let a caller poison the memo).
        return (list(self._own_sls_a2_candidates(sample_id, fraction))
                + self._sibling_candidates(sample_id, fraction,
                                           self._own_sls_a2_candidates))

    def _own_sls_a2_candidates(self, sample_id: str,
                               fraction: Optional[str]) -> List[ResultCandidate]:
        """The sample's own A2 candidates, memoized (`_sls_cached`); never mutated."""
        return self._sls_cached(
            'a2', sample_id, fraction,
            lambda: self._sls_a2_candidates_uncached(sample_id, fraction))

    def _sls_a2_candidates_uncached(self, sample_id: str,
                                    fraction: Optional[str] = None) -> List[ResultCandidate]:
        """Available SLS-derived A2 values for a sample, each with provenance.

        A2 is a second-virial (two-concentration) coefficient, so only the
        thermodynamic Zimm / Berry double extrapolation yields a THERMODYNAMIC one --
        there is no single-concentration A2 (Debye/Guinier give none). A single-angle
        LADDER does give one, and since 2026-09-03 it is offered: apparent
        (angle-contingent, tier 2), labeled with its angle and never the passive
        default -- see `_ladder_a2_candidate`. Like Mw, **A2 is
        calibration-dependent**: an uncalibrated run puts A2 on an arbitrary scale, and
        so does a missing dn/dc (K = 1). BOTH are recorded as real flags on each
        candidate (never parsed back out of the label).
        A Zimm / Berry A2 whose `a2_reliable` is down for a cause other than its scale
        names that cause on its label (`_flag_suffix`, the ladder's helper), the
        label `run_zimm` writes onto the sample included, and is never the passive
        default: the withhold rule `_sls_rg_candidates_uncached`'s docstring states. With
        no auto-selectable tier-2 A2, a sample whose tier-3 A2 values are all withheld
        has no passive A2 until the user picks one.
        A form-factor fit's A2 is not offered, a reason in the method: A2 is the
        concentration slope of the q → 0 intercept, and at q → 0 every form factor tends
        to 1, so a form-factor A2 is the number Zimm already reports, a model-flagged
        duplicate with no validity gain, unlike a form-factor Rg, whose shape extends its
        validity to larger qRg.
        Needs >= 2 concentrations and a solvent reference; empty otherwise.
        """
        cands: List[ResultCandidate] = []
        try:
            rr = self.masked_rayleigh(sample_id, fraction)
        except Exception:  # noqa: BLE001 — no reference, no candidates
            return cands
        if not self._offers_cross_sample_candidates(rr):
            return cands
        nonzero = [r for r in rr if r.concentration_g_per_mL != 0]
        n_conc = _concentration_count(r.concentration_g_per_mL for r in nonzero)
        if n_conc < 2:
            return cands
        for method in ('zimm', 'berry'):
            try:
                res = sls_engine.zimm_analysis(
                    rr, method=method, estimator=self.settings.se_estimator,
                    qrg_max_valid=self.settings.guinier_qrg_max)
            except Exception:  # noqa: BLE001 — candidate isolation
                continue
            if not np.isfinite(res.a2_mol_mL_per_g2):
                continue
            r2 = float(res.r_squared)
            cal_note = _scale_clauses(res)
            extrap_kind, extrap_source_id = extrapolation_result_key(method)
            suffix = _flag_suffix(res, 'a2_reliable')
            se_basis, se_n = basis_pair(res, 'a2_se')
            se_n_max = basis_n_max(res, 'a2_se')
            cands.append(ResultCandidate(
                value=float(res.a2_mol_mL_per_g2),
                label=(f"{method.capitalize()} extrapolation, "
                       f"{res.n_concentrations} concentrations (thermodynamic"
                       f"{cal_note}, R² = {_fmt_r2(r2)}){suffix}"),
                kind=extrap_kind, is_apparent=False, tier=3,
                # Zimm first at tier 3 (`_sls_rg_candidates_uncached` states the rule).
                quality=_TIER3_METHOD_ORDER[method], quality_kind='zimm_first',
                source_id=extrap_source_id,
                value_se=unc.se_or_none(getattr(res, 'a2_se', None)),
                value_se_estimator=getattr(res, 'se_estimator', None),
                value_se_basis=se_basis, value_se_n=se_n, value_se_n_max=se_n_max,
                **_scale_provenance(res),
                notes=_flag_notes(res, 'a2_reliable', pm='a2_se'),
                auto_selectable=not suffix))

        # The apparent ladder A2, one per stored ladder -- the Mw builder's sibling, offered
        # under the same rules, never the passive default. The `n_conc < 2` return above is not
        # in its way: a ladder needs two concentrations too, so a sample that fails that test
        # has no ladder to offer either.
        for lad in self._ladder_fits(sample_id, fraction, nonzero):
            if np.isfinite(lad.a2_apparent_mol_mL_per_g2):
                cands.append(self._ladder_a2_candidate(lad))
        _no_fall_through(cands)
        _fewer_scale_causes_first(cands)
        return cands

    def set_sample_a2(self, sample_id: str, candidate: ResultCandidate,
                      fraction: Optional[str] = None, *, explicit: bool = False) -> None:
        """Store a chosen SLS-derived A2 candidate as the sample/fraction's A2
        (explicit pick; overrides any previous value). Carries the calibration flag
        as a real field off the candidate -- never parsed from the label. A2 has no
        hand-entered path (unlike Mw): it is a solvent/T-specific interaction
        coefficient with no external 'standard' and is the y-axis the scaling plot
        fits, so only fit-derived candidates are offered. `explicit=True` marks the
        source 'picked' (a deliberate user choice a later passive auto-select must not
        clobber); the default fill leaves it 'computed'."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        r.a2_mol_mL_per_g2 = float(candidate.value)
        r.a2_source = 'picked' if explicit else 'computed'
        r.a2_apparent = bool(candidate.is_apparent)
        r.a2_label = candidate.label
        r.a2_se = candidate.value_se
        r.a2_se_estimator = candidate.value_se_estimator  # copied provenance (invariant-8 Clause A)
        r.a2_se_basis, r.a2_se_n = candidate.value_se_basis, candidate.value_se_n  # and its basis
        r.a2_se_n_max = candidate.value_se_n_max   # ... and its largest count
        r.a2_calibrated = candidate.calibrated
        r.a2_standard_index_known = candidate.standard_index_known
        r.a2_dn_dc_supplied = candidate.dn_dc_supplied
        r.a2_wavelength_nm = self._recorded_wavelength_nm(       # ... as the Mw's
            _source_sample_id(sample_id, candidate.source_id))
        set_result_key(r, 'a2', candidate.kind, candidate.source_id)
        set_value_notes(r, 'a2', candidate.notes)
        self._forget_cleared_value(sample_id, fraction, 'a2')

    def auto_select_a2(self, sample_id: str,
                       fraction: Optional[str] = None) -> Optional[float]:
        """Pick and store the default A2 (best-tier Zimm/Berry fit) for the A2-Mw
        scaling plot; never overwrites a hand-set A2 ('user', reserved for a future
        external-value path) or an explicit pick ('picked'). With nothing to pick, clears
        a stored value the program chose unless it is a loaded one whose source a reload
        leaves unlisted until its fit is re-run, its inputs unchanged since the load
        (`_sls_rg_candidates_uncached` states the rule). Returns the stored A2, or None if
        none could be computed. Labeled via `set_sample_a2`, never silent."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        if r.a2_source in DELIBERATE_TIERS:
            return r.a2_mol_mL_per_g2
        cands = self.sls_a2_candidates(sample_id, fraction)
        chosen = select_default_candidate(cands)
        if chosen is not None:
            self.set_sample_a2(sample_id, chosen, fraction)
            return r.a2_mol_mL_per_g2
        if (r.a2_mol_mL_per_g2 is not None
                and not self._keeps_loaded_value(sample_id, fraction, 'a2', cands)):
            self._clear_program_value(sample_id, fraction, 'a2')
        return None

    def compute_sample_rho(self, sample_id: str,
                           fraction: Optional[str] = None) -> SampleRho:
        """rho = Rg/Rh for a sample/fraction, from its stored Rg (SLS) and Rh (DLS).

        Requires both to be present (run a Zimm/Berry Rg in the SLS tab and select
        an Rh source first). rho is flagged apparent if EITHER input is apparent.

        No sample keys are passed to `compute_rho`. What holds: both inputs are read from
        ONE `result_for(fraction)` slot of this sample, and each was written there as this
        sample's own candidate (the passive default or a pick), a hand entry, or a pick of
        a candidate offered from another sample of the same polymer, solvent and nominal
        temperature (`_sibling_candidates`), the route by which DLS and SLS of one
        material measured at two wavelengths pair. What does not: a stored value is not
        re-checked against the samples' identities after it is written, and a picked one
        is not refreshed by a later Run of the sample it came from, so either can go
        stale; its label names its source. The engine keeps its optional key check as an
        API for library callers assembling the two values from separate sources.
        """
        r = self.workspace.samples[sample_id].result_for(fraction)
        if r.rg_nm is None or not np.isfinite(r.rg_nm):
            raise ValueError(
                "No Rg for this sample. Select an SLS Rg source (Zimm/Berry for a "
                "thermodynamic Rg, or Debye/Guinier for an apparent one), or enter "
                "one.")
        if r.rh_nm is None or not np.isfinite(r.rh_nm):
            raise ValueError(
                "No Rh for this sample. Select a DLS Rh source (or enter one) "
                "first.")
        # An Rg whose ± is a profile range forms no rho ±: carrying an uneven range through a
        # ratio needs a propagation method the delta method is not.
        ranged = r.holds_range('rg')
        rr = compute_rho(rg_nm=float(r.rg_nm), rh_nm=float(r.rh_nm),
                         rg_se=None if ranged else r.rg_se, rh_se=r.rh_se)
        is_apparent = bool(r.rg_apparent) or bool(r.rh_apparent)
        # rho_se is a ratio of the Rg and Rh REGRESSION SEs, so it inherits their
        # covariance estimator. Read that provenance from the STORED per-SE tags on
        # the SampleResult -- NOT from the current global setting, which may have been
        # switched since these SEs were computed (the durable bundle is not recomputed
        # on a switch). Disclose the opt-in: 'ols' if either
        # input SE is OLS, else 'hc3'; None when rho_se is absent or neither input SE is
        # a regression SE. Invariant 8 clause A: an OLS-derived rho ± is never shown
        # unlabeled (see also gui/cross_module.py, which renders this tag).
        if rr.rho_se is None:
            rho_estimator = None
        else:
            ests = {e for e in (r.rg_se_estimator, r.rh_se_estimator) if e}
            rho_estimator = 'ols' if 'ols' in ests else ('hc3' if ests else None)
        # Why each absent ± is absent. A ranged Rg's ± is its range, which forms no ± here:
        # that is the reason for the Rg's copy and for rho's, in place of "Rg has none".
        # Otherwise each copied ± carries the stored value's own record.
        notes = tuple(rr.notes)
        if ranged:
            notes = (tuple(n for n in notes if not (n.code == 'no_pm' and 'rho_se' in n.about))
                     + (no_pm(('rg_se', 'rho_se'), 'range_not_pm'),))
        else:
            notes += tuple(replace(n, about=('rg_se',)) for n in _pm_notes(r, 'rg_se'))
        notes += tuple(replace(n, about=('rh_se',)) for n in _pm_notes(r, 'rh_se'))
        rg_basis, rg_n = ('', None) if ranged else basis_pair(r, 'rg_se')
        rh_basis, rh_n = basis_pair(r, 'rh_se')
        rg_n_max = None if ranged else basis_n_max(r, 'rg_se')
        # A radius carrying a failed check of its own fails rho, which is still given.
        radii = ('rg', 'rh')
        flagged = tuple(RESULT_QUANTITY_TITLES[q] for q in radii if _input_flagged(r, q))
        notes += _formed_inputs_note('rho', 'radii', flagged, len(radii))
        return SampleRho(
            sample_id=sample_id, rho=rr.rho,
            rg_nm=float(r.rg_nm), rh_nm=float(r.rh_nm),
            rg_label=(r.rg_label or 'Rg'), rh_label=(r.rh_label or 'Rh'),
            rg_source=r.rg_source, rh_source=r.rh_source,
            is_apparent=is_apparent, interpretation=rr.interpretation,
            shape=rr.shape, rho_se=rr.rho_se, se_estimator=rho_estimator,
            rg_se=None if ranged else unc.se_or_none(r.rg_se),
            rh_se=unc.se_or_none(r.rh_se),
            rg_se_basis=rg_basis, rg_se_n=rg_n, rh_se_basis=rh_basis, rh_se_n=rh_n,
            rg_se_n_max=rg_n_max, rh_se_n_max=basis_n_max(r, 'rh_se'),
            rg_model_dependent=bool(getattr(r, 'rg_model_dependent', False)),
            rg_model=getattr(r, 'rg_model', ''),
            rg_degenerate=bool(getattr(r, 'rg_degenerate', False)),
            rho_reliable=not flagged,
            notes=notes)

    def samples_with_sls(self) -> List[str]:
        """Sample ids with SLS data -- the Cross-Sample universe.

        Both cross-sample analyses need SLS: rho needs Rg (and DLS for Rh), the
        scaling plots need Mw and Rg. A DLS-only sample cannot contribute to either,
        so the tab's include/exclude list is the SLS samples; each view (rho table,
        scaling plots) then filters this set by its own eligibility.
        """
        return [sid for sid, s in self.workspace.samples.items() if s.has_sls]

    # ----------------------------------------------------------------------
    # Cross-sample scaling plots (Rg-Mw, A2-Mw)
    # ----------------------------------------------------------------------
    @staticmethod
    def _scaling_point(res, quantity: str):
        """The (Mw, y) pair a fraction contributes to a `quantity` scaling plot, or
        None if it contributes no point. y is Rg / Rh / A2 by quantity. A log-log
        scaling fit needs an Mw a computation may read (`SampleResult.computable_mw`:
        finite, above zero, and not read off a non-positive intercept, so an Mw read off
        one contributes no point whatever its sign, a Berry 1/a² being positive) and a
        finite positive y (`finite_positive`) -- A2 can be negative in a poor solvent
        (no point).

        This is the single source of truth for "does this fraction sit on the scaling
        plot?", shared by samples_for_scaling (eligibility) and compute_scaling (the
        points it emits), so the offered set and the plotted set can never diverge.
        """
        m = res.computable_mw()
        yv = (res.rg_nm if quantity == 'rg'
              else res.rh_nm if quantity == 'rh'
              else res.a2_mol_mL_per_g2)
        if m is not None and finite_positive(yv):
            return m, float(yv)
        return None

    def samples_for_scaling(self, quantity: str = 'rg') -> List[str]:
        """Sample ids with at least one fraction yielding a usable scaling point
        (an Mw a computation may read and a positive y: Rg, Rh, or A2 for the A2 plot).

        Consults the SAME per-fraction enumeration compute_scaling emits points from
        (via the shared _scaling_point helper): a Mw series stored entirely in named
        fractions ("250k", "1M", ...) with an empty None fraction is still offered --
        it is eligible if ANY fraction contributes a point, not only the None fraction.
        """
        out = []
        for sid in self.workspace.samples:
            s = self.workspace.samples[sid]
            if any(self._scaling_point(s.result_for(frac), quantity) is not None
                   for frac in self.sample_fractions_any(sid)):
                out.append(sid)
        return out

    def interpret_exponent(self, exponent: float, quantity: str) -> str:
        """The short textual interpretation of a fitted scaling exponent for `quantity`."""
        return util.interpret_scaling_exponent(exponent, quantity)

    def _recorded_wavelength_nm(self, source_sample_id: str) -> Optional[float]:
        """The wavelength a stored Mw or A2 records beside its scale gates
        (`SampleResult.mw_wavelength_nm`, `a2_wavelength_nm`): the identity form
        (`core.data_models.round_wavelength_for_identity`, the one wavelength comparison)
        of the sample's one SLS wavelength at the write, read from its home
        (`Controller._sample_sls_wavelength_nm`), for the sample the value came from. None
        where that sample has no SLS series or the workspace no longer holds it."""
        lam = self._sample_sls_wavelength_nm(source_sample_id)
        return None if lam is None else round_wavelength_for_identity(lam)

    @staticmethod
    def _scale_state_wavelengths(sample_id: str, fraction: Optional[str],
                                 res) -> Dict[str, Any]:
        """The wavelength each value of `res`, held by (`sample_id`, `fraction`), that a
        scale gate can be about was measured at, keyed as `_plotted_scale_notes` lifts its
        gates (`_PLOTTED_SCALE_FIELD`: `mw` for the Mw, `y` for the A2): the value's own
        record (`SampleResult.mw_wavelength_nm`, `a2_wavelength_nm`), written beside its
        gates when the value was stored, so an edit, a merge or a move of the sample it
        came from since leaves it as measured. A value that records none gives its own
        unknown in its place, named by its holder, its fraction and its quantity, so it
        never matches a known wavelength or the unknown of any other value, another
        fraction's of the same sample included. What `_on_different_scales` pairs with
        each value's gates."""
        out: Dict[str, Any] = {}
        for quantity, about in _PLOTTED_SCALE_FIELD.items():
            lam = getattr(res, f'{quantity}_wavelength_nm', None)
            out[about] = (frozenset({lam}) if lam is not None
                          else ('unknown wavelength', sample_id, fraction, quantity))
        return out

    def compute_scaling(self, sample_ids: List[str],
                        quantity: str = 'rg') -> ScalingData:
        """Build the points + power-law fit for a scaling plot over `sample_ids`.

        quantity 'rg' -> Rg vs Mw (exponent nu); 'rh' -> Rh vs Mw (also a size
        exponent nu, Rh from DLS); 'a2' -> A2 vs Mw (exponent -a).
        Uses each sample's effective Mw (a hand-entered Mw wins). Samples without an
        Mw a computation may read, or with a non-positive y, are excluded (and counted,
        `_scaling_point`), and each whose Mw was read off a non-positive intercept is
        named by one `mw_left_out` record on the result's notes (`_mw_left_out_note`),
        since the count alone reads as a missing Mw. This is a
        homologous-series analysis -- the caller curates which samples to include;
        mixing polymers/solvents on one fit is the user's responsibility.

        The exponent fails a precondition (`fit.exponent_reliable`, `_exponent_verdict`)
        when a fitted point's Mw was formed with no concentration entered
        (`_mw_lacks_concentration`), its note on the fit naming those points: each such Mw
        is off by its own sample's concentration. It fails too when the fitted points do
        not all carry the same scale gates, or carry them at different wavelengths
        (`_on_different_scales`; on the 'a2' axis the A2's gates as well as the Mw's). A
        calibration or dn/dc missing on every point at one wavelength is a factor common
        to every point: it cancels in the log-log slope and fails nothing, and a branched
        point, plotted but not fitted, fails nothing.
        """
        if quantity not in ('rg', 'rh', 'a2'):
            raise ValueError(
                f"quantity must be 'rg', 'rh', or 'a2', got {quantity!r}.")
        labels, mw, y, ids = [], [], [], []
        b_mw, b_y, b_labels = [], [], []       # branched points: plotted, NOT fitted
        # Per-point provenance, parallel to each block (see `_scaling_point_source`).
        sources, b_sources = [], []
        arbitrary_scale = False
        model_dependent = False
        degenerate = False
        apparent = False
        excluded = 0
        scale_named: list = []                 # (point label, its scale gates)
        left_out_named: list = []              # (point label, its `mw_left_out` record)
        exponent_named: list = []              # fitted points' labels: Mw, no concentration
        fitted: list = []                      # each fitted point, as `_Entered`
        # One point per (sample, molecular-weight fraction): a Mw series of one
        # polymer stored as several fractions of one sample becomes several points.
        for sid in sample_ids:
            s = self.workspace.samples[sid]
            is_branched = self.sample_chain_type(sid) == 'branched'
            for frac in self.sample_fractions_any(sid):      # the table's unit list
                res = s.result_for(frac)
                wavelengths = self._scale_state_wavelengths(sid, frac, res)
                point = self._scaling_point(res, quantity)   # shared eligibility test
                if point is None:
                    excluded += 1
                    left_out_named.append((self._sample_label(sid, frac),
                                           _mw_left_out_note(res)))
                    continue
                m, yv = point
                # All four disclosure flags are PLOT-scoped and symmetric: set for ANY plotted point
                # (fitted or branched-hollow), BEFORE the branched `continue`. A plotted value on
                # an arbitrary scale, one that assumes a particle shape, or an apparent one is
                # worth surfacing even when it is a hollow branched point shown only for visual
                # comparison. (The caveat wording is about a plotted VALUE, not a claim that the
                # exponent itself is shape-contingent — a branched point is excluded from the fit.)
                if _result_arbitrary_scale(res, quantity):
                    arbitrary_scale = True
                    scale_named.append((self._sample_label(sid, frac),
                                        _plotted_scale_notes(res, quantity)))
                if _result_model_dependent(res, quantity):
                    model_dependent = True
                if _result_degenerate(res, quantity):
                    degenerate = True
                if _result_apparent(res, quantity):
                    apparent = True
                if is_branched:
                    # A branched chain contracts, so it must not bias the LINEAR
                    # scaling law -- keep it out of the fit but still plot it (drawn
                    # hollow). Untagged samples are treated as linear (the default).
                    b_mw.append(m); b_y.append(yv)
                    b_labels.append(self._sample_label(sid, frac))
                    b_sources.append(_scaling_point_source(res, quantity))
                    continue
                ids.append(sid)
                labels.append(self._sample_label(sid, frac))
                mw.append(m)
                y.append(yv)
                sources.append(_scaling_point_source(res, quantity))
                fitted.append((res, wavelengths, labels[-1]))
                if _mw_lacks_concentration(res):
                    exponent_named.append(labels[-1])
        fit = _exponent_verdict(fit_power_law(mw, y, estimator=self.settings.se_estimator),
                                exponent_named, fitted, quantity)
        return ScalingData(quantity=quantity, fit=fit, sample_ids=ids, labels=labels,
                           mw=mw, y=y, any_arbitrary_scale=arbitrary_scale,
                           n_excluded=excluded, branched_mw=b_mw, branched_y=b_y,
                           branched_labels=b_labels, any_model_dependent=model_dependent,
                           any_degenerate=degenerate, any_apparent=apparent,
                           sources=sources, branched_sources=b_sources,
                           notes=_relayed_notes(scale_named) + _relayed_notes(left_out_named))

    def sample_fractions_any(self, sample_id: str) -> List[Optional[str]]:
        """Distinct Mw-fraction labels across BOTH kinds (SLS for Rg, DLS for Rh), so a
        DLS-only branched sample (h needs only Rh) still enumerates its fractions.

        THE unit enumeration for every Cross-Sample surface -- the table rows, the
        auto-picks, the Fraction combo, the scaling points and both exports read this one
        list. A surface reading the SLS list alone shows (or drops) units the others do
        not: a row the Source panel could never be pointed at, a point the plot omits.

        Only the kinds the sample HAS contribute: `sample_fractions` answers [None] for a
        kind with no measurements, which is "the default fraction" for an unlabeled series
        but a phantom unit for an absent kind (an SLS-only sample stored in named
        fractions would grow an empty "(unlabeled)" row and an excluded point)."""
        fr: set = set()
        for kind in ('sls', 'dls'):
            if self.workspace.sample_measurements(sample_id, kind):
                fr |= set(self.sample_fractions(sample_id, kind))
        # A unit that HOLDS a value -- a hand-entered Mw / Rg / Rh on a key no
        # measurement carries any more (entered before the series was tagged) -- stays
        # enumerated: a user's value never leaves the table, the reference law or the
        # exports silently, as a user Mw is never overwritten (CLAUDE.md "Domain gotchas").
        # Only an EMPTY unit is the phantom the kind filter above removes.
        sample = self.workspace.samples.get(sample_id)
        if sample is not None:
            for frac, r in sample.fraction_results.items():
                if any(not absent(getattr(r, f, None))
                       for f in ('mw_g_per_mol', 'rg_nm', 'rh_nm')):
                    fr.add(frac)
        return sorted(fr, key=lambda f: (f is not None, f or '')) or [None]

    def compute_architecture(
            self, included_sample_ids: Optional[List[str]] = None,
            *, branching_model: str = 'regular_star') -> ArchitectureData:
        """Branching contraction factors g (from Rg) and h (from Rh) for the samples
        tagged Branched, against linear-only Rg-Mw and Rh-Mw laws fit to the samples
        tagged Linear (route 2).

        Chain-type tags are read from the samples themselves (`sample_chain_type`, a
        committed shared parameter set on the Data tab), restricted to
        `included_sample_ids` (all samples when None). The two laws are independent:
        `g` needs the Rg-Mw law + a branched Rg; `h` needs the Rh-Mw law + a branched
        Rh, so a sample can feed one and not the other. Each law needs >= 2 linear
        points at DISTINCT Mw and EXCLUDES branched points (non-circular). A branched
        sample's fractions sharing one Mw are treated as REPLICATES -> a ± = the
        replicate SEM; one fraction alone at its Mw hands the engine its stored radius's
        ±, basis pair and estimator, so g's or h's ± is that radius's through the power
        map, and is absent where the radius has none. Either way the reference law and the
        branched Mw it is read at are held exact: neither the law's fit uncertainty nor the
        Mw's own ± enters g's or h's ±. An Rg whose ± is a profile range forms no g ±,
        named for the range (`range_not_pm`), as rho's is (`compute_sample_rho`).

        `branching_model` selects how each `g` is READ ('regular_star' -> arm number;
        'random_tri' / 'random_tetra' -> a branching index n, Zimm & Stockmayer Eqs.
        47a/47b). It changes only the g reading, never the g value; `h` is unaffected
        (the branching-model reading applies to the scattering g only). Pure Python (no Qt).

        This is a homologous-series analysis, same contract as `compute_scaling`:
        the caller curates which samples to include, and
        mixing polymers/solvents in one reference law is the user's responsibility
        (combination doctrine rule 2, core/data_models.py -- the include/exclude
        list is the disclosure surface). The reference law is the more sensitive
        of the two, since a foreign linear point recalibrates every branched g.

        An Mw formed with no concentration entered (`_mw_lacks_concentration`) is off by
        its own sample's concentration, so it fails a precondition of what it enters: a
        linear point's, the exponent of each law it is fitted to (`exponent_reliable` on
        `rg_law` / `rh_law`, `_exponent_verdict`) and every g or h read against that law;
        a branched point's, its own g and h (`g_reliable`, `h_reliable`,
        `_factor_verdict`). Each note names those samples. The same verdicts fail when the
        Mw values entering them do not all carry the same scale gates, or carry them at
        different wavelengths (`_on_different_scales`): a law over its linear points, g or
        h over the branched point and every point its law was fitted over. A calibration
        or dn/dc missing on every point at one wavelength is a factor common to every Mw:
        it cancels in the law and in its reading at the branched Mw, and fails nothing.

        A fraction enters only with an Mw a computation may read (`_scaling_point`), and
        each fraction whose Mw was read off a non-positive intercept is named once by a
        `mw_left_out` record on the readout's notes (`_mw_left_out_note`), though both
        laws read it.
        """
        samples = self.workspace.samples
        included = (list(samples) if included_sample_ids is None
                    else [s for s in included_sample_ids if s in samples])
        uncalibrated = False           # any contributing Mw came from an uncalibrated run
        model_dependent = False        # any contributing Mw (or, for an Rg point, Rg) is a
        #                                shape-assuming form-factor value
        degenerate = False             # ... and rests on a user-selected zone of a shape fit
        apparent = False               # any contributing Mw, Rg or Rh is apparent

        scale_named: list = []                 # (point label, its Mw's scale gates)
        left_out_named: list = []              # (point label, its `mw_left_out` record)

        def _mw_uncalibrated(res, label: str) -> bool:
            if not res.mw_is_arbitrary_scale():
                return False
            if all(label != seen for seen, _n in scale_named):
                scale_named.append((label, _lifted_notes(
                    tuple(n for n in res.scale_notes() if 'mw_g_per_mol' in n.about), ())))
            return True

        # Model-dependence uses the shared `_result_model_dependent` (single-sourced with the
        # scaling path). Here every contributing point feeds an output (a linear point
        # feeds its law; a branched point feeds its g/h), so all are 'contributing'.

        # --- linear reference points (Rg and Rh independently) -------------------
        lin_rg_mw: List[float] = []; lin_rg: List[float] = []
        lin_rh_mw: List[float] = []; lin_rh: List[float] = []
        # Each law's fitted points whose Mw lacks a concentration, by label, and every
        # fitted point, as `_Entered`.
        lin_rg_named: List[str] = []; lin_rh_named: List[str] = []
        lin_rg_res: list = []; lin_rh_res: list = []
        branched: List[str] = []
        for sid in included:
            role = self.sample_chain_type(sid)
            if role == 'branched':
                branched.append(sid)
                continue
            if role != 'linear':
                continue
            s = samples[sid]
            for frac in self.sample_fractions_any(sid):
                res = s.result_for(frac)
                wavelengths = self._scale_state_wavelengths(sid, frac, res)
                lacks_c = _mw_lacks_concentration(res)
                left_out_named.append((self._sample_label(sid, frac), _mw_left_out_note(res)))
                pg = self._scaling_point(res, 'rg')
                if pg is not None:
                    lin_rg_mw.append(pg[0]); lin_rg.append(pg[1])
                    lin_rg_res.append((res, wavelengths, self._sample_label(sid, frac)))
                    uncalibrated |= _mw_uncalibrated(res, self._sample_label(sid, frac))
                    model_dependent |= _result_model_dependent(res, 'rg')
                    degenerate |= _result_degenerate(res, 'rg')
                    apparent |= _result_apparent(res, 'rg')
                    if lacks_c:
                        lin_rg_named.append(self._sample_label(sid, frac))
                ph = self._scaling_point(res, 'rh')
                if ph is not None:
                    lin_rh_mw.append(ph[0]); lin_rh.append(ph[1])
                    lin_rh_res.append((res, wavelengths, self._sample_label(sid, frac)))
                    uncalibrated |= _mw_uncalibrated(res, self._sample_label(sid, frac))
                    model_dependent |= _result_model_dependent(res, 'rh')
                    degenerate |= _result_degenerate(res, 'rh')
                    apparent |= _result_apparent(res, 'rh')
                    if lacks_c:
                        lin_rh_named.append(self._sample_label(sid, frac))

        est = self.settings.se_estimator
        rg_law = _exponent_verdict(fit_power_law(lin_rg_mw, lin_rg, estimator=est),
                                   lin_rg_named, lin_rg_res, 'rg')
        rh_law = _exponent_verdict(fit_power_law(lin_rh_mw, lin_rh, estimator=est),
                                   lin_rh_named, lin_rh_res, 'rh')
        # A law is usable when it fitted, which takes two points at distinct Mw
        # (`fit_valid`, False with a `too_few_samples` note otherwise), and when it can be
        # EVALUATED at a branched Mw below: a prefactor that left float range (NaN, see
        # fit_power_law) has no value at any Mw.
        rg_ok = rg_law.fit_valid and math.isfinite(rg_law.prefactor)
        rh_ok = rh_law.fit_valid and math.isfinite(rh_law.prefactor)
        rg_range = (min(lin_rg_mw), max(lin_rg_mw)) if rg_ok else None
        rh_range = (min(lin_rh_mw), max(lin_rh_mw)) if rh_ok else None

        def _pack(msg: str) -> ArchitectureData:
            return ArchitectureData(
                rg_law=rg_law, rh_law=rh_law, rg_mw_range=rg_range, rh_mw_range=rh_range,
                n_linear_rg=len(lin_rg_mw), n_linear_rh=len(lin_rh_mw), rows=[],
                any_uncalibrated_mw=uncalibrated, any_model_dependent=model_dependent,
                any_degenerate=degenerate, any_apparent=apparent, message=msg,
                notes=_relayed_notes(scale_named) + _relayed_notes(left_out_named))

        if not (rg_ok or rh_ok):
            # Name the precondition that actually failed: a law that fitted but whose
            # prefactor left float range cannot be read at any Mw, and telling the user
            # to tag more samples would name a step they have already taken.
            unrepresentable = [
                f'{lbl} (ν = {law.exponent:.3g})' for lbl, law in
                (('Rg', rg_law), ('Rh', rh_law))
                if law.fit_valid and not math.isfinite(law.prefactor)]
            if unrepresentable:
                return _pack('The fitted linear reference law for '
                             + ' and '.join(unrepresentable)
                             + ' has a prefactor outside floating-point range, so it cannot '
                             'be evaluated at any Mw — the linear points give a slope too '
                             'steep for a physical scaling law. Check the tagged Linear '
                             "samples' Mw and sizes.")
            return _pack('Tag samples Linear to fit the linear reference law(s), which need '
                         'at least two points at different Mw: two Linear samples, or two '
                         'Mw fractions of one, each with an Rg and/or Rh and an Mw.')
        if not branched:
            return _pack('Tag at least one Branched sample to compute g / h.')

        rows: List[ArchitectureRow] = []
        for sid in branched:
            s = samples[sid]
            rg_by_mw: Dict[float, List[float]] = {}
            rh_by_mw: Dict[float, List[float]] = {}
            # The fractions at each Mw whose Mw lacks a concentration, by label, and every
            # fraction at each Mw, as `_Entered`.
            rg_named_at: Dict[float, List[str]] = {}
            rh_named_at: Dict[float, List[str]] = {}
            rg_res_at: Dict[float, list] = {}
            rh_res_at: Dict[float, list] = {}
            for frac in self.sample_fractions_any(sid):
                res = s.result_for(frac)
                wavelengths = self._scale_state_wavelengths(sid, frac, res)
                lacks_c = _mw_lacks_concentration(res)
                left_out_named.append((self._sample_label(sid, frac), _mw_left_out_note(res)))
                pg = self._scaling_point(res, 'rg')
                if pg is not None:
                    rg_by_mw.setdefault(round(pg[0], 6), []).append(pg[1])
                    rg_res_at.setdefault(round(pg[0], 6), []).append(
                        (res, wavelengths, self._sample_label(sid, frac)))
                    uncalibrated |= _mw_uncalibrated(res, self._sample_label(sid, frac))
                    model_dependent |= _result_model_dependent(res, 'rg')
                    degenerate |= _result_degenerate(res, 'rg')
                    apparent |= _result_apparent(res, 'rg')
                    if lacks_c:
                        rg_named_at.setdefault(round(pg[0], 6), []).append(
                            self._sample_label(sid, frac))
                ph = self._scaling_point(res, 'rh')
                if ph is not None:
                    rh_by_mw.setdefault(round(ph[0], 6), []).append(ph[1])
                    rh_res_at.setdefault(round(ph[0], 6), []).append(
                        (res, wavelengths, self._sample_label(sid, frac)))
                    uncalibrated |= _mw_uncalibrated(res, self._sample_label(sid, frac))
                    model_dependent |= _result_model_dependent(res, 'rh')
                    degenerate |= _result_degenerate(res, 'rh')
                    apparent |= _result_apparent(res, 'rh')
                    if lacks_c:
                        rh_named_at.setdefault(round(ph[0], 6), []).append(
                            self._sample_label(sid, frac))
            for mw in sorted(set(rg_by_mw) | set(rh_by_mw)):
                g_res = h_res = None
                if rg_ok and mw in rg_by_mw:
                    rgs = rg_by_mw[mw]
                    # np.power saturates to inf where a Python-float `**` would raise.
                    rg_lin = rg_law.prefactor * float(np.power(mw, rg_law.exponent))
                    pm, ranged = _one_radius_pm(rg_res_at[mw], 'rg')
                    g_res = util.branching_contraction_factor(
                        rgs if len(rgs) > 1 else rgs[0], rg_lin, mw_branched=mw,
                        mw_linear_range=rg_range, n_linear_points=len(lin_rg_mw),
                        model=branching_model, **pm)
                    # A ranged Rg forms no g ±, its ± being the range: g's record of the
                    # absent ± names the range in place of "Rg has none".
                    kept = tuple(n for n in g_res.notes
                                 if not (n.code == 'no_pm' and 'g_se' in n.about))
                    if ranged and len(kept) < len(g_res.notes):
                        g_res = replace(g_res, notes=kept + (no_pm(('g_se',), 'range_not_pm'),))
                    g_res = _factor_verdict(g_res, 'g', lin_rg_named + rg_named_at.get(mw, []),
                                            lin_rg_res + rg_res_at[mw])
                if rh_ok and mw in rh_by_mw:
                    rhs = rh_by_mw[mw]
                    rh_lin = rh_law.prefactor * float(np.power(mw, rh_law.exponent))
                    pm, _ranged = _one_radius_pm(rh_res_at[mw], 'rh')
                    h_res = _factor_verdict(util.hydrodynamic_contraction_factor(
                        rhs if len(rhs) > 1 else rhs[0], rh_lin, mw_branched=mw,
                        mw_linear_range=rh_range, n_linear_points=len(lin_rh_mw), **pm), 'h',
                        lin_rh_named + rh_named_at.get(mw, []), lin_rh_res + rh_res_at[mw])
                if g_res is None and h_res is None:
                    continue
                comparison = util.compare_g_h(g_res.g if g_res is not None else None,
                                              h_res.h if h_res is not None else None)
                rows.append(ArchitectureRow(
                    sample_id=sid, label=self._sample_label(sid), mw=mw,
                    g_result=g_res, h_result=h_res, g_h_comparison=comparison))
        if not rows:
            # Branched samples are tagged, but none yielded a g or h: each needs the
            # matching linear reference law fitted AND its own Rg / Rh at a Mw. Without
            # this a Branched sample whose only radius lacks a valid law (e.g. Rg-only
            # while just the Rh law is fittable) would vanish with no explanation.
            return _pack('No g / h computed for the Branched sample(s): each needs the '
                         'matching linear reference law (≥2 Linear samples or fractions at '
                         'different Mw carrying that radius) AND its own Rg / Rh at a '
                         'molecular weight.')
        return ArchitectureData(
            rg_law=rg_law, rh_law=rh_law, rg_mw_range=rg_range, rh_mw_range=rh_range,
            n_linear_rg=len(lin_rg_mw), n_linear_rh=len(lin_rh_mw), rows=rows,
            any_uncalibrated_mw=uncalibrated, any_model_dependent=model_dependent,
            any_degenerate=degenerate, any_apparent=apparent, message='',
            notes=_relayed_notes(scale_named) + _relayed_notes(left_out_named))

    def _sample_label(self, sample_id: str,
                      fraction: Optional[str] = None) -> str:
        """A sample's display name, from `core.naming` -- the one builder the GUI
        surfaces share. Qt-free, so the exports and the controller read the same body.

        An unconfirmed sample reads '(unconfirmed sample)', never the raw
        `polymer|solvent|temperature` key: that key used to reach the DLS Summary table
        and the exported CSV, and a label names the sample, never its internal key. An
        id the workspace does not hold still raises, as it did -- a failed lookup's
        subject IS the id.
        """
        return sample_display_name(self.workspace.samples[sample_id], fraction)
