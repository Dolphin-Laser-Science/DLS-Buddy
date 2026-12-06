"""
app/result_notes.py
===================

The note, clause and suffix helpers the controller builds a result's labels and rows
from: the scale clauses of a scale-bearing label, the precondition notes behind a
flagged value and the label suffix they render to, the notes a durable copy or a pooled
relay carries beside its value, the left-out and replicate-verdict records, a
Summary row's flag text and passive lines, and what a value formed from flagged
stored values records. Also what keeps runs that share data from being read as
independent: the refusal of an average as a repeat, the records of averages that sit
beside their sources or share runs, and the withholding of a regression's standard
errors over points that are not independent (`_withhold_regression_ses`). None holds or
reads the controller's state; the controller imports them. Qt-free (invariant 5).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from core.workspace import (RESULT_VALUE_FIELDS, MeasurementResultRow, SampleResult,
                            is_row_flag)
from core.naming import bare_measurement_name, measurement_name
from core.note_registry import REGISTRY as _NOTE_REGISTRY
from core.notes import (RUN_IDS, SCALE_CODES, WHERE, WHERE_COUNT, WHERE_UNIT, Note,
                        RefusedInputs, find_notes, no_pm, no_pm_notes, qualifiers, render,
                        value_range)
from analysis import depolarization as depol_engine
from analysis import dls as dls_engine


# The scale gates a scale-bearing label states in its parenthetical (`_scale_clauses`);
# the suffix of a flagged label (`_precondition_clauses`) leaves them to it.
_LABEL_SCALE_CODES = frozenset({'uncalibrated', 'no_standard_index', 'no_dn_dc',
                                'no_concentration'})


# The verdict flags a stored sample value's failed checks fail, by quantity: those each
# Cross-Sample candidate builder hands `_flag_notes`, `_row_value_notes` or
# `_precondition_notes` when it builds the notes the value is stored with (a size
# distribution's peak carries its inversion's alpha caution beside its own verdict).
_STORED_VALUE_FLAGS: Mapping[str, Tuple[str, ...]] = {
    'mw': ('mw_reliable',), 'rg': ('rg_reliable',), 'a2': ('a2_reliable',),
    'rh': ('rh_reliable', 'alpha_reliable')}


def _input_flagged(res: SampleResult, quantity: str) -> bool:
    """Whether the stored `quantity` ('mw', 'rg', 'a2' or 'rh') of `res` is an input with
    its own flag down: it holds a precondition note about the value that fails one of that
    quantity's flags (`_STORED_VALUE_FLAGS`). A scale cause is not one
    (`_LABEL_SCALE_CODES`): the scale rules judge it where it matters and fail nothing
    where a common factor cancels. Nor is a note that fails no flag, a record or a
    qualifier, and a hand-entered value holds no precondition note. THE one test of it,
    for every value formed from a stored value."""
    found = find_notes(res, kind='precondition', about=RESULT_VALUE_FIELDS[quantity],
                       fails=_STORED_VALUE_FLAGS[quantity])
    return any(n.code not in _LABEL_SCALE_CODES for n in found)


def _formed_inputs_note(about: str, inputs: str, flagged: Sequence[str],
                        n: int) -> Tuple[Note, ...]:
    """The `inputs_flagged` note of a value formed from stored values, () when none of its
    inputs is flagged (`_input_flagged`). `about` is the formed value's field; `flagged`
    holds one name per flagged input (a radius, a point's label, the Mw), each printed
    once in front of the clause; `n` counts the inputs read and `inputs` says what they
    are, a token of the code's row."""
    if not flagged:
        return ()
    return (Note('inputs_flagged', (about,),
                 {'k': len(flagged), 'n': n, 'inputs': inputs,
                  WHERE: tuple(dict.fromkeys(flagged))}),)


# The partition's per-mode preconditions (`analysis.sls.mode_point_notes`), which each
# per-mode fit mints for its own mode and `run_mode_static` therefore does not copy.
_PER_MODE_CODES = frozenset({'points_undecayed_used', 'points_low_amplitude_used',
                             'partition_angle_spoiled', 'points_grid_end_used',
                             'partition_angle_grid_end'})


def _scale_clauses(res) -> str:
    """A result label's scale clauses, '' when the scale is known: the clause of each
    `uncalibrated`, `no_standard_index`, `no_dn_dc` and `no_concentration` note the fit
    carries (`analysis.sls.scale_notes`), once each, in its export form, so the label
    states the cause in the registry's words.

    An Mw or A2 can be on an arbitrary scale for independent reasons -- no calibration
    constant (dR arbitrary), a constant applied with the standard's refractive index blank
    (the (n_s/n_cal)^2 step not formed), no dn/dc (K = 1, so Kc/dR arbitrary), or, for an
    Mw, no concentration (the placeholder c, so Kc/dR arbitrary) -- and they can hold at
    once. THE one body for every label that states it: the offered
    CANDIDATE labels and the labels the Run writes onto `SampleResult`, which the
    Cross-Sample source picker shows as the value's provenance. Those two drifted apart
    once, because a label is a COPY of the reason; reading the fit's own notes keeps the
    copy and the cause one computation."""
    texts = [render(n, surface='export') for n in find_notes(res)
             if n.code in _LABEL_SCALE_CODES]
    return ''.join(f'; {t}' for t in dict.fromkeys(texts))


def _precondition_notes(result, flag) -> Tuple[Note, ...]:
    """Each precondition note on `result` that fails `flag` (its registry row's `fails`),
    once per clause it renders to, in order. `flag` is one flag field or a tuple of them, a
    note failing any of them counted once. The scale gates a label states in its
    parenthetical are left out (`_scale_clauses`). THE list behind a label's clause and the
    notes a stored value carries (`_precondition_clauses`, `_value_notes`)."""
    kept: Dict[str, Note] = {}
    for n in find_notes(result, kind='precondition', fails=flag):
        if n.code not in _LABEL_SCALE_CODES:
            kept.setdefault(render(n), n)
    return tuple(kept.values())


def _precondition_clauses(result, flag) -> str:
    """The clauses of `_precondition_notes`, joined by '; '; '' when there is none."""
    return '; '.join(render(n) for n in _precondition_notes(result, flag))


def _verdict_codes(source, about: str) -> FrozenSet[str]:
    """The verdict a value carries: the codes of the precondition notes `source` (a result
    or a tuple of notes) holds about `about`, the scale gates `_precondition_notes` leaves
    out left out (`_LABEL_SCALE_CODES`), and every note of another kind, the `no_pm` record
    among them. THE one reading of both sides when a pick is compared with the candidate
    its list holds under its key (`Controller.pick_state`): the notes stored with the pick
    about its value field (`set_value_notes`) and the candidate's about its `value`. Codes
    alone, never a label, which each writer composes in its own words."""
    return frozenset(n.code for n in find_notes(source, kind='precondition', about=about)
                     if n.code not in _LABEL_SCALE_CODES)


#: A Cross-Sample candidate's ± fields: its standard error, or the profile range in its
#: place (`analysis.utilities.ResultCandidate`). A candidate with either set has its ±.
CANDIDATE_PM_FIELDS: Tuple[str, ...] = ('value_se', 'value_range')


def _value_notes(notes) -> Tuple[Note, ...]:
    """`notes` re-aimed at the candidate's field each explains, as `ResultCandidate.notes`
    carries them: a `no_pm` record at its ± fields (`CANDIDATE_PM_FIELDS`), every other
    note at its `value`; a store re-aims them at the sample's fields (`set_value_notes`)."""
    return tuple(replace(n, about=CANDIDATE_PM_FIELDS if n.code == 'no_pm' else ('value',))
                 for n in notes)


def _pm_notes(source, se_attrs) -> Tuple[Note, ...]:
    """The `no_pm` record `source` (a result, a stored row or a tuple of notes) carries about
    the ± field a copy takes its ± from, `se_attrs` (one name, or several of which the first
    the source names wins): (the note,) as it stands, or () where the source names none,
    its ± reported or its value absent. A copy carries it re-aimed at its own ± field
    (`_value_notes`, `core.workspace.set_value_notes`), so it gives the reason the source
    decided and never decides one itself."""
    for attr in ((se_attrs,) if isinstance(se_attrs, str) else tuple(se_attrs)):
        found = find_notes(source, 'no_pm', about=attr)
        if found:
            return found[:1]
    return ()


def _candidate_no_pm(value, why: str) -> Tuple[Note, ...]:
    """The `no_pm` record of a candidate that withholds its ± itself, for `why` (a key of
    `core.notes.NO_PM_REASONS`), about its ± fields; () beside a value that is absent, whose
    own note is the word (`core.notes.no_pm_notes`' rule)."""
    return _value_notes(no_pm_notes(('value_se', value, None, why)))


#: The `ScalingData` field a plotted value's scale gates are lifted onto, by the value's
#: result quantity (`_plotted_scale_notes`): the Mw's onto `mw`, the A2's onto `y`. The one
#: home of those names; the cross-sample scale-state comparison keys each value's
#: wavelengths by them.
_PLOTTED_SCALE_FIELD = {'mw': 'mw', 'a2': 'y'}


def _plotted_scale_notes(res, quantity: str) -> Tuple[Note, ...]:
    """The scale gates of the values `res` plots on a `quantity`-vs-Mw axis pair (the
    `_result_arbitrary_scale` pair: its Mw always, its A2 on the 'a2' axis), lifted onto the
    `ScalingData` field that holds each (`_PLOTTED_SCALE_FIELD`): `mw`, or `y` for the A2."""
    out = []
    for n in res.scale_notes():
        if 'mw_g_per_mol' in n.about:
            out.append(replace(n, about=(_PLOTTED_SCALE_FIELD['mw'],)))
        elif quantity == 'a2' and 'a2_mol_mL_per_g2' in n.about:
            out.append(replace(n, about=(_PLOTTED_SCALE_FIELD['a2'],)))
    return tuple(out)


def _is_precondition(note: Note) -> bool:
    spec = _NOTE_REGISTRY.get(note.code)
    return spec is not None and spec.kind == 'precondition'


_CLASSICAL_WEIGHT = frozenset({'weighting.biganzoli-classical'})
# The fallback-weight records, how a fit was obtained when its sourced weight could not
# be formed and never a failed precondition: a pooled fit relays its inputs' by these.
_FALLBACK_WEIGHT_CODES = frozenset({'weight_fallback_uniform', 'weight_fallback_g1'})
# What a durable copy (a Summary row) or a pooled relay of a DLS fit carries beside its
# records, per source class: the qualifier codes relayed, and whether its non-scale
# preconditions are. An inversion relays its no-count-rate residual weight, which no label
# of the copy carries; a source whose own flag no relay counts relays its preconditions.
# A class not named here relays its records only.
_PASSIVE_RELAY: Dict[type, Tuple[frozenset, bool]] = {
    dls_engine.CumulantResult: (frozenset(), False),
    dls_engine.SingleExponentialResult: (frozenset(), False),
    dls_engine.DoubleExponentialResult: (frozenset(), False),
    dls_engine.KWWResult: (frozenset(), False),
    dls_engine.DistributionResult: (_CLASSICAL_WEIGHT, True),
    dls_engine.ContinResult: (_CLASSICAL_WEIGHT, False),
    dls_engine.ModeExtraction: (_CLASSICAL_WEIGHT, True),
}


def _passive_note_objects(res) -> Tuple[Note, ...]:
    """The notes a durable copy or a pooled relay of a fit carries beside its value rather
    than as its flag, as `core.notes.Note`: the qualifiers its class relays
    (`_PASSIVE_RELAY`), then its notes in order, each but a precondition, and a non-scale
    precondition too where its class relays them."""
    codes, preconditions = _PASSIVE_RELAY.get(type(res), (frozenset(), False))
    out: List[Note] = [q for q in qualifiers(res) if q.code in codes]
    for n in find_notes(res):
        if _is_precondition(n) and not (preconditions and n.code not in SCALE_CODES):
            continue
        out.append(n)
    return tuple(out)


def _lifted_notes(notes, about: Tuple[str, ...]) -> Tuple[Note, ...]:
    """`notes` as the result relaying them carries them: a note about the source's own
    attributes becomes one about `about` (the relaying result's field it explains), and
    a note about the whole source stays one about the whole result."""
    return tuple(replace(n, about=about) if n.about else n for n in notes)


def _relayed_notes(named, where_unit: str = '') -> Tuple[Note, ...]:
    """The notes of several sources, each distinct (code, values) once, the sources that
    carried it named in its `where` (`core.notes.render` prints them in front).

    `named` is [(source label, its notes)]: a run's name, or a point's coordinate in
    `where_unit`. First-seen order, a source once each; a note's `about` is the union of
    its copies'. A label of None names no source. The shape
    `analysis/dls/angular.py::_relayed_point_notes` relays a pooled fit's points in."""
    merged: Dict[tuple, list] = {}
    for label, notes in named:
        for n in notes:
            base = {k: v for k, v in n.values.items() if k not in (WHERE, WHERE_UNIT)}
            key = (n.code, tuple(sorted(base.items(), key=lambda kv: kv[0])))
            entry = merged.setdefault(key, [n, list(n.about), base, []])
            entry[1].extend(a for a in n.about if a not in entry[1])
            if label is not None and label not in entry[3]:
                entry[3].append(label)
    out = []
    for first, about, base, labels in merged.values():
        values = dict(base)
        if labels:
            values[WHERE] = tuple(labels)
            if where_unit:
                values[WHERE_UNIT] = where_unit
        out.append(replace(first, about=tuple(about), values=values))
    return tuple(out)


# Why a run was left out, by the code of its refusal's first note: the words the
# `run_left_out` record prints for each, its row's `cause` tokens, one per code a
# `RefusedInputs` in the engine carries.
_LEFT_OUT_CAUSES: Dict[str, str] = {
    'window_too_few_channels': 'too few channels in the window',
    'baseline_above_data': 'baseline ≥ the windowed peak',
    'weight_inputs_refused': 'residual weight not formed',
    'no_viscosity': 'no viscosity',
}


def _refusal_causes(exc: BaseException) -> Tuple[Note, ...]:
    """The notes a refusal names its cause by (`RefusedInputs.notes`), () for any other
    failure."""
    return tuple(exc.notes) if isinstance(exc, RefusedInputs) else ()


def _left_out_note(run: str, refusal: Sequence[Note] = ()) -> Note:
    """The `run_left_out` record of a run a fit could not take: its name, and the cause of
    the refusal's first note (`_LEFT_OUT_CAUSES`) beside it when the refusal named one."""
    cause = _LEFT_OUT_CAUSES.get(refusal[0].code) if refusal else None
    if cause is None:
        return Note('run_left_out', (), {'run': run})
    return Note('run_left_out', (), {'run': run, 'cause': cause})


def _counted_causes(flagged) -> Tuple[list, List[Tuple[int, Note]]]:
    """(the flagged fits, [(count, cause)]) over `flagged`, one tuple of precondition notes
    per fit: each cause (a code) once, in first-seen order, with the number of fits naming
    it and its values spanned (`core.notes.value_range`). The grouping behind the message
    rule for a verdict over combined results (`_replicate_verdict_notes`)."""
    fits = [tuple(dict.fromkeys(f)) for f in flagged if f]
    groups: Dict[str, list] = {}               # code -> [fits carrying it, its notes]
    for notes in fits:
        for n in notes:
            groups.setdefault(n.code, [0, []])[1].append(n)
        for code in {n.code for n in notes}:
            groups[code][0] += 1
    causes = []
    for count, notes in groups.values():
        keys = list(dict.fromkeys(k for n in notes for k in n.values))
        causes.append((count, replace(notes[0], values={
            k: value_range([n.values[k] for n in notes if k in n.values]) for k in keys})))
    return fits, causes


def _replicate_verdict_notes(flagged, n_total: int) -> Tuple[Note, ...]:
    """A written replicate average's verdict as its Table-2 row carries it, () when no fit
    is flagged: the `replicates_flagged` count of the flagged fits out of the `n_total`
    averaged, then each cause once with its values spanned, the fits naming it counted in
    its `where` when there is more than one cause -- the message rule for a verdict
    over combined results (each cause once, with its count and its value range: a cause is a
    code, its value the span of the values its fits carry), as notes, in the shape a pooled
    line's row carries its verdict (a count, then the causes), so its labels render it as
    theirs do (`_row_suffix`). Counted from the fits, never from their display names, which
    repeat. The averaging dialog draws the same notes (`Controller.average_dls_results`'
    `verdict`), so the dialog and the row cannot drift."""
    fits, causes = _counted_causes(flagged)
    if not fits:
        return ()
    out = [Note('replicates_flagged', ('rh_nm',), {'k': len(fits), 'n': int(n_total)})]
    for count, cause in causes:
        if len(causes) > 1:
            cause = replace(cause, values={**cause.values, WHERE: WHERE_COUNT.format(
                n=count, total=int(n_total), what='fits')})
        out.append(cause)
    return tuple(out)


def _row_flag_notes(source, about: Optional[Tuple[str, ...]] = None) -> Tuple[Note, ...]:
    """The precondition notes behind a flagged Summary value, () when it is not flagged:
    `source` (a fit, or one mode of it) is flagged when its `rh_reliable` is down or it
    did not succeed, and the notes are those failing one of the two, never a precondition
    the fit carries about another value (a negative PDI's). `about`, when given, re-targets
    them to the field of the fit that holds `source` (a double exponential's `mode1` /
    `mode2`)."""
    unreliable = (not getattr(source, 'rh_reliable', True)
                  or getattr(source, 'success', True) is False)
    if not unreliable:
        return ()
    notes = find_notes(source, kind='precondition', fails=('rh_reliable', 'success'))
    return _lifted_notes(notes, about) if about is not None else notes


def _with_where(note: Note, where) -> Note:
    """`note` relayed from `where` (`core.notes.render` prints it in front)."""
    return replace(note, values={**note.values, WHERE: where})


def _row_notes(flag_notes, res) -> Tuple[Note, ...]:
    """A Summary row's notes: the precondition notes behind its flag, then the passive
    notes its fit's own surfaces show (`_passive_note_objects`), each once."""
    passive = tuple(n for n in _passive_note_objects(res) if not _is_precondition(n))
    return tuple(dict.fromkeys((*flag_notes, *passive)))


def _row_flag_text(row, run_name=None) -> str:
    """Why a Summary row's value is flagged, '' when it is not: each note behind its flag
    (`core.workspace.is_row_flag`) rendered, each once, joined by '; '. A Table-1
    `MeasurementResultRow` or a Table-2 `SampleRhRow`, each carrying its verdict as notes.
    `run_name` (`Controller.current_run_name`) names the runs a stored note names
    (`core.notes.render`)."""
    return '; '.join(dict.fromkeys(render(n, run_name=run_name)
                                   for n in row.notes if is_row_flag(n)))


def _row_passive_lines(row: MeasurementResultRow) -> Dict[str, List[str]]:
    """A Summary row's notes that are not behind its flag, rendered, keyed by the
    attribute each is about ('' for the whole fit). A `no_pm` record is none of them: why
    a ± is absent is said where its ± would print (after the value and its marker, a ±
    column), never as a cell's passive line."""
    out: Dict[str, List[str]] = {}
    for n in row.notes:
        if not is_row_flag(n) and not (isinstance(n, Note) and n.code == 'no_pm'):
            out.setdefault(n.about[0] if n.about else '', []).append(render(n))
    return out


def _non_scale_notes(result, flag) -> Tuple[Note, ...]:
    """The notes behind each named flag that is down on `result`: () when every flag named
    is up (or the result carries none of them), else `_precondition_notes` of the down
    flags, which leaves the scale gates to the label's parenthetical. `flag` is one flag
    field or a tuple of them.

    THE one computation behind a flagged label's suffix (`_flag_suffix`), the notes the
    candidate carries (`_flag_notes`) and the SLS
    passive-default withhold, which reads that suffix
    (`Controller._sls_rg_candidates_uncached`), so a label never names a cause the
    selector or the Cross-Sample row ignored, nor the reverse."""
    flags = (flag,) if isinstance(flag, str) else tuple(flag)
    down = tuple(f for f in flags if not getattr(result, f, True))
    return _precondition_notes(result, down) if down else ()


def _non_scale_clauses(result, flag) -> str:
    """The clauses of `_non_scale_notes`, joined by '; '; '' when there is none."""
    return '; '.join(render(n) for n in _non_scale_notes(result, flag))


def _flag_notes(result, flag, pm=()) -> Tuple[Note, ...]:
    """The notes behind `_flag_suffix(result, flag)`, aimed at the candidate's `value`:
    what the candidate carrying that suffix carries. `pm` names the ± field of `result` the
    candidate copies its ± from (several where its class reports it in one of them), whose
    `no_pm` record the candidate carries too, aimed at its ± fields (`_pm_notes`)."""
    return _value_notes(_non_scale_notes(result, flag) + (_pm_notes(result, pm) if pm else ()))


def _clause_suffix(clauses: str) -> str:
    """A label's suffix for `clauses`: ' — ' and the clauses, '' when there are none. The
    clause says what the measurement is, never a verdict word: the note's kind is already
    the verdict."""
    return f" — {clauses}" if clauses else ''


def _flag_suffix(result, flag='rh_reliable') -> str:
    """The label suffix a flagged candidate carries into the picker, `SampleResult.rh_label`
    / `rg_label` and the export's source column: the clause of each precondition the fit
    names for that flag (`_non_scale_clauses`), so the reason is the one the DLS / SLS
    tab shows (one wording, one home -- the CONTIN sweep-edge candidate set the shape).
    `flag` names the result's own flag for the quantity offered: `rh_reliable` (the DLS
    tiers, a distribution peak among them), `rg_reliable` (the linear SLS family --
    Debye / Guinier / Zimm / Berry each carry one), or `mw_reliable` / `a2_reliable` on a
    scale-bearing label (an Mw or A2: `_guinier_suffix`, the Zimm / Berry candidates and
    the single-angle ladders), whose scale causes the label's parenthetical states
    (`_scale_clauses`); a tuple of flags states the clauses behind each one that is down,
    once each (a Gamma-vs-q^2 run's `_GAMMA_Q2_FLAGS`). Empty for an
    unflagged result, for a result that carries no such flag, and for a flag down with no
    note naming a cause other than the scale."""
    return _clause_suffix(_non_scale_clauses(result, flag))


# What a Gamma-vs-q^2 candidate's label states: its Rh verdict. How the line's rates sit
# on it (its intercept and R^2) is reported beside the value and is no verdict.
_GAMMA_Q2_FLAGS = ('rh_reliable',)


def _rh_row_notes(res, rh_attr: str = 'rh_nm', se_attr: str = 'rh_se') -> Tuple[Note, ...]:
    """The notes a Summary Table-2 row carries from the fit it records (`SampleRhRow.notes`):
    the preconditions failing one of the verdicts its Rh states (`_GAMMA_Q2_FLAGS`), and
    each failing no flag that is about the fit's Rh `rh_attr` or its ± `se_attr` (a
    replicate average fitted beside its own sources), re-aimed at the row's own `rh_nm` and
    `rh_se`; then the fit's `no_pm` record about `se_attr` (`_pm_notes`), re-aimed at the
    row's `rh_se`, where the row copies no ±."""
    out: List[Note] = []
    for n in find_notes(res, kind='precondition'):
        fails = _NOTE_REGISTRY[n.code].fails
        verdict = any(f in fails for f in _GAMMA_Q2_FLAGS)
        if not verdict and fails:
            continue
        on_rh, on_se = verdict or rh_attr in n.about, se_attr in n.about
        if on_rh or on_se:
            about = tuple(a for a, kept in (('rh_nm', on_rh), ('rh_se', on_se)) if kept)
            out.append(replace(n, about=about))
    out.extend(replace(n, about=('rh_se',)) for n in _pm_notes(res, se_attr))
    return tuple(dict.fromkeys(out))


def _row_suffix(row, flags=_GAMMA_Q2_FLAGS) -> str:
    """`_flag_suffix` for a durable Table-2 row, which carries its verdict as notes rather
    than flags (`SampleRhRow.notes`): the clause of each of its precondition notes that
    fails one of `flags`, the suffix a Gamma-vs-q^2 candidate's label carries."""
    return _clause_suffix(_precondition_clauses(row, flags))


def _row_value_notes(row, flags=_GAMMA_Q2_FLAGS) -> Tuple[Note, ...]:
    """The notes behind `_row_suffix(row, flags)`, aimed at a candidate's `value`."""
    return _value_notes(_precondition_notes(row, flags))


def _replicate_rh_notes(row) -> Tuple[Note, ...]:
    """The notes a replicate-average Rh carries, from its Summary row `row`: the row's
    verdict notes (`_row_value_notes`) and its `no_pm` record (`_pm_notes`), aimed at a
    candidate's fields. THE one expression behind the Run's write
    (`Controller._write_replicate_rh`) and the candidate the Rh builder lists from the
    row, so a pick the Run has just refreshed holds its candidate's verdict."""
    return _row_value_notes(row) + _value_notes(_pm_notes(row, 'rh_se'))


def _guinier_suffix(result) -> str:
    """The suffix of a single-concentration Mw candidate, Guinier or Debye: the clause of
    each non-scale precondition its `mw_reliable` fails, which also keeps the value out of
    the passive default (`Controller._sls_rg_candidates_uncached`). A Guinier fit whose
    largest MEASURED q*Rg exceeds the validity limit carries the engine's own regime
    sentence -- the flag used to stop at the SLS panel while the value went on into
    rho = Rg/Rh. A fit with no extractable Rg is NOT such a fit: its intercept Mw is
    reliable and defaults normally (only the Rg is withheld; the Mw's own verdict stands),
    which is why this reads `mw_reliable` and not the regime flag.
    Empty for a fit inside the regime. The wording is the fit's own note's clause, which
    names the limit the verdict actually read (`qrg_max_valid`, echoed on the result), so
    no surface can print a bound the predicate did not use. A Debye fit, read by the same
    candidate loop, names its non-scale causes here as the Guinier and the Zimm labels name
    theirs, a design that is ill-conditioned or a measurement past the qRg limit among them
    (one treatment of the Mw candidates)."""
    # Reads `mw_reliable`, the Mw verdict itself -- not `guinier_valid`, which is also
    # False when no Rg could be extracted, a state that does NOT flag the intercept
    # (only Rg is withheld; analysis/sls.py's guinier block names the reasoning). The
    # scale causes travel in the label's parenthetical (`_scale_clauses`), so a flag down
    # for them alone adds no suffix (`_flag_suffix`).
    return _flag_suffix(result, 'mw_reliable')


def _refuse_an_average_as_a_repeat(lms) -> None:
    """Raise if a selection handed to any averaging action holds a replicate average.

    An average is not a repeat, so it never enters another average (combination doctrine
    rule 1, core/data_models.py, which is this refusal's normative home). Counted beside its
    own sources it adds no scatter but raises N; beside independent runs it counts as one
    repeat while carrying a fraction of one run's variance. Either way the replicate +/-
    under-reports. Keyed on the item's own tag, never on its sources, so no source-id
    bookkeeping can go stale.
    """
    n_avg = sum(1 for lm in lms if lm.derived_kind == 'replicate_average')
    if n_avg:
        raise ValueError(
            f"The selection holds {n_avg} averaged run(s). An average is not a "
            f"repeat measurement, so it cannot enter another average: counted as one it "
            f"understates the replicate ±. Select the source runs instead of the average "
            f"(fit the average on its own to use its cleaner curve).")


def _averages_beside_their_sources(lms) -> list:
    """The replicate averages in `lms` that sit beside one or more of their own sources.

    An average used INSTEAD of its sources is sanctioned; one fitted BESIDE them is not
    independent of them, so a fit over both counts the same runs twice. "Not beside",
    never "never": this predicate feeds a default, a disclosure and a withheld ±, not a
    refusal, since a user's selection is theirs (CLAUDE.md invariant 4 clause 2). Its
    readers: the `auto_tick` default of `dls_sample_rows`, the overlap note of the pooled
    fits (`_pooled_run_inputs`, `run_mode_family_fits`) and their regression-SE withhold
    (`_withhold_regression_ses`), the sources `run_ddls` drops, and the passive Rh
    candidates' default. Keyed on the item's own tag and its recorded sources,
    the shape `_refuse_an_average_as_a_repeat` keys on.
    """
    ids = {lm.item_id for lm in lms}
    return [lm for lm in lms
            if lm.derived_kind == 'replicate_average'
            and ids.intersection(lm.derived_from or ())]


def _averages_sharing_a_run(lms) -> list:
    """Each pair of replicate averages in `lms` built from one or more of the same runs, as
    `(first, second)` in `lms` order, each pair once.

    Each of the two holds the shared run's data, so they are not independent of each other,
    and a fit over both counts that run twice whether or not the run itself is in the fit.
    A question apart from `_averages_beside_their_sources`, which `_ddls_stand_ins` reads to
    decide which sources an average stands in for: neither average stands in for the
    other, and both stay as the user selected them. This predicate feeds a withheld ±
    (`_withhold_regression_ses`) and a record, never a refusal, since a user's selection is
    theirs (CLAUDE.md invariant 4 clause 2). Keyed on each item's own tag and its recorded
    sources, as `_averages_beside_their_sources` is."""
    averages = [lm for lm in lms if lm.derived_kind == 'replicate_average']
    return [(first, second)
            for i, first in enumerate(averages) for second in averages[i + 1:]
            if set(first.derived_from or ()).intersection(second.derived_from or ())]


def _shared_run_notes(lms, about: Tuple[str, ...], run_name) -> Tuple[Note, ...]:
    """The `averages_share_runs` record of each pair of replicate averages in `lms` built
    from one or more of the same runs (`_averages_sharing_a_run`), about the fit's values
    `about`, naming the two averages and the runs they share, or () for none. A record, on
    every fit that holds such a pair (the pooled lines, the mode family and DDLS): the fit
    runs on the user's selection and counts each shared run once in each average, and a
    pooled line's regression ± is withheld beside it (`_withhold_regression_ses`).
    `run_name` maps an item id to the run's current name, None for a run the workspace no
    longer holds, which is then named by its item id."""
    return tuple(
        Note('averages_share_runs', about, {
            'averages': (measurement_name(first), measurement_name(second)),
            'runs': tuple(run_name(s) or s for s in first.derived_from
                          if s in second.derived_from)})
        for first, second in _averages_sharing_a_run(lms))


def _pooled_points_dependence(lms) -> str:
    """Why a pooled fit over `lms` holds points that are not independent, as the key of
    `core.notes.NO_PM_REASONS` its withheld ± is named by: 'average_beside_sources' for a
    replicate average beside one of its own sources (`_averages_beside_their_sources`),
    else 'points_share_run' for two averages that share a run (`_averages_sharing_a_run`);
    '' when its points are independent. Where both hold, the average beside its sources is
    the reason given, one per withheld ±."""
    if _averages_beside_their_sources(lms):
        return 'average_beside_sources'
    return 'points_share_run' if _averages_sharing_a_run(lms) else ''


def _pooled_points_dependent(lms) -> bool:
    """Whether a pooled fit over `lms` holds points that are not independent
    (`_pooled_points_dependence`). The one test every pooled line asks before it withholds
    its regression ± (`_withhold_regression_ses`)."""
    return bool(_pooled_points_dependence(lms))


def _average_overlap_notes(averages, by_id, about: Tuple[str, ...]) -> Tuple[Note, ...]:
    """The `average_beside_sources` note of each average fitted beside its own sources,
    about the fit's values `about`, since counting the sources' data twice moves each
    value, or () for none.

    `by_id` maps item_id to LoadedMeasurement over the POOLED set, so only the sources
    the fit actually holds are named. A precondition that fails no flag: the fit runs on
    the user's choice and its values stand, while its regression ± is withheld, since an
    average and its sources are not independent points (`_withhold_regression_ses`, whose
    `no_pm` note is about the ± fields). An older session's note is also about the ± it
    was stored beside.

    A Table 2 row keeps the note in the saved session (`_rh_row_notes`), so each run is
    stored by its bare name with its item id beside it (`RUN_IDS`: the average's, then
    each source's), and every surface prints it by `core.notes.render`'s run-name rule."""
    out = []
    for avg in averages:
        held = [s for s in avg.derived_from if s in by_id]
        out.append(Note('average_beside_sources', about, {
            'average': bare_measurement_name(avg),
            'sources': tuple(bare_measurement_name(by_id[s]) for s in held),
            RUN_IDS: (avg.item_id, *held)}))
    return tuple(out)


#: The regression SEs each pooled line's result reports, by result class: what
#: `_withhold_regression_ses` withholds when the line's points are not independent.
_REGRESSION_SE_FIELDS: Dict[type, Tuple[str, ...]] = {
    dls_engine.GammaQ2Result: ('d_se', 'rh_se', 'intercept_se'),
    dls_engine.ConcentrationExtrapolationResult: ('d0_se', 'rh0_se', 'kd_se'),
    dls_engine.ModeFamilyFitResult: ('d_se', 'rh_se', 'a_se', 'b_se', 'intercept_se'),
}

#: The regression SEs DDLS reports, by the channel whose line they come from: what
#: `_withhold_regression_ses` withholds when that channel's points are not independent.
#: D_t and its Stokes radius are the VV line's slope, D_r the VH line's intercept over 6,
#: so each line's points decide its own ± alone. Read off the engine's line rosters.
_DDLS_LINE_SE_FIELDS: Mapping[str, Tuple[str, ...]] = depol_engine.DDLS_LINE_SE_FIELDS


def _withhold_regression_ses(res, fields: Tuple[str, ...], lms) -> None:
    """Withhold the regression SEs `fields` of the pooled fit `res` over the points `lms`
    where those points are not independent (`_pooled_points_dependence`): each is set to
    None, and one `no_pm` note names the reason for those of them that stand beside a
    reported value. A field the engine reported a ± for, or whose absent ± it named in a
    `no_pm` note, stands beside its value; a field with neither has no value, and its
    value's own note is the word. The engine's note gives the field up, and is dropped
    once it names no field, so each ± keeps one reason. The values stand; beside an
    average's own sources they carry the `average_beside_sources` note
    (`_average_overlap_notes`). A line's `fields` are its result class's row of
    `_REGRESSION_SE_FIELDS`. Mutates `res`; does nothing over independent points."""
    # A statistical SE only where the fitted points are independent (CLAUDE.md invariant 8):
    # a fit pooling an average beside its own sources, or two averages sharing a run,
    # reports none.
    why = _pooled_points_dependence(lms)
    if not why:
        return
    named = {f for n in find_notes(res, 'no_pm') for f in n.about}
    about = tuple(f for f in fields if getattr(res, f) is not None or f in named)
    for name in fields:
        setattr(res, name, None)
    kept = []
    for n in res.notes:
        if n.code == 'no_pm' and set(n.about) & set(about):
            rest = tuple(f for f in n.about if f not in about)
            if rest:
                kept.append(replace(n, about=rest))
        else:
            kept.append(n)
    res.notes = tuple(kept) + ((no_pm(about, why),) if about else ())
