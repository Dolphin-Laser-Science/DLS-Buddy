"""The notes data model: what a note is, as data. The normative home of the model.

A **note** is one structured fact about one result, stated by whoever measured it: a
registry ``code``, the result attributes it is ``about`` (``()`` for the whole fit) and the
``values`` its clause prints. The engine mints ``Note(code, about, values)`` and never a
sentence, so no display text lives in ``analysis/`` (architecture invariant 1); the words
are the registry's, one row per code in ``core/note_registry.py``, and the remedies the
GUI's, one row per code in ``gui/note_text.py``. This module is the shape; where a note
goes and how its clause is worded are stated below.

Four kinds, each a :class:`NoteSpec` ``kind``:

* ``precondition`` -- a method's precondition failed on this run (invariant 4). The spec's
  ``fails`` names the flag FIELDS that failure sets False, several where one failure fails
  several. The relation is one way: a precondition note implies each flag it names is False
  on any class that carries it; a flag can be False with no note (the silent conditions,
  pinned by the family gate and allowed only to shrink), so a flag is never derived from
  its notes.
* ``record`` -- how the fit was obtained (a fallback weight, a dead channel, a dropped
  point). It reaches the export and the Summary tooltip, never the analysis tab.
* ``qualifier`` -- what the number is (apparent, the basis and count of its ±, an
  estimator, a weighting). Never minted: :func:`qualifiers` reads it off the result's typed
  fields.
* ``legacy`` -- a sentence from a session file older than the codes, carried as
  ``Note('legacy', (), {'text': ...})`` so it is shown rather than dropped.

``values`` holds JSON scalars (float, int, str, bool, None) or tuples of them, because a
note travels into session files; a numpy scalar is stored as its Python value. The
mapping is read-only and hashable, so a result that carries notes hashes as it did when
its notes were strings.

A result holds every note it has, of every kind, in one ``notes`` tuple of :class:`Note`;
:func:`has_note` and :func:`find_notes` read it by code and attribute, never by wording.

**Where a note goes.** A precondition is one lettered line in the notes block under the
surface that shows the result (``gui/notes_block.py``), one line per distinct code, and the
same letter at the value it is about; a scale gate is also the dash at its value. A record
reaches the Summary cell's tooltip and is never on the analysis tab, but for a residual
weight the fit fell back to: one plain line in the block, with no glyph, letter or marker,
since it fails no verdict. A qualifier is a word on the label of the value it qualifies,
always visible and never red, but for one the export alone names (``SCREEN_SILENT``) and one
true of every ± (``SURFACE_SILENT``), which no surface prints. In an export each kind is a
clause in the Comments cell. A
``no_pm`` record, why a ± is absent beside its value, is about that ± field alone. On screen
it stands where the ± would print: after the value and its marker, "10000 ⚠ᵃ (no ±: one
correlogram)", in a ± column, or in a range's place, its clause in the label's tooltip; never
a label's words, a line in the notes block or a Summary cell's passive line. A description
of a source that names its ± (a replicate average's written label, its Cross-Sample entry's
"(± SD/√N)") names the reason in the ±'s place. A column header over several values, each
with its own reason, carries them in its tooltip; a shape fit's zone row names none (its
range words are the caption's). In an export it
is the whole of the ± column's Comments clause about a ±, beside the value's own clauses.

**How a clause is worded.** One fact of at most ``CLAUSE_MAX`` characters, rendered at the
display's significant figures and shaped quantity, comparison, limit, section: "PDI 0.914 >
0.3, the cumulant limit (§3.2.1)". No verdict word (the kind is the verdict), no remedy, no
mechanism, none of ``BANNED_WORDS``; numbers only from the note's ``values``; and a fact
whose cause is ambiguous names no cause. A remedy is one imperative of at most
``REMEDY_MAX`` characters in ``gui/note_text.py``, shown on click. A note's ``values`` carry
numbers, the names of measured things (a run, a sample, a file, a mode family's label) and
the tokens its registry row spells (``NoteSpec.tokens``), never a display word the registry
cannot reword.
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, FrozenSet, Iterator, Optional, Tuple, Union

import numpy as np

from core.naming import _with_run_number, stored_run_name

KINDS: Tuple[str, ...] = ('precondition', 'record', 'qualifier', 'legacy')
#: The guide a registry row's section points into: a 'theory' row prints as a bare "(§N)", a
#: 'manual' row as "(Manual §N)" (the load notices, whose facts are file formats, and the
#: Cross-Sample pick marks, whose section is the Manual's on choosing the sources).
GUIDES: Tuple[str, ...] = ('theory', 'manual')
# The value keys `render` reserves for a relayed note's origin (its docstring).
WHERE, WHERE_UNIT = 'where', 'where_unit'
# The value key `render` reserves for the item ids of the runs a note names, and the names
# keys whose names it aligns with, in the order it lists their ids (`render`'s docstring).
RUN_IDS = 'run_ids'
RUN_NAME_KEYS: Tuple[str, ...] = ('run', 'runs', 'average', 'sources')
# The units a relayed note's coordinates are written in: a word `render` prints beside the
# `where` numbers, so it is spelled here as a clause's tokens are spelled in its row.
WHERE_UNITS: FrozenSet[str] = frozenset({'deg', 'g/mL'})
# The words a relayed note's `where` may carry besides measured names: which part of a fit
# the note is about (a double exponential's modes on the Summary row).
WHERE_WORDS: FrozenSet[str] = frozenset({'fast mode', 'slow mode', 'both modes'})
# A line over more sources than `NAME_MAX` counts them instead of naming them ("12 of 40
# runs"): its one template, and the nouns a surface may count.
WHERE_COUNT = '{n} of {total} {what}'
WHERE_NOUNS: FrozenSet[str] = frozenset({'runs', 'fits', 'points', 'angles', 'models',
                                         'samples', 'zones', 'concentrations'})
# The value keys that carry the names of measured things (a run, a sample, a file, a mode
# family's label, a pasted record's column), which are data and need no token in their row;
# a word the program itself writes under one, as under every other key, is a token its row
# spells (`WHERE_WORDS` for `where`).
NAMES_KEYS: FrozenSet[str] = frozenset({'run', 'runs', 'sources', 'average', 'averages',
                                        'label', 'family',
                                        'file', 'columns', WHERE})
# The names keys a mint site fills with a tuple, and the noun each counts: where the GUI draws
# a note (`render(..., counted=True)`) a tuple of more than `NAME_MAX` names prints inside its
# clause as "6 runs"; a replicate average's `sources` are its DLS runs.
NAMES_NOUNS: Mapping[str, str] = {'runs': 'runs', 'sources': 'runs', 'averages': 'averages',
                                  'columns': 'columns'}
# The value keys a stored note can lack, because its row gained the placeholder after the
# note was written: a clause ends `: {key}`, and `render` drops that ending from the clause
# of a note without the key (the registry gate holds every such row to that shape).
OPTIONAL_KEYS: FrozenSet[str] = frozenset({'cause'})

# The noise model a shape fit's uncertainty assumes, read off its `noise_model`,
# `replicate_arm_refused` and `noise_choice`: equal relative noise at every angle, the
# replicates' noise combined with equal relative noise, equal relative noise where
# replicates were carried but could not be used, and the replicates' noise alone or equal
# relative noise alone, chosen on a fit with replicates. Each qualifies the fit's ranges
# and reported ±.
NOISE_MODEL_CODES: Tuple[str, ...] = ('noise_equal_relative', 'noise_replicates',
                                      'noise_replicates_unused', 'noise_replicates_only',
                                      'noise_equal_relative_only')
# Why a fit carrying replicates did not use them, as `replicate_arm_refused` records it,
# and the words the `noise_replicates_unused` row spells for each.
REPLICATES_UNUSED_CAUSES: Mapping[str, str] = {
    'incomplete': 'some points lack them',
    'no_spread': 'they agree exactly',
    'mixed': 'they are of two kinds that cannot be combined',
}
# Why a ± is absent beside a reported value: the key the code that withholds it decides (a
# result's `*_absent` field holds it) and the words the `no_pm` row prints after "no ±: ".
# `{input}` names the value whose missing ± the absent one is formed from (`NO_PM_INPUTS`).
NO_PM_REASONS: Mapping[str, str] = {
    'one_correlogram': 'one correlogram',
    'average_beside_sources': 'an average is fitted beside its own runs',
    'points_share_run': 'two points share a run',
    'one_measurement': 'one measurement',
    'no_point_left_over': 'no point left over',
    'repeats_agree': 'the repeats agree exactly',
    'leverage_one': 'one point alone fixes a coefficient',
    'not_finite': 'a value in the calculation is not finite',
    'ill_conditioned': 'the design is too ill-conditioned',
    'not_converged': 'the fit did not converge',
    'on_bound': 'the value rests on a bound',
    'exact_fit': 'the points lie exactly on the fit',
    'input_without_pm': '{input} has none',
    'entered_by_hand': 'entered by hand',
    'range_not_pm': 'the Rg carries a range, not a ±',
    'repeats_not_used': 'one angle pair; the spread of its repeats is not used',
    'shape_not_determined': 'the data do not determine the shape',
    'intercept_nonpositive': 'the intercept is not positive',
    # the Mw, A2 or shape whose range is absent because the fit's size rests on its bound
    'size_on_bound': "the fit's size rests on a bound",
}
# The quantities a ± is formed from, spelled as the registry spells them: what `{input}` takes.
NO_PM_INPUTS: Tuple[str, ...] = ('D', 'D0', 'D_t', 'D_r', 'Rg', 'Rh', 'I_VV', 'I_VH')
# The endings of a result's range fields, a shape fit's profile range and its range across
# shapes: the ± fields `qualifiers` names a range's words about, and the ones a surface
# reads as a range on screen (`gui/notes_block.py:pm_shown`).
RANGE_ENDINGS: Tuple[str, ...] = ('_range', '_across_shapes')
# The bases a ± is formed on, each named beside the ± with its count: the scatter of a fit's
# points about the fit, the spread of repeat runs, and a ± formed from the ± of two other
# values. The token a `<q>_se_kind` field and a stored copy's `<f>_basis` hold; the qualifier
# naming each is `BASIS_PREFIX` + the token (`QUALIFIER_CODES`).
SE_BASES: Tuple[str, ...] = ('fit', 'repeats', 'combined')
BASIS_PREFIX = 'se_basis_'
# The qualifier codes the bases are named by, the one spelling a surface excludes or reads
# them by.
# A ± from repeats whose points' counts differ names the smallest and the largest, "± (2 to 5
# repeats)", by a row of its own: the repeats basis with a range of counts, never a basis of
# its own, so no `<f>_kind` or stored `<f>_basis` holds it. With the repeats code, the codes
# that name a ± from repeats.
REPEATS_RANGE_CODE = BASIS_PREFIX + 'repeats_range'
REPEATS_CODES: Tuple[str, ...] = (BASIS_PREFIX + 'repeats', REPEATS_RANGE_CODE)
BASIS_CODES: Tuple[str, ...] = (tuple(BASIS_PREFIX + basis for basis in SE_BASES)
                                + (REPEATS_RANGE_CODE,))
# The bases a count alone describes: what a result's `<f>_kind` field and a stored copy's
# `<f>_basis` can hold. A `combined` ± is named by its two inputs, which neither holds, so it
# is read off `COMBINED_SES` and never stored.
STORED_BASES: Tuple[str, ...] = tuple(b for b in SE_BASES if b != 'combined')
# The two values a ρ's ± is formed from, each with its ± field: the inputs whose bases a
# ratio of two stored radii names in its own basis's place (`inputs_basis_words`), and whose
# names the analysis ρ's own combined basis prints (`COMBINED_SES`).
RHO_INPUTS: Tuple[Tuple[str, str], ...] = (('Rg', 'rg_se'), ('Rh', 'rh_se'))
# The ± fields formed from the ± of two other values, by class (its qualified name, so this
# module imports nothing from analysis/; the registry gate resolves every name) and field,
# with the two inputs as the registry spells them (`NO_PM_INPUTS`): the DDLS rod's and
# ellipsoid's dimensions, drawn from D_t and D_r, and a ratio of two values.
_ROD_ELLIPSOID_INPUTS = ('D_t', 'D_r')
COMBINED_SES: Mapping[str, Mapping[str, Tuple[str, str]]] = {
    'analysis.depolarization.RodShapeResult': {
        f: _ROD_ELLIPSOID_INPUTS for f in ('length_se', 'diameter_se', 'aspect_ratio_se')},
    'analysis.depolarization.EllipsoidShapeResult': {
        f: _ROD_ELLIPSOID_INPUTS
        for f in ('semi_axis_polar_se', 'equatorial_radius_se', 'axial_ratio_se')},
    'analysis.utilities.RhoResult': {
        'rho_se': (RHO_INPUTS[0][0], RHO_INPUTS[1][0])},
    'analysis.depolarization.DepolarizationResult': {'rho_v_se': ('I_VV', 'I_VH')},
}
# The field holding the count of a fit's ± where the class holds the ± of more than one
# fit, by class and ± field: the points of the DDLS line each ± comes from. Every other fit's
# count is its `n_points`.
_VV_LINE, _VH_LINE = 'n_vv_points', 'n_vh_points'
SE_COUNT_FIELDS: Mapping[str, Mapping[str, str]] = {
    'analysis.depolarization.DDLSResult': {
        'd_t_se': _VV_LINE, 'rh_t_se': _VV_LINE, 'vv_intercept_se': _VV_LINE,
        'd_r_se': _VH_LINE, 'vh_slope_se': _VH_LINE, 'vh_intercept_se': _VH_LINE},
    'analysis.depolarization.SphereShapeResult': {
        'radius_trans_se': _VV_LINE, 'radius_rot_se': _VH_LINE},
}
# The qualifiers true of every ± the program reports, said once in the guides and on no
# surface: a surface's reader of `qualifiers` drops them
# (`gui/notes_block.py:shown_qualifiers`, `exporting/export.py:column_notes`). `qualifiers`
# still mints them, for the day a ± carries more.
SURFACE_SILENT: FrozenSet[str] = frozenset({'se_regression'})
# The points a fit's ± from repeats was carried through: an export's ± column names them
# beside the repeats' count, "± (3 repeats); over 15 fitted points", as "± (fit, 15 points)"
# names a fit's scatter's, while the screen's ± caption keeps "± (3 repeats)" and shows no
# count of points. `qualifiers` mints it; the screen's reader drops the codes of
# `SCREEN_SILENT` (`gui/notes_block.py:shown_qualifiers`).
FIT_POINTS_CODE = 'se_points'
SCREEN_SILENT: FrozenSet[str] = frozenset({FIT_POINTS_CODE})


def pm_held(result: Any, attr: str) -> bool:
    """Whether ``result`` holds a ± in its ± field ``attr`` (a ``*_se`` or a range, of
    ``RANGE_ENDINGS``): the field set and no ``no_pm`` record naming it, since a shape fit's
    range across shapes keeps its value tuple beside a range never formed, which that record
    names. The one test of a held ±: `qualifiers` names a range's words only about a held
    one, the screen shows a held range (`gui/notes_block.py:pm_shown`), the export writes a
    held ± (`exporting/export.py:_pm_held`, which adds finiteness) and a Cross-Sample pick
    stores a held range."""
    return getattr(result, attr, None) is not None and not has_note(result, 'no_pm', about=attr)


def _qualname(result: Any) -> str:
    return f'{type(result).__module__}.{type(result).__qualname__}'


def as_count(value: Any) -> Optional[int]:
    """A count of points or runs as a qualifier prints it: a positive int, else None."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return None
    return int(value) if value >= 1 else None


def se_basis(result: Any, attr: str) -> Optional[Tuple[str, Mapping[str, Any]]]:
    """The basis the held ± (`pm_held`) in ``result``'s ``attr`` is formed on, with the
    values its qualifier prints: ``('fit', {'n': points})``, ``('repeats', {'n': runs})`` or
    ``('combined', {'a': input, 'b': input})``; None for a ± not held or a basis the result
    does not record. The one reading of a ±'s basis: `qualifiers` names it, and a stored copy
    of a value records it from its source (`basis_pair`, `basis_n_max`).

    Read in this order, each from typed fields alone:

    1. A stored copy, a class carrying a ``<f>_basis`` field for one of its ± fields (a
       sample's stored result, a Summary row, a Cross-Sample candidate or ρ, and a branching
       factor g or h, whose ± takes a stored radius's basis or its repeats'): the ± field's
       own ``<f>_basis``, ``<f>_n`` and, where the class records it, ``<f>_n_max``, and
       nothing else, so a copy saved before its basis was recorded names none, and a ± with
       no recorded basis of its own (the ρ of two stored radii) names none;
    2. a field `COMBINED_SES` names: ``combined``, with its two inputs;
    3. the field's ``<f>_kind`` where the class records one: that token, of `STORED_BASES`
       ('none' or another word: no basis);
    4. ``se_source`` 'replicate': ``repeats``, ``n_replicates`` of them;
    5. a class carrying ``se_estimator``: ``fit``.

    A ``fit`` ± counts the points of its fit: the field `SE_COUNT_FIELDS` names for it, else
    ``n_points``. A ``repeats`` ± counts its runs, and where the points of a fit hold
    different counts its values carry the largest beside the smallest, ``{'n': 2, 'n_max':
    5}`` (``n_replicates_max`` on a result, ``<f>_n_max`` on a copy; `qualifiers` names that
    by `REPEATS_RANGE_CODE`). A count that is not a positive int names no basis, nor does a ±
    that is not a finite number (a cell that prints none)."""
    if not pm_held(result, attr):
        return None
    held = getattr(result, attr)
    if isinstance(held, (float, np.floating)) and not math.isfinite(float(held)):
        return None
    names = _field_names(result)
    if any(n.endswith('_se_basis') for n in names):
        basis, n = getattr(result, attr + '_basis', None), as_count(getattr(result, attr + '_n',
                                                                          None))
        if basis not in STORED_BASES or n is None:
            return None
        if basis == 'repeats':
            return basis, _repeats_values(n, getattr(result, attr + '_n_max', None))
        return basis, {'n': n}
    qualname = _qualname(result)
    inputs = COMBINED_SES.get(qualname, {}).get(attr)
    if inputs is not None:
        return 'combined', {'a': inputs[0], 'b': inputs[1]}
    if attr + '_kind' in names:
        basis = getattr(result, attr + '_kind', None)
        if basis not in STORED_BASES:
            return None
    elif getattr(result, 'se_source', None) == 'replicate':
        basis = 'repeats'
    elif 'se_estimator' in names:
        basis = 'fit'
    else:
        return None
    if basis == 'repeats':
        n = as_count(getattr(result, 'n_replicates', None))
        if n is None:
            return None
        return 'repeats', _repeats_values(n, getattr(result, 'n_replicates_max', None))
    n = fit_points(result, attr)
    return (basis, {'n': n}) if n is not None else None


def fit_points(result: Any, attr: str) -> Optional[int]:
    """The points of the fit ``result``'s ± in ``attr`` comes from: the field
    `SE_COUNT_FIELDS` names for it, else ``n_points``, as a positive int; None for a class that
    records none (one datum, a replicate average). What a ``fit`` basis counts, and what an
    export names beside a fit's ± from repeats (`FIT_POINTS_CODE`)."""
    return as_count(getattr(result, SE_COUNT_FIELDS.get(_qualname(result), {}).get(
        attr, 'n_points'), None))


def _repeats_values(n: int, n_max: Any) -> Mapping[str, int]:
    """A repeats basis's values: its smallest count, and its largest beside it only where it
    is a count above the smallest."""
    largest = as_count(n_max)
    return {'n': n, 'n_max': largest} if largest is not None and largest > n else {'n': n}


def basis_pair(result: Any, attr: str) -> Tuple[str, Optional[int]]:
    """What a stored copy of a value records of its ±'s basis, as its ``<f>_basis`` and
    ``<f>_n`` fields hold it: the basis of ``result``'s ``attr`` (`se_basis`) and its count,
    the smallest where a fit's points hold different counts (`basis_n_max` gives the
    largest), ``('fit', 12)`` or ``('repeats', 3)``; ``('', None)`` for none. A copy holds a
    count and no inputs, so a ``combined`` basis, which no stored quantity has, is recorded as
    none."""
    found = se_basis(result, attr)
    if found is None or found[0] not in STORED_BASES:
        return '', None
    return found[0], found[1]['n']


def basis_n_max(result: Any, attr: str) -> Optional[int]:
    """What a stored copy records in its ``<f>_n_max`` field beside `basis_pair`'s two: the
    largest count of a ± from repeats whose points hold different counts, None for any other
    ± (equal counts, a fit's scatter, none)."""
    found = se_basis(result, attr)
    return found[1].get('n_max') if found is not None and found[0] == 'repeats' else None


def copied_estimator(basis: str, estimator: Optional[str]) -> Optional[str]:
    """The estimator a copy of a ± records beside its basis token: ``estimator`` for a ± from
    a fit's scatter, None for a ± from repeats, which no regression estimator produced (a
    replicate standard error, or a fit's points' standard errors carried through it). The one
    home of that rule for every copy (a Cross-Sample candidate, a sample's stored result)."""
    return None if basis == 'repeats' else estimator


def pm_from_repeats(result: Any, attr: str) -> bool:
    """Whether the held ± in ``result``'s ``attr`` is formed from repeats (`se_basis`): a
    surface keys on it what is true of a fit's scatter alone (a width hint, the shared-blank
    tip), since neither holds of a ± from repeats."""
    found = se_basis(result, attr)
    return found is not None and found[0] == 'repeats'


def basis_words(note: 'Note', *, registry: Optional[Mapping[str, 'NoteSpec']] = None) -> str:
    """A basis qualifier's words where its place already says it is a ± (a ± column's cell,
    a basis column): its label word without the "± (" and ")" around it, "fit, 5 points",
    "3 repeats". The registry gate holds every basis row's label to that form."""
    return _bare(vocabulary(note, registry=registry))


def _bare(word: str) -> str:
    return word[3:-1] if word.startswith('± (') and word.endswith(')') else word


def basis_words_of(basis: str, values: Mapping[str, Any]) -> str:
    """`basis_words` for a ± a surface holds as numbers rather than as a result's field (a
    replicate average's summary row, its count from the stats it averages): the words the
    basis's registry row spells, "3 repeats"."""
    spec = _registry(None)[BASIS_PREFIX + basis]
    return _bare(spec.label.format(**{k: _shown(v, spec.precision.get(k, 3))
                                      for k, v in values.items()}))


def basis_note_about(result: Any, attr: str) -> Optional['Note']:
    """The qualifier of ``result`` naming the basis of its ± in ``attr`` (a code of
    `BASIS_CODES`), or None: the one selection every reader of a ±'s basis makes."""
    return next((q for q in qualifiers(result) if q.code in BASIS_CODES and attr in q.about),
                None)


def inputs_basis_words(result: Any, inputs: Iterable[Tuple[str, str]]) -> str:
    """The bases of the held ± a value is formed from, each after its input's name, "Rg:
    fit, 12 points; Rh: 3 repeats": what a ratio of two stored values (ρ) names where its
    own ± records none. ``inputs`` are ``(name, ± field)`` pairs; an input with no basis is
    left out, and '' for none."""
    parts = []
    for name, attr in inputs:
        note = basis_note_about(result, attr)
        if note is not None:
            parts.append(f'{name}: {basis_words(note)}')
    return '; '.join(parts)


def pm_basis_text(result: Any, attr: str, *, inputs: Iterable[Tuple[str, str]] = ()) -> str:
    """What a column of one ± per row says of ``result``'s ± in ``attr``, a cell beside the ±
    column (the DLS summary's and the architecture table's basis columns): the basis words of
    a held ± (`basis_words`, "fit, 5 points"), else, for a held ± whose basis is its
    ``inputs``' (ρ), their bases (`inputs_basis_words`); for a ± absent beside its value, the
    clause of its ``no_pm`` record ("no ±: one correlogram"); '' for neither."""
    note = basis_note_about(result, attr)
    if note is not None:
        return basis_words(note)
    if pm_held(result, attr):
        return inputs_basis_words(result, inputs)
    for n in notes_in(getattr(result, 'notes', ())):
        if isinstance(n, Note) and n.code == 'no_pm' and attr in n.about:
            return render(n, surface='export')
    return ''


def no_pm(about, reason: str, *, input: Optional[str] = None) -> Note:
    """The record that the ± of ``about`` (a field name, or a tuple of them, as `Note` takes
    it) is absent beside its value, and why: code ``no_pm``, its ``why`` the words
    `NO_PM_REASONS` spells for ``reason``, ``{input}`` filled with ``input`` (one of
    `NO_PM_INPUTS`) for the reason whose words name one. The one place a reason's key becomes
    words: a mint site passes the key, and the note stores the words, which the registry row
    spells as its tokens.

    Raises ValueError for a key not in the roster, an ``input`` given for a reason that names
    none, or a missing or unknown ``input`` for the one that does: each is a programming error
    at the mint site, never data."""
    if reason not in NO_PM_REASONS:
        raise ValueError(f'{reason!r} is no key of NO_PM_REASONS')
    names_input = '{input}' in NO_PM_REASONS[reason]
    if names_input and input not in NO_PM_INPUTS:
        raise ValueError(f'{reason!r} takes an input of NO_PM_INPUTS, not {input!r}')
    if not names_input and input is not None:
        raise ValueError(f'{reason!r} names no input; {input!r} was given')
    return Note('no_pm', about, {'why': NO_PM_REASONS[reason].format(input=input)})


def no_pm_notes(*rows) -> Tuple['Note', ...]:
    """The `no_pm` records of a result's ± fields, the one mint rule of every fit.

    Each row is `(se_field, value, se, why)`: the ± field, the value it is the ± of, the ±
    itself and why it is absent, a key of `NO_PM_REASONS` decided by the branch that withheld
    it, or the `(key, input)` pair `inherited_absent` gives. A field whose ± is None or not
    finite beside a finite value is named by one note, fields that share a reason by one note
    between them, in the rows' order. A reported ± is named by none, nor is a ± beside a value
    that is absent: the value's own note is the word there.

    A key of '' (or a `('', None)` pair) beside an absent ± says every gate the ± passed held
    it, so what left it absent is the arithmetic after them, an overflow or a zero term (a
    ratio at a zero term): 'not_finite'. Only a key the roster lacks is a mint site's error,
    which `no_pm` raises."""
    groups: dict = {}
    for field_name, value, se, why in rows:
        if ((se is None or not math.isfinite(se))
                and value is not None and math.isfinite(value)):
            key, name = why if isinstance(why, tuple) else (why, None)
            groups.setdefault(('not_finite' if key == '' else key, name),
                              []).append(field_name)
    return tuple(no_pm(tuple(fields), key, input=name)
                 for (key, name), fields in groups.items())


def inherited_absent(*inputs: Tuple[str, Optional[float]]) -> Tuple[str, Optional[str]]:
    """Why a ± formed from the ± of other values is absent, as `no_pm_notes` takes it:
    `('input_without_pm', name)` for the first of `inputs`, `(name, ±)` pairs in the order
    of `NO_PM_INPUTS`, whose ± is None; else `('not_finite', None)`, every input holding its
    ± and the propagation still giving none (a zero term, an overflow)."""
    for name, se in inputs:
        if se is None:
            return 'input_without_pm', name
    return 'not_finite', None


# The noise model a shape fit reports under, by the Noise model choice it recorded (the
# engine's `SHAPE_NOISE_CHOICES`, spelled here since `core/` imports nothing from the engine).
# A fit records its choice only where it ran on its replicate arm: Combined and the
# replicates' noise alone report under the replicates' noise model, equal noise alone under
# equal relative noise. A fit that records none ('') ran off that arm, under equal relative
# noise.
_NOISE_MODEL_OF_CHOICE: Mapping[str, str] = {
    'combined': 'replicates', 'replicates': 'replicates', 'equal_relative': 'equal_relative'}


def noise_model_code(choice: Any, noise_model: Optional[str] = None, *,
                     replicates_unused: bool = False) -> Optional[str]:
    """The qualifier code (`NOISE_MODEL_CODES`) naming the noise model a shape fit's ranges
    and ± assume, from the Noise model choice it ran under (`choice`) and the noise model it
    reports under (`noise_model`): under the replicates' noise, 'noise_replicates_only' for
    the choice 'replicates' and 'noise_replicates' (combined) for any other; under equal
    relative noise, 'noise_equal_relative_only' for the choice 'equal_relative', else
    'noise_replicates_unused' where replicates were carried but could not be used
    (`replicates_unused`), else 'noise_equal_relative'. A value stored from a fit keeps its
    choice alone, so `noise_model` None reads the model that choice implies
    (`_NOISE_MODEL_OF_CHOICE`), equal relative noise for no choice ('' or None). None for any
    other model (a test hook's known weights)."""
    if noise_model is None:
        noise_model = _NOISE_MODEL_OF_CHOICE.get(choice if isinstance(choice, str) else '',
                                                 'equal_relative')
    if noise_model == 'replicates':
        return 'noise_replicates_only' if choice == 'replicates' else 'noise_replicates'
    if noise_model == 'equal_relative':
        if choice == 'equal_relative':
            return 'noise_equal_relative_only'
        return 'noise_replicates_unused' if replicates_unused else 'noise_equal_relative'
    return None
# What `qualifiers` can mint: these codes, plus WEIGHTING_PREFIX + a recorded weighting.
QUALIFIER_CODES: FrozenSet[str] = frozenset({
    'apparent', 'mode_resolved', 'mode_family', 'cumulant_average', 'distribution_weighted',
    'model_weighted_view', 'se_regression', 'se_ols', 'profile_range',
    'se_excludes_inversion', 'rg_below_resolution', 'degenerate', 'model_dependent',
    'degenerate_pick', 'includes_model_dependent', 'includes_degenerate_pick',
    'branching_model_dependent', 'berry_past_zimm_limit', FIT_POINTS_CODE}) | frozenset(
    NOISE_MODEL_CODES) | frozenset(BASIS_CODES)
# The scale gates: preconditions of Mw and absolute A2 (a missing
# concentration, of Mw alone) that the GUI and the export compose from the typed fields,
# so a relay of a fit's preconditions leaves them out.
SCALE_CODES: FrozenSet[str] = frozenset({'uncalibrated', 'no_dn_dc', 'blank_unmeasured',
                                         'no_standard_index', 'no_concentration'})
WEIGHTING_PREFIX = 'weighting.'
WEIGHTING_FIELDS: Tuple[str, ...] = ('weighting', 'cumulant_weighting')
# The average a DLS result reports (invariant 7), keyed by the class's qualified name so
# this module imports nothing from analysis/; the registry gate resolves every name.
CUMULANT_AVERAGE_CLASSES: FrozenSet[str] = frozenset({
    'analysis.dls.cumulants.CumulantResult'})
DISTRIBUTION_WEIGHTED_CLASSES: FrozenSet[str] = frozenset({
    'analysis.dls.distributions.DistributionResult',
    'analysis.dls.distributions.ContinResult',
    'analysis.optical_model.WeightedDistributionResult'})
# A DLS mode family's value is one mode's, picked across angles (invariant 7); not the
# Sedlak partition's `mode_resolved`, which is one mode's share of the intensity.
MODE_FAMILY_CLASSES: FrozenSet[str] = frozenset({'analysis.dls.modes.ModeFamilyFitResult'})
# A stored sample result says per quantity what its value is: `<q>_apparent`,
# `<q>_model_dependent` and `<q>_degenerate`, each about the value field of its quantity
# prefix. The registry gate finds every such boolean and asks its prefix to be here.
VALUE_FIELDS: Mapping[str, str] = {'rh': 'rh_nm', 'mw': 'mw_g_per_mol', 'rg': 'rg_nm',
                                   'a2': 'a2_mol_mL_per_g2'}
PER_QUANTITY_FLAGS: Tuple[str, ...] = ('_apparent', '_model_dependent', '_degenerate')

# The wording rule's mechanical half (the whole rule is the module docstring's).
CLAUSE_MAX = 80   # characters of a clause rendered for the screen, its section included
REMEDY_MAX = 90   # characters of a remedy in gui/note_text.py
BANNED_WORDS: Tuple[str, ...] = ('may', 'might', 'typically', 'generally', 'consider',
                                 'note that', 'please', 'it is possible', 'in principle')
# The kind is the verdict, so a clause never says it.
VERDICT_WORDS: Tuple[str, ...] = ('unreliable', 'reliable', 'invalid', 'warning', 'caution',
                                  'suspect', 'untrustworthy')
# A clause states a fact, never what to do: none of these as the first word of the clause
# or of a part after ';', ':', ' -- ' or ' — '.
REMEDY_VERBS: Tuple[str, ...] = ('measure', 'widen', 'prefer', 'refit', 'enter', 'check', 'try',
                                 'use', 'drop', 'select', 'pick', 'lower', 'raise', 'increase',
                                 'decrease', 'remove', 'rerun', 'set', 'supply', 'load', 'run')


def _plain(value: Any) -> Any:
    """A note value as a JSON-ready scalar: a numpy scalar becomes its Python value, a list
    or tuple a tuple of plain values."""
    if isinstance(value, (list, tuple)):
        return tuple(_plain(v) for v in value)
    item = getattr(value, 'item', None)
    if callable(item) and not isinstance(value, (str, bytes)):
        try:
            return item()
        except (TypeError, ValueError):
            return value
    return value


class NoteValues(Mapping):
    """A read-only, hashable mapping of a note's values (``Note.values``)."""

    __slots__ = ('_d',)

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        self._d = {str(k): _plain(v) for k, v in dict(values or {}).items()}

    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def __hash__(self) -> int:
        return hash(tuple(sorted(self._d.items(), key=lambda kv: kv[0])))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mapping) and self._d == dict(other)

    def __repr__(self) -> str:
        return repr(self._d)


@dataclass(frozen=True)
class Note:
    """One fact about one result: a registry code, what it is about, and its values."""

    code: str
    about: Tuple[str, ...] = ()
    values: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        about = (self.about,) if isinstance(self.about, str) else tuple(self.about)
        object.__setattr__(self, 'about', about)
        object.__setattr__(self, 'values', NoteValues(self.values))


@dataclass(frozen=True)
class NoteSpec:
    """One registry row: the code's kind, its one-clause template, its guide section, the
    flag fields a precondition fails, and representative values the gate renders it at.

    ``label`` is a qualifier's word on a row or column label (``vocabulary``), '' where
    the clause itself is the word. ``precision`` gives a placeholder its own significant
    figures where the display's would print two different values alike: a recorded input,
    a temperature, a key that names a sample."""

    kind: str
    clause: str
    section: str = ''
    fails: Tuple[str, ...] = ()
    example: Mapping[str, Any] = field(default_factory=dict)
    label: str = ''
    precision: Mapping[str, int] = field(default_factory=dict)
    #: Which guide ``section`` points into: the Theory guide for every analysis note, the
    #: User-Manual for the parsers' load-time notices, whose facts are file-format facts the
    #: Manual's format sections hold and the Theory guide never does, and for the Cross-Sample
    #: pick marks, whose section is the Manual's on choosing the sources.
    guide: str = 'theory'
    #: The string values a placeholder may take, by key: the only words a mint site may write
    #: into ``values`` besides numbers and a names key's measured names, so every word a
    #: clause prints is spelled in its row.
    tokens: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    #: True for a count over one value's own inputs, whose `where` names what was counted:
    #: two copies are one line only where every value agrees, `where` included, since a
    #: merged line would name both values' inputs beside one count.
    merge_identical: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f'NoteSpec kind {self.kind!r} is not one of {KINDS}')
        if self.guide not in GUIDES:
            raise ValueError(f'NoteSpec guide {self.guide!r} is not one of {GUIDES}')
        object.__setattr__(self, 'fails', tuple(self.fails))
        object.__setattr__(self, 'example', NoteValues(self.example))
        object.__setattr__(self, 'precision', NoteValues(self.precision))
        object.__setattr__(self, 'tokens', NoteValues(self.tokens))
        if self.fails and self.kind != 'precondition':
            raise ValueError(f'only a precondition fails a flag; a {self.kind} names {self.fails}')
        if self.label and self.kind != 'qualifier':
            raise ValueError(f'only a qualifier has a label; a {self.kind} names {self.label!r}')


def _shown(value: Any, sig: int) -> str:
    if isinstance(value, float):
        return format(value, f'.{sig}g')
    if isinstance(value, tuple):
        return ', '.join(_shown(v, sig) for v in value)
    return str(value)


def _registry(registry: Optional[Mapping[str, NoteSpec]]) -> Mapping[str, NoteSpec]:
    if registry is not None:
        return registry
    from core.note_registry import REGISTRY
    return REGISTRY


def _counted(key: str, value: Any) -> Any:
    """A names value as the GUI draws it: a tuple of more than `NAME_MAX` names under a key
    of `NAMES_NOUNS` as its count and noun, any other value as it is."""
    noun = NAMES_NOUNS.get(key)
    if noun and isinstance(value, tuple) and len(value) > NAME_MAX:
        return f'{len(value)} {noun}'
    return value


def _filled(template: str, note: 'Note', spec: NoteSpec, sig: int, *,
            counted: bool = False) -> str:
    """`template` with the note's values, each at its placeholder's precision; a key of
    `OPTIONAL_KEYS` the note lacks takes its `: {key}` ending off the template first.
    ``counted`` prints a long list of names as its count (`_counted`)."""
    for key in OPTIONAL_KEYS - set(note.values):
        template = template.replace(': {' + key + '}', '')
    text = template.format(**{k: _shown(_counted(k, v) if counted else v,
                                        spec.precision.get(k, sig))
                              for k, v in note.values.items()})
    return re.sub(r' {2,}', ' ', text)


def _named_runs(note: Note, run_name: Optional[Callable[[str], Optional[str]]]) -> Note:
    """`note` with each name its `run_ids` aligns with as a surface prints it now
    (`core.naming.stored_run_name`); the note itself when it carries no ids or its ids do
    not align with its names, which then print as stored.

    Two runs the note names alike each print with their own run number (` #7`): the
    collision rule numbers a name only among the runs of one sample, so runs since moved
    to different samples, or told apart only by angle, would otherwise read as one run."""
    ids = note.values.get(RUN_IDS)
    if ids is None:
        return note
    ids = ids if isinstance(ids, tuple) else (ids,)
    slots = [(key, i) for key in RUN_NAME_KEYS if key in note.values
             for i in range(len(note.values[key]) if isinstance(note.values[key], tuple)
                            else 1)]
    if len(slots) != len(ids):
        return note
    shown = {}
    for (key, i), item_id in zip(slots, ids, strict=True):
        held = note.values[key]
        shown[key, i] = stored_run_name(held[i] if isinstance(held, tuple) else held,
                                        item_id, run_name)
    runs_by_name: dict[str, set[str]] = {}
    for slot, item_id in zip(slots, ids, strict=True):
        runs_by_name.setdefault(shown[slot], set()).add(str(item_id))
    for slot, item_id in zip(slots, ids, strict=True):
        if len(runs_by_name[shown[slot]]) > 1:
            shown[slot] = _with_run_number(shown[slot], str(item_id))
    values = dict(note.values)
    for key in {key for key, _i in slots}:
        held = values[key]
        values[key] = (tuple(shown[key, i] for i in range(len(held)))
                       if isinstance(held, tuple) else shown[key, 0])
    return dataclasses.replace(note, values=values)


def render(note: Note, *, sig: int = 3, surface: str = 'screen', counted: bool = False,
           registry: Optional[Mapping[str, NoteSpec]] = None,
           run_name: Optional[Callable[[str], Optional[str]]] = None) -> str:
    """The note's clause with its values at ``sig`` significant figures; ``'screen'``
    appends the section pointer, `` (§<section>)`` for a Theory-guide row and
    `` (Manual §<section>)`` for a Manual row; ``'export'`` does not.

    ``counted`` is for the GUI, whose every call passes it: on ``'screen'`` a tuple of more
    than ``NAME_MAX`` names under a key of ``NAMES_NOUNS`` prints inside its clause as its
    count and noun, ``6 runs at 90 deg: ...``, so a drawn line keeps the wording rule's length
    at any number of runs. Without it (a stored record) and on ``'export'`` every name
    prints, since the note is the session's and the file's record of what it holds.

    A float prints at ``sig`` significant figures, an int, a string or a bool as itself,
    a tuple as its members joined by ', '. ``registry`` defaults to the program's; the
    registry gate passes its own rows through the same code.

    A placeholder the spec's ``precision`` names prints at its own significant figures
    instead. A placeholder that renders empty (an optional unit) leaves no doubled space.
    A note lacking a key of ``OPTIONAL_KEYS`` (stored before its row gained the
    placeholder) prints its clause without the ``: {key}`` ending.

    Two value keys are reserved for a note relayed from the runs or points it was found
    on, and no clause names them: ``where`` (a label or a tuple of them, the runs' names or
    the points' coordinates) and ``where_unit`` (the coordinates' unit). A non-empty
    ``where`` prints in front of the clause, ``0.0002, 0.0006 g/mL: <clause>``, its
    numbers at six significant figures whatever ``sig`` is.

    A third reserved key, ``run_ids``, names no clause either: the item ids of the runs a
    note names, one per name, over the keys of ``RUN_NAME_KEYS`` the note carries in that
    order, a key's name or each member of its tuple in turn, as one flat tuple
    (``average_beside_sources``: the average's id, then each source's). ``run_name`` maps
    an item id to the run's current name, None for a run no longer loaded
    (``Controller.current_run_name``); each named run prints through
    ``core.naming.stored_run_name``: its current name while the mapping resolves it, else
    the stored name with the run's own ``#n``, also where no mapping is passed. A note
    without ``run_ids``, or whose ids do not align with its names, prints them as stored
    (an older session's note is never reinterpreted)."""
    if surface not in ('screen', 'export'):
        raise ValueError(f"surface must be 'screen' or 'export', not {surface!r}")
    note = _named_runs(note, run_name)
    spec = _registry(registry)[note.code]
    text = _filled(spec.clause, note, spec, sig, counted=counted and surface == 'screen')
    where = note.values.get(WHERE)
    if where not in (None, '', ()):
        unit = note.values.get(WHERE_UNIT) or ''
        # Coordinates name the runs or points, so they print as recorded (six figures),
        # never rounded to the clause's precision, where two of them could read alike.
        text = f"{_shown(where, 6)}{' ' + unit if unit else ''}: {text}"
    if surface == 'screen' and spec.section:
        # A bare § is the Theory guide, which the click popup names (gui/notes_block.py);
        # a pointer into the Manual names the book on the line too, or the reader opens the
        # wrong one.
        text += (f' (§{spec.section})' if spec.guide == 'theory'
                 else f' (Manual §{spec.section})')
    return text


class RefusedInputs(ValueError):
    """A fit refused its inputs on a precondition it can name: ``notes`` are the
    precondition notes, each a registry code, so a caller relays the cause rather than a
    proxy ("refused its inputs"). A ``ValueError``, so a caller that catches one still
    catches it; its message is the notes rendered for an export, or ``message``."""

    def __init__(self, notes: Iterable[Note], message: str = '') -> None:
        self.notes: Tuple[Note, ...] = tuple(notes)
        super().__init__(message or '; '.join(render(n, surface='export') for n in self.notes))


def vocabulary(note: Note, *, sig: int = 3,
               registry: Optional[Mapping[str, NoteSpec]] = None) -> str:
    """A qualifier's word on a row or column label: its spec's ``label`` with its values,
    else its clause, never with a section (the label is vocabulary, the clause its
    tooltip)."""
    spec = _registry(registry)[note.code]
    return _filled(spec.label or spec.clause, note, spec, sig)


def _field_names(result: Any) -> Tuple[str, ...]:
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return tuple(f.name for f in dataclasses.fields(result))
    return tuple(getattr(result, '__dict__', {}))


def _is_true(value: Any) -> bool:
    """True for a Python or NumPy boolean True, never for a truthy non-boolean."""
    return isinstance(value, (bool, np.bool_)) and bool(value)


def qualifiers(result: Any, *,
               registry: Optional[Mapping[str, NoteSpec]] = None) -> Tuple[Note, ...]:
    """The qualifier notes read off a result's typed fields; no other code mints one.

    One rule per code, each reading only what the result carries:

    * ``apparent`` -- ``is_apparent`` is True, or ``mode_resolved`` is True, since every
      value on a mode's share is apparent whatever its extrapolation (guide §4.2.2), or
      ``any_apparent`` is True: a plot over several samples is derived from an apparent
      value, so its exponent or values are apparent; and, on a stored sample
      result, one about each value whose ``<q>_apparent`` flag is True (invariant 7);
    * ``model_dependent`` and ``degenerate_pick`` -- on a stored sample result, one about
      each value whose ``<q>_model_dependent`` or ``<q>_degenerate`` flag is True: a value
      that assumes a shape, and one resting on a user-selected zone of a shape fit the
      data do not determine; the first names ``<q>_model`` where the result carries it;
    * ``includes_model_dependent`` and ``includes_degenerate_pick`` -- ``any_model_dependent``
      or ``any_degenerate`` is True: a plot over several samples includes such a value;
    * ``branching_model_dependent`` -- ``branching_index`` is a finite float, which only a
      random-branching model reads from g: another model reads another index (guide §5.3.1);
    * ``mode_resolved`` -- ``mode_resolved`` is True: the value is one mode's share of the
      excess intensity, the Sedlák partition's (invariant 7);
    * ``mode_family`` -- the class is named in ``MODE_FAMILY_CLASSES``: one DLS mode's
      value, picked across angles (invariant 7);
    * ``cumulant_average`` or ``distribution_weighted`` -- the result's class is named in
      ``CUMULANT_AVERAGE_CLASSES`` or ``DISTRIBUTION_WEIGHTED_CLASSES``, or, for the
      cumulant average, its ``gamma_source`` is ``'cumulant'``: a pooled line on the
      cumulant decay rates (invariant 7);
    * ``model_weighted_view`` -- a non-empty ``optical_model_label`` beside a non-empty
      ``weighting``: a size distribution re-expressed under a sphere model, its label
      the one the result carries (this module imports nothing from ``analysis/``);
    * ``weighting.<value>`` -- a non-empty ``weighting`` or ``cumulant_weighting`` string
      (on the result, or on the ``distribution`` a CONTIN result wraps) whose code is a
      registry row; a value with no row (a request token, an optical-model
      weighting) is not a recorded residual weighting and mints nothing;
    * ``se_regression`` -- a regression ±, which is statistical only: it excludes every
      systematic, calibration, dn/dc, the solvent index and the wavelength among them
      (invariant 8). About two sets of ``*_se`` fields. On a class carrying ``calibrated``
      (a scale-bearing SLS result), every ``*_se`` field calibration and dn/dc can enter,
      reported or not: not ``rh_se`` (a DLS size's, which a sample's stored result carries
      beside its SLS quantities) nor ``two_a2_mw_se`` (the calibration-free 2·A2·Mw
      product's, on the ladder and the calibration-free fit alike); the calibration-free
      fit's ``a2_se`` is named, since its A2 divides the product by an Mw that carries
      both. And the reported ones no calibration enters: on a class with no ``calibrated``
      field, every reported one when the class carries ``se_estimator``; on a scale-bearing
      class, the reported ones the first set leaves out (the calibration-free 2·A2·Mw
      product's, a DLS size's), never on a mode-resolved result, whose ± takes
      ``se_excludes_inversion``. And, on a class carrying ``noise_model`` (a shape fit), every
      range field that holds a range (`pm_held`, ``RANGE_ENDINGS``): a profile range is a
      regression interval and excludes the same systematics. True of every ± the program
      reports, it is said in the guides and on no surface (``SURFACE_SILENT``);
    * ``se_basis_fit``, ``se_basis_repeats`` and ``se_basis_combined`` -- about each held
      ``*_se`` field (`pm_held`) the basis it is formed on and its count, or its two inputs
      (`se_basis`), one note per basis and values over the fields that share them; a range
      takes none, its words being the profile range's; ``se_basis_repeats_range`` in place
      of ``se_basis_repeats`` where the points' counts differ (`REPEATS_RANGE_CODE`);
    * ``se_points`` -- about each held ``*_se`` field whose ``<q>_se_kind`` is ``'repeats'``
      on a class that counts its fit's points (`fit_points`): the points a fit's ± from
      repeats was carried through, which an export names and the screen does not
      (`FIT_POINTS_CODE`, `SCREEN_SILENT`);
    * ``se_ols`` -- ``se_estimator`` is ``'ols'``, the opt-in estimator (invariant 8); never
      about a ``<q>_se`` whose ``<q>_se_kind`` is ``'repeats'``, a spread of repeats no
      regression estimator produced;
    * ``se_excludes_inversion`` -- ``mode_resolved`` is True and at least one ``*_se``
      value is reported: that ± excludes the DLS inversion's own systematics (invariant 8);
    * ``profile_range`` -- about every range field that holds a range (`pm_held`), on a
      class that records its noise model: a shape fit's uncertainty given as a
      profile range at one standard error;
    * ``noise_equal_relative``, ``noise_replicates``, ``noise_replicates_unused``,
      ``noise_replicates_only`` and ``noise_equal_relative_only`` -- on a class carrying
      ``noise_model``, about its held ranges and reported ± fields: the noise model the
      uncertainty assumes, ``'equal_relative'`` (with ``replicate_arm_refused`` set, the
      unused replicates' cause; with ``noise_choice`` ``'equal_relative'``, chosen alone on
      a fit with replicates) or ``'replicates'`` (combined with equal relative noise, or
      with ``noise_choice`` ``'replicates'`` alone); any other model (a test hook's known
      weights) names nothing;
    * ``rg_below_resolution`` -- ``below_resolution_floor`` is True: the apparent Rg
      ``rg_app_nm`` sits below the q-window's ``rg_resolution_floor_nm``;
    * ``berry_past_zimm_limit`` -- ``method`` is ``'berry'`` and a finite ``qrg_max`` exceeds
      ``qrg_max_valid``: a Berry Rg and Mw read past the limit a Zimm Rg and Mw are read at,
      which is what the numbers are rather than a failed precondition, since no limit of
      Berry's own is held. Minted about the whole fit, it says what the Rg and Mw are, so a
      screen puts the word on those two rows' labels while the export keeps it on every
      cell of the fit;
    * ``degenerate`` -- ``degenerate`` is True and ``n_solutions`` is an int of 2 or more,
      on a class that carries no ``exclusion_confidence``: a shape inversion whose other
      solutions reproduce the data equally (the depolarized ellipsoid's exact roots), the
      one shown named by ``is_prolate`` where the class carries it. A fit that states how
      strongly the data exclude each of its zones says its ambiguity there instead
      (``core.shape_statement``).

    ``se_regression`` is about the sets above, a basis about its held ``*_se`` fields,
    ``se_points`` about a fit's held ± fields from repeats, ``se_ols`` about all the class's
    ``*_se`` fields but a spread of repeats (an export's SE column names its estimator whether
    or not it holds a value), ``se_excludes_inversion`` about the reported ones,
    ``profile_range`` about the held ranges, the noise model about those and the reported ±
    fields, ``rg_below_resolution`` about ``rg_app_nm``, a per-quantity ``apparent`` about its
    value, the others about the whole fit. Order is fixed: apparent, mode-resolved, mode
    family, average, weighted view, weighting, ``se_regression``, the bases, ``se_points``,
    ``se_ols``, ``se_excludes_inversion``, the profile range, the noise model, resolution, the
    Berry limit, degenerate, then a stored value's model-dependence and degenerate pick."""
    names = _field_names(result)
    out = []
    mode_resolved = _is_true(getattr(result, 'mode_resolved', None))
    if (_is_true(getattr(result, 'is_apparent', None)) or mode_resolved
            or _is_true(getattr(result, 'any_apparent', None))):
        out.append(Note('apparent'))
    def flagged(name: str) -> bool:
        return name in names and _is_true(getattr(result, name, None))

    shapes = []
    for prefix, value_field in VALUE_FIELDS.items():
        if flagged(prefix + '_apparent'):
            out.append(Note('apparent', (value_field,)))
        if flagged(prefix + '_model_dependent'):
            shapes.append(Note('model_dependent', (value_field,),
                               {'model': getattr(result, prefix + '_model', '') or ''}))
        if flagged(prefix + '_degenerate'):
            shapes.append(Note('degenerate_pick', (value_field,)))
    if mode_resolved:
        out.append(Note('mode_resolved'))
    qualname = f'{type(result).__module__}.{type(result).__qualname__}'
    if qualname in MODE_FAMILY_CLASSES:
        out.append(Note('mode_family'))
    if (qualname in CUMULANT_AVERAGE_CLASSES
            or getattr(result, 'gamma_source', None) == 'cumulant'):
        out.append(Note('cumulant_average'))
    elif qualname in DISTRIBUTION_WEIGHTED_CLASSES:
        out.append(Note('distribution_weighted'))
    model_label = getattr(result, 'optical_model_label', None)
    weighting = getattr(result, 'weighting', None)
    if (isinstance(model_label, str) and model_label
            and isinstance(weighting, str) and weighting):
        out.append(Note('model_weighted_view', (),
                        {'weighting': weighting, 'model': model_label}))
    rows = _registry(registry)
    # A CONTIN result records its weighting on the distribution it wraps.
    weighted = getattr(result, 'distribution', None) or result
    for name in WEIGHTING_FIELDS:
        value = getattr(result, name, None) or getattr(weighted, name, None)
        code = WEIGHTING_PREFIX + value if isinstance(value, str) and value else ''
        if code in rows and all(n.code != code for n in out):
            out.append(Note(code, (), {'weighting': value}))
    ses = tuple(sorted(n for n in names if n.endswith('_se')))
    scaled_ses = tuple(n for n in ses if n not in ('rh_se', 'two_a2_mw_se'))
    reported = tuple(n for n in ses if getattr(result, n, None) is not None)
    # Every regression ± is statistical only (invariant 8), so one note covers two sets: a
    # scale-bearing SLS result's *_se fields that calibration or dn/dc could enter, named
    # whether or not reported (an export's SE column names its qualifier either way), and the
    # reported ones no calibration enters -- every reported one on a class with no
    # `calibrated` field (that carries an estimator), else the reported ones the scale
    # cancels in -- except on a mode-resolved result, whose ± takes `se_excludes_inversion`.
    # A shape fit's profile range is a regression interval, so its held ranges are a third
    # set; a shape fit is the class that records its noise model.
    scale_bearing = scaled_ses if 'calibrated' in names else ()
    regression = (tuple(n for n in reported if n not in scaled_ses) if 'calibrated' in names
                  else reported if 'se_estimator' in names else ())
    ranges = tuple(n for n in sorted(names) if n.endswith(RANGE_ENDINGS)
                   and pm_held(result, n))
    noise = getattr(result, 'noise_model', None)
    profile_ranges = ranges if isinstance(noise, str) else ()
    statistical = scale_bearing + (() if mode_resolved else regression) + profile_ranges
    if statistical:
        out.append(Note('se_regression', statistical))
    bases: dict = {}
    for n in ses:
        found = se_basis(result, n)
        if found is not None:
            bases.setdefault((found[0], tuple(sorted(found[1].items()))), []).append(n)
    for (basis, items), fields in bases.items():
        about, values = tuple(fields), dict(items)
        # Each code minted as its literal, the form the registry's mint scan reads. A basis
        # with no branch here names nothing, so a token added to `SE_BASES` without its row
        # and branch leaves its ± unnamed, which the family test reports, rather than
        # rendering another basis's words.
        if basis == 'fit':
            out.append(Note('se_basis_fit', about, values))
        elif basis == 'repeats' and 'n_max' in values:
            out.append(Note('se_basis_repeats_range', about, values))
        elif basis == 'repeats':
            out.append(Note('se_basis_repeats', about, values))
        elif basis == 'combined':
            out.append(Note('se_basis_combined', about, values))
    # A fit's ± from repeats (its `<q>_se_kind`) names the points it was carried through, on
    # the export alone (`SCREEN_SILENT`); a ± from repeats no fit formed (one datum, a
    # replicate average) records no points and names none.
    carried: dict = {}
    for (basis, _items), fields in bases.items():
        if basis != 'repeats':
            continue
        for n in fields:
            points = fit_points(result, n)
            if getattr(result, n + '_kind', None) == 'repeats' and points is not None:
                carried.setdefault(points, []).append(n)
    for points, fields in carried.items():
        out.append(Note('se_points', tuple(fields), {'n': points}))
    if getattr(result, 'se_estimator', None) == 'ols':
        ols = tuple(n for n in ses if getattr(result, n + '_kind', None) != 'repeats'
                    and (se_basis(result, n) or ('',))[0] != 'repeats')
        if ols:
            out.append(Note('se_ols', ols))
    if mode_resolved and reported:
        out.append(Note('se_excludes_inversion', reported))
    if profile_ranges:
        out.append(Note('profile_range', profile_ranges))
    uncertain = ranges + reported
    if isinstance(noise, str) and uncertain:
        refused = getattr(result, 'replicate_arm_refused', None)
        cause = REPLICATES_UNUSED_CAUSES.get(refused) if isinstance(refused, str) else None
        noise_code = noise_model_code(getattr(result, 'noise_choice', None), noise,
                                      replicates_unused=bool(cause))
        # Each code minted as its literal, the form the registry's mint scan reads.
        minted = {
            'noise_equal_relative': Note('noise_equal_relative', uncertain),
            'noise_replicates': Note('noise_replicates', uncertain),
            'noise_replicates_only': Note('noise_replicates_only', uncertain),
            'noise_equal_relative_only': Note('noise_equal_relative_only', uncertain),
            'noise_replicates_unused': Note('noise_replicates_unused', uncertain,
                                            {'why': cause}),
        }
        if noise_code is not None:
            out.append(minted[noise_code])
    if _is_true(getattr(result, 'below_resolution_floor', None)):
        out.append(Note('rg_below_resolution', ('rg_app_nm',),
                        {'rg': getattr(result, 'rg_app_nm', None),
                         'floor': getattr(result, 'rg_resolution_floor_nm', None)}))
    qrg_max, qrg_limit = getattr(result, 'qrg_max', None), getattr(result, 'qrg_max_valid', None)
    if (getattr(result, 'method', None) == 'berry'
            and all(isinstance(v, (float, np.floating)) and np.isfinite(v)
                    for v in (qrg_max, qrg_limit))
            and qrg_max > qrg_limit):
        out.append(Note('berry_past_zimm_limit', (),
                        {'qrg': float(qrg_max), 'limit': float(qrg_limit)}))
    n_solutions = getattr(result, 'n_solutions', None)
    if (_is_true(getattr(result, 'degenerate', None)) and isinstance(n_solutions, int)
            and not isinstance(n_solutions, bool) and n_solutions >= 2
            and 'exclusion_confidence' not in names):
        prolate = getattr(result, 'is_prolate', None)
        shown = (('prolate' if prolate else 'oblate')
                 if isinstance(prolate, (bool, np.bool_)) else 'one')
        out.append(Note('degenerate', (), {'n_other': n_solutions - 1, 'shown': shown}))
    out.extend(shapes)
    # A plot over several samples says what its points include, off its own flags.
    if _is_true(getattr(result, 'any_model_dependent', None)):
        out.append(Note('includes_model_dependent'))
    if _is_true(getattr(result, 'any_degenerate', None)):
        out.append(Note('includes_degenerate_pick'))
    branching_index = getattr(result, 'branching_index', None)
    if (isinstance(branching_index, float) and not isinstance(branching_index, bool)
            and np.isfinite(branching_index)):
        out.append(Note('branching_model_dependent', ('branching_index',)))
    return tuple(out)


# ------------------------------------------------------------------------------------
# Reading a result's notes by code, never by wording.
# ------------------------------------------------------------------------------------

NoteLike = Union[Note, str]


def _is_note_sequence(source: Any) -> bool:
    return isinstance(source, Iterable) and not isinstance(source, (str, bytes, Mapping))


def notes_in(source: Any) -> Tuple[NoteLike, ...]:
    """The notes of ``source``: a tuple or list of notes as given, else the ``notes``
    attribute of a result (``()`` when it has none). A lone sentence (a notes field still
    holding one string) or a lone :class:`Note` is a one-element tuple; an empty sentence
    is none."""
    if isinstance(source, (Note, str)):
        return (source,) if isinstance(source, Note) or source.strip() else ()
    notes = source if _is_note_sequence(source) else getattr(source, 'notes', ())
    if notes is None:
        return ()
    if isinstance(notes, Note):
        return (notes,)
    if isinstance(notes, str):
        return (notes,) if notes.strip() else ()
    return tuple(notes)


def find_notes(source: Any, code: Optional[str] = None, *, kind: Optional[str] = None,
               about: Optional[str] = None, fails: Union[str, Sequence[str], None] = None,
               registry: Optional[Mapping[str, NoteSpec]] = None) -> Tuple[Note, ...]:
    """The :class:`Note` items of ``source`` (a result or an iterable of notes) of ``code``
    and/or ``kind``, and, when ``about`` is given, about that attribute; a sentence not yet
    converted never matches.

    ``fails`` (a flag field, or several) keeps only the notes whose registry row fails one
    of them: the preconditions a verdict rests on, as distinct from a precondition the same
    result carries about another of its values; an empty ``fails`` keeps none."""
    flags = (fails,) if isinstance(fails, str) else tuple(fails or ())
    rows = _registry(registry) if (kind is not None or fails is not None) else {}
    out = []
    for n in notes_in(source):
        if not isinstance(n, Note):
            continue
        if code is not None and n.code != code:
            continue
        if kind is not None and (n.code not in rows or rows[n.code].kind != kind):
            continue
        if fails is not None and (n.code not in rows
                                  or not set(flags) & set(rows[n.code].fails)):
            continue
        if about is not None and about not in n.about:
            continue
        out.append(n)
    return tuple(out)


def has_note(source: Any, code: str, *, about: Optional[str] = None) -> bool:
    """True when ``source`` (a result or an iterable of notes) holds a :class:`Note` of
    ``code``, about ``about`` when that is given."""
    return bool(find_notes(source, code, about=about))


def _kind(note: NoteLike, registry: Mapping[str, NoteSpec]) -> str:
    """A note's kind; a sentence, or a code with no registry row, is read as a record."""
    if isinstance(note, Note):
        spec = registry.get(note.code)
        return spec.kind if spec is not None else 'record'
    return 'record'


# ------------------------------------------------------------------------------------
# One cause per line: several sources' notes grouped by code, for one surface.
# ------------------------------------------------------------------------------------

# A surface names the runs a cause holds up to this many, and counts them past it.
NAME_MAX = 3


def value_range(values) -> Any:
    """One value standing for several copies of a note: the value itself when every copy
    agrees, else the span of the numbers, rendered by the registry's own formatter, else
    the distinct values in order."""
    distinct = list(dict.fromkeys(values))
    if len(distinct) == 1:
        return distinct[0]
    numbers = [v for v in distinct if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(numbers) == len(distinct):
        return f'{_shown(min(numbers), 3)}–{_shown(max(numbers), 3)}'
    return tuple(distinct)


def merged(copies: Iterable[Note]) -> Note:
    """Several copies of one code as one note: each value its ``value_range`` across the
    copies that carry it, the ``about`` their union in first-seen order.

    The merged note is one line stating its cause once (the message rule, ``grouped``),
    so its ``where`` names every copy's origin once. A unit is the line's only
    when every copy that names an origin shares it; otherwise each origin keeps its own unit
    beside it, as ``_origin`` writes one over several sources, and the note keeps none: a
    Γ-vs-q² copy's angles and a D-vs-c copy's concentrations read ``45 deg, 0.001 g/mL:``,
    and a replicate row's count beside an angle ``45 deg, 3 of 3 fits:``."""
    copies = tuple(copies)
    first = copies[0]
    if len(copies) == 1:
        return first
    keys = list(dict.fromkeys(k for n in copies for k in n.values))
    about = tuple(dict.fromkeys(a for n in copies for a in n.about))
    values = {k: value_range([n.values[k] for n in copies if k in n.values]) for k in keys}
    if WHERE in values:
        located = [n for n in copies if n.values.get(WHERE) not in (None, '', ())]
        # One unit for the line only when every origin is in it, the unit the line prints,
        # else each keeps its own (the docstring's rule).
        own_units = len({n.values.get(WHERE_UNIT) or '' for n in located}
                        | {values.get(WHERE_UNIT) or ''}) > 1
        # The copies' origins, each once: a relayed note names its runs or points, so the
        # merged one names all of them rather than a span or a tuple of tuples.
        origins: list[Union[str, float]] = []
        for n in located:
            where = n.values[WHERE]
            if own_units:
                origins.append(_origin('', n))
            else:
                origins.extend(where if isinstance(where, tuple) else (where,))
        values[WHERE] = tuple(dict.fromkeys(origins))
        if own_units:
            values.pop(WHERE_UNIT, None)
    return dataclasses.replace(first, about=about, values=values)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _mergeable(a: Note, b: Note, registry: Mapping[str, NoteSpec]) -> bool:
    """Two copies of one code read as one line: their values differ in at most one key,
    and that a number (the measured value, spanned), never in a model or a word, nor in
    two values -- a rod's p outside 2–30 and an ellipsoid's outside 0.1–10 are two facts.
    The one differing number is not told apart from a limit, so copies whose measured
    values agree exactly and whose limits differ also merge; a limit read from a module
    constant cannot differ. A code whose row says `merge_identical` merges only copies
    whose values all agree, their `where` included."""
    spec = registry.get(a.code)
    if spec is not None and spec.merge_identical:
        return a.values == b.values
    keys_a = {k for k in a.values if k not in (WHERE, WHERE_UNIT)}
    keys_b = {k for k in b.values if k not in (WHERE, WHERE_UNIT)}
    if keys_a != keys_b:
        return False
    differ = [k for k in keys_a if a.values[k] != b.values[k]]
    return not differ or (len(differ) == 1 and _number(a.values[differ[0]])
                          and _number(b.values[differ[0]]))


def groups(sources: Iterable[Tuple[str, Any]], *, kinds: Tuple[str, ...] = ('precondition',),
           what: str = 'runs', n_total: Optional[int] = None, name_max: int = NAME_MAX,
           registry: Optional[Mapping[str, NoteSpec]] = None
           ) -> Tuple[Tuple[Note, Tuple[str, ...], Tuple[Note, ...]], ...]:
    """``grouped``'s lines with the copies each one stands for: ``(note, names, members)``,
    so a surface can find the line a given note is on."""
    if what not in WHERE_NOUNS:
        raise ValueError(f'{what!r} is not a noun of WHERE_NOUNS')
    rows = _registry(registry)
    sources = [(name, notes_in(src)) for name, src in sources]
    clusters: list = []                      # [code, [copies], [names]]
    for name, notes in sources:
        for n in notes:
            if not (isinstance(n, Note) and _kind(n, rows) in kinds):
                continue
            entry = next((c for c in clusters
                          if c[0] == n.code and _mergeable(c[1][0], n, rows)), None)
            if entry is None:
                entry = [n.code, [], [], []]
                clusters.append(entry)
            entry[1].append(n)
            if name not in entry[2]:
                entry[2].append(name)
            label = _origin(name, n)
            if label not in entry[3]:
                entry[3].append(label)
    out = []
    total = n_total if n_total is not None else len(sources)
    for _code, copies, names, labels in clusters:
        note = merged(copies)
        if total > 1:
            where = (tuple(labels) if len(names) <= name_max
                     else WHERE_COUNT.format(n=len(names), total=total, what=what))
            # The labels carry each copy's own unit, so the merged note keeps none.
            values = {k: v for k, v in note.values.items() if k != WHERE_UNIT}
            note = dataclasses.replace(note, values={**values, WHERE: where})
        out.append((note, tuple(names), tuple(copies)))
    return tuple(out)


def _origin(name: str, note: Note) -> str:
    """A source's name for a line over several sources, with the copy's own origin beside
    it when it names one ('run A (slow mode)', 'fit 2 (30 deg)'): the source says which run,
    the copy which part of it. With no name, the origin alone, as ``merged`` writes each one
    when the copies' units differ ('45 deg')."""
    own = note.values.get(WHERE)
    if own in (None, '', ()):
        return name
    unit = note.values.get(WHERE_UNIT) or ''
    text = f"{_shown(own, 6)}{' ' + unit if unit else ''}"
    return f'{name} ({text})' if name else text


def grouped(sources: Iterable[Tuple[str, Any]], *, kinds: Tuple[str, ...] = ('precondition',),
            what: str = 'runs', n_total: Optional[int] = None, name_max: int = NAME_MAX,
            registry: Optional[Mapping[str, NoteSpec]] = None
            ) -> Tuple[Tuple[Note, Tuple[str, ...]], ...]:
    """One line per distinct cause of ``kinds`` over ``sources``, with the sources that
    carry it: the message rule for a verdict over several results, each cause once with its
    count and its value range.

    ``sources`` is ``[(name, result or notes)]``. A cause is a code, and copies of one code
    are one cause when they differ in at most one numeric value (``_mergeable``); copies
    that differ in two values or in a word, or of a ``merge_identical`` code at all, are
    separate lines. Over one source a lone copy
    is returned as it was minted; otherwise a cause's copies are ``merged`` and, over
    several sources, its ``where`` names the sources holding it, each with the copy's own
    origin beside it where the copy names one (``_origin``), up to ``name_max``, else
    counts them ("12 of 40 runs", out of ``n_total`` or the number of sources, the noun
    ``what``). First-seen order."""
    return tuple((note, names) for note, names, _members in
                 groups(sources, kinds=kinds, what=what, n_total=n_total,
                        name_max=name_max, registry=registry))
