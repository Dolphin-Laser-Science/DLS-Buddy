"""
app/fit_requirements.py
=======================

What each fit on the SLS and DLS tabs needs before it can run: the requirement rows,
the predicates they test, and the two tables `SLS_FIT_REQUIREMENTS` and
`DLS_FIT_REQUIREMENTS` with the universal rows each starts from, beside the helpers the
controller's runs share with them (`_value_in`, `_ddls_paired_angles` and the DDLS pairing
built on it, `ddls_pairing`, an SLS series' key `_series_key` and its comparison form
`_series_identity`, `_concentration_count`, the values a run is composed with
`_composed_values`, and the distinct wavelengths among a set of values,
`_distinct_wavelengths`). Beside the tables, what each analysis reports when an optional
input is absent on the whole sample: `SLS_ABSENT_TREATMENTS` and `DLS_ABSENT_TREATMENTS`.
Data and predicates only: the controller, the DLS tab and the manual's
requirements-table generator import it. Qt-free (invariant 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np

from core.workspace import (DLS_PARAM_KEYS, SLS_PARAM_KEYS, LoadedMeasurement,
                            composed_fields)
from core.sample import RUN_FIELDS, owner_of
from core.data_models import (require_non_empty_string, require_non_negative,
                              require_nonzero_finite_or_none,
                              require_positive, require_scattering_angle,
                              polarization_state as _polarization_state,
                              round_angle_for_identity,
                              round_concentration_for_identity,
                              round_wavelength_for_identity)
from analysis import form_factor as ff
from analysis import optical_model as optical
from analysis.sls import angle_index, angle_levels, form_factor_series, same_angles
from app.sample_state import SeriesId, SeriesKey


def _value_in(value: Optional[float], excluded) -> bool:
    """True if `value` matches any entry in `excluded` (float-tolerant). Used to drop
    user-excluded outlier angles/concentrations from a multi-point fit."""
    if value is None or not excluded:
        return False
    return any(np.isclose(float(value), float(e)) for e in excluded)


def _ddls_paired_angles(angle_geometry_pairs) -> set:
    """The angle buckets holding BOTH a VV and a VH -- THE DDLS pairing rule.

    Shared by run_ddls (the fit) and ddls_correlogram_summary (the UI preview), so
    the preview can never disagree with the fit about which angles pair. Takes
    (angle_deg, geometry-label) pairs; angles bucket through
    round_angle_for_identity and labels through _polarization_state.
    """
    by_angle: Dict[float, set] = {}
    for angle, geom in angle_geometry_pairs:
        by_angle.setdefault(round_angle_for_identity(angle),
                            set()).add(_polarization_state(geom))
    return {a for a, states in by_angle.items()
            if 'VV' in states and 'VH' in states}


#: The fields of each kind, by name: the run's own fields and the sample's identity and
#: properties its kind's editable roster holds, whether or not a fit reads them.
_COMPOSED_FIELDS = {kind: tuple(dict.fromkeys(RUN_FIELDS[kind] + roster))
                    for kind, roster in (('dls', DLS_PARAM_KEYS), ('sls', SLS_PARAM_KEYS))}


def _composed_values(lm: LoadedMeasurement, sample) -> Dict[str, Any]:
    """The committed values of run `lm`, read without building its measurement, so a run
    that cannot be built is told what it lacks: every field its measurement is composed
    with, as `core.workspace.composed_fields` composes it (the one composition: the
    temperature, the viscosity and the solvent index, the library's for a solvent it
    carries), beside each other field of its kind's roster, which the measurement does not
    carry, read from its owner (`core.sample.owner_of`): the blank link and the typed
    blank, which an SLS fit reads for the solvent it subtracts, linked or typed, and the
    label and the chain type, which no fit reads. `sample` is the run's sample; None reads
    the run's fields alone."""
    out = composed_fields(lm, sample)
    run = lm.committed_params
    entity = {} if sample is None else sample.committed
    for key in _COMPOSED_FIELDS[lm.kind]:
        if key not in out:
            out[key] = run.get(key) if owner_of(lm.kind, key) == 'run' else entity.get(key)
    return out


#: The sample field holding the typed 90° solvent intensity, read only without a measured blank.
_TYPED_BLANK_FIELD = 'solvent_blank_intensity_90deg'


def _distinct_wavelengths(values) -> Tuple[float, ...]:
    """The distinct wavelengths (nm) among `values`, sorted, each its identity form
    (`core.data_models.round_wavelength_for_identity`, the one wavelength comparison); a
    value that is not a finite number above zero adds none, the wavelength's universal
    requirement naming it. The calibration counts and lists the wavelengths it serves
    through it (`Controller._sls_data_wavelengths_nm`,
    `Controller._calibration_scope_wavelengths_nm`), a calibration serving more than one
    applying no k_c; the values are bucket labels, and k_c is computed at the wavelength a
    sample states."""
    return tuple(sorted({round_wavelength_for_identity(float(value)) for value in values
                         if _accepts(require_positive, value, 'wavelength_nm')}))


# ===========================================================================
# SLS fit requirements: what each fit on the SLS tab needs before it can run
# ===========================================================================

@dataclass(frozen=True)
class MissingInput:
    """One input a fit cannot run without, as `Controller.sls_fit_availability` and
    `Controller.dls_fit_availability` report it: the requirement's `code` and `phrase`,
    the Data-tab parameter key it is entered at (`param`; None for a count, which the
    loaded data, the mask or the ticks decide), for a count what the selection holds
    (`have`) against the fit's minimum (`need`), and a short clause read off the state
    when the requirement writes one (`detail`, such as the polarizations a ticked set
    mixes; '' otherwise). The GUI names the Data-tab row from `param`, so the controller
    carries no display name."""
    code: str
    phrase: str
    param: Optional[str] = None
    have: Optional[int] = None
    need: Optional[int] = None
    detail: str = ''


@dataclass(frozen=True)
class FitAvailability:
    """Whether one fit can run on the committed state it was judged on (`ok`), and every
    input it lacks, in roster order (`missing`; empty when `ok`)."""
    ok: bool
    missing: Tuple[MissingInput, ...] = ()


def _series_key(concentration: Optional[float], item_id: str) -> SeriesKey:
    """The key of one SLS series on the single-concentration paths and in the mask: its
    concentration in g/mL when one is entered, an unusable one included (the roster greys
    it and the data model refuses it), and `SeriesId(item_id)` when none is, so a missing
    concentration is never matched against the blank's zero or another series' absence."""
    return SeriesId(item_id) if concentration is None else float(concentration)


def _member_key(concentration: Optional[float], item_id: str) -> Optional[SeriesKey]:
    """The key of one loaded SLS series from its committed concentration, the form the mask
    can match it by: `_series_key` when no concentration is entered or the data model accepts
    the one entered, and None for an entered one it refuses, which the mask can match only by
    the series' item id."""
    if concentration is None or _accepts(require_non_negative, concentration,
                                         'concentration_g_per_mL'):
        return _series_key(concentration, item_id)
    return None


def _series_identity(key: Optional[SeriesKey]):
    """The form a series key is compared in when a series is chosen: a concentration's
    identity (`round_concentration_for_identity`), so two routes to one concentration are
    one series and the later a repeat, and a `SeriesId` as it is, never a repeat of
    another. None, which selects nothing, stays None and matches no series."""
    if key is None or isinstance(key, SeriesId):
        return key
    return round_concentration_for_identity(key)


def _above_blank(concentration: Optional[float]) -> bool:
    """A concentration entered above the blank: finite and above zero. None (not entered)
    and the blank's zero are not."""
    return concentration is not None and math.isfinite(concentration) and concentration > 0


def _concentration_count(concentrations) -> int:
    """Distinct concentrations above the blank among `concentrations`, distinct as
    `round_concentration_for_identity` judges them: one concentration entered by two
    routes (0.00045 g/mL parsed, 0.45 mg/mL typed) differs in its last bit and counts
    once. A series with no concentration counts none. THE count the fits that regress on c
    are offered by, the roster's and the controller's (`Controller.run_zimm`'s pre-check
    and the candidate builders)."""
    return len({round_concentration_for_identity(c) for c in concentrations
                if _above_blank(c)})


@dataclass(frozen=True, eq=False)
class _SLSSeries:
    """One SLS series as the fit requirements read it, `item_id` the measurement it is.
    `params` are the values it is composed with (`_composed_values`). `angles` are the
    loaded angles sorted, the order the engine's arrays carry. `read` is whether the SLS
    fits read the series (`Controller._sls_read_series`, the one rule). `hidden` flags each
    angle the fits do not read: every angle of a series they do not read, else each one
    the mask hides (`SLSMask.is_masked` at the series' key, the predicate
    `masked_rayleigh` applies); it is None only when an entered concentration is unusable,
    since the mask is keyed by it. So a count over the shown points counts only the
    series the fits read. `raw_angles` are the angles as loaded and `blank` the measured
    blank the series resolves to (None without one), for the blank's own comparison, with
    `blank_params` the values that blank is composed with."""
    params: Dict[str, Any]
    angles: np.ndarray
    raw_angles: np.ndarray
    hidden: Optional[np.ndarray]
    blank: Optional[LoadedMeasurement]
    item_id: str
    blank_params: Optional[Dict[str, Any]] = None
    read: bool = True

    @property
    def concentration(self) -> Optional[float]:
        """The committed concentration when it is one a fit can use, else None: not
        entered, or entered and unusable."""
        c = self.params.get('concentration_g_per_mL')
        return float(c) if _accepts(require_non_negative, c, 'concentration_g_per_mL') else None

    @property
    def entered(self) -> bool:
        """A concentration was entered, usable or not."""
        return self.params.get('concentration_g_per_mL') is not None

    @property
    def key(self) -> Optional[SeriesKey]:
        """The series' key (`_member_key`), None for an entered concentration the data
        model refuses."""
        return _member_key(self.params.get('concentration_g_per_mL'), self.item_id)

    @property
    def above_blank(self) -> bool:
        """A concentration entered above the blank, one the fits that regress on c read."""
        return _above_blank(self.concentration)

    @property
    def has_shown_point(self) -> bool:
        """At least one of its points is left by the mask."""
        return self.hidden is not None and not bool(np.all(self.hidden))


@dataclass(frozen=True, eq=False)
class _SLSFitState:
    """The committed sample state the requirements are judged on, built once per
    `Controller.sls_fit_availability` call: the fraction's series, whether a measured
    blank exists and the typed blank's problem, the selection (the chosen
    concentration's shown angles, the chosen angle), and the contrasts the Mie and
    core-shell fits are handed. Committed parameters and the mask only, never a value
    computed from the intensities."""
    series: Tuple[_SLSSeries, ...]
    has_measured_blank: bool
    typed_blank_problem: str
    chosen_angles: Tuple[float, ...]
    angle: Optional[float]
    mie_contrast: Optional[float]
    core_shell_contrasts: Tuple[Optional[float], Optional[float]]


@dataclass(frozen=True)
class FitRequirement:
    """One input a fit needs to run: a stable `name`, the `code` and `phrase` a missing
    one is reported with, the Data-tab key it is entered at (`param`), and its check over
    the roster's state (`_SLSFitState` for an SLS row, `_DLSFitState` for a DLS one),
    either `holds` (a condition) or `count` with its minimum `need`; a condition may also
    write a `detail` from the state for its missing line. The phrase says what is needed
    in plain words, the one wording every surface that names the requirement reads, the
    User-Manual's tables included."""
    name: str
    code: str
    phrase: str
    param: Optional[str] = None
    holds: Optional[Callable[[Any], bool]] = None
    count: Optional[Callable[[Any], int]] = None
    need: Optional[int] = None
    detail: Optional[Callable[[Any], str]] = None

    def judge(self, state) -> Optional[MissingInput]:
        """None when the requirement holds on `state`, else what is missing."""
        if self.count is not None:
            have = int(self.count(state))
            if have >= self.need:
                return None
            return MissingInput(self.code, self.phrase, self.param, have, self.need)
        if self.holds(state):
            return None
        return MissingInput(self.code, self.phrase, self.param,
                            detail=self.detail(state) if self.detail is not None else '')


def _availability(requirements: Sequence[FitRequirement], state) -> FitAvailability:
    """One roster entry judged on `state`: every requirement it lacks, in roster order."""
    missing = tuple(m for m in (r.judge(state) for r in requirements) if m is not None)
    return FitAvailability(ok=not missing, missing=missing)


def _accepts(validator, value, key: str) -> bool:
    """Does the data model's own field check accept this committed value? The check
    `SLSMeasurement.__post_init__` applies, asked rather than restated, so the roster
    and the refusal cannot be sized differently."""
    try:
        validator(value, key)
    except (TypeError, ValueError):
        return False
    return True


def _every_built_measurement_accepts(key: str, validator) -> Callable[[_SLSFitState], bool]:
    """A check that `key` passes `validator` on every measurement `_rayleigh_for_sample`
    builds for the fraction: each series, and the measured blank each resolves to."""
    def holds(state: _SLSFitState) -> bool:
        for s in state.series:
            for params in (s.params, s.blank_params if s.blank else None):
                if params is not None and not _accepts(validator, params.get(key), key):
                    return False
        return True
    return holds


def _if_entered(validator):
    """`validator` applied only to a value that was entered, a None passing: the shape
    `SLSMeasurement.__post_init__` gives the optional solute and shell indices."""
    def check(value, key: str) -> None:
        if value is not None:
            validator(value, key)
    return check


def _typed_blank_holds(state: _SLSFitState) -> bool:
    """The typed 90° blank passes `_typed_blank_problem`, the predicate the blank is
    built under, whenever a series will be built from it (no measured blank anywhere)."""
    return state.has_measured_blank or not state.series or not state.typed_blank_problem


def _blank_angles_hold(state: _SLSFitState) -> bool:
    """Every series' measured blank shares its angles: `analysis.sls.same_angles`, the
    comparison `compute_excess_rayleigh_ratio` refuses a blank by."""
    for s in state.series:
        if s.blank is None:
            continue
        b = np.asarray(s.blank.raw.get('angles_deg', []), dtype=float)
        if not same_angles(s.raw_angles, b):
            return False
    return True


def _shown_concentration_count(series: Sequence[_SLSSeries]) -> int:
    """Distinct concentrations above zero with at least one point the mask leaves, the
    count `zimm_analysis` reads off its design (and `Controller.run_zimm`'s own
    pre-check, so the two are one computation), through `_concentration_count`. A series
    with no concentration counts none: the fits that regress on c leave it out."""
    return _concentration_count(s.concentration for s in series if s.has_shown_point)


def _angle_count(series: Sequence[_SLSSeries]) -> int:
    """Distinct angles with at least one point the mask leaves, over `series`, counted as
    the designs count them: by the angle identity, through `analysis.sls.angle_levels`, so
    one angle at two solvent indices is one. The count reads the committed angles alone, so
    a series whose wavelength or solvent index the universal rows refuse still adds its
    angles: the missing input is named by its own row, never as too few angles."""
    shown = [s.angles[~np.asarray(s.hidden, dtype=bool)] for s in series
             if s.hidden is not None]
    return int(angle_levels(np.concatenate(shown)).size) if shown else 0


def _shown_angle_count(state: _SLSFitState) -> int:
    """`_angle_count` over the series Zimm and Berry keep, those with a concentration
    above zero entered."""
    return _angle_count([s for s in state.series if s.above_blank])


def _form_factor_input(s: _SLSSeries) -> Optional[float]:
    """The concentration `analysis.sls.form_factor_series` is handed for one series: None
    when none was entered, the value when it is usable, and NaN for an entered one the
    data model refuses, which the rule reads as neither (the universal row names it)."""
    if not s.entered:
        return None
    return math.nan if s.concentration is None else s.concentration


def _form_factor_series_read(state: _SLSFitState) -> Tuple[_SLSSeries, ...]:
    """The series a form-factor fit reads, chosen by `analysis.sls.form_factor_series`,
    the rule the fit applies, so the roster's verdict and the fit's choice are one: every
    series above zero with a point shown when one is, else the first shown series with no
    concentration in load order. A series is shown when the mask leaves one of its points,
    the committed-state form of the fit's own test."""
    chosen, _left = form_factor_series([_form_factor_input(s) for s in state.series],
                                       [s.has_shown_point for s in state.series])
    return tuple(state.series[i] for i in chosen)


def _form_factor_angle_count(state: _SLSFitState) -> int:
    """`_angle_count` over the series the form-factor fit reads."""
    return _angle_count(_form_factor_series_read(state))


def _form_factor_series_count(state: _SLSFitState) -> int:
    """Distinct series the form-factor fit reads with a point shown: a concentration by
    its identity, a series with no concentration by its `SeriesId`."""
    return len({_series_identity(s.key) for s in _form_factor_series_read(state)
                if s.has_shown_point})


def _shown_at_angle_count(state: _SLSFitState) -> int:
    """Distinct concentrations above zero whose point at the chosen angle the mask leaves
    in at least one series, the point found by `analysis.sls.angle_index`, as the fits find
    it: the count `single_angle_ladder` and `calibration_free_a2` refuse below two, through
    `_concentration_count`, so a repeat counts once and a series with no concentration,
    which both leave out, none."""
    if state.angle is None:
        return 0
    shown = []
    for s in state.series:
        if not s.above_blank or s.hidden is None:
            continue
        i = angle_index(s.angles, state.angle)
        if i is not None and not s.hidden[i]:
            shown.append(s.concentration)
    return _concentration_count(shown)


def _usable_contrast(m: Optional[float]) -> bool:
    """The form-factor fits' own test of a relative refractive index m."""
    return m is not None and math.isfinite(m) and m > 0


# The contrasts are n/n_solvent, so a solvent index the universal check already names
# leaves them unformed, and an entered solute or shell index the universal checks
# refuse is named there; the Mie, core and shell rows hold then, so no entered index
# is named twice.
_SOLVENT_INDEX_HOLDS = _every_built_measurement_accepts(
    'solvent_refractive_index', require_positive)
_SOLUTE_INDEX_HOLDS = _every_built_measurement_accepts(
    'solute_refractive_index', _if_entered(require_positive))
_SHELL_INDEX_HOLDS = _every_built_measurement_accepts(
    'shell_refractive_index', _if_entered(require_positive))

_REQ_SOLUTE_NAME = FitRequirement(
    'solute_name', 'missing_param', 'a solute name', param='polymer_name',
    holds=_every_built_measurement_accepts('polymer_name', require_non_empty_string))
_REQ_SOLVENT_NAME = FitRequirement(
    'solvent_name', 'missing_param', 'a solvent name', param='solvent_name',
    holds=_every_built_measurement_accepts('solvent_name', require_non_empty_string))
_REQ_CONCENTRATION = FitRequirement(
    'concentration', 'missing_param', 'a concentration, zero or above, or none',
    param='concentration_g_per_mL',
    holds=_every_built_measurement_accepts('concentration_g_per_mL',
                                           _if_entered(require_non_negative)))
_REQ_TEMPERATURE = FitRequirement(
    'temperature', 'missing_param', 'a temperature above absolute zero',
    param='temperature_K',
    holds=_every_built_measurement_accepts('temperature_K', require_positive))
_REQ_WAVELENGTH = FitRequirement(
    'wavelength', 'missing_param', 'a wavelength above zero', param='wavelength_nm',
    holds=_every_built_measurement_accepts('wavelength_nm', require_positive))
_REQ_SOLVENT_INDEX = FitRequirement(
    'solvent_index', 'missing_param', 'a solvent refractive index above zero',
    param='solvent_refractive_index', holds=_SOLVENT_INDEX_HOLDS)
_REQ_ENTERED_SOLUTE_INDEX = FitRequirement(
    'entered_solute_index', 'missing_param',
    'a solute refractive index above zero, or none',
    param='solute_refractive_index', holds=_SOLUTE_INDEX_HOLDS)
_REQ_ENTERED_SHELL_INDEX = FitRequirement(
    'entered_shell_index', 'missing_param',
    'a shell refractive index above zero, or none',
    param='shell_refractive_index', holds=_SHELL_INDEX_HOLDS)
_REQ_ENTERED_DNDC = FitRequirement(
    'entered_dndc', 'missing_param',
    'a dn/dc that is a finite number other than zero, or none',
    param='dn_dc_mL_per_g',
    holds=_every_built_measurement_accepts('dn_dc_mL_per_g',
                                           require_nonzero_finite_or_none))
_REQ_TYPED_BLANK = FitRequirement(
    'typed_blank', 'missing_param',
    'when no solvent blank was measured, a solvent blank intensity at 90° at or above '
    'the dark count rate, or none',
    param=_TYPED_BLANK_FIELD, holds=_typed_blank_holds)
_REQ_BLANK_ANGLES = FitRequirement(
    'blank_angles', 'blank_angles_differ',
    'when a solvent blank is paired with a series, a blank measured at that '
    "series' angles",
    param='solvent_blank_item_id', holds=_blank_angles_hold)

_REQ_TWO_CONCENTRATIONS = FitRequirement(
    'two_concentrations', 'too_few_concentrations',
    'at least two concentrations above zero that are not hidden',
    count=lambda state: _shown_concentration_count(state.series), need=2)
_REQ_ONE_CONCENTRATION = FitRequirement(
    'one_concentration', 'too_few_concentrations',
    'at least one series above the blank that is not hidden',
    count=_form_factor_series_count, need=1)
_REQ_TWO_ANGLES = FitRequirement(
    'two_angles', 'too_few_angles', 'at least two angles that are not hidden',
    count=_shown_angle_count, need=2)
# The form-factor floor's angle rows count the series that fit reads, so a sample whose
# series carry no concentration is judged on the one it fits.
_REQ_FF_TWO_ANGLES = replace(_REQ_TWO_ANGLES, count=_form_factor_angle_count)
_REQ_THREE_ANGLES = FitRequirement(
    'three_angles', 'too_few_angles', 'at least three angles that are not hidden',
    count=_form_factor_angle_count, need=3)
_REQ_ANGLES_AT_CONCENTRATION = FitRequirement(
    'angles_at_concentration', 'too_few_angles',
    'at least two angles not hidden at the chosen concentration',
    count=lambda state: int(angle_levels(state.chosen_angles).size), need=2)
_REQ_CONCENTRATIONS_AT_ANGLE = FitRequirement(
    'concentrations_at_angle', 'too_few_concentrations',
    'at least two concentrations above zero not hidden at the chosen angle',
    count=_shown_at_angle_count, need=2)
_REQ_MIE_SOLUTE_INDEX = FitRequirement(
    'mie_solute_index', 'missing_param', 'a solute refractive index above zero',
    param='solute_refractive_index',
    holds=lambda state: (not _SOLVENT_INDEX_HOLDS(state) or not _SOLUTE_INDEX_HOLDS(state)
                         or _usable_contrast(state.mie_contrast)))
_REQ_CORE_INDEX = FitRequirement(
    'core_index', 'missing_param', 'a solute refractive index above zero, for the core',
    param='solute_refractive_index',
    holds=lambda state: (not _SOLVENT_INDEX_HOLDS(state) or not _SOLUTE_INDEX_HOLDS(state)
                         or _usable_contrast(state.core_shell_contrasts[0])))
_REQ_SHELL_INDEX = FitRequirement(
    'shell_index', 'missing_param', 'a shell refractive index above zero',
    param='shell_refractive_index',
    holds=lambda state: (not _SOLVENT_INDEX_HOLDS(state) or not _SHELL_INDEX_HOLDS(state)
                         or _usable_contrast(state.core_shell_contrasts[1])))


#: What every SLS fit needs: the identity and optics each measurement is built from,
#: an entered concentration, solute or shell index and dn/dc among them, and the solvent
#: blank it is subtracted against. A missing calibrant reading, standard refractive
#: index, dn/dc or concentration is not here: the fit runs and flags its scale. The fits
#: that regress on c declare their need through their concentration counts.
SLS_UNIVERSAL_REQUIREMENTS: Tuple[FitRequirement, ...] = (
    _REQ_SOLUTE_NAME, _REQ_SOLVENT_NAME, _REQ_CONCENTRATION, _REQ_TEMPERATURE,
    _REQ_WAVELENGTH, _REQ_SOLVENT_INDEX, _REQ_ENTERED_SOLUTE_INDEX,
    _REQ_ENTERED_SHELL_INDEX, _REQ_ENTERED_DNDC, _REQ_TYPED_BLANK, _REQ_BLANK_ANGLES,
)

_FORM_FACTOR_FLOOR = SLS_UNIVERSAL_REQUIREMENTS + (_REQ_ONE_CONCENTRATION,
                                                   _REQ_FF_TWO_ANGLES)

#: The one declaration of what each SLS fit needs to run, keyed by the SLS tab's Method
#: keys and by ('form_factor', model) for each P(q) model; every tuple opens with the
#: universal requirements. The plain 'form_factor' key holds what every model needs,
#: so the Method entry follows it and the P(q) entries and Run follow the model's key.
#: Only committed inputs and counts appear here; a condition on the measured values
#: (an excess at or below zero, say) is the fit's own refusal when it runs.
SLS_FIT_REQUIREMENTS: Dict[Union[str, Tuple[str, str]], Tuple[FitRequirement, ...]] = {
    'zimm': SLS_UNIVERSAL_REQUIREMENTS + (_REQ_TWO_CONCENTRATIONS, _REQ_TWO_ANGLES),
    'berry': SLS_UNIVERSAL_REQUIREMENTS + (_REQ_TWO_CONCENTRATIONS, _REQ_TWO_ANGLES),
    'form_factor': _FORM_FACTOR_FLOOR,
    ('form_factor', ff.SPHERE): _FORM_FACTOR_FLOOR,
    ('form_factor', ff.DEBYE): _FORM_FACTOR_FLOOR,
    ('form_factor', ff.ELLIPSOID): SLS_UNIVERSAL_REQUIREMENTS + (
        _REQ_ONE_CONCENTRATION, _REQ_THREE_ANGLES),
    ('form_factor', ff.MIE): _FORM_FACTOR_FLOOR + (_REQ_MIE_SOLUTE_INDEX,),
    ('form_factor', ff.CORE_SHELL): SLS_UNIVERSAL_REQUIREMENTS + (
        _REQ_ONE_CONCENTRATION, _REQ_THREE_ANGLES, _REQ_CORE_INDEX, _REQ_SHELL_INDEX),
    'debye': SLS_UNIVERSAL_REQUIREMENTS + (_REQ_ANGLES_AT_CONCENTRATION,),
    'guinier': SLS_UNIVERSAL_REQUIREMENTS + (_REQ_ANGLES_AT_CONCENTRATION,),
    'ladder': SLS_UNIVERSAL_REQUIREMENTS + (_REQ_CONCENTRATIONS_AT_ANGLE,),
    'calfree': SLS_UNIVERSAL_REQUIREMENTS + (_REQ_CONCENTRATIONS_AT_ANGLE,),
    'rayleigh': SLS_UNIVERSAL_REQUIREMENTS,
}


# ---- what each DLS analysis needs before it can run (DLS_FIT_REQUIREMENTS) ----

@dataclass(frozen=True, eq=False)
class _DLSFitState:
    """The committed state the DLS requirements are judged on, built once per
    `Controller.dls_fit_availability` call: the values each run named is composed with
    (`runs`, in the order named, each `_composed_values`), their display names (`names`,
    for a missing line that must say which runs lack an input) and the angles a DDLS fit
    is told to leave out (`exclude_angles`). Committed values and ticks only, never a value
    computed from a correlogram."""
    runs: Tuple[Dict[str, Any], ...]
    names: Tuple[str, ...] = ()
    exclude_angles: Tuple[float, ...] = ()


def _each_run(check: Callable[[Dict[str, Any]], bool]) -> Dict[str, Callable]:
    """The `holds` and `detail` of a requirement every run judged must meet: that each
    run's composed values (`_composed_values`) pass `check`, and, when more than one run
    is judged, the names of those that do not (one run needs no naming: the tab asking
    names it)."""
    def holds(state: _DLSFitState) -> bool:
        return all(check(p) for p in state.runs)

    def detail(state: _DLSFitState) -> str:
        if len(state.runs) < 2:
            return ''
        return ', '.join(n for n, p in zip(state.names, state.runs, strict=True)
                         if not check(p))
    return {'holds': holds, 'detail': detail}


def _every_run_accepts(key: str, validator) -> Dict[str, Callable]:
    """`_each_run` for `key` passing `validator`, the data model's own field check:
    `_every_built_measurement_accepts`'s question asked of DLS runs."""
    return _each_run(lambda p: _accepts(validator, p.get(key), key))


def _distinct_count(key: str, validator, form) -> Callable[[_DLSFitState], int]:
    """Distinct values of `key` among the runs judged, each in its identity `form`, a
    value the data model would refuse not counted: the angle or concentration count the
    pooled fits need two of."""
    def count(state: _DLSFitState) -> int:
        return len({form(p.get(key)) for p in state.runs
                    if _accepts(validator, p.get(key), key)})
    return count


def _run_polarization_states(state: _DLSFitState) -> Set[Optional[str]]:
    """The polarization states of the runs judged, through `polarization_state`, the one
    mapping (VU and an absent tag are one unpolarized state)."""
    return {_polarization_state(p.get('analyzer_geometry')) for p in state.runs}


def _named_polarization_states(states) -> str:
    """The states a set mixes, named as the pooled fits' refusal names them."""
    return ', '.join(sorted(g if g else 'untagged' for g in states))


def _usable_solute_index(p: Dict[str, Any]) -> bool:
    """The run is composed with a solute refractive index, its sample's, that
    `reweight_distribution` can form a contrast from: present, finite and above zero."""
    try:
        n = float(p.get('solute_refractive_index'))
    except (TypeError, ValueError):
        return False
    return math.isfinite(n) and n > 0


class DDLSRun(NamedTuple):
    """One DLS run as the DDLS pairing reads it from its committed values: its item id, its
    angle identity bucket (`round_angle_for_identity`; None when it has no usable angle),
    its polarization state (`polarization_state`) and what the roster's universal rows say
    it lacks (`DLS_UNIVERSAL_REQUIREMENTS`, () when it builds)."""
    item_id: str
    angle: Optional[float]
    state: Optional[str]
    missing: Tuple[MissingInput, ...]


class DDLSPairing(NamedTuple):
    """THE DDLS pairing (`ddls_pairing`): every run it was handed (`runs`) and the angle
    buckets holding both a VV and a VH among the runs with nothing missing, a source a
    replicate average stands in for excepted (`paired`)."""
    runs: Tuple[DDLSRun, ...]
    paired: frozenset
    superseded: frozenset = frozenset()

    def runs_at(self, angles) -> list:
        """The item ids of the pairable runs (VV or VH, nothing missing, not stood in for)
        whose bucket is among `angles`, in the order the runs were handed."""
        at = {round_angle_for_identity(float(a)) for a in angles}
        return [r.item_id for r in self.runs
                if r.item_id not in self.superseded and not r.missing
                and r.state is not None and r.angle in at]

    def tagged_runs(self) -> list:
        """The item ids of the VV and VH runs, not stood in for, at the angles holding both
        by their tags alone, an input missing or not, or every such run when no angle does
        (a run with no angle pairs nowhere): the runs whose missing inputs name why no pair
        is complete, for the availability rows to read when none is."""
        tagged = [r for r in self.runs
                  if r.item_id not in self.superseded and r.state is not None]
        at = _ddls_paired_angles((r.angle, r.state) for r in tagged if r.angle is not None)
        return [r.item_id for r in tagged if r.angle in at] or [r.item_id for r in tagged]


def ddls_pairing(runs, superseded=frozenset()) -> DDLSPairing:
    """The DDLS pairing of a sample's runs, read from committed values and building
    nothing: `runs` holds (item id, its composed values, `_composed_values`) pairs, and
    `superseded` the item ids a replicate average stands in for. An angle pairs when it
    holds both a VV and a VH among the runs with nothing missing and not stood in for
    (`_ddls_paired_angles`). The one computation behind the DDLS correlogram summary, the
    runs a DDLS fit builds and judges its availability over, and the fit's own pairing
    (`Controller.ddls_correlogram_summary`, `ddls_paired_runs`, `ddls_fit_runs`,
    `run_ddls`), so none of them can disagree about which runs pair."""
    out = []
    for item_id, values in runs:
        missing = _availability(DLS_UNIVERSAL_REQUIREMENTS,
                                _DLSFitState(runs=(values,))).missing
        angle = values.get('angle_deg')
        bucket = (round_angle_for_identity(float(angle))
                  if _accepts(require_scattering_angle, angle, 'angle_deg') else None)
        state = _polarization_state(values.get('analyzer_geometry'))
        out.append(DDLSRun(item_id, bucket, state, missing))
    superseded = frozenset(superseded)
    paired = frozenset(_ddls_paired_angles(
        (r.angle, r.state) for r in out if not r.missing and r.item_id not in superseded))
    return DDLSPairing(tuple(out), paired, superseded)


def _ddls_pairs(state: _DLSFitState) -> set:
    """The angles holding both a VV and a VH run among the runs judged, by
    `_ddls_paired_angles`, the pairing rule `run_ddls` applies."""
    return _ddls_paired_angles(
        (p['angle_deg'], p.get('analyzer_geometry')) for p in state.runs
        if _accepts(require_scattering_angle, p.get('angle_deg'), 'angle_deg'))


# The universal rows, one per Data-tab parameter `DLSMeasurement.__post_init__` refuses,
# worded as the SLS row for the same parameter is where one exists, so both tabs name a
# missing input one way.
_DLS_REQ_SOLUTE_NAME = replace(
    _REQ_SOLUTE_NAME, **_every_run_accepts('polymer_name', require_non_empty_string))
_DLS_REQ_SOLVENT_NAME = replace(
    _REQ_SOLVENT_NAME, **_every_run_accepts('solvent_name', require_non_empty_string))
_DLS_REQ_TEMPERATURE = replace(
    _REQ_TEMPERATURE, **_every_run_accepts('temperature_K', require_positive))
_DLS_REQ_ANGLE = FitRequirement(
    'angle', 'missing_param', 'a scattering angle between 0° and 180°', param='angle_deg',
    **_every_run_accepts('angle_deg', require_scattering_angle))
_DLS_REQ_WAVELENGTH = replace(
    _REQ_WAVELENGTH, **_every_run_accepts('wavelength_nm', require_positive))
_DLS_REQ_SOLVENT_INDEX = replace(
    _REQ_SOLVENT_INDEX,
    **_every_run_accepts('solvent_refractive_index', require_positive))
_DLS_REQ_ENTERED_CONCENTRATION = FitRequirement(
    'entered_concentration', 'missing_param', 'a concentration, zero or above, or none',
    param='concentration_g_per_mL',
    **_every_run_accepts('concentration_g_per_mL', _if_entered(require_non_negative)))
_DLS_REQ_ENTERED_VISCOSITY = FitRequirement(
    'entered_viscosity', 'missing_param', 'a viscosity above zero, or none',
    param='viscosity_Pa_s',
    **_every_run_accepts('viscosity_Pa_s', _if_entered(require_positive)))
_DLS_REQ_ENTERED_SOLUTE_INDEX = replace(
    _REQ_ENTERED_SOLUTE_INDEX,
    **_every_run_accepts('solute_refractive_index', _if_entered(require_positive)))

# A viscosity the data model refuses is the universal row's, so this one asks only that
# one was entered, the condition `_require_viscosity` refuses.
_DLS_REQ_VISCOSITY = FitRequirement(
    'viscosity', 'missing_param', 'a viscosity', param='viscosity_Pa_s',
    **_each_run(lambda p: p.get('viscosity_Pa_s') is not None))
_DLS_REQ_VIEW_SOLUTE_INDEX = replace(
    _REQ_MIE_SOLUTE_INDEX, name='view_solute_index', **_each_run(_usable_solute_index))
_DLS_REQ_TWO_ANGLES = FitRequirement(
    'two_angles', 'too_few_angles', 'at least two distinct angles',
    count=_distinct_count('angle_deg', require_scattering_angle, round_angle_for_identity),
    need=2)
_DLS_REQ_TWO_CONCENTRATIONS = FitRequirement(
    'two_concentrations', 'too_few_concentrations', 'at least two distinct concentrations',
    count=_distinct_count('concentration_g_per_mL', require_non_negative,
                          round_concentration_for_identity),
    need=2)
_DLS_REQ_CONCENTRATION_EACH = FitRequirement(
    'concentration_each', 'missing_param', 'a concentration on every ticked run',
    param='concentration_g_per_mL',
    **_each_run(lambda p: p.get('concentration_g_per_mL') is not None))
_DLS_REQ_ONE_POLARIZATION = FitRequirement(
    'one_polarization', 'mixed_polarization', 'runs of one polarization',
    param='analyzer_geometry',
    holds=lambda state: len(_run_polarization_states(state)) < 2,
    detail=lambda state: (
        f'{_named_polarization_states(_run_polarization_states(state))} ticked'))
_DLS_REQ_VV_VH_PAIR = FitRequirement(
    'vv_vh_pair', 'no_vv_vh_pair', 'an angle with both a VV and a VH run',
    param='analyzer_geometry', holds=lambda state: bool(_ddls_pairs(state)))
# With no pair at all the row above names the cause, so this one holds then.
_DLS_REQ_TICKED_PAIR = FitRequirement(
    'ticked_pair', 'too_few_angles', 'a paired angle ticked',
    holds=lambda state: (not _ddls_pairs(state) or any(
        not _value_in(a, state.exclude_angles) for a in _ddls_pairs(state))))

#: What every DLS fit of a run needs: the identity and optics each run is built from,
#: an entered concentration, viscosity or solute index among them. A missing viscosity
#: is not here: the decay-rate fits run and flag the Rh they cannot give.
DLS_UNIVERSAL_REQUIREMENTS: Tuple[FitRequirement, ...] = (
    _DLS_REQ_SOLUTE_NAME, _DLS_REQ_SOLVENT_NAME, _DLS_REQ_TEMPERATURE, _DLS_REQ_ANGLE,
    _DLS_REQ_WAVELENGTH, _DLS_REQ_SOLVENT_INDEX, _DLS_REQ_ENTERED_CONCENTRATION,
    _DLS_REQ_ENTERED_VISCOSITY, _DLS_REQ_ENTERED_SOLUTE_INDEX,
)

_DLS_INVERSION = DLS_UNIVERSAL_REQUIREMENTS + (_DLS_REQ_VISCOSITY,)

#: The one declaration of what each DLS analysis needs to run, keyed by the DLS tab's own
#: keys (a sub-tab's method, view model or source; 'gamma_q2', 'conc_extrap' and 'ddls' for
#: the fits that pool runs), each judged over the runs `Controller.dls_fit_availability` is
#: handed: once per run where a tab fits runs one at a time, once for the ticked set (whose
#: rows build) where it pools, and for every run the DDLS fit builds. A view re-presents a
#: finished fit, so it asks only for its own input. Only committed inputs and ticks appear
#: here; a condition on the measured values is the fit's own refusal when it runs.
DLS_FIT_REQUIREMENTS: Dict[Union[str, Tuple[str, str]], Tuple[FitRequirement, ...]] = {
    ('correlogram', 'cumulant'): DLS_UNIVERSAL_REQUIREMENTS,
    ('correlogram', 'single'): DLS_UNIVERSAL_REQUIREMENTS,
    ('correlogram', 'double'): DLS_UNIVERSAL_REQUIREMENTS,
    ('correlogram', 'kww'): DLS_UNIVERSAL_REQUIREMENTS,
    ('distribution', 'lognormal'): _DLS_INVERSION,
    ('distribution', 'nnls'): _DLS_INVERSION,
    ('distribution', 'contin'): _DLS_INVERSION,
    ('sphere_model', optical.RAYLEIGH): (),
    ('sphere_model', optical.RDG): (_DLS_REQ_VIEW_SOLUTE_INDEX,),
    ('sphere_model', optical.MIE): (_DLS_REQ_VIEW_SOLUTE_INDEX,),
    'gamma_q2': (_DLS_REQ_TWO_ANGLES, _DLS_REQ_ONE_POLARIZATION),
    'conc_extrap': (_DLS_REQ_CONCENTRATION_EACH, _DLS_REQ_TWO_CONCENTRATIONS,
                    _DLS_REQ_ONE_POLARIZATION),
    ('mode_map', 'double'): DLS_UNIVERSAL_REQUIREMENTS,
    ('mode_map', 'contin'): _DLS_INVERSION,
    ('mode_map', 'nnls'): _DLS_INVERSION,
    'ddls': DLS_UNIVERSAL_REQUIREMENTS + (_DLS_REQ_VV_VH_PAIR, _DLS_REQ_TICKED_PAIR),
}


# ---- what an analysis reports when an optional input is absent on the whole sample ----

class AbsentTreatment(NamedTuple):
    """What one analysis reports when an input its universal row marks "or none" is absent
    on the whole sample: `text`, the wording of the User-Manual's requirements tables;
    `lost`, the result values then absent or flagged; `kept`, the values still reported,
    unflagged by the absence. A value is named by its attribute on the analysis's result,
    dotted where it sits on a part of it (`points.rh_nm`: every point's)."""
    text: str
    lost: Tuple[str, ...]
    kept: Tuple[str, ...] = ()


# Both mappings are keyed by (fit key, requirement name). A pair has no entry where the
# analysis cannot run without the input, a row of its own asking for it, or where it does
# not read the input.

_SHAPE_FIT_KEYS = tuple(('form_factor', model) for model in ff.FORM_FACTOR_MODELS)
_ON_A_SCALE = ('mw_g_per_mol', 'a2_mol_mL_per_g2')
#: Each SLS analysis's values as (those a dn/dc or a concentration scales, those neither
#: enters).
_SLS_VALUES: Dict[Union[str, Tuple[str, str]], Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    'zimm': (_ON_A_SCALE, ('rg_nm',)),
    'berry': (_ON_A_SCALE, ('rg_nm',)),
    ('form_factor', ff.SPHERE): (_ON_A_SCALE, ('rg_nm', 'r_nm')),
    ('form_factor', ff.DEBYE): (_ON_A_SCALE, ('rg_nm',)),
    ('form_factor', ff.ELLIPSOID): (_ON_A_SCALE, (
        'rg_nm', 'axial_ratio', 'semi_axis_equatorial_nm', 'semi_axis_polar_nm')),
    ('form_factor', ff.MIE): (_ON_A_SCALE, ('rg_nm', 'r_nm')),
    ('form_factor', ff.CORE_SHELL): (_ON_A_SCALE, (
        'rg_nm', 'r_core_nm', 'r_outer_nm', 'shell_thickness_nm')),
    'debye': (('mw_apparent_g_per_mol',), ('rg_apparent_nm',)),
    'guinier': (('mw_apparent_g_per_mol',), ('rg_nm',)),
    'ladder': (('mw_apparent_g_per_mol', 'a2_apparent_mol_mL_per_g2'), ('two_a2_mw',)),
    'calfree': (('a2_mol_mL_per_g2',), ('two_a2_mw',)),
    'rayleigh': (('kc_over_dR_mol_per_g',), ('excess_rayleigh_cm_inv',)),
}

_SCALED_FIT = ('M<sub>w</sub> and A<sub>2</sub> on an arbitrary scale, flagged; '
               'R<sub>g</sub> and sizes as usual')
_SCALED_ONE_C = 'M<sub>w</sub> on an arbitrary scale, flagged; R<sub>g</sub> as usual'
_SCALED_RAYLEIGH = 'ΔR as usual; Kc/ΔR on an arbitrary scale, flagged'
_ONE_SERIES = ('One series fitted, apparent, with M<sub>w</sub> on an arbitrary scale, '
               'flagged, and no A<sub>2</sub>; R<sub>g</sub> and sizes reported')
_NO_BLANK = 'Runs once you confirm, with no solvent subtraction; every value flagged'

#: requirement name -> analysis -> the text, for every SLS pair with an entry.
_SLS_TEXTS: Dict[str, Dict[Union[str, Tuple[str, str]], str]] = {
    'entered_dndc': {
        **dict.fromkeys(('zimm', 'berry') + _SHAPE_FIT_KEYS, _SCALED_FIT),
        **dict.fromkeys(('debye', 'guinier'), _SCALED_ONE_C),
        'ladder': ('M<sub>w</sub> and A<sub>2</sub> on an arbitrary scale, flagged; '
                   '2A<sub>2</sub>M<sub>w</sub> as usual'),
        'calfree': ('2A<sub>2</sub>M<sub>w</sub> as usual; no A<sub>2</sub> from an '
                    'M<sub>w</sub> on an arbitrary scale'),
        'rayleigh': _SCALED_RAYLEIGH,
    },
    'concentration': {
        **dict.fromkeys(_SHAPE_FIT_KEYS, _ONE_SERIES),
        **dict.fromkeys(('debye', 'guinier'), _SCALED_ONE_C),
        'rayleigh': _SCALED_RAYLEIGH,
    },
    'typed_blank': dict.fromkeys(_SLS_VALUES, _NO_BLANK),
}


def _sls_treatment(name: str, fit, text: str) -> AbsentTreatment:
    """The entry of SLS requirement `name` for `fit`. A missing blank is additive and takes
    every value with it; a missing dn/dc or concentration only the scaled ones."""
    scaled, free = _SLS_VALUES[fit]
    if name == 'typed_blank':
        return AbsentTreatment(text, scaled + free)
    return AbsentTreatment(text, scaled, free)


SLS_ABSENT_TREATMENTS: Dict[Tuple[Union[str, Tuple[str, str]], str], AbsentTreatment] = {
    (fit, name): _sls_treatment(name, fit, text)
    for name, texts in _SLS_TEXTS.items() for fit, text in texts.items()
}


_NO_VISCOSITY = 'Γ and D reported; R<sub>h</sub> reads n/a'

#: Only the viscosity has entries on the DLS side.
DLS_ABSENT_TREATMENTS: Dict[Tuple[Union[str, Tuple[str, str]], str], AbsentTreatment] = {
    (fit, 'entered_viscosity'): treatment for fit, treatment in {
        ('correlogram', 'cumulant'): AbsentTreatment(
            _NO_VISCOSITY, ('rh_nm',), ('gamma_s_inv', 'd_m2_s')),
        ('correlogram', 'single'): AbsentTreatment(
            _NO_VISCOSITY, ('mode.rh_nm',), ('mode.gamma_s_inv', 'mode.d_m2_s')),
        ('correlogram', 'double'): AbsentTreatment(
            _NO_VISCOSITY, ('mode1.rh_nm', 'mode2.rh_nm'),
            ('mode1.gamma_s_inv', 'mode1.d_m2_s', 'mode2.gamma_s_inv', 'mode2.d_m2_s')),
        ('correlogram', 'kww'): AbsentTreatment(
            'Γ and τ reported; R<sub>h</sub> reads n/a',
            ('rh_from_tau_c_nm', 'rh_from_mean_tau_nm'),
            ('tau_c_s', 'mean_tau_s', 'gamma_from_tau_c_s_inv',
             'gamma_from_mean_tau_s_inv')),
        ('mode_map', 'double'): AbsentTreatment(
            _NO_VISCOSITY, ('points.rh_nm',), ('points.gamma_s_inv', 'points.d_m2_s')),
        'gamma_q2': AbsentTreatment(_NO_VISCOSITY, ('rh_nm',), ('gamma_s_inv', 'd_m2_s')),
        'conc_extrap': AbsentTreatment(
            'D<sub>0</sub> and k<sub>D</sub> reported; R<sub>h,0</sub> reads n/a',
            ('rh0_nm',), ('d0_m2_s', 'kd_mL_per_g')),
        'ddls': AbsentTreatment(
            'D<sub>t</sub>, D<sub>r</sub> and τ<sub>rot</sub> reported; R<sub>h,t</sub> '
            'reads n/a, and there are no shape models',
            ('rh_t_nm',), ('gamma_vv_s_inv', 'gamma_vh_s_inv', 'd_t_m2_s', 'd_r_rad2_s',
                           'rotational_time_s')),
    }.items()
}
