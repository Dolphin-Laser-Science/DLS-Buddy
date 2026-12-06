"""
core/sample.py
==============

Who owns each parameter a measurement is analysed with, and where each stored value came
from.

**A parameter has one owner.** The *sample* owns its identity (polymer, solvent, the
nominal temperature and the wavelength: a sample is one material measured at one
wavelength) and the properties of its solute and solvent: the solvent viscosity, dn/dc,
the solute and shell refractive indices, the chain type, the typed 90° solvent intensity,
and a display name. The *run* owns its own axes and optics: its label, concentration,
actual temperature, angle, the solvent index at its own temperature, its mean count rate,
its Mw fraction, its polarization and its solvent-blank link. Each value is stored once,
by its owner, and the engine's measurement object is composed from a run and its sample
(`core.workspace.LoadedMeasurement.build`), so two runs of one sample cannot disagree
about a sample property, and every run of a sample is at its one wavelength, so a
property that holds at one wavelength (dn/dc, the solute and shell indices, the typed
blank) holds for every run that reads it. The temperature is the one field both own: the
run's is the temperature it was measured at, the sample's the nominal one its identity is
compared by (`core.workspace.sample_group_key`) and a run with none composes.

**Every stored value carries a `Tag`**: its origin, from a closed vocabulary, and the
condition a program-set value was stated or computed at (the solvent and temperature, and
for a run's value the wavelength it is composed with), so a file's offer is listed only
where its condition holds. The mean count rate keeps the origin strings it always had,
because the derived static point and its picker read them.

**The solvent decides who supplies its viscosity and refractive index**
(`library_supplies`). A solvent the library carries, in either list (measured or
estimated properties), matched by name however it was entered, supplies the sample's
viscosity and every run's solvent index: the library's own values, unrounded, evaluated
through `library_value` at each run's own temperature (its actual one, else the sample's
nominal) and the sample's wavelength each time a measurement is composed, so they follow
every edit. Outside the record's validated range the library still evaluates its form,
extrapolated, and the value carries a note naming the range; it supplies none only where
a temperature or wavelength is missing or the form gives no number. Any other solvent's
two values are the user's, typed or adopted from a file, and compose exactly as stored: a
later edit of the temperature, wavelength or solvent leaves them, since nothing the
program holds can tell whether they still apply. While the library supplies a field its
stored value is kept, unused, and composes again once the sample's solvent is named as one
the library does not carry, which is also the way to enter one's own values. A surface
that shows a library value rounds it at the place its display uncertainty supports.

**A run's records** (`RECORD_KEYS`) say what happened to the run, and re-derive nothing if
edited: they are never composed into the engine's object, never compared for pending edits
and never edited.

* ``correlogram_baseline_source`` -- which baseline normalized a raw-counts correlogram into
  g2-1, and the alternative (the one format that ships raw counts and two baselines); the
  workspace keeps the correlogram, not the counts it came from.
* ``vendor_mean_count_rate_cps``, ``vendor_duration_s``, ``vendor_solvent_refractive_index``
  -- what the instrument file said, kept verbatim even when the user commits another value.
  The nominal duration is not the trace's own span (an ALV file reports 10 s for a trace
  section spanning 9.88 s).
* ``derived_intensity_source``, ``derived_intensity_notes`` -- how a derived static point was
  made: which count-rate sources its DLS runs carried and what collating them disclosed. The
  point is a snapshot with its provenance, never a live view: editing a source run never
  re-derives it.
* ``replicate_temperatures_K``, ``replicate_temperature_span_K`` -- a replicate average's
  source temperatures (a correlogram average's in selection order, a series average's in
  load order) and their span, recorded and never refused.
* ``replicate_intensity_spread``, ``replicate_intensity_spread_angle_deg`` -- an average of
  SLS series' largest relative difference between its series at one angle, (max - min) /
  min, and that angle in degrees: a value, never a verdict. Absent where an intensity is
  not positive, since the figure divides by the smallest.
* ``replicate_amplitude_spread``, ``replicate_amplitude_worst`` -- the sample SD of the
  per-run amplitudes and the run furthest from 1, as [name, a_i - 1, item id]: a datum.
* ``replicate_count_rates_cps``, ``replicate_count_rate_spread`` -- each source run's usable
  rate (None where it had none) and their spread, (max - min) / min.
* ``sample_offers`` (`SAMPLE_OFFERS_KEY`) -- the sample-owned values the run's file stated,
  each ``{'field', 'value', 'condition'}``: an offer the user may adopt into the sample
  (`core.workspace.Workspace.sample_offers`), never applied by a load.

Pure Python over `physics.solvents` and the data model's identity forms: no Qt, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from core.data_models import (KELVIN_AT_ZERO_CELSIUS, casefold_identity_name,
                              round_temperature_for_identity, round_wavelength_for_identity)
from physics import solvents as solvents_lib


# ===========================================================================
# The owner rosters
# ===========================================================================

#: The sample's identity: what a load joins by and what names the sample. A later load
#: joins an earlier sample only when its file states all four
#: (`core.workspace.identity_is_full`). The wavelength is identity because a sample is one
#: material measured at one wavelength: runs at two stated wavelengths are two samples,
#: associated across samples by their polymer, solvent and temperature.
IDENTITY_FIELDS = ('polymer_name', 'solvent_name', 'temperature_K', 'wavelength_nm')
#: The properties of the sample's solute and solvent, stored once per sample.
SAMPLE_PROPERTY_FIELDS = ('viscosity_Pa_s', 'dn_dc_mL_per_g', 'solute_refractive_index',
                          'shell_refractive_index', 'chain_type',
                          'solvent_blank_intensity_90deg')
#: Every field a sample stores; `name` is a display label set by the user, never identity.
SAMPLE_FIELDS = IDENTITY_FIELDS + SAMPLE_PROPERTY_FIELDS + ('name',)
#: Every field a DLS run stores.
DLS_RUN_FIELDS = ('label', 'concentration_g_per_mL', 'temperature_K', 'angle_deg',
                  'solvent_refractive_index', 'mean_count_rate_cps',
                  'mw_fraction', 'analyzer_geometry')
#: Every field an SLS series stores.
SLS_RUN_FIELDS = ('label', 'concentration_g_per_mL', 'temperature_K',
                  'solvent_refractive_index', 'mw_fraction', 'analyzer_geometry',
                  'solvent_blank_item_id')
#: Each measurement kind's run fields.
RUN_FIELDS = {'dls': DLS_RUN_FIELDS, 'sls': SLS_RUN_FIELDS}


def owner_of(kind: str, key: str) -> str:
    """Who stores `key` for a measurement of `kind` ('dls' or 'sls'): 'run', 'sample', or
    'both' for the temperature (the run's actual one and the sample's nominal one).

    The one predicate that splits a flat parameter set by owner. Raises KeyError for a key
    neither the kind's run nor a sample stores, and for an unknown kind."""
    on_run = key in RUN_FIELDS[kind]
    on_sample = key in SAMPLE_FIELDS
    if on_run and on_sample:
        return 'both'
    if on_run:
        return 'run'
    if on_sample:
        return 'sample'
    raise KeyError(f'{key!r} is neither a {kind} run field nor a sample field.')


# ===========================================================================
# A run's records: what happened, never a knob
# ===========================================================================

#: The key of a run's record listing the sample-owned values its file stated, each an
#: offer never applied by a load (the module docstring).
SAMPLE_OFFERS_KEY = 'sample_offers'

#: Every key a run's `records` may hold; what each records is the module docstring's.
RECORD_KEYS = frozenset({
    'correlogram_baseline_source',
    'vendor_mean_count_rate_cps', 'vendor_duration_s', 'vendor_solvent_refractive_index',
    'derived_intensity_source', 'derived_intensity_notes',
    'replicate_temperatures_K', 'replicate_temperature_span_K',
    'replicate_amplitude_spread', 'replicate_amplitude_worst',
    'replicate_count_rates_cps', 'replicate_count_rate_spread',
    'replicate_intensity_spread', 'replicate_intensity_spread_angle_deg',
    SAMPLE_OFFERS_KEY,
})


# ===========================================================================
# The provenance tag
# ===========================================================================

#: Where a value came from: read from the instrument file, supplied by the solvent library,
#: adopted by the user from a file's offer, typed by the user, written by the Synthetic
#: Generator, made by the program from other runs (a derived static point), or carried by a
#: replicate average from its runs. 'library' labels the value a view shows for a field the
#: library supplies (`library_supplies`), evaluated when it is read; no writer stores it.
ORIGINS = frozenset({'file', 'library', 'picked', 'user', 'generator', 'derived',
                     'replicate'})
#: The one field whose origin keeps strings of its own.
COUNT_RATE_FIELD = 'mean_count_rate_cps'
#: The mean count rate's origins, the method riding in the string and its family before
#: the colon: the plain mean of a linked count-rate trace ('trace:mean') or its 3-sigma-
#: clipped mean ('trace:sigma_clipped'), the instrument file's own scalar ('vendor'), a
#: synthetic draw's own rate ('generator'), a replicate average's mean of its runs' rates
#: when every run had one ('replicate:mean'), or typed by hand ('user').
COUNT_RATE_ORIGINS = frozenset({'trace:mean', 'trace:sigma_clipped', 'vendor', 'generator',
                                'replicate:mean', 'user'})
#: Each of those origins -> the words a screen names it by. The key is what is stored.
COUNT_RATE_SOURCE_WORDS: Mapping[str, str] = MappingProxyType({
    'trace:mean': 'linked trace, mean',
    'trace:sigma_clipped': 'linked trace, outlier-clipped mean',
    'vendor': 'the instrument file',
    'generator': 'the Synthetic Generator',
    'replicate:mean': 'mean of the averaged runs',
    'user': 'typed by you',
})


@dataclass(frozen=True)
class Tag:
    """Where one stored value came from.

    `origin` is from `ORIGINS`, or for the mean count rate from `COUNT_RATE_ORIGINS`.
    `condition` is the condition a program-set value was computed for, None for a value the
    user typed: a sample field's is `sample_condition`, a run field's `run_condition`. A
    field the user cleared keeps `Tag('user')` with the value None, so a blank the user made
    is told apart from one nobody filled.

    Stored in a session as ``[origin, condition as a list, or null]``."""
    origin: str
    condition: Optional[Tuple[Any, ...]] = None

    def to_json(self) -> List[Any]:
        return [self.origin, None if self.condition is None else list(self.condition)]

    @classmethod
    def from_json(cls, item: Any) -> 'Tag':
        """The inverse of `to_json`; anything else is not a tag this build wrote, and is
        refused rather than misread."""
        if not (isinstance(item, list) and len(item) == 2 and isinstance(item[0], str)
                and (item[1] is None or isinstance(item[1], list))):
            raise ValueError(f'Not a provenance tag this build can read: {item!r}')
        return cls(item[0], None if item[1] is None else tuple(item[1]))


def check_tag(field_name: str, tag: Any) -> None:
    """Raise ValueError unless `tag` is a `Tag` whose origin the vocabulary of `field_name`
    holds (`COUNT_RATE_ORIGINS` for the mean count rate, `ORIGINS` for every other field)
    and whose condition is a tuple or None. The one test of a tag, for every writer and for
    a session's load."""
    allowed = COUNT_RATE_ORIGINS if field_name == COUNT_RATE_FIELD else ORIGINS
    if not isinstance(tag, Tag):
        raise ValueError(f'{field_name}: a value is written with a Tag, got {tag!r}.')
    if tag.origin not in allowed:
        raise ValueError(f'{field_name}: {tag.origin!r} is not an origin this field takes '
                         f'(one of {sorted(allowed)}).')
    if tag.condition is not None and not isinstance(tag.condition, tuple):
        raise ValueError(f'{field_name}: a tag condition is a tuple or None, '
                         f'got {tag.condition!r}.')


def sample_condition(solvent_name: Optional[str],
                     temperature_K: Optional[float]) -> Tuple[str, Optional[float]]:
    """The condition a sample-owned value is computed for: the solvent as identity compares
    it (`casefold_identity_name`) and the temperature's identity bucket
    (`round_temperature_for_identity`), None for a missing temperature."""
    return (casefold_identity_name(solvent_name or ''),
            None if temperature_K is None else round_temperature_for_identity(temperature_K))


def run_condition(solvent_name: Optional[str], temperature_K: Optional[float],
                  wavelength_nm: Optional[float]) -> Tuple[str, Optional[float],
                                                          Optional[float]]:
    """The condition a run-owned value is computed for: `sample_condition` and the
    wavelength the run is composed with (its sample's), as written. The temperature is the
    run's own composed one (its actual temperature, else its sample's nominal one), since a
    run-owned value such as the solvent index depends on the temperature the run was
    measured at."""
    return sample_condition(solvent_name, temperature_K) + (
        None if wavelength_nm is None else float(wavelength_nm),)


def condition_matches(tag_condition: Optional[Sequence[Any]],
                      current_condition: Optional[Sequence[Any]]) -> bool:
    """Whether a value stated or computed at `tag_condition` still holds at
    `current_condition`, both in the form `sample_condition` or `run_condition` builds:
    the solvent, the temperature, and for a run the wavelength.

    A part is compared only where the tag states it: the solvent by its identity name
    (`casefold_identity_name`), the temperature by its identity bucket
    (`round_temperature_for_identity`), the wavelength by its own
    (`round_wavelength_for_identity`). A part the tag leaves
    empty (no solvent named, or None) matches any current one, so a file that named no
    solvent stated its values for whichever solvent the sample has; a tag with no
    condition at all, a typed value's, matches any. A part the tag states and the current
    condition does not hold is no match. The one comparison, for the offers a sample lists
    (`core.workspace.Workspace.sample_offers`)."""
    if tag_condition is None:
        return True
    stated = list(tag_condition)
    current = list(current_condition or ())
    current += [None] * (len(stated) - len(current))
    if len(stated) > 0 and stated[0]:
        if casefold_identity_name(stated[0]) != casefold_identity_name(current[0] or ''):
            return False
    if len(stated) > 1 and stated[1] is not None:
        if (current[1] is None or round_temperature_for_identity(stated[1])
                != round_temperature_for_identity(current[1])):
            return False
    if len(stated) > 2 and stated[2] is not None:
        if (current[2] is None or round_wavelength_for_identity(stated[2])
                != round_wavelength_for_identity(current[2])):
            return False
    return True


# ===========================================================================
# The solvent library: who supplies, and its one evaluator
# ===========================================================================

#: The fields the solvent library supplies for a solvent it carries (`library_supplies`).
LIBRARY_FIELDS = ('viscosity_Pa_s', 'solvent_refractive_index')


def library_tier(solvent_name: Any) -> Optional[str]:
    """The library list `solvent_name` is on, 'primary' (measured properties) or 'estimate'
    (estimated properties), matched as the library matches a name; None for no name or one
    the library does not carry. The list labels how good the data is; both lists supply
    their values alike (`library_supplies`)."""
    if not isinstance(solvent_name, str) or not solvent_name.strip():
        return None
    return solvents_lib.solvent_tier(solvent_name)


def library_supplies(solvent_name: Any) -> bool:
    """Whether the solvent library supplies the viscosity and the solvent refractive index
    of a sample whose solvent is `solvent_name`: True when the library carries the name, in
    either of its lists (`physics.solvents.solvent_tier`, the measured and the estimated
    properties alike), matched as the library matches a name (stripped and casefolded),
    whether it was picked from the list, read from a file or typed. False for no name, or
    one the library does not carry, whose two values the user supplies.

    The one test of who supplies those two fields, read by the composition
    (`core.workspace.composed_viscosity`, `core.workspace.composed_solvent_index`), the views
    and the Data tab. A stored value of a field the library supplies is kept, unused, so
    naming the solvent as one the library does not carry composes it again; writing one is
    not refused, the composition simply does not read it."""
    return library_tier(solvent_name) is not None


@dataclass(frozen=True)
class LibraryValue:
    """What the solvent library says for one field at one condition.

    `value` is the library's own value, unrounded, and `sigma` its per-condition display
    uncertainty, absolute (the band the Solvent Explorer draws there, and outside the
    validated range the band at its nearest edge); both None, with `reason` saying why,
    where the library supplies none. `extrapolation` is the note naming the validated
    range where the condition lies outside it and the value is the library's form
    extrapolated, for example "outside the library's 15–60 °C range for water;
    extrapolated", and None inside the range. `sigma` is for display only and is never
    propagated into an analysis uncertainty (invariant 8): a caller that shows the value
    rounds it at the place `sigma` supports (`core.formatting.round_to_uncertainty`), while
    a composed measurement uses `value` as it is."""
    value: Optional[float]
    sigma: Optional[float]
    reason: Optional[str]
    extrapolation: Optional[str] = None


def library_value(field: str, solvent_name: Optional[str],
                  temperature_K: Optional[float],
                  wavelength_nm: Optional[float] = None) -> LibraryValue:
    """The solvent library's value for `field` at one condition (`LibraryValue`).

    Every solvent the library carries, either list (`library_supplies`). The library
    always evaluates its record's form (`physics.solvents.viscosity_form`,
    `physics.solvents.refractive_index_form`), unrounded: inside the record's validated
    range the validated value, outside it the form extrapolated, with the note naming the
    range (`LibraryValue.extrapolation`) and the uncertainty at the range's nearest edge.
    The viscosity needs a temperature, the refractive index a temperature and a
    wavelength. Reasons for no value: 'no solvent', 'not in the library' (a name the
    library does not carry), 'need a temperature' (viscosity), 'need both temperature and
    wavelength' (refractive index), 'no value' (the form gives no number there: a
    viscosity at or below its form's divergence temperature, a wavelength at or below
    zero, a non-finite input). Raises KeyError for a field the library does not supply.
    """
    if field not in LIBRARY_FIELDS:
        raise KeyError(f'The solvent library supplies no {field!r}.')
    if solvent_name is None or not solvent_name.strip():
        return LibraryValue(None, None, 'no solvent')
    if not library_supplies(solvent_name):
        return LibraryValue(None, None, 'not in the library')
    if temperature_K is None:
        return LibraryValue(None, None, 'need a temperature' if field == 'viscosity_Pa_s'
                            else 'need both temperature and wavelength')
    temperature_C = float(temperature_K) - KELVIN_AT_ZERO_CELSIUS
    if field == 'viscosity_Pa_s':
        form = solvents_lib.viscosity_form(solvent_name, temperature_C)
    elif wavelength_nm is None:
        return LibraryValue(None, None, 'need both temperature and wavelength')
    else:
        form = solvents_lib.refractive_index_form(solvent_name, float(wavelength_nm),
                                                  temperature_C)
    if form.value is None:
        return LibraryValue(None, None, 'no value')
    return LibraryValue(form.value, form.sigma, None, form.extrapolation)


# ===========================================================================
# Read-only views: what a surface shows of a stored value
# ===========================================================================

@dataclass(frozen=True)
class Offer:
    """A sample-owned value one run's file stated, listed for the user to adopt: the run it
    came from, the field, the value, and the condition the file stated it at (None where
    the file stated none)."""
    item_id: str
    field: str
    value: Any
    condition: Optional[Tuple[Any, ...]] = None


@dataclass(frozen=True)
class FieldView:
    """One field as a surface shows it: the committed value and its tag, the working value
    and its tag, whether an edit is pending (the values differ; a tag alone never makes
    one), and the offers listed for it.

    For a field the solvent library supplies in a tier (`library_supplies`), that tier's
    value is the library's, evaluated as the measurement composes it, tagged
    ``Tag('library', condition)`` with the condition it was evaluated at, and None where
    the library has no number to give; `stored` is then the field's own stored view, kept
    unused, which composes again once the solvent is one the library does not carry.
    `stored` is None where neither tier is the library's, the view itself being the stored
    field."""
    value: Any
    working: Any
    tag: Optional[Tag]
    working_tag: Optional[Tag]
    pending: bool
    offers: Tuple[Offer, ...] = ()
    stored: Optional['FieldView'] = None


@dataclass(frozen=True)
class SampleView:
    """A sample's stored fields (`SAMPLE_FIELDS`), each a `FieldView`, and its display name."""
    sample_id: str
    fields: Mapping[str, FieldView]
    display_name: str


@dataclass(frozen=True)
class RunView:
    """A run's stored fields (its kind's `RUN_FIELDS`), each a `FieldView`, the
    count-rate values the controller offers for it, and a read-only copy of its records
    (`RECORD_KEYS`): what its instrument file stated and what an average or a derivation
    noted, for a surface to show beside the fields."""
    item_id: str
    kind: str
    sample_id: Optional[str]
    fields: Mapping[str, FieldView]
    count_rate_offers: Tuple[Any, ...] = field(default_factory=tuple)
    records: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class LibrarySupply:
    """What the solvent library supplies one run, at its sample's working solvent: the
    status a surface showing the run reads beside its fields.

    `solvent` is the sample's working solvent name as stored; `supplies` whether the library
    carries it (`library_supplies`); `library_tier` its list, 'primary' (measured
    properties) or 'estimate' (estimated properties), None where it carries none. `values`
    holds, for each field the library supplies (`LIBRARY_FIELDS`), the library's evaluation
    at the run's working condition (`LibraryValue`: its value, display uncertainty, the
    note where it extrapolates and the reason where it has no value), the viscosity at the
    run's own temperature, the index at that
    temperature and the sample's wavelength; for a solvent the library does not carry, each
    is None with the reason. `fields` holds each such field as the run composes it in both
    tiers (`FieldView`): the library's value where it supplies the tier's solvent, else the
    stored one."""
    solvent: Optional[str]
    supplies: bool
    library_tier: Optional[str]
    values: Mapping[str, LibraryValue]
    fields: Mapping[str, FieldView]
