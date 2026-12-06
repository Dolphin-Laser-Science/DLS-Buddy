"""
core/workspace.py
=================

The workspace data model: the framework-agnostic state that the controller
manages and the GUI displays. Contains NO GUI code and NO matplotlib; it is plain
Python so it can be unit-tested headless and serialized to a session file.

A loaded data file becomes a `LoadedMeasurement`, a run: the raw arrays plus the
run's own parameters, an editable (working) set and the set last used for analysis
(committed), each value with its provenance tag. Every run belongs to one `Sample`,
the entity that stores the sample's identity (polymer, solvent, nominal temperature,
wavelength) and the properties of its solute and solvent once, in the same two tiers;
who owns which field is `core.sample`'s. The engine's measurement object is composed from a
run and its sample (`LoadedMeasurement.build`). Concentration and angle are axes
WITHIN a sample, not identity. Each sample carries labeled DLS / SLS /
solvent-reference slots and a `SampleResult` holding Mw, Rg, A2, Rh -- which may be
computed by the engine OR entered by hand (e.g. a PVP molecular weight characterized
in water, to avoid the co-solvent adsorption bias of a reline measurement).

Grouping is the user's: a run joins a sample when it is attached to it, moves only
when moved (`Workspace.move_runs`), and two samples become one only when merged
(`Workspace.plan_merge`, `Workspace.merge_samples`). Sample ids are opaque, minted
from the workspace counter.

Serialization is self-contained (the numerical data is embedded) and also records
the original source path, so a session can either stand alone or offer
reload-from-source. JSON is used rather than pickle: inspectable, portable, and
not a security or version-fragility risk.

Change history
--------------
2026-06-13  workspace.py v1: LoadedMeasurement, SampleResult, Sample, Workspace;
            hybrid grouping; JSON session serialize/deserialize.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields, asdict, replace, MISSING
from types import MappingProxyType
from typing import (AbstractSet, Any, Dict, Iterable, List, Mapping, NoReturn, Optional,
                    Sequence, Tuple, Union)

import numpy as np

from core.data_models import (
    RATE_LINE_NAMES, DLSMeasurement, IntensityTrace, SLSMeasurement,
    casefold_identity_name, finite_positive, require_positive, require_rate_line,
    round_temperature_for_identity, round_wavelength_for_identity, usable_rate)
from core.naming import (_item_sequence, bare_measurement_name, is_replicate_average,
                         measurement_display_name, name_discriminators,
                         sample_display_name)
from core.note_registry import REGISTRY
from core.notes import Note, has_note, render
from core.sample import (
    IDENTITY_FIELDS, LIBRARY_FIELDS, RECORD_KEYS, RUN_FIELDS, SAMPLE_FIELDS, SAMPLE_OFFERS_KEY,
    SAMPLE_PROPERTY_FIELDS, FieldView, LibrarySupply, LibraryValue, Offer, RunView,
    SampleView, Tag, check_tag, condition_matches, library_supplies, library_tier,
    library_value, run_condition, sample_condition)


def _known_only(cls, d: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep only keys that are fields of dataclass `cls`. Makes a `from_dict` forward-
    compatible: a session written by a NEWER build (with an extra field) loads in
    an older one — the unknown key is ignored rather than raising `TypeError`. Mirrors
    `SettingsState.from_dict` / `Workspace.from_dict`."""
    known = {f.name for f in fields(cls)}
    return {k: v for k, v in (d or {}).items() if k in known}


# ---------------------------------------------------------------------------
# A note in the session file: `[code, about, values]`
# ---------------------------------------------------------------------------

def _json_value(value: Any) -> Any:
    """A note value as JSON: a tuple becomes a list, recursively; a scalar is itself."""
    if isinstance(value, tuple):
        return [_json_value(v) for v in value]
    return value


def note_to_json(note: Note) -> List[Any]:
    """One `core.notes.Note` as the session file stores it: `[code, about, values]`."""
    return [note.code, list(note.about),
            {k: _json_value(v) for k, v in note.values.items()}]


def notes_to_json(notes) -> List[List[Any]]:
    return [note_to_json(n) for n in notes]


def legacy_note(text: str, about: Tuple[str, ...] = ()) -> Note:
    """A sentence from a session older than the codes, kept as the registry's `legacy`
    note so it is shown rather than dropped."""
    return Note('legacy', about, {'text': str(text)})


def note_from_json(item: Any) -> Note:
    """The inverse of `note_to_json`. A list comes back as the Note it was (a value that
    was a tuple comes back a tuple, `core.notes.NoteValues` restores it); a plain string
    comes back as a `legacy` note. Anything else is not a
    note this build wrote, and is refused rather than misread: a shape this build does
    not write, a code its registry does not hold, or values its clause cannot be read
    from. A session saved by a build whose notes registry differs is therefore refused
    whole, never half-read: starting a new session is the lighter cost."""
    if isinstance(item, str):
        return legacy_note(item)
    if (isinstance(item, list) and len(item) == 3 and isinstance(item[0], str)
            and isinstance(item[1], list) and isinstance(item[2], dict)):
        note = Note(item[0], tuple(item[1]), item[2])
        if note.code not in REGISTRY:
            raise ValueError(
                f'This session holds a note this build does not know ({note.code!r}): it '
                f'was saved by a build whose notes differ. Start a new session here.')
        try:
            render(note, surface='export')
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                f'This session holds a {note.code!r} note this build cannot read (its '
                f'values lack {exc}): it was saved by a build whose notes differ. Start a '
                f'new session here.') from None
        return note
    raise ValueError(f'Not a note this build can read: {item!r}')


def notes_from_json(items) -> Tuple[Note, ...]:
    """Every stored note, in order; a blank string is no note."""
    return tuple(note_from_json(i) for i in (items or ())
                 if not (isinstance(i, str) and not i.strip()))


# ===========================================================================
# Loaded measurement: raw data + editable parameters (working / committed)
# ===========================================================================

# The physical parameters a user confirms or edits for a measurement. Kept as a
# plain dict so change-tracking is a dict comparison and serialization is trivial.
DLS_PARAM_KEYS = (
    'label',
    'polymer_name', 'solvent_name', 'concentration_g_per_mL', 'temperature_K',
    'angle_deg', 'wavelength_nm', 'solvent_refractive_index', 'viscosity_Pa_s',
    # Mean photon count rate for this run, in cps. PER-MEASUREMENT (each angle has
    # its own count rate), so it is a run field (`core.sample.RUN_FIELDS`). The program
    # may OFFER a value -- from a linked count-rate trace or from the instrument file's
    # own scalar -- but it reaches an analysis only through the user's explicit commit,
    # and a hand-entered value is never overwritten (invariant 3; the run's tag for it
    # records which). It reaches the engine on the measurement object --
    # `LoadedMeasurement.build` composes the COMMITTED value by name -- and nowhere
    # else.
    'mean_count_rate_cps',
    # Optional, hand-entered (like dn/dc on the SLS side): consumed only by the
    # out-of-Rayleigh (RDG) distribution reweighting; blank for pure DLS runs.
    'solute_refractive_index',
    'mw_fraction', 'analyzer_geometry', 'chain_type',
)
SLS_PARAM_KEYS = (
    'label',
    'polymer_name', 'solvent_name', 'concentration_g_per_mL', 'temperature_K',
    'wavelength_nm', 'solvent_refractive_index', 'dn_dc_mL_per_g',
    # Optional, hand-entered (like dn/dc): consumed only by the full-Mie form-factor P(q)
    # fit (model='mie'), which forms m = n_solute/n_solvent; blank for every other SLS fit.
    # For the core-shell fit, solute_refractive_index is the CORE index and
    # shell_refractive_index the SHELL index (m1/m2); both blank for every non-core-shell fit.
    'solute_refractive_index', 'shell_refractive_index',
    'mw_fraction', 'chain_type',
    # Which c = 0 solvent blank this series is referenced against: the item_id of a
    # blank in the SAME sample, or None for the automatic pairing (the blank from
    # this series' own source file, else the sample's reference slot -- see
    # Workspace.solvent_reference_for). PER-SERIES: an acquisition defines the pair,
    # so a format that ships one blank per file, or a blank as a separate file, needs
    # a per-series link; it is an item_id, never a filename, so a rename cannot
    # break it. Stored on the CONSUMER because one blank serves many series.
    'solvent_blank_item_id',
    # OPTIONAL, hand-entered (like dn/dc -- never proposed, defaulted or estimated,
    # invariant 3): the solvent's intensity AT 90 degrees, in the loaded intensity
    # column's own units before dark-count subtraction -- the SLS calibration panel's
    # dark-count convention, which it is compared against, NOT the Data tab's
    # unit-converted `intensity` quantity. Consulted ONLY where
    # `solvent_reference_for` returns no blank; a measured blank always wins. Empty and
    # zero both mean no solvent subtraction. A run using it is flagged on every output
    # (sls.RayleighRatioResult.blank_measured).
    'solvent_blank_intensity_90deg',
)

# The identity NAME fields: they group measurements into samples and name them, and no
# fit reads them as a number, so the freshness signatures leave them out
# (`Controller.committed_signature`) and a rename moves no stamp. A fit that compares its
# runs' identity carries whether they differ as a term of its own
# (`Controller.identity_mixed`). Unlike a run's records (`core.sample.RECORD_KEYS`), these
# are knobs: an edit is pending until Update.
IDENTITY_NAME_KEYS = frozenset({'polymer_name', 'solvent_name'})
# HOW a series' solvent blank was chosen ('user' / 'auto:sources' / 'auto:same-file' /
# 'auto:sample' / 'auto:average') is deliberately NOT a stored sidecar: it is a pure
# function of the committed `solvent_blank_item_id`, the source paths and the replicate
# averages' recorded sources, recomputed by Workspace.solvent_reference_for whenever it is
# needed, so no fit path has to write into a measurement's params from the worker thread.

# The vendor RECORD fields a parser preview carries under the same names, which the
# loader copies into a run's records (`core.sample.RECORD_KEYS`). A roster, so a loader
# copies the family rather than a hand-listed pair.
PREVIEW_RECORD_KEYS = ('vendor_mean_count_rate_cps', 'vendor_duration_s')

# Each solvent run field the instrument file can state -> the run record keeping the value
# the file recorded (`core.sample.RECORD_KEYS`). A file's viscosity is a sample offer
# (`core.sample.SAMPLE_OFFERS_KEY`), never a record.
VENDOR_SOLVENT_RECORD_KEYS = {
    'solvent_refractive_index': 'vendor_solvent_refractive_index',
}


def seed_vendor_records(params: Dict[str, Any], preview: Any) -> Dict[str, Any]:
    """Copy a parser preview's vendor RECORD fields (`PREVIEW_RECORD_KEYS`) into a params
    dict, which `Controller.add_loaded` routes into the run's records.

    The instrument file's own mean count rate and run length are records of what the
    file said, kept verbatim and never composed into the engine's object: the mean count
    rate reaches an analysis only through the user's commit of the run's own field. A
    field the preview does not carry is left absent rather than written as None, so "the
    file did not say" and "the file said nothing useful" stay distinguishable.

    Mutates and returns `params`.
    """
    for key in PREVIEW_RECORD_KEYS:
        value = getattr(preview, key, None)
        if value is not None:
            params[key] = value
    return params


#: The tiers a run and its sample are composed from: the committed tiers every analysis
#: reads, or the working tiers that hold the edits pending until Update.
COMPOSED_TIERS = ('committed', 'working')


def _run_tier(run: 'LoadedMeasurement', tier: str) -> Tuple[Mapping[str, Any],
                                                          Mapping[str, Tag]]:
    """A run's values and tags in `tier` (`COMPOSED_TIERS`); ValueError for another."""
    if tier == 'committed':
        return run.committed_params, run.committed_tags
    if tier == 'working':
        return run.working_params, run.working_tags
    raise ValueError(f'A run is composed from one of {COMPOSED_TIERS}, not {tier!r}.')


def _sample_tier(sample: Optional['Sample'], tier: str) -> Tuple[Mapping[str, Any],
                                                                Mapping[str, Tag]]:
    """A sample's values and tags in `tier` (`COMPOSED_TIERS`), empty for no sample;
    ValueError for another tier."""
    if tier not in COMPOSED_TIERS:
        raise ValueError(f'A sample is composed from one of {COMPOSED_TIERS}, not {tier!r}.')
    if sample is None:
        return {}, {}
    if tier == 'committed':
        return sample.committed, sample.committed_tags
    return sample.working, sample.working_tags


def library_supplied_value(field: str, sample: Optional['Sample'],
                           temperature_K: Optional[float], *,
                           tier: str = 'committed') -> Optional[LibraryValue]:
    """The solvent library's value of `field` (`core.sample.LIBRARY_FIELDS`) for a run of
    `sample` at `temperature_K`, from the sample's `tier` (`COMPOSED_TIERS`): its value,
    unrounded, at the tier's solvent, that temperature and the tier's wavelength
    (`core.sample.library_value`), where the library supplies the tier's solvent
    (`core.sample.library_supplies`): outside the record's validated range its form
    extrapolated, with the note naming the range, and a value of None, with its reason,
    only where a temperature or wavelength is missing or the form gives no number. None
    where the library does not supply the solvent, a name it does not carry or none: the
    stored value then composes. The one evaluation behind the composition and the views."""
    values = _sample_tier(sample, tier)[0]
    solvent = values.get('solvent_name')
    if not library_supplies(solvent):
        return None
    return library_value(field, solvent, temperature_K, values.get('wavelength_nm'))


def composed_viscosity(sample: Optional['Sample'], temperature_K: Optional[float], *,
                       tier: str = 'committed') -> Optional[float]:
    """The solvent viscosity a run of `sample` at `temperature_K` composes, from the
    sample's `tier` (`COMPOSED_TIERS`).

    The solvent decides who supplies it. For a solvent the library carries
    (`core.sample.library_supplies`), the library's own unrounded value at that temperature
    (`library_supplied_value`), extrapolated with its note outside the record's validated
    range, whatever the sample stores; so it follows every edit of the temperature or the
    solvent, and is None only where the library has no number to give. For any other
    solvent, the sample's stored value as stored (typed, or adopted from a file), never
    judged against the condition, and None where the sample stores none. The one rule, for a
    run's composed fields (`composed_fields`) and for a pooled line's single
    temperature-and-viscosity pair (`pooled_line_runs`)."""
    supplied = library_supplied_value('viscosity_Pa_s', sample, temperature_K, tier=tier)
    if supplied is not None:
        return supplied.value
    return _sample_tier(sample, tier)[0].get('viscosity_Pa_s')


def _composed_temperature_K(run: 'LoadedMeasurement', sample: Optional['Sample'], *,
                            tier: str = 'committed') -> Optional[float]:
    """The temperature a run of `sample` composes from `tier`: the run's own actual
    temperature, else the sample's nominal one."""
    temperature_K = _run_tier(run, tier)[0].get('temperature_K')
    if temperature_K is None:
        return _sample_tier(sample, tier)[0].get('temperature_K')
    return temperature_K


def composed_solvent_index(run: 'LoadedMeasurement', sample: Optional['Sample'], *,
                           tier: str = 'committed') -> Optional[float]:
    """The solvent refractive index `run`, a run of `sample`, composes from `tier`
    (`COMPOSED_TIERS`).

    The solvent decides who supplies it. For a solvent the library carries
    (`core.sample.library_supplies`), the library's own unrounded value at the run's
    composed temperature (its actual one, else the sample's nominal) and the sample's
    wavelength (`library_supplied_value`), extrapolated with its note outside the record's
    validated range, whatever the run stores, so it follows every edit. For any other
    solvent, the run's stored index as stored (typed, or the file's), never judged against
    the condition. The one rule, for a run's composed fields (`composed_fields`), which
    every reader that forms a q or a contrast from the index reads."""
    supplied = library_supplied_value(
        'solvent_refractive_index', sample, _composed_temperature_K(run, sample, tier=tier),
        tier=tier)
    if supplied is not None:
        return supplied.value
    return _run_tier(run, tier)[0].get('solvent_refractive_index')


def composed_fields(run: 'LoadedMeasurement', sample: Optional['Sample'], *,
                    tier: str = 'committed') -> Dict[str, Any]:
    """Every field of the engine's measurement object for `run`, a run of `sample`, that is
    read from the stored tiers rather than the run's raw arrays, composed from `tier`
    (`COMPOSED_TIERS`): the one composition, which `LoadedMeasurement.build` constructs the
    object from and every reader that must not build it reads.

    From the sample: its polymer and solvent names, its wavelength and the optical values of
    its solute and solvent the kind takes (a DLS run its solute index, an SLS series its
    dn/dc and solute and shell indices). The temperature is the run's actual one, else the sample's nominal
    one. A DLS run's viscosity is `composed_viscosity`'s at that temperature, and every
    run's solvent index `composed_solvent_index`'s. A DLS run's mean count rate is its own
    when it is a usable rate (`core.data_models.usable_rate`) and None otherwise, nothing
    committed and a legacy 0.0 included: the classical limit the fit discloses, never a
    value the data model would refuse. Every other field is the run's own. A field nobody
    stored is None, so a run the data model would refuse still composes, and a reader can
    name what it lacks. With no sample (None) the run's own fields compose alone.

    `tier='working'` composes the edits pending until Update, for a surface that shows them;
    every analysis composes the committed tier. Raises ValueError for an unknown kind or
    tier."""
    params = _run_tier(run, tier)[0]
    entity = _sample_tier(sample, tier)[0]
    temperature_K = _composed_temperature_K(run, sample, tier=tier)
    solvent_refractive_index = composed_solvent_index(run, sample, tier=tier)
    if run.kind == 'dls':
        return {
            'polymer_name': entity.get('polymer_name'),
            'solvent_name': entity.get('solvent_name'),
            'concentration_g_per_mL': params.get('concentration_g_per_mL'),
            'temperature_K': temperature_K,
            'angle_deg': params.get('angle_deg'),
            'wavelength_nm': entity.get('wavelength_nm'),
            'solvent_refractive_index': solvent_refractive_index,
            'viscosity_Pa_s': composed_viscosity(sample, temperature_K, tier=tier),
            'solute_refractive_index': entity.get('solute_refractive_index'),
            'mw_fraction': params.get('mw_fraction'),
            'analyzer_geometry': params.get('analyzer_geometry'),
            'mean_count_rate_cps': usable_rate(params.get('mean_count_rate_cps')),
        }
    if run.kind == 'sls':
        return {
            'polymer_name': entity.get('polymer_name'),
            'solvent_name': entity.get('solvent_name'),
            'concentration_g_per_mL': params.get('concentration_g_per_mL'),
            'temperature_K': temperature_K,
            'wavelength_nm': entity.get('wavelength_nm'),
            'solvent_refractive_index': solvent_refractive_index,
            'dn_dc_mL_per_g': entity.get('dn_dc_mL_per_g'),
            'solute_refractive_index': entity.get('solute_refractive_index'),
            'shell_refractive_index': entity.get('shell_refractive_index'),
            'mw_fraction': params.get('mw_fraction'),
            'analyzer_geometry': params.get('analyzer_geometry'),
        }
    raise ValueError(f"Unknown run kind {run.kind!r}.")


@dataclass(frozen=True)
class StokesEinsteinInputs:
    """One run's two Stokes-Einstein inputs, its temperature and its viscosity, as
    `composed_fields` composes them, for a pooled line whose engine reads only those two
    (`analysis.dls.pooled_stokes_einstein_inputs`). Read without building the run, so the
    temperature is None where the run composes none, and the line names that precondition
    rather than one that holds."""
    temperature_K: Optional[float]
    viscosity_Pa_s: Optional[float]


def stokes_einstein_inputs(run: 'LoadedMeasurement',
                           sample: Optional['Sample']) -> StokesEinsteinInputs:
    """Run `run`'s Stokes-Einstein inputs as composed with `sample`, its sample
    (`composed_fields`); a series, which composes no viscosity, carries None."""
    fields = composed_fields(run, sample)
    return StokesEinsteinInputs(fields['temperature_K'], fields.get('viscosity_Pa_s'))


def _usable_temperature(temperature_K: Optional[float]) -> bool:
    """A temperature the data model accepts on a measurement (`require_positive`)."""
    try:
        require_positive(temperature_K, 'temperature_K')
    except (TypeError, ValueError):
        return False
    return True


def pooled_line_runs(sample: 'Sample', measurements: Iterable[Any],
                     entered: Optional[Iterable[bool]] = None) -> List[Any]:
    """The runs a pooled line of `sample` hands its Stokes-Einstein inputs, in the order
    given, each with one viscosity: `composed_viscosity` at the temperature of the first run
    whose rate enters the line and that has a usable temperature. Where no entered run has
    one, the line reports no radius, and the viscosity is read at the first usable
    temperature among all the runs, or at none where no run has one (the library's
    viscosity then composes as None, a stored one as stored). `measurements` are runs as
    `LoadedMeasurement.build` composes them, whose temperatures are all usable, or
    `StokesEinsteinInputs`, read without a build, whose temperature may be None.

    `entered` holds one flag per run, in the same order: whether the line's fit keeps that
    run's rate. A caller that hands the line a run its fit then drops passes False for that
    run, so the dropped run never sets the temperature the viscosity is read at; None says
    every run enters, as for a caller that hands only the runs it keeps.

    The engine hands `analysis.dls.pooled_stokes_einstein_inputs` the runs whose rate it
    keeps, and that takes the temperature and the viscosity together from the first of them
    carrying both; so kT and the viscosity are read at one temperature, the one this
    function reads the viscosity at. Every run keeps its own temperature, so whether the
    line's runs differ in temperature is the engine's record, made by the engine's bucket
    rule; no two runs differ in viscosity, so the line names none without one while another
    has one. Empty for no run. ValueError when `entered` does not hold one flag per run."""
    runs = list(measurements)
    if not runs:
        return []
    flags = [True] * len(runs) if entered is None else [bool(e) for e in entered]
    if len(flags) != len(runs):
        raise ValueError(f'{len(flags)} entered flags for {len(runs)} runs; one per run.')
    usable = [m.temperature_K for m in runs if _usable_temperature(m.temperature_K)]
    temperature_K = next((m.temperature_K for m, e in zip(runs, flags, strict=True)
                          if e and _usable_temperature(m.temperature_K)),
                         usable[0] if usable else None)
    viscosity = composed_viscosity(sample, temperature_K)
    return [replace(m, viscosity_Pa_s=viscosity) for m in runs]


@dataclass
class LoadedMeasurement:
    """One run: the raw arrays, the run's own parameters in a working and a committed set,
    a provenance tag per parameter, and the records of what happened to it.

    `working_params` is what the user is currently editing; `committed_params` is what the
    last analysis actually used. Both hold the kind's run fields only
    (`core.sample.RUN_FIELDS`): the sample's identity and properties are stored once, on
    the `Sample` this run's `sample_id` names, and reach the engine through `build`. A run
    is "dirty" when its two sets differ; the tags ride beside the values and never make a
    run dirty on their own.
    """
    item_id: str
    kind: str                          # 'dls' or 'sls'
    # The raw arrays (lists, for serialization) and the one scalar instrument fact beside
    # them, the run duration `duration_s` (seconds) when the file states it.
    raw: Dict[str, Any]
    working_params: Dict[str, Any]
    committed_params: Dict[str, Any]
    source_path: Optional[str] = None
    # ---- provenance for DERIVED measurements (not loaded from a file) ----
    # A measurement the program synthesized from others (e.g. the channel-by-channel
    # mean of a replicate set) records what it came from. `derived_kind` tags HOW it
    # was made ('replicate_average'); `derived_from` lists the source item_ids.
    # Both None for an ordinary loaded measurement.
    derived_from: Optional[List[str]] = None
    derived_kind: Optional[str] = None
    # The sample this run belongs to. Every run in a workspace has one
    # (`Workspace.attach_run`); a run not yet attached has None.
    sample_id: Optional[str] = None
    # Where each parameter's value came from (`core.sample.Tag`), one map per tier.
    working_tags: Dict[str, Tag] = field(default_factory=dict)
    committed_tags: Dict[str, Tag] = field(default_factory=dict)
    # What happened to the run, never edited and never composed (`core.sample.RECORD_KEYS`).
    records: Dict[str, Any] = field(default_factory=dict)
    # The ` #n` that tells this run's name apart from another of its sample's
    # (`Workspace.refresh_name_discriminators`): its id's sequence, or the id itself where
    # it has none. Transient: no `to_dict` writes it, and equality and repr ignore it.
    name_discriminator: Optional[Union[int, str]] = field(
        default=None, compare=False, repr=False)

    # ---- change tracking ----
    def is_dirty(self) -> bool:
        """True if any working parameter differs from its committed value; a tag that
        alone differs is no pending edit."""
        return bool(self.dirty_keys())

    def dirty_keys(self) -> List[str]:
        """The parameter names whose working value differs from committed."""
        keys = set(self.working_params) | set(self.committed_params)
        return sorted(k for k in keys
                      if self.working_params.get(k) != self.committed_params.get(k))

    def commit(self) -> None:
        """Adopt the working parameters and their tags as committed."""
        self.committed_params = dict(self.working_params)
        self.committed_tags = dict(self.working_tags)

    def revert(self) -> None:
        """Discard edits: restore the working parameters and their tags from committed."""
        self.working_params = dict(self.committed_params)
        self.working_tags = dict(self.committed_tags)

    # ---- build engine objects from the committed run and its sample ----
    def build(self, sample: 'Sample') -> Any:
        """Compose the DLS/SLS measurement object from this run and its sample.

        Reads the COMMITTED tiers only: analysis runs on what has been confirmed, never on
        un-applied edits. Every field read from the stored tiers is `composed_fields`'s, the
        one composition: the sample's names, its wavelength and the optical values of its
        solute and solvent, the temperature (the run's actual one, else the sample's nominal
        one), the viscosity and the solvent index (for a solvent the library carries, its
        values evaluated afresh at that temperature, extrapolated outside the validated
        range; for any other, the stored values) and the run's own fields. From the
        run's raw record: the arrays and the instrument
        facts kept beside them.

        Raises ValueError when `sample` is not this run's sample.

        INVARIANT-3 LINCHPIN: this reads *named* keys (never `**params`), so a stray key
        in a parameter set, a tag or a record never reaches the pure engine. Do NOT switch
        this to dict-splat construction.
        """
        if sample is None or sample.sample_id != self.sample_id:
            raise ValueError(
                f'{self.item_id} belongs to sample {self.sample_id!r}, not '
                f'{getattr(sample, "sample_id", None)!r}: a run is composed with its own '
                f'sample.')
        f = composed_fields(self, sample)
        if self.kind == 'dls':
            return DLSMeasurement(
                delay_times_s=np.asarray(self.raw['delay_times_s'], dtype=float),
                correlogram=np.asarray(self.raw['correlogram'], dtype=float),
                polymer_name=f['polymer_name'], solvent_name=f['solvent_name'],
                concentration_g_per_mL=f['concentration_g_per_mL'],
                temperature_K=f['temperature_K'], angle_deg=f['angle_deg'],
                wavelength_nm=f['wavelength_nm'],
                solvent_refractive_index=f['solvent_refractive_index'],
                viscosity_Pa_s=f['viscosity_Pa_s'],
                solute_refractive_index=f['solute_refractive_index'],
                mw_fraction=f['mw_fraction'],
                analyzer_geometry=f['analyzer_geometry'],
                # The fit's instrument inputs. The per-channel sample time is a
                # parser-written instrument fact kept in `raw` beside the lags (absent
                # when the file states none: the engine derives a stand-in and says so).
                sample_times_s=(np.asarray(self.raw['sample_times_s'], dtype=float)
                                if self.raw.get('sample_times_s') is not None else None),
                mean_count_rate_cps=f['mean_count_rate_cps'],
                # The third instrument input, a parser-written fact in `raw` like the
                # sample times: absent when the file states no run duration.
                duration_s=self.raw.get('duration_s'),
            )
        # An SLS series: `composed_fields` refused every other kind. Its per-point replicate
        # record rides in `raw` beside the arrays, as a derived point stores it; a record
        # holding neither key (a loaded file's, or one stored before the record existed)
        # builds with none. A point stored with no standard error (None) reaches the
        # engine as NaN.
        se = self.raw.get('intensity_se')
        counts = self.raw.get('replicate_counts')
        return SLSMeasurement(
            angles_deg=np.asarray(self.raw['angles_deg'], dtype=float),
            intensities=np.asarray(self.raw['intensities'], dtype=float),
            polymer_name=f['polymer_name'], solvent_name=f['solvent_name'],
            # None when no concentration was entered; the blank is 0, never None.
            concentration_g_per_mL=f['concentration_g_per_mL'],
            temperature_K=f['temperature_K'], wavelength_nm=f['wavelength_nm'],
            solvent_refractive_index=f['solvent_refractive_index'],
            dn_dc_mL_per_g=f['dn_dc_mL_per_g'],
            solute_refractive_index=f['solute_refractive_index'],
            shell_refractive_index=f['shell_refractive_index'],
            mw_fraction=f['mw_fraction'],
            analyzer_geometry=f['analyzer_geometry'],
            intensity_se=(None if se is None else
                          np.array([np.nan if v is None else float(v) for v in se],
                                   dtype=float)),
            replicate_counts=None if counts is None else np.asarray(counts, dtype=float),
        )

    # ---- serialization ----
    def to_dict(self) -> Dict[str, Any]:
        return {
            'item_id': self.item_id, 'kind': self.kind, 'raw': self.raw,
            'sample_id': self.sample_id,
            'working_params': self.working_params,
            'committed_params': self.committed_params,
            'working_tags': _tags_to_json(self.working_tags),
            'committed_tags': _tags_to_json(self.committed_tags),
            'records': self.records,
            'source_path': self.source_path,
            'derived_from': self.derived_from,
            'derived_kind': self.derived_kind,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'LoadedMeasurement':
        """A stored run. A parameter outside its kind's run fields, a tag this build cannot
        read or a record key it does not know refuses it (ValueError), never half-read."""
        kind = d['kind']
        if kind not in RUN_FIELDS:
            raise ValueError(f"Unknown run kind {kind!r}.")
        roster = RUN_FIELDS[kind]
        working, working_tags = _load_tier(d['working_params'], d.get('working_tags'),
                                           roster, d['item_id'])
        committed, committed_tags = _load_tier(d['committed_params'],
                                               d.get('committed_tags'), roster, d['item_id'])
        records = dict(d.get('records') or {})
        unknown = sorted(set(records) - RECORD_KEYS)
        if unknown:
            raise ValueError(f"{d['item_id']}: records this build does not know: {unknown}.")
        return cls(
            item_id=d['item_id'], kind=kind, raw=d['raw'],
            working_params=working, committed_params=committed,
            source_path=d.get('source_path'),
            derived_from=d.get('derived_from'),
            derived_kind=d.get('derived_kind'),
            sample_id=d.get('sample_id'),
            working_tags=working_tags, committed_tags=committed_tags,
            records=records,
        )


def _tags_to_json(tags: Mapping[str, Tag]) -> Dict[str, Any]:
    """A tier's tag map as a session stores it: {field: [origin, condition or null]}."""
    return {k: t.to_json() for k, t in tags.items()}


def _load_tier(values: Optional[Mapping[str, Any]], tags: Optional[Mapping[str, Any]],
               roster: Sequence[str], owner: str) -> Tuple[Dict[str, Any], Dict[str, Tag]]:
    """One stored tier, its values and its tags, each field checked against `roster` and
    each tag by `core.sample.check_tag`: a field this build does not store there, or a tag
    it cannot read, refuses the stored record (ValueError), so a session is never half-read
    or misread. `owner` names the run or sample in the message."""
    values = dict(values or {})
    stray = sorted(set(values) - set(roster))
    if stray:
        raise ValueError(f'{owner}: fields this build does not store here: {stray}.')
    out_tags: Dict[str, Tag] = {}
    for key, item in (tags or {}).items():
        if key not in roster:
            raise ValueError(f'{owner}: a tag for {key!r}, a field this build does not '
                             f'store here.')
        tag = Tag.from_json(item)
        check_tag(key, tag)
        out_tags[key] = tag
    return values, out_tags


@dataclass
class LoadedTrace:
    """One loaded intensity (count-rate) trace, stored in canonical units (s, cps).

    Traces live in their own workspace collection, NOT among the DLS/SLS
    measurements: a trace carries no polymer/solvent/temperature, so it takes no
    part in sample grouping. `measurement_id` optionally back-references the DLS
    item whose count-rate history this is (e.g. an ALV angle's trace beside its
    correlogram); it may be None for a standalone trace.
    """
    trace_id: str
    times_s: List[float]
    count_rates_cps: List[float]
    sample_label: Optional[str] = None
    measurement_id: Optional[str] = None
    source_path: Optional[str] = None

    def build(self) -> IntensityTrace:
        return IntensityTrace(
            times_s=np.asarray(self.times_s, dtype=float),
            count_rates_cps=np.asarray(self.count_rates_cps, dtype=float),
            sample_label=self.sample_label,
            measurement_id=self.measurement_id,
            source_file=self.source_path,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            'trace_id': self.trace_id,
            'times_s': list(self.times_s),
            'count_rates_cps': list(self.count_rates_cps),
            'sample_label': self.sample_label,
            'measurement_id': self.measurement_id,
            'source_path': self.source_path,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'LoadedTrace':
        return cls(
            trace_id=d['trace_id'],
            times_s=list(d['times_s']),
            count_rates_cps=list(d['count_rates_cps']),
            sample_label=d.get('sample_label'),
            measurement_id=d.get('measurement_id'),
            source_path=d.get('source_path'),
        )


# ===========================================================================
# Sample result: Mw / Rg / A2 / Rh, computed or user-supplied
# ===========================================================================

def blank_label(lm: 'LoadedMeasurement') -> str:
    """How a solvent blank is named to the user: the last TWO components of its
    source path ('folder/file.csv'), else its bare measurement name
    (`core.naming.bare_measurement_name`: its label, else for a replicate average of
    blanks the name that says how many it averages, else its item_id).

    A basename alone cannot discriminate in the layout this exists for -- one
    angular-scan export per sample folder, every one named the same -- and two
    components are short enough for a Comments cell. The one-member case of
    `blank_labels`, which every surface naming a blank within its sample's roster
    calls, so the dropdown, the export and the removal confirm always agree.
    """
    parts = _blank_path_parts(lm)
    if parts:
        return '/'.join(parts[-2:])
    return bare_measurement_name(lm)


def _blank_path_parts(lm: 'LoadedMeasurement') -> List[str]:
    """A blank's source path split on both separators, [] when it has none."""
    if not lm.source_path:
        return []
    norm = str(lm.source_path).replace('\\', '/').rstrip('/')
    return [p for p in norm.split('/') if p]


def blank_labels(blanks: Sequence['LoadedMeasurement']) -> Dict[str, str]:
    """item_id -> a label for every blank in one roster, distinct within it.

    Starts from `blank_label` (the last two path components) and, while two labels
    collide, extends the colliding ones by one more leading component, so
    `Batch A/run1/SLS.csv` and `Batch B/run1/SLS.csv` stay apart where both print
    `run1/SLS.csv` alone. A label already unique is left byte-identical. Blanks that
    extension cannot separate -- one full path shared (a file loaded twice, a file
    carrying several blanks), a path with no component left, or no path at all -- end
    with the item id in brackets, the Data tab dropdown's own suffix
    (`run1/SLS.csv [m0003]`), so every label in the roster is distinct.
    """
    parts = {b.item_id: _blank_path_parts(b) for b in blanks}
    # One entry per distinct path: blanks sharing a full path cannot be told apart
    # by extension and are bracketed below. A path-less blank keys on its label.
    key_of = {b.item_id: (tuple(parts[b.item_id]) if parts[b.item_id]
                          else ('', blank_label(b))) for b in blanks}
    label_of = {key_of[b.item_id]: blank_label(b) for b in blanks}
    depth = {k: 2 for k in label_of}
    while True:
        by_label: Dict[str, List[Tuple[str, ...]]] = {}
        for k, lab in label_of.items():
            by_label.setdefault(lab, []).append(k)
        grew = False
        for ks in by_label.values():
            if len(ks) < 2:
                continue
            for k in ks:
                if k[0] != '' and depth[k] < len(k):
                    depth[k] += 1
                    label_of[k] = '/'.join(k[-depth[k]:])
                    grew = True
        if not grew:
            break
    counts: Dict[str, int] = {}
    for b in blanks:
        lab = label_of[key_of[b.item_id]]
        counts[lab] = counts.get(lab, 0) + 1
    out: Dict[str, str] = {}
    for b in blanks:
        lab = label_of[key_of[b.item_id]]
        out[b.item_id] = f'{lab} [{b.item_id}]' if counts[lab] > 1 else lab
    return out


def is_arbitrary_scale(value: Optional[float], source: str,
                       calibrated: Optional[bool],
                       dn_dc_supplied: Optional[bool] = None, *,
                       concentration_supplied: Optional[bool] = None) -> bool:
    """Is a stored scale-dependent quantity on an arbitrary scale?

    THE one body of this predicate, for every "may I print, or divide by, this
    value?" decision in the program. It applies to any quantity whose scale rides on
    the Rayleigh calibration, on the optical constant K or on the concentration --
    Mw and the absolute A2 today -- so it takes the value, its source and the flags
    rather than reading field names: `SampleResult` spells the flags asymmetrically
    (`calibrated`/`dn_dc_supplied` for Mw, `a2_calibrated`/`a2_dn_dc_supplied` for A2),
    and a field-name-derived helper could not serve both. `concentration_supplied` is
    Mw's alone (no A2 fit reads a series without a concentration), so it is a keyword.

    THREE independent ways the scale can be unknown, and any one is enough:

    * `calibrated is False` -- no calibration constant, so dR is on an arbitrary
      Rayleigh scale.
    * `dn_dc_supplied is False` -- no refractive-index increment, so K was set to 1
      and Kc/dR is on an arbitrary OPTICAL scale.
    * `concentration_supplied is False` -- no concentration entered, so the fit read a
      placeholder of 1 g/mL and Mw is on an arbitrary CONCENTRATION scale.

    They are not the same absence and none subsumes another: a fully calibrated run
    with no dn/dc still yields an Mw wrong by orders of magnitude, and so does one with
    both and no concentration. Callers that render a REASON must therefore read the
    flags, not this verdict -- this answers "is the scale unknown?", never "why".

    Three load-bearing edges, all deliberate:

    * `source == 'user'` is NEVER arbitrary. A hand-entered value is a trusted
      external number (e.g. a PVP Mw characterized in water), independent of whether
      this session's SLS run happened to be calibrated.
    * A flag at None (`calibrated`, `dn_dc_supplied` or `concentration_supplied`) --
      never run, or unknown -- is NOT arbitrary. Only a run that KNOWS the scale was
      unavailable sets a flag False; absence of evidence is not a scale verdict, and
      treating it as one would blank freshly-loaded sessions. A session that records
      no verdict for one of these flags therefore reads as "scale known", which is
      also what keeps older session files loading unchanged.
    * A missing or non-finite value is not arbitrary either: there is no number there
      to be on a scale. Callers that must also refuse a non-finite value check that
      separately -- this predicate answers "is the scale unknown?", not "is it usable?".

    This is the predicate's one body: a surface that asks "is the scale unknown?" calls
    it rather than writing the predicate again, so the answers cannot drift apart.
    """
    return (value is not None and math.isfinite(value) and source != 'user'
            and (calibrated is False or dn_dc_supplied is False
                 or concentration_supplied is False))


def mw_off_nonpositive_intercept(source: Any, about: str) -> bool:
    """Was this Mw read off a non-positive intercept? THE one reading of it: the
    `intercept_nonpositive` note about the Mw, which a fit that reads an Mw off its
    intercept writes about it, and which a candidate and a stored value carry with it.
    Such an Mw is reported and shown,
    and no computation may read it: its formula's premise, a positive intercept, failed,
    and the value cannot say so, since Berry's Mw = 1/a² is positive at either sign of a. `source`
    holds the notes (a fit's result, a candidate, a stored `SampleResult` or a sequence of
    notes), and `about` is the field the note is about there: the fit's or the stored
    value's field (`mw_g_per_mol`), or `'value'` for a candidate."""
    return has_note(source, 'intercept_nonpositive', about=about)


def mw_computable(value: Optional[float], source: Any, about: str) -> bool:
    """May a computation read this Mw? THE one test of it, for every reader that divides by
    a stored or offered Mw, takes its log or fits a line through it.

    A computation reads an Mw only when it is finite and above zero (`finite_positive`) and
    not read off a non-positive intercept (`mw_off_nonpositive_intercept`, whose `source`
    and `about` these are). The note is read as well as the value because Berry's
    Mw = 1/a² is positive at either sign of a, so no test of the value alone can see a
    failed Berry fit.

    It answers "may a computation read it?", never "is it shown?": a value it refuses is
    still reported, stored and shown with its flag. Its scale is a separate question
    (`is_arbitrary_scale`), which each reader asks as its own rule says."""
    return (bool(finite_positive(value))
            and not mw_off_nonpositive_intercept(source, about))


# The deliberately-chosen provenance tiers -- the set a passive refresh must spare.
# THE one spelling of the tier set; guards and display sites import this rather than
# re-listing the tiers, so the set has a single definition (see the SampleResult
# docstring for what each tier means and which events may replace it).
DELIBERATE_TIERS = ('user', 'picked')


@dataclass
class SampleResult:
    """Analysis outputs attached to a sample.

    Each quantity records its provenance TIER: 'computed' (an auto-selected
    analysis result), 'picked' (a result the user explicitly chose in
    Cross-Sample), or 'user' (entered by hand). This docstring is THE normative
    statement of the tier rule; every other statement in the tree points here
    rather than re-deriving it.

    * A 'user' value is entered from outside the program and is never removed or
      overwritten except by the user.
    * A 'picked' value is a choice of SOURCE among results the program computed:
      a passive refresh never changes it, and Cross-Sample's value cell marks it
      out of date when its source now gives another value or another verdict (the
      failed checks behind its flag), or no longer listed when its source is not
      listed, naming the Run that refreshes it or saying to pick it again
      (`Controller.pick_marks`, computed when shown, never stored or saved). It
      is refreshed, replaced or
      cleared by a deliberate act -- a Run that writes the sample (the next
      point), or one of the three clear-and-warn Settings switches taking the
      source it names: the cumulant inputs (method, fit cutoff, residual
      weighting; the order clears the narrower set fitted at it), the skipped
      lag channels (every DLS kind), and the SE estimator.
      Exactly those three switches clear picks, and this sentence names them
      rather than a class of settings: a wider "any settings change that
      invalidates" form would promise clears the program does not perform.
      Where a deliberate act destroys a pick, the user is asked first and can
      back out.
    * The Runs that write the sample read the source a pick names, by its key
      (`<q>_kind`, `<q>_source_id`): Zimm/Berry (`run_zimm`), the replicate
      average (`average_dls_results`), Γ vs q² (`run_gamma_q2`) and D vs c
      (`run_concentration_extrapolation`). A Run of that source refreshes the
      pick and keeps it 'picked', so the user's choice of source stands and
      holds the Run's value; a Run of another source the user presses replaces it
      as 'computed', and the passive refresh then selects as for any computed
      value. A Run the program makes replaces no pick of another source (below).
    * A Run whose own value is unusable -- one its Run's value test refuses, which
      its candidate builder may still list, flagged: a DLS Rh non-finite or outside
      the size range, an SLS value non-finite, since SLS has no size range (a
      form-factor result's also when the fit did not converge), or an SLS Mw no
      computation may read (`mw_computable`: not above zero, or read off a
      non-positive intercept) -- refreshes a pick of its own source to what it
      produced and keeps it 'picked': a finite flagged value with its label,
      notes and whatever ± its result reports, or NaN with the cause on its label
      and no ±. It writes
      nothing else: a pick of another source and a 'computed' value of another
      source stand, the value is never written 'computed', and a 'computed'
      value of its own source is withdrawn, recorded as a cleared value. A Run
      the program refuses produced nothing, so it refreshes nothing and spares
      every pick, which waits for the next Run (the refusal withdraws the
      result alone, `_withdraw_on_refusal`). The replicate average follows the
      same line: a set with no average formed (no usable fit for any cause but
      a missing viscosity, one usable fit, a member outside the size range) is a
      refusal, and a set with no value (every run lacking a viscosity, a mean
      that is not finite) is an unusable value.
    * The Runs that write no value of their own make the refresh alone. The Mode
      Map Run (`run_mode_map`): a pick of a family row it rewrites takes the
      row's value, and a pick whose row its rows no longer hold is named. The
      Correlogram cumulant fit (`run_cumulants`), a distribution fit
      (`run_distribution`), the form factor (`run_form_factor`), the single-angle
      ladder (`run_single_angle_ladder`), the Debye and Guinier fits of one series
      (`run_debye`, `run_guinier`) and a mode's amplitude Guinier
      (`run_mode_static`) refresh a pick of their key (`{item_id}@run`,
      `{method}@{item_id}#rh<Rh>`, a form-factor fit's ordinary candidate (a
      determined fit's `ff_<model>`, or an undetermined shape fit's across-zone
      `ff_<model>_consensus`),
      `ladder@<angle>`,
      `<kind>:<c>#series=<item_id>` or, for a series with no concentration,
      `<kind>:series=<item_id>`,
      `mode_guinier|<set>|<mode>|<c>#series=<item_id>`). On the SLS
      tab a mask edit re-runs the fit on screen, that fit's Run made by the program
      and not pressed: it refreshes a pick of that fit and replaces no pick of
      another source, while a Zimm or Berry re-run writes a 'computed' value as
      any Run does, and a pressed one replaces such a pick (`run_zimm`'s `pressed`).
      An export recomputes a fit without its Run and writes nothing. A distribution
      peak is keyed on the Rh of its lobe's maximum node, so a Run that still
      lists the key refreshes the pick, and one that no longer lists it (a grid that
      no longer holds the peak's highest grid point, a maximum moved to another node)
      leaves it as it was. Any other form-factor pick, an explicit pick of one zone of
      an undetermined shape fit, is keyed on its parameters, not the same population
      across a re-run, so its Run refreshes no such pick. The tab names each of
      these picks the Run no longer lists (`picks_a_run_unlisted`). A Debye,
      Guinier or mode's amplitude-Guinier pick names its series as well as its
      concentration, so a Run there that reads another series (the picked one
      unticked or removed, or behind one a merge or a move brought that sorts first)
      leaves it as it was; such a key an older session stored without its series
      names no candidate and fails closed (`result_key_matches`). A candidate
      the builders re-fit inline with no Run of its own (a re-derived Γ-vs-q² or D-vs-c line,
      a cumulant at the Settings order) is refreshed by none.
    * A pick is refreshed only by a Run of its source, never by an edit, which
      leaves it at its value, marked where its source has moved. The
      Mode Map's family re-fit (`run_mode_family_fits`), which a canvas point
      click and a family rename call directly (as do a run's removal, a move
      and an Mw-fraction Update, from the fraction the runs leave),
      rewrites the family row a pick names and leaves the pick at its value:
      the re-fit is the live view of the user's family edit, and an edit moves
      no pick, as a tick on the pooled tabs moves none. The next Mode Map Run
      refreshes the pick, or names it when its row is gone.

    The four event classes, so a new call site can be classified:

        event            | 'computed' | 'picked'                    | 'user'
        passive refresh  | replaced   | spared; marked out of date  | spared
          (auto_select_* on a Cross-Sample         or no longer listed where
           refresh)                                its source has moved
        deliberate act   | replaced   | refreshed by a Run of the   | spared
          (a pressed Run that writes the           source it names; else
           sample, above; the cumulant-input,      replaced or cleared, asked
           skipped-channels or SE-estimator        first where a clear
           switch)                                 destroys the pick
        program's Run    | replaced   | refreshed by a Run of the   | spared
          (the SLS tab's re-run after a            source it names; else
           mask edit)                              spared, never asked
        user action      | replaced   | replaced                    | replaced
          (a fresh pick; a manual entry)

    The Runs that write no value of their own make the 'picked' refresh alone and
    replace no value; an unusable value replaces none either, and withdraws a
    'computed' value of its own source. The tier set a passive refresh spares is
    spelled once as DELIBERATE_TIERS above. The 'user' override matters for
    systems where the measured Mw is biased -- e.g. PVP in a deep eutectic
    solvent, where co-solvent adsorption skews Mw, so the trustworthy value is
    the one characterized in water and entered manually. Cross-sample scaling
    plots (Rg-Mw, A2-Mw) should prefer the user value when present.

    Two records travel beside the values, each written by every writer of its quantity
    and cleared with it. `rh_fit_inputs` is what the fits behind the stored Rh used
    (`MeasurementResultRow.fit_inputs`' mapping and keys), {} where it names none: a
    hand-entered Rh, a cleared one, and one saved before the field. `mw_wavelength_nm`
    and `a2_wavelength_nm` are the wavelengths the stored Mw and A2 were measured at,
    each a value and never a reference to the sample it came from, paired with the
    value's scale gates wherever scale states are compared. A version-5 session saved before those two fields loads them
    None, with no sentinel and no migration, so there a stored Mw or A2 that carries a
    scale gate is its own unknown wavelength: an exponent or a branching factor it
    enters reads as fitted over different scales (`exponent_mixed_scale`,
    `contraction_mixed_scale`) until the value is re-run or picked again. The direction
    is a flag, never a wrong verdict left green.
    """
    mw_g_per_mol: Optional[float] = None
    mw_source: str = 'computed'        # 'computed' (auto-default) | 'picked' (explicit) | 'user' (manual)
    mw_apparent: Optional[bool] = None  # True = single-condition (Debye/Guinier/single-angle); False = Zimm/Berry
    mw_label: str = ''                  # plain-language provenance of mw_g_per_mol
    mw_se: Optional[float] = None       # statistical SE (None for user/no-SE sources)
    mw_se_estimator: Optional[str] = None  # covariance estimator behind mw_se (copied from the
    #                                        source SLS fit: 'hc3'/'ols'; None for a user/no-SE Mw
    #                                        and for a ± from repeats, `core.notes.copied_estimator`)
    # The basis mw_se is formed on and its count, copied from its source, which records it
    # off its fit (`core.notes.basis_pair`: 'fit' and its points, or 'repeats' and the
    # smallest count where every fitted point is an average of repeats) or, for a replicate
    # average, off the statistic it averaged ('repeats' and its runs): '' and None beside no
    # ±, and in a session saved before them, whose ± then names no basis.
    mw_se_basis: str = ''
    mw_se_n: Optional[int] = None
    # The largest count of a ± from repeats whose points hold different counts, beside the
    # smallest in mw_se_n (`core.notes.basis_n_max`); None otherwise, and in a session saved
    # before it was recorded, which reads as counts that do not differ.
    mw_se_n_max: Optional[int] = None
    mw_model_dependent: bool = False    # True = Mw came from a form-factor P(q) fit (assumes a shape);
    #                                     orthogonal to mw_apparent (model-dependence axis)
    mw_model: str = ''                  # the assumed shape when mw_model_dependent (e.g. 'sphere')
    mw_degenerate: bool = False         # True = Mw came from a DEGENERATE form-factor fit the data can't
    #                                     resolve to one shape (a user-selected zone); always implies
    #                                     mw_model_dependent, flagged one tier stronger
    # A profile range in place of mw_se (a shape fit whose ± the linear approximation cannot
    # give): its half-widths below and above the value, `inf` on a side the data leave open.
    # None, both, when the ± is symmetric or absent, and in a session saved before them.
    mw_range_lower: Optional[float] = None
    mw_range_upper: Optional[float] = None
    # The noise choice of the ellipsoid or core-shell fit the value came from, copied as the
    # estimator is ('combined', 'replicates' or 'equal_relative'; '' where its data offered
    # no choice). None for a value from any other source, and in a session saved before the
    # field, whose shape fits all reported the combined choice.
    mw_noise_choice: Optional[str] = None
    rg_nm: Optional[float] = None
    rg_source: str = 'computed'
    rg_apparent: Optional[bool] = None  # True = single-conc (Debye/Guinier); False = Zimm/Berry (thermodynamic)
    rg_label: str = ''                  # plain-language provenance of rg_nm (shown in Cross-Sample)
    rg_se: Optional[float] = None
    rg_se_estimator: Optional[str] = None  # covariance estimator behind rg_se (copied from source; None if no SE)
    rg_se_basis: str = ''                    # rg_se's basis and count, as mw_se_basis
    rg_se_n: Optional[int] = None
    rg_se_n_max: Optional[int] = None        # rg_se's largest count, as mw_se_n_max
    rg_model_dependent: bool = False    # True = Rg came from a form-factor P(q) fit (assumes a shape),
    #                                     right only if that shape is right; orthogonal to rg_apparent
    #                                     (model-dependence axis). False = slope-derived (Zimm/Guinier).
    rg_model: str = ''                  # the assumed shape when rg_model_dependent (e.g. 'sphere')
    rg_degenerate: bool = False         # True = Rg came from a DEGENERATE form-factor fit the data can't
    #                                     resolve to one shape (a user-selected zone); always implies
    #                                     rg_model_dependent, flagged one tier stronger
    rg_range_lower: Optional[float] = None   # rg_se's profile-range sibling, as mw_range_lower
    rg_range_upper: Optional[float] = None
    rg_noise_choice: Optional[str] = None    # its noise choice, as mw_noise_choice
    a2_mol_mL_per_g2: Optional[float] = None
    a2_source: str = 'computed'
    a2_apparent: Optional[bool] = None  # True = single-angle ladder (angle-contingent); False = Zimm/Berry
    a2_label: str = ''                  # plain-language provenance of a2_mol_mL_per_g2 (shown in Cross-Sample)
    a2_se: Optional[float] = None
    a2_se_estimator: Optional[str] = None  # covariance estimator behind a2_se (copied from source; None if no SE)
    a2_se_basis: str = ''                    # a2_se's basis and count, as mw_se_basis
    a2_se_n: Optional[int] = None
    a2_se_n_max: Optional[int] = None        # a2_se's largest count, as mw_se_n_max
    a2_calibrated: Optional[bool] = None  # whether the SLS run that filled A2 was calibrated (A2 is scale-dependent)
    a2_standard_index_known: Optional[bool] = None  # False = that run applied k_c with the standard's
    #                                     refractive index blank, the cause of its a2_calibrated=False
    #                                     (see `standard_index_known`)
    a2_dn_dc_supplied: Optional[bool] = None  # whether that run had a dn/dc (K=1 -> arbitrary optical scale)
    rh_nm: Optional[float] = None       # from DLS (infinite-dilution if available)
    rh_source: str = 'computed'
    rh_apparent: Optional[bool] = None  # True = apparent; False = a typed thermodynamic Rh, or an older session's D-vs-c one
    rh_label: str = ''                  # plain-language provenance of rh_nm (shown in Cross-Sample)
    rh_se: Optional[float] = None
    rh_se_estimator: Optional[str] = None  # covariance estimator behind rh_se for a REGRESSION source
    #                                        (gamma_q2/conc_extrap); None for the replicate-average SEM
    #                                        (not a regression SE) or a hand-entered Rh
    rh_se_basis: str = ''                    # rh_se's basis and count, as mw_se_basis
    rh_se_n: Optional[int] = None
    rh_se_n_max: Optional[int] = None        # rh_se's largest count, as mw_se_n_max
    # What the fits behind rh_nm used, copied from the candidate or the Summary row it was
    # stored from: `MeasurementResultRow.fit_inputs`' mapping and keys, as plain values.
    # {} names none: a hand-entered Rh, a cleared one, and one saved before the field.
    rh_fit_inputs: Dict[str, Any] = field(default_factory=dict)
    calibrated: Optional[bool] = None   # whether the SLS run that filled Mw was calibrated
    # Which cause a `calibrated = False` had, copied from that run's fit: False when k_c was
    # applied with the standard's refractive index blank (`no_standard_index`), True otherwise.
    # None = a run recorded no cause (a session saved before the field): `scale_notes` then
    # names it `uncalibrated`, as that session did.
    standard_index_known: Optional[bool] = None
    # The second, INDEPENDENT scale flag on Mw: whether that run had a refractive-index
    # increment. Without one K is 1, so Mw is on an arbitrary OPTICAL scale even when the
    # run was fully calibrated. Spelled asymmetrically from its A2 sibling for the same
    # reason `calibrated`/`a2_calibrated` are (see is_arbitrary_scale).
    dn_dc_supplied: Optional[bool] = None
    # The third, INDEPENDENT scale flag on Mw: whether that run had a concentration
    # entered. Without one Mw is on an arbitrary CONCENTRATION scale even when the run was
    # calibrated and had a dn/dc. None = no verdict: the value's source recorded none, or
    # the session was saved before the field. A2 has no sibling, since no A2 fit reads a
    # series without one.
    concentration_supplied: Optional[bool] = None
    # The wavelength the stored Mw and the stored A2 were each measured at, as values: the
    # identity form (`core.data_models.round_wavelength_for_identity`) of the one SLS
    # wavelength of the sample the value came from, recorded where its scale gates are
    # written, so a later edit, merge or move of that sample leaves it as measured. None
    # where that sample had no SLS series, for a hand-entered Mw, and in a
    # session saved before the fields: the scale-state comparison then reads the value as
    # its own unknown (the class docstring).
    mw_wavelength_nm: Optional[float] = None
    a2_wavelength_nm: Optional[float] = None
    # Notes about the stored values (`core.notes.Note`), each about the field it explains:
    # a provenance key that no candidate can be matched to again carries one about the key.
    notes: Tuple[Note, ...] = ()
    # ---- the provenance KEY: which result is this value? ----
    # Machine-readable identity beside each `<q>_label`. `<q>_kind` names the producing
    # analysis ('dls_cumulant', 'sls_zimm', 'user'); `<q>_source_id` names the record within
    # it (an item_id, 'debye:0.001#series=m0003'). NOT the `<q>_source` fields above, which answer a
    # different question -- the provenance TIER ('computed'/'picked'/'user'), how deliberate
    # the choice was rather than what produced it (the tier rule: the class docstring).
    # Written only via `set_result_key`, read only via `result_key_matches`, which fails
    # closed. A label is prose for the user, not an identity: one value, two spellings.
    mw_kind: Optional[str] = None
    mw_source_id: Optional[str] = None
    rg_kind: Optional[str] = None
    rg_source_id: Optional[str] = None
    a2_kind: Optional[str] = None
    a2_source_id: Optional[str] = None
    rh_kind: Optional[str] = None
    rh_source_id: Optional[str] = None

    def set_mw(self, value: float, source: str = 'user') -> None:
        self.mw_g_per_mol = value
        self.mw_source = source

    def effective_mw(self) -> Optional[float]:
        """The Mw to use downstream (user value wins if present).

        Returns the RAW stored value: it carries no scale verdict, so a consumer that
        prints it, divides by it, or plots it must ask `mw_is_arbitrary_scale()` first.
        Deliberately NOT gated here -- the existing consumers disagree about the right
        response (the scaling plots and the architecture table FLAG an arbitrary-scale
        Mw and still use it; the calibration-free A2 WITHHOLDS), and folding the gate
        into the accessor would silently blank the first two."""
        return self.mw_g_per_mol

    def computable_mw(self) -> Optional[float]:
        """The stored Mw (`effective_mw`) as a float where a computation may read it
        (`mw_computable`: finite, above zero, and not read off a non-positive intercept,
        its note about `mw_g_per_mol`), else None. The value is stored and shown either
        way; this is what a reader that computes with it reads. Its scale is not gated
        here, for the reason `effective_mw` gives."""
        mw = self.effective_mw()
        if mw is None or not mw_computable(mw, self, RESULT_VALUE_FIELDS['mw']):
            return None
        return float(mw)

    def holds_range(self, quantity: str) -> bool:
        """Whether the stored `quantity` ('mw', 'rg', ...) carries a profile range in place
        of its ±: either side's half-width stored (`<quantity>_range_lower`, `_upper`), an
        open side as inf. False where neither is stored, and for a quantity with no such
        fields. Every surface that asks whether a stored value is ranged asks it here."""
        return (getattr(self, f'{quantity}_range_lower', None) is not None
                or getattr(self, f'{quantity}_range_upper', None) is not None)

    def mw_is_arbitrary_scale(self) -> bool:
        """Is the stored Mw on an arbitrary (uncalibrated) scale? See
        `is_arbitrary_scale` for the semantics -- this only binds it to the Mw fields."""
        return is_arbitrary_scale(self.mw_g_per_mol, self.mw_source, self.calibrated,
                                  self.dn_dc_supplied,
                                  concentration_supplied=self.concentration_supplied)

    def a2_is_arbitrary_scale(self) -> bool:
        """Is the stored absolute A2 on an arbitrary (uncalibrated) scale? See
        `is_arbitrary_scale` for the semantics -- this only binds it to the A2 fields,
        which hold no concentration flag (no A2 fit reads a series without one)."""
        return is_arbitrary_scale(self.a2_mol_mL_per_g2, self.a2_source,
                                  self.a2_calibrated, self.a2_dn_dc_supplied)

    def scale_notes(self) -> Tuple[Note, ...]:
        """The scale gates of the stored Mw and A2, as the precondition notes the SLS fit
        that produced each carried (`analysis.sls.scale_notes`), relayed from the flags the
        promotion stored. For a value `is_arbitrary_scale` judges arbitrary:
        `no_standard_index` when its run applied k_c with the standard's refractive index
        blank (`standard_index_known` False), `uncalibrated` when that run was otherwise
        uncalibrated (a cause no run recorded, None, included), `no_dn_dc` when it had no
        dn/dc, and `no_concentration` when it had no concentration entered (Mw only), each
        about the value. A surface showing the stored value shows why its scale is
        unknown."""
        out = []
        for value_field, arbitrary, calibrated, index_known, dn_dc, conc in (
                ('mw_g_per_mol', self.mw_is_arbitrary_scale(), self.calibrated,
                 self.standard_index_known, self.dn_dc_supplied,
                 self.concentration_supplied),
                ('a2_mol_mL_per_g2', self.a2_is_arbitrary_scale(), self.a2_calibrated,
                 self.a2_standard_index_known, self.a2_dn_dc_supplied, None)):
            if not arbitrary:
                continue
            if calibrated is False:
                out.append(Note('no_standard_index', (value_field,)) if index_known is False
                           else Note('uncalibrated', (value_field,)))
            if dn_dc is False:
                out.append(Note('no_dn_dc', (value_field,)))
            if conc is False:
                out.append(Note('no_concentration', (value_field,)))
        return tuple(out)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(replace(self, notes=()))
        d['notes'] = notes_to_json(self.notes)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'SampleResult':
        """A stored result; `notes` is a list of `[code, about, values]`, or one sentence,
        which loads as a `legacy` note."""
        kw = _known_only(cls, d)
        raw = kw.pop('notes', ())
        if isinstance(raw, str):
            kw['notes'] = (legacy_note(raw),) if raw.strip() else ()
        else:
            kw['notes'] = notes_from_json(raw)
        return cls(**kw)


# ---------------------------------------------------------------------------
# The provenance key: the ONE way to write and to test a result's identity
# ---------------------------------------------------------------------------
# The four quantities SampleResult carries a key for.
RESULT_QUANTITIES = ('mw', 'rg', 'a2', 'rh')

# Each quantity's VALUE field, spelled once ('mw' predates the uniform <q>_nm
# naming, so the field name cannot be derived from the quantity token).
RESULT_VALUE_FIELDS = {'mw': 'mw_g_per_mol', 'rg': 'rg_nm',
                       'a2': 'a2_mol_mL_per_g2', 'rh': 'rh_nm'}

# Mw's scale flags are bare field names, the first of them older than the uniform `<q>_`
# prefix convention and the rest spelled beside them, so reflection over `mw_*` cannot
# find them. Spelled ONCE here because two separate places must special-case them --
# clearing a bundle and merging one across a sample merge -- and a flag left behind by either
# is exactly the stale-flag-beside-a-new-value defect invariant 8 forbids. Their A2
# siblings need no entry: `a2_calibrated`, `a2_standard_index_known` and
# `a2_dn_dc_supplied` carry the prefix, and `concentration_supplied` has none.
MW_BARE_SCALE_FLAGS = ('calibrated', 'standard_index_known', 'dn_dc_supplied',
                       'concentration_supplied')

# Each quantity's display name, spelled once for every dialog/label that names
# one (the SLS tab's confirms and the merge ask both render these; two
# hand-maintained maps had already drifted to 'A2' vs 'A₂'). Lives here rather
# than in gui/ because the Qt-free controller composes dialog text too.
RESULT_QUANTITY_TITLES = {'mw': 'Mw', 'rg': 'Rg', 'a2': 'A₂', 'rh': 'Rh'}


def set_result_key(result: 'SampleResult', quantity: str,
                   kind: Optional[str], source_id: Optional[str]) -> None:
    """Write one quantity's provenance key. Pass (None, None) to clear it.

    The single writer, so the key cannot acquire a second spelling -- which is exactly how
    the label it replaces became unusable as an identity (the same value carried two
    sentences, and every sniff was written against one of them)."""
    if quantity not in RESULT_QUANTITIES:
        raise ValueError(f"quantity must be one of {RESULT_QUANTITIES}, got {quantity!r}.")
    setattr(result, f'{quantity}_kind', kind)
    setattr(result, f'{quantity}_source_id', source_id)
    # A note about the key it replaces (one no candidate matched again) goes with it.
    _drop_notes_about(result, {f'{quantity}_source_id'})


def _drop_notes_about(result: 'SampleResult', names) -> None:
    """Remove every note of `result` about any of the fields `names`."""
    result.notes = tuple(n for n in result.notes if not set(n.about) & set(names))


def set_value_notes(result: 'SampleResult', quantity: str, notes) -> None:
    """Replace the notes about one quantity's stored value with `notes`, re-aimed at the
    field each explains: the failed preconditions behind the label the writer stores beside
    it at its value field, and the `no_pm` record of a value stored without a ± at its ±
    field `<quantity>_se`, the reason the ± it copies was absent.

    The single writer of those notes, called by every writer of a quantity (with no notes
    for a value that failed none and carries its ±), so a note never outlives the value it
    was about; the Cross-Sample rows mark the stored value from them."""
    if quantity not in RESULT_QUANTITIES:
        raise ValueError(f"quantity must be one of {RESULT_QUANTITIES}, got {quantity!r}.")
    _drop_notes_about(result, _quantity_fields(quantity))
    value_field, se_field = RESULT_VALUE_FIELDS[quantity], f'{quantity}_se'
    result.notes = tuple(result.notes) + tuple(
        replace(n, about=(se_field if n.code == 'no_pm' else value_field,)) for n in notes)


def reset_result_quantity(result: 'SampleResult', quantity: str) -> None:
    """Reset one quantity's whole bundle to `SampleResult`'s own field defaults.

    THE one definition of "clear a stored quantity" -- value, source tier, label,
    SE + estimator tag, model/apparent flags, and the provenance key together, so
    no clearing path can leave an SE, a calibration flag or a label stale beside
    an emptied value (invariant 8). Field-for-field to the dataclass defaults, NOT
    to a hand-picked "empty" state: `<q>_source` is a plain str defaulting to
    'computed', so writing None here would leave the sample in a shape a fresh one
    never has. The bundle is every `<q>_`-prefixed field, plus MW_BARE_SCALE_FLAGS for
    Mw (its scale flags carry no prefix)."""
    if quantity not in RESULT_QUANTITIES:
        raise ValueError(f"quantity must be one of {RESULT_QUANTITIES}, got {quantity!r}.")
    prefix = f'{quantity}_'
    bundle = set()
    for f in fields(result):
        if (f.name.startswith(prefix)
                or (quantity == 'mw' and f.name in MW_BARE_SCALE_FLAGS)):
            # A field with a mutable default (`rh_fit_inputs`) takes a fresh one from its
            # factory, never the MISSING sentinel nor a shared object.
            setattr(result, f.name,
                    f.default if f.default is not MISSING else f.default_factory())
            bundle.add(f.name)
    _drop_notes_about(result, bundle)      # a note about a cleared field goes with it


#: The mark that ends the key of a fit of one SLS series with the item id of the series it
#: names (`<kind>:<c>#series=<item_id>`, `mode_guinier|<set>|<mode>|<c>#series=<item_id>`):
#: the controller writes it and parses it back.
SERIES_MARK = '#series='


def result_key_matches(result: 'SampleResult', quantity: str,
                       kind: Optional[str], source_id: Optional[str]) -> bool:
    """Is this stored value the one produced by (kind, source_id)?

    FAILS CLOSED on an unknown key. A session written before the key existed loads both
    fields as None, and an empty source_id means the producer never identified its record;
    neither is evidence of a match, so both answer False rather than colliding with every
    other keyless candidate. The caller's fallback for "unknown" must therefore be the safe
    branch -- don't preselect, don't clear.

    The keys compare whole. A key of a form the producer no longer writes (a per-series
    SLS fit's key without its series, `SERIES_MARK`: the position-keyed or the
    concentration-only form an older session stored) names no candidate and fails closed:
    nothing preselected and nothing refreshed."""
    stored_kind = getattr(result, f'{quantity}_kind', None)
    stored_id = getattr(result, f'{quantity}_source_id', None)
    if not stored_kind or not stored_id or not kind or not source_id:
        return False
    return stored_kind == kind and stored_id == source_id


def extrapolation_result_key(method: str) -> tuple:
    """The (kind, source_id) of a whole-ladder Zimm/Berry result.

    Shared for the same reason as `replicate_rh_key`: `run_zimm` writes Mw, Rg and A2
    straight onto the SampleResult without going through a candidate, while the three
    candidate builders mint the same identity separately -- six sites, one spelling."""
    return (f'sls_{method}', method)


def replicate_rh_key(source_set: str) -> tuple:
    """The (kind, source_id) of a replicate-average Rh.

    ONE computation behind both spellings: the Table-2 candidate built by
    `dls_rh_candidates` and the direct promotion written by `_write_replicate_rh`, which is
    the only promotion that does not come from a candidate. Two spellings here would
    reproduce the label defect one field over, which is the whole reason the key exists."""
    return ('dls_replicate_avg', f'replicate_avg@{source_set}')


def replicate_source_set(method: str, fraction: Optional[str]) -> str:
    """The `source_set` of a replicate average's Summary Table-2 row (`SampleRhRow`) and
    of its key (`replicate_rh_key`): the fit method and the Mw fraction it averaged,
    '<method>|<fraction>', a fraction of None spelled 'None'.

    THE one home of the composition, as `replicate_source_method` is of its parse: a
    change of what keys the row, the run selection in place of the fraction for one,
    touches these two functions and no call site."""
    return f'{method}|{fraction}'


def replicate_source_method(source_set: str) -> str:
    """The fit method a replicate average's `source_set` names
    (`replicate_source_set`): the text before its first bar. THE one home of the parse."""
    return str(source_set).split('|')[0]


#: The source_id suffix naming a candidate read from the user's own stored Run of a fit,
#: told apart from the same fit re-derived from its inputs: a pooled line's
#: (`pooled_rh_key`) and a Correlogram cumulant fit's (`{item_id}@run`).
STORED_RUN_SUFFIX = '@run'

#: The pooled lines: the result kinds a Run fits over several of a sample's DLS runs and
#: stores per (sample, fraction), each with its freshness stamp and its run inputs
#: (`Controller.dls_run_inputs`). A new pooled kind joins every site here by one edit.
POOLED_LINE_KINDS = ('gamma_q2', 'conc_extrap')

# The mark a key carries for a line of decay rates fitted with a free intercept, the 'free'
# token of `core.data_models.RATE_LINES`, so a pick
# of such a fit is another source than a pick of the line through the origin, whose key
# carries none, as every key a session saved before the free line existed holds.
_FREE_LINE_MARK = '|free'


def _rate_line_mark(line: str) -> str:
    """The key mark of `line`, a token of `RATE_LINES`: '' for 'origin', `_FREE_LINE_MARK`
    for 'free'."""
    require_rate_line(line)
    return '' if line == 'origin' else _FREE_LINE_MARK


def rate_line_clause(line: str) -> str:
    """The words a label adds for the line of decay rates its D was read from: ', free
    intercept' for 'free', nothing for 'origin', the line through the origin. THE one home
    of the clause, read by the Summary Table-2 row's From text of a Γ-vs-q² Run and of a
    mode family (`SampleRhRow.from_label`) and by the Cross-Sample candidate read from the
    user's stored Γ-vs-q² Run; its words are `RATE_LINE_NAMES`'. Any other token raises
    ValueError."""
    return f', {RATE_LINE_NAMES[line]}' if _rate_line_mark(line) else ''


def pooled_rh_key(kind: str, line: str = 'origin') -> tuple:
    """The (kind, source_id) of the Rh candidate read from the user's own stored Run of a
    pooled line, `kind` 'gamma_q2' (Γ vs q²) or 'conc_extrap' (D vs c): the line "as run
    in the DLS tab", never one re-derived from its inputs (`gamma_q2@<c>`,
    `conc_extrap@<angle>`). Any other kind raises ValueError.

    `line` is the line of rates the Γ-vs-q² Run read D from: 'origin' keeps the key every
    earlier session stored (`gamma_q2@run`), and 'free' marks it (`gamma_q2@run|free`), so
    a Run in one position is another source than a pick made in the other. The D-vs-c line
    has no such switch and refuses 'free'.

    Shared for the same reason as `replicate_rh_key`: the candidate builder
    (`Controller._pooled_run_rh_candidate`) writes the key, and the DLS tab asks
    `Controller.picks_a_run_would_replace` which picks a Run would replace by it. Two
    spellings that drifted apart would let a Run replace a pick with no ask."""
    if kind not in POOLED_LINE_KINDS:
        raise ValueError(f'no pooled line is named {kind!r}.')
    mark = _rate_line_mark(line)
    if mark and kind != 'gamma_q2':
        raise ValueError(f'the {kind} line has no free intercept to switch to.')
    return (f'dls_{kind}', f'{kind}{STORED_RUN_SUFFIX}{mark}')


def mode_family_source_set(label: str, fraction: Optional[str],
                           line: str = 'origin') -> str:
    """The `source_set` of a mode family's Summary Table-2 row (`SampleRhRow`), which is
    also the source_id of its Rh candidate and of a pick of it: '<label>|<fraction>', a
    fraction of None spelled 'None', marked for a family fitted with a free intercept
    (`line` 'free') as `pooled_rh_key` marks a free Γ-vs-q² Run. THE one home of the
    composition, read by every site that writes, matches or re-keys a family's row or
    pick. Any other `line` raises ValueError."""
    return f'{label}|{fraction}{_rate_line_mark(line)}'


# ===========================================================================
# DLS Summary-tab snapshot rows
# ===========================================================================

# The DURABLE display cache behind the DLS Summary tab. These hold ONLY the scalars each
# table row shows -- never correlograms, grids, or fit curves, which stay in the
# controller's ephemeral `results` cache. Being small and self-contained they round-trip
# cleanly through the session JSON, so the Summary table survives save/reload (unlike the
# per-measurement fits, which are recomputed on demand).

@dataclass
class MeasurementResultRow:
    """One per-measurement DLS scalar result (Summary Table 1).

    Keyed by (item_id, method, peak_index). Distribution methods write one row
    per resolved peak (peak_index 0, 1, ...); parametric methods write a single
    row (peak_index 0). Per-measurement DLS is always APPARENT -- a single q and
    a single concentration, neither extrapolated (invariant 7).

    `fit_inputs` holds what the fit USED, as values: the cumulant's amplitude cutoff
    (`fit_cutoff`), the leading channels skipped (`n_skipped`) and the residual weighting
    that ran (`weighting`), each key present only where the method has it. A user's setting
    is never a cause: what a fit used travels on this durable row and into the Summary
    export as values, no note names it, and nothing in the program reads it back; a verdict
    tests the data at the boundary the user drew, never the setting itself.

    `fit_details` below persists the fitted values the summary table displays, a different
    thing from the inputs above.

    `fit_details` holds a parametric fit's remaining quantities -- Gamma, the moments, the
    order, the baseline, beta, the amplitude fractions, the stretch -- keyed by the display
    name in the detail spec, `DLS_DETAIL_SPECS` (app/controller_dls.py), which is the one
    place they are named. A MAPPING rather than a dozen method-specific optional fields: a
    method contributes only its own keys, the dataclass stays flat as quantities are added,
    and an older session simply arrives without the key (`_known_only` reads it as absent,
    which is why no session version bump is owed). Values are the fit's OWN -- the raw
    method string, the raw success bool -- never a rendered cell.

    `notes` holds the fit's notes as `core.notes.Note`, each about the attribute of the FIT
    it explains (the key `DLS_DETAIL_SPECS`' note-target column matches, so a note reaches
    the Summary cell it is about; '' for the whole fit): the precondition notes behind a
    flagged value, and the passive ones the fit's surfaces showed, qualifiers included. The
    two differ in TIER, not merely in content: a note behind the flag (`is_row_flag`) says
    a precondition failed (a red flag), a passive one how the fit was obtained (a neutral
    qualifier), and a surface must never paint one at the other's level: the first takes
    the red tier, the second the neutral one. The row is flagged iff a note behind its flag
    is present, derived from the notes rather than tracked beside them.

    A row stored with its flag and its passive notes as sentences, under the keys
    `reliability_note` and `passive_notes`, loads each sentence as a `legacy` note: the
    flag sentence about `_ROW_FLAG_FIELD`, so a flagged row stays flagged, and a passive
    sentence about the attribute it was filed under."""
    item_id: str
    method: str                          # cumulant/single/double/kww/nnls/contin/lognormal
    peak_index: int = 0
    rh_nm: Optional[float] = None
    rh_se: Optional[float] = None         # ~always None: no SE from one correlogram (invariant 8)
    pdi: Optional[float] = None
    int_fraction: Optional[float] = None  # distribution peak intensity weight (0..1)
    rh_fast_nm: Optional[float] = None    # double-exponential fast mode
    rh_slow_nm: Optional[float] = None    # double-exponential slow mode
    is_apparent: bool = True
    # Short provenance, e.g. 'NNLS peak 2', which feeds the DLS-summary export's `From`
    # column ("contributing measurements / method"); the flag's reason is never put here.
    label: str = ''
    # The parametric fit's remaining quantities, keyed by display name (the class
    # docstring says why a mapping).
    fit_details: Dict[str, Any] = field(default_factory=dict)
    notes: Tuple[Note, ...] = ()
    # What the fit used: `fit_cutoff`, `n_skipped`, `weighting` (the class docstring). A
    # session written before it existed loads {}, "this row names no fit inputs".
    fit_inputs: Dict[str, Any] = field(default_factory=dict)

    @property
    def headline_rh_nm(self) -> Optional[float]:
        """The radius the row's one ± field, `rh_se`, stands beside: `rh_nm`, or for a
        double-exponential row, which holds its two modes' radii instead, the fast mode's
        where it is finite and else the slow mode's. A fit of one correlogram forms no ±
        for either radius, so the row's record of why (a `no_pm` note about `rh_se`) is
        minted beside this value. Not stored: read off the fields."""
        if self.rh_nm is not None:
            return self.rh_nm
        fast = self.rh_fast_nm
        if fast is not None and math.isfinite(fast):
            return fast
        return self.rh_slow_nm

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(replace(self, notes=()))
        d['notes'] = notes_to_json(self.notes)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'MeasurementResultRow':
        """A stored row; `notes` is a list of `[code, about, values]`. A row carrying
        `reliability_note` and `passive_notes` instead loads them as `legacy` notes (the
        class docstring)."""
        d = dict(d or {})
        flag = d.pop('reliability_note', '') or ''
        passive = d.pop('passive_notes', None) or {}
        kw = _known_only(cls, d)
        notes = list(notes_from_json(kw.pop('notes', ())))
        if str(flag).strip():
            notes.append(legacy_note(flag, (_ROW_FLAG_FIELD,)))
        for target, sentences in passive.items():
            notes.extend(legacy_note(s, (target,) if target else ())
                         for s in sentences if str(s).strip())
        return cls(**kw, notes=tuple(notes))


# The `about` a row's flag sentence loads under: the key it was stored under.
_ROW_FLAG_FIELD = 'reliability_note'


def is_row_flag(note: Note) -> bool:
    """A note behind a Summary row's flag: a precondition, or a flag sentence a row stored
    (`MeasurementResultRow.from_dict`)."""
    if note.code == 'legacy':
        return _ROW_FLAG_FIELD in note.about
    spec = REGISTRY.get(note.code)
    return spec is not None and spec.kind == 'precondition'


@dataclass
class SampleRhRow:
    """One sample-level Rh result (Summary Table 2).

    Keyed by (sample_id, source_kind, source_set). Sources: 'replicate_avg'
    (apparent), 'gamma_q2' (apparent; q->0 only), 'conc_extrap' (apparent: c->0 from
    one-angle D values; an older session's row reads thermodynamic as stored),
    'mode_family' (apparent AND mode-resolved -- one relaxation mode's
    Stokes-Einstein size from the mode map's per-family fit; source_set is
    `mode_family_source_set`'s). The apparent/thermodynamic distinction is carried
    explicitly so it is never conflated downstream (invariant 7), and these
    rows are shaped to feed rho = Rg/Rh later (rh_nm/rh_se/is_apparent map
    onto ResultCandidate).

    `notes` holds the precondition notes of the result the row records, each about the
    row's `rh_nm` or `rh_se`: those failing the Rh's verdicts and those about the value or
    its ± (a replicate average fitted beside its own sources among them), so the flag
    travels with the value into Table 2, its export and a candidate built from the row.
    The row is flagged iff one is present, derived from the notes as the Table-1 row's is
    (`is_row_flag`). Beside a value with no ±, also the `no_pm` record about `rh_se` that
    says why, the reason of the ± the row copies. A session written before the field
    existed loads ().

    `line` is the line of decay rates a 'gamma_q2' or 'mode_family' row's D was read from
    (`core.data_models.RATE_LINES`), its From text naming a free intercept
    (`rate_line_clause`); a 'replicate_avg' or 'conc_extrap' row, which reads no such line,
    keeps 'origin', which nothing reads.

    `fit_inputs` is what the fits behind the row used, `MeasurementResultRow.fit_inputs`'
    mapping and keys (the rule's home), read off what those fits recorded and never off
    Settings when the row is written. Several fits stand behind one row, so a key holds
    the one value where every fit that has it agrees, and where they differ the distinct
    values in the order met as one text joined ', ', a number in its `g` form; a key no
    fit has is absent. A line of pooled points (Γ vs q², D vs c) records the weighting
    every point's fit ran under, a point whose rate the line dropped included, as the
    line's own export and Results title list them. {} names no fit inputs: a session
    saved before the field loads so, as the per-run row does.

    `stamp_runs` and `stamp_digest` record what a 'replicate_avg' or 'mode_family' row's
    numbers were computed from, written with the row: the runs (an average's selection; for
    a mode family, the runs whose points its map held) and a digest of the inputs each run
    had then, the values a fit reads and, for a family read off a CONTIN or NNLS map, the
    distribution Settings the program seeds the extraction with, which a tab's own fields
    can outrank; a replicate average's and a double-exponential map's family's record hold
    no Setting. Cross-Sample offers the row only while
    the same runs give the same digest, so a row whose runs have changed since stays in
    Table 2 and is not offered, after a save and reopen as before it. () and '' record
    none: a 'gamma_q2' or 'conc_extrap' row, whose Run keeps its own; a row saved before
    the fields existed, which loads with none rather than one filled in; and a mode-family
    row re-fitted while its runs' inputs differed from its map's. A replicate-average or
    mode-family row holding none is not offered until its average or its Mode Map is Run
    again."""
    sample_id: str
    source_kind: str                      # 'replicate_avg' | 'gamma_q2' | 'conc_extrap' | 'mode_family'
    source_set: str                       # disambiguator: method/fraction/etc.
    rh_nm: Optional[float] = None
    rh_se: Optional[float] = None
    is_apparent: bool = True
    rh_type_label: str = ''               # 'apparent' / 'thermodynamic' (display convenience)
    from_label: str = ''                  # the 'From' column: contributing measurements/method
    fraction: Optional[str] = None
    se_estimator: Optional[str] = None    # covariance estimator behind rh_se for a
    #                                       regression source (gamma_q2/conc_extrap);
    #                                       None for the replicate-average SEM (not a
    #                                       regression SE, so estimator-independent).
    notes: Tuple[Note, ...] = ()
    line: str = 'origin'
    # The basis rh_se is formed on and its count, recorded from the fit the row records
    # (`core.notes.basis_pair`), or, for a replicate average, the repeats its statistic
    # averaged (`SampleResult.mw_se_basis`'s convention): '' and None beside no ±, and in a
    # session saved before them.
    rh_se_basis: str = ''
    rh_se_n: Optional[int] = None
    # What the row's fits used (the class docstring); {} names none.
    fit_inputs: Dict[str, Any] = field(default_factory=dict)
    # The runs the row was computed from and the digest of their inputs then (the class
    # docstring); () and '' record none.
    stamp_runs: Tuple[str, ...] = ()
    stamp_digest: str = ''

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(replace(self, notes=()))
        d['notes'] = notes_to_json(self.notes)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'SampleRhRow':
        kw = _known_only(cls, d)
        kw['notes'] = notes_from_json(kw.pop('notes', ()))
        # Absent-tolerant: a row saved before the switch existed was written by a fit
        # through the origin, the only line there was.
        kw.setdefault('line', 'origin')
        # Absent-tolerant: a row saved before the stamp existed records none.
        kw['stamp_runs'] = tuple(kw.get('stamp_runs', ()))
        return cls(**kw)


# ===========================================================================
# Sample: a group of measurements + its result
# ===========================================================================

@dataclass
class Sample:
    """A sample: the entity that stores its identity and the properties of its solute and
    solvent once, the runs that belong to it, and its results.

    `working` and `committed` hold the sample's fields (`core.sample.SAMPLE_FIELDS`): the
    identity (polymer, solvent, nominal temperature, wavelength), the six properties (solvent
    viscosity, dn/dc, solute and shell refractive index, chain type, typed 90° solvent
    intensity) and a display name the user may set. `working` is what the user is editing,
    `committed` what analysis composes every run of the sample with
    (`LoadedMeasurement.build`); `working_tags` and `committed_tags` say where each value
    came from (`core.sample.Tag`) and move with their values. The nominal temperature and
    the wavelength are stored as given; identity compares each through its bucket
    (`sample_group_key`). Every run of a sample is composed with its one wavelength.

    Concentration and angle vary WITHIN a sample. The labeled slots make the DLS+SLS
    pairing (for rho = Rg/Rh) a property of the sample -- "this sample has both" --
    rather than a separate matching pass; which run sits in which slot is the rule
    `Workspace.attach_run` applies.
    """
    sample_id: str
    dls_item_ids: List[str] = field(default_factory=list)
    sls_item_ids: List[str] = field(default_factory=list)       # non-zero concentration
    solvent_reference_item_id: Optional[str] = None             # the c = 0 SLS reference
    # Extra c = 0 (solvent-blank) SLS series beyond the single reference slot. The
    # data model keeps ONE reference by design, so a second blank (e.g. a re-measured
    # blank) would otherwise overwrite the slot and orphan the first. The first-loaded
    # blank takes solvent_reference_item_id and the rest are parked here, so they stay
    # retrievable and can be surfaced -- never silently dropped. NOT pushed into
    # sls_item_ids (Zimm/Debye assume c > 0 and would choke on a c = 0 series).
    extra_solvent_reference_item_ids: List[str] = field(default_factory=list)
    # One SampleResult per molecular-weight fraction label. The key None is the
    # unfractioned default (the common single-sample case). A Mw series stores one
    # result per fraction ("250k", "1M", ...) so each fraction is an independent
    # scaling point / rho row. Fraction-agnostic code uses the `result` property
    # (-> the None fraction); fraction-aware code uses result_for(fraction).
    fraction_results: Dict[Optional[str], SampleResult] = field(
        default_factory=lambda: {None: SampleResult()})
    working: Dict[str, Any] = field(default_factory=dict)
    committed: Dict[str, Any] = field(default_factory=dict)
    working_tags: Dict[str, Tag] = field(default_factory=dict)
    committed_tags: Dict[str, Tag] = field(default_factory=dict)
    # The ` #n` that tells this sample's name apart from another sample's
    # (`Workspace.refresh_name_discriminators`): its lowest member's id sequence.
    # Transient: no `to_dict` writes it, and equality and repr ignore it.
    name_discriminator: Optional[Union[int, str]] = field(
        default=None, compare=False, repr=False)

    # ---- the committed identity, as every reader of a sample's identity reads it ----
    @property
    def polymer_name(self) -> Optional[str]:
        return self.committed.get('polymer_name')

    @property
    def solvent_name(self) -> Optional[str]:
        return self.committed.get('solvent_name')

    @property
    def temperature_K(self) -> Optional[float]:
        """The committed NOMINAL temperature (a run's own is its actual one)."""
        return self.committed.get('temperature_K')

    @property
    def wavelength_nm(self) -> Optional[float]:
        """The committed wavelength, the one every run of the sample is composed with."""
        return self.committed.get('wavelength_nm')

    @property
    def display_label(self) -> Optional[str]:
        """The committed display name the user set, None when the name is derived from
        the identity (`core.naming.sample_display_name`)."""
        return self.committed.get('name')

    # ---- change tracking ----
    def dirty_fields(self) -> List[str]:
        """The fields whose working value differs from committed; a tag that alone
        differs is no pending edit."""
        keys = set(self.working) | set(self.committed)
        return sorted(k for k in keys if self.working.get(k) != self.committed.get(k))

    def is_dirty(self) -> bool:
        return bool(self.dirty_fields())

    def commit(self) -> None:
        """Adopt the working fields and their tags as committed."""
        self.committed = dict(self.working)
        self.committed_tags = dict(self.working_tags)

    def revert(self) -> None:
        """Discard edits: restore the working fields and their tags from committed."""
        self.working = dict(self.committed)
        self.working_tags = dict(self.committed_tags)

    def result_for(self, fraction: Optional[str]) -> SampleResult:
        """The SampleResult for one fraction label, created on first access."""
        r = self.fraction_results.get(fraction)
        if r is None:
            r = SampleResult()
            self.fraction_results[fraction] = r
        return r

    @property
    def result(self) -> SampleResult:
        """The unfractioned (default) result. Back-compat for all code that does
        not distinguish Mw fractions."""
        return self.result_for(None)

    @property
    def has_dls(self) -> bool:
        return len(self.dls_item_ids) > 0

    @property
    def has_sls(self) -> bool:
        return len(self.sls_item_ids) > 0

    @property
    def can_pair_rho(self) -> bool:
        """Both DLS (for Rh) and SLS (for Rg) present -> rho = Rg/Rh is possible."""
        return self.has_dls and self.has_sls

    def member_item_ids(self) -> List[str]:
        """Every measurement id in this sample: DLS + SLS + the solvent-reference
        slot(s)."""
        ids = list(self.dls_item_ids) + list(self.sls_item_ids)
        if self.solvent_reference_item_id:
            ids.append(self.solvent_reference_item_id)
        ids.extend(self.extra_solvent_reference_item_ids)
        return ids

    def to_dict(self) -> Dict[str, Any]:
        return {
            'sample_id': self.sample_id,
            'dls_item_ids': list(self.dls_item_ids),
            'sls_item_ids': list(self.sls_item_ids),
            'solvent_reference_item_id': self.solvent_reference_item_id,
            'extra_solvent_reference_item_ids': list(
                self.extra_solvent_reference_item_ids),
            # Serialized as a list (JSON object keys can't be null) of
            # {fraction: <label|null>, result: {...}}.
            'fraction_results': [
                {'fraction': frac, 'result': res.to_dict()}
                for frac, res in self.fraction_results.items()],
            'working': dict(self.working),
            'committed': dict(self.committed),
            'working_tags': _tags_to_json(self.working_tags),
            'committed_tags': _tags_to_json(self.committed_tags),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Sample':
        """A stored sample. A field outside `core.sample.SAMPLE_FIELDS`, or a tag this
        build cannot read, refuses it (ValueError), never half-read."""
        fr = {entry['fraction']: SampleResult.from_dict(entry['result'])
              for entry in d.get('fraction_results', [])}
        fr.setdefault(None, SampleResult())   # always have the default slot
        sid = d['sample_id']
        working, working_tags = _load_tier(d.get('working'), d.get('working_tags'),
                                           SAMPLE_FIELDS, sid)
        committed, committed_tags = _load_tier(d.get('committed'), d.get('committed_tags'),
                                               SAMPLE_FIELDS, sid)
        return cls(
            sample_id=sid,
            dls_item_ids=list(d.get('dls_item_ids', [])),
            sls_item_ids=list(d.get('sls_item_ids', [])),
            solvent_reference_item_id=d.get('solvent_reference_item_id'),
            extra_solvent_reference_item_ids=list(
                d.get('extra_solvent_reference_item_ids', [])),
            fraction_results=fr,
            working=working, committed=committed,
            working_tags=working_tags, committed_tags=committed_tags,
        )


def sample_group_key(polymer_name: Optional[str], solvent_name: Optional[str],
                     temperature_K: Optional[float], wavelength_nm: Optional[float]
                     ) -> Tuple[str, str, Optional[float], Optional[float]]:
    """The identity two samples, or a file and a sample, are compared by.

    THE one identity predicate for a load's join and for an identity edit that collides
    with another sample (`Workspace.matching_samples`). Combination doctrine
    (core/data_models.py): membership never by itself licenses combining measurements in
    one fit -- that is the doctrine's two rules, at the consumers.

    Concentration and angle are deliberately excluded -- they are the axes within
    a sample. Temperature is bucketed so floating-point noise (and thermometer
    noise) does not split a sample, while genuinely different set points
    (35 vs 50 C) still separate. The wavelength is identity because a sample is one
    material measured at one wavelength, compared through
    `core.data_models.round_wavelength_for_identity`, so runs at two stated wavelengths
    are two samples.

    FIELD SET vs core.data_models.make_sample_key: this key drops concentration
    on purpose (a Zimm ladder is ONE sample), while the SampleKey keeps it
    because it identifies a measurement; and this key carries the wavelength, which the
    SampleKey leaves out because it associates DLS and SLS of one material across
    samples whose wavelengths differ. Both divergences are intentional.
    NORMALIZATION, by contrast, must be identical -- both name fields go through
    casefold_identity_name and the temperature through
    round_temperature_for_identity, the same two functions make_sample_key calls.
    They used to disagree (this side lowercased the polymer name the SampleKey
    preserved, and bucketed temperature at 0.01 K against the SampleKey's six
    significant figures), so the workspace would group measurements that
    analysis/dls/angular.py then rejected as "not the same sample identity".
    Do not reintroduce a normalization here that make_sample_key does not share.

    A missing name compares as '' and a missing temperature or wavelength as None, so two
    runs whose files state no identity compare equal. Equal blanks are no evidence that two
    runs are one material at one wavelength, so a load or an identity edit groups two
    samples by this key only where it is full (`identity_is_full`). The key is idempotent:
    a key passed back in returns itself.
    """
    poly = casefold_identity_name(polymer_name or '')
    solv = casefold_identity_name(solvent_name or '')
    temp = (None if temperature_K is None
            else round_temperature_for_identity(temperature_K))
    lam = (None if wavelength_nm is None
           else round_wavelength_for_identity(wavelength_nm))
    return (poly, solv, temp, lam)


def identity_is_full(identity: Sequence[Any]) -> bool:
    """Whether an identity states all four of its fields: a polymer and a solvent name
    that are not blank, a temperature and a wavelength.

    `identity` is ``(polymer_name, solvent_name, temperature_K, wavelength_nm)``, or the
    key `sample_group_key` makes of it, and the answer is read off that key, so what counts
    as stated and what the join compares are one computation: a name of spaces is blank,
    as the key strips it to ''.

    A load joins an earlier sample only on a full identity, and an identity edit merges two
    samples only onto a full one (`Workspace.samples_a_load_may_join`,
    `Controller._commit_merges`). A partial identity, a blank compared with a blank, is no
    evidence that two runs are one material at one wavelength, so runs that share one group
    only when they were loaded together."""
    poly, solv, temp, lam = sample_group_key(*identity)
    return poly != '' and solv != '' and temp is not None and lam is not None


@dataclass
class LoadScope:
    """One load: one press of a load button, over every file its dialog selected
    (`app.loading.load_dls_files`, `load_sls_files`), which hands the one scope to each
    `Controller.add_loaded` call it makes. `made` holds the samples the load has made so
    far; a run whose identity is partial joins only one of them
    (`Workspace.samples_a_load_may_join`). It ends with its load and is never saved."""

    made: set = field(default_factory=set)


# ===========================================================================
# Merging two samples: results and properties follow the sample
# ===========================================================================

# Provenance-tier precedence when a merge puts two results into one slot
# (higher rank wins its quantity; an unknown tier ranks lowest, fail-safe).
_TIER_RANK = {'computed': 0, 'picked': 1, 'user': 2}


@dataclass
class MergeLoss:
    """One stored value a merge of two samples would drop -- an ask-worthy custody event.

    Computed by `Workspace.plan_merge` so an interactive caller can ask BEFORE the
    mutating call -- dialogs guard the custody of stored values (the combination
    doctrine, core/data_models.py) -- and `Workspace.merge_samples` then performs exactly
    the resolution previewed: one computation behind the ask and the act. `kind` is:

    * 'merge' -- a deliberate-tier ('user'/'picked') result of one sample loses its slot
      to the other's (`quantity` 'mw' | 'rg' | 'a2' | 'rh'; `tier` its tier; or 'calibration'
      for a sample's own calibration, whose `value` and `kept_value` are its k_c or the words
      that say it cannot be computed);
    * 'move' -- a deliberate-tier result of the source lands on the target with nothing
      dropped (`kept_sample_id` the target): asked about, because no gesture puts its
      attribution back;
    * 'property' -- a committed sample field the target HOLDS (a value, or a tag on a
      blank: a field the user cleared) keeps the target's, and a source value that
      differs is dropped (`quantity` the field name, `value` the source's value, `tier`
      the origin of its tag, None where it had none; the `kept_*` fields the target's,
      `kept_value` None for a cleared blank). A field the target does not hold takes the
      source's, which is no loss (`_merge_entity`).
    """
    sample_id: str                        # whose value is dropped
    fraction: Optional[str]
    quantity: str                         # a result quantity, or a sample field
    value: Any
    tier: Optional[str]                   # a result's tier, or a field tag's origin
    label: str
    kind: str                             # 'merge' | 'move' | 'property'
    kept_sample_id: Optional[str] = None  # whose value survives
    kept_value: Any = None
    kept_tier: Optional[str] = None


@dataclass
class MergePlan:
    """What merging one sample into another would drop: every `MergeLoss`, in the order
    the merge meets them (the results by fraction and quantity, then the sample's fields
    in `core.sample.SAMPLE_FIELDS` order)."""
    losses: List[MergeLoss] = field(default_factory=list)


def _is_default_result(r: SampleResult) -> bool:
    """True when a SampleResult holds nothing worth preserving (all defaults)."""
    return asdict(r) == asdict(SampleResult())


def absent(value) -> bool:
    """True when a stored result value carries no number: ``None`` OR a non-finite
    float. The value fields are NaN-capable (``run_zimm`` stores ``res.rg_nm``
    unconditionally, and a non-positive angular slope makes it NaN), so a guard
    spelled ``is None`` would be sized to a narrower object than the field it
    protects: a NaN read as PRESENT would tie at tier 'computed', the target would
    win, and the vanishing sample's real Rg would be dropped silently. One
    predicate for the merge and the two loss enumerations, so the ask and the act
    agree on what a value is."""
    if value is None:
        return True
    return isinstance(value, float) and not math.isfinite(value)


def _quantity_fields(quantity: str) -> List[str]:
    """Every SampleResult field belonging to one quantity: its value field, the
    whole `<q>_*` family, and Mw's bare scale flags. By reflection, so a
    field added later cannot be left behind by a merge."""
    mine = [f.name for f in fields(SampleResult)
            if f.name == RESULT_VALUE_FIELDS[quantity]
            or f.name.startswith(quantity + '_')]
    if quantity == 'mw':
        mine.extend(MW_BARE_SCALE_FLAGS)   # the unprefixed scale flags
    return mine


def _merge_fraction_results(dst: Dict[Optional[str], SampleResult],
                            src: Dict[Optional[str], SampleResult],
                            dst_sid: str, src_sid: str,
                            losses: Optional[List[MergeLoss]] = None) -> None:
    """Merge a vanished sample's results INTO a target dict, per quantity, by
    provenance tier: user > picked > computed, and the TARGET wins a tie (the
    surviving sample's value is kept). Every
    deliberate-tier drop is appended to `losses` when given, so the planning
    pass and the applying pass describe the same outcome by construction."""
    for frac, s_res in src.items():
        d_res = dst.get(frac)
        if d_res is None or _is_default_result(d_res):
            dst[frac] = s_res
            continue
        if s_res is d_res or _is_default_result(s_res):
            continue
        for q in RESULT_QUANTITIES:
            s_val = getattr(s_res, RESULT_VALUE_FIELDS[q])
            if absent(s_val):
                continue
            d_val = getattr(d_res, RESULT_VALUE_FIELDS[q])
            s_tier = getattr(s_res, q + '_source')
            d_tier = getattr(d_res, q + '_source')
            src_wins = absent(d_val) or (_TIER_RANK.get(s_tier, 0)
                                          > _TIER_RANK.get(d_tier, 0))
            if losses is not None and not absent(d_val):
                loser_res, loser_sid = ((d_res, dst_sid) if src_wins
                                        else (s_res, src_sid))
                winner_res, winner_sid = ((s_res, src_sid) if src_wins
                                          else (d_res, dst_sid))
                if getattr(loser_res, q + '_source') in DELIBERATE_TIERS:
                    losses.append(MergeLoss(
                        sample_id=loser_sid, fraction=frac, quantity=q,
                        value=getattr(loser_res, RESULT_VALUE_FIELDS[q]),
                        tier=getattr(loser_res, q + '_source'),
                        label=getattr(loser_res, q + '_label'),
                        kind='merge', kept_sample_id=winner_sid,
                        kept_value=getattr(winner_res, RESULT_VALUE_FIELDS[q]),
                        kept_tier=getattr(winner_res, q + '_source')))
            if src_wins:
                moved = _quantity_fields(q)
                for f in moved:
                    setattr(d_res, f, getattr(s_res, f))
                # The notes about the moved fields move with them, as they stand.
                _drop_notes_about(d_res, moved)
                d_res.notes = tuple(d_res.notes) + tuple(
                    n for n in s_res.notes if set(n.about) & set(moved))


def _merge_entity(dst: 'Sample', src: 'Sample', dst_sid: str, src_sid: str,
                  losses: List[MergeLoss]) -> None:
    """Merge the source sample's fields INTO the target's, tier by tier, field by field
    (`core.sample.SAMPLE_FIELDS`), each value with its tag.

    A sample HOLDS a field when it has a value there or a tag on it: a blank the user
    cleared (`Tag('user')`, value None) is held, a field nobody filled is not. A field the
    target holds keeps the target's value and tag, the store family's direction (one
    sample holds one value), and a source value that differs from it appends a 'property'
    loss naming both; a source with no value there loses nothing. A field the target does
    not hold takes the source's value and tag, which is no loss. The working tier merges
    by the same rule and names no loss: a pending edit is not a stored value."""
    for values_of, tags_of, named in (('committed', 'committed_tags', True),
                                      ('working', 'working_tags', False)):
        d_vals, d_tags = getattr(dst, values_of), getattr(dst, tags_of)
        s_vals, s_tags = getattr(src, values_of), getattr(src, tags_of)
        for name in SAMPLE_FIELDS:
            s_val, d_val = s_vals.get(name), d_vals.get(name)
            if s_val is None and name not in s_tags:
                continue                              # the source holds nothing here
            if d_val is None and name not in d_tags:  # the target holds nothing here
                d_vals[name] = s_val
                if name in s_tags:
                    d_tags[name] = s_tags[name]
            elif named and s_val is not None and s_val != d_val:
                s_tag, d_tag = s_tags.get(name), d_tags.get(name)
                losses.append(MergeLoss(
                    sample_id=src_sid, fraction=None, quantity=name, value=s_val,
                    tier=None if s_tag is None else s_tag.origin, label='',
                    kind='property', kept_sample_id=dst_sid, kept_value=d_val,
                    kept_tier=None if d_tag is None else d_tag.origin))


def cross_wavelength_refusal(gesture: str, source: 'Sample',
                             target: 'Sample') -> Optional[str]:
    """Why moving runs of `source` into `target` (`gesture` 'move'), moving runs of
    `source` and of `target` together into one sample ('move together'), or merging
    `source` into `target` ('merge') is refused, or None when it is not.

    A sample is one material measured at one wavelength, and every run of it is composed
    with that wavelength, so a run measured at 633 nm put into a sample at 532 nm would
    become a 532 nm measurement it never was: a category error, refused. Only where both
    samples' committed wavelengths are stated and differ, by
    `core.data_models.round_wavelength_for_identity`: a sample with no wavelength may move
    into or merge with one that has one. `Workspace.move_runs` asks this of every pair of
    the samples a move involves, so runs at two stated wavelengths never land in one
    sample, one with no wavelength included. The message names both samples, both
    wavelengths and the way the two samples pair for rho, on Cross-Sample."""
    a, b = source.wavelength_nm, target.wavelength_nm
    if (a is None or b is None
            or round_wavelength_for_identity(a) == round_wavelength_for_identity(b)):
        return None
    first, second = sample_display_name(source), sample_display_name(target)
    if gesture == 'move together':
        what = f'move runs of {first} and {second} into one sample'
    else:
        act = ('move runs of' if gesture == 'move' else 'merge')
        what = f'{act} {first} into {second}'
    return (f'Cannot {what}: they were measured at two wavelengths '
            f'({float(a):g} nm and {float(b):g} nm). A sample is measured at one wavelength, '
            f'so a run at one cannot become a run at the other. Keep them '
            f'in two samples; Cross-Sample pairs them for ρ = Rg/Rh.')


# ===========================================================================
# The solvent blank a series is referenced against
# ===========================================================================

def resolve_series_blank(lm: LoadedMeasurement, params: Mapping[str, Any],
                         roster: Sequence[LoadedMeasurement],
                         sources: Sequence[Tuple[LoadedMeasurement, Mapping[str, Any]]] = ()
                         ) -> Tuple[Optional[LoadedMeasurement], str]:
    """The solvent blank the series `lm` is referenced against, and how it was chosen.

    The normative rule for every analysis that subtracts a blank from a series, and
    its one home: `Workspace.solvent_reference_for` resolves the sample as it stands,
    and a planned change resolves the roster and parameters it plans. `roster` is the
    sample's blanks, the reference slot first and then the extras in load order, less
    any about to be removed; `params` is the series' parameter set (committed for
    analysis, working for an uncommitted pick). `sources` is, for a replicate average,
    each of its recorded sources the sample still holds with that source's parameter set
    at the same tier, and empty for any other series. Returns `(blank, source)`, `source`
    one of 'user' / 'auto:sources' / 'auto:same-file' / 'auto:sample' / 'auto:average'
    (the family:method shape of the mean count rate's tag, computed on demand and never
    stored: no rule writes a pick or a slot); `(None, 'auto:sample')` when the roster is
    empty. Resolution order:

    1. The series' `solvent_blank_item_id`, when it names a blank on the roster other
       than the series itself ('user'). A stale id (its blank removed, or moved to
       another sample) is ignored and the automatic rules apply -- the number is never
       withheld for a dangling link, only re-paired and disclosed. A pick is the user's
       committed value, which no rule here writes or redirects.
    2. For a replicate average (`sources` not empty): each source resolved by this same
       rule over the same roster, with no sources of its own; when every one resolves to
       the same blank, that blank ('auto:sources'). While all its sources are in the
       sample, the average's excess is then the mean of theirs; once one has left, the
       ones that remain decide, and a removal that switches the average's blank is named
       before the act (`Controller.blank_switches_on_removal`). Where they resolve to
       different blanks, or to none,
       the rules below apply: an average has no file of its own, so rule 4 gives it the
       slot.
    3. The first blank on the roster sharing this series' `source_path`
       ('auto:same-file'). An acquisition that records its blank beside the data defines
       the pair; a session or a derived point with no source path skips this rule.
    4. The roster's first blank ('auto:sample'): the sample's single reference slot, or
       where that is being removed the first remaining blank, the way
       `Workspace.attach_run`'s slot rule refills it. It is the only rule a
       one-file-per-sample format ever reaches.

    The blank rule 3 or 4 finds is then passed through one more step: where it is a
    source of a replicate average of blanks on the roster (a roster member whose
    `derived_kind` is 'replicate_average' and whose `derived_from` holds that blank's
    id), the series is referenced against that average instead, the earliest on the
    roster where several hold it, the roster being in load order after its slot
    ('auto:average'). Rules 1 and 2 are never redirected, and no rule applies another
    beyond one level: a source in rule 2 is resolved without sources, and an average a
    blank is redirected to is not redirected again.
    """
    wanted = params.get('solvent_blank_item_id')
    if wanted and wanted != lm.item_id:
        for b in roster:
            if b.item_id == wanted:
                return b, 'user'
    if sources:
        found = {b.item_id if b is not None else None: b for b in (
            resolve_series_blank(src, src_params, roster)[0] for src, src_params in sources)}
        if len(found) == 1 and None not in found:
            return next(iter(found.values())), 'auto:sources'
    if lm.source_path is not None:
        for b in roster:
            if b.item_id != lm.item_id and b.source_path == lm.source_path:
                return _averaged_blank(b, roster, 'auto:same-file')
    return _averaged_blank(roster[0] if roster else None, roster, 'auto:sample')


def _averaged_blank(blank: Optional[LoadedMeasurement], roster: Sequence[LoadedMeasurement],
                    source: str) -> Tuple[Optional[LoadedMeasurement], str]:
    """`resolve_series_blank`'s last step for a blank an automatic rule found: the earliest
    replicate average on `roster` built from it, as 'auto:average', else the blank itself
    with the rule's own `source`."""
    if blank is not None:
        for b in roster:
            if (is_replicate_average(b)
                    and blank.item_id in (b.derived_from or ())):
                return b, 'auto:average'
    return blank, source


# ===========================================================================
# Workspace: the whole session state
# ===========================================================================

SESSION_FORMAT = 'ls_session'

# Design constraint (CLAUDE.md, "Sessions"): a
# schema change may refuse an older session with a message rather than migrate it; a save never
# overwrites or deletes a file the program did not create; a load never silently misreads a file.

# Bumped 1 -> 2 when the solvent vocabulary was deleted and temperature grouping widened to
# 0.1 K. Both change what sample_group_key returns, and sample_id values derived from it are
# written into the session file. A version-1 session is therefore REFUSED, not migrated:
# its ids encode key semantics this build no longer computes, and the WIDER 0.1 K bucket
# can merge two version-1 samples -- a lossy migration whose result merges (which stored
# value survives?) would be decided by code instead of the user who owns the values.
# Deliberately no migration or repair path: an unreadable version is refused whole.

# Bumped 2 -> 3 when the stored notes became `core.notes.Note` records (`note_to_json`),
# so a build that reads version 2 refuses a file whose notes it would misread.

# Bumped 3 -> 4 when a sample became the entity that stores its identity and properties
# once and every run names its sample (`LoadedMeasurement.sample_id`). A version-2 or -3
# run carries its sample's values on itself, one copy per run, and which copy to believe
# is a question code must not answer for the user, so such a file is refused whole with
# a report of what it held (`SessionRefused`, `session_report`), never migrated.

# Bumped 4 -> 5 when the calibration stopped storing its standard's wavelength, its k_c
# and the value of a library-tagged standard index: k_c and that index are computed at the
# wavelength of the SLS data the calibration serves, so a version-4 calibration, whose
# k_c was computed at a typed wavelength, cannot be read exactly. Such a file is refused
# whole with a report of what it held, never migrated.
SESSION_VERSION = 5
# The versions this build reads.
READABLE_SESSION_VERSIONS = (SESSION_VERSION,)
# The earlier versions refused with a report of what the file held, each with the clause
# its refusal's message gives: what a later version changed that the file cannot be read
# as.
_REFUSAL_REASONS = {
    2: "which stores each sample's values once",
    3: "which stores each sample's values once",
    4: ("whose calibration no longer stores its wavelength and k_c (k_c is computed at the "
        "wavelength the SLS data carry)"),
}
REPORTED_SESSION_VERSIONS = tuple(sorted(_REFUSAL_REASONS))


class SessionRefused(ValueError):
    """A session file this build refuses whole because an earlier build saved it, with a
    plain-text report of what it held (`report`, from `session_report`) for the user to
    rebuild the session from: the files to load again and the values to type again."""

    def __init__(self, message: str, report: str) -> None:
        super().__init__(message)
        self.report = report


def _report_value(value: Any) -> str:
    """One stored value as the refused-session report prints it: '(none)' for no value, a
    float at up to twelve significant figures (a typed value prints as it was typed), and
    anything else as its text."""
    if value is None:
        return '(none)'
    if isinstance(value, float):
        return format(value, '.12g')
    return str(value)


#: A run's own axes inside its sample, which every layout of the refused-session report prints
#: on the run's line.
_REPORT_RUN_AXES = ('concentration_g_per_mL', 'angle_deg')

#: The identity fields the refused-session report prints for each measurement, in order:
#: the sample's identity and the run's own axes, as an earlier build stored them on the run.
_REPORT_IDENTITY_FIELDS = IDENTITY_FIELDS + _REPORT_RUN_AXES


def _report_tag_source(tags: Any, name: str) -> Optional[str]:
    """The origin a version-4 record's stored tag names for `name` (`Tag.to_json`'s
    ``[origin, condition]``), or None where it stores no readable tag."""
    item = tags.get(name) if isinstance(tags, dict) else None
    if isinstance(item, list) and item and isinstance(item[0], str):
        return item[0]
    return None


def _report_fields(record: Mapping[str, Any], tags: Any, names: Iterable[str]) -> List[str]:
    """`name: value (source: origin)` for each of `names` a version-4 record committed a
    value for, the origin read off its stored tag (`_report_tag_source`)."""
    out = []
    for name in names:
        if record.get(name) is None:
            continue
        source = _report_tag_source(tags, name)
        out.append(f'{name}: {_report_value(record[name])}'
                   + (f' (source: {source})' if source else ''))
    return out


def _report_samples_v4(measurements: List[Dict[str, Any]],
                       samples: List[Dict[str, Any]]) -> List[str]:
    """The version-4 layout's measurements, each under the sample that stores its
    identity and properties once (`samples[].committed`, with their tags), the run
    naming its sample (`sample_id`): the sample's identity, on the line below the
    sample's other values, then each of its runs with its source path, kind and own
    axes (its concentration, and a DLS run's angle) and on the line below its other run fields
    (`core.sample.RUN_FIELDS`). A run whose sample the file does not hold is listed last,
    under '(no sample)'."""
    out = ['Samples and their runs:']
    by_sample: Dict[Any, List[Dict[str, Any]]] = {}
    for m in measurements:
        by_sample.setdefault(m.get('sample_id'), []).append(m)
    axes = _REPORT_RUN_AXES
    groups: List[Tuple[Any, Optional[Dict[str, Any]]]] = [
        (s.get('sample_id'), s) for s in samples]
    held = {sid for sid, _s in groups}
    groups += [(sid, None) for sid in by_sample if sid not in held]
    for sid, s in groups:
        if s is None:
            out.append('  (no sample):')
        else:
            committed = s.get('committed') or {}
            ident = ' · '.join(f'{k}: {_report_value(committed.get(k))}'
                               for k in IDENTITY_FIELDS)
            out.append(f'  {sid} · {ident}')
            values = _report_fields(committed, s.get('committed_tags'),
                                    SAMPLE_PROPERTY_FIELDS + ('name',))
            if values:
                out.append('    ' + ' · '.join(values))
        for m in by_sample.get(sid, ()):
            p = m.get('committed_params') or {}
            names = RUN_FIELDS.get(m.get('kind', ''), ())
            own = ''.join(f' · {k}: {_report_value(p.get(k))}' for k in axes if k in names)
            out.append(f"    {m.get('item_id')} ({m.get('kind')}) source: "
                       f"{_report_value(m.get('source_path'))}{own}")
            rest = _report_fields(p, m.get('committed_tags'),
                                  [n for n in names if n not in axes])
            if rest:
                out.append('      ' + ' · '.join(rest))
    if len(out) == 1:
        out.append('  (none)')
    return out


def session_report(payload: Mapping[str, Any]) -> str:
    """What a session file held, as plain text the user copies from to rebuild it.

    Read-only over the file's JSON as loaded: it never builds a workspace, and reads any
    version from 2 on. Up to version 3, where each run carried its sample's values, it
    lists each measurement's source path, kind and committed identity (polymer, solvent,
    temperature, wavelength, concentration, angle), and on the line below it every other
    run field of its kind it committed a value for (`core.sample.RUN_FIELDS`), with the
    source the run recorded for it, and later the sample-owned values the runs of each
    sample carried (`core.sample.SAMPLE_PROPERTY_FIELDS`, one line per distinct value with
    the runs that carried it, and the source a run recorded for it). From version 4,
    where a sample stores its identity and properties once and each run names its
    sample, it lists each sample's identity and values with its measurements under it
    (`_report_samples_v4`). Then each count-rate trace's source path and the measurement
    it was linked to; every stored sample result entered by hand (tier 'user'); and the
    calibrant point the file stored, the session's and any per-sample one. Fields print
    by their stored names, which carry their units."""
    measurements = [m for m in (payload.get('measurements') or ()) if isinstance(m, dict)]
    samples = [s for s in (payload.get('samples') or ()) if isinstance(s, dict)]
    by_id = {m.get('item_id'): m for m in measurements}
    out = [f"A version-{payload.get('version')} session, saved by an earlier build. "
           f"What it held:", '']
    per_sample = payload.get('version') not in (2, 3)
    if per_sample:
        out += _report_samples_v4(measurements, samples)
    else:
        out.append('Runs:')
    for m in (() if per_sample else measurements):
        p = m.get('committed_params') or {}
        ident = ' · '.join(f'{k}: {_report_value(p.get(k))}' for k in _REPORT_IDENTITY_FIELDS)
        out.append(f"  {m.get('item_id')} ({m.get('kind')}) source: "
                   f"{_report_value(m.get('source_path'))} · {ident}")
        owned = []
        for name in RUN_FIELDS.get(m.get('kind', ''), ()):
            if name in _REPORT_IDENTITY_FIELDS or p.get(name) is None:
                continue
            source = p.get(f'{name}_source')
            owned.append(f'{name}: {_report_value(p[name])}'
                         + (f' (source: {source})' if source else ''))
        if owned:
            out.append('    ' + ' · '.join(owned))
    if not measurements and not per_sample:
        out.append('  (none)')

    out += ['', 'Count-rate traces:']
    traces = [t for t in (payload.get('traces') or ()) if isinstance(t, dict)]
    for t in traces:
        out.append(f"  {t.get('trace_id')} source: {_report_value(t.get('source_path'))} · "
                   f"linked to: {_report_value(t.get('measurement_id'))}")
    if not traces:
        out.append('  (none)')

    if not per_sample:
        out += ['', 'Sample values carried by the runs, by sample:']
        groups: List[Tuple[str, List[str]]] = []
        listed = set()
        for s in samples:
            members = [str(i) for i in (list(s.get('dls_item_ids') or ())
                                        + list(s.get('sls_item_ids') or ())
                                        + [s.get('solvent_reference_item_id')]
                                        + list(s.get('extra_solvent_reference_item_ids') or ()))
                       if i is not None]
            groups.append((str(s.get('sample_id')), members))
            listed.update(members)
        rest = [str(i) for i in by_id if i is not None and i not in listed]
        if rest:
            groups.append(('(no sample)', rest))
        any_value = False
        for sid, members in groups:
            lines: Dict[Tuple[str, str, Optional[str]], List[str]] = {}
            for iid in members:
                p = (by_id.get(iid) or {}).get('committed_params') or {}
                for name in SAMPLE_PROPERTY_FIELDS:
                    if p.get(name) is None:
                        continue
                    source = p.get(f'{name}_source')
                    lines.setdefault((name, _report_value(p[name]), source), []).append(iid)
            if lines:
                any_value = True
                out.append(f'  {sid}:')
                for (name, text, source), runs in lines.items():
                    origin = f' (source: {source})' if source else ''
                    out.append(f"    {name}: {text}{origin} · runs {', '.join(runs)}")
        if not any_value:
            out.append('  (none)')

    out += ['', 'Results entered by hand:']
    any_user = False
    for s in samples:
        entries = s.get('fraction_results')
        if entries is None and isinstance(s.get('result'), dict):
            entries = [{'fraction': None, 'result': s['result']}]
        for entry in entries or ():
            res = (entry or {}).get('result') or {}
            for q in RESULT_QUANTITIES:
                value = res.get(RESULT_VALUE_FIELDS[q])
                if res.get(f'{q}_source') != 'user' or absent(value):
                    continue
                any_user = True
                label = res.get(f'{q}_label') or ''
                out.append(f"  {s.get('sample_id')} · fraction "
                           f"{_report_value(entry.get('fraction'))} · "
                           f"{RESULT_VALUE_FIELDS[q]}: {_report_value(value)}"
                           + (f' · label: {label}' if label else ''))
    if not any_user:
        out.append('  (none)')

    out += ['', 'Calibrant point:']
    calibration = payload.get('calibration')
    if isinstance(calibration, dict) and calibration:
        out += [f'  {k}: {_report_value(v)}' for k, v in calibration.items()]
    else:
        out.append('  (none)')
    per_sample = payload.get('sample_calibrations')
    if isinstance(per_sample, dict) and per_sample:
        out += ['', 'Per-sample calibrant points:']
        for sid, block in per_sample.items():
            out.append(f'  {sid}:')
            if isinstance(block, dict):
                out += [f'    {k}: {_report_value(v)}' for k, v in block.items()]
    return '\n'.join(out)


def _field_view(name: str, committed: Mapping[str, Any], working: Mapping[str, Any],
                committed_tags: Mapping[str, Tag], working_tags: Mapping[str, Tag],
                offers: Iterable[Offer] = ()) -> FieldView:
    """One stored field's `core.sample.FieldView`, from a record's two tiers and tags."""
    return FieldView(value=committed.get(name), working=working.get(name),
                     tag=committed_tags.get(name), working_tag=working_tags.get(name),
                     pending=working.get(name) != committed.get(name),
                     offers=tuple(offers))


def _supplied_view(stored: FieldView,
                   supplied: Mapping[str, Tuple[Optional[LibraryValue], Tuple[Any, ...]]]
                   ) -> FieldView:
    """`stored`, a field the solvent library may supply, as a surface shows it: in each
    tier (`COMPOSED_TIERS`) whose solvent the library supplies, the library's value
    (`library_supplied_value`) tagged ``Tag('library', condition)``, the condition it was
    evaluated at; in a tier whose solvent it does not supply, the stored value and tag.
    `supplied` maps each tier to its `(library value or None, condition)`. `stored` itself
    where neither tier is the library's, else the shown view carrying it
    (`core.sample.FieldView.stored`)."""
    (committed, committed_at), (working, working_at) = (supplied['committed'],
                                                        supplied['working'])
    if committed is None and working is None:
        return stored
    value, tag = ((stored.value, stored.tag) if committed is None
                  else (committed.value, Tag('library', committed_at)))
    shown, shown_tag = ((stored.working, stored.working_tag) if working is None
                        else (working.value, Tag('library', working_at)))
    return FieldView(value=value, working=shown, tag=tag, working_tag=shown_tag,
                     pending=shown != value, offers=stored.offers, stored=stored)


def _library_viscosity_view(sample: Optional['Sample'], stored: FieldView,
                            temperature_K: Mapping[str, Optional[float]]) -> FieldView:
    """The sample's viscosity as a surface shows it (`_supplied_view`), each tier's
    library value evaluated at `temperature_K[tier]`; `stored` for no sample."""
    supplied = {}
    for tier in COMPOSED_TIERS:
        solvent = _sample_tier(sample, tier)[0].get('solvent_name')
        supplied[tier] = (
            library_supplied_value('viscosity_Pa_s', sample, temperature_K[tier], tier=tier),
            sample_condition(solvent, temperature_K[tier]))
    return _supplied_view(stored, supplied)


def _library_index_view(run: 'LoadedMeasurement', sample: Optional['Sample'],
                        stored: FieldView) -> FieldView:
    """`run`'s solvent index as a surface shows it (`_supplied_view`), each tier's library
    value evaluated at the run's composed temperature in that tier and its sample's
    wavelength, as `composed_solvent_index` composes it."""
    supplied = {}
    for tier in COMPOSED_TIERS:
        entity = _sample_tier(sample, tier)[0]
        temperature_K = _composed_temperature_K(run, sample, tier=tier)
        supplied[tier] = (
            library_supplied_value('solvent_refractive_index', sample, temperature_K,
                                   tier=tier),
            run_condition(entity.get('solvent_name'), temperature_K,
                          entity.get('wavelength_nm')))
    return _supplied_view(stored, supplied)


@dataclass
class Workspace:
    """Holds every loaded run, the samples they belong to, the count-rate traces and the
    durable Summary rows.

    Every run names its sample (`LoadedMeasurement.sample_id`) and every sample lists its
    runs in its slots; the primitives below keep the two in step, and a session in which
    they disagree is refused. Membership changes only by a primitive: a run joins a sample
    when it is attached (`attach_run`), moves only when moved (`move_runs`), and two
    samples become one only when merged (`merge_samples`). Nothing regroups on its own.
    """
    measurements: Dict[str, LoadedMeasurement] = field(default_factory=dict)
    samples: Dict[str, Sample] = field(default_factory=dict)
    traces: Dict[str, LoadedTrace] = field(default_factory=dict)
    # DLS Summary-tab snapshot store (durable display scalars; see the row
    # dataclasses above). Added as additive, absent-tolerant fields under session
    # version 1 -- they round-trip through the session JSON but never block an old
    # session that predates them from loading.
    dls_result_rows: Dict[str, 'MeasurementResultRow'] = field(default_factory=dict)
    sample_rh_rows: Dict[str, 'SampleRhRow'] = field(default_factory=dict)
    _counter: int = 0

    # ---- adding measurements ----
    def add_measurement(self, loaded: LoadedMeasurement) -> str:
        self.measurements[loaded.item_id] = loaded
        return loaded.item_id

    def add_trace(self, trace: LoadedTrace) -> str:
        """Register an intensity trace (kept separate from the measurements)."""
        self.traces[trace.trace_id] = trace
        return trace.trace_id

    def remove_trace(self, trace_id: str) -> Optional[LoadedTrace]:
        """Drop one trace, returning it (or None if it was not there)."""
        return self.traces.pop(trace_id, None)

    def traces_for_measurement(self, item_id: str) -> List[LoadedTrace]:
        """Every trace whose measurement_id back-references `item_id`.

        A linear scan rather than a maintained reverse index: the trace store holds
        a handful of items, and a second copy of the link would be one more thing
        that can disagree with the first.
        """
        return [t for t in self.traces.values() if t.measurement_id == item_id]

    def set_trace_link(self, trace_id: str, item_id: Optional[str]) -> None:
        """Point a trace at a DLS measurement, or detach it (item_id=None).

        Raises KeyError for an unknown trace_id. The CALLER validates `item_id` --
        the controller does, since only it knows which items are DLS measurements.
        """
        self.traces[trace_id].measurement_id = item_id

    def remove_traces_of(self, item_id: str) -> List[str]:
        """Delete every trace linked to `item_id`, returning the ids removed.

        Removing a measurement CASCADES to the count-rate traces attached to it,
        rather than leaving them behind as standalone. The user-facing confirm names
        the count before this runs.
        """
        removed = [t.trace_id for t in self.traces_for_measurement(item_id)]
        for tid in removed:
            self.traces.pop(tid, None)
        return removed

    def remove_measurement(self, item_id: str) -> Optional[str]:
        """Drop a run and every count-rate trace linked to it. A sample the removal leaves
        with no run is deleted with it (a sample a MOVE empties persists, `move_runs`);
        returns that sample's id, else None, so the caller can purge what it keeps per
        sample. The sample's slots are re-filled by the slot rule (`attach_run`)."""
        lm = self.measurements.pop(item_id, None)
        self.remove_traces_of(item_id)
        emptied = None
        sid = None if lm is None else lm.sample_id
        if sid in self.samples:
            self._reslot(sid)
            if not self.samples[sid].member_item_ids():
                del self.samples[sid]
                emptied = sid
        self.prune_result_rows(set(self.measurements))
        self.refresh_name_discriminators()
        return emptied

    def remove_sample(self, sample_id: str) -> List[str]:
        """Delete a sample, empty or not, with every run it holds and their traces;
        returns the ids of the runs removed. Raises KeyError for an unknown sample."""
        if sample_id not in self.samples:
            raise KeyError(f'No sample {sample_id!r}.')
        removed = [iid for iid, lm in self.measurements.items()
                   if lm.sample_id == sample_id]
        for iid in removed:
            del self.measurements[iid]
            self.remove_traces_of(iid)
        del self.samples[sample_id]
        self.prune_result_rows(set(self.measurements))
        self.refresh_name_discriminators()
        return removed

    def new_item_id(self, prefix: str = 'm') -> str:
        self._counter += 1
        return f'{prefix}{self._counter:04d}'

    def new_sample_id(self) -> str:
        """A fresh, opaque sample id from the shared counter ('s0007'): unique for the
        life of the session file, since the counter is saved with it and never reused."""
        return self.new_item_id(prefix='s')

    # ---- composing a run with its sample ----
    def build(self, item_id: str) -> Any:
        """The engine's measurement object for one run, composed with its sample
        (`LoadedMeasurement.build`). Raises KeyError for an unknown run or one in no
        sample of this workspace."""
        lm = self.measurements[item_id]
        sample = self.samples.get(lm.sample_id) if lm.sample_id is not None else None
        if sample is None:
            raise KeyError(f'{item_id} belongs to no sample in this workspace.')
        return lm.build(sample)

    # ---- grouping: join, mint, attach, move, merge ----
    def matching_samples(self, identity: Sequence[Any]) -> List[str]:
        """The samples whose COMMITTED identity equals `identity`, in creation order.

        `identity` is ``(polymer_name, solvent_name, temperature_K, wavelength_nm)``,
        compared by `sample_group_key` (which a key passed in returns unchanged), so names
        compare caselessly, temperatures and wavelengths by their buckets, and a missing
        temperature or wavelength equals a missing one."""
        want = sample_group_key(*identity)
        return [sid for sid, s in self.samples.items()
                if sample_group_key(s.polymer_name, s.solvent_name, s.temperature_K,
                                    s.wavelength_nm) == want]

    def samples_a_load_may_join(self, identity: Sequence[Any],
                                load: Optional[LoadScope]) -> List[str]:
        """The samples a loaded run stating `identity` may join, in creation order: those
        whose committed identity matches (`matching_samples`), and of them, when the
        identity is partial (`identity_is_full`), only the ones `load` made. A load groups
        only by what its files state: runs loaded together that state the same partial
        identity stay together, and a later load joins an earlier sample only on a full
        stated identity. `load` None is a load of one run, which has made nothing."""
        candidates = self.matching_samples(identity)
        if identity_is_full(identity):
            return candidates
        made = set() if load is None else load.made
        return [sid for sid in candidates if sid in made]

    def mint_sample(self, fields: Optional[Mapping[str, Any]] = None,
                    tags: Optional[Mapping[str, Tag]] = None) -> str:
        """Make a new sample with `fields` (keys from `core.sample.SAMPLE_FIELDS`) and
        their `tags` in the working and the committed tier, and return its fresh id. It
        holds no run until one is attached. Raises KeyError for a field a sample does not
        store and ValueError for a tag outside its field's vocabulary."""
        fields = dict(fields or {})
        tags = dict(tags or {})
        for name in list(fields) + list(tags):
            if name not in SAMPLE_FIELDS:
                raise KeyError(f'{name!r} is not a sample field.')
        for name, tag in tags.items():
            check_tag(name, tag)
        sid = self.new_sample_id()
        self.samples[sid] = Sample(sample_id=sid, working=dict(fields),
                                   committed=dict(fields), working_tags=dict(tags),
                                   committed_tags=dict(tags))
        self.refresh_name_discriminators()
        return sid

    def attach_run(self, lm: LoadedMeasurement, sample_id: str) -> None:
        """Register a run in the workspace as a member of `sample_id`.

        The run's parameters must be its kind's run fields (`core.sample.RUN_FIELDS`), its
        tags readable (`core.sample.check_tag`) and its records known
        (`core.sample.RECORD_KEYS`): a sample's identity or property never rides on a run.
        Raises KeyError for an unknown sample or an out-of-roster field, ValueError for a
        bad tag, a record this build does not know, or an item id another run holds.

        The slot rule, which every membership change applies (`_reslot`): a DLS run joins
        the DLS ids; an SLS series whose committed concentration is 0 takes the reference
        slot when it is the sample's first in load order, and is parked as an extra
        otherwise; any other SLS series joins the SLS ids. Each list is in load order.
        """
        if sample_id not in self.samples:
            raise KeyError(f'No sample {sample_id!r}.')
        existing = self.measurements.get(lm.item_id)
        if existing is not None and existing is not lm:
            raise ValueError(f'{lm.item_id} is already the id of another run.')
        roster = RUN_FIELDS.get(lm.kind)
        if roster is None:
            raise ValueError(f'Unknown run kind {lm.kind!r}.')
        for name in (set(lm.working_params) | set(lm.committed_params)
                     | set(lm.working_tags) | set(lm.committed_tags)):
            if name not in roster:
                raise KeyError(f'{name!r} is not a {lm.kind} run field.')
        for tags in (lm.working_tags, lm.committed_tags):
            for name, tag in tags.items():
                check_tag(name, tag)
        unknown = sorted(set(lm.records) - RECORD_KEYS)
        if unknown:
            raise ValueError(f'{lm.item_id}: records this build does not know: {unknown}.')
        previous = lm.sample_id
        lm.sample_id = sample_id
        self.measurements[lm.item_id] = lm
        if previous is not None and previous != sample_id and previous in self.samples:
            self._reslot(previous)
        self._reslot(sample_id)
        self.refresh_name_discriminators()

    def reslot_run(self, item_id: str) -> None:
        """Re-apply the slot rule (`attach_run`) to the sample holding `item_id`, after
        its committed concentration changed."""
        sid = self.measurements[item_id].sample_id
        if sid in self.samples:
            self._reslot(sid)

    def _reslot(self, sample_id: str) -> None:
        """Rebuild one sample's slots from the runs naming it, in load order, by the slot
        rule `attach_run` states: the one computation behind every placement."""
        s = self.samples[sample_id]
        s.dls_item_ids.clear()
        s.sls_item_ids.clear()
        s.extra_solvent_reference_item_ids.clear()
        s.solvent_reference_item_id = None
        for item_id, lm in self.measurements.items():
            if lm.sample_id != sample_id:
                continue
            if lm.kind == 'dls':
                s.dls_item_ids.append(item_id)
                continue
            conc = lm.committed_params.get('concentration_g_per_mL')
            if conc is not None and conc == 0:
                if s.solvent_reference_item_id is None:
                    s.solvent_reference_item_id = item_id
                else:
                    s.extra_solvent_reference_item_ids.append(item_id)
            else:
                s.sls_item_ids.append(item_id)

    def move_runs(self, item_ids: Iterable[str], sample_id: str) -> None:
        """Move runs into `sample_id`. Nothing moves with them: a run takes its new
        sample's identity and properties when it is next composed. A sample the move
        empties persists (its runs can be moved back; `remove_sample` deletes it). Raises
        KeyError for an unknown run or sample, and ValueError, before anything moves, for
        a run whose sample is at another stated wavelength than `sample_id`'s or than
        another moved run's sample (`cross_wavelength_refusal`): runs at two stated
        wavelengths never land in one sample, one with no wavelength included."""
        ids = list(item_ids)
        if sample_id not in self.samples:
            raise KeyError(f'No sample {sample_id!r}.')
        for iid in ids:
            if iid not in self.measurements:
                raise KeyError(f'No run {iid!r}.')
        target = self.samples[sample_id]
        held = dict.fromkeys(self.measurements[iid].sample_id for iid in ids)
        sources = [self.samples[sid] for sid in held
                   if sid is not None and sid != sample_id and sid in self.samples]
        for source in sources:
            refusal = cross_wavelength_refusal('move', source, target)
            if refusal is not None:
                raise ValueError(refusal)
        for k, source in enumerate(sources):
            for earlier in sources[:k]:
                refusal = cross_wavelength_refusal('move together', earlier, source)
                if refusal is not None:
                    raise ValueError(refusal)
        touched = {sample_id}
        for iid in ids:
            lm = self.measurements[iid]
            if lm.sample_id is not None:
                touched.add(lm.sample_id)
            lm.sample_id = sample_id
        for sid in touched:
            if sid in self.samples:
                self._reslot(sid)
        self.refresh_name_discriminators()

    def plan_merge(self, source: str, target: str) -> MergePlan:
        """What `merge_samples(source, target)` would drop, computed WITHOUT mutating
        anything: the same computation over copies, so the ask and the act agree."""
        return self._merge(source, target, apply=False)

    def merge_samples(self, source: str, target: str) -> MergePlan:
        """Merge sample `source` into `target`, and delete `source`; returns the losses
        `plan_merge` previewed.

        The source's runs move to the target, placed by the slot rule (`attach_run`).
        The stored results merge per quantity by tier, user > picked > computed, the
        target winning a tie (`_merge_fraction_results`). The durable Table-2 rows follow
        the sample, a colliding row keeping the target's: rows carry no tier and a Run
        recomputes them, so the ask names stored results only. The sample's fields merge
        target-wins, each with its tag (`_merge_entity`). Raises KeyError for an unknown
        sample, and ValueError when `source` is `target` or the two are at two stated
        wavelengths (`cross_wavelength_refusal`); `plan_merge` raises alike, so the ask
        and the act refuse together."""
        return self._merge(source, target, apply=True)

    def _merge(self, source: str, target: str, *, apply: bool) -> MergePlan:
        if source == target:
            raise ValueError(f'A sample is not merged into itself ({source!r}).')
        src, dst = self.samples[source], self.samples[target]
        refusal = cross_wavelength_refusal('merge', src, dst)
        if refusal is not None:
            raise ValueError(refusal)
        if not apply:
            src, dst = copy.deepcopy(src), copy.deepcopy(dst)
        losses: List[MergeLoss] = []
        _merge_fraction_results(dst.fraction_results, src.fraction_results,
                                target, source, losses)
        # A deliberate-tier value of the source MOVES onto the target even where nothing
        # collides: the acquisition is asked about, since no gesture puts its attribution
        # back. A slot a 'merge' entry already names is skipped, one line per quantity.
        covered = {(x.fraction, x.quantity) for x in losses}
        for frac, r in src.fraction_results.items():
            for q in RESULT_QUANTITIES:
                val = getattr(r, RESULT_VALUE_FIELDS[q])
                tier = getattr(r, q + '_source')
                if not absent(val) and tier in DELIBERATE_TIERS and (frac, q) not in covered:
                    losses.append(MergeLoss(
                        sample_id=source, fraction=frac, quantity=q, value=val, tier=tier,
                        label=getattr(r, q + '_label'), kind='move', kept_sample_id=target))
        _merge_entity(dst, src, target, source, losses)
        if apply:
            for lm in self.measurements.values():
                if lm.sample_id == source:
                    lm.sample_id = target
            del self.samples[source]
            self._reslot(target)
            for k in list(self.sample_rh_rows):
                row = self.sample_rh_rows[k]
                if row.sample_id != source:
                    continue
                del self.sample_rh_rows[k]
                nk = self._sample_row_key(target, row.source_kind, row.source_set)
                if nk not in self.sample_rh_rows:
                    row.sample_id = target
                    self.sample_rh_rows[nk] = row
            self.prune_result_rows(set(self.measurements))
            self.refresh_name_discriminators()
        return MergePlan(losses=losses)

    # ---- the working tier: edits, Clear all, commit and discard ----
    def set_sample_field(self, sample_id: str, field: str, value: Any, tag: Tag) -> None:
        """Write one sample field's WORKING value with its tag. Raises KeyError for a
        field a sample does not store and ValueError for a tag outside its vocabulary."""
        s = self.samples[sample_id]
        if field not in SAMPLE_FIELDS:
            raise KeyError(f'{field!r} is not a sample field.')
        check_tag(field, tag)
        s.working[field] = value
        s.working_tags[field] = tag

    def set_run_field(self, item_id: str, field: str, value: Any, tag: Tag) -> None:
        """Write one run field's WORKING value with its tag. Raises KeyError for a field
        the run's kind does not store and ValueError for a tag outside its vocabulary."""
        lm = self.measurements[item_id]
        if field not in RUN_FIELDS[lm.kind]:
            raise KeyError(f'{field!r} is not a {lm.kind} run field.')
        check_tag(field, tag)
        lm.working_params[field] = value
        lm.working_tags[field] = tag

    def clear_sample(self, sample_id: str) -> None:
        """Blank the sample's six properties in the working tier, each tagged
        `Tag('user')` so the blank reads as the user's; its identity and name stay."""
        s = self.samples[sample_id]
        for name in SAMPLE_PROPERTY_FIELDS:
            s.working[name] = None
            s.working_tags[name] = Tag('user')

    def commit(self) -> None:
        """Adopt every run's and every sample's working values and tags as committed. A
        run whose committed concentration changes is re-slotted (`attach_run`'s rule)."""
        moved = set()
        for lm in self.measurements.values():
            before = lm.committed_params.get('concentration_g_per_mL')
            lm.commit()
            if lm.committed_params.get('concentration_g_per_mL') != before:
                moved.add(lm.sample_id)
        for s in self.samples.values():
            s.commit()
        for sid in moved:
            if sid in self.samples:
                self._reslot(sid)
        self.refresh_name_discriminators()

    def discard(self) -> None:
        """Restore every run's and every sample's working values and tags from committed."""
        for lm in self.measurements.values():
            lm.revert()
        for s in self.samples.values():
            s.revert()

    # ---- what a file offered, and the read-only views ----
    def sample_offers(self, sample_id: str, field: str) -> List[Offer]:
        """The values the files of this sample's runs stated for `field`
        (`core.sample.SAMPLE_OFFERS_KEY` records), where the condition each file stated
        matches the sample's WORKING condition (`core.sample.condition_matches`): a stated
        solvent by its identity name, a stated temperature by its bucket; a file that
        stated no solvent, or no temperature, is listed whatever the sample's. In member
        order. Raises KeyError for a field a sample does not store."""
        if field not in SAMPLE_FIELDS:
            raise KeyError(f'{field!r} is not a sample field.')
        s = self.samples[sample_id]
        want = sample_condition(s.working.get('solvent_name'), s.working.get('temperature_K'))
        out: List[Offer] = []
        for iid in s.member_item_ids():
            lm = self.measurements.get(iid)
            if lm is None:
                continue
            for rec in lm.records.get(SAMPLE_OFFERS_KEY) or ():
                if rec.get('field') != field:
                    continue
                cond = rec.get('condition')
                if not condition_matches(cond, want):
                    continue
                out.append(Offer(item_id=iid, field=field, value=rec.get('value'),
                                 condition=None if cond is None else tuple(cond)))
        return out

    def sample_view(self, sample_id: str) -> SampleView:
        """A frozen view of one sample's fields (`core.sample.SampleView`), each property
        field with its offers (`sample_offers`). Where the solvent library supplies the
        viscosity (`core.sample.library_supplies`), the viscosity shows the library's value
        at the sample's nominal temperature, its stored value kept beside it
        (`core.sample.FieldView`); a run measured at its own temperature composes the
        library's value at that temperature (`library_supply`)."""
        s = self.samples[sample_id]
        views = {name: _field_view(name, s.committed, s.working, s.committed_tags,
                                   s.working_tags,
                                   self.sample_offers(sample_id, name)
                                   if name in SAMPLE_PROPERTY_FIELDS else ())
                 for name in SAMPLE_FIELDS}
        views['viscosity_Pa_s'] = _library_viscosity_view(
            s, views['viscosity_Pa_s'],
            {tier: _sample_tier(s, tier)[0].get('temperature_K') for tier in COMPOSED_TIERS})
        return SampleView(sample_id=sample_id, fields=MappingProxyType(views),
                          display_name=sample_display_name(s))

    def measurement_view(self, item_id: str, count_rate_offers: Iterable[Any] = ()) -> RunView:
        """A frozen view of one run's fields (`core.sample.RunView`), with a deep copy of
        its records behind a read-only mapping, so nothing a surface does to the view
        reaches the run; `count_rate_offers` are the controller's, since only it knows the
        linked traces. Where the solvent library supplies the solvent index
        (`core.sample.library_supplies`), the index shows the library's value as the run
        composes it, its stored value kept beside it (`core.sample.FieldView`)."""
        lm = self.measurements[item_id]
        views = {name: _field_view(name, lm.committed_params, lm.working_params,
                                   lm.committed_tags, lm.working_tags)
                 for name in RUN_FIELDS[lm.kind]}
        index = 'solvent_refractive_index'
        sample = self.samples.get(lm.sample_id) if lm.sample_id is not None else None
        views[index] = _library_index_view(lm, sample, views[index])
        return RunView(item_id=item_id, kind=lm.kind, sample_id=lm.sample_id,
                       fields=MappingProxyType(views),
                       count_rate_offers=tuple(count_rate_offers),
                       records=MappingProxyType(copy.deepcopy(lm.records)))

    def library_supply(self, item_id: str) -> LibrarySupply:
        """What the solvent library supplies run `item_id` at its sample's working solvent
        (`core.sample.LibrarySupply`): whether it carries the solvent and on which list,
        each field it supplies (`core.sample.LIBRARY_FIELDS`) evaluated at the run's working
        condition with its display uncertainty, the note where it extrapolates or the reason
        it has none, and each such field as the run composes it in both tiers, the viscosity
        at the run's own temperature (`composed_viscosity`), the index as
        `composed_solvent_index` composes it. A run in no sample has no solvent. KeyError for
        an unknown run."""
        lm = self.measurements[item_id]
        sample = self.samples.get(lm.sample_id) if lm.sample_id is not None else None
        entity = _sample_tier(sample, 'working')[0]
        solvent = entity.get('solvent_name')
        temperature_K = {tier: _composed_temperature_K(lm, sample, tier=tier)
                         for tier in COMPOSED_TIERS}
        values = {field: library_value(field, solvent, temperature_K['working'],
                                       entity.get('wavelength_nm'))
                  for field in LIBRARY_FIELDS}
        stored_eta = (_field_view('viscosity_Pa_s', {}, {}, {}, {}) if sample is None else
                      _field_view('viscosity_Pa_s', sample.committed, sample.working,
                                  sample.committed_tags, sample.working_tags,
                                  self.sample_offers(sample.sample_id, 'viscosity_Pa_s')))
        stored_index = _field_view('solvent_refractive_index', lm.committed_params,
                                   lm.working_params, lm.committed_tags, lm.working_tags)
        fields = {'viscosity_Pa_s': _library_viscosity_view(sample, stored_eta, temperature_K),
                  'solvent_refractive_index': _library_index_view(lm, sample, stored_index)}
        return LibrarySupply(solvent=solvent, supplies=library_supplies(solvent),
                             library_tier=library_tier(solvent),
                             values=MappingProxyType(values),
                             fields=MappingProxyType(fields))

    # ---- convenience accessors ----
    def sample_measurements(self, sample_id: str, kind: str) -> List[LoadedMeasurement]:
        """The loaded measurements of one kind ('dls'/'sls') in a sample."""
        s = self.samples[sample_id]
        ids = s.dls_item_ids if kind == 'dls' else s.sls_item_ids
        return [self.measurements[i] for i in ids]

    def solvent_reference(self, sample_id: str) -> Optional[LoadedMeasurement]:
        ref_id = self.samples[sample_id].solvent_reference_item_id
        return self.measurements.get(ref_id) if ref_id else None

    def blank_candidates(self, sample_id: str) -> List[LoadedMeasurement]:
        """Every c = 0 solvent blank in a sample, reference slot first then the
        extras, in load order -- the roster a per-series blank may be chosen from."""
        s = self.samples[sample_id]
        ids = ([s.solvent_reference_item_id] if s.solvent_reference_item_id else [])
        ids += list(s.extra_solvent_reference_item_ids)
        return [self.measurements[i] for i in ids if i in self.measurements]

    def sample_id_of(self, item_id: str) -> Optional[str]:
        """The sample this run belongs to (`LoadedMeasurement.sample_id`), or None for an
        unknown run or one in no sample of this workspace."""
        lm = self.measurements.get(item_id)
        if lm is None or lm.sample_id not in self.samples:
            return None
        return lm.sample_id

    def solvent_reference_for(self, item_id: str, *, use_working: bool = False,
                              without: AbstractSet[str] = frozenset()
                              ) -> Tuple[Optional[LoadedMeasurement], str]:
        """The solvent blank THIS series is referenced against, and how it was chosen:
        `resolve_series_blank` (the rules' one home) over the series' sample as it
        stands. `(None, 'auto:sample')` for a run in no sample.

        `use_working=True` reads the series' working `solvent_blank_item_id` (an
        uncommitted pick) instead of the committed one; analysis always resolves the
        committed choice. The sample-level slot stays the answer for sample-scoped
        questions (axis grids, collision reporting); only per-series subtraction
        resolves through here.

        `without` resolves as if those measurements were already removed: the rules run
        over the blanks that remain, so a removed reference slot is refilled the way
        the slot rule refills it (`attach_run`), by the first remaining blank in load
        order. It is how a removal is planned before the act
        (`Controller.blank_switches_on_removal`).

        A replicate average (`derived_kind` 'replicate_average') is resolved with its
        sources: each id of its `derived_from` the sample still holds (a run of this
        workspace, in this sample, not in `without`), with that run's parameter set at
        the tier `use_working` names, the average's own.
        """
        lm = self.measurements.get(item_id)
        sid = self.sample_id_of(item_id)
        if lm is None or sid is None:
            return None, 'auto:sample'
        # The roster's first blank is the slot: `blank_candidates` lists it first, and a
        # sample's slot is never an id missing from `measurements` nor empty beside an
        # extra, because every membership change re-applies the slot rule at once, and
        # it fills the slot before it parks an extra.
        roster = [b for b in self.blank_candidates(sid) if b.item_id not in without]
        params = lm.working_params if use_working else lm.committed_params
        sources = []
        if is_replicate_average(lm):
            for src_id in lm.derived_from or ():
                src = self.measurements.get(src_id)
                if src is None or src_id in without or self.sample_id_of(src_id) != sid:
                    continue
                sources.append((src, src.working_params if use_working
                                else src.committed_params))
        return resolve_series_blank(lm, params, roster, sources)

    def solvent_reference_collisions(self) -> Dict[str, List[str]]:
        """sample_id -> the extra c = 0 solvent-blank series that did NOT get the
        single reference slot, for every sample that loaded more than one blank.

        Empty when no sample has a collision (the common case). The model keeps the
        first-loaded blank as the reference, and the extras stay here so they are
        never silently dropped; how far they differ is
        `Controller.solvent_blank_disagreement`'s."""
        return {sid: list(s.extra_solvent_reference_item_ids)
                for sid, s in self.samples.items()
                if s.extra_solvent_reference_item_ids}

    def refresh_name_discriminators(self) -> None:
        """Number every run and sample whose name another shares (`core.naming`'s
        collision rule): runs within their sample by their own id's sequence, samples
        across the workspace by their lowest member's.

        Recomputed from scratch, every number cleared first so the names compared carry
        none, at the end of every primitive that changes membership or a committed name
        (`mint_sample`, `attach_run`, `move_runs`, `merge_samples`, `remove_measurement`,
        `remove_sample`, `commit`) and of `from_dict()`. Then, until no two final names
        coincide, each plain member of a group still alike is numbered too: a name that
        already reads like a number (`X #2`) can match a numbered one. Nothing here is
        saved; a reload recomputes the same numbers from the saved ids.
        """
        def number(item_id):
            seq = _item_sequence(item_id)
            return item_id if seq is None else seq

        def lowest(s):
            # A sample with no member (one a move emptied) is numbered by its own id's
            # sequence: ids share one counter, so it is no other sample's number.
            ids = s.member_item_ids()
            seqs = [q for q in map(_item_sequence, ids) if q is not None]
            return min(seqs) if seqs else (min(ids) if ids else number(s.sample_id))

        def until_distinct(objs, name_of, number_of):
            # Each pass numbers at least one plain member, or the loop ends.
            while True:
                alike: Dict[str, list] = {}
                for o in objs:
                    alike.setdefault(name_of(o), []).append(o)
                plain = [o for group in alike.values() if len(group) > 1 for o in group
                         if o.name_discriminator is None]
                for o in plain:
                    o.name_discriminator = number_of(o)
                if not any(o.name_discriminator is not None for o in plain):
                    return

        for lm in self.measurements.values():
            lm.name_discriminator = None
        for s in self.samples.values():
            s.name_discriminator = None
        for s in self.samples.values():
            members = [self.measurements[i] for i in s.member_item_ids()
                       if i in self.measurements]
            found = name_discriminators(
                (lm.item_id, measurement_display_name(lm), number(lm.item_id))
                for lm in members)
            for item_id, seq in found.items():
                self.measurements[item_id].name_discriminator = seq
            until_distinct(members, measurement_display_name,
                           lambda lm: number(lm.item_id))
        found = name_discriminators((sid, sample_display_name(s), lowest(s))
                                    for sid, s in self.samples.items())
        for sid, seq in found.items():
            self.samples[sid].name_discriminator = seq
        until_distinct(list(self.samples.values()), sample_display_name, lowest)

    def any_dirty(self) -> bool:
        """True when any run or any sample holds a pending edit."""
        return (any(m.is_dirty() for m in self.measurements.values())
                or any(s.is_dirty() for s in self.samples.values()))

    # ---- DLS Summary snapshot store ----
    @staticmethod
    def _meas_row_key(item_id: str, method: str, peak_index: int) -> str:
        return f'{item_id}|{method}|{peak_index}'

    @staticmethod
    def _sample_row_key(sample_id: str, source_kind: str, source_set: str) -> str:
        return f'{sample_id}|{source_kind}|{source_set}'

    def upsert_dls_result_row(self, row: 'MeasurementResultRow') -> None:
        self.dls_result_rows[self._meas_row_key(
            row.item_id, row.method, row.peak_index)] = row

    def replace_dls_rows_for(self, item_id: str, method: str) -> None:
        """Drop every prior row for (item_id, method) before writing fresh ones,
        so a re-run that resolves fewer peaks leaves no stale higher-index rows."""
        self.dls_result_rows = {
            k: v for k, v in self.dls_result_rows.items()
            if not (v.item_id == item_id and v.method == method)}

    def upsert_sample_rh_row(self, row: 'SampleRhRow') -> None:
        self.sample_rh_rows[self._sample_row_key(
            row.sample_id, row.source_kind, row.source_set)] = row

    def remove_sample_rh_row(self, sample_id: str, source_kind: str,
                             source_set: str) -> Optional['SampleRhRow']:
        """Drop one keyed sample-Rh row, returning it (or None if there was none).

        The exact inverse of `upsert_sample_rh_row`, and the reason it exists rather
        than the caller composing the key itself: the key format is this class's
        business, and a second place that spells it is a second place it can drift.
        """
        return self.sample_rh_rows.pop(
            self._sample_row_key(sample_id, source_kind, source_set), None)

    def prune_result_rows(self, live_ids: set) -> None:
        """Drop measurement rows whose item_id is gone and sample rows whose
        sample_id no longer exists."""
        self.dls_result_rows = {k: v for k, v in self.dls_result_rows.items()
                                if v.item_id in live_ids}
        live_samples = set(self.samples)
        self.sample_rh_rows = {k: v for k, v in self.sample_rh_rows.items()
                               if v.sample_id in live_samples}

    # ---- serialization (self-contained JSON-ready dict) ----
    def to_dict(self) -> Dict[str, Any]:
        return {
            'format': SESSION_FORMAT, 'version': SESSION_VERSION,
            'measurements': [m.to_dict() for m in self.measurements.values()],
            'samples': [s.to_dict() for s in self.samples.values()],
            'traces': [t.to_dict() for t in self.traces.values()],
            'dls_result_rows': [r.to_dict() for r in self.dls_result_rows.values()],
            'sample_rh_rows': [r.to_dict() for r in self.sample_rh_rows.values()],
            'counter': self._counter,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Workspace':
        """A stored session, refused whole (ValueError) rather than half-read or misread:
        a version-2, -3 or -4 file as `SessionRefused`, with a report of what it held
        (`session_report`); any other unreadable version; a run or sample this build
        cannot read; and a file whose runs and samples disagree about membership."""
        if d.get('format') != SESSION_FORMAT:
            raise ValueError(
                f"Not an {SESSION_FORMAT} file (format={d.get('format')!r})."
            )
        version = d.get('version')
        if version in REPORTED_SESSION_VERSIONS:
            raise SessionRefused(
                f"This session was saved as version {version} by an earlier build. This "
                f"build reads version {SESSION_VERSION}, {_REFUSAL_REASONS[version]}, "
                f"and never converts an older session, so it must be rebuilt: load "
                f"its files again and re-enter its values from the list of what it held.",
                session_report(d))
        if version not in READABLE_SESSION_VERSIONS:
            raise ValueError(
                f"Unsupported session version {version!r}; this build "
                f"reads version {SESSION_VERSION}."
            )
        ws = cls()
        for md in d.get('measurements', []):
            lm = LoadedMeasurement.from_dict(md)
            ws.measurements[lm.item_id] = lm
        for td in d.get('traces', []):
            t = LoadedTrace.from_dict(td)
            ws.traces[t.trace_id] = t
        # Summary snapshot rows -- absent in sessions written before this feature,
        # so .get([]) keeps those loading unchanged.
        for rd in d.get('dls_result_rows', []):
            row = MeasurementResultRow.from_dict(rd)
            ws.dls_result_rows[ws._meas_row_key(
                row.item_id, row.method, row.peak_index)] = row
        for rd in d.get('sample_rh_rows', []):
            rh_row = SampleRhRow.from_dict(rd)
            ws.sample_rh_rows[ws._sample_row_key(
                rh_row.sample_id, rh_row.source_kind, rh_row.source_set)] = rh_row
        ws._counter = int(d.get('counter', len(ws.measurements)))
        for sd in d.get('samples', []):
            s = Sample.from_dict(sd)
            ws.samples[s.sample_id] = s
        ws._refuse_inconsistent_membership()
        ws.refresh_name_discriminators()
        return ws

    def _refuse_inconsistent_membership(self) -> None:
        """Raise ValueError unless every run names a stored sample that lists it, and
        every id a sample lists is a run naming that sample, listed once. A file in which
        the two disagree was not written by this build as it stands; which side to believe
        is not code's to decide, so the file is refused whole, never repaired."""
        def refuse(what: str) -> NoReturn:
            raise ValueError(
                f'This session is inconsistent ({what}): its runs and samples disagree '
                f'about which run belongs to which sample. It is refused whole rather than '
                f'half-read; start a new session here.')
        listed: Dict[str, str] = {}
        for sid, s in self.samples.items():
            for iid in s.member_item_ids():
                lm = self.measurements.get(iid)
                if lm is None:
                    refuse(f'sample {sid} lists {iid}, which is no stored run')
                if lm.sample_id != sid:
                    refuse(f'sample {sid} lists {iid}, which names sample {lm.sample_id!r}')
                if iid in listed:
                    refuse(f'{iid} is listed twice')
                listed[iid] = sid
        for iid, lm in self.measurements.items():
            if lm.sample_id not in self.samples:
                refuse(f'{iid} names sample {lm.sample_id!r}, which is not stored')
            if iid not in listed:
                refuse(f'{iid} names sample {lm.sample_id}, which does not list it')
