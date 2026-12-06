"""
app/loading.py
==============

The file loader: native files in, measurements and count-rate traces in the workspace out.

ONE PATH from a parser's preview to the common model, for every caller. Each loader runs
the format auto-detection over its kind's roster (`parsers/roster.py`), falls back to the
kind's generic parser, collects the parsers' load-time notes, and hands each preview to the
controller in a fixed order: the copy into `raw`, the run's `params` and the sample
`offers` (`loaded_inputs_from_preview`), `add_loaded`, the file-borne trace's store and
attach, and the load-time count-rate seed. The copy is public so that code loading a
preview without these loops can make the same one.

A file's values are split by who owns them (`core.sample.owner_of`). The run's own fields
and the identity seed the run, tagged as the file's; the identity selects the sample the
run joins, or names the one its load makes. One call of a loader is one load
(`core.workspace.LoadScope`), and a load groups only by what its files state: a run whose
stated identity is full joins any sample of that identity, and one whose identity is partial
only a sample the same call made. A sample-owned value the file states (a
viscosity, a dn/dc) is an offer kept on the run's records and listed for the user to adopt
(`Controller.sample_offers`, `Controller.adopt_offer`), never applied by the load, even
when the load makes the sample.

Qt-free (invariant 5). The widgets keep the file dialog, the busy guard and every message
box; they hand the loader the prompts it needs as callbacks (the generic DLS fallback with
its units prompt, the trace route's detection and generic fallback, each a widget method)
and render the `LoadReport` it returns.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis.dls._common import live_channels
from core.notes import Note
from core.sample import IDENTITY_FIELDS, owner_of, sample_condition
from core.workspace import (DLS_PARAM_KEYS, SLS_PARAM_KEYS, VENDOR_SOLVENT_RECORD_KEYS,
                            LoadScope, seed_vendor_records)
from parsers.autodetect import Detection, autodetect
from parsers.base_parser import (MalformedDataError, ParseError, SLSFilePreview,
                                 collect_parse_notes)
from parsers.brookhaven_dat import BrookhavenDATPreview
from parsers.generic_sls import GenericSLSParser
from parsers.roster import DLS_PARSERS, SLS_PARSERS, TRACE_PARSERS

if TYPE_CHECKING:
    from app.controller import Controller


@dataclass
class LoadReport:
    """What one load did, for the widget's status line and dialogs.

    `first_id` is the first measurement added (None when nothing was); `n_files` and
    `n_meas` count the files read and the measurements they held. `unreadable` lists the
    file names no supported format matched; `malformed` the `'<file>: <why>'` lines of
    files a parser recognised and then diagnosed; `refused` the `'<file>: <OS message>'`
    lines of files the operating system would not let the program read, which no parser
    and no generic fallback was asked about; `parse_notes` the `(file name, note)`
    pairs from `collect_parse_notes`; `baseline_fallbacks` the Brookhaven `.dat` files whose
    Settings baseline could not be applied. A trace load fills `last_trace_id`, the last
    trace stored, and leaves the measurement fields at their defaults.
    """

    first_id: Optional[str] = None
    n_files: int = 0
    n_meas: int = 0
    unreadable: List[str] = field(default_factory=list)
    malformed: List[str] = field(default_factory=list)
    refused: List[str] = field(default_factory=list)
    parse_notes: List[Tuple[str, Note]] = field(default_factory=list)
    baseline_fallbacks: List[str] = field(default_factory=list)
    last_trace_id: Optional[str] = None


def loaded_inputs_from_preview(preview) -> Tuple[Dict[str, Any], Dict[str, Any],
                                                List[Dict[str, Any]]]:
    """A DLS or SLS parser preview as the `raw` arrays, `params` and `offers` that
    `Controller.add_loaded` takes, split by owner (`core.sample.owner_of`) over the kind's
    parameter roster (`DLS_PARAM_KEYS` / `SLS_PARAM_KEYS`).

    `params` holds the run's own fields and the identity (polymer, solvent, temperature,
    wavelength), which select the sample the run joins or name the one its load makes
    (`Controller.add_loaded`: a full identity joins any sample of it, a partial one only a
    sample its own load made), so files at two stated wavelengths load as two samples, and
    the run's records: which baseline normalized a raw-counts correlogram, the file's own
    mean count rate and run length (`seed_vendor_records`), and the solvent index the file
    stated. A
    sample-owned value the file states is not in `params`: it is an offer, one
    ``{'field', 'value', 'condition'}`` per field, the condition the file's solvent and
    temperature as sample identity compares them (`core.sample.sample_condition`), which a
    load never applies.

    Pure: the preview is read, never changed.
    """
    if isinstance(preview, SLSFilePreview):
        kind, raw = 'sls', _sls_raw(preview)
    else:
        kind, raw = 'dls', _dls_raw(preview)
    condition = list(sample_condition(getattr(preview, 'solvent_name', None),
                                      getattr(preview, 'temperature_K', None)))
    params: Dict[str, Any] = {}
    offers: List[Dict[str, Any]] = []
    for key in (DLS_PARAM_KEYS if kind == 'dls' else SLS_PARAM_KEYS):
        value = getattr(preview, key, None)
        if owner_of(kind, key) == 'sample' and key not in IDENTITY_FIELDS:
            if value is not None:
                offers.append({'field': key, 'value': value, 'condition': list(condition)})
        else:
            params[key] = value
    if isinstance(preview, BrookhavenDATPreview):
        # A raw-counts format: which baseline normalized it is absorbed by the default
        # fits but not by a zero-baseline one, and the workspace stores only the
        # correlogram, so the choice has to be recorded here or it is unrecoverable.
        params['correlogram_baseline_source'] = preview.baseline_provenance
    seed_vendor_records(params, preview)
    if params.get('solvent_refractive_index') is not None:
        params[VENDOR_SOLVENT_RECORD_KEYS['solvent_refractive_index']] = (
            params['solvent_refractive_index'])
    return raw, params, offers


def _dls_raw(preview) -> Dict[str, Any]:
    raw = {
        'delay_times_s': [float(x) for x in preview.delay_times_s],
        'correlogram': [float(x) for x in preview.correlogram],
    }
    # A per-channel sample time the FILE states (the Brookhaven .dat's
    # correlator sections) rides in `raw` beside the lags -- an instrument
    # fact, not a parameter -- and is absent when the format states none.
    if getattr(preview, 'sample_times_s', None) is not None:
        raw['sample_times_s'] = [float(x) for x in preview.sample_times_s]
    # The run duration, likewise an instrument fact beside the lags, where the
    # file states it for this correlogram (an ALV one-run acquisition, or a
    # Brookhaven run length that covers its own live channels).
    if getattr(preview, 'duration_s', None) is not None:
        raw['duration_s'] = float(preview.duration_s)
    return raw


def _sls_raw(preview) -> Dict[str, Any]:
    return {'angles_deg': [float(a) for a in preview.angles_deg],
            'intensities': [float(x) for x in preview.intensities]}


def apply_dat_baseline_setting(controller: "Controller", previews) -> list:
    """Seed a Brookhaven .dat correlogram's baseline from Settings.

    The .dat stores raw counts plus both baselines, so a baseline has to be
    picked before a correlogram exists. A file that names one in its header
    has already decided and is left alone; the setting fills only the
    "ask the user" case. Settings strings are deliberately not validated
    against an allow-list (see app/settings.py), so an unrecognized value
    falls back to the parser's own default rather than failing the load.

    Returns a list of human-readable strings, one per preview where the
    requested baseline could NOT be applied. Falling back silently would
    leave the Settings panel reading "Measured" while the numbers came from
    the calculated baseline. The default fits absorb that difference, but the
    linear cumulant does not, so the caller reports these rather than
    swallowing them.
    """
    choice = getattr(controller.settings, 'brookhaven_dat_baseline', None)
    fallbacks = []
    for preview in previews:
        if not isinstance(preview, BrookhavenDATPreview):
            continue
        if preview.baseline_is_file_specified or not choice:
            continue
        if choice == preview.baseline_choice:
            continue                          # already what the parser applied
        try:
            preview.set_baseline_choice(choice)
        except ParseError as exc:
            # This arm knowingly absorbs MalformedDataError too, and it is the only
            # place in the tree that does. set_baseline_choice re-runs apply_data_form,
            # whose data raises are now the subclass -- but a Settings-driven
            # re-normalization that will not take belongs in THIS channel (the file
            # loaded fine under a different baseline), not in the malformed-file dialog
            # that says nothing was loaded.
            fallbacks.append(
                f'{os.path.basename(preview.source_file or "?")}: could not use '
                f'the {choice!r} baseline ({exc}). Used the '
                f'{preview.baseline_choice} baseline instead.')
    return fallbacks


def _collect_dead_channel_notes(previews, file_path: str, into: list) -> None:
    """Append a `parser.dead_channels` note for each DLS preview whose correlogram holds
    channels that collected no coincidence (g2 - 1 <= -1), as `(file name, note)` pairs,
    once each, the de-duplication `collect_parse_notes` applies.

    The predicate is the fitters' own, `analysis.dls._common.live_channels`, so the load
    names the dead channels every fit drops (a fit's delay window can drop more). It is
    read here rather than in the
    parser that builds the preview because `parsers/` does not import `analysis/`: a
    parser only translates a native file into the common data model (invariant 2). A note,
    changing no value: channels that recorded nothing are disclosed, and nothing else is
    withheld because of them.
    """
    base = os.path.basename(file_path)
    for preview in previews:
        dead = ~live_channels(np.asarray(preview.correlogram, dtype=float))
        if not dead.any():
            continue
        first_s = float(np.min(np.asarray(preview.delay_times_s, dtype=float)[dead]))
        pair = (base, Note('parser.dead_channels', ('correlogram',),
                           {'n_dead': int(np.count_nonzero(dead)), 'n': int(dead.size),
                            'tau': first_s}))
        if pair not in into:
            into.append(pair)


def load_dls_files(controller: "Controller", paths: Sequence[str], *,
                   generic_fallback: Callable[[str], Optional[list]],
                   choose_sample: Optional[Callable[[List[str]], Optional[str]]] = None
                   ) -> LoadReport:
    """Load DLS correlogram files, each auto-detected independently.

    `generic_fallback(path)` reads a file no instrument parser recognised as a plain
    two-column table, prompting for its units: it returns the previews, `[]` when the
    file is not a numeric table, or None when there is nothing to load and the user has
    already been dealt with (a cancelled prompt, a rejected choice). A
    `MalformedDataError` it raises is reported with the recognised-but-malformed files.
    `choose_sample(candidates)` answers a run whose identity matches several samples
    (`Controller.add_loaded`); without one, the first in creation order is joined.

    The call is one load, one press of the load button over every file its dialog
    selected: the runs it adds group by what their files state, and a run whose stated
    identity is partial joins only a sample this call made, never an earlier one.
    """
    first_id, n_files, n_meas, unreadable = None, 0, 0, []
    load = LoadScope()                   # this call is one load (`Controller.add_loaded`)
    baseline_fallbacks = []
    parse_notes = []                     # passive load-time ⓘ notices from parsers
    malformed = []                       # recognised, but its data is unusable
    refused = []                         # the operating system refused the read
    for path in paths:
        # Instrument-agnostic: auto-detect (ALV, Zetasizer, Brookhaven…), then
        # fall back to a plain two-column generic file (with a units prompt).
        det = autodetect(path, DLS_PARSERS)
        previews = det.previews
        if not previews:
            if det.read_refused is not None:
                # Unread, so neither a format nothing matched nor one for the generic
                # parser to guess at behind a units prompt.
                refused.append(det.refusal(os.path.basename(path)))
                continue
            if det.malformed is not None:
                # A parser RECOGNISED this file and diagnosed its data. Its message is
                # the answer, so it goes to the user rather than being swallowed --
                # and we do NOT fall through to the generic parser, which would either
                # re-fail with a worse message or, worse, accept an instrument file as
                # a plain two-column table behind a units prompt and load it wrongly.
                malformed.append(det.reason(os.path.basename(path)))
                continue
            try:
                previews = generic_fallback(path)
            except MalformedDataError as exc:
                malformed.append(f'{os.path.basename(path)}: {exc}')
                continue
        if previews is None:             # canceled the generic prompt -> skip
            continue
        if not previews:
            unreadable.append(os.path.basename(path))
            continue
        collect_parse_notes(previews, path, parse_notes)
        baseline_fallbacks += apply_dat_baseline_setting(controller, previews)
        # After the baseline is settled, so the note reads the correlogram that loads.
        _collect_dead_channel_notes(previews, path, parse_notes)
        for preview in previews:
            raw, params, offers = loaded_inputs_from_preview(preview)
            iid = controller.add_loaded('dls', raw, params, source_path=path,
                                        offers=offers, origin='file',
                                        choose_sample=choose_sample, load=load)
            # Formats that ship the count-rate trace in the same file (ALV .ASC)
            # hand it over on the preview; store it linked to the measurement we
            # just made. This is the confirmation step the trace parsers defer
            # the measurement_id back-reference to.
            if getattr(preview, 'trace_preview', None) is not None:
                tid = controller.add_trace_from_preview(
                    preview.trace_preview, source_path=path, measurement_id=iid)
                # Through attach_trace, so a file-borne link and a hand-made one
                # seed the mean count rate by exactly one code path; then commit
                # that seed, so a load arrives clean like every other one rather
                # than showing "changes pending" before the user has touched it.
                controller.attach_trace(tid, iid)
            # Unconditional: a format may record its own mean count rate without
            # shipping a trace (Brookhaven .dat), and that seed is due at load too.
            # After the attach above, so a trace still outranks a vendor scalar.
            controller.seed_mean_count_rate_at_load(iid)
            first_id = first_id or iid
        n_files += 1
        n_meas += len(previews)
    return LoadReport(first_id=first_id, n_files=n_files, n_meas=n_meas,
                      unreadable=unreadable, malformed=malformed, refused=refused,
                      parse_notes=parse_notes, baseline_fallbacks=baseline_fallbacks)


def load_sls_files(controller: "Controller", paths: Sequence[str], *,
                   choose_sample: Optional[Callable[[List[str]], Optional[str]]] = None
                   ) -> LoadReport:
    """Load SLS intensity files, each auto-detected, a plain two-column table the fallback.
    `choose_sample` answers a run whose identity matches several samples, as in
    `load_dls_files`; the call is one load, as there."""
    first_id, n_files, n_meas, unreadable = None, 0, 0, []
    load = LoadScope()
    parse_notes = []                     # passive load-time ⓘ notices from parsers
    malformed = []                       # recognised, but its data is unusable
    refused = []                         # the operating system refused the read
    for path in paths:
        det = autodetect(path, SLS_PARSERS)
        previews = det.previews
        if not previews:
            if det.read_refused is not None:
                refused.append(det.refusal(os.path.basename(path)))
                continue
            if det.malformed is not None:
                malformed.append(det.reason(os.path.basename(path)))
                continue
            try:                         # fall back to a plain two-column table
                previews = GenericSLSParser().parse(path)
            except MalformedDataError as exc:
                # MUST precede the ParseError arm. Unlike the generic DLS parser this
                # one builds its SLSFilePreview inside parse(), so __post_init__'s
                # require_finite_data fires HERE -- a plain SLS file with an inf
                # intensity is a live route to this handler, not a defensive one.
                malformed.append(f'{os.path.basename(path)}: {exc}')
                continue
            except (ParseError, FileNotFoundError):
                previews = None
        if not previews:
            unreadable.append(os.path.basename(path))
            continue
        for p in previews:
            raw, params, offers = loaded_inputs_from_preview(p)
            iid = controller.add_loaded('sls', raw, params, source_path=path,
                                        offers=offers, origin='file',
                                        choose_sample=choose_sample, load=load)
            first_id = first_id or iid
        collect_parse_notes(previews, path, parse_notes)   # e.g. negative intensities
        n_files += 1
        n_meas += len(previews)
    return LoadReport(first_id=first_id, n_files=n_files, n_meas=n_meas,
                      unreadable=unreadable, malformed=malformed, refused=refused,
                      parse_notes=parse_notes)


def detect_trace(path: str) -> Detection:
    """The auto-detection over the trace roster.

    `skip_missing_file=True`: the trace route skips a missing file, where the DLS
    and SLS routes let FileNotFoundError propagate.
    """
    return autodetect(path, TRACE_PARSERS, skip_missing_file=True)


def load_trace_files(controller: "Controller", paths: Sequence[str], *,
                     detect: Callable[[str], Optional[Detection]],
                     generic_fallback: Callable[[str], Optional[list]]) -> LoadReport:
    """Load count-rate trace files, each auto-detected independently.

    `detect(path)` returns a `Detection`, or None when a parser crashed and the user has
    already been told (the file is skipped). `generic_fallback(path)` reads a plain
    two-column trace with its units prompt: the previews, `[]` when the file is not a
    numeric table, or None when the user cancelled the prompt, which ends the load and
    keeps the traces already stored.
    """
    last = None
    unreadable = []
    parse_notes = []                         # passive load-time ⓘ notices from parsers
    malformed = []                           # recognised, but its data is unusable
    refused = []                             # the operating system refused the read
    for path in paths:
        det = detect(path)
        if det is None:                      # a parser crashed; already reported
            continue
        previews = det.previews
        if not previews:                     # no instrument matched
            if det.read_refused is not None:
                refused.append(det.refusal(os.path.basename(path)))
                continue
            if det.malformed is not None:
                # Recognised as a trace, then diagnosed. Its message is the answer.
                malformed.append(det.reason(os.path.basename(path)))
                continue
            previews = generic_fallback(path)
            if previews is None:             # user canceled the units prompt
                break                        # keep already-committed traces visible
            if not previews:
                unreadable.append(os.path.basename(path))
                continue
        collect_parse_notes(previews, path, parse_notes)
        try:
            for p in previews:
                last = controller.add_trace_from_preview(p, source_path=path)
        except MalformedDataError as exc:
            # THIS route validates LATE. Its two sibling fallbacks surface a bad
            # column inside the guarded call -- the DLS one inside
            # `apply_data_conversion`, the SLS one inside `parse()` -- but a
            # GenericTraceFilePreview holds its raw columns and defers the unit
            # conversion to `build()`, which the CONTROLLER calls. Without this arm the
            # diagnosis arrives outside every `try` this loader has and leaves the Qt
            # slot as an uncaught exception with no message box at all. Arm order: it
            # must precede any `except ParseError`, and there is none here.
            malformed.append(f'{os.path.basename(path)}: {exc}')
            continue
    return LoadReport(unreadable=unreadable, malformed=malformed, refused=refused,
                      parse_notes=parse_notes, last_trace_id=last)
