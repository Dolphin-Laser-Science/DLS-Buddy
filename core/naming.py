"""
core/naming.py
==============

**One builder for every place a measurement is named**, and one for every place a
sample is. Pure string functions over the data model -- no Qt, no I/O, no lookups --
so the sidebar, the pickers, the legends, the results tables, the warning lines, the
engine-side notes (through a caller-supplied `display_name`) and the export filename
scheme all read from the same body and cannot drift apart.

Before this module there were eleven measurement-name builders and six sample-name
builders, each with its own rules: one unconfirmed sample rendered four different
ways at once, and six replicates of one set read as six identical strings differing
only in `m000#`. The rules here:

**One name per measurement** -- the label if set, else the source file **stem**. The
internal ID is the name only when neither exists, because a saved figure or an
exported file reaches readers who have no workspace to look an ID up in. An
unlabelled replicate average is named `avg of N` and then carries no separate
`avg of N` marker, so the phrase appears once.

**A label adds, never replaces.** Polymer and solvent come from the sample header,
the legend title or the export's sample token; angle, concentration and Mw fraction
come from the committed parameters. The label is a short name beside them.

**One display format everywhere** -- the within-sample axes, then the name, then any
markers::

    90° · 3
    90° · 1 mg/mL · 3
    90° · batch 1 (avg of 6)
    PS / toluene @ 298 K / 532 nm · 90° · 3   # sample-prefixed
    0 mg/mL · water blank (solvent ref)

Nothing in a name is computed from which *other* measurements are on screen, so a
name never changes when the ticked set does. The sample prefix is the one
conditional, and it is the **caller's** decision (a legend or list whose ticked set
spans samples passes `sample=`), never a property of the measurement.

**Two runs or samples never read as one.** A name depends on the workspace, through
its collisions, and never on what is ticked: where two measurements in one sample
would display the same name (without the markers a surface adds), or two samples
the same base name (before any `[fraction]`), every member of that group carries
` #n` after its bare or base name, and a name no other shares stays plain
(`name_discriminators`). `n` is the item id's own sequence (`m0007` reads ` #7`),
the workspace counter that is saved with the session and never reused; a sample
takes its lowest member's. The constraint behind the choice: a name a stored record
wrote must never later denote another run, so the number is never a load-order
ordinal, and the first member of a group is numbered too, so a removal moves no
other run's number. A name that already reads like a number (a file `X #2.csv`, a typed
label) can still match a numbered one, so each plain member of a group still alike is
numbered too, until no two names coincide. The workspace sets the number as a transient
attribute, `name_discriminator`, which no `to_dict` writes
(`Workspace.refresh_name_discriminators`). A stored record keeps the run's item id beside
the bare name it wrote, and prints the run's current name while it is loaded, else the
stored name with the run's own number and `(removed)`, so it never reads as a run loaded
since (`stored_run_name`); text rendered once and kept carries the number always
(`stored_display_name`).

**COMMITTED parameters, never working.** Every axis here names what the analysis
computed from; the Data tab owns the pending edit and its highlight.

Residual, stated rather than guarded: a hover card is multi-line plain text, and Qt
auto-detects rich text, so a user label containing a `<tag>`-shaped substring would
be interpreted as markup by the widget that shows it. No instrument writes one and
the label is hand-typed; the cost of being wrong is one mangled tooltip.
"""

from __future__ import annotations

import math
import os
import re
from typing import (Any, Callable, Dict, Hashable, Iterable, List, Optional, Sequence,
                    Tuple, TypeVar)

from core.data_models import usable_rate
from core.formatting import format_fixed_sig

# The separator between the axes and the name, and between the axes themselves. One
# constant so a test can assert the format without re-spelling it.
SEP = ' · '

# What a measurement with no label, no source file and no derived provenance is
# called in a hover card's ID line.
_ID_FIELD = 'ID'

#: What a sample whose identity is not set reads, everywhere. Exported because two
#: GUI surfaces need the STRING and not just the builder: the navigator tints such a
#: node amber, and the picker's group header covers the missing-sample case with the
#: same words. A literal copy at either site would drift from this one.
UNCONFIRMED_SAMPLE = '(unconfirmed sample)'
# What a stored run name prints after once its run is gone (`stored_run_name`).
REMOVED_RUN = '(removed)'


def _item_sequence(item_id: str) -> Optional[int]:
    """The integer an id minted by `Workspace.new_item_id` ends in ('m0007' -> 7): the
    workspace counter, shared with the other id kinds and never reused, so the number
    names one run for the life of the session file. None for an id without trailing
    digits, which its caller then numbers by the id string itself."""
    match = re.search(r'(\d+)$', item_id or '')
    return int(match.group(1)) if match else None


_Key = TypeVar('_Key', bound=Hashable)


def name_discriminators(entries: Iterable[Tuple[_Key, str, Any]]) -> Dict[_Key, Any]:
    """`{key: seq}` for every member of a group of two or more equal names, and nothing
    for a name no other entry shares.

    `entries` are `(key, name, seq)` triples: the key the caller sets the number on, the
    name as it reads with no number, and the number that member carries if its name
    collides (an item id's sequence, `_item_sequence`). Every member of a group is
    numbered, the first included, so removing one never moves another's number. Pure.
    """
    groups: Dict[str, List[Tuple[_Key, Any]]] = {}
    for key, name, seq in entries:
        groups.setdefault(name, []).append((key, seq))
    return {key: seq for members in groups.values() if len(members) > 1
            for key, seq in members}


def _numbered(text: str, obj) -> str:
    """`text` followed by the ` #n` the workspace set on `obj`, or `text` unchanged. Read
    with getattr so a stand-in without the attribute (a probe) names as plain."""
    seq = getattr(obj, 'name_discriminator', None)
    return text if seq is None else f'{text} #{seq}'


def _with_run_number(name: str, item_id: str) -> str:
    """`name`, a run's bare name, followed by the ` #n` of the run `item_id` (its id's own
    sequence, or the id where it has none): the form that can never read as another run's
    name, since no later run takes the number. A name that IS the run's id already names
    that run alone, and is returned as it is."""
    if name == item_id:
        return name
    seq = _item_sequence(item_id)
    return f'{name} #{item_id if seq is None else seq}'


def stored_run_name(name: str, item_id: Optional[str],
                    run_name: Optional[Callable[[str], Optional[str]]] = None) -> str:
    """A run name a stored record wrote, as a surface prints it now.

    The record keeps the run's bare name (`bare_measurement_name`) beside its item id
    (`core.notes.RUN_IDS`, the amplitude record's third field). `run_name` is the
    controller's mapping from an id to the run's current name
    (`Controller.current_run_name`), None for a run no longer loaded: while it resolves,
    the run's current name prints, collision number included; once it says the run is
    gone, the stored name with the run's own number (`_with_run_number`) and
    `REMOVED_RUN`, so it reads as a record, never as the name of a run loaded since; on a
    surface that passes no mapping, the stored name with the run's own number. A name
    stored without an id prints as it was stored: a stored record is never rewritten
    or reinterpreted, an older session's included."""
    if item_id is None:
        return name
    numbered = _with_run_number(str(name), str(item_id))
    if run_name is None:
        return numbered
    current = run_name(str(item_id))
    return current if current is not None else f'{numbered} {REMOVED_RUN}'


def _finite(value: Any) -> bool:
    """True for a real, finite number (None, NaN and inf are all not axes)."""
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def is_replicate_average(lm) -> bool:
    """Is this measurement a replicate average? Keyed on `derived_kind` ALONE, which is
    what every other consumer keys on (`_refuse_an_average_as_a_repeat`, the derived
    route's `replicate_average` reason). Keying the display on a non-empty
    `derived_from` instead made an average with no recorded sources read as an ordinary
    run while those consumers still refused it -- one condition, two predicates."""
    return getattr(lm, 'derived_kind', None) == 'replicate_average'


def _replicate_count(lm) -> int:
    """How many measurements a replicate average was built from (0 if unrecorded)."""
    return len(getattr(lm, 'derived_from', None) or []) if is_replicate_average(lm) else 0


def replicate_temperature_span_text(span_K: Any) -> str:
    """``T span 0.010 K`` -- the one spelling of a replicate set's temperature span,
    shared by the full record below and the written replicate-average Rh's label."""
    return f'T span {float(span_K):.3f} K'


def replicate_temperature_text(lm) -> str:
    """``T 298.090–298.100 K, span 0.010 K`` for a replicate average, '' otherwise.

    The pooled temperatures a replicate average recorded among its records
    (`replicate_temperatures_K`, `replicate_temperature_span_K`; the replicates'
    temperatures are recorded, never refused -- `check_replicate_identity`, and for an
    average of SLS series `check_series_replicate_identity`). Every
    average carries it, a zero span included, because it is a record and not a
    warning. ONE text behind both surfaces that render it, the hover card and, for a
    DLS average, the export's Comments note, so the two cannot disagree; no SLS export
    prints a source record. An average made before the record existed has no keys and
    reads ''.
    """
    p = getattr(lm, 'records', None) or {}
    temps = [float(t) for t in (p.get('replicate_temperatures_K') or ()) if _finite(t)]
    span = p.get('replicate_temperature_span_K')
    if not temps or span is None or not _finite(span):
        return ''
    lo, hi = min(temps), max(temps)
    shown = f'{lo:.3f} K' if lo == hi else f'{lo:.3f}–{hi:.3f} K'
    return f'T {shown}, span {float(span):.3f} K'


def replicate_amplitude_text(lm, run_name: Optional[Callable[[str], Optional[str]]] = None
                             ) -> str:
    """``amplitude spread 16 % (Noisy050Latex0004_0001 at +45 %)`` for a replicate
    average, '' otherwise.

    The per-run amplitudes a correlogram average recorded (`replicate_amplitude_spread`,
    the sample SD of a_i; `replicate_amplitude_worst`, the run furthest from 1, its
    a_i - 1 and its item id), as percentages at two significant figures. A datum with a
    number and a locus, no verdict: no threshold, no tier. The run is named through
    `stored_run_name` with the caller's `run_name` mapping; a record without the id (an
    older session's) names it as stored. An average made before the record existed has
    no keys and reads ''.
    """
    p = getattr(lm, 'records', None) or {}
    spread = p.get('replicate_amplitude_spread')
    worst = list(p.get('replicate_amplitude_worst') or [])
    if (spread is None or not _finite(spread) or len(worst) not in (2, 3)
            or not _finite(worst[1])):
        return ''
    name = stored_run_name(worst[0], worst[2] if len(worst) == 3 else None, run_name)
    dev = 100.0 * float(worst[1])
    return (f'amplitude spread {_percent(100.0 * float(spread))} % '
            f'({name} at {"+" if dev >= 0.0 else ""}{_percent(dev)} %)')


def replicate_intensity_spread_text(lm) -> str:
    """``intensities up to 3.2 % apart, at 30°`` for an average of SLS series, '' otherwise.

    The largest relative difference between the averaged series at one angle, (max - min)
    / min, and that angle, the records `Controller.average_sls_series` wrote
    (`replicate_intensity_spread`, `replicate_intensity_spread_angle_deg`), as a
    percentage at two significant figures. A value with its locus, no verdict: no limit is
    applied to it. An average whose intensities were not all positive, which carries
    neither record, reads ''.
    """
    p = getattr(lm, 'records', None) or {}
    spread = p.get('replicate_intensity_spread')
    angle = p.get('replicate_intensity_spread_angle_deg')
    if spread is None or angle is None or not (_finite(spread) and _finite(angle)):
        return ''
    return (f'intensities up to {_percent(100.0 * float(spread))} % apart, '
            f'at {float(angle):g}°')


def _percent(value: float) -> str:
    """A percentage at two significant figures, never in scientific notation at 100 % or
    more ('400', not '4e+02'): the house fixed-figure formatter."""
    return format_fixed_sig(value, 2)


def replicate_count_rate_text(lm) -> str:
    """What a replicate average did with its runs' committed mean count rates, '' when
    no run had one or the measurement is not an average.

    ``mean count rate: replicate mean of 3 runs, 1e+05–5e+05 cps, 400 % apart`` when the
    average carries their mean (its tag `replicate:mean`); ``no mean count rate: 1 of 3
    runs had none`` when some run had no usable rate. Read off the records
    `average_dls_correlograms` wrote (`replicate_count_rates_cps`,
    `replicate_count_rate_spread`) and the committed tag of the average's own rate, never
    re-decided here.

    A usable rate committed under another tag since (typed by the user, or from a linked
    trace) is the average's own: the record then describes the runs alone (``the runs'
    mean count rates were …``). An average whose rate was cleared reads ``no mean count
    rate: the runs' rates are …``.
    """
    records = getattr(lm, 'records', None) or {}
    rates = records.get('replicate_count_rates_cps') or ()
    if not rates:
        return ''
    spread = records.get('replicate_count_rate_spread')
    runs = ('' if spread is None or not _finite(spread) or not all(map(_finite, rates)) else
            f"{min(rates):.3g}–{max(rates):.3g} cps, {_percent(100.0 * float(spread))} % apart")
    tag = (getattr(lm, 'committed_tags', None) or {}).get('mean_count_rate_cps')
    if getattr(tag, 'origin', None) == 'replicate:mean':
        return f'mean count rate: replicate mean of {len(rates)} runs' + (
            f', {runs}' if runs else '')
    p = getattr(lm, 'committed_params', None) or {}
    has_rate = usable_rate(p.get('mean_count_rate_cps')) is not None
    missing = sum(1 for r in rates if not _finite(r))
    if missing:
        return (f'{missing} of {len(rates)} runs had no mean count rate' if has_rate
                else f'no mean count rate: {missing} of {len(rates)} runs had none')
    if not runs:
        return ''
    lead = "the runs' mean count rates were" if has_rate else (
        "no mean count rate: the runs' rates are")
    return f"{lead} {runs}"


def replicate_record_text(lm, run_name: Optional[Callable[[str], Optional[str]]] = None
                          ) -> str:
    """Everything a replicate average records about its set, joined with ' · ': the
    temperatures (`replicate_temperature_text`), an SLS average's intensity spread
    (`replicate_intensity_spread_text`), a correlogram average's amplitudes
    (`replicate_amplitude_text`, its run named through `run_name`) and count rates
    (`replicate_count_rate_text`), each absent where its records are. '' for a
    measurement that is not an average or records nothing. ONE text behind every surface
    that renders it."""
    return ' · '.join(t for t in (replicate_temperature_text(lm),
                                  replicate_intensity_spread_text(lm),
                                  replicate_amplitude_text(lm, run_name),
                                  replicate_count_rate_text(lm)) if t)


def source_file_name(lm) -> str:
    """The measurement's source file NAME (never its directory), '' if it has none.

    The name, not the path: a full path buries the part that tells two runs apart,
    which is the whole complaint this module exists to answer. Used by the hover
    card and by the export layout's `Source file` column.

    BOTH separators, not `os.path.basename`, which splits only the one its host uses:
    a session written on Windows carries backslashes, and opened on macOS or Linux the
    whole path came back as the measurement's one NAME -- into the sidebar, the plot
    legends, the Data header, the Summary column and CSV, and the proposed export file
    stem. `exporting/export._bare_file_name` and `core/workspace.blank_label` both
    already split on both for exactly this reason.
    """
    path = getattr(lm, 'source_path', None)
    return str(path).replace('\\', '/').rsplit('/', 1)[-1] if path else ''


def measurement_name(lm) -> str:
    """The measurement's **bare name**: label, else source-file stem, else `avg of N`
    for an unlabelled replicate average, else the internal ID; then ` #n` when another
    run of its sample shows the same name (the module docstring's collision rule).

    The stem (not the file name) so a rename pattern that strips shared text, and a
    legend, both work on the part that differs; the extension is in the hover card.
    """
    return _numbered(_bare_name(lm), lm)


def bare_measurement_name(lm) -> str:
    """`measurement_name` without the collision number: what a stored record keeps beside
    the run's item id, which `stored_run_name` numbers again from the id, never twice."""
    return _bare_name(lm)


def _bare_name(lm) -> str:
    """`measurement_name` without the collision number."""
    label = str(lm.committed_params.get('label') or '').strip()
    if label:
        return label
    stem = os.path.splitext(source_file_name(lm))[0].strip()
    if stem:
        return stem
    if is_replicate_average(lm):
        n = _replicate_count(lm)
        # An average whose sources were not recorded still says what it IS, rather than
        # falling through to the internal id as an ordinary run.
        return f'avg of {n}' if n else 'replicate average'
    return lm.item_id


def measurement_axes(lm) -> list:
    """The within-sample axes, in the one fixed order, only when set: angle,
    concentration, Mw fraction.

    Concentration is shown in mg/mL (the unit every GUI surface already used) and
    includes an explicit `0 mg/mL` for a solvent blank -- an axis that is set is
    shown, and a blank's zero is a fact about it, not an absence.
    """
    p = lm.committed_params
    axes = []
    angle = p.get('angle_deg')
    if _finite(angle):
        axes.append(f'{float(angle):g}°')
    conc = p.get('concentration_g_per_mL')
    if _finite(conc):
        axes.append(f'{float(conc) * 1000:.3g} mg/mL')
    frac = p.get('mw_fraction')
    if frac:
        axes.append(f'[{frac}]')
    return axes


def measurement_display_name(lm, *, sample: Optional[str] = None,
                             markers: Sequence[str] = ()) -> str:
    """The one display format: ``[sample · ] axes · name [(markers)]``.

    sample  : the sample's display name, passed by a legend or list whose ticked set
              spans samples (the only conditional in the format). None everywhere a
              sample header already sits above the row.
    markers : extra qualifiers the measurement itself cannot know -- 'solvent ref',
              'extra blank' -- supplied by the surface that knows the sample's slots.
              The `avg of N` marker is added here, and is suppressed when the name IS
              `avg of N`, so the phrase appears once.
    """
    return _display_name(lm, measurement_name(lm), sample=sample, markers=markers)


def stored_display_name(lm) -> str:
    """`measurement_display_name` with the run's own ` #n` always, for text a stored
    record keeps: rendered once and never resolved again, it then names a run no later
    run can take.
    Built from the bare name, so a run numbered by a collision today reads its number
    once (`_with_run_number`)."""
    return _display_name(lm, _with_run_number(_bare_name(lm), lm.item_id))


def _display_name(lm, name: str, *, sample: Optional[str] = None,
                  markers: Sequence[str] = ()) -> str:
    """The display format around `name`: the body of `measurement_display_name`."""
    marks = [m for m in markers if m]
    n = _replicate_count(lm)
    if is_replicate_average(lm):
        marker = f'avg of {n}' if n else 'replicate average'
        if _bare_name(lm) != marker:
            marks.insert(0, marker)
    head = ([sample] if sample else []) + measurement_axes(lm) + [name]
    text = SEP.join(head)
    return f'{text} ({", ".join(marks)})' if marks else text


def measurement_hover_card(lm, *, sample: Optional[str] = None,
                           markers: Sequence[str] = (),
                           run_name: Optional[Callable[[str], Optional[str]]] = None) -> str:
    """The tooltip shown wherever a measurement's name appears.

    Line 1 is the full, unelided display name -- so this also serves the house
    convention that a name cell's tooltip carries its own full text, however the cell
    elides it. Then the fields a user needs to identify the run: label, file name,
    angle, concentration, temperature, internal ID. Absent fields are omitted; the ID
    line is always present, because it is the one field that always exists and the one
    a bug report needs. `run_name` names the run an average's record names
    (`replicate_record_text`).
    """
    p = lm.committed_params
    lines = [measurement_display_name(lm, sample=sample, markers=markers)]
    label = str(p.get('label') or '').strip()
    if label:
        lines.append(f'Label: {label}')
    fname = source_file_name(lm)
    if fname:
        lines.append(f'File: {fname}')
    if _finite(p.get('angle_deg')):
        lines.append(f'Angle: {float(p["angle_deg"]):g}°')
    if _finite(p.get('concentration_g_per_mL')):
        lines.append(f'Concentration: {float(p["concentration_g_per_mL"]) * 1000:.3g} mg/mL')
    if _finite(p.get('temperature_K')):
        lines.append(f'Temperature: {float(p["temperature_K"]):g} K')
    n = _replicate_count(lm)
    if n:
        record = replicate_record_text(lm, run_name)
        lines.append(f'Averaged from: {n} runs'
                     + (f' · {record}' if record else ''))
    lines.append(f'{_ID_FIELD}: {lm.item_id}')
    return '\n'.join(lines)


def sample_display_name(sample, fraction: Optional[str] = None) -> str:
    """The one sample name: the committed display name the user set, else
    ``polymer / solvent @ T K / λ nm`` from the committed identity, the wavelength shown
    when it is stated (joined as the unconfirmed form joins its parts, so no name carries a
    comma into an exported CSV cell), with ``[fraction]`` when a Mw fraction is named, and
    ` #n` before it when another sample of the workspace shows the same base name (the
    module docstring's collision rule). The wavelength is part of the identity, so two
    samples of one material measured at two wavelengths read apart by it.

    A sample whose identity is not yet confirmed in the Data tab reads
    ``(unconfirmed sample)`` -- never an internal id, which no label, DLS Summary row or
    exported CSV shows in place of a name.
    It carries whatever identity IS set, because the constant alone cannot tell two
    unconfirmed samples apart, and the DLS Summary's sample-level rows have no other
    identifier: two samples never export as one byte-identical row.
    """
    label = str(getattr(sample, 'display_label', None) or '').strip()
    poly, solv, temp = sample.polymer_name, sample.solvent_name, sample.temperature_K
    lam: Any = getattr(sample, 'wavelength_nm', None)
    if label:
        base = label
    elif poly and solv and _finite(temp):
        base = f'{poly} / {solv} @ {float(temp):g} K'
        if _finite(lam):
            base += f' / {float(lam):g} nm'
    else:
        known = [str(v) for v in (poly, solv) if v]
        if _finite(temp):
            known.append(f'{float(temp):g} K')
        if _finite(lam):
            known.append(f'{float(lam):g} nm')
        base = (f'{UNCONFIRMED_SAMPLE[:-1]}: {" / ".join(known)})' if known
                else UNCONFIRMED_SAMPLE)
    base = _numbered(base, sample)
    return f'{base} [{fraction}]' if fraction is not None else base
