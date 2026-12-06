"""
gui/field_labels.py
===================

The single source of truth for how the GUI shows each of the data model's fields: its
user-facing label, its unit (a choice of display units for a quantity the user may enter
in several, else a fixed unit), the kind of editor it is entered in, and whether the
Data tab's runs grid may hide its column while no run holds a value. Plus a small
translator that swaps an internal field name for its label inside any user-visible
message.

`FIELD_SPECS` holds one `FieldSpec` per field a sample or a run stores
(`core.sample.SAMPLE_FIELDS` and each kind's `core.sample.RUN_FIELDS`), so a new field
is one roster entry and one row here: the Data tab builds its panel rows and grid
columns from the rosters and this table, never from a hand-listed set. The calibration
fields are not Data-tab fields; their labels live in `CALIBRATION_FIELD_LABELS`, named as
the SLS Calibration panel labels them. `field_label` reads both.

Any surface that shows a field's name reads it here (a search of the tree for
`field_labels` finds them): a row's label, or a caught exception whose text embeds the raw
field name (e.g. "polymer_name must be a non-empty string"), which
:func:`humanize_field_names` rewrites so a user reads "Solute name …" instead of the
internal `polymer_name`.

It also holds `CHAIN_TYPE_LABELS`, the label each stored chain-type value is shown under,
and :func:`has_honest_se`, which decides whether a ± is shown beside a value.

Physics-free presentation only; imports nothing but the standard library.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional


@dataclass(frozen=True)
class FieldSpec:
    """How the GUI shows one field.

    `label` is the user-facing name; the internal name for `polymer_name` is shown as
    "Solute name" (samples need not be polymers), and no label carries a unit. `quantity`
    names a `core.units` quantity the user may enter in a choice of units (the value is
    stored in the quantity's canonical unit); `unit` is a fixed unit shown, not chosen,
    for a number already in a human-scale unit; neither for a name or a dimensionless
    number. `editor` is how the value is entered: 'text' (a string), 'number', 'solvent'
    (the grouped solvent dropdown with its Other… entry), 'combo' (a fixed vocabulary) or
    'blank' (a series' choice among its sample's solvent blanks). `optional_column` lets
    the runs grid hide the field's column while no run holds a value for it.
    `sample_label` is the sample panel's label where it differs from `label`."""
    label: str
    quantity: Optional[str] = None
    unit: Optional[str] = None
    editor: str = 'text'
    optional_column: bool = False
    sample_label: Optional[str] = None


#: Every field a sample or a run stores -> how the GUI shows it.
FIELD_SPECS: Mapping[str, FieldSpec] = MappingProxyType({
    'label': FieldSpec('Label'),
    'polymer_name': FieldSpec('Solute name'),
    'solvent_name': FieldSpec('Solvent name', editor='solvent'),
    'concentration_g_per_mL': FieldSpec('Concentration', quantity='concentration',
                                        editor='number'),
    'temperature_K': FieldSpec('Temperature', quantity='temperature', editor='number',
                               sample_label='Nominal temperature'),
    'angle_deg': FieldSpec('Scattering angle', unit='°', editor='number'),
    'wavelength_nm': FieldSpec('Wavelength', unit='nm', editor='number'),
    'solvent_refractive_index': FieldSpec('Solvent refractive index', editor='number'),
    # The viscosity of the medium, ISO 22412's eta_0, named for what it is the viscosity of.
    'viscosity_Pa_s': FieldSpec('Solvent viscosity', quantity='viscosity', editor='number'),
    # A unit picker, not a fixed cps: an ALV file prints its rate in kHz, and a forced hand
    # conversion is the unit slip the plausibility note exists to catch.
    'mean_count_rate_cps': FieldSpec('Mean count rate', quantity='intensity',
                                     editor='number'),
    'solute_refractive_index': FieldSpec('Solute refractive index', editor='number'),
    'shell_refractive_index': FieldSpec('Shell refractive index', editor='number'),
    'dn_dc_mL_per_g': FieldSpec('dn/dc', unit='mL/g', editor='number'),
    'mw_fraction': FieldSpec('Mw fraction', optional_column=True),
    'solvent_blank_item_id': FieldSpec('Solvent blank', editor='blank'),
    # In the loaded intensity column's own units, which the program does not know.
    'solvent_blank_intensity_90deg': FieldSpec('Solvent blank intensity at 90°',
                                               editor='number'),
    'analyzer_geometry': FieldSpec('Polarization (DDLS)', editor='combo',
                                   optional_column=True),
    'chain_type': FieldSpec('Chain type', editor='combo'),
    'name': FieldSpec('Name'),
})

#: Calibration fields, not measurement parameters (no Data-tab row), named as the SLS
#: Calibration panel labels them so a refusal of a value reads the same there.
CALIBRATION_FIELD_LABELS: Mapping[str, str] = MappingProxyType({
    'standard_refractive_index': 'Standard refractive index',
    'standard_temperature_C': 'Standard temperature',
    'dark_count_rate': 'Dark count rate',
})

# A stored `chain_type` value -> the label a user reads for it.
CHAIN_TYPE_LABELS = {'linear': 'Linear', 'branched': 'Branched'}


def field_label(key: str) -> str:
    """The user-facing label of a field a sample or a run stores, or of a calibration
    field. KeyError for any other key."""
    spec = FIELD_SPECS.get(key)
    if spec is not None:
        return spec.label
    return CALIBRATION_FIELD_LABELS[key]


# The field names `humanize_field_names` rewrites: every field above except `name`, an
# ordinary English word a message uses as one ("an unknown solvent name"), which no
# reader would want capitalised as a field label.
_HUMANIZED = tuple(k for k in (*FIELD_SPECS, *CALIBRATION_FIELD_LABELS) if k != 'name')

# Match each field name as a whole word-run. The keys carry underscores (a word char), so
# `\b…\b` still anchors correctly and never fires inside a longer identifier. Longest keys
# first so a key that is a prefix of another can't shadow it (none are today, but this
# keeps the alternation order-independent).
_TOKEN = re.compile(
    '|'.join(rf'\b{re.escape(k)}\b' for k in sorted(_HUMANIZED, key=len, reverse=True))
)


def missing_input_lines(missing, counted: str = 'shown') -> list:
    """What a fit lacks, one line per input, as the SLS and DLS tabs print it in a grayed
    entry's tooltip and on the status line: the controller's phrase (its one home is the
    roster, `SLS_FIT_REQUIREMENTS` or `DLS_FIT_REQUIREMENTS`), the clause the requirement
    read off the selection when it wrote one, then the Data-tab row it is entered at, or
    for a count how many the selection holds against the minimum, `counted` naming what
    holds them ('shown' under the SLS mask, 'ticked' on the DLS tab)."""
    lines = []
    for m in missing:
        detail = f': {m.detail}' if getattr(m, 'detail', '') else ''
        if m.param is not None:
            where = f' (Data tab: {field_label(m.param)})'
        elif m.have is not None:
            where = f' ({m.have} {counted}, {m.need} needed)'
        else:
            where = ''
        lines.append(f'• {m.phrase}{detail}{where}')
    return lines


def humanize_field_names(text: str) -> str:
    """Replace internal data-model field tokens (``polymer_name``, ``solvent_name``,
    ``temperature_K`` …) with their user-facing labels (`field_label`) in a user-visible
    message. Tokens that name no field (e.g. raw array names) pass through unchanged."""
    return _TOKEN.sub(lambda m: field_label(m.group(0)), text)


def has_honest_se(se) -> bool:
    """Whether a ± is shown beside a value, decided by the SE alone: true for an SE that
    is present, finite and positive. The value's own finiteness is the caller's to test."""
    return bool(se is not None and math.isfinite(se) and se > 0)
