"""
analysis/sls_replicate.py
=========================

Replicate averaging of SLS series: two or more repeat angular series of one sample at one
concentration, or all with none entered, averaged angle by angle into one series whose every
point carries the standard error of its mean intensity and the number of series averaged
into it (`SLSMeasurement.intensity_se` and `replicate_counts`). It is the static sibling of the
correlogram average in `analysis.dls.replicate`, and like it an act the user takes on
series they know to be repeats: `check_series_replicate_identity` refuses a set that cannot
be one, and the user's selection is what says the rest are.

The statistics are the GUM's Type A evaluation of n repeated observations (JCGM 100:2008
(GUM), all on p. 10), applied at each angle to the n series' intensities: the arithmetic
mean (sec. 4.2.1, Eq. 3), the experimental standard deviation s with n - 1 in its
denominator (sec. 4.2.2, Eq. 4), and the experimental standard deviation of the mean,
s / sqrt(n) (sec. 4.2.3, Eq. 5), computed by `analysis.uncertainty.replicate_mean_se`.
The light-scattering texts consulted for this module report no standard error across
repeated whole scans, so this is the canonical metrological evaluation applied to scans,
not a light-scattering paper's procedure. It assumes the scans vary independently: where
they are correlated, for example by a drift in time, the mean and its standard deviation
may be inappropriate estimators (GUM sec. 4.2.7, p. 11).

What the average records besides the series (`SLSReplicateRecord`): every input's
temperature and their span, since temperature is recorded rather than compared, and the
largest relative difference between the repeats at any angle with the angle where it sits,
a value reported with no limit applied to it.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from core.data_models import (SLSMeasurement, polarization_state, round_angle_for_identity,
                              round_concentration_for_identity)
from analysis.derived_sls import pairwise_rate_spread
from analysis.sls import same_angles
from analysis.uncertainty import replicate_mean_se

__all__ = ['AveragedSLSSeries', 'SLSReplicateRecord', 'average_replicate_series',
           'check_series_replicate_identity']


@dataclass(frozen=True)
class SLSReplicateRecord:
    """What an average of repeat SLS series records beside the averaged series.

    ``temperatures_K`` holds every input's temperature (K), in input order, and
    ``temperature_span_K`` their max - min, unrounded, 0.0 for a set at one temperature:
    temperature is recorded, never compared (`check_series_replicate_identity`).

    ``spread`` is the largest, over the angles, of the repeats' (max - min) / min at one
    angle (`analysis.derived_sls.pairwise_rate_spread`, the statistic the static points
    derived from DLS runs report), dimensionless, and ``spread_angle_deg`` the first input's
    angle (degrees) where it sits, the first such angle in that input's order on a tie. Both
    are None unless every intensity of every input is above zero, since the statistic
    divides by the smallest. A value, never a verdict: no limit is applied to it.
    """
    temperatures_K: Tuple[float, ...]
    temperature_span_K: float
    spread: Optional[float]
    spread_angle_deg: Optional[float]


@dataclass(frozen=True)
class AveragedSLSSeries:
    """An average of repeat SLS series: the averaged series, with its per-point replicate
    record, what the averaging recorded about its inputs, and how many series it averaged."""
    measurement: SLSMeasurement
    record: SLSReplicateRecord
    n_replicates: int


def _labels(n_items: int, names: Optional[Sequence[str]]) -> List[str]:
    """The name each input is refused by: its entry in ``names``, or 'Series i' counted
    from 1, so the second input is 'Series 2'."""
    if names is None:
        return [f"Series {i}" for i in range(1, n_items + 1)]
    labels = [str(name) for name in names]
    if len(labels) != n_items:
        raise ValueError(
            f"names gives {len(labels)} name(s) for {n_items} series; give one per series.")
    return labels


def _concentration_text(c: Optional[float]) -> str:
    return "not entered" if c is None else f"{c:g} g/mL"


def _angles_text(angles_deg) -> str:
    return ", ".join(f"{float(a):g}" for a in angles_deg) + " deg"


def check_series_replicate_identity(measurements: Sequence[SLSMeasurement],
                                    names: Optional[Sequence[str]] = None) -> None:
    """Raise ValueError unless the series can be averaged as repeats of one condition.

    The refusal names the offending values and the series that holds them, by its entry in
    ``names`` when given, else as 'Series i' counted from 1 (the second input is
    'Series 2'). Each later series is compared with the first. The checks, in order:

    1. At least two series: an average of one is that series, with no spread to report.
    2. No input carries a replicate record (``intensity_se`` or ``replicate_counts``): such
       a series is itself an average, or a static series derived from DLS runs' mean count
       rates, and an average never enters another average (combination doctrine rule 1,
       core/data_models.py). Counted beside its own sources it adds no scatter but raises
       n; beside independent runs it counts as one repeat while carrying a fraction of one
       run's variance; either way the standard error under-reports.
    3. One concentration, compared in its identity form (`round_concentration_for_identity`,
       the form the sample key groups by). Series with no concentration entered all pass; a
       mix of one entered and one not is refused, since unknown against known is not proven
       identity. An SLS series holds one concentration, so a mean over two would be a
       record of neither.
    4. One Mw fraction, by exact equality (two series with none pass): each fraction is its
       own ladder, analysed apart.
    5. One polarization state of the analyser geometry
       (`SLSMeasurement.analyzer_geometry`, compared through
       `core.data_models.polarization_state`, the one mapping): VV and VH each select a
       polarization, and polarized and depolarized intensities are different measurements,
       never repeats of each other; 'VU' (no analyser) and no geometry stated are one
       unpolarized class, as that mapping and the derived static series' collation read
       them, so a VU series and an untagged one are repeats here (the DLS replicate check,
       `analysis.dls.replicate.check_replicate_identity`, compares the exact token
       instead). The average carries the first series' geometry.
    6. One angle set, as the angle identity judges it (`analysis.sls.same_angles`): the
       Rayleigh step references a series against its blank on one angle set
       (`analysis.sls.compute_excess_rayleigh_ratio`), so an average must have one too.

    NOT compared: temperature, wavelength, polymer, solvent and every optical field (the
    solvent and solute indices, dn/dc, the calibration record). Temperature is recorded,
    never refused: repeats of one condition drift by about 0.01 K between runs, so their
    temperatures differ by construction (combination doctrine rule 2, core/data_models.py),
    and `average_replicate_series` records each one. Wavelength, polymer, solvent, dn/dc and
    the solute and shell indices are the sample's, which holds one value of each for all of
    its series. The solvent index is each series' own (a run field: the library's at that
    run's temperature for a solvent the library carries, else the value its file or the
    user stated), so two series of one sample can hold different ones, and the vendor
    calibration record is each file's; neither is compared, for the DLS check's reason
    (`analysis.dls.replicate.check_replicate_identity`): no tolerance on them has a right
    size, and a disagreement detects a coincidence of one good and one bad file rather
    than bad input, so the parameters stay the user's. The average carries the first
    series' value of each.
    """
    items = list(measurements)
    if len(items) < 2:
        raise ValueError(f"Averaging needs at least two series, got {len(items)}.")
    labels = _labels(len(items), names)

    for label, m in zip(labels, items, strict=True):
        if m.intensity_se is not None or m.replicate_counts is not None:
            raise ValueError(
                f"{label} carries a replicate record (a standard error and a count at each "
                f"point): it is an average already, or a series derived from DLS runs, and "
                f"an average never enters another average. Average the series it was "
                f"made from instead.")

    first, first_label = items[0], labels[0]
    c_first = round_concentration_for_identity(first.concentration_g_per_mL)
    for label, m in zip(labels[1:], items[1:], strict=True):
        c = round_concentration_for_identity(m.concentration_g_per_mL)
        if (c is None) != (c_first is None):
            raise ValueError(
                f"{label} concentration "
                f"({_concentration_text(m.concentration_g_per_mL)}) does not match "
                f"{first_label}'s ({_concentration_text(first.concentration_g_per_mL)}): "
                f"one is not entered, which is not proven identity. Enter the "
                f"concentration of each, or of neither.")
        if c != c_first:
            raise ValueError(
                f"{label} concentration "
                f"({_concentration_text(m.concentration_g_per_mL)}) does not match "
                f"{first_label}'s ({_concentration_text(first.concentration_g_per_mL)}). "
                f"Series at two concentrations are a ladder, not repeats.")
        if m.mw_fraction != first.mw_fraction:
            raise ValueError(
                f"{label} Mw fraction ({m.mw_fraction!r}) does not match {first_label}'s "
                f"({first.mw_fraction!r}). Each fraction is analysed on its own, so "
                f"series of two fractions are not repeats.")
        if polarization_state(m.analyzer_geometry) != polarization_state(
                first.analyzer_geometry):
            raise ValueError(
                f"{label} analyzer geometry ({m.analyzer_geometry!r}) does not match "
                f"{first_label}'s ({first.analyzer_geometry!r}). Polarized and depolarized "
                f"intensities are different measurements, not repeats.")
        if not same_angles(first.angles_deg, m.angles_deg):
            raise ValueError(
                f"{label} angles ({_angles_text(m.angles_deg)}) do not match "
                f"{first_label}'s ({_angles_text(first.angles_deg)}). An average is "
                f"referenced against its blank angle by angle, so its series must share "
                f"one angle set.")


def average_replicate_series(measurements: Sequence[SLSMeasurement],
                             names: Optional[Sequence[str]] = None) -> AveragedSLSSeries:
    """Average repeat SLS series angle by angle; raise ValueError on a set that is not one
    of repeats (`check_series_replicate_identity`, which ``names`` labels).

    Each angle of the FIRST input is one point of the average, in that input's own order.
    Points pair across the inputs by the angle identity (`round_angle_for_identity`, the
    form `analysis.sls.same_angles` judges the angle set by): each input's points are sorted
    by it, stably, and the k-th of every input is one point, so two points at one angle
    inside a series pair in that series' own listed order.

    At each point, over the n intensities (`analysis.uncertainty.replicate_mean_se`; the
    GUM's sec. 4.2.1 to 4.2.3, this module's docstring):

        intensity        = (1/n) sum_k I_k
        intensity_se     = s / sqrt(n),   s^2 = sum_k (I_k - intensity)^2 / (n - 1)
        replicate_counts = n

    in the intensities' own unit. ``intensity_se`` is NaN at a point that has no spread to
    report: repeats that agree exactly there, or a spread the floats cannot represent
    (`replicate_mean_se` withholds both).

    The averaged series is the first input with those three fields written and its
    ``sample_label`` and ``source_file`` cleared, since those describe one file; every
    other field is the first input's, its temperature among them. Its angles are a copy, so
    it shares no array with an input, and no input is changed. The record is
    `SLSReplicateRecord`'s.

    Inputs not prescribed by the source: which series count as observations obtained under
    the same conditions of measurement (GUM sec. 4.2.1), here this program's concentration
    and angle identities, the Mw fraction and the analyser geometry, with temperature
    recorded and not compared (`check_series_replicate_identity`); the pairing of points by
    the angle identity; and no standard error where the repeats agree exactly, where s is
    zero and a zero would claim a precision no repeat set shows.
    """
    items = list(measurements)
    check_series_replicate_identity(items, names)
    first = items[0]
    orders = [np.argsort([round_angle_for_identity(float(a)) for a in m.angles_deg],
                         kind='stable') for m in items]
    stacked = np.array([np.asarray(m.intensities, dtype=float)[order]
                        for m, order in zip(items, orders, strict=True)])
    n_points = first.angles_deg.size
    mean = np.empty(n_points)
    sem = np.empty(n_points)
    counts = np.empty(n_points, dtype=int)
    spreads = np.empty(n_points)
    all_positive = all(bool(np.all(m.intensities > 0)) for m in items)
    for k, position in enumerate(orders[0]):
        values = stacked[:, k].tolist()
        stats = replicate_mean_se(values)
        mean[position] = stats.mean
        sem[position] = math.nan if stats.sem is None else stats.sem
        counts[position] = stats.n
        if all_positive:
            spreads[position] = pairwise_rate_spread(values)

    spread: Optional[float] = None
    spread_angle_deg: Optional[float] = None
    if all_positive:
        at = int(np.argmax(spreads))            # the first maximum, in the first's order
        spread, spread_angle_deg = float(spreads[at]), float(first.angles_deg[at])
    temperatures = tuple(float(m.temperature_K) for m in items)
    record = SLSReplicateRecord(
        temperatures_K=temperatures,
        temperature_span_K=max(temperatures) - min(temperatures),
        spread=spread, spread_angle_deg=spread_angle_deg)
    averaged = dataclasses.replace(
        first, angles_deg=np.array(first.angles_deg, dtype=float), intensities=mean,
        intensity_se=sem, replicate_counts=counts, sample_label=None, source_file=None)
    return AveragedSLSSeries(measurement=averaged, record=record, n_replicates=len(items))
