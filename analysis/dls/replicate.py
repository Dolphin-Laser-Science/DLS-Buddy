"""
analysis/dls/replicate.py
=========================

Replicate averaging: combine several TRUE repeat correlograms (same sample,
re-measured back-to-back at the same settings, so identical lag grids) into one
denoised correlogram by a plain channel-by-channel arithmetic mean of g2(tau) - 1.

The per-channel spread is reported for completeness. A correlogram's lag channels are
correlated (Schaetzel 1990), so a defensible size UNCERTAINTY does NOT come from one
averaged curve's lag channels: it comes from the spread of the per-replicate FITTED
results, the repeat-measurement route of ISO 22412. Its statistics live here too: the
derived-results averaging fits each replicate and averages the fitted parameters
(`average_fit_parameters`) or a distribution method's peaks by size rank
(`average_distribution_peaks`), both through analysis/uncertainty.replicate_mean_se.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.data_models import (
    DLSMeasurement,
    casefold_identity_name,
)
from analysis.dls._common import _measurement_q_m
from analysis.dls.distributions import one_node_resolution_log_step
from analysis import uncertainty as unc
from analysis.uncertainty import ReplicateStats


@dataclass(frozen=True)
class ReplicateIdentityReport:
    """What `check_replicate_identity` records about a set it let through.

    Temperature is recorded rather than refused (the predicate's docstring has
    why): every replicate's committed value, in selection order, and their span,
    max - min, unrounded. The span is 0.0 for an identical set and the report
    carries it then too: a record of provenance, not a warning, and not a verdict
    on sameness.
    """
    temperatures_K: Tuple[float, ...]
    temperature_span_K: float


@dataclass
class AveragedCorrelogramResult:
    """The channel-by-channel mean of several replicate correlograms.

    A "true replicate set" is the same sample re-measured back-to-back on the
    same instrument at the same settings (e.g. the SMALS 10-run latex set), so every run
    lands on the IDENTICAL lag-time grid. Averaging then is a plain element-wise
    mean of g2(tau) - 1, which denoises the curve without distorting it.

    The per-channel spread is reported for completeness. A correlogram's lag
    channels are correlated (Schaetzel 1990), so a defensible size UNCERTAINTY does
    NOT come from one averaged curve's lag channels: it comes from the spread of the
    per-replicate FITTED results, the repeat-measurement route of ISO 22412, handled
    separately by the controller's derived-results averaging
    (analysis/uncertainty.replicate_mean_se).
    """
    delay_times_s: np.ndarray          # the shared lag grid (identical across runs)
    mean_g2m1: np.ndarray              # channel-by-channel mean of g2 - 1
    sd_g2m1: np.ndarray                # per-channel sample SD across replicates (ddof=1)
    sem_g2m1: np.ndarray               # per-channel SD / sqrt(n)
    n_replicates: int
    # carried identity (all replicates share these -- enforced by
    # check_replicate_identity, not merely assumed; taken from the first)
    q_m_inv: float
    # what the identity check recorded rather than refused: every replicate's
    # temperature and their span (`ReplicateIdentityReport`)
    identity: ReplicateIdentityReport
    # each run's least-squares scale against the mean curve, in input order, their mean
    # 1 by construction: a provenance datum, not a verdict (why it is recorded, and its
    # formula, at `average_replicate_correlograms`). NaN for every run when the mean
    # curve has no scale (all zero, or non-finite).
    run_amplitudes: Tuple[float, ...]


def check_replicate_identity(
    measurements: List[DLSMeasurement],
    rtol: float = 1e-6,
) -> ReplicateIdentityReport:
    """Raise ValueError unless every measurement is a true replicate of the first;
    return what was recorded about the set.

    THE one answer to "are these the same measurement, repeated?", shared by both
    averaging paths: correlogram averaging (below) and the controller's
    derived-results averaging. (The DDLS fit settles its own identity question
    once, across every bucket, with the same shared sample_key comparison -- see
    run_ddls.) One check, so a field cannot go missing from one copy of it.

    The REFUSAL is deliberate (combination doctrine rule 1's backstop,
    core/data_models.py; it refuses a category error): a mean
    over non-replicates describes no real condition, and the replicate +/- is the
    platform's only honest single-sample dynamic SE precisely BECAUSE the inputs
    are true repeats (invariant 8 / ISO 22412). The fields with a per-run drift or a
    tolerance that cannot be sized (temperature and the three uncompared fields
    below) are not refused, and the "user knows better" cases have data-side
    remedies -- correct the metadata, which the user owns -- that beat an override.

    SEVEN fields must agree: polymer, solvent, angle, wavelength, concentration,
    mw_fraction, analyzer_geometry. Each is a name, a category, an instrument
    setting, or a quantity the user enters once per sample -- none has a per-run
    drift mechanism, so the check has no false-refusal surface to size.

    TEMPERATURE is RECORDED, never refused. It is the one identity field with a
    per-run drift mechanism: the bath readback drifts about 0.01 K between runs of
    one sample, and any bucket edge splits such a set, refusing one triple while
    passing another of the same spread. The constraint and its home: combination
    doctrine rule 2 (core/data_models.py), under invariant 4's flag-not-refuse
    principle. The returned report carries every run's committed temperature and
    their span, unrounded, so no bucket edge survives into the disclosure. The
    callers record it as provenance (the correlogram average on every set, a zero
    span included; the derived static point's note and the written replicate Rh's
    label when it is nonzero), and the average inherits the FIRST replicate's
    temperature, as it does the three uncompared fields below.

    THREE physical fields are deliberately NOT compared: ``viscosity_Pa_s``,
    ``solvent_refractive_index`` and ``solute_refractive_index``. The reason is the
    same for all three, and no tolerance on them has a right size (a tight one, 1e-6,
    refuses real replicate sets; one sized against water, 1e-2, refuses reline and
    glycerol repeats):

        The program cannot validate that a solvent property matches the solvent it
        is labelled with. A single mislabelled file yields a wrong size whether or
        not two files are averaged, and two consistently-mislabelled files yield a
        wrong size with every check green. Comparing these fields does not detect
        bad input -- it detects DISAGREEMENT between inputs, which is a coincidence
        (one good file, one bad) rather than the failure mode. A check that only
        fires on that coincidence does not earn a tolerance constant, so none is
        applied.

    So an averaged measurement inherits the FIRST replicate's viscosity and both
    refractive indices. Consequences, recorded rather than implied: viscosity and
    the solvent index set the size through Rh = kT / 6 pi eta D and q = 4 pi n /
    lambda sin(theta/2); the solute index sets the out-of-Rayleigh (RDG) and Mie
    distribution reweighting, where at n_medium = 1.333 a solute index of 1.45
    yields usable volume weights while 1.59 blanks the whole reweighted
    distribution to NaN. Garbage in, garbage out -- the parameters are the user's,
    as invariant 3 requires.

    Of DLSMeasurement's remaining fields, four describe the FILE rather than the
    physics -- sample_label, instrument_name, source_file, trace -- and differ
    between genuine repeats by construction.

    * polymer and solvent -- compared through THE identity-comparison function
      (strip + casefold; core.data_models.casefold_identity_name), the same one
      make_sample_key and sample_group_key use, so "are these the same sample?"
      has no private answer here.
    * angle and wavelength -- within rtol. Both are instrument settings written as
      fixed text, so they have no drift mechanism; q depends on both, so a mismatch
      means the correlograms describe different physics.
    * concentration -- within rtol when both are known; both-None passes (unknown
      is the ordinary DLS state), one-None mismatches, since unknown-vs-known is
      not proven identity. D_app = D0(1 + k_D c + ...), so a mean over two
      concentrations is the correlogram of neither and a pooled Rh +/- is not an
      ISO 22412 replicate statistic (repeats of ONE condition).
    * mw_fraction and analyzer_geometry -- EXACT string equality (both-None
      passes). Not casefolded, unlike the names above: Sample.result_for keys
      SampleResults by the raw mw_fraction, so 'A' and 'a' already address
      different result buckets, and analyzer_geometry is already normalized to a
      canonical token by DLSMeasurement.__post_init__. Geometry is identity, not
      an optic: VV and VH runs of one sample agree on every other field here, and
      Gamma_VH = Gamma_VV + 6 D_r is a physical difference (invariant 7 --
      polarized and depolarized are never conflated).

    Note this deliberately does NOT check the lag grid: derived-results averaging
    fits each replicate on its own grid and needs no shared one.
    """
    if not measurements:
        return ReplicateIdentityReport(temperatures_K=(), temperature_span_K=0.0)
    first = measurements[0]

    def _norm(s: Optional[str]) -> str:
        return casefold_identity_name(s or '')

    # start=2: measurements[1] is the SECOND run the user selected, so a 1-based
    # label for it is 2.
    for i, m in enumerate(measurements[1:], start=2):
        if _norm(m.polymer_name) != _norm(first.polymer_name):
            raise ValueError(
                f"Replicate {i} polymer ({m.polymer_name!r}) does not match the "
                f"first ({first.polymer_name!r})."
            )
        if _norm(m.solvent_name) != _norm(first.solvent_name):
            raise ValueError(
                f"Replicate {i} solvent ({m.solvent_name!r}) does not match the "
                f"first ({first.solvent_name!r})."
            )
        # Temperature is not compared here: it is recorded below (the docstring's
        # TEMPERATURE paragraph).
        for attr, label in (('angle_deg', 'angle'),
                            ('wavelength_nm', 'wavelength')):
            a, b = getattr(m, attr), getattr(first, attr)
            if not math.isclose(a, b, rel_tol=rtol, abs_tol=0.0):
                raise ValueError(
                    f"Replicate {i} {label} ({a:g}) does not match the first "
                    f"({b:g}). Replicate averaging is only valid across true "
                    f"replicates measured at the same conditions."
                )

        # Concentration takes its own arm rather than joining the loop above:
        # math.isclose RAISES TypeError on None, and None (concentration unknown or
        # not needed) is the ordinary case for DLS.
        for attr, label, unit, tol, why in (
            ('concentration_g_per_mL', 'concentration', ' g/mL', rtol,
             "The decay rate is concentration-dependent "
             "(D_app = D0(1 + k_D c + ...)), so this is a concentration series, "
             "not a replicate set."),
        ):
            a, b = getattr(m, attr), getattr(first, attr)
            if (a is None) != (b is None):
                raise ValueError(
                    f"Replicate {i} {label} ({a!r}{unit}) does not match the "
                    f"first ({b!r}{unit}): one is unknown, which is not proven "
                    f"identity. Replicate averaging is only valid across true "
                    f"replicates measured at the same conditions."
                )
            if a is not None and b is not None and not math.isclose(
                    a, b, rel_tol=tol, abs_tol=0.0):
                raise ValueError(
                    f"Replicate {i} {label} ({a:g}{unit}) does not match the "
                    f"first ({b:g}{unit}). {why}"
                )

        for attr, label, why in (
            ('mw_fraction', 'Mw fraction',
             "Fractions are analysed independently, so they are not replicates "
             "of each other."),
            ('analyzer_geometry', 'analyzer geometry',
             "Polarized and depolarized runs are never conflated: "
             "Gamma_VH = Gamma_VV + 6 D_r is a physical difference, not a "
             "repeat."),
        ):
            a, b = getattr(m, attr), getattr(first, attr)
            if a != b:
                raise ValueError(
                    f"Replicate {i} {label} ({a!r}) does not match the first "
                    f"({b!r}). {why}"
                )

    temps = tuple(float(m.temperature_K) for m in measurements)
    return ReplicateIdentityReport(temperatures_K=temps,
                                   temperature_span_K=max(temps) - min(temps))


def average_replicate_correlograms(
    measurements: List[DLSMeasurement],
    rtol: float = 1e-6,
) -> AveragedCorrelogramResult:
    """Average a set of TRUE replicate correlograms onto their shared lag grid.

    All measurements must be genuine repeats of one sample: identical lag grids
    plus the seven identity fields `check_replicate_identity` enforces (polymer,
    solvent, angle, wavelength, concentration, Mw fraction, analyzer geometry);
    their temperatures are recorded, not compared, on the result's `identity`
    report. The averaging is a plain channel-by-channel
    arithmetic mean of g2(tau) - 1 -- valid because true replicates share the
    coherence factor beta, and any small residual amplitude difference is absorbed
    by the floating beta in the subsequent fit.

    Identical lag grids are REQUIRED, not interpolated to: resampling onto a
    common grid would blend neighboring lag channels (which are already
    correlated, Schaetzel 1990) and would silently let non-replicates be averaged,
    defeating the "true replicates only" guard.

    RUN AMPLITUDES. The result also records each run's amplitude, its least-squares
    scale against the mean curve, a_i = sum_k g_ik gbar_k / sum_k gbar_k^2, so the a_i
    average to exactly 1. It is recorded because, in FCS, an amplitude change between
    repeats caused by a changing particle number is a systematic error inherent in the
    sample, not measurement scatter (Wohland, Rigler & Vogel 2001, p. 2991, the
    paragraph after Eq. 19); the program reads a DLS run's height difference the same
    way, and it follows, from the arithmetic of a mean, that one bad run shifts the mean
    curve rather than averaging out. The
    source's own remedy normalizes each curve's amplitude before an SD (its Eqs. 20-21,
    p. 2992), a different estimator. A pure height difference is harmless, since every
    fit floats beta; one that moved with the shape (dust adds its own slow decay) is
    not, and the two cannot be told apart here, so the datum is recorded for the user
    rather than acted on. The estimator is the program's own, not Wohland's
    (Theory-and-Equations-Guide §6.4).

    Parameters
    ----------
    measurements : list of DLSMeasurement
        Two or more replicate correlograms.
    rtol : float
        Relative tolerance for the identical-grid and matching-optics checks.

    Returns
    -------
    AveragedCorrelogramResult

    Raises
    ------
    ValueError
        If fewer than two measurements are given, the lag grids are not
        identical (same length and values within rtol), or the identity/optics
        fields do not match across the set (temperature is never a cause).
    """
    n = len(measurements)
    if n < 2:
        raise ValueError(
            f"Replicate averaging needs at least two correlograms, got {n}."
        )

    first = measurements[0]
    grid = first.delay_times_s

    # 1) Identical lag grids (same length, same values). No interpolation.
    # start=2 for the same reason check_replicate_identity uses it: measurements[1] is
    # the SECOND run the user selected. Both guards must name one run by one number.
    for i, m in enumerate(measurements[1:], start=2):
        if m.delay_times_s.shape != grid.shape:
            raise ValueError(
                f"Replicate {i} has {m.delay_times_s.size} lag channels but the "
                f"first has {grid.size}. Correlogram averaging requires identical "
                f"delay times (true replicates from one instrument/setting). Use "
                f"'average derived results' instead to average fits across runs "
                f"whose delay times differ."
            )
        # A tiny grid-scaled atol (not 0): a pure-relative compare demands an EXACT
        # match on a leading tau=0 channel (rtol*0 == 0), so sub-ns float drift there
        # would wrongly reject genuine replicates. atol stays far below the first real
        # lag channel, so distinct grids still differ.
        grid_atol = 1e-9 * float(np.max(np.abs(grid))) if grid.size else 0.0
        if not np.allclose(m.delay_times_s, grid, rtol=rtol, atol=grid_atol):
            raise ValueError(
                f"Replicate {i}'s delay times differ from the first. "
                f"Correlogram averaging requires identical delay times; these are "
                f"not the same measurement settings. Use 'average derived "
                f"results' to average fits across runs whose delay times differ."
            )

    # 2) Matching identity / optics / concentration / fraction; temperature recorded.
    identity = check_replicate_identity(measurements, rtol=rtol)

    stack = np.vstack([m.correlogram for m in measurements])   # (n, n_channels)
    mean_g2m1 = stack.mean(axis=0)
    sd_g2m1 = stack.std(axis=0, ddof=1)
    sem_g2m1 = sd_g2m1 / math.sqrt(n)

    # The per-run amplitude (the docstring's RUN AMPLITUDES paragraph). The curves are
    # divided by the mean curve's largest magnitude first, which leaves every a_i
    # unchanged and keeps both sums near 1, so neither overflows nor underflows at any
    # input scale; a mean curve with no finite, nonzero scale has no amplitude.
    scale = float(np.max(np.abs(mean_g2m1))) if mean_g2m1.size else 0.0
    if math.isfinite(scale) and scale > 0.0:
        unit = mean_g2m1 / scale
        run_amplitudes = tuple(float(a) for a in (stack / scale) @ unit / float(unit @ unit))
    else:
        run_amplitudes = (float('nan'),) * n

    return AveragedCorrelogramResult(
        delay_times_s=np.array(grid, dtype=float),
        mean_g2m1=mean_g2m1, sd_g2m1=sd_g2m1, sem_g2m1=sem_g2m1,
        n_replicates=n, q_m_inv=_measurement_q_m(first), identity=identity,
        run_amplitudes=run_amplitudes,
    )


# ---------------------------------------------------------------------------
# The replicate statistics of the derived-results averaging
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AveragedParameter:
    """One fitted parameter averaged over the replicate fits that reached the mean
    (`average_fit_parameters`).

    `stats` is the replicate statistic over every value (`replicate_mean_se`: the mean,
    the sample SD and SD/sqrt(N), GUM 4.2.3, Eq. 5). `n_on_bound` counts the fits whose
    value is the bound the fit imposes rather than a measurement; where it is nonzero
    the spread is a spread over bounds, which measures no reproducibility, so `sd` and
    `sem` are None while the mean stays (a computed value is reported, invariant 4)."""
    name: str
    stats: ReplicateStats
    n_on_bound: int = 0

    @property
    def mean(self) -> float:
        return self.stats.mean

    @property
    def n(self) -> int:
        return self.stats.n

    @property
    def sd(self) -> Optional[float]:
        return None if self.n_on_bound else self.stats.sd

    @property
    def sem(self) -> Optional[float]:
        return None if self.n_on_bound else self.stats.sem

    @property
    def sem_absent(self) -> str:
        """Why `sem` is None, a key of `core.notes.NO_PM_REASONS` ('' where it is reported):
        'on_bound' where a fit's value rests on a bound, else the replicates' own reason."""
        return 'on_bound' if self.n_on_bound else self.stats.sem_absent


def average_fit_parameters(values: Mapping[str, Sequence[float]], *,
                           on_bound: Optional[Mapping[str, int]] = None
                           ) -> Tuple[AveragedParameter, ...]:
    """Each fitted parameter's replicate mean +/- SD/sqrt(N), in the order of `values`.

    The repeat-measurement route ISO 22412 states precision by (Sec. 10.1, printed
    p. 13, and Sec. 10.3, printed p. 14: the standard deviation of repeats), with GUM
    4.2.3's estimator of the mean's standard error. `values` maps each parameter's
    display name to the values the replicate fits returned for it, one per fit that
    reached the mean; the caller drops a fit from every list at once, so the lists are
    parallel. `on_bound` maps a name to how many of those fits returned the bound the fit
    imposes for that parameter rather than a measurement; such a row reports its mean
    without a +/- (`AveragedParameter`).

    Inputs not prescribed by the source: the withhold of a row whose value is its bound in
    any fit (a value that is the bound is no measurement, so a spread over it is no
    reproducibility), and which fits reach the mean, which the caller decides."""
    counts = on_bound or {}
    return tuple(AveragedParameter(name=name, stats=unc.replicate_mean_se(vals),
                                   n_on_bound=int(counts.get(name, 0)))
                 for name, vals in values.items())


@dataclass(frozen=True)
class AveragedPeakPosition:
    """One size rank of a distribution replicate average (`average_distribution_peaks`).

    `position` is 1-based: the k-th smallest-Rh peak of each replicate that lined up at
    least k peaks; `replicates` are those replicates' indices, in the caller's order.
    `stats` is the replicate statistic of the peaks' positions, carrying the grid's
    resolution term when every averaged peak is a quantized reading
    (`replicate_mean_se`'s `resolution`). `weight_mean` is the mean of the peaks'
    intensity-weight fractions."""
    position: int
    replicates: Tuple[int, ...]
    stats: ReplicateStats
    weight_mean: float

    @property
    def n_resolved(self) -> int:
        return len(self.replicates)


def average_distribution_peaks(peaks: Sequence[Sequence], distributions: Sequence
                               ) -> Tuple[AveragedPeakPosition, ...]:
    """Average a distribution method's peaks across replicates, positionally.

    `peaks` holds each replicate's lined-up peaks in Rh-ascending order, `distributions`
    the distribution each list was resolved from, in the same order. Position k averages
    the k-th-smallest-Rh peak over every replicate that has at least k: mean +/-
    SD/sqrt(N) of each peak's POSITION, its lobe's geometric mean
    (`DistributionPeak.mean_rh_nm`), never the node with the most weight, which is
    quantized to the Rh grid. Where every averaged peak carries its weight on one interior
    node, the position IS a node, and the +/- carries the grid's resolution in quadrature
    (`replicate_mean_se`'s `resolution`, `one_node_resolution_log_step`); a one-node peak
    on the grid's first or last node gets no term, its true position possibly beyond the
    grid.

    Inputs not prescribed by the source: the alignment by size rank, the peak's position
    taken as its lobe's geometric mean, the all-or-none gate on the resolution term (every
    averaged peak a one-node interior reading), the reading's cell taken centered on it in
    ln Rh, the grid's variable, so its width in nm is 2 R sinh(h/2), and the largest grid
    step taken over the replicates; the grid's equal steps in ln Rh are this program's grid.
    Cited: z = ln Gamma, the variable of the inversion's grid (Provencher 1992 Eq. 4, printed
    p. 96), equal steps in it being equal steps in ln Rh since Gamma is proportional to 1/Rh
    at fixed q, T and viscosity; a reading standing for any value within half a step of it
    (GUM F.2.2.1, printed p. 64)."""
    counts = [len(p) for p in peaks]
    max_k = max(counts) if counts else 0
    out = []
    for k in range(max_k):
        idx = tuple(i for i, p in enumerate(peaks) if len(p) > k)
        at_k = [(peaks[i][k], distributions[i]) for i in idx]
        rhs = [pk.mean_rh_nm for pk, _d in at_k]
        wts = [pk.weight_fraction for pk, _d in at_k]
        # The grid's resolution enters only when EVERY averaged peak is a quantized
        # reading, one weighted node inside the grid: a mixed set has spread and a
        # multi-node mean is continuous, so either would double-count it. The replicates
        # share one grid by construction (one set of fit inputs); the largest step is
        # taken so that a grid that differed could only widen the ±.
        steps = [one_node_resolution_log_step(d, pk) for pk, d in at_k]
        resolution = None
        if steps and all(h is not None for h in steps):
            finite = [r for r in rhs if math.isfinite(r)]
            if finite:
                # The reading's cell is centered on it in ln Rh, the grid's variable, from
                # R e^(-h/2) to R e^(h/2), so its width in nm is 2 R sinh(h/2), formed with
                # no cancellation at a fine grid's small h. The program's own form: within
                # 0.2 % of the RMS error of a reading off that cell for a step h up to
                # 0.77, a 10-point grid over 1-1000 nm (Theory-and-Equations-Guide §6.4).
                h = max(steps)
                resolution = float(np.mean(finite)) * (2.0 * math.sinh(0.5 * h))
        stats = unc.replicate_mean_se(rhs, resolution=resolution)
        out.append(AveragedPeakPosition(
            position=k + 1, replicates=idx, stats=stats,
            weight_mean=float(np.mean(wts)) if wts else float('nan')))
    return tuple(out)
