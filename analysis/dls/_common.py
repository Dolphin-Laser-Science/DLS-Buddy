"""
analysis/dls/_common.py
=======================

Shared helpers used by two or more DLS method families (cumulants, exponentials,
distributions, angular, replicate). Kept private to the package; the public API is
re-exported from ``analysis/dls/__init__.py``.

These are the low-level primitives every fit shares: the scattering vector for a
measurement, the viscosity guard, the decay-rate -> Rh conversion, the RMS-error
helper, the delay-time window (skip + tau bounds), and the distribution-method
baseline/beta/grid builders. They take data + parameters and return plain values
or arrays; none plot, write files, or mutate inputs.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple, Optional, Tuple

import numpy as np

from core.data_models import (DLSMeasurement, finite_positive, polarization_state,
                              require_rate_line, round_temperature_for_identity)
from core.notes import Note, RefusedInputs
from physics.constants import (scattering_vector_q_m, stokes_einstein_diffusion_coefficient,
                               stokes_einstein_rh)
from analysis import uncertainty as unc
# The axis-derived sample time lives with the noise models in `channel_noise`, which
# the synthetic generator imports too, and is IMPORTED here, not re-implemented: the
# engine's residual weight and the generator's noise draw must be one computation, so
# a planted draw is an oracle for the weight built from it -- exact on every channel
# of the multi-tau builder's layout (the paper's; `channel_sample_times` has the rule).
from analysis.dls.channel_noise import _channel_sample_times


def _measurement_q_m(measurement: DLSMeasurement) -> float:
    """Scattering vector q (m^-1) for a measurement, from its angle/wavelength/n."""
    return scattering_vector_q_m(
        measurement.angle_deg,
        measurement.wavelength_nm,
        measurement.solvent_refractive_index,
    )


def _no_viscosity_note(about: Tuple[str, ...] = ('rh_nm',)) -> Note:
    """The note every degrading fit attaches to its blank Rh when viscosity is absent, so
    the NaN says why on each display and export surface: one home, shared by every arm
    and the pooled fits so they cannot drift apart. `about` names the carrying class's
    own Rh attribute(s)."""
    return Note('no_viscosity', about)


def _usable_input(value) -> bool:
    """Whether `value` is a usable Stokes-Einstein input (a temperature, a viscosity or a
    diffusion coefficient): finite and above zero (`core.data_models.finite_positive`, the
    one test of a reported value), the values `physics.constants.stokes_einstein_rh`
    accepts. Every guard on a radius and every note naming a missing input here read it, so
    a radius is never withheld on one test and its cause named on another."""
    return bool(finite_positive(value))


def size_range_applies(measurement) -> bool:
    """Whether a fit of `measurement` is judged against the technique's size range: False
    exactly for a run whose analyzer geometry selects the depolarized state, 'VH' by
    `core.data_models.polarization_state`, the one mapping. A VV run, a VU or untagged run
    (the unpolarized class) and an object that carries no `analyzer_geometry` are judged.

    The depolarized correlation function decays at q^2 D + 6 Theta, its rate carrying the
    rotation with the translation (Berne & Pecora 2000, Eq. 7.3.18, p. 122), so the
    Stokes-Einstein radius read from a VH rate is no size, and the size range says nothing
    about it on either tail: neither the ceiling's flag nor the floor's flag is raised on
    it (`cumulants.size_range_check`, `cumulants.CUMULANT_MIN_RH_NM`). That consequence is
    derived here from that equation; no source states a size range for a VH rate. Nor is a
    sub-floor VH rate flagged as a possible short-lag artifact: recognising one is the
    user's, and dropping the leading channels it sits in removes it (`apply_tau_window`). A
    VH fit keeps every other verdict, the lag window's first among them, and its Rh is
    still the Stokes-Einstein value of its rate.

    The one reading of that rule for the fits of one run (the cumulant's two arms, the
    single, double and stretched exponentials) and the pooled size checks (Γ vs q², D vs
    c, the mode family): each calls this, or `size_range_applies_to_state` where it holds
    the run's state already. The distribution fits' peaks do not read it yet:
    `distributions.find_distribution_peaks` still judges a VH run's peak against both
    tails.

    Inputs not prescribed by the source: the rule itself, derived from Eq. 7.3.18 as above;
    and a run's polarization, read from its analyzer-geometry tag, which is the user's."""
    return size_range_applies_to_state(
        polarization_state(getattr(measurement, 'analyzer_geometry', None)))


def size_range_applies_to_state(state: Optional[str]) -> bool:
    """`size_range_applies` for a run whose polarization state is already read
    (`core.data_models.polarization_state`: 'VV', 'VH' or None), as a mode point holds
    its run's: False exactly for 'VH'."""
    return state != 'VH'


def _require_viscosity(measurement: DLSMeasurement) -> float:
    """Return the measurement viscosity (Pa.s), or raise if it is missing.

    Viscosity is needed only to convert a decay rate to a hydrodynamic radius
    (Stokes-Einstein). Decay rates and diffusion coefficients do not need it. The
    refusal is a `RefusedInputs` carrying the `no_viscosity` note, so a caller that
    relays it names the cause.
    """
    if measurement.viscosity_Pa_s is None:
        raise RefusedInputs(
            (_no_viscosity_note(),),
            "This run has no viscosity, which is required to compute a "
            "hydrodynamic radius (Rh). Set viscosity_Pa_s on the run, or "
            "use the decay rate / diffusion coefficient outputs, which do not "
            "need viscosity."
        )
    return measurement.viscosity_Pa_s


class PooledViscosity(NamedTuple):
    """The Stokes-Einstein inputs of a pooled line (`pooled_stokes_einstein_inputs`): the
    temperature and viscosity it turns its D into a radius with, the indices of the runs
    it was handed that carry no usable viscosity (`without`), and the fields whose values
    differ among the runs that do (`differs`, in the `pooled_runs_differ` row's field
    words). A result carrying one reads `without` against the measurements that result was
    handed, in their order."""
    temperature_K: Optional[float]
    viscosity_Pa_s: Optional[float]
    without: Tuple[int, ...] = ()
    differs: Tuple[str, ...] = ()


def pooled_stokes_einstein_inputs(measurements) -> PooledViscosity:
    """The temperature and viscosity a pooled line's Stokes-Einstein reads, from the runs in
    the order they are handed: both from one run, since a viscosity is a property at its
    temperature, the first carrying a usable temperature and a usable viscosity
    (`_usable_input`: finite and above zero, the values Stokes-Einstein takes), else the
    first carrying a usable viscosity. One rule for every pooled line: each hands
    it only the runs whose rate enters its fit (Gamma vs q^2 and D vs c their usable
    points, DDLS its entered runs, a mode family its picked points' runs), so a dropped run
    never sets the scale; a run without a viscosity stays in the line, since its decay rate
    and D need none, and is listed in `without`, which the pooled result carries as its
    `pooled_viscosity`.

    `differs` names the fields that differ among the runs carrying a usable viscosity:
    'viscosity', compared exactly, and 'temperature', compared by the sample's identity
    bucket (`round_temperature_for_identity`). With no such run the viscosity is None and
    the temperature the first run's (None for no run), so a line reports no radius and its
    `no_viscosity` precondition. A DLSMeasurement always carries a usable temperature and
    a run's committed params may not: a line whose returned temperature is not usable
    reports no radius either, and its `no_temperature` precondition. `measurements` holds
    anything carrying `temperature_K`
    and `viscosity_Pa_s`: a DLSMeasurement, or a run's committed params read the same
    way."""
    runs = list(measurements)
    eta_carriers = [i for i, m in enumerate(runs) if _usable_input(m.viscosity_Pa_s)]
    full = [i for i in eta_carriers if _usable_input(runs[i].temperature_K)]
    carriers = full or eta_carriers
    without = tuple(i for i in range(len(runs)) if i not in eta_carriers)
    if not carriers:
        return PooledViscosity(runs[0].temperature_K if runs else None, None, without)
    first = runs[carriers[0]]
    buckets = {None if runs[i].temperature_K is None
               else round_temperature_for_identity(runs[i].temperature_K)
               for i in eta_carriers}
    differs = tuple(field for field, n in (
        ('temperature', len(buckets)),
        ('viscosity', len({float(runs[i].viscosity_Pa_s) for i in eta_carriers}))) if n > 1)
    return PooledViscosity(first.temperature_K, first.viscosity_Pa_s, without, differs)


def _runs_differ_notes(pooled: Optional[PooledViscosity], about: Tuple[str, ...],
                       radius: float) -> Tuple[Note, ...]:
    """The `pooled_runs_differ` record of each field `pooled.differs` names, with the value
    the line used, about the line's radius `about`, whose value is `radius`: one home for
    every pooled line's mint, as `_no_viscosity_note` is for the blank radius. () when
    `pooled` is None, and when `radius` is not finite: Stokes-Einstein then used no value,
    and "is used" would name something that did not happen."""
    if pooled is None or not math.isfinite(radius):
        return ()
    return tuple(Note('pooled_runs_differ', about,
                      {'field': field, 'value': value, 'unit': unit})
                 for field, value, unit in (('temperature', pooled.temperature_K, 'K'),
                                            ('viscosity', pooled.viscosity_Pa_s, 'Pa·s'))
                 if field in pooled.differs)


class _WeightNotFormed(ValueError):
    """The sourced residual weight was not formed, and why: `cause` is the key of the
    refusal's cause in the minting module's table of fallback causes (None when the
    refusal named none), the message the refusal's own. A `ValueError`, so a caller that
    catches one still catches it; it never leaves a fit, which falls back on it."""

    def __init__(self, cause: Optional[str], message: str) -> None:
        super().__init__(message)
        self.cause = cause


# The fraction of its initial amplitude that ISO 22412:2017 requires a correlogram's
# RETAINED fit range to reach. Annex A.1.2 (printed p. 20) fixes
# the range kept for the cumulant fit as [G2(tau_1) - A] > [G2(tau_j) - A] > a hundredth of
# [G2(tau_1) - A], "with at least one value smaller than" a FIFTIETH of it. The 1/50 is the
# binding half -- the point the range must REACH, where the /100 only bounds where it may
# stop. The "shall be discarded" clause printed next in that paragraph governs the
# POSITIVITY requirement that follows, not this reach, for which ISO states no consequence.
_ISO_RETAINED_RANGE_DECAY_FACTOR = 50.0

# Smallest decay completeness -- Gamma * (lag span), the relaxation times the measured lag
# range covers -- at which a mode's rate is a MEASUREMENT rather than an extrapolation past
# the end of the data. A documented, overridable default per invariant 4; the criterion it
# comes from, and how far it is ISO's rather than ours, are in _decay_completeness_check.
#
# Written as its ISO relation, not as the literal 1.96, so the relationship is what the code
# asserts: [G2(tau) - A] goes as |g1|^2 = exp(-2 Gamma tau), so "reach 1/50 of the
# initial amplitude" is 2 Gamma dtau >= ln(50).
MIN_DECAY_COMPLETENESS = math.log(_ISO_RETAINED_RANGE_DECAY_FACTOR) / 2.0


# The DATA-LEVEL form of the very same ISO criterion MIN_DECAY_COMPLETENESS states as a
# rate: the retained range must reach 1/50 of its initial amplitude. One constant behind
# both, so the two arms cannot drift to different standards -- the rate form assumes an
# exponential decay law, the data form assumes nothing, and it is one sentence either way.
# Xu (2000) p. 241 gives an independent, stricter version; this program uses ISO's. See
# `_lowest_observed_acf_ratio` and the Theory guide for both, and for Xu's other half --
# a first lag too long to catch the fastest motion, deliberately out of scope here.
MAX_RETAINED_ACF_RATIO = 1.0 / _ISO_RETAINED_RANGE_DECAY_FACTOR



class RateLine(NamedTuple):
    """One line of decay rates against q^2 (`fit_rate_line`). `d_m2_s` and `d_se` are the
    slope `line` selects and its ±; `intercept_s_inv`, `intercept_se`, `r_squared` and
    `intercept_relative` (the intercept over the mean rate) are the free-intercept line's
    in either position. `preconditions` are the notes that fail a radius read from D,
    `records` how the free line was obtained. `d_se_absent` and `intercept_se_absent` say
    why each ± is None: the key of `core.notes.NO_PM_REASONS` the fit that withheld it
    gave, '' where it is reported, where no fit was made (a free line not fitted), or where
    the fit gave one that the rescale carried past the float range, which
    `core.notes.no_pm_notes` names as a value that is not finite. `n` is the points the line
    reported as D is fitted to, the count its ± rests on (`core.notes.se_basis`); 0 where no
    fit was made."""
    line: str
    d_m2_s: float
    d_se: Optional[float]
    intercept_s_inv: float
    intercept_se: Optional[float]
    r_squared: float
    intercept_relative: float
    preconditions: Tuple[Note, ...]
    records: Tuple[Note, ...]
    d_se_absent: str = ''
    intercept_se_absent: str = ''
    n: int = 0


#: The values a result reports from the free line in both positions of the switch: its
#: intercept, R² and the intercept over the mean rate, which a note about the values a
#: line's points move names beside D and Rh (an average beside its sources).
FREE_LINE_VALUES: Tuple[str, ...] = ('intercept_s_inv', 'r_squared', 'intercept_relative')
#: The same with the intercept's ±: every field a note about the rates the line rests on
#: names (a point verdict), and the free line's own record (`fit_rate_line`).
FREE_LINE_FIELDS: Tuple[str, ...] = (*FREE_LINE_VALUES, 'intercept_se')


def fit_rate_line(q2_m2, gamma_s_inv, line: str = 'origin',
                  estimator: str = 'hc3') -> RateLine:
    """The slope D of decay rates against q^2, and the free-intercept line beside it.

    "The slope of this plot gives the coefficient of self-diffusion" (Berne & Pecora 2000,
    Eq. 5.4.15, p. 60), and for translational diffusion the rates "should fall on a
    straight line with slope D and zero intercept" (Russo 2021 Ch. 12, p. 472). `line` names the
    slope reported as D: 'origin' fits Gamma = D q^2 (`unc.through_origin_fit`),
    'free' fits Gamma = D q^2 + b, the form of the fit Russo 2021 prints on that page. The
    free line is fitted in both positions, for its intercept, R^2 and intercept over the
    mean rate: a linear fit over the whole q range that "leads to a significant deviation
    from the zero intercept" indicates "the presence of additional relaxation processes"
    (Schärtl 2007 p. 134). The program names no cause and holds no threshold on them.

    The free line is `unc.linear_fit` on u = q^2 / max(q^2), carried back by the exact
    rescale (derived here): the slope and its ± over max(q^2); the intercept, its ± and R^2
    as fitted, since a linear rescale of the abscissa leaves the residuals unchanged. It
    is the reparameterization the q^2 + q^4 form of `modes.fit_mode_family` fits on; on the
    raw abscissa, about 1e14 m^-2, the solver truncates the intercept column. Every ± is
    the standard error `estimator` gives as the fit returns it (`unc.se_or_none`), None
    where the fit returns none or the rescale leaves it no finite number, and why the fit
    returns none is that fit's own word for the coefficient (`RateLine.d_se_absent`,
    `intercept_se_absent`), never re-derived here. A
    free line whose coefficients are not finite, or that the solver fitted on less than its
    full design, is not reported: NaN values, no ±, and a `free_line_not_fitted` record
    naming which, never another slope in its place.

    The selected D enters a radius only when it is finite and above zero, the one
    predicate of both positions; a D that is not names its failure as a precondition
    (`d_not_finite`, `d_nonpositive`), about D and the radius read from it.

    Inputs not prescribed by the source: 'free' as the slope reported as D, which Russo
    2021 p. 472 prints only as a worked example beside the line through the origin; the
    abscissa u = q^2 / max(q^2) the free line is fitted on (derived here, an exact linear
    rescale); the points unweighted, as the fit Russo prints them, no source read stating
    a weight; and the ± estimator, the toolkit's HC3 unless the caller names OLS.

    Raises ValueError for a `line` not in `RATE_LINES`."""
    require_rate_line(line)
    q2 = np.asarray(q2_m2, dtype=float)
    gamma = np.asarray(gamma_s_inv, dtype=float)
    nan = float('nan')
    free_d, free_d_se = nan, None
    intercept, intercept_se, r2, rel = nan, None, nan, nan
    free_d_absent = intercept_absent = ''
    free_n = 0
    reason = None
    s = float(np.max(q2))
    if not math.isfinite(s):
        reason = 'coefficients not finite'
    elif not s > 0:
        reason = 'rank-deficient design'
    else:
        lf = unc.linear_fit(q2 / s, gamma, estimator)
        if not (math.isfinite(lf.slope) and math.isfinite(lf.intercept)):
            reason = 'coefficients not finite'
        elif lf.rank_deficient:
            reason = 'rank-deficient design'
        else:
            # The exact rescale back to q^2: Gamma = alpha u + b with u = q^2 / s gives
            # D = alpha / s, its ± over s; the intercept, its ± and R^2 are unchanged.
            slope_se = unc.se_or_none(lf.slope_se)
            free_d = float(lf.slope) / s
            free_d_se = None if slope_se is None else unc.se_or_none(slope_se / s)
            intercept = float(lf.intercept)
            intercept_se = unc.se_or_none(lf.intercept_se)
            free_d_absent, intercept_absent = lf.slope_se_absent, lf.intercept_se_absent
            free_n = int(lf.n)
            r2 = lf.r_squared
            gbar = float(np.mean(gamma))
            rel = intercept / gbar if (math.isfinite(gbar) and gbar != 0) else nan
    records: Tuple[Note, ...] = ()
    if reason is not None:
        about = FREE_LINE_FIELDS
        if line == 'free':
            about += ('d_m2_s', 'd_se', 'rh_nm', 'rh_se')
        records = (Note('free_line_not_fitted', about, {'reason': reason}),)
    if line == 'origin':
        origin = unc.through_origin_fit(q2, gamma, estimator)
        d, d_se = float(origin.slope), unc.se_or_none(origin.slope_se)
        d_absent, n = origin.slope_se_absent, int(origin.n)
    else:
        d, d_se, d_absent, n = free_d, free_d_se, free_d_absent, free_n
    if not math.isfinite(d):
        preconditions: Tuple[Note, ...] = (Note('d_not_finite', ('d_m2_s', 'rh_nm')),)
    elif not d > 0:
        preconditions = (Note('d_nonpositive', ('d_m2_s', 'rh_nm'), {'d': d, 'limit': 0.0}),)
    else:
        preconditions = ()
    return RateLine(line, d, d_se, intercept, intercept_se, r2, rel, preconditions, records,
                    d_absent, intercept_absent, n)


def _lowest_observed_acf_ratio(g2m1) -> float:
    """The LOWEST normalized ACF reached anywhere in the fitted window, over its first value.

    ISO 22412 A.1.2 asks for "at least ONE value smaller than [G2(tau_1) - A]/50" -- a
    minimum over the retained range, not the value at the end. That distinction is the whole
    behaviour of this helper. A healthy correlogram's tail is noise scattered about zero, so
    whichever channel happens to land last can sit back above the threshold long after the
    decay finished; the minimum does not have that failure, so the faithful reading is also
    the robust one. Xu (2000) p. 241 prints a stricter threshold, 0.005, for the same test.

    Model-free by construction, which is why the KWW arm uses it: it asks the correlogram
    rather than a fitted decay law, so no per-model algebra enters and a model that absorbs
    an undecayed mode into a SHAPE parameter cannot hide it (a stretched exponential does
    exactly that: its stretch exponent falls while tau_c stays short, so a tau_c-based
    measure reads the decay as complete).

    g2-1 is proportional to |g1|^2 by the Siegert relation, so this ratio is the normalized
    ACF's with beta cancelling. Dividing by the first retained point rather than assuming
    |g1(tau_1)|^2 = 1 is the conservative direction: a window starting partway down the
    decay inflates the ratio and so flags sooner, never later.

    Withholds (NaN) when there is no ratio to take: fewer than two finite points, or a
    non-finite/non-positive first point. A NEGATIVE result is legal and means the signal
    reached the noise floor -- the check below reads it as a pass, which is correct.

    KNOWN GAP, closed where a baseline was placed. ISO states the reach on [G2(tau) - A],
    with A determined beforehand. This helper takes whatever it is handed: given
    [g2-1 - A], it asks ISO's question; given g2-1 as measured, a residual offset above the
    threshold reads the same as a mode that did not decay, and the note then states the
    measured ratio and names no cause. Which input counts as a placed A is each arm's to
    say (`cumulants._cumulant_flags` names it for the two cumulant arms).

    A baseline the program estimates from the tail is never subtracted. On a correlogram
    that did not decay, that tail is still signal, so subtracting it would erase a correct
    flag: the ratio of [g2-1 - A] would read well below zero. Nor is a FLOATING baseline on
    the fit the fix: its fitted B is recovered only where the correlogram has already
    decayed and drifts as the window shortens, which is the regime this flag exists for.

    A placed A has one property the caller should know. Where A is the mean over channels
    this check also reads, as the Correlogram tab's baseline region's is, the lowest
    [g2-1 - A] is at most zero, so the check reads decayed by construction. Placing the
    region is the user's statement that the tail is baseline, and the check does not judge
    it. Only the SHAPE of the tail (flat noise against a decay still descending) separates
    the two cases; no slope criterion is built.
    """
    y = np.asarray(g2m1, dtype=float)
    y = y[np.isfinite(y)]
    if y.size < 2:
        return float('nan')
    y0 = float(y[0])
    if not (math.isfinite(y0) and y0 > 0):
        return float('nan')
    ratio = float(np.min(y)) / y0
    if math.isfinite(ratio):
        return ratio
    # Both tails of an overflowed quotient keep their sign: +inf reads as the strongest
    # 'did not decay', -inf as the documented pass (the signal crossed the noise floor).
    return math.copysign(float('inf'), ratio)


def _observed_decay_check(
    ratio: float,
    max_ratio: float = MAX_RETAINED_ACF_RATIO,
    about: Tuple[str, ...] = ('rh_nm',),
    *,
    placed: bool = False,
) -> Tuple[bool, Optional[Note]]:
    """(rh_reliable, the `decay_incomplete` note or None) for one fit's
    `_lowest_observed_acf_ratio`; `about` names the carrying class's attributes, and
    `placed` says the ratio was taken of [g2-1 - A] for a baseline A the caller placed, so
    the note names that quantity rather than g2-1.

    Same shape and same disposition as `_decay_completeness_check` -- flags, never rejects
    -- so every arm reads one shape whichever question it had to ask. A NaN ratio is left
    unflagged for the same reason a NaN completeness is: `success` already carries a failed
    fit and there is nothing here to judge.

    NOTE THE POLARITY, which is INVERTED from its sibling. In `_decay_completeness_check`
    a non-finite value means +inf relaxation times covered, so passing it is right. Here
    the quantity is what is LEFT at the end, so +inf means the signal GREW instead of
    decaying -- the most emphatic failure there is. Only NaN is unanswerable, so the pass
    test is `isnan`, never the sibling's `not isfinite`, which would clear that case.
    """
    if math.isnan(ratio) or ratio <= max_ratio:
        return True, None
    return False, Note('decay_incomplete', about, {
        'quantity': 'lowest (g2-1 − baseline) ratio' if placed else 'lowest g2-1 ratio',
        'value': ratio, 'op': '>', 'limit': max_ratio})


def _decay_completeness(gamma_s_inv: float, tau_span_s: float) -> float:
    """Gamma * delta_tau: how many relaxation times the measured lag range covers.

    ONE computation, which `_decay_completeness_check` reads as it is, so the predicate has
    no expression of its own to size differently from this one. `tau_span_s` is the SPAN of
    the fitted window, `fit_tau_s[-1] - fit_tau_s[0]`, not its last value: ISO's rule is
    stated relative to the first RETAINED point tau_1, and on a user-narrowed window the
    decay actually observed is the one across the window. On a real log lag axis
    tau_1 << tau_max, so the two readings agree to ~1e-3.

    Checked at both float tails, and both are honest verdicts rather than errors:

        1e300 * 1e300  ->  inf   a hugely complete decay; passes the check
        1e-300 * 1e-300 -> 0.0   no decay at all; fails it

    so the product is returned as it comes out, with no result guard to get backwards. The
    square trap (a Python-float `x ** 2` raising where `x * x` saturates) does not arise --
    this is a product of two independent quantities -- but the operands are guarded: a
    non-finite or non-positive Gamma or span has no completeness to report and returns NaN,
    which the predicate reads as "unanswerable, do not flag" the way `size_range_check`
    reads a non-finite Rh.
    """
    if not (math.isfinite(gamma_s_inv) and gamma_s_inv > 0):
        return float('nan')
    if not (math.isfinite(tau_span_s) and tau_span_s > 0):
        return float('nan')
    return gamma_s_inv * tau_span_s


def _fitted_tau_span(fit_tau_s) -> float:
    """The lag span of a fit's own windowed tau array, or NaN when there is none.

    Mirrors `exponentials._tau_span_s` for the readers that take the array off a RESULT
    (which may be empty on a degenerate fit) rather than holding the array they just
    windowed; what it returns feeds the one `_decay_completeness`.
    """
    tau = np.asarray(fit_tau_s, dtype=float)
    return float(tau[-1] - tau[0]) if tau.size >= 2 else float('nan')


def _grid_end_check(node_index: int, n_nodes: int, rh_node_nm: float,
                    about: Tuple[str, ...] = ('mean_rh_nm',)) -> Tuple[bool, Optional[Note]]:
    """(rh_reliable, the `grid_end` note or None) for a lobe whose maximum is node
    `node_index` of an Rh-ascending grid of `n_nodes` nodes, `rh_node_nm` that node's Rh;
    `about` names the carrying class's size attribute.

    The source is ISO 22412:2017 sec. 10.2.1 c) (printed p. 14): a valid result has "no
    peaks at the extremes of the chosen size range". A maximum on the grid's first or last
    node is such a peak, and the grid then does not contain the population the lobe
    stands for, whatever the lobe's mean reads. Flags, never refuses (invariant 4): the
    peak is reported with its flag, and widening the grid is the user's remedy.

    One predicate for every lobe a distribution yields, an automatic peak or a manual
    interval, so the peak table and the mode map cannot disagree about one lobe. No threshold: the test reads the node's index, never its size.

    Inputs not prescribed by the source: the test's form, the lobe's maximum sitting on
    the grid's first or last node, which is this program's reading of "at the extremes";
    a one-node grid's only node reads as the first.
    """
    if n_nodes < 1 or not (node_index == 0 or node_index == n_nodes - 1):
        return True, None
    return False, Note('grid_end', about, {
        'end': 'first' if node_index == 0 else 'last', 'rh': rh_node_nm})


def _decay_completeness_check(
    completeness: float,
    min_completeness: float = MIN_DECAY_COMPLETENESS,
    about: Tuple[str, ...] = ('rh_nm',),
) -> Tuple[bool, Optional[Note]]:
    """(rh_reliable, the `decay_incomplete` note or None) for one mode's
    `_decay_completeness`; `about` names the carrying class's attributes.

    A pure predicate on an ALREADY-COMPUTED quantity, deliberately: the guard and the
    operation it protects are then the same number, so there is no second expression to size
    against the first. Callers compute the completeness once, record it on the mode, and
    pass it here.

    FLAGS rather than rejects, matching `cumulants.size_range_check`'s shape so every arm
    reads one shape -- and for the same reason: the fitted rate is real output of a real
    correlogram, and what the user needs is to be told it is an extrapolation, not to have
    it withheld (invariant 4's flag-not-refuse rule: a computed value is always reported,
    carrying its flag).

    METHOD STATUS: the canonical criterion, applied per mode. The criterion and its scale
    are ISO 22412:2017's, not this program's: Annex A.1.2 (printed p. 20) fixes the retained
    fit range and asks it to reach 1/50 of the initial amplitude (stating no consequence for
    failing to, which is why FLAGGING rather than discarding deviates from nothing here),
    and Sec. 10.2.1 a) (printed p. 13) states the qualitative half -- a valid result needs a
    delay-time range that "covers the set of decay times". What the standard states for
    the correlogram's WHOLE retained range, against the single mean rate a cumulant
    returns, this applies PER MODE. That extension is this program's, made because a
    two-mode fit's slow mode can be undecayed beside a perfectly measured fast one, which
    a single whole-correlogram verdict cannot express. Not a house invention; equally, not
    something ISO prints per mode.

    A NaN completeness is left unflagged: `success` already carries a failed fit, exactly as
    `size_range_check` leaves a non-finite Rh alone. An infinite one passes -- it is a decay
    that finished many times over.

    Where a caller has both this note and the missing-viscosity one to attach, both are
    kept (`_result_flags`): an undecayed mode says the Gamma itself is extrapolated, a
    missing viscosity only that Gamma could not be turned into a radius, and neither
    implies the other. Both set `rh_reliable = False`.
    """
    if not math.isfinite(completeness) or completeness >= min_completeness:
        return True, None
    return False, Note('decay_incomplete', about, {
        'quantity': 'Γ·Δτ', 'value': completeness, 'op': '<', 'limit': min_completeness})


def _result_flags(*notes) -> Tuple[bool, Tuple[Note, ...]]:
    """Roll several precondition notes up to one verdict: (reliable, the live notes).

    Each argument is a `Note`, a tuple of them, or a falsy placeholder (None) for a
    precondition that held. A DISJUNCTION: the result is unreliable when ANY note is
    live, and the flag is computed here, never read back off the notes. That direction
    is chosen deliberately -- a display or export surface that reads only the rolled-up
    flag then over-flags a healthy neighbouring mode rather than clearing an unreliable
    one, and a missing flag is the failure that matters. Per-cell surfaces read the
    per-mode field.

    Every arm combines its verdicts through this one helper -- the exponential fits roll
    their modes up with it, the cumulant fit joins its own preconditions with it, and
    the angular fits fold the per-point verdicts of the measurements they pooled -- so
    no arm can drift to its own precedence rule. ALL applicable notes are kept, in the
    order given, undecayed-type causes first by convention: they are independent facts
    about different things (this rate is an extrapolation; no viscosity was available to
    turn a rate into a radius), and neither implies the other. Neither replaces the other
    either: a blank Rh then always states the reason it is blank.

    Duplicates collapse: notes of one code and one set of values are one fact, kept once
    and about every attribute any copy named (a missing viscosity shared by two modes is
    one note about both).
    """
    live = _distinct(_flatten(notes))
    return (not live), live


def _all_notes(*parts) -> Tuple[Note, ...]:
    """A result's `notes`: every Note among `parts` (Notes, tuples of them, None), in order,
    each (code, values) once -- the preconditions `_result_flags` returned first by
    convention, then the records."""
    return _distinct(_flatten(parts))


def _flatten(notes) -> list:
    """The Notes among `notes`, in order: a tuple or list of them is read through, and a
    falsy placeholder (None) dropped."""
    out = []
    for n in notes:
        if isinstance(n, (tuple, list)):
            out.extend(_flatten(n))
        elif n:
            out.append(n)
    return out


def _distinct(notes) -> Tuple[Note, ...]:
    """`notes` with each (code, values) kept once, in first-seen order, about the union of
    the attributes its copies named."""
    merged: dict = {}
    for n in notes:
        key = (n.code, n.values)
        have = merged.get(key)
        merged[key] = (n if have is None else dataclasses.replace(
            have, about=tuple(dict.fromkeys(have.about + n.about))))
    return tuple(merged.values())


def _lifted(notes, attr: str) -> Tuple[Note, ...]:
    """A nested result's notes as the result holding it carries them: a note about the
    nested result's own attributes becomes a note about `attr`, the field that holds it
    (an exponential fit's `mode1`), and a note about the whole fit stays one, so `about`
    always names an attribute of the class carrying the note."""
    return tuple(dataclasses.replace(n, about=(attr,)) if n.about else n for n in notes)


# What a note is, as data, and what `about` names: `core/notes.py`'s module docstring.


def d_from_gamma(gamma_s_inv: float, q_m_inv: float) -> float:
    """Translational diffusion coefficient D = Gamma / q^2, or NaN where no number exists.

    The guarded form of that division, for a caller to use in place of an inline
    `gamma / q ** 2`, because it needs TWO guards and an inline copy tends to have only one.
    `Gamma` must be finite -- a failed fit reports Gamma = NaN, never a substitute value,
    and D is then NaN too -- and `q**2` must be finite and positive, which is a separate
    question about the OPTICS, not the fit: an extreme wavelength or refractive index makes
    q underflow, and `q**2` reaches exactly 0.0 while q itself is still non-zero.

    The quotient is SIGNED. A finite Gamma at or below zero, which the linear cumulant
    returns when the log-amplitude rises with lag, gives the D the formula gives: negative,
    or exactly 0.0 from a Gamma of exactly zero. This helper's contract is the quotient: the
    caller flags the sign and tests D before computing with it, and `_decay_rate_to_rh_nm`
    below forms no radius from such a D, since `stokes_einstein_rh` refuses it.

    Written inline, this expression tends to guard `gamma` and not `q` -- which raises a
    bare `ZeroDivisionError` at one tail and returns `D = +inf` with `success = True` at
    the other, a wrong number carrying a good flag. The guard names one operand while the
    division names two, and that is why this helper exists rather than another inline
    predicate.

    **The square is written `q * q`, never `q ** 2`, and that is not a style choice.** On
    a PYTHON float, `**` RAISES `OverflowError` where `*` saturates to `inf`:

        1e300 * 1e300  ->  inf          math.isfinite(inf) is False, so the guard fires
        1e300 ** 2     ->  OverflowError    raised INSIDE the guard, before it can run

    (NumPy is not affected -- `np.float64(1e300) ** 2` is `inf` -- so array guards are
    fine; this is a Python-scalar trap only.) A guard on a computed quantity is TWO-SIDED
    and must be checked at 1e+300 as well as 1e-300; writing the square with `**` is what
    violating that looks like.

    **The last guard is on the RESULT, and neither input guard can replace it.** Two
    finite inputs still make an unusable quotient at the ends of the range, of either sign:

        d_from_gamma(2e3,    2e-153)  ->  q2 = 4e-306, finite and positive  ->  D = inf
        d_from_gamma(2e-297, 2e+15)   ->  both finite, q2 positive          ->  D = 0.0

    The first is exactly the `D = +inf` of an inline copy, above, that this helper exists to
    prevent, riding out to `d_m2_s` on CumulantResult/ExponentialMode; the second is a 0.0
    the rate does not give, an underflow that reads as a rate of exactly zero. Both are
    "no number", so both return NaN, as does their mirror from a negative Gamma (-inf, and
    -0.0). A 0.0 from a Gamma of exactly zero is the exact quotient and is returned.
    Guarding the two operands answers "can this division be performed", which is not the
    question -- the question is "is the answer a number the formula gives", and only the
    quotient can answer that.
    """
    if not math.isfinite(gamma_s_inv):
        return float('nan')
    q2 = q_m_inv * q_m_inv          # `*` saturates to inf; `**` would raise -- see above
    if not (math.isfinite(q2) and q2 > 0):
        return float('nan')
    d_m2_s = gamma_s_inv / q2
    # Overflow (+-inf) and underflow (a 0.0 from a non-zero Gamma) are both no number.
    if not math.isfinite(d_m2_s) or (d_m2_s == 0.0 and gamma_s_inv != 0.0):
        return float('nan')
    return d_m2_s


def _seed_or_floor(value: float, floor: float) -> float:
    """A finite starting value for a fit's `p0`: `value` if usable, else `floor`.

    Use this, never `max(seed.<field>, <floor>)`, which does not do what it looks like:
    `max(nan, x)` returns **nan**, because the comparison is False and `max` keeps its first
    argument.

    It is load-bearing because the cumulant seed's fields are WITHHOLDABLE -- an
    unrepresentable log-intercept yields `beta = nan` while `gamma` and `Rh` stay perfectly
    valid. A NaN in the starting vector makes `curve_fit` fail on a correlogram the data
    supports, and it does so by raising the `ValueError` the fitters already catch, so a
    withheld SEED would read as a failed FIT. One helper serves every seed field, so no
    field is left unguarded beside a guarded one.

    A seed is a starting point, never a reported value: every caller returns the FITTED
    parameter on success and NaNs the physical results on failure, so a floor used here
    cannot surface as a physical claim (invariant 3 is not engaged).
    """
    value = float(value)
    return max(value, floor) if math.isfinite(value) else floor


def _decay_rate_to_rh_nm(
    gamma_s_inv: float,
    q_m_inv: float,
    temperature_K: float,
    viscosity_Pa_s: float,
) -> float:
    """Convert a g1 decay rate Gamma (s^-1) to a hydrodynamic radius (nm).

    D = Gamma / q^2 ;  Rh = kB T / (6 pi eta D).

    The conversion the cumulant and exponential paths use, so it is the highest-leverage
    gate of its family. Gamma must be FINITE as well as positive: a bare positivity test
    admits `+inf`, and an infinite Gamma gives an infinite D, which Stokes-Einstein turns
    into a finite, plausible-looking Rh = 0.0 nm carrying no ± to warn anyone. A non-finite
    q is caught for the same reason -- it makes D non-finite by the division rather than by
    the numerator.

    D comes from `d_from_gamma`, which this delegates to, so the conversion and D share one
    quotient and one pair of float-range guards rather than two copies that could be sized
    differently.

    The predicate here is sized to `stokes_einstein_rh`, the operation it protects: that
    function refuses a non-finite or non-POSITIVE D, and `d_from_gamma` returns the signed
    D a rate at or below zero gives, so every D that is not finite and above zero is
    withheld as NaN here, before the call. An unusable rate therefore returns NaN and never
    raises -- the contract of the public `angular.gamma_to_rh_nm`. (`stokes_einstein_rh`
    still refuses an unusable temperature or viscosity.)
    """
    d_m2_s = d_from_gamma(gamma_s_inv, q_m_inv)
    if not (math.isfinite(d_m2_s) and d_m2_s > 0):
        return float('nan')
    rh_m = stokes_einstein_rh(d_m2_s, temperature_K, viscosity_Pa_s)
    return rh_m * 1e9


def _rms_error(residuals: np.ndarray) -> float:
    """Root-mean-square of an array of residuals."""
    if residuals.size == 0:
        return float('nan')
    return float(np.sqrt(np.mean(residuals ** 2)))


def apply_tau_window(
    tau: np.ndarray,
    g2m1: np.ndarray,
    tau_min_s: Optional[float],
    tau_max_s: Optional[float],
    min_points: int,
    skip_initial_channels: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Restrict (tau, g2-1) to the analysis window used by every fit.

    Two complementary restrictions, applied in this order:

      1. `skip_initial_channels` -- drop the first N correlator channels by INDEX
         (the shortest, finest-spaced lags). These leading channels are where
         detector afterpulsing and correlator dead-time artifacts live, regardless
         of their absolute lag time, so this is an instrumental cleanup, not a
         physical window. Default 0 leaves the correlogram untouched.
      2. `[tau_min_s, tau_max_s]` -- the user's physical delay-time window
         (inclusive). Either bound may be None to leave that side open.

    The two compose as an intersection: the effective first fitted point is the
    later of "channel N" and "first channel with tau >= tau_min_s". The skip is
    applied FIRST so that a spuriously inflated first channel can never distort a
    downstream intercept/amplitude-cutoff or beta estimate. This whole step runs
    before any method-specific selection (e.g. the cumulant amplitude cutoff).

    Parameters
    ----------
    tau, g2m1 : np.ndarray
        Delay times (s, ascending) and correlogram (g2 - 1).
    tau_min_s, tau_max_s : float or None
        Inclusive lower/upper delay bounds. None leaves that side open.
    min_points : int
        Minimum number of surviving points the calling model needs.
    skip_initial_channels : int
        Number of leading channels to drop by index (default 0). Must be a
        non-negative integer smaller than the number of channels.

    Returns
    -------
    (tau_windowed, g2m1_windowed)

    Raises
    ------
    ValueError
        If skip_initial_channels is invalid, tau_min_s >= tau_max_s, or fewer
        than min_points survive; the last two shortfalls (the skip removing every
        channel, too few channels left in the window) as a `RefusedInputs` carrying the
        `window_too_few_channels` note, which states the count, never the setting.
    """
    # 1. Leading-channel skip (by index), validated.
    if skip_initial_channels is None:
        skip_initial_channels = 0
    if (isinstance(skip_initial_channels, bool)
            or not isinstance(skip_initial_channels, (int, np.integer))
            or skip_initial_channels < 0):
        raise ValueError(
            f"skip_initial_channels must be a non-negative integer, "
            f"got {skip_initial_channels!r}."
        )
    skip = int(skip_initial_channels)
    if skip >= tau.size:
        raise RefusedInputs(
            (Note('window_too_few_channels', (),
                  {'n': 0, 'channels': 'channel(s)', 'need': int(min_points)}),),
            f"skip_initial_channels ({skip}) removes the whole correlogram "
            f"({tau.size} channels). Reduce it."
        )
    if skip:
        tau = tau[skip:]
        g2m1 = g2m1[skip:]

    # 2. Physical delay-time window (inclusive).
    if (tau_min_s is not None and tau_max_s is not None
            and tau_min_s >= tau_max_s):
        raise ValueError(
            f"tau_min_s ({tau_min_s}) must be < tau_max_s ({tau_max_s})."
        )
    mask = np.ones(tau.shape, dtype=bool)
    if tau_min_s is not None:
        mask &= tau >= tau_min_s
    if tau_max_s is not None:
        mask &= tau <= tau_max_s
    t = tau[mask]
    y = g2m1[mask]
    if t.size < min_points:
        raise RefusedInputs(
            (Note('window_too_few_channels', (),
                  {'n': int(t.size), 'channels': 'channel(s)', 'need': int(min_points)}),),
            f"Only {t.size} points remain after skipping the first {skip} "
            f"channel(s) and applying the delay window [{tau_min_s}, {tau_max_s}] s; "
            f"this fit needs at least {min_points}. Reduce skip_initial_channels "
            f"or widen the window."
        )
    return t, y


def live_channels(g2m1) -> np.ndarray:
    """Boolean mask of the channels that collected coincidence: `g2 - 1 > -1`.

    An intensity autocorrelation cannot be negative, so `g2 <= 0` (stored as `g2 - 1 <=
    -1`) is not a small number: it is a channel that recorded nothing at all, with no
    estimate and no variance. ONE predicate for every DLS fitter, since nothing is fitted
    to g2-1 = -1, so no fitter, tail statistic or goodness-of-fit sees a dead channel.
    The physical reason the predicate is `g2 <= 0` and not "non-positive" is on
    `cumulants._dead_channel_note`, which every fitter attaches when the mask drops a
    channel.
    """
    return np.asarray(g2m1, dtype=float) > -1.0


def _apply_tau_window_live(
    tau: np.ndarray,
    g2m1: np.ndarray,
    tau_min_s: Optional[float],
    tau_max_s: Optional[float],
    min_points: int,
    skip_initial_channels: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`apply_tau_window`, then the live-channel mask over the windowed arrays.

    Returns `(tau, g2m1, alive)` -- the WINDOWED arrays (so a caller can still draw its
    curve across a dead tail) and the mask it fits on. The minimum-points guard is sized
    to the operation: it counts LIVE channels, since those are what the fit receives, and
    refuses as a `RefusedInputs` carrying `window_too_few_channels` with the live count,
    the message naming the dead-channel cause. The cumulant arms do not use this wrapper:
    the nonlinear arm answers the same shortfall by RETURNING a result whose physical
    outputs are NaN, with `success=False` and a note naming it, rather than raising. Both
    arms read the same `live_channels` mask.
    """
    tau, g2m1 = apply_tau_window(tau, g2m1, tau_min_s, tau_max_s, min_points,
                                  skip_initial_channels=skip_initial_channels)
    alive = live_channels(g2m1)
    n_live = int(np.count_nonzero(alive))
    if n_live < min_points:
        raise RefusedInputs(
            (Note('window_too_few_channels', (),
                  {'n': n_live, 'channels': 'live channel(s)', 'need': int(min_points)}),),
            f"Only {n_live} of the {tau.size} channels in the delay window collected any "
            f"coincidence (g2 = 0 on the rest), fewer than the {min_points} this fit "
            f"needs. Widen the delay window past the dead channels, or use a longer run."
        )
    return tau, g2m1, alive


def channel_sample_times(delay_times_s: np.ndarray) -> np.ndarray:
    """Per-channel sample time Delta_t_k (s), derived from a measurement's FULL delay axis.

    The stand-in for an axis that states no sample time. The per-channel noise models
    (Schaetzel 1990 Eq. (49), printed p. 296, through `_schatzel_sd`; Biganzoli & Ferri
    2018 Eq. (9), through `_biganzoli_sd`, which is the fits' sourced weight) need the
    sample time each channel was accumulated over. A parser whose file states the
    correlator's sampling structure records it on the measurement
    (`DLSMeasurement.sample_times_s` -- the Brookhaven .dat, one sampling time per section)
    and the engine prefers that; this is the FALLBACK for every other format, which writes
    only the lag itself. On a staircase
    Delta_t_k is each channel's FORWARD step to the one after it, the last channel
    borrowing the one before it; elsewhere it is the nearest sample time that gives a whole
    lag index (below). It delegates to `analysis.dls.channel_noise._channel_sample_times`,
    the synthetic generator's own rule, called rather than copied, so a synthetic draw and
    the weight later built from it agree by construction. This docstring is the rule's
    normative home.

    RUN THIS ON THE FULL `DLSMeasurement.delay_times_s`, never on a windowed axis, and
    cut the result to the fitted channels with the same `apply_tau_window` call the
    data goes through. Deriving after windowing hands the LAST windowed channel its
    backward neighbour's spacing, which is the wrong block's sample time whenever the
    window ends on a block's first channel (half, on the printed layout). The axis is
    strictly increasing by construction (`core.data_models._require_increasing_lag_axis`),
    so no refusal is added here; a one-channel axis returns Delta_t = tau (k = 1), as the
    generator's rule does.

    WHY THE FORWARD SPACING -- the paper's layout, followed as the source lays it out.
    Schaetzel's Sec. 3.2 (printed p. 300) has block j span the lags
    L*Delta_t_j ... (2L-1)*Delta_t_j, so block j-1 ends at (2L-1)*Delta_t_(j-1) and block j
    begins one fine step later at L*Delta_t_j = 2L*Delta_t_(j-1): NO lag is shared between
    blocks in that layout, the boundary channel is the COARSER block's first, and its
    forward step is that block's sample time. So the forward rule reproduces the printed
    layout -- and `multi_tau_lag_axis`, which builds it -- exactly on every channel, while
    the backward spacing reads half on the first channel of every block. A real correlator
    whose axis carries a lag at that position may have computed it in either block, which
    the axis alone cannot reveal, so the paper's convention is taken for every staircase
    axis rather than a guess per instrument. The ONE layout on which the program KNOWS the
    finer block computed the boundary lag is the Prometheus Panta's duplicated boundary
    (the lag reported twice, once per block; `parsers.panta_xlsx` keeps the finer block's
    member and discards the coarser's, after Magatti & Ferri 2001): there the kept
    channel's forward step is the coarser block's sample time, a factor of 2 on one channel
    per block boundary -- a known exception of this rule, not silently absorbed.

    OFF A STAIRCASE, THE NEAREST SAMPLE TIME WITH A WHOLE LAG INDEX -- the source's weight
    is evaluated where it is written. The nonlinear cumulant's weight is Biganzoli & Ferri
    (2018) Eq. (9), written on tau_k = k Delta_t with k a whole number (their Eq. (2),
    p. 29376), and `_biganzoli_sd` refuses a channel whose k is not one. Wherever the
    forward spacing s_k already gives a whole k (within `_BIGANZOLI_LAG_INDEX_RTOL`: the
    printed multi-tau layout, whose lags are whole multiples of their block's sample time)
    it is kept; elsewhere the forward spacing gives a fractional k, and
    Delta_t_k = tau_k / n_k instead, with n_k = tau_k / s_k rounded half up and at least 1,
    so a lag shorter than its spacing takes its own lag as sample time. "Elsewhere"
    includes an ALV staircase whose written lags carry rounding, the BI-9000's user-set
    sections, a Malvern or Panta block whose lags sit offset from its spacing's multiples,
    and a uniform log or linear grid (k = 1 / (r - 1) for a ratio r). A ratio within
    `_SAMPLE_TIME_HALF_SNAP_RTOL` (1e-4 relative, sized to the precision real delay axes are
    written to) of a half-integer counts as that half-integer, so ties round up on every
    channel whether exact or carrying float noise; above k = 5000 the relative window
    covers every ratio, so there the ratio simply rounds up, moving Delta_t by at most
    1 / k. No source evaluates Eq. (9) off the integers or says what sample time an axis
    that states none should use: this is a convenience stand-in that keeps the variance on
    its own premise, not a more accurate Delta_t, and the canonical input is the
    correlator's own sample time, which a parser records when its file states it. A
    tau = 0 channel keeps the forward spacing, as would a channel whose lag-to-spacing
    ratio is not finite, which only an infinite lag can give.
    """
    return _channel_sample_times(np.asarray(delay_times_s, dtype=float))


# ---------------------------------------------------------------------------
# beta / baseline estimation (distribution methods)
# ---------------------------------------------------------------------------

def _pinned_offset(baseline: Optional[float]) -> float:
    """The flat offset a parametric fit subtracts from g2 - 1 before fitting: 0.0 when the
    caller supplied none, else the caller's value as a float.

    `None` means "subtract nothing", never "estimate one": the engine subtracts only a
    baseline its caller supplied -- in the program the Correlogram tab's VISIBLE baseline
    region (seeded on load, editable), for an API caller its own number -- so a fit run
    without one reproduces the un-offset numbers exactly. That is
    the opposite default from the distribution inversions, which must subtract SOME
    baseline to form |g1|^2 and so estimate one from the tail when none is given.

    A non-finite value is refused rather than propagated: subtracted from the data it
    would NaN every fitted point and every derived number without a word, and the
    optimizer's own failure would then be reported as a non-converged fit -- the wrong
    reason.
    """
    if baseline is None:
        return 0.0
    offset = float(baseline)
    if not math.isfinite(offset):
        raise ValueError(f"baseline must be a finite number or None, got {baseline!r}.")
    return offset


def _estimate_baseline(g2m1: np.ndarray,
                       tail_fraction: float = 0.25) -> float:
    """Estimate a residual baseline offset from the long-delay tail.

    The correlogram is nominally g2 - 1 (baseline already removed, so ~0 at long
    tau), but real data drift leaves a small offset. We estimate it as the mean
    of the last `tail_fraction` of the (time-ordered) points, where the signal
    has fully decayed.
    """
    n = g2m1.size
    k = max(1, int(round(tail_fraction * n)))
    return float(np.mean(g2m1[-k:]))


def baseline_over_window(tau: np.ndarray, g2m1: np.ndarray,
                         lo_s: float, hi_s: float) -> Optional[float]:
    """The residual baseline offset measured over the user's own tau window: the mean
    of g2 - 1 across ``lo_s <= tau <= hi_s``, or None when the window selects no point.

    The sibling of `_estimate_baseline`, which takes the last `tail_fraction` of the
    points by INDEX. This one takes a window in SECONDS because that is what the user
    drags on the correlogram, and the two agree only on a monotone tau axis -- they
    can differ by a point, so the window's mean is a physics-affecting quantity computed
    here, never in the widget (invariant 5: the engine owns the number, the widget owns
    the handles). The
    endpoints are ordered here, so a window dragged right-to-left measures the same
    baseline as one dragged left-to-right.
    """
    lo, hi = sorted((float(lo_s), float(hi_s)))
    mask = (tau >= lo) & (tau <= hi)
    if not np.any(mask):
        return None
    return float(np.mean(g2m1[mask]))


def _estimate_beta(tau: np.ndarray, g2m1: np.ndarray,
                   baseline: float) -> float:
    """Estimate the coherence factor beta (intercept) for normalization.

    Uses a short second-order cumulant-style log-polynomial extrapolation of the
    baseline-subtracted signal to tau = 0. Robust and cheap; the user can always
    override beta explicitly. Falls back to the max if the extrapolation fails.

    Guaranteed to return a positive FINITE beta. Every consumer divides by it
    (`u = (g2m1 - baseline) / beta`), so a NaN beta would hand NNLS/CONTIN an all-NaN
    signal and an infinite one an all-zero signal -- both silent, neither an error.
    """
    y = g2m1 - baseline
    # The fallback floor is computed from the same array as the fit, so it needs the same
    # finiteness test: `y.max()` is nan/+inf exactly when y is, and returning it would
    # trade a crash for a poisoned beta.
    max_y = float(y.max()) if y.size else float('nan')
    intercept0 = max_y if math.isfinite(max_y) else 0.0
    mask = (y > 0.1 * intercept0) & (y > 0)
    if mask.sum() >= 3:
        t = tau[mask]
        coeffs = unc.polyfit_or_nan(t, np.log(y[mask]), 2, w=y[mask])
        # The finiteness test is on the COEFFICIENTS: `polyfit_or_nan` returns NaN rather
        # than raising, so a fit that failed falls through to the floored intercept below
        # instead of handing back a NaN beta.
        if np.all(np.isfinite(coeffs)):
            # Test the RESULT, not the failure mode. `except OverflowError` covers only
            # the exp OVERFLOW tail (intercept > ~709); the UNDERFLOW tail
            # (intercept < ~-745) returns a finite 0.0, which no except clause catches
            # and which would break the positive-finite promise above. One predicate on
            # the answer covers both tails.
            try:
                candidate = float(math.exp(np.polyval(coeffs, 0.0)))
            except OverflowError:
                candidate = float('inf')
            if math.isfinite(candidate) and candidate > 0:
                return candidate
    return max(intercept0, 1e-9)


def _build_rh_gamma_grid(
    rh_min_nm: float,
    rh_max_nm: float,
    n_grid: int,
    q_m_inv: float,
    temperature_K: float,
    viscosity_Pa_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build paired log-spaced Rh (nm) and Gamma (s^-1) grids.

    Rh is log-spaced from rh_min_nm to rh_max_nm. Each Rh maps to a decay rate
    via Gamma = D q^2 with D = kB T / (6 pi eta Rh). Because Gamma is inversely
    proportional to Rh, the gamma grid is descending where rh ascends; both are
    returned in Rh-ascending order.
    """
    rh_grid_nm = np.geomspace(rh_min_nm, rh_max_nm, n_grid)
    if rh_grid_nm.size == 0:
        return rh_grid_nm, np.array([])
    # D = kB T / (6π η Rh) ∝ 1/Rh, so compute D once (the physics function guards
    # scalars, so it can't take the array) at the smallest Rh and scale the rest
    # exactly — vectorized, with no second copy of the Stokes-Einstein formula in the
    # analysis layer.
    d0 = stokes_einstein_diffusion_coefficient(
        rh_grid_nm[0] * 1e-9, temperature_K, viscosity_Pa_s)
    # `q_m_inv * q_m_inv`, never `** 2`: `**` binds tighter than `*`, so the square is
    # evaluated as a PYTHON float before any array arithmetic, and there it RAISES
    # OverflowError at q ~ 1e155 rather than saturating. Same trap as `d_from_gamma`'s
    # note above, but on a FACTOR of a `*` rather than the divisor of a `/`.
    gamma_grid = d0 * (rh_grid_nm[0] / rh_grid_nm) * (q_m_inv * q_m_inv)
    return rh_grid_nm, gamma_grid
