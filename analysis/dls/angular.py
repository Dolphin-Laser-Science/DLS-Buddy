"""
analysis/dls/angular.py
=======================

Shared multi-angle / multi-concentration front-end. These functions combine the
single-measurement fits (cumulant / single-exponential) across angle (D from the
line of the decay rates against q^2) and across concentration (to extrapolate to
infinite dilution). They also provide the public Rh <-> Gamma converters used by
the visualization layer.

Uncertainty (invariant 8): each angle / each concentration is an independent
measurement, so the regression standard errors here ARE defensible (statistical
only: no systematic enters them) -- unlike a single correlogram. They are
computed via analysis/uncertainty.py.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from core.data_models import (DLSMeasurement, casefold_identity_name, finite_positive,
                              make_sample_key, round_concentration_for_identity,
                              round_temperature_for_identity)
from core.note_registry import DECAY_BEARING_CODES
from core.notes import (WHERE, WHERE_UNIT, Note, RefusedInputs, find_notes, inherited_absent,
                        no_pm_notes, render)
from analysis import uncertainty as unc
from physics.constants import stokes_einstein_diffusion_coefficient, stokes_einstein_rh
from analysis.dls._common import (
    _all_notes, d_from_gamma, _decay_rate_to_rh_nm, fit_rate_line, FREE_LINE_FIELDS, _lifted,
    _measurement_q_m, _no_viscosity_note, _result_flags, _runs_differ_notes,
    _usable_input, PooledViscosity, pooled_stokes_einstein_inputs, size_range_applies)
from analysis.dls.cumulants import (
    CUMULANT_FIT_CUTOFF_DEFAULT, CUMULANT_MAX_RH_NM, CUMULANT_MIN_RH_NM,
    _resolve_weighting, size_range_check, fit_cumulants)
from analysis.dls.exponentials import fit_single_exponential
from analysis.sls import angle_levels


@dataclass
class GammaQ2Result:
    """Multi-angle Gamma vs q^2 analysis for one sample (one concentration).

    The slope of the decay rate against q^2 is the diffusion coefficient (Berne & Pecora
    2000 Eq. 5.4.15, p. 60), and for translational diffusion the points fall on a line
    with slope D and zero intercept (Russo 2021 Ch. 12, p. 472). `line` records which slope is
    reported as D (`core.data_models.RATE_LINES`): the line through the origin, or the
    line with a free intercept, the form of the fit Russo 2021 prints on that page. The
    free line's intercept, its ±, R^2 and intercept over the mean rate are reported in
    either position: a linear fit over the whole q range that "leads to a significant
    deviation from the zero intercept" indicates "the presence of additional relaxation
    processes" (Schärtl 2007 p. 134). The program names no cause and holds no threshold
    on them. `d_app_trend_rel` is the trend of the apparent D = Gamma / q^2 over the
    fitted q^2 range.
    """
    angles_deg: np.ndarray            # sorted by q^2 ascending
    q_m_inv: np.ndarray
    q2_m2: np.ndarray                 # q^2 for each angle (m^-2)
    # The fitted rate at each angle and its Gamma/q^2, a rate at or below zero shown with
    # its signed D_app and left out of the line (`unusable_rate_dropped`).
    gamma_s_inv: np.ndarray           # decay rate at each angle
    d_app_m2_s: np.ndarray            # Gamma/q^2 at each angle
    # the selected line's slope (`line`) and the radius from it
    d_m2_s: float                     # D, the slope of the line `line` names
    rh_nm: float                      # Rh from D
    # the free-intercept line, reported in either position
    r_squared: float                  # R^2 of the free-intercept line
    intercept_s_inv: float            # intercept of the free-intercept line
    intercept_relative: float         # intercept / mean(Gamma)
    d_app_trend_rel: float            # (slope of D_app vs q^2) * q2_range / mean(D_app)
    # context
    gamma_source: str
    temperature_K: float
    # statistical (regression) standard errors (each angle is an independent point)
    d_se: Optional[float] = None
    rh_se: Optional[float] = None
    se_estimator: str = 'hc3'             # covariance estimator behind the SEs
    # The points the line took (`RateLine.n`), the count its ± rest on: two runs at one
    # angle are two points here and one angle in `n_angles_fitted`; 0 where no line ran.
    n_points: int = 0
    # Which slope `d_m2_s` is (`core.data_models.RATE_LINES`), and the free line's
    # intercept ±, the estimator's standard error, None where its fit returns none.
    line: str = 'origin'
    intercept_se: Optional[float] = None
    # The cumulant inputs that produced the per-point Gamma, echoed for the same reason
    # `gamma_source` is: this Rh is promotable, and both of these move it. Optional with
    # defaults, unlike `gamma_source`, because a 'single'-sourced fit reads neither and a
    # required field would force every such site to pass a value it did not use.
    cumulant_method: Optional[str] = None
    cumulant_fit_cutoff: Optional[float] = None
    # The residual weighting the per-point cumulants were ASKED for, resolved to the arm's
    # request token ('uniform', or the arm's default when none was named), for the same
    # reason as the pair above; None under a 'single' source. And the points -- angles in
    # deg, or concentrations in g/mL -- whose default weight could not be formed and so
    # fell back to 'uniform' on their own (`_fit_cumulants_nonlinear`), so a pooled number
    # built partly from unweighted points never travels without saying which.
    cumulant_weighting: Optional[str] = None
    cumulant_weighting_fallbacks: tuple = ()
    # The cumulant ORDER every per-point fit ran at, echoed with the three inputs above for
    # their reason: it moves the per-point Gamma, so it moves this promotable Rh. None
    # under a 'single' source, which fits no cumulant.
    cumulant_order: Optional[int] = None
    # What each per-point cumulant RECORDED -- the residual weighting that actually ran
    # (`CumulantResult.weighting`) and the sample time its sourced weight was evaluated on
    # (`CumulantResult.sample_time_provenance`) -- aligned with the sorted per-point arrays,
    # '' under a 'single' source. The request above says what was asked for; these say
    # what ran, so a pooled export can name an axis-derived stand-in as the per-fit export
    # does (the `cumulant_weighting_fallbacks` shape, one level wider).
    point_weightings: tuple = ()
    point_sample_time_provenance: tuple = ()
    # The leading lag channels every per-point fit was handed to drop, echoed for the
    # cumulant inputs' reason under either source, the single exponential's included, and
    # never computed with. None only on a result built by hand.
    skip_initial_channels: Optional[int] = None
    # every eligible measurement's per-point Γ/q²/D_app + quality tag, attached by the
    # controller run so the GUI table/graying come from the run.
    all_points: Optional[list] = None
    # Every note of the fit: the preconditions `rh_reliable` rests on, then the records
    # (e.g. a mixed sample identity -- the clause the module also emits via warnings.warn,
    # keep-both -- the dropped angles, the per-angle fits' own records).
    notes: Tuple[Note, ...] = ()
    # "Did the preconditions hold?" for the pooled Rh, the flag every per-measurement DLS
    # result carries, so it travels WITH the value to the Cross-Sample promotion instead of
    # stopping at the per-angle fits: a per-angle verdict (undecayed window, size range,
    # PDI) is rolled up here, and the pooled Rh is checked against the technique's size range
    # itself unless every entered run is VH (`size_range_applies`); a run's missing viscosity
    # fails it only when no run carries one, its size range judged with the line's own; a D
    # not finite or not above zero fails it with its own note (`fit_rate_line`). So a
    # flagged per-angle Rh never becomes an unflagged q->0 Rh.
    rh_reliable: bool = True
    # Always True: extrapolated over angle only, the Rh holds one concentration's
    # interactions (invariant 7). `core.notes.qualifiers` reads it.
    is_apparent: bool = True
    # The Stokes-Einstein inputs `rh_nm` was computed with, read off the measurements
    # whose rate entered the line, and which of them carry no viscosity, by their index
    # among the measurements this fit was handed (`pooled_stokes_einstein_inputs`); None
    # on a result built by hand.
    pooled_viscosity: Optional[PooledViscosity] = None

    @property
    def n_angles_fitted(self) -> int:
        """The angles whose decay rate entered the line: the angle levels
        (`analysis.sls.angle_levels`, the one angle identity) among `angles_deg` whose
        `gamma_s_inv` is finite and positive, the line's own drop key, so two runs at one
        angle are one angle and a dropped rate, carried as NaN or as its number at or below
        zero, is not counted. The one home of the count the texts print."""
        has_rate = finite_positive(np.asarray(self.gamma_s_inv, dtype=float))
        return int(angle_levels(np.asarray(self.angles_deg, dtype=float)[has_rate]).size)


@dataclass
class ConcentrationExtrapolationResult:
    """Extrapolation of the apparent diffusion coefficient to infinite dilution.

    D(c) = D0 (1 + kD c + ...).  D0 gives the infinite-dilution Rh; kD is the
    diffusion interaction parameter (positive in good solvents, negative in poor).
    """
    concentrations_g_per_mL: np.ndarray   # sorted ascending; ALL supplied, incl. dropped
    # Every point's D; one not finite and positive is left out of the line, carried as
    # Gamma / q^2 gives it (NaN where it gives no number).
    d_values_m2_s: np.ndarray
    d0_m2_s: float                    # intercept: D at c -> 0
    rh0_nm: float                     # Rh from D0
    kd_mL_per_g: float                # slope / D0
    slope: float                      # dD/dc  (m^2/s per g/mL)
    r_squared: float
    temperature_K: float
    n_concentrations: int             # distinct concentrations FITTED (dropped ones excluded)
    # Which fitter produced the per-point Gamma ('cumulant' | 'single'). REQUIRED, exactly
    # as on the sibling GammaQ2Result: with a default, a return site that forgot to pass it
    # would silently claim 'cumulant', and the controller invalidates cumulant-sourced
    # results on a method switch -- so the quiet failure is a result cleared, or kept, on a
    # provenance nobody wrote. A D0/Rh0 must not travel without the input that produced it.
    gamma_source: str
    # statistical (regression) standard errors (each concentration independent)
    d0_se: Optional[float] = None
    rh0_se: Optional[float] = None
    kd_se: Optional[float] = None
    se_estimator: str = 'hc3'             # covariance estimator behind the SEs
    # The points the D-vs-c line took, the count its ± rest on: a repeat is a point here
    # and one level in `n_concentrations`; 0 where no line ran.
    n_points: int = 0
    # The cumulant inputs that produced the per-point Gamma, echoed for the same reason
    # `gamma_source` is: this Rh is promotable, and both of these move it. Optional with
    # defaults, unlike `gamma_source`, because a 'single'-sourced fit reads neither and a
    # required field would force every such site to pass a value it did not use.
    cumulant_method: Optional[str] = None
    cumulant_fit_cutoff: Optional[float] = None
    # The residual weighting the per-point cumulants were ASKED for, resolved to the arm's
    # request token ('uniform', or the arm's default when none was named), for the same
    # reason as the pair above; None under a 'single' source. And the points -- angles in
    # deg, or concentrations in g/mL -- whose default weight could not be formed and so
    # fell back to 'uniform' on their own (`_fit_cumulants_nonlinear`), so a pooled number
    # built partly from unweighted points never travels without saying which.
    cumulant_weighting: Optional[str] = None
    cumulant_weighting_fallbacks: tuple = ()
    # The cumulant ORDER every per-point fit ran at; see `GammaQ2Result.cumulant_order`.
    cumulant_order: Optional[int] = None
    # What each per-point cumulant recorded; see `GammaQ2Result.point_weightings`.
    point_weightings: tuple = ()
    point_sample_time_provenance: tuple = ()
    # The leading lag channels every per-point fit was handed to drop; see
    # `GammaQ2Result.skip_initial_channels`.
    skip_initial_channels: Optional[int] = None
    # Reliability of the 1/coefficient kD = slope/D0 (the DLS sibling of the SLS
    # Mw = 1/intercept family). kD sign-flips when D0 <= 0 -- a WELL-conditioned fit (a
    # steep +slope extrapolating D0 below zero) still gives a finite kD, which
    # `well_conditioned` alone does NOT catch -- so this is False on a D0 > 0 sign guard
    # as well as the numerical-health flag, its inputs' decay rates and a finite value
    # (`extrapolate_diffusion_vs_concentration`). The kD the formula gives is still
    # reported at any finite non-zero D0, with no ± at D0 <= 0; a precondition note says
    # why.
    kd_reliable: bool = True
    well_conditioned: bool = True         # numerical-health of the [1, c] design
    cond: float = float('nan')            # condition number of the D-vs-c design
    # The Rh0 precondition flag, on the same name every DLS Rh carries (GammaQ2Result,
    # CumulantResult, the exponential results) so the promotion path reads one shape.
    rh_reliable: bool = True
    # every eligible measurement's per-point D_app + quality tag, attached by the
    # controller run so the GUI table/graying come from the run.
    all_points: Optional[list] = None
    # Every note of the fit: the kD causes (sign flip / ill-conditioned) and the Rh0 causes
    # (a rolled-up per-point verdict, the size range of the extrapolated Rh0), each about
    # the attributes it fails, then the records (e.g. a mixed system -- the clause the
    # module also emits via warnings.warn, keep-both).
    notes: Tuple[Note, ...] = ()
    # Always True: every D is one angle's Gamma/q^2 and only c goes to 0, never q, so
    # Rh0 is apparent (invariant 7). `core.notes.qualifiers` reads it.
    is_apparent: bool = True
    # The Stokes-Einstein inputs `rh0_nm` was computed with; see
    # `GammaQ2Result.pooled_viscosity`.
    pooled_viscosity: Optional[PooledViscosity] = None


# ---------------------------------------------------------------------------
# Rh <-> Gamma converters (for the visualization toggle and general use)
# ---------------------------------------------------------------------------

def gamma_to_rh_nm(gamma_s_inv, q_m_inv, temperature_K, viscosity_Pa_s):
    """Public converter: g1 decay rate Gamma (s^-1) -> hydrodynamic radius (nm)."""
    return _decay_rate_to_rh_nm(gamma_s_inv, q_m_inv, temperature_K, viscosity_Pa_s)


def rh_nm_to_gamma(rh_nm, q_m_inv, temperature_K, viscosity_Pa_s):
    """Public converter: hydrodynamic radius (nm) -> g1 decay rate Gamma (s^-1).

    Gamma = D q^2 with D = kB T / (6 pi eta Rh).
    """
    # The withhold contract is this function's own: an unusable Rh yields NaN, it does not
    # raise. A bare positivity test admits +inf, and `stokes_einstein_diffusion_coefficient`
    # refuses a non-finite Rh, so it would raise instead. The finiteness test keeps the
    # contract at this layer.
    if not (math.isfinite(rh_nm) and rh_nm > 0):
        return float('nan')
    d = stokes_einstein_diffusion_coefficient(rh_nm * 1e-9, temperature_K, viscosity_Pa_s)
    # The contract is enforced on the RESULT: the rate must be finite and above zero.
    # The guard above is about `rh_nm`; the expression is `d * q ** 2`, and that mismatch
    # breaks the contract at BOTH ends -- a Python-float `**` raises OverflowError at
    # q ~ 1e155, and the square underflows to 0.0 at q ~ 1e-170, returning a decay rate of
    # exactly zero: a plausible wrong number where NaN was promised.
    gamma = d * (q_m_inv * q_m_inv)            # `*` saturates to inf; `**` would RAISE
    return gamma if (math.isfinite(gamma) and gamma > 0) else float('nan')


# ---------------------------------------------------------------------------
# The identity each pooled line compares across the runs it fits
# ---------------------------------------------------------------------------
# Each engine records `mixed_sample_identity` when the runs it pools differ in its own
# form below. The two forms differ: concentration is part of Gamma vs q^2's identity and
# the axis D vs c fits. `m` is anything carrying `polymer_name`, `solvent_name`,
# `concentration_g_per_mL` and `temperature_K`: a DLSMeasurement here, the committed
# params read the same way in the controller's freshness stamp, so both agree.

def gamma_q2_identity(m):
    """The identity Gamma vs q^2 compares: the whole sample key, polymer, solvent,
    concentration and temperature in their comparison forms (`make_sample_key`)."""
    return make_sample_key(m.polymer_name, m.solvent_name, m.concentration_g_per_mL,
                           m.temperature_K)


def conc_extrap_identity(m):
    """The identity D vs c compares: polymer, solvent and temperature in their comparison
    forms, never the concentration it extrapolates over."""
    return (casefold_identity_name(m.polymer_name), casefold_identity_name(m.solvent_name),
            round_temperature_for_identity(m.temperature_K))


# ---------------------------------------------------------------------------
# Gamma vs q^2 (multi-angle)
# ---------------------------------------------------------------------------

#: The per-measurement fit inputs `analyze_gamma_q2` and
#: `extrapolate_diffusion_vs_concentration` forward to one measurement's own fit: the
#: delay window, and the baseline the caller measured on THAT correlogram -- a value to
#: subtract (`baseline`), or, for the nonlinear cumulant, the lag span its floating
#: baseline is measured over (`baseline_window`). Any other key is refused, so a
#: per-measurement dict cannot quietly override an input the whole pool shares.
PER_MEASUREMENT_FIT_KEYS = frozenset({'tau_min_s', 'tau_max_s', 'baseline',
                                      'baseline_window'})


def _per_measurement_fit_kwargs(measurements, fit_kwargs, gamma_source,
                                cumulant_method='linear') -> list:
    """One dict of fit inputs per measurement (empty when none were given), refusing a
    list that does not align with the measurements or a key outside
    `PER_MEASUREMENT_FIT_KEYS`.

    Each fit is sent only the baseline input it reads, the GUI's own rule for the same
    fits (`_AnalysisRegion.parametric_fit_kwargs`): the nonlinear cumulant takes the span
    its floating baseline is measured over (`baseline_window`), never a value, which would
    only steer its starting point; the linear cumulant and the single exponential take a
    value (`baseline`), never a span, which `fit_cumulants` would silently ignore on the
    linear arm. A pairing a fit does not read is refused rather than dropped, so a caller
    that routes one method's input to another fails loudly instead of fitting without
    the baseline the user placed. Aligned by position, as `measurements` is the one order
    the caller and this module share."""
    reads_window = gamma_source == 'cumulant' and cumulant_method == 'nonlinear'
    if fit_kwargs is None:
        return [{} for _ in measurements]
    fit_kwargs = list(fit_kwargs)
    if len(fit_kwargs) != len(measurements):
        raise ValueError(
            f"fit_kwargs has {len(fit_kwargs)} entries for {len(measurements)} "
            f"measurements; give one (possibly empty) dict per measurement.")
    out = []
    for kw in fit_kwargs:
        kw = dict(kw or {})
        unknown = set(kw) - PER_MEASUREMENT_FIT_KEYS
        if unknown:
            raise ValueError(
                f"fit_kwargs may carry only {sorted(PER_MEASUREMENT_FIT_KEYS)} per "
                f"measurement, got {sorted(unknown)}.")
        if 'baseline_window' in kw and not reads_window:
            raise ValueError(
                "baseline_window is the nonlinear cumulant's input — the lag span its "
                "floating baseline is measured over; this fit takes a baseline value "
                "(`baseline`) instead.")
        if 'baseline' in kw and reads_window:
            raise ValueError(
                "the nonlinear cumulant takes the lag span its floating baseline is "
                "measured over (`baseline_window`), not a baseline value, which would "
                "only steer its starting point.")
        out.append(kw)
    return out


class PointFit(NamedTuple):
    """One measurement's per-point fit, as the pooled engines and the controller's
    per-point table read it: the rate, its verdict and the precondition notes it rests on,
    whether the default weight fell back, the per-fit RECORD the pooled result relays --
    the fit's record notes, the weighting that ran and the sample time it was evaluated on
    ('' for each under a single-exponential source, which records no weighting) -- and the
    two values the table tags a point by: the fit's PDI (NaN under a single-exponential
    source, which reports none) and whether it converged (the fit's `success`)."""
    gamma: float
    rh_reliable: bool
    preconditions: Tuple[Note, ...]
    fell_back: bool
    notes: Tuple[Note, ...] = ()
    weighting: str = ''
    sample_time_provenance: str = ''
    pdi: float = float('nan')
    success: bool = True


def _records(notes) -> Tuple[Note, ...]:
    """The notes of `notes` that are not preconditions: what a per-point fit records about
    how it was obtained, which the pooled result relays."""
    preconditions = find_notes(notes, kind='precondition')
    return tuple(n for n in notes if n not in preconditions)


def _weight_fell_back(requested: Optional[str], recorded: str) -> bool:
    """Whether a cumulant fit's default weight fell back to 'uniform' on its own: True when
    the fit was asked for a weighting other than 'uniform' (`requested`, the request token;
    None is the arm's default) and recorded 'uniform' (`recorded`,
    `CumulantResult.weighting`), so the default's sourced weight could not be formed on its
    run. The vocabulary block of `cumulants.py` (`RECORDED_WEIGHTINGS`) names the two routes
    to a recorded 'uniform' -- asked for, or fallen back to -- and this test excludes the
    first."""
    return recorded == 'uniform' and requested != 'uniform'


def fit_point(measurement, *, gamma_source, tau_min_s, tau_max_s,
              skip_initial_channels=0, cumulant_method='linear',
              cumulant_fit_cutoff=CUMULANT_FIT_CUTOFF_DEFAULT,
              cumulant_weighting=None, cumulant_order=2, fit_kw=None):
    """A `PointFit` -- (Gamma, rh_reliable, its precondition notes, fell_back), the fit's
    record, its PDI and its convergence -- from one measurement's per-point fit: the fit
    `analyze_gamma_q2` and `extrapolate_diffusion_vs_concentration` run on each point, and
    that a caller may run once and hand them (`point_fits`).

    `fit_kw` is this measurement's own inputs (`PER_MEASUREMENT_FIT_KEYS`), laid over the
    shared window: a window key in it wins for this measurement, and a baseline key is
    handed to the fit as it stands. `cumulant_order` is the order of a cumulant fit.

    `fell_back` is True when the cumulant's default weight fell back to 'uniform' on its
    own (`_weight_fell_back`, the check's one home). Always False under a 'single' source.

    The verdict travels with the rate: the rate alone would drop every per-point
    precondition verdict (undecayed window, size range, PDI, no viscosity) on the way to
    the pooled fit, so a multi-angle Rh built from flagged fits would reach the caller
    clean. Both sources carry the pair on the same names.

    Every place that shows or uses a cumulant fit uses the same weighting and the same
    instrument inputs, one treatment for the whole family (this docstring is the rule's home). The
    inputs the nonlinear cumulant's default residual weight reads -- the committed mean
    count rate and the parser's per-channel sample times -- travel ON the measurement
    (`DLSMeasurement.mean_count_rate_cps` / `.sample_times_s`, set by
    `LoadedMeasurement.build`), so a per-point cumulant here reads the SAME weight inputs
    as the DLS tab's fit of that run by construction: nothing is threaded for them, and no
    caller can drop one. The WEIGHTING is threaded (`cumulant_weighting`, the user's
    Settings choice, as the method and cutoff are), and so are the order, the window and
    the baseline (`cumulant_order`, `fit_kw`): the per-point fit is the tab's own fit of
    that run only when the caller passes the tab's values for those.
    """
    kw = dict(tau_min_s=tau_min_s, tau_max_s=tau_max_s)
    kw.update(fit_kw or {})
    if gamma_source == 'cumulant':
        # This site READS THE USER'S CUTOFF AND WEIGHTING, unlike the cumulant seeds inside
        # other methods. The reason is not the call's shape but whose fit it is:
        # this is the same cumulant the user just configured, run on the same
        # measurement, and its Gamma is reported to them. A seed inside another method
        # is an implementation detail of that method and must not move when a
        # display-side setting does; a user-facing cumulant must.
        fit = fit_cumulants(measurement, order=cumulant_order,
                            skip_initial_channels=skip_initial_channels,
                            method=cumulant_method,
                            fit_cutoff=cumulant_fit_cutoff,
                            weighting=cumulant_weighting, **kw)
        fell_back = _weight_fell_back(cumulant_weighting, fit.weighting)
        # The preconditions the rate's verdict rests on, never one the fit carries about
        # another value (a negative PDI's), which no pooled verdict reads.
        return PointFit(fit.gamma_s_inv, fit.rh_reliable,
                        find_notes(fit, kind='precondition', fails='rh_reliable'), fell_back,
                        _records(fit.notes), fit.weighting, fit.sample_time_provenance,
                        fit.pdi, fit.success)
    elif gamma_source == 'single':
        fit = fit_single_exponential(
            measurement, skip_initial_channels=skip_initial_channels, **kw)
        return PointFit(fit.mode.gamma_s_inv, fit.mode.rh_reliable,
                        find_notes(fit.mode, kind='precondition', fails='rh_reliable'), False,
                        _records(fit.notes), success=fit.success)
    else:
        raise ValueError(
            f"gamma_source must be 'cumulant' or 'single', got {gamma_source!r}."
        )


def _fit_every_point(measurements, per_kw, where, **fit_args) -> List[PointFit]:
    """`fit_point` over the pooled set, naming the point when a fit REFUSES
    its inputs: a per-measurement input the fit cannot take (a baseline span holding too
    few of its live channels, a window that leaves too few points) would otherwise abort
    the whole pooled fit with a message that names no run. The refusal still aborts it --
    the inputs are the caller's, and a pool fitted around a silently dropped run is not
    what was asked for -- but it says which run. `where(m)` names a point ("at 30 deg").
    A refusal that names its cause (`RefusedInputs`) is re-raised as one, carrying its
    notes, so a caller relaying it names the cause; any other stays a plain ValueError."""
    fits = []
    for m, kw in zip(measurements, per_kw, strict=True):
        try:
            fits.append(fit_point(m, **fit_args, fit_kw=kw))
        except RefusedInputs as exc:
            raise RefusedInputs(
                exc.notes, f'The fit {where(m)} refused its inputs: {exc}') from exc
        except ValueError as exc:
            raise ValueError(f'The fit {where(m)} refused its inputs: {exc}') from exc
    return fits


def _given_point_fits(measurements, point_fits, fit_kwargs) -> List[PointFit]:
    """A caller's `point_fits`, one per measurement, in place of `_fit_every_point`:
    refused together with `fit_kwargs`, which only a fit run here would read, and when
    they do not align with `measurements`."""
    if fit_kwargs is not None:
        raise ValueError(
            "point_fits and fit_kwargs were both given: the per-point fits are already "
            "run, so no per-measurement fit inputs remain to apply; give one or the "
            "other.")
    return [f for _m, f in zip(measurements, point_fits, strict=True)]


def _relayed_point_notes(points: Sequence[float], fits: Sequence[PointFit], attr: str,
                         unit: str) -> Tuple[Note, ...]:
    """Each per-point fit's RECORD notes, each distinct one once, as notes about `attr`,
    the pooled result's per-point array they explain, with the points that carried it in
    its `where` (their coordinates in `unit`; `core.notes.render` prints them in front) --
    the relay `run_mode_map` makes of a run's notes. A pooled result is the only surface
    that shows its Rh, so a note about how a point was fitted (a floating baseline resting
    on its bound, µ₂ at its bound, dead channels) must reach it, and say where it was
    found. `points` and `fits` are aligned (the caller's sorted order)."""
    merged: dict = {}
    for x, fit in zip(points, fits, strict=True):
        for n in _lifted(fit.notes, attr):
            entry = merged.setdefault((n.code, n.values), [n, []])
            if float(x) not in entry[1]:
                entry[1].append(float(x))
    return tuple(replace(n, values={**n.values, WHERE: tuple(where), WHERE_UNIT: unit})
                 for n, where in merged.values())


def _entered_stokes_einstein_inputs(measurements, order, usable) -> PooledViscosity:
    """`pooled_stokes_einstein_inputs` over the measurements whose rate enters the line, in
    the caller's order, its `without` read against every measurement handed: a run whose
    rate is dropped never sets the scale (its drop is named by `unusable_rate_dropped`), as
    DDLS reads only its entered runs. `usable` is the line's mask in its sorted order,
    `order` the sort that made it. With no run entered there is no radius, and the
    temperature is the first measurement's."""
    entered = np.zeros(len(measurements), dtype=bool)
    entered[order] = usable
    kept = [i for i in range(len(measurements)) if entered[i]]
    pooled = pooled_stokes_einstein_inputs([measurements[i] for i in kept])
    if not kept:
        return pooled._replace(temperature_K=measurements[0].temperature_K)
    return pooled._replace(without=tuple(kept[j] for j in pooled.without))


def _decay_bearing(preconditions: Tuple[Note, ...]) -> bool:
    """Whether a flagged point's preconditions include one that bears on its decay rate
    (`core.note_registry.DECAY_BEARING_CODES`, the one roster every reader of the rule
    reads): such a point's Gamma, and so its D, is itself in doubt, where a point lacking
    only a viscosity has an exact Gamma and D and no radius."""
    return any(n.code in DECAY_BEARING_CODES for n in preconditions)


def _size_note_with_line_inputs(d_m2_s: float, temperature_K: Optional[float],
                                viscosity_Pa_s: Optional[float]) -> Optional[Note]:
    """The technique's size-range note (`size_range_check`, about the per-point fit's
    'rh_nm') of a fitted point whose own fit had no viscosity to size it with: its D through
    Stokes-Einstein with a pooled line's own temperature and viscosity, the inputs the
    line's radius reads: the size verdict the point would carry with that viscosity. None
    when the size lies in range, and when the D, the temperature or the viscosity is not
    usable (`_usable_input`), there being nothing to judge it with."""
    if not all(_usable_input(v) for v in (d_m2_s, temperature_K, viscosity_Pa_s)):
        return None
    rh_nm = stokes_einstein_rh(d_m2_s, temperature_K, viscosity_Pa_s) * 1e9
    return size_range_check(rh_nm, CUMULANT_MAX_RH_NM, CUMULANT_MIN_RH_NM)[1]


def _judged_without_viscosity(preconditions: Tuple[Note, ...], d_m2_s: float,
                              temperature_K: Optional[float],
                              viscosity_Pa_s: Optional[float], *,
                              size_range: bool = True) -> Tuple[Note, ...]:
    """A fitted point's own precondition notes, with `_size_note_with_line_inputs` added
    when its fit had no viscosity (its `no_viscosity` note) and observed its decay (no
    `decay_incomplete`: the size is asked only of an observed decay, the one precedence of
    `cumulants._cumulant_flags` and `exponentials._mode_flags`), and the size range applies
    to its run: `size_range` is the caller's `size_range_applies` reading of the point's
    measurement, False for a VH run, whose radius is no size. Each pooled line reads its
    points through it before rolling them up, so a run without a viscosity is judged
    against the size range with the line's temperature and viscosity, as it would be with
    that viscosity of its own."""
    codes = {n.code for n in preconditions}
    if not size_range or 'no_viscosity' not in codes or 'decay_incomplete' in codes:
        return tuple(preconditions)
    note = _size_note_with_line_inputs(d_m2_s, temperature_K, viscosity_Pa_s)
    return tuple(preconditions) if note is None else (*preconditions, note)


def _pooled_point_notes(point_preconditions: Sequence[Tuple[Note, ...]], inputs: str,
                        rh_attr: str, *, points: Sequence[float] = (), unit: str = '',
                        decay_about: Tuple[str, ...] = ()) -> Tuple[Note, ...]:
    """The flagged per-point verdicts of a pooled fit rolled up to the result, about the
    pooled Rh `rh_attr`: how many of the fitted runs were flagged for a cause bearing on
    their decay rate (`inputs_flagged_decay`, which fails a line's kD as well as its Rh)
    and how many for any other cause (`inputs_flagged`), each with its points in its
    `where`, each coordinate once -- a run counts once, in the first when it carries both
    -- and the first flagged point's own preconditions (the reason, with that point in
    their `where`, so a per-point cause never reads as the pooled fit's), since per-point
    notes differ in their values and a full list would bury the reader. `points` holds
    each fitted point's coordinate in `unit`, aligned with `point_preconditions`, as
    `_relayed_point_notes` takes them. `decay_about` names the other verdicts' attributes
    the decay count fails (a line's kD), so the count is about every value it fails, as
    the result's notes contract says. The per-point fits themselves carry every note.
    Empty when no fitted point is flagged."""
    # A point's missing viscosity is no cause here (invariant 4): its decay rate and
    # D are exact, the line's own Stokes-Einstein inputs (`pooled_stokes_einstein_inputs`)
    # take the carriers' viscosity and judge the point's size range with it
    # (`_judged_without_viscosity`), and the pooled result states a blank radius's
    # `no_viscosity` and lists the runs without one in its `pooled_viscosity`.
    point_preconditions = [tuple(n for n in pre if n.code != 'no_viscosity')
                           for pre in point_preconditions]
    flagged = [(float(x), pre) for x, pre in zip(points, point_preconditions, strict=True)
               if pre]
    if not flagged:
        return ()
    first_at, first = flagged[0]
    decay = tuple(x for x, pre in flagged if _decay_bearing(pre))
    other = tuple(x for x, pre in flagged if not _decay_bearing(pre))
    counts = []
    if decay:
        counts.append(Note('inputs_flagged_decay', (rh_attr, *decay_about), {
            'k': len(decay), 'n': len(point_preconditions), 'inputs': inputs,
            WHERE: tuple(dict.fromkeys(decay)), WHERE_UNIT: unit}))
    if other:
        counts.append(Note('inputs_flagged', (rh_attr,), {
            'k': len(other), 'n': len(point_preconditions), 'inputs': inputs,
            WHERE: tuple(dict.fromkeys(other)), WHERE_UNIT: unit}))
    return (*counts,
            *(replace(n, values={**n.values, WHERE: (first_at,), WHERE_UNIT: unit})
              for n in _lifted(first, rh_attr)))


def analyze_gamma_q2(
    measurements: List[DLSMeasurement],
    gamma_source: str = 'cumulant',
    tau_min_s: Optional[float] = None,
    tau_max_s: Optional[float] = None,
    skip_initial_channels: int = 0,
    cumulant_method: str = 'linear',
    cumulant_fit_cutoff: float = CUMULANT_FIT_CUTOFF_DEFAULT,
    estimator: str = 'hc3',
    cumulant_weighting: Optional[str] = None,
    cumulant_order: int = 2,
    fit_kwargs: Optional[Sequence[Optional[Mapping]]] = None,
    point_fits: Optional[Sequence[PointFit]] = None,
    line: str = 'origin',
) -> GammaQ2Result:
    """Analyze Gamma vs q^2 across angles for one sample.

    Fits a decay rate at each angle, then the line of the usable rates against q^2
    (`analysis.dls._common.fit_rate_line`): D is the slope of the line `line` names, the
    line through the origin or the line with a free intercept, and the free line's
    intercept, R^2 and intercept over the mean rate are reported in either position.
    Stokes-Einstein reads the temperature and viscosity of
    the first measurement whose rate enters the line and that carries a viscosity
    (`pooled_stokes_einstein_inputs`); a dropped measurement never sets them, and one
    without a viscosity stays in the line and is listed on `pooled_viscosity`.

    Parameters
    ----------
    measurements : list of DLSMeasurement
        Two or more measurements of the SAME sample (same polymer, solvent,
        concentration, temperature) at DIFFERENT angles.
    gamma_source : str
        How to get Gamma at each angle: 'cumulant' (first cumulant, default) or
        'single' (single-exponential fit).
    tau_min_s, tau_max_s : float, optional
        Delay-time window passed through to the per-angle fits.
    skip_initial_channels : int
        Number of leading correlator channels every per-angle fit drops by index before
        its window (default 0, none); see `apply_tau_window`. Echoed on the result under
        either source.
    cumulant_method : str
        'linear' (default) or 'nonlinear', the method of every per-angle cumulant fit
        (`fit_cumulants`' `method`); echoed on the result. Unused under a 'single' source.
    cumulant_fit_cutoff : float
        The amplitude cutoff of every per-angle cumulant fit (`fit_cumulants`'
        `fit_cutoff`; default CUMULANT_FIT_CUTOFF_DEFAULT); echoed on the result. Unused
        under a 'single' source.
    estimator : str
        The covariance estimator behind the slope's standard error and the Rh SE derived
        from it: 'hc3' (default; HC3, which does not assume equal precision across angles
        and reads wide on few of them) or 'ols' (classical, an opt-in for comparability,
        right under equal noise and narrow where the noisier angles sit at the ends of the
        range). Recorded on the result as `se_estimator` (invariant 8).
    cumulant_weighting : str, optional
        The residual weighting of every per-angle cumulant, passed to `fit_cumulants` as
        `cumulant_method` and `cumulant_fit_cutoff` are; None is the arm's default. An angle
        whose default weight cannot be formed falls back to 'uniform' on its own, and the
        result records which (`cumulant_weighting_fallbacks`, and a record on `notes`).
    cumulant_order : int
        The order of every per-angle cumulant fit (default 2), echoed on the result as
        `cumulant_order`. Unused under a 'single' source.
    fit_kwargs : sequence of dict, optional
        One dict per measurement, aligned with `measurements`, of that measurement's OWN
        fit inputs (`PER_MEASUREMENT_FIT_KEYS`): each angle's baseline is measured on its
        own correlogram, and the nonlinear cumulant takes the span itself, so no single
        value could stand for all of them. A window key in a dict overrides
        `tau_min_s`/`tau_max_s` for that measurement. None (the default) is every
        measurement's fit on the shared inputs alone.
    point_fits : sequence of PointFit, optional
        One per measurement, aligned with `measurements`: each point's fit already run by
        `fit_point` on the inputs this call names, used in place of fitting it again.
        The caller vouches for those inputs, since the result echoes this call's
        cumulant inputs; refused together with `fit_kwargs`, which only a fit run here
        would read.
    line : str
        Which slope is reported as D, `core.data_models.RATE_LINES`: 'origin' (the
        default), the line through the origin, or 'free', the line with a free intercept;
        recorded on the result. The free line's intercept carries its standard error under
        `estimator` in either position. A selected D that is not finite or not above zero
        gives no Rh and fails `rh_reliable`, with the note that names which.

    Returns
    -------
    GammaQ2Result

    Raises
    ------
    ValueError
        If fewer than two measurements, or they are not at distinct angles; if `line` is
        not in `RATE_LINES` where a line is fitted (`fit_rate_line`); or if `point_fits`
        is given together with `fit_kwargs`, or does not align with `measurements`.
    """
    if len(measurements) < 2:
        raise ValueError(
            f"Gamma vs q^2 needs at least two angles, got {len(measurements)}."
        )

    # Check they are the same sample (sample_key ignores angle, so all should match).
    # Combination doctrine rule 2 (disclosure), core/data_models.py: an identity
    # mix computes and notes; the note travels to the export Comments.
    notes: list = []       # the result's records (keep-both with the warning)
    keys = {gamma_q2_identity(m) for m in measurements}
    if len(keys) > 1:
        # Single source of the message -> both the note and the warning.
        mixed = Note('mixed_sample_identity', (), {
            'fields': ('polymer', 'solvent', 'concentration', 'temperature')})
        notes.append(mixed)
        warnings.warn(render(mixed, surface='export'), UserWarning, stacklevel=2)

    angles = np.array([m.angle_deg for m in measurements], dtype=float)
    # Angles are counted as levels of the one angle identity (`analysis.sls.angle_levels`),
    # so two texts of one angle are one angle.
    if angle_levels(angles).size < 2:
        raise ValueError(
            "Gamma vs q^2 needs runs at distinct angles; the angles "
            "supplied are not all different."
        )

    q = np.array([_measurement_q_m(m) for m in measurements])
    q2 = q ** 2
    # A non-finite scattering vector is a PARAMETER error, not a fit failure: q =
    # 4*pi*n/lambda*sin(theta/2), so it can only come from a refractive index or a
    # wavelength that has gone non-finite. Raise here, beside the other input errors and
    # before the fits, rather than degrade to a table of NaNs -- the user can act on this
    # one, and only a clear message tells them where to look. (Guarding here also means
    # the line's `unc.through_origin_fit` below cannot silently withhold first and make the
    # error arrive one operation late.)
    if not np.all(np.isfinite(q2)):
        raise ValueError(
            "The scattering vector q is not finite for at least one run, so "
            "Gamma vs q^2 cannot be fit. q = 4*pi*n/lambda*sin(theta/2) — check the "
            "solvent refractive index and the wavelength on these runs."
        )
    weighting_echo = (_resolve_weighting(cumulant_method, cumulant_weighting)
                      if gamma_source == 'cumulant' else None)
    order_echo = int(cumulant_order) if gamma_source == 'cumulant' else None
    if point_fits is not None:
        fits = _given_point_fits(measurements, point_fits, fit_kwargs)
    else:
        per_kw = _per_measurement_fit_kwargs(measurements, fit_kwargs, gamma_source,
                                             cumulant_method)
        fits = _fit_every_point(measurements, per_kw, lambda m: f'at {m.angle_deg:g} deg',
                                gamma_source=gamma_source, tau_min_s=tau_min_s,
                                tau_max_s=tau_max_s,
                                skip_initial_channels=skip_initial_channels,
                                cumulant_method=cumulant_method,
                                cumulant_fit_cutoff=cumulant_fit_cutoff,
                                cumulant_weighting=cumulant_weighting,
                                cumulant_order=cumulant_order)
    gamma = np.array([f.gamma for f in fits], dtype=float)
    point_notes = [f.preconditions if not f.rh_reliable else () for f in fits]

    # sort by q^2 ascending for clean output
    order = np.argsort(q2)
    angles, q, q2, gamma = angles[order], q[order], q2[order], gamma[order]
    point_notes = [point_notes[i] for i in order]
    sorted_fits = [fits[i] for i in order]
    fallbacks = tuple(float(angles[k]) for k, f in enumerate(sorted_fits) if f.fell_back)
    notes.extend(_relayed_point_notes(angles, sorted_fits, 'gamma_s_inv', 'deg'))
    record = dict(point_weightings=tuple(f.weighting for f in sorted_fits),
                  point_sample_time_provenance=tuple(
                      f.sample_time_provenance for f in sorted_fits))

    # A measurement whose decay rate is not finite and positive -- at or below zero (a
    # weak, noisy or rising correlogram) or non-finite (a failed fit) -- is DROPPED from
    # the line and disclosed on `notes`, as `extrapolate_diffusion_vs_concentration` does:
    # fitted, a negative Gamma would bias D and a NaN one would NaN the whole result. The
    # returned arrays keep EVERY angle, a dropped rate at or below zero as the fit gave it
    # with its signed D_app and a rate that is not finite as NaN, no number, so every
    # surface keeps the row -- an omitted angle must never look unmeasured. Every read
    # below the drop takes the usable subset.
    usable = finite_positive(gamma)
    if not usable.all():
        notes.append(Note('unusable_rate_dropped', ('gamma_s_inv', 'd_app_m2_s'), {
            'n_dropped': int((~usable).sum()), 'n': int(angles.size), 'points': 'runs',
            'quantity': 'Γ'}))
    gamma = np.where(np.isfinite(gamma), gamma, np.nan)
    # T and eta from the first run whose rate enters and that carries a viscosity, in the
    # caller's order; a run without one stays in the line, its size range judged with them
    # unless the range does not apply to it (a VH run, `size_range_applies`).
    pooled = _entered_stokes_einstein_inputs(measurements, order, usable)
    temperature_K, eta = pooled.temperature_K, pooled.viscosity_Pa_s
    judged = [size_range_applies(measurements[i]) for i in order]
    fitted_notes = [_judged_without_viscosity(pre, d_from_gamma(g, qk), temperature_K, eta,
                                              size_range=j)
                    for pre, g, qk, u, j in zip(point_notes, gamma, q, usable, judged,
                                                strict=True)
                    if u]

    # Each point's apparent D through the guarded quotient, signed as its rate is, and NaN
    # where Gamma / q^2 gives no number (a non-finite rate, a q^2 of 0, a quotient out of
    # float range).
    d_app = np.array([d_from_gamma(g, qk) for g, qk in zip(gamma, q, strict=True)],
                     dtype=float)
    n_usable = int(angle_levels(angles[usable]).size)
    if n_usable < 2:
        # Fewer than two distinct angles survived, so there is no line to fit. Withheld
        # rather than raised, as in the sibling: the INPUT was valid and the data failed.
        too_few = Note('too_few_points', ('d_m2_s', 'rh_nm'),
                       {'n': n_usable, 'points': 'angles', 'need': 2})
        nan = float('nan')
        return GammaQ2Result(
            angles_deg=angles, q_m_inv=q, q2_m2=q2, gamma_s_inv=gamma,
            d_app_m2_s=d_app,
            d_m2_s=nan, rh_nm=nan, r_squared=nan, intercept_s_inv=nan,
            intercept_relative=nan, d_app_trend_rel=nan,
            gamma_source=gamma_source, temperature_K=temperature_K,
            d_se=None, rh_se=None, se_estimator=estimator, line=line,
            notes=_all_notes(too_few, notes),
            cumulant_method=(cumulant_method if gamma_source == 'cumulant' else None),
            cumulant_fit_cutoff=(cumulant_fit_cutoff if gamma_source == 'cumulant'
                                 else None),
            cumulant_weighting=weighting_echo, cumulant_weighting_fallbacks=fallbacks,
            cumulant_order=order_echo, **record,
            skip_initial_channels=skip_initial_channels,
            rh_reliable=False, pooled_viscosity=pooled,
        )
    q2_fit, g_fit, d_app_fit = q2[usable], gamma[usable], d_app[usable]

    # The line of the usable rates against q^2: D is the slope `line` names, and the free
    # line's intercept, R^2 and relative intercept are reported in either position, each
    # ± the regression's (each angle is an independent measurement).
    rate_line = fit_rate_line(q2_fit, g_fit, line, estimator)
    d, d_se = rate_line.d_m2_s, rate_line.d_se

    # q-dependence of D_app (internal-mode indicator), expressed relatively.
    if q2_fit.max() > q2_fit.min():
        dapp_slope = unc.polyfit_or_nan(q2_fit, d_app_fit, 1)[0]
        dapp_trend_rel = float(dapp_slope * (q2_fit.max() - q2_fit.min())
                               / d_app_fit.mean())
    else:
        dapp_trend_rel = float('nan')

    # D enters a radius only where the line's own verdict on it holds (its preconditions
    # empty: D finite and above zero), so the note saying why Rh is blank and the gate
    # that blanks it are one computation; `stokes_einstein_rh` refuses a non-finite D.
    if eta is not None and not rate_line.preconditions:
        rh = stokes_einstein_rh(d, temperature_K, eta) * 1e9
    else:
        rh = float('nan')

    # Rh ~ 1/D, so the fractional SE carries over (sigma_Rh/Rh = sigma_D/D).
    rh_se = unc.se_or_none(unc.power_law_se(rh, d, d_se, -1) if math.isfinite(rh) else None)
    # Why each ± is absent beside its value: the line's own word, and Rh's from D's.
    absent = no_pm_notes(
        ('d_se', d, d_se, rate_line.d_se_absent),
        ('intercept_se', rate_line.intercept_s_inv, rate_line.intercept_se,
         rate_line.intercept_se_absent),
        ('rh_se', rh, rh_se, inherited_absent(('D', d_se))))

    # The pooled verdict: the per-angle preconditions of the fits this line rests on
    # (rolled up -- a flagged Gamma makes the slope through it suspect whichever angle
    # it sits at), the technique's size range applied to the pooled Rh itself unless every
    # run whose rate entered is VH (`size_range_applies`), the missing-viscosity cause of
    # a blank Rh, and a D the radius cannot be read from. `_result_flags`, the disjunction
    # every arm uses, so a flag at one angle is never cleared by seven clean neighbours.
    _size_ok, size_note = (
        size_range_check(rh, CUMULANT_MAX_RH_NM, CUMULANT_MIN_RH_NM)
        if any(j for j, u in zip(judged, usable, strict=True) if u) else (True, None))
    pool_visc = _no_viscosity_note() if eta is None else None
    rh_reliable, preconditions = _result_flags(
        _pooled_point_notes(fitted_notes, 'runs', 'rh_nm', points=angles[usable],
                            unit='deg', decay_about=FREE_LINE_FIELDS),
        size_note, pool_visc, rate_line.preconditions)

    return GammaQ2Result(
        angles_deg=angles, q_m_inv=q, q2_m2=q2, gamma_s_inv=gamma,
        d_app_m2_s=d_app, d_m2_s=d, rh_nm=rh,
        r_squared=rate_line.r_squared, intercept_s_inv=rate_line.intercept_s_inv,
        intercept_relative=rate_line.intercept_relative,
        d_app_trend_rel=dapp_trend_rel,
        gamma_source=gamma_source, temperature_K=temperature_K,
        d_se=d_se, rh_se=rh_se,
        se_estimator=estimator, n_points=rate_line.n, line=line,
        intercept_se=rate_line.intercept_se,
        cumulant_method=(cumulant_method if gamma_source == 'cumulant' else None),
        cumulant_fit_cutoff=(cumulant_fit_cutoff if gamma_source == 'cumulant'
                             else None),
        cumulant_weighting=weighting_echo, cumulant_weighting_fallbacks=fallbacks,
        cumulant_order=order_echo, **record,
        skip_initial_channels=skip_initial_channels,
        notes=_all_notes(preconditions, rate_line.records, notes,
                         _runs_differ_notes(pooled, ('rh_nm',), rh), absent),
        rh_reliable=rh_reliable, pooled_viscosity=pooled,
    )


# ---------------------------------------------------------------------------
# Concentration extrapolation
# ---------------------------------------------------------------------------

def extrapolate_diffusion_vs_concentration(
    measurements: List[DLSMeasurement],
    gamma_source: str = 'cumulant',
    tau_min_s: Optional[float] = None,
    tau_max_s: Optional[float] = None,
    skip_initial_channels: int = 0,
    cumulant_method: str = 'linear',
    cumulant_fit_cutoff: float = CUMULANT_FIT_CUTOFF_DEFAULT,
    estimator: str = 'hc3',
    cond_limit: float = unc.COND_LIMIT,
    cumulant_weighting: Optional[str] = None,
    cumulant_order: int = 2,
    fit_kwargs: Optional[Sequence[Optional[Mapping]]] = None,
    point_fits: Optional[Sequence[PointFit]] = None,
) -> ConcentrationExtrapolationResult:
    """Extrapolate the apparent diffusion coefficient to infinite dilution.

    For each measurement, D_app = Gamma / q^2 is computed (Gamma from the chosen
    source). D_app is then fit linearly against concentration and extrapolated to
    c -> 0:

        D(c) = D0 (1 + kD c)

    giving the infinite-dilution diffusion coefficient D0 (and thus Rh0) and the
    diffusion interaction parameter kD = slope / D0. Rh0's temperature and viscosity are
    read as `analyze_gamma_q2` reads its own: from the first measurement whose D enters
    the fit and that carries a viscosity (`pooled_stokes_einstein_inputs`).

    The measurements should be the same polymer/solvent/temperature at different
    concentrations. They may be at a single common angle (the usual case) or each
    reduced via Gamma/q^2; since D_app is angle-independent for pure diffusion,
    either works, but mixing angles will fold any q-dependence into the result.

    A measurement whose D_app is not finite and positive (from a Gamma at or below zero
    -- a cumulant fit on a weak, noisy correlogram does this -- or a non-finite one) is
    DROPPED from the fit and the drop is recorded on `notes`; the remaining
    concentrations are extrapolated normally. `d_values_m2_s` still carries that point:
    its signed D where Gamma / q^2 gives one, and a NaN where it gives none -- which the
    plotting layer marks with a dotted vertical line, since a NaN in a scatter draws
    nothing and an invisible omission is what this policy must not look like -- and
    `n_concentrations` counts only what was fitted. If fewer than two distinct
    concentrations survive there is nothing to extrapolate, and the whole result is
    withheld (NaN) with a `too_few_points` precondition note saying so.

    kD = slope / D0 is reported at every finite non-zero D0, signed; at D0 <= 0 it is
    flagged (`kd_reliable` False, the `d0_nonpositive` note), carries no ± and gives no
    Rh0, since `stokes_einstein_rh` refuses a non-positive D.

    Parameters
    ----------
    measurements : list of DLSMeasurement
        Two or more measurements at different concentrations.
    gamma_source : str
        'cumulant' (default) or 'single'.
    tau_min_s, tau_max_s : float, optional
        Delay-time window passed to the per-measurement fits.
    skip_initial_channels, cumulant_method, cumulant_fit_cutoff : optional
        The leading channels every per-measurement fit drops, and the method and
        amplitude cutoff of every per-concentration cumulant; see `analyze_gamma_q2`,
        whose parameters these mirror, echoes included.
    estimator : str
        The covariance estimator behind the SEs of D0, Rh0 and kD: 'hc3' (default; HC3,
        which does not assume equal precision across concentrations and reads wide on a
        short ladder, kD's about 1.5 times the spread on five concentrations and 1.8 on
        four) or 'ols' (classical, an opt-in for comparability, right under equal noise and
        narrow where the noisier concentrations sit at the ends of the ladder). Recorded on
        the result as `se_estimator` (invariant 8).
    cond_limit : float
        The condition-number ceiling for the [1, c] design (default
        `analysis.uncertainty.COND_LIMIT`, 1e12, whose comment says how the condition
        number is measured), a numerical-health criterion and not a physics threshold:
        above it the fit is not `well_conditioned` and kD is flagged unreliable with an
        `ill_conditioned` note, the values still reported.
    cumulant_weighting : str, optional
        The residual weighting of every per-concentration cumulant; see
        `analyze_gamma_q2`, whose parameter this mirrors, fallback record included.
    cumulant_order, fit_kwargs, point_fits
        The per-point cumulant order, each measurement's own fit inputs and its fit
        already run; see `analyze_gamma_q2`, whose parameters these mirror.

    Returns
    -------
    ConcentrationExtrapolationResult

    Raises
    ------
    ValueError
        If fewer than two distinct concentrations are supplied; or if `point_fits` is
        given together with `fit_kwargs`, or does not align with `measurements`.
    """
    if len(measurements) < 2:
        raise ValueError(
            f"Concentration extrapolation needs at least two runs, got "
            f"{len(measurements)}."
        )

    # Warn if polymer/solvent/temperature are not consistent.
    # Combination doctrine rule 2 (disclosure), core/data_models.py: an identity
    # mix computes and notes; the note travels to the export Comments. Compared
    # through the SHARED identity forms, never raw values, so a ladder the workspace
    # groups as one sample ('PVP' and 'pvp ') is not called mixed.
    notes: list = []       # the result's records (keep-both with the warning)
    ids = {conc_extrap_identity(m) for m in measurements}
    if len(ids) > 1:
        # Single source of the message -> both the note and the warning.
        mixed = Note('mixed_sample_identity', (),
                     {'fields': ('polymer', 'solvent', 'temperature')})
        notes.append(mixed)
        warnings.warn(render(mixed, surface='export'), UserWarning, stacklevel=2)

    conc = np.array([m.concentration_g_per_mL for m in measurements], dtype=float)
    # Distinct as `round_concentration_for_identity` judges them, the count the roster's
    # D-vs-c row takes: one concentration identity for every count, so this refusal and
    # the roster never disagree about how many concentrations a set holds.
    if np.unique([round_concentration_for_identity(float(x)) for x in conc]).size < 2:
        raise ValueError(
            "Concentration extrapolation needs at least two distinct "
            "concentrations; the values supplied are not all different."
        )

    # `d_from_gamma`, not an inline `gamma / q ** 2`: written inline this carries both
    # float-boundary defects the helper exists to close -- a Python-float `**` RAISES
    # OverflowError at q ~ 1e155, and the square underflows to 0.0 at q ~ 1e-170 for a
    # ZeroDivisionError. `analyze_gamma_q2` above forms its D_app through it too.
    weighting_echo = (_resolve_weighting(cumulant_method, cumulant_weighting)
                      if gamma_source == 'cumulant' else None)
    order_echo = int(cumulant_order) if gamma_source == 'cumulant' else None
    if point_fits is not None:
        fits = _given_point_fits(measurements, point_fits, fit_kwargs)
    else:
        per_kw = _per_measurement_fit_kwargs(measurements, fit_kwargs, gamma_source,
                                             cumulant_method)
        fits = _fit_every_point(
            measurements, per_kw,
            # A run with no concentration is named "n/a" (the measurement's own repr), so
            # its refusal still surfaces as the named ValueError rather than a format
            # TypeError.
            lambda m: (f'at {m.concentration_g_per_mL:.4g} g/mL'
                       if m.concentration_g_per_mL is not None else 'at c = n/a')
                      + f', {m.angle_deg:g} deg',
            gamma_source=gamma_source, tau_min_s=tau_min_s, tau_max_s=tau_max_s,
            skip_initial_channels=skip_initial_channels, cumulant_method=cumulant_method,
            cumulant_fit_cutoff=cumulant_fit_cutoff, cumulant_weighting=cumulant_weighting,
            cumulant_order=cumulant_order)
    d_app = np.array([d_from_gamma(f.gamma, _measurement_q_m(m))
                      for f, m in zip(fits, measurements, strict=True)])
    # The per-point verdict rides beside its D (see `fit_point`); it is
    # rolled up over the FITTED points below, once the drop has decided which those are.
    point_notes = [f.preconditions if not f.rh_reliable else () for f in fits]

    order = np.argsort(conc)
    conc, d_app = conc[order], d_app[order]
    point_notes = [point_notes[i] for i in order]
    sorted_fits = [fits[i] for i in order]
    fallbacks = tuple(float(conc[k]) for k, f in enumerate(sorted_fits) if f.fell_back)
    notes.extend(_relayed_point_notes(conc, sorted_fits, 'd_values_m2_s', 'g/mL'))
    record = dict(point_weightings=tuple(f.weighting for f in sorted_fits),
                  point_sample_time_provenance=tuple(
                      f.sample_time_provenance for f in sorted_fits))

    # A measurement whose D_app is not finite and positive is DROPPED from the fit. A Gamma
    # at or below zero -- a cumulant fit on a weak, noisy correlogram gives one in ordinary
    # conditions -- has a signed D, which would pull D0, kD and Rh0 toward it, and a NaN one
    # would NaN them all together. The surviving concentrations still answer the question,
    # so they are fitted and the drop is disclosed on `notes`. The full arrays are still
    # returned, a dropped point's D carried as Gamma / q^2 gives it (NaN where none).
    usable = finite_positive(d_app)
    if not usable.all():
        # The note names no cause because a D is dropped for several -- a Gamma at or below
        # zero, a non-finite one, a q outside the representable range, a quotient that
        # over/underflows -- and naming one would assert a cause that may not have occurred.
        notes.append(Note('unusable_rate_dropped', ('d_values_m2_s',), {
            'n_dropped': int((~usable).sum()), 'n': int(conc.size),
            'points': 'runs', 'quantity': 'D'}))
    conc_fit, d_fit = conc[usable], d_app[usable]
    # T and eta as `analyze_gamma_q2` reads its own: from the runs whose D enters.
    pooled = _entered_stokes_einstein_inputs(measurements, order, usable)
    temperature_K, eta = pooled.temperature_K, pooled.viscosity_Pa_s

    n_usable = int(np.unique([round_concentration_for_identity(float(x))
                              for x in conc_fit]).size)
    if n_usable < 2:
        # Fewer than two distinct concentrations survived, so there is nothing to
        # extrapolate. Withheld rather than raised: the INPUT was valid (the guards above
        # passed) and it is the data that failed, which is a flag-don't-crash case. Note
        # `linear_fit` would not raise here either -- on one point it returns a slope and
        # `well_conditioned = True` -- so the fit is skipped, not fitted-and-discarded.
        too_few = Note('too_few_points', ('d0_m2_s', 'rh0_nm', 'kd_mL_per_g'),
                       {'n': n_usable, 'points': 'concentrations', 'need': 2})
        return ConcentrationExtrapolationResult(
            concentrations_g_per_mL=conc, d_values_m2_s=d_app,
            d0_m2_s=float('nan'), rh0_nm=float('nan'), kd_mL_per_g=float('nan'),
            slope=float('nan'), r_squared=float('nan'),
            temperature_K=temperature_K,
            # ZERO, not the survivor count: the field means concentrations FITTED, and no
            # fit ran, so `1` would describe a design that never existed.
            n_concentrations=0, gamma_source=gamma_source,
            d0_se=None, rh0_se=None, kd_se=None, se_estimator=estimator,
            cumulant_method=(cumulant_method if gamma_source == 'cumulant' else None),
            cumulant_fit_cutoff=(cumulant_fit_cutoff if gamma_source == 'cumulant'
                                 else None),
            cumulant_weighting=weighting_echo, cumulant_weighting_fallbacks=fallbacks,
            cumulant_order=order_echo, **record,
            skip_initial_channels=skip_initial_channels,
            kd_reliable=False, well_conditioned=False, cond=float('inf'),
            rh_reliable=False, pooled_viscosity=pooled,
            notes=_all_notes(too_few, notes),
        )
    # A run without a viscosity has its size range judged with the line's T and eta, unless
    # the range does not apply to it (a VH run, `size_range_applies`).
    judged = [size_range_applies(measurements[i]) for i in order]
    point_notes = [_judged_without_viscosity(pre, d, temperature_K, eta, size_range=j)
                   for pre, d, u, j in zip(point_notes, d_app, usable, judged, strict=True)
                   if u]

    lf = unc.linear_fit(conc_fit, d_fit, estimator, cond_limit)  # D(c)=D0+slope*c; cov [intercept, slope]
    slope, intercept = lf.slope, lf.intercept
    d0 = float(intercept)
    r2 = lf.r_squared
    # kD = slope/D0 is a 1/coefficient quantity. A non-positive infinite-dilution D0 is
    # unphysical AND makes kD sign-flip (a good-solvent +slope misread as poor-solvent), so
    # `d0_ok` (D0 finite and > 0) gates its verdict, its ± and Rh0: kD is then shown as
    # computed, flagged, with no ±. `d0_ok` tests FINITENESS as well: a bare `d0 > 0` admits
    # +inf, and kD = slope/inf = 0.0 would pass `isfinite(kd)` and read reliable. At D0 <= 0
    # an overflowed kD is no number and is NaN; at D0 > 0 it stays as computed, named by
    # `kd_not_finite` below.
    d0_ok = finite_positive(d0)
    kd = float(slope / d0) if (math.isfinite(d0) and d0 != 0.0) else float('nan')
    if not (d0_ok or math.isfinite(kd)):
        kd = float('nan')

    # Statistical SEs: D0 from the intercept; kD = slope/D0 through the 2x2 cov, gated on
    # D0 above zero (kD divides by it) and on both coefficients' standard errors, since it
    # reads both: the fit's own word on each (`LinearFit.*_se_absent`) is the gate and the
    # reason in one, '' where that standard error is reported; a propagation past the gates
    # that still gives none keeps '', which the mint rule names not finite (`no_pm_notes`).
    d0_se = unc.se_or_none(lf.intercept_se)
    kd_se = None
    kd_absent = ('intercept_nonpositive' if not d0_ok
                 else lf.intercept_se_absent or lf.slope_se_absent)
    if not kd_absent:
        # `power_or_nan`, not `d0 ** 2`: `d0_ok` is a predicate about d0 while the
        # division is by its SQUARE, so it cannot answer the question. A Python-float `**`
        # RAISES at the overflow tail rather than saturating, so this would crash at
        # d0 = 1e200 and hit ZeroDivisionError at 1e-200, out of an SE path whose whole
        # contract is to withhold.
        kd_se = unc.se_or_none(unc.propagate(
            [-slope / unc.power_or_nan(d0, 2), 1.0 / d0], lf.cov))  # [intercept, slope]

    # Reliability of kD: a finite value from a D0 > 0, well-conditioned fit over inputs
    # whose decay rates hold, each failed precondition on its own note (invariant 4
    # clause 1) and the value still shown. The D0 <= 0 sign flip is NOT a conditioning
    # failure (the design can be perfectly well-conditioned), so it has its own guard. An
    # input flagged for a cause bearing on its decay rate (`DECAY_BEARING_CODES`) fails
    # kD as it fails Rh0, named by `inputs_flagged_decay` in the Rh0 roll-up below; a
    # cause that does not (a missing viscosity) leaves kD standing.
    decay_flagged = any(_decay_bearing(pre) for pre in point_notes)
    kd_reliable = bool(d0_ok and lf.well_conditioned and math.isfinite(kd)
                       and not decay_flagged)
    # The note splits `d0_ok` back into its two halves because they are different
    # failures: a fit that returned no D0 at all must not be reported as a non-positive
    # D0, a cause that did not occur. Only the note splits -- one predicate still gates
    # every USE of D0. A kD past the float range from a usable D0 is named on its own.
    d0_about = ('d0_m2_s', 'kd_mL_per_g', 'rh0_nm')
    if not math.isfinite(d0):
        d0_note = Note('d0_not_finite', d0_about)
    elif not d0_ok:
        d0_note = Note('d0_nonpositive', d0_about, {'d0': d0, 'limit': 0.0})
    else:
        d0_note = None
    cond_note = (None if lf.well_conditioned else
                 Note('ill_conditioned', ('kd_mL_per_g',),
                      {'cond': lf.cond, 'limit': lf.cond_limit}))
    overflow_note = (Note('kd_not_finite', ('kd_mL_per_g',))
                     if d0_ok and not math.isfinite(kd) else None)

    if eta is not None and d0_ok:                    # d0_ok: see the kD block above
        rh0 = stokes_einstein_rh(d0, temperature_K, eta) * 1e9
    else:
        rh0 = float('nan')
    rh0_se = unc.se_or_none(unc.power_law_se(rh0, d0, d0_se, -1)
                            if math.isfinite(rh0) else None)
    # Why each ± is absent beside its value: the fit's own word for D0, kD's gate above,
    # and Rh0's from D0's.
    absent = no_pm_notes(('d0_se', d0, d0_se, lf.intercept_se_absent),
                          ('kd_se', kd, kd_se, kd_absent),
                          ('rh0_se', rh0, rh0_se, inherited_absent(('D0', d0_se))))

    # The Rh0 verdict, the same roll-up `analyze_gamma_q2` makes: the per-point
    # preconditions of the fits the line rests on, the technique's size range applied
    # to the extrapolated Rh0 unless every run whose D entered is VH, and the
    # missing-viscosity cause of a blank Rh0. Joined onto the kD note above -- one note
    # field, two flags (see the dataclass).
    _size_ok, size_note = (
        size_range_check(rh0, CUMULANT_MAX_RH_NM, CUMULANT_MIN_RH_NM, about=('rh0_nm',))
        if any(j for j, u in zip(judged, usable, strict=True) if u) else (True, None))
    pool_visc = _no_viscosity_note(('rh0_nm',)) if eta is None else None
    # The D0 cause belongs to Rh0 too: `rh0 = f(d0)` is withheld by the SAME `d0_ok`
    # predicate, so a verdict built without it reports True beside a NaN (invariant 4
    # clause 1 -- the reported value must be one the method can produce). It is the note
    # the kD cause already carries; `_result_flags` keeps it once on the join below.
    rh_reliable, rh_notes = _result_flags(
        _pooled_point_notes(point_notes, 'runs', 'rh0_nm', points=conc[usable],
                            unit='g/mL', decay_about=('kd_mL_per_g',)),
        size_note, pool_visc, d0_note)
    _joined_ok, preconditions = _result_flags(d0_note, cond_note, overflow_note, rh_notes)

    return ConcentrationExtrapolationResult(
        concentrations_g_per_mL=conc, d_values_m2_s=d_app,
        d0_m2_s=d0, rh0_nm=rh0, kd_mL_per_g=kd, slope=float(slope),
        r_squared=r2, temperature_K=temperature_K,
        n_concentrations=n_usable,   # concentrations FITTED, not supplied
        gamma_source=gamma_source,
        d0_se=d0_se, rh0_se=rh0_se, kd_se=kd_se,
        se_estimator=estimator, n_points=int(lf.n),
        cumulant_method=(cumulant_method if gamma_source == 'cumulant' else None),
        cumulant_fit_cutoff=(cumulant_fit_cutoff if gamma_source == 'cumulant'
                             else None),
        cumulant_weighting=weighting_echo, cumulant_weighting_fallbacks=fallbacks,
        cumulant_order=order_echo, **record,
        skip_initial_channels=skip_initial_channels,
        kd_reliable=kd_reliable, well_conditioned=lf.well_conditioned,
        cond=lf.cond,
        rh_reliable=rh_reliable, pooled_viscosity=pooled,
        notes=_all_notes(preconditions, notes,
                         _runs_differ_notes(pooled, ('rh0_nm',), rh0), absent),
    )
