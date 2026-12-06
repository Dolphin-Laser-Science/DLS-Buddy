"""
analysis/depolarization.py
==========================

Depolarized light scattering (DPLS) analysis from paired VV (polarized) and VH
(depolarized) measurements. The module holds three parts:

  * the STATIC side, from time-averaged intensities: the depolarization ratio, the
    Cabannes isotropic/anisotropic split and the optical-anisotropy parameter
    (`depolarization_ratio`, `analyze_depolarization` -> `DepolarizationResult`,
    `isotropic_rayleigh_ratio`);
  * the DYNAMIC side (depolarized DLS): translational and rotational diffusion D_t and
    D_r from the VV/VH correlogram decay rates, one point per run (`assemble_ddls_rate_points`
    -> `DDLSRatePoint`, `analyze_ddls` -> `DDLSResult`, `rotational_diffusion_from_rates`);
  * the shape models built on D_t and D_r, each the dimensions of an ASSUMED geometry
    (`sphere_dimensions_from_diffusion`, `rod_dimensions_from_diffusion`,
    `ellipsoid_dimensions_from_diffusion`).

What the static side computes
-----------------------------
Given the polarized (VV) and depolarized (VH) scattered intensities measured with
VERTICALLY polarized incident light -- the geometry of essentially every modern
instrument:

  rho_v   = I_VH / I_VV                     depolarization ratio (the primary obs.)
  rho_u   = 2 rho_v / (1 + rho_v)           natural-light equivalent (for the
                                            classical literature)
  delta^2 = 5 rho_v / (3 - 4 rho_v)         optical-anisotropy parameter (Chu 1991)
  f       = 1 - (4/3) rho_v                 Cabannes isotropic factor; R_iso =
                                            R_VV * f removes the anisotropy-inflated
                                            part of the Rayleigh ratio so Mw/Rg are
                                            not overestimated.

The three relations built on rho_v live in physics/constants.py (every equation with
physical meaning lives there); rho_v itself, the measured ratio, is formed here
(`depolarization_ratio`). This module is the analysis layer that consumes
intensities, applies validity flags and provenance, and returns a result object.

Convention (pinned here, used everywhere)
-----------------------------------------
Two-letter subscripts are (incident, analyzer): VV = vertical incident + vertical
analyzer; VH = vertical incident + horizontal analyzer. This matches Sivokhin &
Kazantsev (2021) and physics/constants.py's Rayleigh-geometry codes. NOTE: Chu
(1991) writes the depolarized ratio as R_HV with the OPPOSITE letter order
(scattered, incident) -- it is the same physical quantity as our I_VH. We use the
(incident, analyzer) order throughout.

Uncertainty of the static side (invariant 8)
--------------------------------------------
A single VV/VH intensity pair gives NO uncertainty on rho_v: a single measurement does
not carry a statistical SE. When replicate intensities are available (so an SE on
I_VV and I_VH can be formed), the SE on rho_v is propagated as a ratio of independent
quantities (uncertainty.ratio_se, delta method); `DepolarizationResult` carries only
that `rho_v_se`. No SE is invented from one shot. The dynamic side's and the shape
models' uncertainties are stated on `analyze_ddls` and on each shape model.

References
----------
  Chu 1991, Laser Light Scattering, 2nd ed., Sec. 8.4.1.A (Eqs. 8.4.7-8.4.10):
      vertically-polarized-incident depolarization correction; delta^2.
  Coumou, Mackor & Hijmans 1964 (natural-light Cabannes factor; via constants.py).
  Sivokhin & Kazantsev 2021 (toluene rho_v; rho_u <-> rho_v; via constants.py).

Design contract
---------------
Every function is PURE: it takes intensities, decay rates or correlograms (and
parameters) and returns a result object or a number. No plotting, no file I/O, no mutation of inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

from analysis import dls
from analysis import uncertainty as unc
from analysis.dls._common import (PooledViscosity, _measurement_q_m,
                                  _runs_differ_notes, _usable_input,
                                  d_from_gamma, fit_rate_line, pooled_stokes_einstein_inputs)
from analysis.dls.angular import _judged_without_viscosity, _weight_fell_back
from analysis.dls.cumulants import _resolve_weighting
from analysis.sls import angle_levels
from core.data_models import (POLARIZATION_STATES, DLSMeasurement, finite_positive,
                              require_rate_line)
from core.note_registry import DECAY_BEARING_CODES
from core.notes import (WHERE, WHERE_UNIT, Note, RefusedInputs, find_notes, inherited_absent,
                        no_pm_notes)
from physics import constants as phys
from physics.constants import (
    depolarization_ratio_unpolarized,
    cabannes_isotropic_factor,
    optical_anisotropy_squared,
    stokes_einstein_rh,
    RHO_V_DEPOLARIZATION_LIMIT,
)


# ===========================================================================
# Result object
# ===========================================================================

@dataclass
class DepolarizationResult:
    """Static depolarization analysis from one VV/VH intensity pair.

    All quantities assume VERTICALLY polarized incident light (the modern default).
    `physically_valid` is False when rho_v falls outside [0, 3/4); in that case the
    derived quantities are clamped/NaN and `notes` holds the `rho_v_out_of_range`
    precondition, rather than the analysis raising -- a slightly-out-of-range rho_v is
    usually instrumental (stray depolarized light from polarizer/analyzer leakage,
    reflections, or an over-subtracted dark count), which is a data-quality flag, not a
    crash.
    """
    # primary observable
    rho_v: float                       # I_VH / I_VV (vertical incident)
    rho_u: float                       # 2 rho_v / (1 + rho_v) (natural-light equiv.)
    # derived
    optical_anisotropy_sq: float       # delta^2 (Chu 1991); nan if rho_v >= 3/4
    cabannes_isotropic_factor: float   # f = 1 - (4/3) rho_v; R_iso = R_VV * f
    anisotropic_fraction: float        # 1 - f = (4/3) rho_v
    # inputs / provenance
    i_vv: float                        # VV intensity used (after dark-count subtraction)
    i_vh: float                        # VH intensity used (after dark-count subtraction)
    dark_count: float                  # dark count subtracted from each
    # quality
    physically_valid: bool             # 0 <= rho_v < 3/4
    notes: Tuple[Note, ...] = ()
    # uncertainty (None unless replicate SEs were supplied)
    rho_v_se: Optional[float] = None


# ===========================================================================
# Core analysis
# ===========================================================================

def depolarization_ratio(i_vv: float, i_vh: float, dark_count: float = 0.0) -> float:
    """Depolarization ratio rho_v = I_VH / I_VV for vertically polarized incident light.

    Parameters
    ----------
    i_vv : float
        Polarized (vertical analyzer) scattered intensity, vertical incident.
    i_vh : float
        Depolarized (horizontal analyzer) scattered intensity, vertical incident.
    dark_count : float, optional
        Detector dark count / baseline subtracted from BOTH intensities before the
        ratio (default 0). The depolarized channel is weak, so an un-subtracted
        dark count biases rho_v high; subtract it when known.

    Returns
    -------
    float
        rho_v = (I_VH - dark) / (I_VV - dark).

    Raises
    ------
    ValueError
        If the dark-subtracted I_VV is not strictly positive (the ratio would be
        undefined or negative).
    """
    vv = i_vv - dark_count
    vh = i_vh - dark_count
    # Finite as well as positive: an infinite I_VV passes a bare `> 0` and gives
    # rho_v = vh/inf = 0.0 -- which reads as a perfectly isotropic scatterer, and drives
    # the Cabannes factor to exactly 1 (no anisotropy correction) with no flag anywhere.
    if not (math.isfinite(vv) and vv > 0):
        raise ValueError(
            f"dark-subtracted I_VV must be a positive finite number, got {vv!r} "
            f"(I_VV={i_vv!r}, dark_count={dark_count!r})."
        )
    return vh / vv


def analyze_depolarization(
    i_vv: float,
    i_vh: float,
    *,
    dark_count: float = 0.0,
    i_vv_se: Optional[float] = None,
    i_vh_se: Optional[float] = None,
) -> DepolarizationResult:
    """Full static depolarization analysis from one VV/VH intensity pair.

    Computes rho_v and, from it, the natural-light ratio rho_u, the optical
    anisotropy delta^2, and the Cabannes isotropic factor f (R_iso = R_VV * f).
    Assumes vertically polarized incident light.

    Parameters
    ----------
    i_vv, i_vh : float
        Polarized (VV) and depolarized (VH) scattered intensities.
    dark_count : float, optional
        Dark count subtracted from both intensities (default 0).
    i_vv_se, i_vh_se : float, optional
        Standard errors on I_VV and I_VH (e.g. from replicate measurements). If
        BOTH are given, an SE on rho_v is propagated (ratio of independent
        quantities, uncertainty.ratio_se). If either is None, rho_v_se is None, its
        `no_pm` note naming the first of the two that has none -- a single shot
        carries no statistical uncertainty (CLAUDE.md invariant 8).

    Returns
    -------
    DepolarizationResult

    Notes
    -----
    rho_v outside [0, 3/4) does not raise: it sets physically_valid=False, notes it
    (`rho_v_out_of_range`, with rho_v), and leaves delta^2 = nan (and the Cabannes
    factor still computed from the linear form, which stays finite). rho_v <= 0 means
    no resolvable depolarization; rho_v >= 3/4 is unphysical for an anisotropic
    scatterer -- at the limit itself the isotropic Rayleigh contribution vanishes
    (Cabannes factor f = 0) and delta^2 is undefined, and above it it signals
    instrumental stray depolarized light.
    """
    rho_v = depolarization_ratio(i_vv, i_vh, dark_count=dark_count)
    vv = i_vv - dark_count
    vh = i_vh - dark_count

    # Validity against the physical range [0, 3/4) for vertical incident light. The
    # limit itself is excluded: at rho_v = 3/4 the Cabannes factor is exactly 0
    # (R_iso vanishes) and delta^2 is undefined, so the limit is not a value the
    # method can meaningfully produce -- it takes the same branch as rho_v > 3/4.
    physically_valid = (0.0 <= rho_v < RHO_V_DEPOLARIZATION_LIMIT)
    # One precondition for every way out of the range -- at or above the limit, negative,
    # or not a number -- each case readable off rho_v itself.
    notes: Tuple[Note, ...] = () if physically_valid else (
        Note('rho_v_out_of_range', ('rho_v',),
             {'rho_v': rho_v, 'lo': 0.0, 'hi': RHO_V_DEPOLARIZATION_LIMIT}),)

    # Natural-light equivalent and optical anisotropy. Guard the closed forms,
    # which are only defined on the physical range, so an out-of-range rho_v
    # degrades gracefully to a flag instead of a raised exception.
    if 0.0 <= rho_v <= RHO_V_DEPOLARIZATION_LIMIT:
        rho_u = depolarization_ratio_unpolarized(rho_v)
    else:
        rho_u = float('nan')

    if 0.0 <= rho_v < RHO_V_DEPOLARIZATION_LIMIT:
        delta_sq = optical_anisotropy_squared(rho_v)
    else:
        delta_sq = float('nan')

    # Cabannes factor uses the linear form 1 - (4/3) rho_v, finite for any rho_v;
    # clamp the call to the valid range so it does not raise, but report the raw
    # (possibly >1 or <0) factor for transparency when invalid.
    if 0.0 <= rho_v <= RHO_V_DEPOLARIZATION_LIMIT:
        f_iso = cabannes_isotropic_factor(rho_v)
    else:
        f_iso = 1.0 - (4.0 / 3.0) * rho_v  # raw linear value, outside guaranteed [0,1]
    anisotropic_fraction = 1.0 - f_iso

    # Uncertainty: only when both intensity SEs are supplied (replicates). The
    # dark count is treated as exact here; rho_v = vh/vv with independent vh, vv. Its ± is
    # formed from theirs, so it is absent for the first intensity that has none; with both,
    # `unc.ratio_se` gives none where the dark-subtracted I_VH is zero, its fractional form
    # (vh_se / vh) being undefined there, and the note names that as `no_pm_notes` names a
    # ratio at a zero term, 'not_finite'.
    rho_v_se = unc.ratio_se(vh, i_vh_se, vv, i_vv_se)
    notes += no_pm_notes(('rho_v_se', rho_v, rho_v_se,
                          inherited_absent(('I_VV', i_vv_se), ('I_VH', i_vh_se))))

    return DepolarizationResult(
        rho_v=rho_v,
        rho_u=rho_u,
        optical_anisotropy_sq=delta_sq,
        cabannes_isotropic_factor=f_iso,
        anisotropic_fraction=anisotropic_fraction,
        i_vv=vv,
        i_vh=vh,
        dark_count=dark_count,
        physically_valid=physically_valid,
        notes=notes,
        rho_v_se=rho_v_se,
    )


def isotropic_rayleigh_ratio(r_vv: float, rho_v: float) -> float:
    """Isotropic excess Rayleigh ratio from the measured VV ratio (Cabannes correction).

    R_iso = R_VV * (1 - (4/3) rho_v)    [vertically polarized incident light]

    This is the value the Zimm / Debye / Berry Mw-Rg-A2 analysis should use when the
    scatterer is optically anisotropic: it strips the depolarized contribution that
    otherwise inflates the apparent molecular weight (Mw_app = Mw (1 + (4/5) delta^2);
    Chu 1991 Eq. 8.4.8). For an isotropic scatterer rho_v = 0 and R_iso = R_VV.

    Parameters
    ----------
    r_vv : float
        Measured VV excess Rayleigh ratio (any units; the factor is dimensionless).
    rho_v : float
        Vertical-incident depolarization ratio, 0 <= rho_v <= 3/4.

    Returns
    -------
    float
        Isotropic excess Rayleigh ratio R_iso, same units as r_vv.

    Raises
    ------
    ValueError
        If rho_v is outside [0, 3/4] (cabannes_isotropic_factor enforces this).
    """
    return r_vv * cabannes_isotropic_factor(rho_v)


# ===========================================================================
# Dynamic DDLS -- rotational diffusion from the VV/VH correlogram decay rates
# ===========================================================================

# In the small-qL regime the depolarized FIELD (g1) function is one exponential at
# Gamma_VH = q^2 D_t + 6 D_r (Berne & Pecora 2000, Eq. 7.3.18, p. 122), so the VH rates
# against q^2 fall on a line of slope D_t and intercept 6 D_r. Sources, recovery strategy
# and uncertainty are on `analyze_ddls`. IMPORTANT: Gamma is the FIELD rate; a homodyne
# intensity correlogram decays at 2*Gamma.

# qL above which the single-exponential VH form starts to break (additional
# exponentials arise from intramolecular interference). Zero & Pecora 1982, p. 88: the
# single-exponential pair for qL <= 3, the additional amplitudes under 10% of the total
# up to about qL = 5; they cite Berne & Pecora 1976 for both the pair and the cause.
# Guarding at 3 rather than 5 is this program's conservative choice. A
# function-parameter default, not a system constant.
_DDLS_QL_SINGLE_EXP_LIMIT: float = 3.0

#: The polarization channels a rate point belongs to: the analyzer selects the vertical
#: (VV) or the horizontal (VH) component of the light scattered from vertically polarized
#: incident light (Berne & Pecora 2000, p. 115), the polarization states of
#: `core.data_models`.
DDLS_CHANNELS: Tuple[str, ...] = POLARIZATION_STATES

# Why a channel read at one angle level carries no ±, by whether that level holds one run of
# the channel (an average standing in for its sources is one correlogram) or several, whose
# spread is not used: the key of `core.notes.NO_PM_REASONS` its `no_pm` note takes.
_ONE_ANGLE_WHY = {True: 'one_correlogram', False: 'repeats_not_used'}

# The VV line's free-intercept values as `DDLSResult` names them, by the name
# `analysis.dls._common.RateLine` and its `free_line_not_fitted` record give them, D_t's
# own fields among them, so a record about the line names what it is about here.
_VV_LINE_FIELDS = {'intercept_s_inv': 'vv_intercept_s_inv', 'intercept_se': 'vv_intercept_se',
                   'r_squared': 'vv_r_squared', 'intercept_relative': 'vv_intercept_relative',
                   'd_m2_s': 'd_t_m2_s', 'd_se': 'd_t_se', 'rh_nm': 'rh_t_nm',
                   'rh_se': 'rh_t_se'}
# What a VH line that was not fitted leaves without a value: its own values, D_r, which is
# read off its intercept, and the rotational time 1/(6 D_r).
_VH_LINE_FIELDS: Tuple[str, ...] = ('vh_intercept_s_inv', 'vh_intercept_se', 'vh_r_squared',
                                    'vh_intercept_relative', 'vh_slope_m2_s', 'vh_slope_se',
                                    'd_r_rad2_s', 'd_r_se', 'rotational_time_s')
#: Each channel's line ± fields, read off the two rosters above, keyed by channel
#: (`DDLS_CHANNELS`): what a line whose points are not independent withholds
#: (`app.result_notes._withhold_regression_ses`), each line's points deciding its own ±.
DDLS_LINE_SE_FIELDS: Mapping[str, Tuple[str, ...]] = {
    'VV': tuple(name for name in _VV_LINE_FIELDS.values() if name.endswith('_se')),
    'VH': tuple(name for name in _VH_LINE_FIELDS if name.endswith('_se')),
}


@dataclass
class DDLSRatePoint:
    """One run's fitted FIELD decay rate on one polarization channel, at the run's own q.

    Built by `assemble_ddls_rate_points` from each VV and VH correlogram (each fitted with
    the cumulant engine to its field rate Gamma). `analyze_ddls` consumes these; it never
    touches a correlogram or a fitter, so it is trivially testable from hand-built points.
    """
    channel: str                   # 'VV' | 'VH' (`DDLS_CHANNELS`)
    angle_deg: float
    q_m_inv: float                 # the run's own scattering vector, m^-1
    # The run's field decay rate (g1), s^-1. NaN only on a VH point whose fit returned no
    # usable rate, or refused its inputs: the point is kept so D_r's verdict counts it.
    gamma_s_inv: float
    # The precondition notes the run's fit carried, () from a caller that fitted none. D_t's
    # and D_r's verdicts read them (`analyze_ddls`); they change no rate.
    preconditions: Tuple[Note, ...] = ()
    # A VV run's own D (its fit's Gamma/q^2): `analyze_ddls` judges the size range of a run
    # fitted without a viscosity on it, with the T and eta Rh_t reads. NaN where none.
    d_m2_s: float = float('nan')
    # What the run's fit RECORDED: the residual weighting that ran
    # (`CumulantResult.weighting`) and the sample time its weight was evaluated on
    # (`CumulantResult.sample_time_provenance`), '' where the fit refused its inputs or none
    # was fitted; and whether its default weight fell back to 'uniform' on its own
    # (`analysis.dls.angular._weight_fell_back`). Carried on the point, so the record stays
    # with its run through `analyze_ddls`' sort; no rate or verdict reads it.
    weighting: str = ''
    sample_time_provenance: str = ''
    weight_fell_back: bool = False


@dataclass
class DDLSResult:
    """Translational (D_t) and rotational (D_r) diffusion from a set of VV and VH runs.

    D_t is read off the VV runs, D_r off the VH runs (`analyze_ddls`). Each channel's
    points are its runs, angle-ascending, each at its own q. `single_exponential_valid` is
    None when no rod length was supplied (qL cannot be evaluated), True when every point of
    both channels has qL below the limit, False otherwise (the single-exponential VH model
    is then suspect, the `ql_above_limit` note says so).
    """
    # each channel's points (arrays, angle-ascending, one entry per run)
    vv_angles_deg: np.ndarray
    vv_q2_m2: np.ndarray
    gamma_vv_s_inv: np.ndarray
    vh_angles_deg: np.ndarray
    vh_q2_m2: np.ndarray
    gamma_vh_s_inv: np.ndarray         # NaN where a VH run gave no usable rate
    # (Gamma_VH - q^2 D_t)/6 of each VH run on the one-angle subtraction, aligned with the
    # VH points; empty on the VH line, which reads D_r off its intercept.
    d_r_per_run: np.ndarray
    vv_qL: Optional[np.ndarray]        # q*L of each VV point, or None if no rod length
    vh_qL: Optional[np.ndarray]        # the same for each VH point
    # combined
    d_t_m2_s: float                    # the VV line's slope (`line`), or one level's mean D
    d_t_se: Optional[float]
    d_r_rad2_s: float                  # the VH line's intercept / 6, or the subtraction's
    d_r_se: Optional[float]            # the intercept's ± / 6; None on the subtraction
    rh_t_nm: float                     # Stokes-Einstein radius from D_t
    # Rh_t ∝ D_t^-1: the fractional error carries over exactly (sigma_Rh/Rh = sigma_D/D),
    # so this is the already-validated reciprocal pass-through of d_t_se (power_law_se,
    # exponent -1) -- the SAME conversion the DLS-angular sibling GammaQ2Result.rh_se uses.
    # None whenever d_t_se is.
    rh_t_se: Optional[float]
    rotational_time_s: float           # 1 / (6 D_r), the VH relaxation time
    # bookkeeping
    n_angles: int                      # angle levels among the VV points
    method: str                        # 'multi-angle' (two or more VV levels) | 'single-angle'
    single_exponential_valid: Optional[bool]
    n_vh_angles: int = 0               # angle levels among the VH points with a rate
    # The qL limit `single_exponential_valid` was judged against (`analyze_ddls`'s
    # `qL_limit`), so every surface that states the check states the limit it applied.
    ql_limit: float = _DDLS_QL_SINGLE_EXP_LIMIT
    d_r_method: str = 'vh_line'        # 'vh_line' | 'subtraction'
    line: str = 'origin'               # the VV line's position (`RATE_LINES`)
    # The VV line's free-intercept values (`fit_rate_line`), in either position of `line`;
    # NaN and None at one VV level, where no line is fitted.
    vv_intercept_s_inv: float = float('nan')
    vv_intercept_se: Optional[float] = None
    vv_r_squared: float = float('nan')
    vv_intercept_relative: float = float('nan')
    # The VH line's own values: its slope and ± (which feed nothing) and its free-intercept
    # values; NaN and None on the subtraction.
    vh_slope_m2_s: float = float('nan')
    vh_slope_se: Optional[float] = None
    vh_intercept_s_inv: float = float('nan')
    vh_intercept_se: Optional[float] = None
    vh_r_squared: float = float('nan')
    vh_intercept_relative: float = float('nan')
    notes: Tuple[Note, ...] = ()
    # The D_r verdict as a FLAG, its causes as precondition notes in `notes`. Consumers
    # that ACT on the verdict (the export Comments cell, the GUI warning tier) read the
    # flag; only the human-facing surfaces read the notes, so a reword cannot disarm them
    # and no consumer re-derives the condition for itself (`analyze_ddls` lists the causes).
    d_r_reliable: bool = True
    # The D_t verdict: a decay-bearing precondition on a VV run's fit
    # (`core.note_registry.DECAY_BEARING_CODES`, the rule `analyze_gamma_q2` applies to its
    # angles), and a D_t the method cannot produce (not finite, or a line's slope at or
    # below zero). It does NOT judge how the VV rates sit on the line: the anisotropic VV
    # term (Berne & Pecora 2000, Eq. 7.3.17) moves the free line's intercept, which is
    # reported as a value. Rh_t, Stokes-Einstein on D_t, shares it.
    d_t_reliable: bool = True
    # Always True: D_t is extrapolated over angle at one concentration, so D_t, Rh_t, D_r
    # and tau_rot hold that concentration's interactions (invariant 7).
    # `core.notes.qualifiers` reads it.
    is_apparent: bool = True
    se_estimator: str = 'hc3'          # covariance estimator behind both lines' ±
    # What d_r_se IS: 'fit', a basis of `core.notes.STORED_BASES`, on the VH line (the
    # intercept's ± / 6, under `se_estimator`); 'none', no basis, on the subtraction, which
    # reports no ±.
    d_r_se_kind: str = 'fit'
    # The points each line took (`RateLine.n`), the count its ± rest on: the VV line's for
    # d_t_se, rh_t_se and vv_intercept_se, the VH line's for d_r_se, vh_slope_se and
    # vh_intercept_se (`core.notes.SE_COUNT_FIELDS`); 0 where the channel fits no line.
    n_vv_points: int = 0
    n_vh_points: int = 0
    # The (T, eta) THIS result was computed with. Carried rather than looked up again,
    # because the shape models (below) need the same pair: rh_t_nm here and the models'
    # radii are both kT / 6 pi eta D, so two independent lookups can disagree and report
    # a particle as non-spherical purely because they picked different viscosities.
    # Optional only so an older cached/hand-built result still constructs.
    temperature_K: Optional[float] = None
    viscosity_Pa_s: Optional[float] = None
    # The Stokes-Einstein inputs the pair above was read from when the caller passed them
    # as one (`analyze_ddls`' `stokes_einstein`), the runs without a viscosity among them;
    # None when the caller passed the pair.
    pooled_viscosity: Optional[PooledViscosity] = None
    # The cumulant inputs every run's fit was seeded with, echoed in the names and with the
    # meaning `analysis.dls.angular.GammaQ2Result` gives them, because each moves D_t and
    # D_r: the method, the cutoff, the weighting ASKED for (a request token, the arm's
    # default resolved when none was named) and the order; None on a result handed none.
    cumulant_method: Optional[str] = None
    cumulant_fit_cutoff: Optional[float] = None
    cumulant_weighting: Optional[str] = None
    # The angles in deg, ascending and each once, of every VV or VH run whose default
    # weight could not be formed and so fell back to 'uniform' on its own.
    cumulant_weighting_fallbacks: tuple = ()
    cumulant_order: Optional[int] = None
    # The leading lag channels every run's fit was handed to drop
    # (`GammaQ2Result.skip_initial_channels`), recorded and never computed with; None on a
    # result handed none.
    skip_initial_channels: Optional[int] = None
    # What each run's fit RECORDED, per channel and aligned with that channel's angle array
    # (`GammaQ2Result.point_weightings` and `point_sample_time_provenance`): the weighting
    # that ran and the sample time its weight was evaluated on, '' for a run whose fit
    # refused its inputs or a point that carries no record.
    vv_point_weightings: tuple = ()
    vv_point_sample_time_provenance: tuple = ()
    vh_point_weightings: tuple = ()
    vh_point_sample_time_provenance: tuple = ()


def rotational_diffusion_from_rates(gamma_vv_s_inv: float | np.ndarray,
                                    gamma_vh_s_inv: float | np.ndarray) -> float | np.ndarray:
    """Rotational diffusion coefficient D_r from a VH field rate and the VV rate at its q:
    the one-angle subtraction.

        D_r = (Gamma_VH - Gamma_VV) / 6

    Both inputs are FIELD (g1) decay rates in s^-1, as floats or as equal-length arrays
    (elementwise). With Gamma_VH = q^2 D_t + 6 D_r (Berne & Pecora 2000, Eq. 7.3.18, p. 122)
    and the polarized rate q^2 D_t at the same q, the difference over 6 is D_r: the
    practice printed for a single depolarized measurement, whose time constant "must be
    corrected for q^2 D, which can be found from polarized dynamic light scattering" (Zero
    & Pecora 1985, p. 70), D_R "then obtained by subtraction" (Russo's chapter in Brown
    1993, p. 527). `analyze_ddls` passes q^2 D_t at each VH run's own q as the VV rate when
    the VH runs sit at one angle. The result is in rad^2/s. A non-positive result is
    unphysical for an anisotropic scatterer; it is returned as-is (possibly <= 0) so the
    caller can flag it rather than having it silently clamped.
    """
    return (gamma_vh_s_inv - gamma_vv_s_inv) / 6.0


def _one_angle_absent(n_points: int) -> str:
    """Why the ± of a channel read at one angle level is absent, the key its `no_pm` note
    takes: one correlogram when that level holds one of the channel's points, else the
    spread of its repeats, not used."""
    return _ONE_ANGLE_WHY[n_points == 1]


def analyze_ddls(points: Sequence[DDLSRatePoint], *, line: str = 'origin',
                 temperature_K: Optional[float] = None,
                 viscosity_Pa_s: Optional[float] = None,
                 rod_length_nm: Optional[float] = None,
                 qL_limit: float = _DDLS_QL_SINGLE_EXP_LIMIT,
                 estimator: str = 'hc3',
                 stokes_einstein: Optional[PooledViscosity] = None,
                 cumulant_method: Optional[str] = None,
                 cumulant_fit_cutoff: Optional[float] = None,
                 cumulant_weighting: Optional[str] = None,
                 cumulant_order: Optional[int] = None,
                 skip_initial_channels: Optional[int] = None) -> DDLSResult:
    """D_t from the VV runs, D_r from the VH runs, with Rh_t and the rotational time.

    Parameters
    ----------
    points : sequence of DDLSRatePoint
        One per run, VV and VH (at least one of each). Each carries its own q and field
        decay rate.
    line : str
        The VV line's position, 'origin' or 'free' (`core.data_models.RATE_LINES`),
        recorded on the result as `line`.
    temperature_K, viscosity_Pa_s : float
        For the Stokes-Einstein radius Rh_t from D_t. Always user-supplied. Without a
        usable viscosity Rh_t is NaN and the result carries the `no_viscosity` note;
        without a usable temperature, the `no_temperature` note (both when both lack).
    stokes_einstein : PooledViscosity, optional
        The pair above as the runs behind `points` give it
        (`analysis.dls._common.pooled_stokes_einstein_inputs`; `DDLSRateAssembly`'s
        `pooled_viscosity` in the engine's own run order), in place of it: Rh_t reads its
        temperature and viscosity, each field its runs differ in is recorded
        (`pooled_runs_differ`), and the result carries it as `pooled_viscosity`. Refused
        together with either of the pair.
    rod_length_nm : float, optional
        Rod length L, used only to evaluate qL for the single-exponential guard.
        Omit if unknown (then single_exponential_valid is None).
    qL_limit : float
        qL above which the single-exponential VH form is flagged (default 3.0;
        Zero & Pecora 1982). A documented parameter, not a hidden threshold.
    estimator : str
        Covariance estimator behind both lines' ±, 'hc3' (default) or the opt-in classical
        'ols' (invariant 8 clause A); recorded on the result as `se_estimator`.
    cumulant_method, cumulant_fit_cutoff, cumulant_weighting, cumulant_order, skip_initial_channels : optional
        The cumulant inputs every run behind `points` was fitted with (`fit_cumulants`'
        `method`, `fit_cutoff`, `weighting`, `order` and `skip_initial_channels`), RECORDED
        on the result under these names and never computed with: the points already hold
        the rates. The weighting is recorded as the request token
        `analysis.dls.cumulants._resolve_weighting` gives it under `cumulant_method` (None
        is the arm's default), and None when no method is given; the order and the skipped
        channels as ints. Each is None on the result when not given.

    Returns
    -------
    DDLSResult

    Notes
    -----
    Angle levels are counted per channel (`analysis.sls.angle_levels`, the one angle
    count): the VV points' levels, and the levels of the VH points that carry a rate.

    D_t. With two or more VV levels, the slope of the VV rates against q^2
    (`analysis.dls._common.fit_rate_line` at `line`): "the slope of this plot gives the
    coefficient of self-diffusion" (Berne & Pecora 2000, Eq. 5.4.15, p. 60). The free
    line's intercept, its ±, R^2 and the intercept over the mean rate are reported in
    either position. For particles small against 1/q (form factor 1), the first cumulant of
    the VV function is q^2 D_t + f 6 D_r, f the share of the VV amplitude decaying at
    q^2 D_t + 6 D_r: derived here from the two terms of Berne & Pecora 2000, Eq. 7.3.17,
    p. 122, and the first cumulant as the mean rate; no source prints it, and nothing here
    reads the intercept as f. With one VV level, D_t is the mean of Gamma/q^2
    (`d_from_gamma`) over that level's runs.

    D_r. With two or more VH levels, the intercept of the free line through the VH rates,
    over 6: "Plotting the decay rate Gamma versus q^2, the rotational diffusion coefficient
    D_R can be determined from the intercept q -> 0, and the translational diffusion
    coefficient D_T from the slope" (Schärtl 2007, Eq. 5.18 and the sentence after it,
    p. 72; Russo et al. 2021, ch. 12, Eq. 12.32, p. 480, and the sentence after Eq. 12.34,
    p. 481). The line's slope and its ± are reported as its own values and feed nothing.
    With one VH level, D_r is the mean over that level's VH runs of
    (Gamma_VH - q^2 D_t)/6, each run at its own q (`rotational_diffusion_from_rates`, the
    one-angle subtraction, printed only as single-angle practice: Zero & Pecora 1985,
    p. 70; Russo's chapter in Brown 1993, p. 527). With no VH rate, D_r is NaN.

    Inputs not prescribed by the source: D_t kept on the VV line, where the printed
    example takes D_t from the VH line's slope (Schärtl 2007, pp. 72-74); each run a point
    at its own q, from its own wavelength and solvent index; the VV line's position
    (`fit_rate_line` states its own); and the one-level means, over the repeat runs at
    that level.

    Uncertainty (invariant 8): on a line, the ± are the standard errors `estimator` gives
    (the toolkit's fit, `fit_rate_line`), None where it returns none: D_t's is the slope's,
    and D_r's the intercept's over 6, a linear pass-through. Rh_t's is the reciprocal
    pass-through of D_t's (`unc.power_law_se`, exponent -1). A channel read at one angle
    level carries no ±: its value is a fit of one correlogram there, or a mean over repeat
    runs whose spread is not used. Each ± absent beside its value is named by one `no_pm`
    record, one per channel about that channel's ± alone: one correlogram or the repeats'
    unused spread at one level, the fit's own reason on a line, D_r's the VH intercept's,
    Rh_t's from D_t's. The two lines are fitted to different runs' rates (VV and VH), so
    D_t's and D_r's ± are independent.

    Reliability of D_t (invariant 4): `d_t_reliable` is False when a VV run's fit carries
    a precondition bearing on its decay rate (`core.note_registry.DECAY_BEARING_CODES`;
    `inputs_flagged_decay` counts them, the first one's own reason beside it), the rule
    `analyze_gamma_q2` applies to its angles; a VV run fitted without a viscosity, whose
    own fit could not judge the technique's size range, is judged on its D with the
    temperature and viscosity Rh_t reads (`DDLSRatePoint.d_m2_s`). It is False too when the
    VV line's slope is not finite or at or below zero (`d_not_finite`, `d_nonpositive`),
    and when a one-level D_t is not finite (`d_not_finite`).

    Reliability of D_r: `d_r_reliable` is False, each cause stated on its own, when no VH
    point has a rate (`vh_rate_missing`; a VH point with no rate beside others that have one
    fails nothing, as a dropped run on the VV channel and on every pooled line); when D_r is
    at or below zero (`dr_nonpositive`) or, with VH rates present, not finite
    (`dr_not_finite`); when a run behind D_r carries a decay-bearing precondition
    (`dr_inputs_flagged_decay`): the VH runs on the line, the VV and VH runs on the
    subtraction, which reads D_t; and, on the subtraction, when D_t fails its own
    precondition (`dr_reads_failed_d_t`). Flag-not-refuse: every value is reported as
    computed.

    What each run recorded is read off its point, never re-derived: each channel's
    weightings and sample times (`DDLSRatePoint.weighting`, `.sample_time_provenance`) in
    that channel's sorted order, and the angles of the runs whose weight fell back
    (`DDLSRatePoint.weight_fell_back`). No value or verdict reads them.
    """
    require_rate_line(line)
    # The weighting echo, resolved as the pooled lines resolve theirs (one rule for both).
    weighting_echo = (None if cumulant_method is None
                      else _resolve_weighting(cumulant_method, cumulant_weighting))
    if stokes_einstein is not None:
        if temperature_K is not None or viscosity_Pa_s is not None:
            raise ValueError(
                "stokes_einstein and temperature_K / viscosity_Pa_s were both given: they "
                "are two forms of the one Stokes-Einstein input; give one or the other.")
        temperature_K = stokes_einstein.temperature_K
        viscosity_Pa_s = stokes_einstein.viscosity_Pa_s
    if len(points) == 0:
        raise ValueError("analyze_ddls needs at least one DDLSRatePoint.")
    channels = {p.channel for p in points}
    if not channels <= set(DDLS_CHANNELS):
        raise ValueError(f"every point's channel must be one of {DDLS_CHANNELS}, got "
                         f"{sorted(channels - set(DDLS_CHANNELS))}.")
    if channels != set(DDLS_CHANNELS):
        raise ValueError("analyze_ddls needs at least one VV and one VH point: D_t is read "
                         "from the VV rates and D_r from the VH rates.")
    # T and eta are needed ONLY for the Stokes-Einstein radius Rh_t; D_t, D_r and the
    # rotational time do not use them. Every argument Stokes-Einstein will receive is gated
    # here (`_usable_input`), not only D: `stokes_einstein_rh` refuses a non-finite D, T or
    # eta, so an infinite one reaching it would raise.
    have_t, have_eta = _usable_input(temperature_K), _usable_input(viscosity_Pa_s)
    vv = sorted((p for p in points if p.channel == 'VV'), key=lambda p: p.angle_deg)
    vh = sorted((p for p in points if p.channel == 'VH'), key=lambda p: p.angle_deg)
    vv_angles = np.array([p.angle_deg for p in vv], dtype=float)
    vh_angles = np.array([p.angle_deg for p in vh], dtype=float)
    vv_q = np.array([p.q_m_inv for p in vv], dtype=float)
    vh_q = np.array([p.q_m_inv for p in vh], dtype=float)
    g_vv = np.array([p.gamma_s_inv for p in vv], dtype=float)
    g_vh = np.array([p.gamma_s_inv for p in vh], dtype=float)
    # q is computed from validated optics, never fitted, so it takes the full finite check.
    every_q = np.concatenate([vv_q, vh_q])
    if not np.all(np.isfinite(every_q) & (every_q > 0)):
        raise ValueError("every q_m_inv must be a positive finite number.")
    # A VV run with no usable rate is no point: the D_t line drops nothing, so a NaN there
    # would withhold D_t and Rh_t silently. A VH point's NaN is a run whose fit gave no
    # rate, kept so the export lists it and D_r's verdict can tell a VH channel with no rate
    # at all; +inf or a rate at or below zero is no rate at all and is refused on either
    # channel.
    if not np.all(np.isfinite(g_vv) & (g_vv > 0)):
        raise ValueError(
            "every Gamma_VV must be a positive finite number (the D_t line drops no "
            "points, so one bad VV run would withhold D_t and R_h,t silently).")
    if np.any((g_vh <= 0) | np.isinf(g_vh)):
        raise ValueError(
            "every Gamma_VH must be positive and finite; NaN from a failed VH fit is "
            "tolerated: that run enters no D_r and is counted.")
    vv_q2, vh_q2 = vv_q * vv_q, vh_q * vh_q
    has_rate = np.isfinite(g_vh)
    n_vv_levels = int(angle_levels(vv_angles).size)
    n_vh_levels = int(angle_levels(vh_angles[has_rate]).size)
    nan = float('nan')
    notes: List[Note] = []

    # --- D_t from the VV runs ---
    d_t_about = ('d_t_m2_s', 'rh_t_nm')
    vv_int, vv_int_se, vv_r2, vv_rel = nan, None, nan, nan
    vv_int_absent = ''             # why vv_int_se is None, the key its `no_pm` note takes
    n_vv_points = n_vh_points = 0  # the points each line took, 0 where it fits none
    if n_vv_levels >= 2:
        vv_line = fit_rate_line(vv_q2, g_vv, line, estimator)
        d_t, d_t_se, n_vv_points = vv_line.d_m2_s, vv_line.d_se, vv_line.n
        vv_int, vv_int_se = vv_line.intercept_s_inv, vv_line.intercept_se
        d_t_absent, vv_int_absent = vv_line.d_se_absent, vv_line.intercept_se_absent
        vv_r2, vv_rel = vv_line.r_squared, vv_line.intercept_relative
        d_t_failed = [replace(n, about=d_t_about) for n in vv_line.preconditions]
        notes.extend(d_t_failed)
        notes.extend(replace(n, about=tuple(_VV_LINE_FIELDS[a] for a in n.about))
                     for n in vv_line.records)
        method = 'multi-angle'
    else:
        d_t = float(np.mean([d_from_gamma(float(g), float(q)) for g, q in zip(
            g_vv, vv_q, strict=True)]))
        d_t_se = None
        d_t_absent = _one_angle_absent(len(vv))
        d_t_failed = ([] if math.isfinite(d_t) else [Note('d_not_finite', d_t_about)])
        notes.extend(d_t_failed)
        method = 'single-angle'
    # D_t's decay verdict, the pooled lines' rule (one treatment): how many VV runs carry a
    # decay-bearing precondition, then the first one's own reason where it was found. A VV
    # run fitted without a viscosity has its size range judged with the T and eta Rh_t
    # reads (`_judged_without_viscosity`); a point carrying no D, one built by hand, has
    # none to judge.
    vv_inputs = [(float(p.angle_deg), _judged_without_viscosity(
        p.preconditions, p.d_m2_s, temperature_K, viscosity_Pa_s)) for p in vv]
    decay_flagged = [(a, kept) for a, pre in vv_inputs
                     for kept in (tuple(n for n in pre if n.code in DECAY_BEARING_CODES),)
                     if kept]
    d_t_reliable = not decay_flagged and not d_t_failed
    if decay_flagged:
        notes.append(Note('inputs_flagged_decay', d_t_about, {
            'k': len(decay_flagged), 'n': len(vv_inputs), 'inputs': 'replicates',
            WHERE: tuple(dict.fromkeys(a for a, _pre in decay_flagged)), WHERE_UNIT: 'deg'}))
        first_at, first = decay_flagged[0]
        notes.extend(replace(n, about=d_t_about,
                             values={**n.values, WHERE: (first_at,), WHERE_UNIT: 'deg'})
                     for n in first)

    # --- D_r from the VH runs ---
    # The rotational time is 1/(6 D_r), a transform of D_r, so every note on D_r is on it.
    d_r_about = ('d_r_rad2_s', 'rotational_time_s')
    vh_slope, vh_slope_se, vh_int, vh_int_se, vh_r2, vh_rel = nan, None, nan, None, nan, nan
    d_r_se: Optional[float] = None
    vh_slope_absent = vh_int_absent = d_r_absent = ''
    if n_vh_levels >= 2:
        vh_line = fit_rate_line(vh_q2[has_rate], g_vh[has_rate], 'free', estimator)
        vh_slope, vh_slope_se, n_vh_points = vh_line.d_m2_s, vh_line.d_se, vh_line.n
        vh_int, vh_int_se = vh_line.intercept_s_inv, vh_line.intercept_se
        vh_slope_absent, vh_int_absent = vh_line.d_se_absent, vh_line.intercept_se_absent
        vh_r2, vh_rel = vh_line.r_squared, vh_line.intercept_relative
        # The VH line's slope preconditions are about its slope, not D_r: not carried. Its
        # record (a line not fitted) is about every value read off it, D_r's among them.
        notes.extend(replace(n, about=_VH_LINE_FIELDS) for n in vh_line.records)
        d_r = vh_int / 6.0
        # D_r's ± is the intercept's over 6, a linear pass-through, absent for its reason.
        d_r_se = None if vh_int_se is None else unc.se_or_none(vh_int_se / 6.0)
        d_r_absent = vh_int_absent
        d_r_per_run = np.array([], dtype=float)
        d_r_method, d_r_se_kind = 'vh_line', 'fit'
    else:
        d_r_per_run = np.asarray(rotational_diffusion_from_rates(vh_q2 * d_t, g_vh),
                                 dtype=float)
        d_r = float(np.mean(d_r_per_run[has_rate])) if has_rate.any() else nan
        d_r_method, d_r_se_kind = 'subtraction', 'none'
        if n_vh_levels == 1:
            d_r_absent = _one_angle_absent(int(has_rate.sum()))
    # Independent preconditions on D_r, each stated on its own. A VH run with no usable rate
    # leaves the line and fails nothing while another VH run has one, as a dropped run does
    # on the VV channel and on every pooled line (the caller records which run left): D_r
    # rests on the runs that gave a rate, and their own preconditions are read below. With
    # no VH rate at all there is no D_r, and `vh_rate_missing` says why. The value itself
    # must be finite and above zero.
    n_missing = int(np.count_nonzero(~has_rate))
    if not has_rate.any():
        notes.append(Note('vh_rate_missing', d_r_about, {'n_missing': n_missing, 'n': len(vh)}))
    if math.isfinite(d_r):
        if not d_r > 0:
            notes.append(Note('dr_nonpositive', d_r_about, {'d_r': d_r, 'limit': 0.0}))
    elif has_rate.any():
        notes.append(Note('dr_not_finite', d_r_about))
    d_r_valid = bool(has_rate.any()) and math.isfinite(d_r) and d_r > 0
    # On the subtraction D_r is formed from D_t, so D_t's own failed preconditions fail D_r
    # too (each failed precondition stated, CLAUDE.md invariant 4); on the VH line D_r does
    # not read D_t.
    d_t_behind = bool(d_t_failed) and d_r_method == 'subtraction'
    if d_t_behind:
        notes.append(Note('dr_reads_failed_d_t', d_r_about))
    # D_r's inputs, D_t's rule over the runs it is read from (one treatment): the VH runs
    # with a rate on the line; on the subtraction, which reads D_t, the VV runs as well.
    vh_inputs = [(float(p.angle_deg), tuple(p.preconditions))
                 for p, ok in zip(vh, has_rate, strict=True) if ok]
    rate_inputs = vh_inputs if d_r_method == 'vh_line' else vv_inputs + vh_inputs
    rate_flagged = [(a, kept) for a, pre in rate_inputs
                    for kept in (tuple(n for n in pre if n.code in DECAY_BEARING_CODES),)
                    if kept]
    d_r_reliable = d_r_valid and not rate_flagged and not d_t_behind
    if rate_flagged:
        notes.append(Note('dr_inputs_flagged_decay', d_r_about, {
            'k': len(rate_flagged), 'n': len(rate_inputs),
            WHERE: tuple(dict.fromkeys(a for a, _pre in rate_flagged)), WHERE_UNIT: 'deg'}))
        first_at, first = rate_flagged[0]
        notes.extend(replace(n, about=d_r_about,
                             values={**n.values, WHERE: (first_at,), WHERE_UNIT: 'deg'})
                     for n in first)

    # Stokes-Einstein radius from D_t (translational), and the VH relaxation time.
    # isfinite as well as > 0: +inf passes a bare `> 0`, and the physics function refuses a
    # non-finite D, so without this gate the refusal would escape as a ValueError.
    rh_t_nm = (stokes_einstein_rh(d_t, temperature_K, viscosity_Pa_s) * 1e9
               if (have_t and have_eta and math.isfinite(d_t) and d_t > 0) else nan)
    # Rh_t is blank for each Stokes-Einstein input it lacks, each named on its own as the
    # mode family names them: D_t and D_r need neither a temperature nor a viscosity.
    if not have_eta:
        notes.append(Note('no_viscosity', ('rh_t_nm', 'rh_t_se')))
    if not have_t:
        notes.append(Note('no_temperature', ('rh_t_nm', 'rh_t_se')))
    notes.extend(_runs_differ_notes(stokes_einstein, ('rh_t_nm',), rh_t_nm))
    rh_t_se = (unc.power_law_se(rh_t_nm, d_t, d_t_se, -1)
               if math.isfinite(rh_t_nm) else None)
    # Why each ± is absent beside its value, one note per channel on that channel's ± alone:
    # at one VV level Rh_t's for D_t's reason, on the VV line Rh_t's from D_t's.
    rh_t_absent = (d_t_absent if method == 'single-angle'
                   else inherited_absent(('D_t', d_t_se)))
    notes.extend(no_pm_notes(('d_t_se', d_t, d_t_se, d_t_absent),
                              ('rh_t_se', rh_t_nm, rh_t_se, rh_t_absent),
                              ('vv_intercept_se', vv_int, vv_int_se, vv_int_absent)))
    notes.extend(no_pm_notes(('vh_slope_se', vh_slope, vh_slope_se, vh_slope_absent),
                              ('vh_intercept_se', vh_int, vh_int_se, vh_int_absent),
                              ('d_r_se', d_r, d_r_se, d_r_absent)))
    # The rotational time 1/(6 D_r), signed as D_r is: at D_r <= 0 it is the number the
    # formula gives, flagged by D_r's own notes (`d_r_about`); NaN where it gives none (a
    # D_r that is zero or not finite, or a reciprocal that overflows).
    rotational_time_s = 1.0 / unc.power_or_nan(6.0 * d_r, 1)

    # qL single-exponential guard (only if a rod length is known), over both channels.
    vv_qL = vh_qL = None
    single_exp_valid: Optional[bool] = None
    if rod_length_nm is not None and rod_length_nm > 0:
        length_m = rod_length_nm * 1e-9
        vv_qL, vh_qL = vv_q * length_m, vh_q * length_m     # q[m^-1] * L[m]
        every_ql = np.concatenate([vv_qL, vh_qL])
        single_exp_valid = bool(np.all(every_ql < qL_limit))
        if not single_exp_valid:
            notes.append(Note('ql_above_limit', d_r_about,
                              {'ql': float(np.max(every_ql)), 'limit': float(qL_limit)}))

    return DDLSResult(
        vv_angles_deg=vv_angles, vv_q2_m2=vv_q2, gamma_vv_s_inv=g_vv,
        vh_angles_deg=vh_angles, vh_q2_m2=vh_q2, gamma_vh_s_inv=g_vh,
        d_r_per_run=d_r_per_run, vv_qL=vv_qL, vh_qL=vh_qL, ql_limit=float(qL_limit),
        d_t_m2_s=d_t, d_t_se=d_t_se, d_r_rad2_s=d_r, d_r_se=d_r_se,
        rh_t_nm=rh_t_nm, rh_t_se=rh_t_se, rotational_time_s=rotational_time_s,
        n_angles=n_vv_levels, method=method, single_exponential_valid=single_exp_valid,
        n_vh_angles=n_vh_levels, d_r_method=d_r_method, line=line,
        vv_intercept_s_inv=vv_int, vv_intercept_se=vv_int_se, vv_r_squared=vv_r2,
        vv_intercept_relative=vv_rel,
        vh_slope_m2_s=vh_slope, vh_slope_se=vh_slope_se, vh_intercept_s_inv=vh_int,
        vh_intercept_se=vh_int_se, vh_r_squared=vh_r2, vh_intercept_relative=vh_rel,
        notes=tuple(notes), d_r_reliable=d_r_reliable, d_t_reliable=d_t_reliable,
        se_estimator=estimator, d_r_se_kind=d_r_se_kind,
        n_vv_points=n_vv_points, n_vh_points=n_vh_points,
        temperature_K=temperature_K, viscosity_Pa_s=viscosity_Pa_s,
        pooled_viscosity=stokes_einstein,
        cumulant_method=cumulant_method, cumulant_fit_cutoff=cumulant_fit_cutoff,
        cumulant_weighting=weighting_echo,
        cumulant_weighting_fallbacks=tuple(sorted({float(p.angle_deg) for p in vv + vh
                                                   if p.weight_fell_back})),
        cumulant_order=None if cumulant_order is None else int(cumulant_order),
        skip_initial_channels=(None if skip_initial_channels is None
                               else int(skip_initial_channels)),
        vv_point_weightings=tuple(p.weighting for p in vv),
        vv_point_sample_time_provenance=tuple(p.sample_time_provenance for p in vv),
        vh_point_weightings=tuple(p.weighting for p in vh),
        vh_point_sample_time_provenance=tuple(p.sample_time_provenance for p in vh))


@dataclass(frozen=True)
class DDLSRateAssembly:
    """The `DDLSRatePoint`s of each paired angle's VV and VH runs, one per run, with what
    entered and what did not.

    The six per-angle fields hold one entry per paired angle, in the order the caller
    gave, a left-out angle included; `points` holds the runs of the angles that kept a VV
    rate, and `entered_runs` only the runs among them whose rate entered.
    `pooled_viscosity` is the Stokes-Einstein inputs those runs give in that order
    (`pooled_stokes_einstein_inputs`), and `temperature_K` and `viscosity_Pa_s` are read
    from it, None when no angle kept a rate.
    """
    points: Tuple[DDLSRatePoint, ...]
    # The (run, fit) pairs whose rate entered, in the caller's run order.
    vv_entered: Tuple[Tuple[Tuple[DLSMeasurement, dls.CumulantResult], ...], ...]
    vh_entered: Tuple[Tuple[Tuple[DLSMeasurement, dls.CumulantResult], ...], ...]
    # The runs whose fit refused its inputs, each with the refusal's own notes
    # (`core.notes.RefusedInputs.notes`; () for a refusal that names no cause).
    vv_refused: Tuple[Tuple[Tuple[DLSMeasurement, Tuple[Note, ...]], ...], ...]
    vh_refused: Tuple[Tuple[Tuple[DLSMeasurement, Tuple[Note, ...]], ...], ...]
    # The runs whose fit returned but whose rate did not enter: not a success, or a rate
    # that is non-finite or at or below zero.
    vv_unusable: Tuple[Tuple[DLSMeasurement, ...], ...]
    vh_unusable: Tuple[Tuple[DLSMeasurement, ...], ...]
    angles_left_out: Tuple[float, ...]       # the paired angles with no VV rate
    temperature_K: Optional[float]
    viscosity_Pa_s: Optional[float]
    entered_runs: Tuple[DLSMeasurement, ...]
    pooled_viscosity: PooledViscosity


def assemble_ddls_rate_points(
        vv_runs: Mapping[float, Sequence[Tuple[DLSMeasurement, Mapping[str, Any]]]],
        vh_runs: Mapping[float, Sequence[Tuple[DLSMeasurement, Mapping[str, Any]]]],
        paired_angles: Sequence[float], *, tolerate_refusals: bool) -> DDLSRateAssembly:
    """The `DDLSRatePoint`s `analyze_ddls` takes, one per run, from each paired angle's VV
    and VH correlograms.

    `vv_runs` and `vh_runs` map each angle of `paired_angles` to its runs, each a
    (measurement, `fit_cumulants` keyword arguments) pair. Every run is fitted once, VV
    then VH at each angle in the order given. A run's point sits at its own q, from its
    own angle, wavelength and solvent index (`_measurement_q_m`), and carries its fit's
    precondition notes and its record: the weighting its fit ran under, the sample time it
    read and whether its default weight fell back, judged against the run's own `weighting`
    keyword (`analysis.dls.angular._weight_fell_back`), '' and False for a run whose fit
    refused. A VV run whose fit succeeded with a finite rate above zero is a
    point; any other VV run is none. A VH run is a point either way: its rate when one
    entered, NaN when its fit returned no usable rate or refused its inputs, so the result
    lists it and D_r's verdict can tell when no VH run gave a rate. The caller settles
    identity across the whole set.

    A fit that refuses its inputs (a `ValueError`) is recorded with its notes when
    `tolerate_refusals` is True; when False it propagates unchanged. An angle where no VV
    run gives a rate is left out with its VH runs and listed in `angles_left_out`. T and
    eta are read from the first entered run carrying a viscosity, in this function's own
    order: the paired angles in the order `paired_angles` lists them, then each angle's VV
    and VH runs as the maps list them (`DDLSRateAssembly.pooled_viscosity`). That order is
    the engine-only default: a caller holding the runs' own order computes the inputs over
    `entered_runs` in it (`pooled_stokes_einstein_inputs`) and hands them to
    `analyze_ddls` as `stokes_einstein`.
    """
    points: List[DDLSRatePoint] = []
    entered_by_channel: Tuple[list, list] = ([], [])
    refused_by_channel: Tuple[list, list] = ([], [])
    unusable_by_channel: Tuple[list, list] = ([], [])
    entered_runs: List[DLSMeasurement] = []
    angles_left_out: List[float] = []
    fell_back: dict = {}               # each returned fit's fallback verdict, by its id

    def recorded(f) -> dict:
        """A run's own record on its point: what its fit ran under; none for a refusal."""
        if f is None:
            return {}
        return dict(weighting=f.weighting, sample_time_provenance=f.sample_time_provenance,
                    weight_fell_back=fell_back[id(f)])

    for a in paired_angles:
        outcomes = []                  # per channel: (run, fit or None, refusal notes)
        for ch, runs in enumerate((vv_runs[a], vh_runs[a])):
            done = []
            for m, kw in runs:
                try:
                    fit = dls.fit_cumulants(m, **kw)
                except ValueError as exc:
                    if not tolerate_refusals:
                        raise
                    done.append((m, None, tuple(exc.notes) if isinstance(exc, RefusedInputs)
                                 else ()))
                    continue
                fell_back[id(fit)] = _weight_fell_back(kw.get('weighting'), fit.weighting)
                done.append((m, fit, ()))
            # A rate that is not finite and above zero is no decay rate to read a D_t or a
            # D_r from, so the run enters neither line; it is listed as unusable below.
            entered = [(m, f) for m, f, _r in done if f is not None and f.success
                       and finite_positive(f.gamma_s_inv)]
            kept = {id(f) for _m, f in entered}
            entered_by_channel[ch].append(tuple(entered))
            refused_by_channel[ch].append(tuple((m, r) for m, f, r in done if f is None))
            unusable_by_channel[ch].append(tuple(m for m, f, _r in done
                                                 if f is not None and id(f) not in kept))
            outcomes.append((done, kept))
        (vv_done, vv_kept), (vh_done, vh_kept) = outcomes
        if not vv_kept:
            # The D_t line drops no point, so an angle where no VV run gives a rate is left
            # out with its VH runs, for the caller to name, rather than failing the whole set.
            angles_left_out.append(float(a))
            continue
        entered_runs.extend(m for m, _f in entered_by_channel[0][-1] + entered_by_channel[1][-1])
        for m, f, _r in vv_done:
            if f is not None and id(f) in vv_kept:
                points.append(DDLSRatePoint(
                    'VV', float(m.angle_deg), _measurement_q_m(m), float(f.gamma_s_inv),
                    find_notes(f, kind='precondition'), float(f.d_m2_s), **recorded(f)))
        for m, f, _r in vh_done:
            rate = float(f.gamma_s_inv) if f is not None and id(f) in vh_kept else float('nan')
            points.append(DDLSRatePoint(
                'VH', float(m.angle_deg), _measurement_q_m(m), rate,
                find_notes(f, kind='precondition') if f is not None else (), **recorded(f)))

    # Temperature and viscosity come from the runs whose rate entered, not from whichever
    # correlogram was listed first: a left-out angle's runs and a refused or unfitted run
    # never enter, so their eta has no business setting the Stokes-Einstein scale for D_t /
    # D_r. (Viscosity is deliberately outside the identity check -- see
    # check_replicate_identity -- so it can genuinely differ.)
    pooled = pooled_stokes_einstein_inputs(entered_runs)
    return DDLSRateAssembly(
        points=tuple(points),
        vv_entered=tuple(entered_by_channel[0]), vh_entered=tuple(entered_by_channel[1]),
        vv_refused=tuple(refused_by_channel[0]), vh_refused=tuple(refused_by_channel[1]),
        vv_unusable=tuple(unusable_by_channel[0]), vh_unusable=tuple(unusable_by_channel[1]),
        angles_left_out=tuple(angles_left_out), temperature_K=pooled.temperature_K,
        viscosity_Pa_s=pooled.viscosity_Pa_s, entered_runs=tuple(entered_runs),
        pooled_viscosity=pooled)


# ===========================================================================
# Shape models -- particle dimensions from D_t and D_r
# ===========================================================================
#
# The model-DEPENDENT inverse: D_t and D_r are shape-free observables, but turning them into
# dimensions assumes a geometry. Outputs are dimensions of an ASSUMED shape, NOT measurements
# -- each result object carries that caveat and a validity flag so the GUI never presents an
# L as if it were observed. Read together the models diagnose the shape.


@dataclass
class SphereShapeResult:
    """Sphere-model dimensions from D_t and D_r (model-dependent)."""
    radius_rot_nm: float            # R from D_r (Stokes-Einstein-Debye)
    radius_rot_se: Optional[float]
    radius_trans_nm: float          # R from D_t (= Stokes/hydrodynamic radius Rh)
    radius_trans_se: Optional[float]  # inherited from d_t_se (R_trans ∝ D_t^-1)
    sphericity_ratio: float         # radius_rot / radius_trans (1 for a true sphere)
    is_consistent: bool             # |ratio - 1| within tolerance -> sphere plausible
    interpretation: str = ''        # the reading of is_consistent (guidance, not a note)
    # The shape-model family's notes field. The sphere fit has no precondition of its
    # own to fail -- its verdict is `is_consistent` and its reading `interpretation` --
    # so none is minted here; its notes are the `no_pm` records of an absent ±.
    notes: Tuple[Note, ...] = ()
    # The covariance estimator behind the DDLS ± passed through here, `d_t_se`'s and, on
    # the VH line, `d_r_se`'s: HC3 or the classical-OLS opt-in at the user's choice. The
    # tag travels with the ± onto every surface that prints it (invariant 8 clause A).
    se_estimator: str = 'hc3'
    # What radius_rot_se IS: D_r's ± carried through R ∝ D_r^(-1/3), of D_r's own kind
    # (`DDLSResult.d_r_se_kind`), which `core.notes.qualifiers` reads.
    radius_rot_se_kind: str = 'fit'
    # The points of the DDLS lines the two ± come from (`DDLSResult.n_vv_points`,
    # `n_vh_points`): the VV line's for radius_trans_se, the VH line's for radius_rot_se.
    n_vv_points: int = 0
    n_vh_points: int = 0


@dataclass
class RodShapeResult:
    """Rigid-cylinder dimensions from D_t and D_r (model-dependent; Tirado 1984)."""
    length_nm: float
    length_se: Optional[float]
    diameter_nm: float
    diameter_se: Optional[float]
    aspect_ratio_p: float           # L/d
    aspect_ratio_se: Optional[float]
    in_valid_range: bool            # 2 < p < 30 (Tirado fitted range)
    converged: bool                 # a rod reproduces both D_t and D_r
    notes: Tuple[Note, ...] = ()
    # The covariance estimator behind the DDLS `d_t_se` the Monte Carlo draws from
    # (invariant 8 clause A: the ± travels with the estimator that produced it).
    se_estimator: str = 'hc3'
    # The Monte-Carlo census behind the three ± -- how many (D_t, D_r) draws were
    # taken, how many a rigid rod actually reproduced, and the seed. The ± is the SD
    # over the draws that solved, so the count is part of what the ± means: a draw
    # fails only when the pair lies outside the rod model (a negative rate, or a D_r
    # faster than any rod with that D_t admits). Zero draws when no SEs were given.
    mc_n_draws: int = 0
    mc_n_used: int = 0
    mc_seed: Optional[int] = None


@dataclass
class EllipsoidShapeResult:
    """Ellipsoid-of-revolution dimensions from D_t and D_r (model-dependent).

    Perrin friction: translation Tanford 1961 (Eqs. 19-14/19-15), rotation Perrin
    1934 as Koenig 1975 restates it (Eq. 9). One solution per fitting branch -- a
    given (D_t, D_r) admits up to THREE ellipsoids (1 prolate + 2 oblate; the
    oblate D_perp is non-monotonic), so ellipsoid_dimensions_from_diffusion
    returns a LIST of these and `degenerate` is set when more than one fits;
    `n_solutions` is how many do, which `core.notes.qualifiers` reads beside
    `degenerate` and `is_prolate` to name the degeneracy.
    """
    semi_axis_polar_nm: float           # a (polar / symmetry-axis semi-axis)
    semi_axis_polar_se: Optional[float]
    equatorial_radius_nm: float         # b (equatorial radius)
    equatorial_radius_se: Optional[float]
    axial_ratio_p: float                # p = a/b (>1 prolate, <1 oblate)
    axial_ratio_se: Optional[float]
    is_prolate: bool
    in_valid_range: bool                # 0.1 <= p <= 10 (the range Koenig graphs, Fig. 1)
    converged: bool                     # an ellipsoid reproduces both D_t and D_r
    degenerate: bool                    # >1 ellipsoid fits this (D_t, D_r)
    n_solutions: int = 0                # ellipsoids reproducing this (D_t, D_r), 0 to 3
    notes: Tuple[Note, ...] = ()
    # As on RodShapeResult: the estimator behind the DDLS `d_t_se` the draws come from,
    # and the Monte-Carlo census PER SOLUTION (a draw counts for this branch only when
    # its re-solve has a root nearest this branch's p -- see the matching rule in
    # `ellipsoid_dimensions_from_diffusion`).
    se_estimator: str = 'hc3'
    mc_n_draws: int = 0
    mc_n_used: int = 0
    mc_seed: Optional[int] = None


def sphere_dimensions_from_diffusion(
        d_t_m2_s: float, d_r_rad2_s: float, *,
        temperature_K: float, viscosity_Pa_s: float,
        d_t_se: Optional[float] = None,
        d_r_se: Optional[float] = None,
        sphericity_tol: float = 0.15,
        se_estimator: str = 'hc3',
        d_r_se_kind: str = 'fit',
        n_vv_points: int = 0,
        n_vh_points: int = 0) -> SphereShapeResult:
    """Sphere-model radii from D_t and D_r, with a sphericity consistency check.

    R_rot comes from D_r (Stokes-Einstein-Debye, R = (kT/8 pi eta D_r)^1/3); R_trans
    is the ordinary Stokes radius from D_t (= Rh). For a true sphere they are equal,
    so `sphericity_ratio` = R_rot/R_trans should be ~1; a ratio outside
    1 +/- `sphericity_tol` flags that the particle is not spherical (e.g. a rod,
    where R_rot > R_trans). One unknown, and appropriate for near-spherical anisotropic
    particles (Balog et al. 2015). R_rot's SE propagates from D_r by the delta method
    (R ∝ D_r^(-1/3) -> SE(R)/R = (1/3) SE(D_r)/D_r); R_trans's SE propagates from D_t as
    the reciprocal Stokes radius (R_trans ∝ D_t^-1 -> SE(R)/R = SE(D_t)/D_t), the same
    already-validated pass-through as the DLS-angular Rh_se / DDLS rh_t_se (invariant 8).
    `se_estimator` names the covariance estimator behind `d_t_se` and a regression
    `d_r_se` (the DDLS result's own tag) and is recorded on the result so neither ± travels
    unlabelled; `d_r_se_kind` is D_r's ± kind (`DDLSResult.d_r_se_kind`), recorded as
    `radius_rot_se_kind`; `n_vv_points` and `n_vh_points` are the points of the VV and VH
    lines `d_t_se` and `d_r_se` come from (`DDLSResult`'s), recorded as given.
    """
    r_rot_nm = phys.sphere_radius_from_rotational_diffusion(
        d_r_rad2_s, temperature_K, viscosity_Pa_s) * 1e9
    r_trans_nm = stokes_einstein_rh(d_t_m2_s, temperature_K, viscosity_Pa_s) * 1e9
    # isfinite: an infinite R_trans gives sphericity_ratio = 0.0, and the
    # 'outside 1 +/- tol -> not spherical' verdict is then issued on that 0.0.
    ratio = (r_rot_nm / r_trans_nm
             if (math.isfinite(r_trans_nm) and r_trans_nm > 0) else float('nan'))
    # Both ± legs gate on the finiteness of the VALUE they qualify, not on their input
    # rate: gating on the rate admits +inf, and an infinite D_r would give
    # radius_rot = 0.00 nm ± 0.00 -- a ± of zero on a size of zero, from a rate that is not
    # a number. Both go through the SAME shared helper with the same gate, so they are
    # identical bar the exponent (R_rot ∝ D_r^(-1/3), R_trans ∝ D_t^-1), and `power_law_se`
    # carries the x == 0 and non-finite-SE handling a hand-rolled form would not
    # (invariant 8: a ± comes from the shared toolkit).
    r_rot_se = unc.se_or_none(unc.power_law_se(r_rot_nm, d_r_rad2_s, d_r_se, -1.0 / 3.0)
                              if math.isfinite(r_rot_nm) else None)
    r_trans_se = unc.se_or_none(unc.power_law_se(r_trans_nm, d_t_m2_s, d_t_se, -1)
                                if math.isfinite(r_trans_nm) else None)
    # Each radius's ± is formed from one rate's, and absent for that one's reason.
    absent = no_pm_notes(
        ('radius_rot_se', r_rot_nm, r_rot_se, inherited_absent(('D_r', d_r_se))),
        ('radius_trans_se', r_trans_nm, r_trans_se, inherited_absent(('D_t', d_t_se))))
    consistent = math.isfinite(ratio) and abs(ratio - 1.0) <= sphericity_tol
    interpretation = (
        'R from D_r and R from D_t agree -> a sphere is a plausible model.'
        if consistent else
        f'R(D_r) = {r_rot_nm:.2f} nm and R(D_t) = {r_trans_nm:.2f} nm disagree '
        f'(ratio {ratio:.2f}); the particle is not spherical — prefer the rod '
        f'model (ratio > 1 is the rod signature).')
    return SphereShapeResult(
        radius_rot_nm=r_rot_nm, radius_rot_se=r_rot_se,
        radius_trans_nm=r_trans_nm, radius_trans_se=r_trans_se,
        sphericity_ratio=ratio, is_consistent=consistent, interpretation=interpretation,
        notes=absent, se_estimator=se_estimator, radius_rot_se_kind=d_r_se_kind,
        n_vv_points=int(n_vv_points), n_vh_points=int(n_vh_points))


def _same_sign(a: float, b: float) -> bool:
    """Do two finite residuals share a sign, so that NO root is bracketed between them?

    The contract: a residual of exactly ZERO means the root is AT that endpoint, so the
    bracket is valid and this answers False (`brentq` accepts ``f(a) == 0`` and returns
    that endpoint); otherwise True exactly when the two signs agree. Shared by the rod and
    ellipsoid solvers so the two cannot drift apart.

    Why it is written this way:

    * The zero test comes first because `math.copysign` alone reports +1 for ``0.0`` and
      -1 for ``-0.0``, which would decide one bracket two ways by the sign bit of a zero.
      A zero residual is reachable by underflow.
    * Signs are compared, never the product ``a * b > 0``. The product underflows to
      exactly 0.0 for same-signed values around 1e-200 (1e-200 * 1e-200 is below the
      smallest subnormal), reading as "a sign change", so `brentq` would be called on a
      bracket it rejects and raise ``ValueError`` outside the ``try`` around the residual
      evaluations; at the other tail it overflows to inf. Signs are exact at every
      magnitude, so a predicate on the raw inputs closes both float tails at once.
    """
    if a == 0.0 or b == 0.0:
        return False                       # the root is at an endpoint: bracket is valid
    return math.copysign(1.0, a) == math.copysign(1.0, b)


# The rod inverse's fallback bracket in p = L/d. p > 1 is the cylinder domain (L > d);
# the upper end is a float-range ceiling, not a physical one -- the Tirado forms are
# monotone in ln p out to any p a float holds, and the Monte-Carlo tail below needs the
# whole domain open (see `_solve_rod_pld`). The same shape as the ellipsoid pair below.
_ROD_P_BRACKET_LO: float = 1.0 + 1e-4
_ROD_P_BRACKET_HI: float = 1e9
# The ellipsoid inverse's outer brackets in p = a/b, prolate (> 1) and oblate (< 1). The
# Perrin factors are defined on all of p > 0, and a narrower window would clip the same
# Monte-Carlo tail the rod bracket keeps open.
_ELLIPSOID_P_PROLATE_HI: float = 1e4
_ELLIPSOID_P_OBLATE_LO: float = 1e-4


def _solve_rod_pld(d_t_m2_s: float, d_r_rad2_s: float,
                   temperature_K: float, viscosity_Pa_s: float):
    """Solve (L, d, p) for a rigid cylinder reproducing D_t and D_r, or None.

    Reduces the 2-D (L, d) system to a 1-D root find in the aspect ratio p: at any
    p, D_t fixes L (rod_length_from_translational_diffusion), then the predicted D_r
    is monotonic decreasing in p, so D_r(p) - D_r_measured has at most one root. Try
    the Tirado-valid window first, then the whole range a cylinder admits (flagged
    out-of-range). Returns (L_nm, d_nm, p, in_valid_range) or None if no rod fits.

    The fallback bracket is the full domain of the Tirado forms (p > 1, where L > d;
    the end corrections are defined for every positive p), not a convenient window,
    because a window would clip the Monte-Carlo tail of
    `rod_dimensions_from_diffusion`: a (D_t, D_r) draw with a slightly slow D_r has a
    very large p, and dropping such draws makes the reported ± the SD of a censored
    sample, which stops tracking the input ± and can shrink as the input ± grows.
    With the bracket open, a draw fails only when NO cylinder reproduces it (D_r faster
    than the p -> 1 limit for that D_t) -- the model's own boundary. The remaining end is
    a FLOAT ceiling, not a physical one: a D_r slow enough to need p > 1e9 is still lost,
    which is far outside any rod light scattering sizes.
    """
    def dr_residual(p):
        length_m = phys.rod_length_from_translational_diffusion(
            d_t_m2_s, p, temperature_K, viscosity_Pa_s)
        diameter_m = length_m / p
        return phys.rod_rotational_diffusion(
            length_m, diameter_m, temperature_K, viscosity_Pa_s) - d_r_rad2_s

    def solve_in(lo, hi):
        try:
            f_lo, f_hi = dr_residual(lo), dr_residual(hi)
        except (ValueError, ZeroDivisionError):
            return None
        if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or _same_sign(f_lo, f_hi):
            return None
        return optimize.brentq(dr_residual, lo, hi, xtol=1e-9, rtol=1e-12)

    p = solve_in(phys.ROD_ASPECT_RATIO_MIN, phys.ROD_ASPECT_RATIO_MAX)
    in_range = p is not None
    if p is None:                                   # the whole cylinder domain, flagged
        p = solve_in(_ROD_P_BRACKET_LO, _ROD_P_BRACKET_HI)
    if p is None:
        return None
    length_m = phys.rod_length_from_translational_diffusion(
        d_t_m2_s, p, temperature_K, viscosity_Pa_s)
    return (length_m * 1e9, length_m / p * 1e9, p, in_range)


def rod_dimensions_from_diffusion(
        d_t_m2_s: float, d_r_rad2_s: float, *,
        temperature_K: float, viscosity_Pa_s: float,
        d_t_se: Optional[float] = None, d_r_se: Optional[float] = None,
        n_mc: int = 2000, seed: int = 12345,
        se_estimator: str = 'hc3') -> RodShapeResult:
    """Rigid-cylinder length and diameter from D_t and D_r (Tirado 1984 inverse).

    Solves the 2-D problem via the 1-D reduction in `_solve_rod_pld`. When both SEs
    are given, the dimension SEs are propagated by Monte Carlo: sample D_t, D_r from
    independent normals, invert each, and take the spread (the sampling SD -- no
    linearization) over the draws a rigid rod reproduces. That census is recorded on
    the result (`mc_n_draws`, `mc_n_used`, `mc_seed`, and the `mc_census` record note
    about the three ±) because it is part of what the
    ± means: a draw is lost only where the pair leaves the rod model altogether (a
    negative rate, or a D_r faster than any cylinder with that D_t admits -- the p -> 1
    limit), never to an aspect-ratio window; the surviving bracket end is a float
    ceiling far outside any physical rod (see `_solve_rod_pld`). The aspect ratio's
    distribution is heavy-tailed at large input SEs (a slow D_r draw means a very long
    thin rod), so `aspect_ratio_se` can be large next to the point estimate -- that is
    the honest spread, not a defect; L and d stay well behaved. `se_estimator` is the
    DDLS result's tag for the `d_t_se` fed in, carried so the ± travels labelled.
    `in_valid_range` is False when the recovered p falls outside the Tirado-fitted
    2 < p < 30 (the dimensions are then extrapolated); `converged` is False when no
    rod reproduces both coefficients (the rod model does not fit). A solve thinner than a
    molecule keeps its numbers, flagged where its aspect ratio leaves that window: a number
    the inverse gives is reported with its flag, never withheld (CLAUDE.md invariant 4,
    flag-not-refuse).
    """
    solved = _solve_rod_pld(d_t_m2_s, d_r_rad2_s, temperature_K, viscosity_Pa_s)
    if solved is None:
        return RodShapeResult(
            length_nm=float('nan'), length_se=None, diameter_nm=float('nan'),
            diameter_se=None, aspect_ratio_p=float('nan'), aspect_ratio_se=None,
            in_valid_range=False, converged=False,
            notes=(Note('no_shape_solution', (), {'model': 'rigid rod'}),),
            se_estimator=se_estimator)
    length_nm, diameter_nm, p, in_range = solved

    length_se = diameter_se = p_se = None
    n_draws = n_used = 0
    mc_seed: Optional[int] = None
    # Why the three ± are absent where they are, their `no_pm` key: the first of D_t and
    # D_r with no ± to draw from; fewer than two solvable draws; else a spread not finite.
    absent = inherited_absent(('D_t', d_t_se), ('D_r', d_r_se))
    if d_t_se is not None and d_r_se is not None and d_t_se > 0 and d_r_se > 0:
        rng = np.random.default_rng(seed)
        n_draws, mc_seed = int(n_mc), int(seed)
        Ls, ds, ps = [], [], []
        for _ in range(n_draws):
            dt = float(rng.normal(d_t_m2_s, d_t_se))
            dr = float(rng.normal(d_r_rad2_s, d_r_se))
            if dt <= 0 or dr <= 0:
                continue
            s = _solve_rod_pld(dt, dr, temperature_K, viscosity_Pa_s)
            if s is not None:
                Ls.append(s[0]); ds.append(s[1]); ps.append(s[2])
        n_used = len(Ls)
        absent = 'not_converged'
        if n_used >= 2:
            length_se = unc.se_or_none(float(np.std(Ls, ddof=1)))
            diameter_se = unc.se_or_none(float(np.std(ds, ddof=1)))
            p_se = unc.se_or_none(float(np.std(ps, ddof=1)))
            absent = 'not_finite'

    notes: Tuple[Note, ...] = () if in_range else (
        Note('aspect_ratio_out_of_range', ('aspect_ratio_p',),
             {'p': p, 'lo': phys.ROD_ASPECT_RATIO_MIN, 'hi': phys.ROD_ASPECT_RATIO_MAX,
              'model': 'rod'}),)
    if n_draws > 0:
        notes += (Note('mc_census', ('length_se', 'diameter_se', 'aspect_ratio_se'),
                       {'used': n_used, 'n': n_draws, 'seed': mc_seed}),)
    notes += no_pm_notes(('length_se', length_nm, length_se, absent),
                          ('diameter_se', diameter_nm, diameter_se, absent),
                          ('aspect_ratio_se', p, p_se, absent))
    return RodShapeResult(
        length_nm=length_nm, length_se=length_se,
        diameter_nm=diameter_nm, diameter_se=diameter_se,
        aspect_ratio_p=p, aspect_ratio_se=p_se,
        in_valid_range=in_range, converged=True, notes=notes,
        se_estimator=se_estimator,
        mc_n_draws=n_draws, mc_n_used=n_used, mc_seed=mc_seed)


def _ellipsoid_oblate_peak_p() -> float:
    """p* where the oblate branch's D_perp(p) at fixed D_t peaks (~0.722).

    D_perp|_{D_t} is a pure shape function of the axial ratio (proportional to
    (f/f0)^3/(C2/C0), independent of D_t, T, eta), so p* is a universal constant of
    the Perrin factors. Computed once here (not transcribed) so the oblate-solve split
    is exactly on the peak -- a slightly-off split could fail to bracket a root sitting
    right at the maximum. Any fixed (D_t, T, eta) gives the same p*.
    """
    def neg_dperp(p):
        a_m, b_m = phys.ellipsoid_semi_axes_from_translational_diffusion(
            1e-11, p, 298.15, 1e-3)
        return -phys.ellipsoid_rotational_diffusion(a_m, b_m, 298.15, 1e-3)
    return float(optimize.minimize_scalar(
        neg_dperp, bounds=(0.15, 0.999), method='bounded').x)


# The oblate branch is non-monotonic; it is split at its (D_t-independent) peak into
# two monotonic sub-intervals so each brackets at most one root.
_ELLIPSOID_OBLATE_PEAK_P: float = _ellipsoid_oblate_peak_p()


def _solve_ellipsoid_axes(d_t_m2_s: float, d_r_rad2_s: float,
                          temperature_K: float, viscosity_Pa_s: float):
    """Every ellipsoid of revolution reproducing D_t and D_r (0-3 of them).

    At fixed D_t each axial ratio p fixes the size (ellipsoid_semi_axes_from_
    translational_diffusion); the predicted D_perp is then matched to the measured
    value. The prolate branch (p>1) is monotonic in p (<=1 root); the oblate branch
    (p<1) has an interior maximum at _ELLIPSOID_OBLATE_PEAK_P, so it is split there
    into two monotonic pieces and can yield up to two roots. Returns a list of
    (a_nm, b_nm, p, is_prolate, in_valid_range) sorted by p, near-p duplicates
    (the shared sphere limit) merged.
    """
    def residual(p):
        a_m, b_m = phys.ellipsoid_semi_axes_from_translational_diffusion(
            d_t_m2_s, p, temperature_K, viscosity_Pa_s)
        return phys.ellipsoid_rotational_diffusion(
            a_m, b_m, temperature_K, viscosity_Pa_s) - d_r_rad2_s

    def root_in(lo, hi):
        # Each interval is monotonic in D_perp(p), so an endpoint sign change
        # brackets the single root.
        try:
            f_lo, f_hi = residual(lo), residual(hi)
        except (ValueError, ZeroDivisionError):
            return None
        if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or _same_sign(f_lo, f_hi):
            return None
        return optimize.brentq(residual, lo, hi, xtol=1e-12, rtol=1e-12)

    ps = []
    r = root_in(1.0 + 1e-4, _ELLIPSOID_P_PROLATE_HI)     # prolate (monotonic)
    if r is not None:
        ps.append(r)
    for lo, hi in ((_ELLIPSOID_OBLATE_PEAK_P, 1.0 - 1e-4),   # oblate, near-sphere side
                   (_ELLIPSOID_P_OBLATE_LO, _ELLIPSOID_OBLATE_PEAK_P)):  # oblate, far side
        r = root_in(lo, hi)
        if r is not None:
            ps.append(r)

    out = []
    for p in sorted(ps):
        a_m, b_m = phys.ellipsoid_semi_axes_from_translational_diffusion(
            d_t_m2_s, p, temperature_K, viscosity_Pa_s)
        out.append((a_m * 1e9, b_m * 1e9, p, p > 1.0,
                    phys.ellipsoid_aspect_ratio_valid(p)))
    merged = []
    for sol in out:                                     # drop the shared p~1 duplicate
        if merged and abs(sol[2] - merged[-1][2]) < 1e-3:
            continue
        merged.append(sol)
    return merged


def ellipsoid_dimensions_from_diffusion(
        d_t_m2_s: float, d_r_rad2_s: float, *,
        temperature_K: float, viscosity_Pa_s: float,
        d_t_se: Optional[float] = None, d_r_se: Optional[float] = None,
        n_mc: int = 2000, seed: int = 12345,
        se_estimator: str = 'hc3') -> List[EllipsoidShapeResult]:
    """Ellipsoid-of-revolution semi-axes from D_t and D_r (Perrin inverse).

    Returns a LIST of EllipsoidShapeResult -- one per ellipsoid that reproduces
    both coefficients (Tanford 1961 translation + Koenig 1975 rotation via
    `_solve_ellipsoid_axes`). A given (D_t, D_r) admits up to three (1 prolate +
    2 oblate); every fitting solution is returned, `degenerate` is set when more
    than one does, and none is silently preferred. No ellipsoid fitting -> a single
    `converged=False` NaN sentinel (never an empty list). When both SEs are given,
    each solution's dimension SEs are Monte-Carlo-propagated (sample D_t, D_r from
    independent normals, re-solve, match each draw's roots to the nearest base
    solution by p, take the spread) -- the same MC pattern as the rod, locked per
    solution so the branches do not cross-contaminate. Each solution records its own
    census (`mc_n_draws`, `mc_n_used`, `mc_seed`, and the `mc_census` record note about
    its ±): a draw counts for a branch only
    when its re-solve has a root nearest that branch, so a branch that exists for a
    minority of draws reports a ± over that minority and says so. The brackets are
    the full p > 0 domain of the Perrin factors, so a draw is lost to the model's own
    boundary rather than to a shape window (which would censor the sample, as
    `_solve_rod_pld` explains for the rod); the surviving bracket ends are float limits far
    outside any physical particle.
    `se_estimator` is the DDLS result's tag for the `d_t_se` fed in. `in_valid_range`
    is False outside the 0.1 <= p <= 10 Koenig graphs (Fig. 1; dimensions then extrapolated).
    A solution with an axis below molecular size keeps its numbers, flagged where its axial
    ratio leaves that range: a number the inverse gives is reported with its flag, never
    withheld (CLAUDE.md invariant 4, flag-not-refuse).
    """
    solved = _solve_ellipsoid_axes(d_t_m2_s, d_r_rad2_s,
                                   temperature_K, viscosity_Pa_s)
    if not solved:
        return [EllipsoidShapeResult(
            semi_axis_polar_nm=float('nan'), semi_axis_polar_se=None,
            equatorial_radius_nm=float('nan'), equatorial_radius_se=None,
            axial_ratio_p=float('nan'), axial_ratio_se=None,
            is_prolate=False, in_valid_range=False, converged=False,
            degenerate=False, n_solutions=0,
            notes=(Note('no_shape_solution', (), {'model': 'ellipsoid of revolution'}),),
            se_estimator=se_estimator)]

    degenerate = len(solved) > 1
    base_ps = [s[2] for s in solved]
    ses = [(None, None, None) for _ in solved]
    n_used = [0 for _ in solved]
    n_draws = 0
    mc_seed: Optional[int] = None
    # Why each solution's ± are absent where they are, as on the rod: the first of D_t and
    # D_r with no ± to draw from; fewer than two of that solution's draws; else a spread
    # that is not finite.
    absent: List[Any] = [inherited_absent(('D_t', d_t_se), ('D_r', d_r_se))] * len(solved)
    if d_t_se is not None and d_r_se is not None and d_t_se > 0 and d_r_se > 0:
        rng = np.random.default_rng(seed)
        n_draws, mc_seed = int(n_mc), int(seed)
        samples = [[] for _ in solved]
        log_base = [math.log(bp) for bp in base_ps]
        for _ in range(n_draws):
            dt = float(rng.normal(d_t_m2_s, d_t_se))
            dr = float(rng.normal(d_r_rad2_s, d_r_se))
            if dt <= 0 or dr <= 0:
                continue
            # Assign each draw's roots to their nearest base solution by log(p), but keep
            # only the CLOSEST root per base. Near an existence fold a draw can gain a
            # branch the base set lacks (e.g. an oblate root when the base is a lone
            # prolate); absorbing that far root into an unrelated base would grossly
            # inflate its dimension SE, a spread that belongs to another solution and not
            # to this one's ± (invariant 8). The closest-per-base rule drops those spurious
            # extra roots.
            best = {}                               # base index -> (log-dist, (a,b,p))
            for a_nm, b_nm, p, _is_pro, _in in _solve_ellipsoid_axes(
                    dt, dr, temperature_K, viscosity_Pa_s):
                lp = math.log(p)
                j = min(range(len(log_base)), key=lambda k: abs(lp - log_base[k]))
                dist = abs(lp - log_base[j])
                if j not in best or dist < best[j][0]:
                    best[j] = (dist, (a_nm, b_nm, p))
            for j, (_dist, sol) in best.items():
                samples[j].append(sol)
        for j, s in enumerate(samples):
            n_used[j] = len(s)
            absent[j] = 'not_converged'
            if len(s) >= 2:
                arr = np.asarray(s)
                ses[j] = (unc.se_or_none(float(np.std(arr[:, 0], ddof=1))),
                          unc.se_or_none(float(np.std(arr[:, 1], ddof=1))),
                          unc.se_or_none(float(np.std(arr[:, 2], ddof=1))))
                absent[j] = 'not_finite'

    # The degeneracy is a qualifier, read off `degenerate`, `n_solutions` and
    # `is_prolate` by `core.notes.qualifiers`; only the range precondition is minted.
    results = []
    for (a_nm, b_nm, p, is_pro, in_range), (a_se, b_se, p_se), used, why in zip(
            solved, ses, n_used, absent, strict=True):
        notes: Tuple[Note, ...] = () if in_range else (
            Note('aspect_ratio_out_of_range', ('axial_ratio_p',),
                 {'p': p, 'lo': phys.ELLIPSOID_ASPECT_RATIO_MIN,
                  'hi': phys.ELLIPSOID_ASPECT_RATIO_MAX, 'model': 'ellipsoid'}),)
        if n_draws > 0:
            notes += (Note('mc_census', ('semi_axis_polar_se', 'equatorial_radius_se',
                                         'axial_ratio_se'),
                           {'used': used, 'n': n_draws, 'seed': mc_seed}),)
        notes += no_pm_notes(('semi_axis_polar_se', a_nm, a_se, why),
                              ('equatorial_radius_se', b_nm, b_se, why),
                              ('axial_ratio_se', p, p_se, why))
        results.append(EllipsoidShapeResult(
            semi_axis_polar_nm=a_nm, semi_axis_polar_se=a_se,
            equatorial_radius_nm=b_nm, equatorial_radius_se=b_se,
            axial_ratio_p=p, axial_ratio_se=p_se,
            is_prolate=is_pro, in_valid_range=in_range, converged=True,
            degenerate=degenerate, n_solutions=len(solved), notes=notes,
            se_estimator=se_estimator,
            mc_n_draws=n_draws, mc_n_used=used, mc_seed=mc_seed))
    return results
