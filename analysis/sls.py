"""
analysis/sls.py
===============

Static light scattering (SLS) analysis: molecular weight Mw, radius of gyration
Rg, and second virial coefficient A2 from angular/concentration intensity data.

What the module holds (its main entry points):

  - Calibration: `compute_calibration_constant` and `compute_excess_rayleigh_ratio`
    (raw intensities -> `RayleighRatioResult`, the excess Rayleigh ratio every fit reads),
    with the shared scale gates `scale_notes` and the mode-partition counts
    (`ModePointCounts`, `mode_point_notes`).
  - Apparent analyses at one concentration or one angle: `debye_analysis`,
    `guinier_analysis`, `single_angle_mw`, `single_angle_ladder`.
  - Thermodynamic double extrapolation: `zimm_analysis` (Zimm or Berry), and the
    calibration-free product `calibration_free_a2`.
  - Full-angular form-factor fits: `form_factor_analysis` (sphere, Gaussian coil, Mie
    sphere), `ellipsoid_form_factor_analysis` and `core_shell_form_factor_analysis`
    (weighted fits, each a list of the zones of shapes the data allow, each zone with the
    confidence at which the data exclude it).

The basic SLS equation, the first-order Zimm equation (Russo et al. 2021, Eq. 13.3,
p. 501; its origin is Zimm 1948):

    K c / dR(theta, c) = (1 / Mw) [1 + q^2 Rg^2 / 3] + 2 A2 c + ...

the small-q form of the general Kc/dR = 1/(Mw P(q)) + 2 A2 c with
P(q) = 1 - q^2 Rg^2/3 + ... (Chu 1991, Eq. 2.1.8, p. 18).

with the optical constant for vertically polarized incident light (the 4 pi^2 form,
which VU and VV data share for an isotropic scatterer; see `physics.constants.optical_constant_K`)

    K = 4 pi^2 n^2 (dn/dc)^2 / (Na lambda^4)

and the scattering vector  q = (4 pi n / lambda) sin(theta / 2).

Calibration to an absolute excess Rayleigh ratio is platform-independent and
runs through ONE pipeline (compute_excess_rayleigh_ratio):

  A calibration constant k_c = R_std / I_std(90 deg) is formed from a single
     calibrant point (compute_calibration_constant: the measured toluene
     intensity at one angle, the authoritative Rayleigh ratio from
     physics/constants.py), and every excess Rayleigh ratio is then
         dR(theta) = k_c * sin(theta) * [I_sample - I_solvent] * (n_s/n_std)^2,
     applied unconditionally to every data source.

  The sin(theta) factor is the scattering-volume correction, paired with the one
     inside k_c (a k_c from a ~90 deg standard carries sin(90) = 1) -- it must
     never be applied a second time: forming k_c per angle as R_std/I_std(theta)
     with the sin(theta) volume correction and then dividing per angle would
     double-count it, so there is no per-angle standard-division route.
     compute_excess_rayleigh_ratio's docstring records why the step is
     unconditional.

     Provenance of the two halves, kept apart deliberately. The volume
     correction itself is Seery et al. 1989, which states it as PROSE and not
     as an equation (p. 1198: "the detection optics define a scattering volume
     which is inversely proportional to sine of the scattering angle. We
     correct for this by multiplying the scattering intensity by sin theta").
     The step above also leans on I_std(theta) sin(theta) = I_std(90), which
     Seery does not print: that equality is this module's own consequence of
     the correction plus the angle-independence of an optically isotropic
     scatterer under vertical incident polarization. Angle-independence is
     homed in Kerker 1969 (p. 34, p. 580) and Schaertl 2007 (p. 27), not in
     Seery -- who in fact measured the solvent at every angle (his Eq. 2,
     p. 1200, subtracts I_solvent(theta) angle by angle).

IMPORTANT calibration conventions (enforced here)
-------------------------------------------------
- The standard Rayleigh ratio defaults to the toluene value from
  physics/constants.py (Takahashi et al. 2019 at 532 nm and Pike et al. 1975 at
  632.8 nm, scaled between and beyond them), temperature-corrected by Sivokhin &
  Kazantsev (2021). For a
  calibration constant carrying an instrument's own (often outdated) toluene
  value, that value can be supplied so k_c is rescaled to the authoritative one.
  No instrument's stored Rayleigh ratio is trusted as the absolute reference.
- The (n_solvent / n_standard)^2 refractive-index correction is applied whenever
  the solvent and standard refractive indices differ. It is mandatory.
- The dark count is taken off the sample, the solvent reference and the calibrant
  alike. With a measured blank it cancels in the excess and survives only in k_c,
  hence in Mw and absolute A2; when no blank was measured it survives in the excess
  as well (`compute_excess_rayleigh_ratio`, "Where the dark count survives"). The
  sin(theta) volume correction is always applied, paired with the 1/sin(theta_cal)
  inside k_c.

References
----------
  Russo et al. 2021, Ch. 13, Eq. 13.3 (p. 501) and Chu 1991, Eq. 2.1.8 (p. 18): the
      Zimm equation, its origin Zimm 1948 (J. Chem. Phys. 16, 1093 and 1099)
  Berry 1966, p. 4552, and Podzimek 2011, Eqs. 2.28, 4.11, 4.13: the Berry construction
      (see zimm_analysis)
  Brookhaven BI-200SM manual, Section VIII (the vendor's Rayleigh ratios and calibration
      procedure), an instrument reference only -- never a method's source
  Brookhaven BIZPW (Zimm Plot) and Particle Explorer manuals: the vendor's Zimm-plot
      and export software, instrument references only -- never a method's source
  Takahashi et al. 2019, Anal. Sci. 35, 1045 (the toluene Rayleigh ratio at 532 nm;
      via constants.py)
  Pike, Pomeroy & Vaughan 1975, J. Chem. Phys. 62, 3188 (the toluene Rayleigh ratio at
      632.8 nm; via constants.py)
  Seery et al. 1989 (sin(theta) volume correction, as prose, p. 1198)
  Kerker 1969 / Schaertl 2007 (angle-independent isotropic scattering)
  Sivokhin & Kazantsev 2021 (the toluene Rayleigh ratio's temperature correction and
      rho_v; via constants.py)

Design contract
---------------
Every function is PURE: it takes measurement objects (and parameters) and returns
a result object. No plotting, no file I/O, no mutation of inputs. Apparent
(single-angle or single-concentration) results are always clearly distinguished
from thermodynamic (fully extrapolated) ones.
"""

from __future__ import annotations

import math
import struct
import warnings
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar

from core.data_models import (SLSMeasurement, finite_positive, round_angle_for_identity,
                              round_concentration_for_identity)
from core.notes import Note, no_pm_notes, render
from analysis import uncertainty as unc
from analysis import form_factor as ff
from physics.constants import (
    scattering_vector_q,
    optical_constant_K,
    refractive_index_correction,
)


# ---------------------------------------------------------------------------
# Notes shared by the SLS fits (the model and its codes: core/notes.py, core/note_registry.py)
# ---------------------------------------------------------------------------

def _ill_conditioned_note(cond: float, limit: float, about: Tuple[str, ...]) -> Note:
    """The precondition note of a degenerate linear extrapolation design (see
    uncertainty.COND_LIMIT).

    A fit whose design X is near-singular (clustered angles, two near-equal
    concentrations, or an extreme intensity scale) yields a numerically unreliable
    1/coefficient Mw/A2, and a fragile coefficient-ratio Rg, even though each value is
    finite. `about` names the values of the carrying result that rest on the design.
    """
    return Note('ill_conditioned', about, {'cond': float(cond), 'limit': float(limit)})


def _non_positive_intercept_note(intercept: float, about: Tuple[str, ...]) -> Note:
    """The precondition note of a fit whose intercept is not positive: the line the data
    describe has no physical Mw, so every value read off that intercept fails its flag.
    `about` names the values the intercept reaches; the caller reports each where its
    formula gives a number and leaves it blank where it gives none."""
    return Note('intercept_nonpositive', about,
                {'quantity': 'intercept', 'value': float(intercept), 'limit': 0.0})


def _no_rg_note(about: Tuple[str, ...], quantity: str, value: float, unit: str,
                required: str) -> Note:
    """The precondition note of a fit that extracts no Rg: the quantity the size is read
    from, its value and the sign the size needs. One code for every linear arm (Debye,
    Guinier, Zimm/Berry and the mode-resolved amplitude Guinier)."""
    return Note('no_rg', about, {'quantity': quantity, 'value': float(value),
                                 'unit': unit, 'required': required})


def _qrg_regime_note(about: Tuple[str, ...], qrg_max: float, limit: float,
                     regime: str) -> Note:
    """The precondition note of a fit read past its small-qRg regime: the largest fitted
    q times Rg against the limit the verdict read, named with the regime's form. `about`
    names what the limit judges, the size and, on the Debye and Zimm fits, the Mw."""
    return Note('qrg_above_limit', about,
                {'qrg': float(qrg_max), 'limit': float(limit), 'regime': regime})


def _left_out_notes(n_without: int) -> list:
    """The record of a fit that regresses on c and left out `n_without` series with no
    concentration entered, each one that had a point to give: one note, or none. Zimm,
    Berry, the ladder, the calibration-free A2 and the form-factor fits share it."""
    return ([Note('series_without_concentration', (), {'n': int(n_without)})]
            if n_without else [])


def scale_notes(rayleigh_result, *, mw: Tuple[str, ...] = (), a2: Tuple[str, ...] = (),
                scale_free: Tuple[str, ...] = (),
                excess: Tuple[str, ...] = ()) -> Tuple[Note, ...]:
    """The scale gates of a fit built on `rayleigh_result`, as precondition notes.

    `rayleigh_result` is one `RayleighRatioResult` (or a stand-in with its fields), or the
    list or tuple of them the fit's own flags aggregate over (the same set, so a note and
    the flag it explains are read off one input): `uncalibrated` when any lacks an
    established absolute scale for want of a calibration constant, `no_standard_index`
    when any applied one with the standard's refractive index blank, so the (n_s/n_cal)^2
    step could not be formed (`standard_index_known`), `no_dn_dc` when any lacks a usable
    dn/dc, `no_concentration` when any carries no entered concentration, so its ordinate
    was formed at `PLACEHOLDER_CONCENTRATION_G_PER_ML` (`concentration_supplied`), and
    `blank_unmeasured` when any lacks a measured solvent blank.

    The scale gates are about the fit's scale-bearing attributes, `mw` and `a2`, and
    are not minted when it names none (an estimator the scales cancel in). The blank is
    additive, so it is also about `scale_free`: the sizes and products the scales
    cancel in and the blank does not (RayleighRatioResult's docstring is the ruling's home).
    `excess` names attributes on the Rayleigh-ratio scale alone, which the calibration and
    the blank reach and dn/dc does not (dn/dc enters K, not dR): the excess Rayleigh ratio
    itself, on the series `compute_excess_rayleigh_ratio` returns.
    """
    results = (list(rayleigh_result) if isinstance(rayleigh_result, (list, tuple))
               else [rayleigh_result])
    scaled = tuple(mw) + tuple(a2)
    calibration = scaled + tuple(excess)
    out = []
    # The calibration's cause, read off the flag the fits' verdicts read, so neither note can
    # stand beside a `calibrated` that is True: no k_c, or k_c with the index blank.
    lacking = [r for r in results if not bool(getattr(r, 'calibrated', True))]
    if calibration and any(bool(getattr(r, 'standard_index_known', True)) for r in lacking):
        out.append(Note('uncalibrated', calibration))
    if calibration and not all(bool(getattr(r, 'standard_index_known', True)) for r in lacking):
        out.append(Note('no_standard_index', calibration))
    if scaled and not all(bool(getattr(r, 'dn_dc_supplied', True)) for r in results):
        out.append(Note('no_dn_dc', scaled))
    if scaled and not all(bool(getattr(r, 'concentration_supplied', True)) for r in results):
        out.append(Note('no_concentration', scaled))
    if not all(bool(getattr(r, 'blank_measured', True)) for r in results):
        out.append(Note('blank_unmeasured', calibration + tuple(scale_free)))
    return tuple(out)


def compose_reliability(*, blank_measured: bool,
                        calibrated: bool = True,
                        dn_dc_supplied: bool = True,
                        concentration_supplied: bool = True,
                        well_conditioned: bool = True,
                        converged: bool = True,
                        finite: Sequence[Optional[float]] = (),
                        method: Sequence[bool] = ()) -> bool:
    """One SLS ``*_reliable`` flag: the conjunction of the preconditions it rests on.

    A reliability flag answers "did this method's preconditions hold for this fit?"
    (CLAUDE.md invariant 4), and every SLS flag shares most of them. This function is
    the one place they are composed, so a precondition is added to the family in one
    place and every flag reads it the same way. Each argument is a precondition; one
    left at its default is not a precondition of the quantity the flag judges.

    blank_measured
        Every flag takes it: an unmeasured or assumed solvent blank is additive, so it
        survives every ratio, the sizes' included (`RayleighRatioResult`'s docstring).
    calibrated, dn_dc_supplied, concentration_supplied
        The scale gates, taken by a quantity that consumes the optical scale (Mw, the
        absolute A2); a size or a calibration-free product, whose scale cancels, leaves
        them at their default. The concentration gates only the fits that divide the
        ordinate by one entered concentration (a ladder or Zimm fit regresses on c and
        leaves out a series without one).
    well_conditioned
        The design's numerical health (`uncertainty.COND_LIMIT`), for a quantity read off
        that design.
    converged
        The nonlinear fit reached a physical minimum.
    finite
        The reported values the flag judges: each must be a finite number (None fails),
        so an overflowed or withheld value never reads reliable.
    method
        The method's own preconditions: a sign guard, a regime or validity verdict, the
        mode partition's counts.
    """
    return bool(blank_measured and calibrated and dn_dc_supplied and concentration_supplied
                and well_conditioned and converged
                and all(v is not None and math.isfinite(v) for v in finite)
                and all(bool(m) for m in method))


@dataclass(frozen=True)
class ModePointCounts:
    """One mode's counts over the points its partitioned share was built on
    (`mode_partition.partition_rayleigh`): how many were undecayed in their lag window, how
    many below their amplitude floor, and at how many it shares one decomposition with an
    undecayed mode. A mode's fraction is its share of the decomposition at its angle, so an
    undecayed mode's extrapolated amplitude sits in every fraction's denominator there (the
    per-angle rule); its own points count as undecayed, a decayed neighbour's as spoiled.

    The grid end follows the same rule (this docstring is the rule's home): a mode whose
    lobe has its maximum on the Rh grid's first or last node stands
    for a population the grid does not contain, so its own points count as `grid_end` and
    a neighbour's that are not at the grid's end, at the angles they share one
    decomposition with it, as `grid_end_spoiled`. The two rules are independent: a point
    both undecayed and at the grid's end counts under each, and a neighbour of both kinds
    of mode counts under both spoilers."""
    label: str
    points: int
    undecayed: int = 0
    low_amplitude: int = 0
    spoiled: int = 0
    grid_end: int = 0
    grid_end_spoiled: int = 0


def mode_point_notes(sources, *, about: Tuple[str, ...]) -> Tuple[Note, ...]:
    """The per-mode preconditions of a fit built on partitioned series, as notes about
    `about`, the fit's values on that mode's share.

    `sources` is one `RayleighRatioResult` (its `mode_counts`), one `ModePointCounts`, or
    a list or tuple of either, every series the fit consumed; the counts are summed over
    them. A fitter folds `not notes` into each verdict the notes' registry rows fail, from
    this one computation. `()` on a series that is no mode's share."""
    items = list(sources) if isinstance(sources, (list, tuple)) else [sources]
    counts = [c for c in (s if isinstance(s, ModePointCounts)
                          else getattr(s, 'mode_counts', None) for s in items)
              if c is not None]
    if not counts:
        return ()
    label = counts[0].label
    total = int(sum(c.points for c in counts))
    undecayed = int(sum(c.undecayed for c in counts))
    low = int(sum(c.low_amplitude for c in counts))
    spoiled = int(sum(c.spoiled for c in counts))
    at_end = int(sum(c.grid_end for c in counts))
    end_spoiled = int(sum(c.grid_end_spoiled for c in counts))
    out = []
    if undecayed:
        out.append(Note('points_undecayed_used', about,
                        {'label': label, 'n': undecayed, 'total': total}))
    if spoiled:
        out.append(Note('partition_angle_spoiled', about, {'n': spoiled, 'total': total}))
    if at_end:
        out.append(Note('points_grid_end_used', about,
                        {'label': label, 'n': at_end, 'total': total}))
    if end_spoiled:
        out.append(Note('partition_angle_grid_end', about,
                        {'n': end_spoiled, 'total': total}))
    if low:
        out.append(Note('points_low_amplitude_used', about,
                        {'label': label, 'n': low, 'total': total}))
    return tuple(out)


def _ordinate_scale(y: np.ndarray) -> float:
    """Representative magnitude of a Kc/dR ordinate, for normalizing a form-factor fit.

    Every form-factor fit normalizes its ordinate before optimizing: an uncalibrated (or
    dn/dc-absent) run puts Kc/dR on an arbitrary scale, so the raw values can sit near
    1e-16 where the residual minimum drowns in float roundoff. Dividing by a
    representative magnitude makes the optimization well-scaled at any scale; the factor
    multiplies only 1/Mw and A2 and leaves the angular sizes untouched, which is exactly
    the physics that Rg survives an unknown scale (CLAUDE.md, "Physics that must be
    enforced in code": slope over intercept, the unknown scale cancels).

    THE one body of that scale, for all three form-factor entry points. A scale cannot
    be invented from data that has none: a degenerate ordinate (every value zero)
    normalized to some substitute and fitted returns a fabricated Rg and Mw that read as
    reliable, while Guinier returns the correct Rg on the same input. So this REFUSES. That is the same class of refusal as `guinier_analysis` demanding two
    angles with dR > 0 and `zimm_analysis` demanding two concentrations: the input cannot
    support the fit, which is a different thing from a fit that ran and did not converge.

    Non-finite points are the caller's business, not this function's — every caller has
    already dropped them (the shared finite mask before the angle-count guard), so an
    all-NaN ordinate never reaches here; it is refused one step earlier for having no
    fittable angles. What reaches here and must be refused is a finite ordinate whose
    every value is zero, or whose median underflows to zero.

    Raises
    ------
    ValueError
        If the ordinate carries no usable magnitude.
    """
    scale = float(np.median(np.abs(y)))
    if not (scale > 0 and math.isfinite(scale)):
        raise ValueError(
            "Form-factor fit: the Kc/dR ordinate is degenerate — its representative "
            f"magnitude is {scale!r}, so there is no scale to fit against. Every value "
            "is zero (or underflows to zero), which happens when the excess scattering "
            "is indistinguishable from the solvent blank, or when the optical constant K "
            "collapsed. Check the solvent reference, the calibration constant, and the "
            "refractive-index increment."
        )
    return scale


# ===========================================================================
# Result objects
# ===========================================================================

# The concentration (g/mL) a series with none entered is formed with: a disclosed scale
# placeholder, not a proposed value (invariant 3), the K = 1 of an absent dn/dc. It
# multiplies the Kc/dR ordinate and divides Guinier's dR(0), so Mw rides on it and no size
# does (`RayleighRatioResult.concentration_supplied`).
PLACEHOLDER_CONCENTRATION_G_PER_ML = 1.0


def _concentration_used(concentration_g_per_mL: Optional[float]) -> float:
    """THE concentration a series' ordinate is formed with: the one entered, or the
    placeholder when none was. `RayleighRatioResult.concentration_used_g_per_mL` records it."""
    return (PLACEHOLDER_CONCENTRATION_G_PER_ML if concentration_g_per_mL is None
            else concentration_g_per_mL)


def _used_concentration(rayleigh_result) -> float:
    """The concentration `rayleigh_result`'s ordinate was formed with, its recorded
    `concentration_used_g_per_mL`; a duck-typed stand-in without that field reads the same
    rule off its concentration."""
    used = getattr(rayleigh_result, 'concentration_used_g_per_mL', None)
    return (used if used is not None
            else _concentration_used(rayleigh_result.concentration_g_per_mL))


@dataclass
class RayleighRatioResult:
    """Excess Rayleigh ratio for one concentration across angles.

    Carries the excess Rayleigh ratio dR(theta), the scattering vectors, the
    optical constant K, and the Zimm ordinate Kc/dR.

    THREE independent scale flags, and they answer different questions:

    * `calibrated` -- False when the absolute scale of dR was not established:
      no calibration constant was available (dR on an arbitrary scale), OR the
      calibration standard's refractive index was blank, so the mandatory
      (n_s/n_cal)^2 correction could not be applied and dR is off by that unknown
      factor. `standard_index_known` says which, typed; `calibration_detail` says it in
      words; `k_c_used` records the constant that WAS applied (1.0 only in the first case).
    * `dn_dc_supplied` -- False when the sample carried no refractive-index
      increment, so K was set to 1 and the Kc/dR ORDINATE is on an arbitrary
      optical scale. dR is unaffected: dn/dc enters K, not the Rayleigh ratio.
    * `concentration_supplied` -- False when the series carried no concentration, so
      the ordinate was formed at `concentration_used_g_per_mL` (the placeholder,
      1 g/mL) and is on an arbitrary concentration scale. dR is unaffected: c enters
      the ordinate, not the Rayleigh ratio. The fits that regress on c leave such a
      series out, so it reaches only the single-concentration fits, whose Mw it fails.

    Any of them leaves the scale-DEPENDENT quantities (Mw, absolute A2) unreliable
    while the scale-INDEPENDENT ones (every Rg, the form-factor sizes, and the
    calibration-free 2 A2 Mw product) remain valid -- the downstream results carry
    the corresponding flags. They can hold independently and are reported
    independently; none subsumes another.

    Another flag, `blank_measured`, and why Rg does NOT survive it
    -------------------------------------------------------------
    `blank_measured` is False when no c = 0 solvent measurement existed for this
    series and the user confirmed the run anyway. It is deliberately NOT a scale
    flag, and it is the one absence that takes Rg down with it.

    An unknown calibration constant, an absent dn/dc and an absent concentration are
    MULTIPLICATIVE: they scale every point by the same unknown factor, which cancels out
    of a slope/intercept ratio. That is exactly why Rg and the form-factor sizes survive
    all three, and the calibration-free 2*A2*Mw product the first two (a series without a
    concentration never enters it).

    A blank that was not measured is ADDITIVE, and that alone is enough. An additive
    term does not divide out of a slope-to-intercept ratio the way a multiplicative one
    does, so it corrupts the q^2 dependence -- Rg, not just Mw. Measured on a planted
    Rg = 40.0 nm: a constant offset of 10 % of the signal reads back as 36.3 nm on the
    Guinier route. Hence `blank_measured` is ANDed into EVERY reliability verdict
    downstream, `rg_reliable` and `two_a2_mw_reliable` included.

    Be precise about WHEN it also varies with angle, because the obvious statement is
    wrong. With no subtraction at all the residue left in dR is exactly CONSTANT in
    angle: the pipeline's sin(theta) volume correction cancels the solvent's own
    1/sin(theta). The same holds for a typed value that is simply too big or too small.
    Angle-dependence is the EXTRA damage done when the 1/sin(theta) assumption itself
    fails -- a solvent that does not scatter like a simple liquid -- and it is not needed
    for any of the reasoning above.

    This docstring is the normative home of that rule: a run with no measured blank flags
    every output it enters, Rg included. See invariant 4's
    flag-not-refuse clause for why the value is still reported rather than withheld.
    """
    # identity / context
    concentration_g_per_mL: Optional[float]   # as given: None -> not entered (not the blank)
    temperature_K: float
    wavelength_nm: float
    solvent_refractive_index: float
    dn_dc_mL_per_g: Optional[float]    # None -> not supplied; K was set to 1
    # per-angle arrays (sorted by angle ascending)
    angles_deg: np.ndarray
    q_nm_inv: np.ndarray
    q2_nm2: np.ndarray                 # q^2 in nm^-2 (Zimm abscissa, q-space)
    excess_rayleigh_cm_inv: np.ndarray # dR(theta) in cm^-1 (arbitrary scale if not calibrated)
    kc_over_dR_mol_per_g: np.ndarray   # Kc / dR  (the Zimm ordinate)
    # optical constant and calibration bookkeeping
    optical_constant_K: float
    calibrated: bool                   # False -> dR's absolute scale not established (no
                                       # k_c, or no standard n for the (n_s/n_cal)^2 step);
                                       # its dn/dc sibling is `dn_dc_supplied` below
    k_c_used: float                    # calibration constant applied (1.0 if none given)
    ri_correction: float               # (n_solvent / n_standard)^2 (1.0 if skipped)
    dark_count_subtracted: float
    sin_theta_applied: bool
    # Which scale absence `calibrated` / `dn_dc_supplied` record, in words, for a reader of
    # this object: provenance, not a note. The fits built on this result state each absence
    # as a precondition note of their own (`scale_notes`).
    calibration_detail: str = ''
    # The `calibrated` sibling for the OPTICAL scale: False -> no dn/dc was supplied, so
    # K = 1 and the Kc/dR ordinate is on an arbitrary optical scale. Independent of
    # `calibrated` (which is about dR, and dn/dc does not enter dR). It sits down here
    # only because it needs a default and `calibrated` does not; read the two together.
    # Defaulted True so a hand-built result reads as "dn/dc was known" -- the same
    # not-a-scale-verdict direction as workspace.is_arbitrary_scale's None edge.
    dn_dc_supplied: bool = True
    # How the sample intensities were obtained, when they were not read from an
    # instrument's own static file -- e.g. averaged from DLS runs' count rates.
    # A RECORD carried for disclosure, exactly as `se_estimator` records the estimator a
    # fit was called with: it enters no computation, and it travels into the
    # affected columns' Comments so a number cannot be read without its origin.
    # Empty for an ordinary loaded measurement, which needs no such note.
    derived_provenance: str = ''
    # Which solvent blank was subtracted, when it is NOT the sample's reference blank
    # (the silent default) -- a second RECORD beside derived_provenance, kept in its own
    # field so the derivation reducers above never see it: their mixed-set sentence is
    # a claim about DLS-derived points and must stay one. Empty for the common case.
    blank_provenance: str = ''
    # Was the solvent blank MEASURED at every angle, as the canonical method subtracts
    # it (Seery et al. 1989 Eq. 2, p. 1200)? False when the series had no c = 0
    # measurement and the user confirmed a run anyway. WHICH of the two blankless cases
    # happened -- a blank computed from a typed 90 deg intensity, or no subtraction at
    # all -- is carried by `blank_provenance`'s sentence, not by a third state here.
    # Why it gates every verdict INCLUDING the sizes, unlike the scale flags: see
    # the class docstring. Defaulted True, so a direct engine caller that says nothing
    # is read as having measured it (`dn_dc_supplied`'s not-a-verdict direction).
    blank_measured: bool = True
    # True on a per-mode clone the Sedlák partition builds (`mode_partition.partition_rayleigh`):
    # dR is then one mode's share of the excess intensity, and every fit built on it carries
    # the flag forward so the mode-resolved values are named as such (invariant 7).
    mode_resolved: bool = False
    # False when a calibration constant was applied with the calibration standard's
    # refractive index blank, so `calibrated` is False for that cause alone (the scale gates
    # name it `no_standard_index`). True otherwise, an absent k_c included: the index
    # corrects a calibration, so without one the scale is arbitrary whatever the index is.
    standard_index_known: bool = True
    # On a per-mode clone (`mode_partition.partition_rayleigh`): that mode's counts over
    # the points its share was built on; None on any other series. A fit that reads them
    # names and folds them through `mode_point_notes`.
    mode_counts: Optional[ModePointCounts] = None
    # The three gates above as precondition notes (`scale_notes`), for a surface that shows
    # this series itself: no calibration and an unmeasured blank are about dR and the
    # ordinate, no usable dn/dc about the ordinate alone. Minted by
    # `compute_excess_rayleigh_ratio` from the flags they restate; a clone (`replace` of
    # its arrays) keeps both. The fits built on this series mint their own.
    notes: Tuple[Note, ...] = ()
    # Per point, sorted like the arrays above: the relative standard error of the excess
    # intensity I - I_blank from the runs averaged into the point, the standard error of the
    # sample's mean intensity over its excess intensity: the sample's run-to-run scatter
    # alone, the solvent reference's standard error not read. To first order it is the
    # relative standard error of Kc/dR the sample's runs show. NaN at a point that carries none
    # (a single run, or runs that agree exactly), and where the excess or the quotient is not
    # finite and positive; None when the series carries no replicate record. A per-mode clone
    # carries None: one mode's share does not have the total's precision.
    excess_relative_se: Optional[np.ndarray] = None
    # Per point, the number of runs averaged into it (1 for a single run); None with the
    # field above.
    replicate_counts: Optional[np.ndarray] = None
    # The concentration the ordinate was formed with, by the one rule `_concentration_used`:
    # the one entered, or the placeholder. Guinier's Mw and the zero-concentration guards
    # read it back (`_used_concentration`). Derived from `concentration_g_per_mL`, never
    # passed, so a `replace` clone recomputes it from the concentration it carries.
    concentration_used_g_per_mL: float = field(init=False,
                                               default=PLACEHOLDER_CONCENTRATION_G_PER_ML)
    # `dn_dc_supplied`'s sibling for the concentration (the class docstring): False when
    # none was entered. Derived with the value above; True for every entered concentration.
    concentration_supplied: bool = field(init=False, default=True)

    def __post_init__(self) -> None:
        self.concentration_used_g_per_mL = _concentration_used(self.concentration_g_per_mL)
        self.concentration_supplied = self.concentration_g_per_mL is not None


# ===========================================================================
# Calibration: one unified model (compute our own k_c; never trust vendor values)
# ===========================================================================

def compute_calibration_constant(
    calibrant_intensity: float,
    calibrant_angle_deg: float,
    standard_rayleigh_ratio: float,
    dark_count_rate: float = 0.0,
) -> float:
    """Compute the calibration constant k_c from a single calibrant measurement.

    The instrument is calibrated by measuring a standard liquid (usually toluene)
    of known Rayleigh ratio, typically once at 90 deg. The constant that converts
    measured intensity to absolute Rayleigh ratio is

        k_c = R_standard / (I_calibrant_net * sin(theta_cal))

    where I_calibrant_net is dark-subtracted. (At 90 deg, sin = 1.) This single
    value is then used for every sample, regardless of which instrument produced
    the data -- one calibration model for all sources. Vendor-stored calibration
    constants are never used; compute your own here.

    The standard's Rayleigh ratio must be supplied in the SAME scattering geometry
    in which the calibrant was measured (e.g. R_VU for a no-analyzer instrument).
    Get it from physics.constants.rayleigh_ratio_toluene(wavelength, T, geometry).

    Parameters
    ----------
    calibrant_intensity : float
        Measured scattered intensity of the pure standard liquid.
    calibrant_angle_deg : float
        Angle at which the calibrant was measured (usually 90).
    standard_rayleigh_ratio : float
        Rayleigh ratio of the standard in cm^-1, in the measurement geometry.
    dark_count_rate : float
        Dark count subtracted from the calibrant intensity. Default 0.

    Returns
    -------
    float
        The calibration constant k_c (cm^-1 per unit intensity).

    Raises
    ------
    ValueError
        If the net intensity is not a positive finite number, or the calibrant angle is not
        strictly between 0 and 180 deg (where the sin-theta scattering-volume
        factor degenerates to zero).
    """
    I_net = calibrant_intensity - dark_count_rate
    if not (math.isfinite(I_net) and I_net > 0):
        raise ValueError(
            f"Net calibrant intensity must be a positive finite number, got {I_net} "
            f"(intensity {calibrant_intensity} - dark {dark_count_rate})."
        )
    # Guard on the angle directly, not on sin(theta): at exactly 180 deg
    # math.sin(math.radians(180)) is ~1.2e-16 (float round-off), not 0, so a
    # `sin <= 0` test would let the degenerate back-scatter geometry through.
    if not (0.0 < calibrant_angle_deg < 180.0):
        raise ValueError(
            f"calibrant_angle must be strictly between 0 and 180 deg (the "
            f"sin-theta factor degenerates to 0 at 0 and 180 deg), got "
            f"{calibrant_angle_deg} deg."
        )
    s = math.sin(math.radians(calibrant_angle_deg))
    return standard_rayleigh_ratio / (I_net * s)


def compute_excess_rayleigh_ratio(
    sample: SLSMeasurement,
    solvent_reference: SLSMeasurement,
    calibration_constant: Optional[float] = None,
    standard_refractive_index: Optional[float] = None,
    dark_count_rate: float = 0.0,
    transmittance: Optional[Sequence[float]] = None,
    derived_provenance: str = '',
    blank_provenance: str = '',
    blank_measured: bool = True,
) -> RayleighRatioResult:
    """Convert raw intensities to an excess Rayleigh ratio dR(theta).

    One unified pipeline for all data sources:
      1. dark-count subtraction:   I_net = I_raw - dark    (sample and solvent alike;
                                                            see below)
      2. solvent subtraction:      I_excess = I_net,sample - I_net,solvent
      3. volume correction:        x sin(theta)            (always; see below)
      4. absorbance correction:    / transmittance         (if transmittance given;
                                                            not reachable from the app)
      5. calibration:              x k_c x (n_s/n_cal)^2
    with dR(theta) = k_c * sin(theta) * I_excess * (n_s/n_cal)^2.

    The calibration constant k_c is the single unifying quantity. Compute it from
    a calibrant measurement with `compute_calibration_constant`, or pass a value
    you determined independently. A vendor-stored constant is NEVER used here.

    If `calibration_constant` is None, the analysis still runs but is flagged
    UNCALIBRATED: dR is placed on an arbitrary scale (k_c = 1). Scale-independent
    results (Rg; the calibration-free 2 A2 Mw) remain valid; Mw and absolute A2
    do not, and the downstream results say so. An absent or unusable dn/dc and an
    absent concentration are treated the same way (the sections after Raises).

    Parameters
    ----------
    sample : SLSMeasurement
        Solution at one concentration, or with none entered, across angles.
    solvent_reference : SLSMeasurement
        Pure-solvent measurement (concentration 0) at the SAME angles.
    calibration_constant : float, optional
        k_c (cm^-1 per unit intensity). None -> uncalibrated (flagged).
    standard_refractive_index : float, optional
        Refractive index of the calibration standard, for the (n_s/n_cal)^2
        correction -- a MANDATORY step of the calibration whenever the solvent
        differs from the standard (CLAUDE.md, "Physics that must be enforced in
        code"). If omitted the correction cannot be applied: the factor is 1, a note
        is recorded, and the result is flagged `calibrated=False` exactly as an
        absent k_c is -- the absolute scale is not established either way, so every
        Mw and absolute A2 built on it is flagged too (invariant 4: a missing required
        physical input fails the precondition; the value is still computed and
        reported, never withheld). With k_c applied, `standard_index_known` records
        that the index was the cause, and the scale gates name it.
    dark_count_rate : float
        Taken off the sample and the solvent reference alike (step 1), so it cancels
        against a measured blank; see "Where the dark count survives". Default 0.
    derived_provenance, blank_provenance : str
        Records carried onto the result for disclosure: how the sample intensities were
        obtained when not read from an instrument's static file, and which solvent blank
        was subtracted when it is not the sample's reference. Neither enters the
        arithmetic (see the `RayleighRatioResult` fields).
    blank_measured : bool
        False when the series had no measured c = 0 solvent blank and the run was
        confirmed anyway (a typed 90 deg blank, or none). Copied onto the result,
        never read here: the arithmetic is the same either way, and every fit built on
        the result flags all its outputs for it (`RayleighRatioResult` says why).
    transmittance : sequence of float, optional
        Per-angle ROUND-TRIP internal transmittance for absorbing samples: the fraction
        of light surviving the incident path into the scattering volume TIMES the
        fraction surviving the exit path at that angle. dR is divided by it ONCE, so
        the single number supplied per angle must already be that product. Omit for
        non-absorbing samples.

        **This is not a single-pass spectrophotometric reading.** A cuvette T measured
        straight through covers the incident leg only; supplying it here under-corrects
        by roughly the exit leg's own factor -- and the same quantity divides straight
        into Mw and A2 (below), so the error is not cosmetic. Whoever wires this up owns
        deriving the round-trip factor from the cell geometry.

        **Supported here, but not currently reachable from the application** -- no
        parser reads a transmittance and no GUI control supplies one, so nothing
        passes this today. Kept because it is a real correction and this program's
        target solvents include coloured deep eutectics. Forward-ready, in the sense
        `analyzer_geometry` is in core/workspace.py.

        For whoever wires it up, four things:

        (1) NO SOURCE OF RECORD. The correction is implemented here, but no
        primary-source reference is cited for it, so it is unverified: acquiring the
        authoritative reference is a prerequisite for wiring it up, not a follow-up.
        Do not reconstruct the correction from a plausible restatement.

        (2) Transmittance is a per-sample MEASURED quantity, so invariant 3 applies
        with full force. It must arrive as a user-supplied, provenance-tagged value
        through an explicit commit -- never defaulted, guessed, or derived from a
        solvent library. It multiplies straight into Mw and A2, which is exactly the
        rule dn/dc lives under, and for the same reason.

        (3) RANGE IS UNGUARDED. Physically 0 < T <= 1, but only the array's LENGTH is
        checked. `T = 0` yields `inf`, a negative T flips dR's sign, and a T > 1
        amplifies rather than corrects -- all silently, none flagged. A wire-up owes
        the value guard, not just the field.

        (4) KNOWN INCONSISTENCY, unreachable today: this array is indexed against the
        pipeline's ANGLE-SORTED arrays, while `intensities` is reordered to match
        (`s_order`). So a caller who lists angles out of ascending order and writes
        transmittance parallel to their own angle list gets it silently misapplied to
        the wrong angles. Give it in ascending-angle order; the remedy is to reorder it
        with `s_order`, like every sibling array.

    Returns
    -------
    RayleighRatioResult

    Raises
    ------
    ValueError
        If sample and solvent angles differ as the angle identity judges them
        (`same_angles`), or transmittance has the wrong length.

    The replicate record
    --------------------
    When the sample carries one (`SLSMeasurement.intensity_se` and `replicate_counts`),
    each point's standard error of the mean intensity is divided by its excess intensity
    I_excess of step 2, the excess dR is formed from, into `excess_relative_se`. Steps 3
    to 5 multiply the excess and its standard error by the same factors, so they cancel in
    the ratio. The solvent reference's own standard error is not read, so the field holds
    the sample's run-to-run scatter alone. A point gets NaN where it has no standard error,
    or where the excess or the ratio is not a finite positive number. The counts are copied;
    both arrays are sorted by angle like every other per-point array, and both are None when
    the sample carries no record.

    Where the dark count survives
    -----------------------------
    Step 1 takes the same scalar d off the sample and the solvent reference, so against
    a MEASURED blank it cancels in step 2 and I_excess does not depend on it. It
    survives only in k_c = R_std / ((I_cal - d) sin(theta_cal)), when k_c was computed
    with it (`compute_calibration_constant`): a constant scale on dR, so it moves Mw and
    absolute A2 and leaves Rg, the form-factor sizes and 2 A2 Mw as they are. When no
    blank was measured it survives in the excess as well, because the reference is
    built from it. A typed 90 deg blank is d + (I90 - d) / sin(theta)
    (`Controller._typed_blank_for`, app/controller_sls.py), which leaves d (1 - sin(theta)) in
    I_excess sin(theta); with no blank at all the reference is d at every angle, so the
    sample alone loses it, leaving -d sin(theta). Both terms are angle-dependent, so
    there d moves the angular shape of dR, and Rg with it, not only its scale.

    An absent dn/dc, and why K = 1 rather than a refusal
    ---------------------------------------------------
    `sample.dn_dc_mL_per_g` may be None -- for many real samples no increment exists
    (no measured value has ever been published for the polymer) or the quantity is not
    defined at all (particle dispersions). It enters only the optical constant K, which
    multiplies the WHOLE Kc/dR ordinate, so it cancels in every coefficient ratio: each
    Rg, the form-factor radii and axial ratio, and the calibration-free 2 A2 Mw are all
    unchanged by it. Guinier's Rg does not merely cancel it, it never sees it -- that fit
    reads dR, and dn/dc does not enter dR.

    So an absent dn/dc sets K = 1 and reports `dn_dc_supplied = False` plus a note, the
    same treatment an absent calibration constant gets. The alternative -- refusing, by
    leaving K undefined -- would make the ordinate all-NaN and kill every fit built on
    it, including the form-factor fits that the particle samples with no defined dn/dc
    are precisely the ones needing. The cost of K = 1 is one more reliability gate to
    carry, which is cheap; the cost of refusing is the analysis the user came for.

    The same path catches a dn/dc that is present but UNUSABLE. K is proportional to
    (dn/dc)^2 (and to n^2 and lambda^-4), so a perfectly legal finite nonzero increment
    can still underflow K to zero or overflow it to infinity -- dn/dc = 1e-160 alone
    gives K = 0.0 exactly, which would zero the whole ordinate and destroy Rg, a
    SCALE-FREE output, through a scale-only parameter. A predicate on dn/dc could not
    close that: the edge depends on n and lambda too, so it could be mis-sized three
    ways. Checking K itself closes all three with one computation, which is why the
    measurement's own entry guard rejects only the one value that is never a measurement
    (zero) and leaves the range question here.

    The resulting Mw is absurd by roughly seven orders of magnitude, and that is
    protective rather than dangerous: it is flagged, noted, and obviously wrong at a
    glance.

    An absent concentration, the same way
    -------------------------------------
    `sample.concentration_g_per_mL` may be None: not entered, which is never the blank
    (c = 0). c multiplies the ordinate Kc/dR and divides Guinier's dR(0), so it enters Mw
    and no size: Debye's and every form-factor size cancel it, and Guinier's slope never
    sees it. The ordinate is formed at `PLACEHOLDER_CONCENTRATION_G_PER_ML` (1 g/mL), the
    result records `concentration_supplied = False` and `concentration_used_g_per_mL`, and
    the Mw built on it is flagged, the treatment an absent dn/dc gets.

    Why step 3 is unconditional, and must stay that way
    --------------------------------------------------
    The sin(theta) here is STRUCTURALLY PAIRED with the one inside k_c:
    `compute_calibration_constant` returns R_std / (I_cal,net * sin(theta_cal)), so k_c
    already carries a 1 / sin(theta_cal). Skipping the multiplication here leaves that
    factor with nothing to cancel it; with it, dR recovers a known Rayleigh ratio
    whatever angle the calibrant was measured at.

    The damage of skipping it is quiet. Calibration is normally done at 90 deg, where
    sin = 1, so the k_c side looks innocent and the whole error lands on the sample side:
    dR wrong by a factor of sin(theta) at every angle except 90. That is ANGLE-DEPENDENT,
    so it corrupts the q^2 dependence -- **Rg** comes out wrong, not just Mw -- with
    nothing to flag it. A geometry that genuinely needs different treatment (flat cell,
    fibre optic) needs a designed calibration path of its own, not a boolean here.
    """
    if not same_angles(sample.angles_deg, solvent_reference.angles_deg):
        raise ValueError(
            "Sample and solvent_reference must be measured at the same angles."
        )

    s_order = np.argsort(sample.angles_deg)
    r_order = np.argsort(solvent_reference.angles_deg)
    angles = sample.angles_deg[s_order]
    I_sample = sample.intensities[s_order] - dark_count_rate
    I_solvent = solvent_reference.intensities[r_order] - dark_count_rate
    I_excess = I_sample - I_solvent

    # The replicate record, against the excess before steps 3 to 5 (the docstring). The
    # guard is on the ratio as well as the excess, so a quotient that underflows to zero
    # or overflows is NaN too: neither is a standard error.
    if sample.intensity_se is None:
        excess_relative_se = replicate_counts = None
    else:
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            rel = sample.intensity_se[s_order] / I_excess
        usable = (np.isfinite(I_excess) & (I_excess > 0)
                  & np.isfinite(rel) & (rel > 0))
        excess_relative_se = np.where(usable, rel, np.nan)
        replicate_counts = sample.replicate_counts[s_order]

    # Unconditional, and paired with the 1/sin(theta_cal) inside k_c -- see the
    # docstring. `sin_theta_applied` is therefore always True; it is retained rather than
    # dropped so the result-field family stays uniform.
    I_excess = I_excess * np.sin(np.radians(angles))
    sin_applied = True

    if transmittance is not None:
        t = np.asarray(transmittance, dtype=float)
        if t.shape != angles.shape:
            raise ValueError(
                f"transmittance must have one value per angle ({angles.size}), "
                f"got {t.size}."
            )
        I_excess = I_excess / t

    # Calibration constant (computed elsewhere) or uncalibrated fallback.
    note = ''
    if calibration_constant is None:
        k_c = 1.0
        calibrated = False
        note = ('UNCALIBRATED: no calibration constant supplied; dR is on an '
                'arbitrary scale. Mw and absolute A2 are unreliable; Rg and the '
                'calibration-free 2 A2 Mw remain valid.')
    else:
        k_c = float(calibration_constant)
        calibrated = True

    # (n_s/n_cal)^2 correction when the standard's refractive index is known.
    if standard_refractive_index is not None:
        ri_corr = refractive_index_correction(sample.solvent_refractive_index,
                                              standard_refractive_index)
    else:
        ri_corr = 1.0
        # No standard refractive index -> the (n_s/n_cal)^2 correction was genuinely
        # skipped: a missing REQUIRED input of the calibration, so it drops `calibrated`
        # the way an absent k_c does (the one scale gate every downstream
        # mw_reliable/a2_reliable reads) -- flag, never withhold. Not gated on the
        # solvent's actual n ("is it toluene?"): without the standard's n we cannot know
        # whether the solvent matches it, and a hard-coded n would be a solvent-specific
        # magic number (invariants 3 & 4). k_c, when given, is still applied -- dR is
        # then as close as the inputs allow, and `k_c_used` records it.
        calibrated = False
        extra = (' NO STANDARD REFRACTIVE INDEX: the (n_s/n_cal)^2 correction could '
                 'not be applied, so the absolute scale of dR is not established and '
                 'Mw / absolute A2 are unreliable; supply standard_refractive_index '
                 '(Rg and the calibration-free 2 A2 Mw are unaffected).')
        note = (note + extra) if note else extra.strip()

    dR = k_c * I_excess * ri_corr   # cm^-1 (arbitrary scale if uncalibrated)

    # Optical constant, or the arbitrary-optical-scale fallback. Mirrors the k_c branch
    # above deliberately: an absent dn/dc and an absent calibration constant are the SAME
    # kind of absence -- an unknown positive factor on the whole Kc/dR ordinate -- and two
    # absences of one kind must not behave differently. K = 1 is a disclosed
    # scale placeholder, not a proposed physical value (invariant 3); see this function's
    # docstring for why the flag carries the caveat rather than a refusal.
    K = (None if sample.dn_dc_mL_per_g is None
         else optical_constant_K(sample.solvent_refractive_index,
                                 sample.dn_dc_mL_per_g, sample.wavelength_nm))
    # Guard the RESULT, not the input: K goes as (dn/dc)^2, n^2 and lambda^-4, so a legal,
    # finite, nonzero dn/dc can still drive it to 0 or inf. An unusable K is then treated
    # exactly as an absent one -- the optical scale is unknown either way -- and the note
    # `dn_dc_supplied` covers both, and every user-facing surface says "no USABLE dn/dc"
    # rather than "no dn/dc" so the sentence is true either way -- a supplied increment
    # that collapses K is not a usable one. The note below records which of the two it
    # was, for a reader of the result object; it is not a display surface.
    # See this function's docstring for why the check is on K rather than on dn/dc.
    if K is None or not (math.isfinite(K) and K > 0):
        collapsed = K is not None
        K = 1.0
        dn_dc_supplied = False
        extra_dn_dc = (
            (' UNUSABLE dn/dc: the supplied refractive-index increment gives an optical '
             'constant K that is not a usable positive number (it underflowed to zero or '
             'overflowed), so K was set to 1.'
             if collapsed else
             ' NO dn/dc SUPPLIED: the optical constant K was set to 1,')
            + ' Kc/dR is therefore on an arbitrary optical scale: Mw and absolute A2 are '
              'unreliable, while Rg, the form-factor sizes and the calibration-free '
              '2 A2 Mw remain valid.')
        note = (note + extra_dn_dc) if note else extra_dn_dc.strip()
    else:
        dn_dc_supplied = True
    # The concentration as given is recorded; the ordinate reads the one the result records
    # as used (`_concentration_used`), the placeholder when none was entered.
    c = sample.concentration_g_per_mL
    c_used = _concentration_used(c)
    if c is None:
        extra_c = (' NO CONCENTRATION ENTERED: the ordinate uses c = '
                   f'{PLACEHOLDER_CONCENTRATION_G_PER_ML:g} g/mL, so Kc/dR is on an '
                   'arbitrary concentration scale: Mw is unreliable, while Rg and the '
                   'form-factor sizes remain valid.')
        note = (note + extra_c) if note else extra_c.strip()
    with np.errstate(divide='ignore', invalid='ignore'):
        kc_over_dR = np.where(np.isfinite(dR) & (dR != 0), K * c_used / dR, np.nan)

    q = np.array([
        scattering_vector_q(float(a), sample.wavelength_nm,
                            sample.solvent_refractive_index)
        for a in angles
    ], dtype=float)

    result = RayleighRatioResult(
        concentration_g_per_mL=c,
        temperature_K=sample.temperature_K,
        wavelength_nm=sample.wavelength_nm,
        solvent_refractive_index=sample.solvent_refractive_index,
        dn_dc_mL_per_g=sample.dn_dc_mL_per_g,
        angles_deg=angles,
        q_nm_inv=q,
        q2_nm2=q ** 2,
        excess_rayleigh_cm_inv=dR,
        kc_over_dR_mol_per_g=kc_over_dR,
        optical_constant_K=K,
        calibrated=calibrated,
        dn_dc_supplied=dn_dc_supplied,
        k_c_used=k_c,
        ri_correction=ri_corr,
        dark_count_subtracted=float(dark_count_rate),
        sin_theta_applied=sin_applied,
        calibration_detail=note,
        derived_provenance=str(derived_provenance or ''),
        blank_provenance=str(blank_provenance or ''),
        # Copied through, never read here: this function's arithmetic is identical
        # whichever way the blank was obtained, which is the point -- a typed blank
        # arrives as an ordinary SLSMeasurement and the pipeline gains no branch.
        blank_measured=bool(blank_measured),
        standard_index_known=not (calibration_constant is not None
                                  and standard_refractive_index is None),
        excess_relative_se=excess_relative_se,
        replicate_counts=replicate_counts,
    )
    # The ordinate Kc/dR carries every scale, as an Mw does (the calibration, dn/dc and
    # the concentration); dR the calibration alone.
    return replace(result, notes=scale_notes(result, mw=('kc_over_dR_mol_per_g',),
                                             excess=('excess_rayleigh_cm_inv',)))


# ===========================================================================
# Single-concentration and single-angle (apparent) analyses
# ===========================================================================
#
# These operate on one concentration. They yield APPARENT quantities -- not
# extrapolated to infinite dilution -- and every result says so explicitly, so an
# apparent Mw is never mistaken for the thermodynamic Mw.


# The largest q*Rg at which a small-qRg angular expansion is read as holding: the default of
# every qRg regime verdict in the SLS family, one default for one physics condition, and the
# controller seeds each call per run from the one Setting (`settings.guinier_qrg_max`).
# The figure the cited source prints for the initial-slope Rg and for Guinier's law alike:
# qRg < 1 (Theory-and-Equations-Guide §4.4, §4.6). A general criterion (invariant 4).
QRG_MAX_VALID_DEFAULT = 1.0


@dataclass
class DebyeResult:
    """Single-concentration Debye/Guinier analysis: Kc/dR vs q^2.

    All quantities are APPARENT (at this finite concentration): the intercept is
    1/Mw + 2 A2 c, not 1/Mw. Rg is the apparent radius of gyration. A full Zimm or
    Berry analysis over several concentrations is needed for thermodynamic values.

    `notes` holds every note of the fit as `core.notes.Note` (its precondition failures and
    its records), as on every SLS fit result below.
    """
    concentration_g_per_mL: Optional[float]   # as given; None -> not entered
    q2_nm2: np.ndarray
    kc_over_dR: np.ndarray
    # linear fit  Kc/dR = intercept + slope * q^2
    intercept_mol_per_g: float        # = 1/Mw_app + 2 A2 c
    slope: float                      # = (1/Mw)(Rg^2/3) at this c
    mw_apparent_g_per_mol: float      # 1 / intercept
    rg_apparent_nm: float             # sqrt(3 * slope / intercept)
    r_squared: float
    is_apparent: bool                 # always True here
    n_angles: int
    calibrated: bool                  # was the Rayleigh ratio calibrated?
    mw_reliable: bool                 # False if uncalibrated (Rg stays reliable)
    mw_apparent_se: Optional[float] = None   # statistical (regression) SEs --
    rg_apparent_se: Optional[float] = None   # statistical only: no systematic enters
    # The estimator behind a ± from the fit's scatter; recorded as passed and not consulted
    # for a ± from repeats, which `<f>_kind` names (`core.notes.se_basis`).
    se_estimator: str = 'hc3'
    # The points the line took, the count a ± from its scatter rests on; a ± from repeats
    # counts `n_replicates` (`core.notes.se_basis`). Two runs at one angle are two points
    # here and one angle in `n_angles`.
    n_points: int = 0
    # numerical-health of the linear design (Kc/dR vs q^2). well_conditioned=False ->
    # near-degenerate angles -> mw_reliable is suppressed (value still shown).
    well_conditioned: bool = True
    cond: float = float('nan')                # condition number of the design
    # The flag for the SIZE that every coefficient-ratio Rg carries (the shape
    # `mode_partition.AmplitudeGuinierResult` set): Rg^2 = 3*slope/intercept divides
    # by a fitted coefficient of the SAME near-singular solve `well_conditioned` judges,
    # so a degenerate design drops this flag and the size still reports; with no
    # extractable size (no real root at this intercept and ratio) the Rg is NaN and the
    # flag False. Scale-free: neither `calibrated` nor `dn_dc_supplied` enters it. It
    # also carries the qRg regime below, as the Zimm Rg's does.
    rg_reliable: bool = True
    # The qRg regime of the first-order angular term (`debye_analysis`), the
    # `ZimmBerryResult` shape: the largest fitted q times the apparent Rg, the limit it was
    # judged against (echoed), and whether it held -- False also when no Rg was extracted.
    # A measured qRg past the limit drops `mw_reliable` as well; no Rg does not.
    qrg_max: float = float('nan')
    qrg_max_valid: float = QRG_MAX_VALID_DEFAULT
    qrg_regime_valid: bool = True
    # Every note of the fit (preconditions and records), as Notes; the non-positive Kc/dR
    # drop is also emitted via warnings.warn, its message the note's export clause.
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult): False ->
    # no dn/dc was supplied, so K was 1 and Mw/A2 here are on an arbitrary optical
    # scale. The angular sizes are untouched -- K multiplies the whole Kc/dR ordinate
    # and cancels in every coefficient ratio.
    dn_dc_supplied: bool = True
    # The third scale (see RayleighRatioResult): False -> no concentration was entered,
    # so the ordinate was formed at the placeholder and Mw here is on an arbitrary
    # concentration scale. Rg is untouched -- c scales slope and intercept alike.
    concentration_supplied: bool = True
    # Carried forward from the Rayleigh result(s) this fit consumed, so a number
    # cannot be read without its origin whichever exporter writes it. A record; it
    # enters no computation. Empty for an ordinary loaded measurement.
    derived_provenance: str = ''
    # Which solvent blank the contributing points were referenced against, when
    # it is not the sample reference; copied from the Rayleigh result(s) exactly as
    # derived_provenance is, and exported beside it. '' for the common case.
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Carried from the Rayleigh result: True when it is one mode's share of the excess
    # intensity (RayleighRatioResult.mode_resolved), so the values here are mode-resolved.
    mode_resolved: bool = False
    # The basis of each ± (`core.notes.se_basis`): 'repeats' where the fitted points' repeats
    # are carried through the fit (`debye_analysis`), 'fit' where it is their scatter.
    mw_apparent_se_kind: str = 'fit'
    rg_apparent_se_kind: str = 'fit'     # the Rg ±'s basis, as the Mw ±'s
    # On a ± from repeats, the smallest count of runs over the fitted points; 1 otherwise.
    n_replicates: int = 1
    # On a ± from repeats, the largest count of runs over the fitted points; 1 otherwise.
    n_replicates_max: int = 1


@dataclass
class SingleAngleResult:
    """Single-angle, single-concentration apparent molecular weight.

    Mw_app = dR / (K c) at one angle and concentration -- no angular or
    concentration extrapolation. With no angular information there is no Rg, and
    the value still contains the form factor P(q) and the 2 A2 c term. Strictly an
    order-of-magnitude / apparent quantity.
    """
    concentration_g_per_mL: Optional[float]   # as given; None -> not entered
    angle_deg: float
    q2_nm2: float
    mw_apparent_g_per_mol: float
    is_apparent: bool                 # always True here
    calibrated: bool = True           # was the Rayleigh ratio calibrated?
    mw_reliable: bool = True          # False if uncalibrated (Mw_app on an arbitrary scale)
    # numerical-health of the 1/y reciprocal (no design matrix here): a subnormal
    # divisor y = Kc/dR loses catastrophic precision in 1/y -> mw_reliable suppressed.
    well_conditioned: bool = True
    cond: float = float('nan')                # NaN: no design matrix for a single datum
    # Every note of the fit, as Notes (this method has no drop/warn site of its own, so
    # only preconditions land here). See DebyeResult.notes.
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult): False ->
    # no dn/dc was supplied, so K was 1 and Mw/A2 here are on an arbitrary optical
    # scale. The angular sizes are untouched -- K multiplies the whole Kc/dR ordinate
    # and cancels in every coefficient ratio.
    dn_dc_supplied: bool = True
    # The third scale (see DebyeResult.concentration_supplied): Mw_app = dR/(K c) reads c.
    concentration_supplied: bool = True
    # Carried forward from the Rayleigh result(s) this fit consumed, so a number
    # cannot be read without its origin whichever exporter writes it. A record; it
    # enters no computation. Empty for an ordinary loaded measurement.
    derived_provenance: str = ''
    # Which solvent blank the contributing points were referenced against, when
    # it is not the sample reference; copied from the Rayleigh result(s) exactly as
    # derived_provenance is, and exported beside it. '' for the common case.
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Statistical only (no systematic enters): |Mw_app| times the point's relative standard
    # error of its excess, where the point is a mean of two runs or more with a standard
    # error; None otherwise, named by a `no_pm` note. No fit forms it, so no estimator.
    mw_apparent_se: Optional[float] = None
    mw_apparent_se_kind: str = 'repeats'   # its basis (`core.notes.se_basis`), its only one
    # The runs behind the point where it is a mean of two runs or more with a standard error,
    # the basis of a ± from repeats, whether or not that ± is reported (an excess that is not
    # finite withholds it); the smallest and the largest count alike (see
    # DebyeResult.n_replicates); 1 otherwise.
    n_replicates: int = 1
    n_replicates_max: int = 1


@dataclass
class GuinierResult:
    """Single-concentration Guinier analysis: ln(dR) vs q^2.

    The Guinier approximation dR(q) = dR(0) exp(-q^2 Rg^2 / 3) linearizes as
    ln(dR) = ln(dR(0)) - (Rg^2/3) q^2, so a straight-line fit gives Rg from the
    SLOPE (Rg = sqrt(-3*slope)) and an apparent Mw from the INTERCEPT
    (dR(0) = K c Mw). Like Debye, Rg is scale-independent -- it comes from the
    slope of a log-intensity plot, so it is reliable even when the run is
    uncalibrated; only the intercept-derived Mw needs calibration.

    Valid only in the Guinier regime, q*Rg < 1 by default (`QRG_MAX_VALID_DEFAULT`);
    `guinier_valid` flags this from
    the largest q used, against the limit echoed in `qrg_max_valid` (a per-run
    control seeded from Settings -- recorded on the result so every surface names the
    bound the verdict actually read). A False `guinier_valid` always drops `rg_reliable`
    and names itself in a precondition note (invariant 4). It drops `mw_reliable` only
    when qRg was MEASURED past the limit: the other cause of a False verdict is a qRg
    that could not be measured at all (a non-negative slope, so no Rg), and an unmeasured
    qRg never exceeded the bound the intercept's precondition names -- see
    `regime_ok_for_mw`. Both values are still reported either way. Single
    concentration -> the values are apparent.
    """
    concentration_g_per_mL: Optional[float]   # as given; None -> not entered
    q2_nm2: np.ndarray
    ln_excess_rayleigh: np.ndarray    # ln(dR) at the fitted angles
    slope: float                      # d ln(dR) / d q^2  (= -Rg^2/3), nm^2
    intercept: float                  # ln(dR(0))
    rg_nm: float                      # sqrt(-3*slope); nan if slope >= 0
    mw_apparent_g_per_mol: float      # exp(intercept) / (K c); nan if K or c <= 0
    qrg_max: float                    # q*Rg at the largest fitted angle
    guinier_valid: bool               # qrg_max <= qrg_max_valid
    r_squared: float
    n_angles: int
    is_apparent: bool                 # always True here
    calibrated: bool                  # was the Rayleigh ratio calibrated?
    mw_reliable: bool                 # False if uncalibrated (Rg stays reliable)
    rg_se: Optional[float] = None            # statistical (regression) SEs --
    mw_apparent_se: Optional[float] = None   # statistical only: no systematic enters
    # The estimator behind a ± from the fit's scatter; recorded as passed and not consulted
    # for a ± from repeats, which `<f>_kind` names (`core.notes.se_basis`).
    se_estimator: str = 'hc3'
    # The points the line took, a scatter ±'s count (see DebyeResult.n_points).
    n_points: int = 0
    # numerical-health of the linear design (ln(dR) vs q^2). well_conditioned=False ->
    # near-degenerate angles -> mw_reliable is suppressed (value still shown).
    well_conditioned: bool = True
    cond: float = float('nan')                # condition number of the design
    # The qRg limit `guinier_valid` was judged against -- echoed, as its sibling
    # `mode_partition.AmplitudeGuinierResult.qrg_max_valid` is, so a display can never
    # print a bound other than the one the predicate read (Settings seed it; the
    # default here matches `guinier_analysis`'s).
    qrg_max_valid: float = QRG_MAX_VALID_DEFAULT
    # The SIZE's own flag (see DebyeResult.rg_reliable): False on a degenerate
    # design, no extractable size, or a fit outside the Guinier regime -- the precondition
    # `guinier_valid` reports. Scale-free.
    rg_reliable: bool = True
    # Every note of the fit, as Notes -- the drop of angles whose excess Rayleigh ratio is
    # not positive (ln(dR) needs dR > 0) among them. See DebyeResult.notes.
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult): False ->
    # no dn/dc was supplied, so K was 1 and Mw/A2 here are on an arbitrary optical
    # scale. The angular sizes are untouched -- K multiplies the whole Kc/dR ordinate
    # and cancels in every coefficient ratio.
    dn_dc_supplied: bool = True
    # The third scale (see DebyeResult.concentration_supplied): Mw_app = dR(0)/(K c)
    # reads c; Rg, from the slope of ln dR, never does.
    concentration_supplied: bool = True
    # Carried forward from the Rayleigh result(s) this fit consumed, so a number
    # cannot be read without its origin whichever exporter writes it. A record; it
    # enters no computation. Empty for an ordinary loaded measurement.
    derived_provenance: str = ''
    # Which solvent blank the contributing points were referenced against, when
    # it is not the sample reference; copied from the Rayleigh result(s) exactly as
    # derived_provenance is, and exported beside it. '' for the common case.
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Carried from the Rayleigh result (see DebyeResult.mode_resolved).
    mode_resolved: bool = False
    # Each ±'s basis and the counts of runs behind it (see DebyeResult.mw_apparent_se_kind).
    rg_se_kind: str = 'fit'
    mw_apparent_se_kind: str = 'fit'
    n_replicates: int = 1                # see DebyeResult.n_replicates
    n_replicates_max: int = 1            # see DebyeResult.n_replicates_max


def _nonpositive_ordinate_note(n_drop: int, ordinate: str,
                               about: Tuple[str, ...] = ()) -> Note:
    """One note for every SLS arm that drops non-positive points.

    A negative excess Rayleigh ratio (hence a negative Kc/dR) is the ordinary
    signature of an over-subtracted solvent blank -- common at high angle in the
    low-contrast systems this program targets -- and no linear model here has a
    meaning for it: a solution cannot scatter less than its own solvent, and left in,
    such a point dominates the least-squares line. Every arm (Debye, Guinier, Zimm,
    Berry, the ladder, the calibration-free A2 and the three form-factor models) drops
    such points and records it on the result's `notes`, and via warnings.warn with the
    note's export clause as the message.
    """
    return Note('nonpositive_points_dropped', about,
                {'n': int(n_drop), 'ordinate': ordinate})


def _warn_note(note: Note, stacklevel: int) -> None:
    """Emit a note as a RuntimeWarning for a headless caller, its message the note's
    export clause, so the warning and the note keep one source."""
    warnings.warn(render(note, surface='export'), RuntimeWarning, stacklevel=stacklevel + 1)


def _drop_nonpositive_ordinate(label: str, design: _Design, notes: list) -> _Design:
    """Drop the non-positive Kc/dR points of a flattened design and disclose it -- the
    linear arms' rule applied to the form-factor arms, which fit the same ordinate:
    1/(Mw P(q)) + 2 A2 c has no meaning at or below zero either. Keep-both: the note on
    the result, the warning for a headless caller. Returns the design with every per-point
    array (q2, c, y, angle, rel_se, n_rep) cut to the surviving points."""
    y = design.y
    good = y > 0
    n_drop = int((~good).sum())
    if n_drop == 0:
        return design
    if not good.any():
        # Nothing would survive. An all-ZERO set (an underflowed ordinate) is handed on
        # whole so _ordinate_scale names the degeneracy; a set with a NEGATIVE point
        # would pass that guard (it reads |y|) and be fitted, so it is refused here,
        # naming the cause like the linear arms' post-drop refusals do.
        if not (y < 0).any():
            return design
        raise ValueError(
            f"{label} analysis: every one of the {n_drop} Kc/dR point(s) is "
            "non-positive; a solution cannot scatter less than its own solvent. "
            "Check the solvent blank."
        )
    note = _nonpositive_ordinate_note(n_drop, 'Kc/ΔR')
    notes.append(note)
    _warn_note(note, stacklevel=4)   # through _form_factor_inputs to the entry point's caller
    return design._replace(q2=design.q2[good], c=design.c[good], y=y[good],
                           angle=design.angle[good], rel_se=design.rel_se[good],
                           n_rep=design.n_rep[good])


def _shared_derived_provenance(rayleigh_results) -> str:
    """The derivation provenance the whole set agrees on, or a mixed-set statement and
    every distinct record.

    A fit's provenance describes every point that went into it, so one record is stated
    alone only when every contributing result carries the SAME one. Otherwise the set
    says it is mixed and then names every distinct record, joined, so each derived
    point's runs and its count-rate spread survive the pooling (the way
    `_shared_blank_provenance` names every blank). Two counts are needed and they answer
    different questions -- how many DISTINCT strings there are, and how many results
    CARRY one -- because deduplicating collapses the second.

    Takes a SEQUENCE only. A single result reads its own field directly at the call
    site -- one input shape, so there is no type test here to mis-size (an
    isinstance(RayleighRatioResult) test would let a duck-typed stand-in fall through
    into list()).
    """
    items = list(rayleigh_results)
    seen = {str(getattr(r, 'derived_provenance', '') or '') for r in items}
    seen.discard('')
    if not seen:
        return ''
    carried = sum(1 for r in items
                  if str(getattr(r, 'derived_provenance', '') or ''))
    if len(seen) == 1 and carried == len(items):
        return seen.pop()
    return '; '.join(('some points derived from DLS count rates', *sorted(seen)))


def _shared_blank_provenance(rayleigh_results) -> str:
    """Every distinct 'which solvent blank' record the set carries, joined; '' when
    every point used the sample's reference blank. No mixed-set sentence: a blank note
    names a file, and a fit over two blanks is described by naming both."""
    notes = sorted({str(getattr(r, 'blank_provenance', '') or '')
                    for r in rayleigh_results} - {''})
    return '; '.join(notes)


def _record_at(rayleigh_result, where) -> Tuple[np.ndarray, np.ndarray]:
    """A series' replicate record at the points `where` selects (a boolean mask or an index
    array over its per-angle arrays): each point's relative standard error of the excess
    (`excess_relative_se`) and the count of runs behind it (`replicate_counts`), NaN and 1
    where the series carries no record. Read defensively, so a hand-built stand-in without
    the two fields reads as a series of single runs."""
    rel = getattr(rayleigh_result, 'excess_relative_se', None)
    counts = getattr(rayleigh_result, 'replicate_counts', None)
    size = np.arange(np.size(rayleigh_result.angles_deg))[where].size
    return (np.full(size, np.nan) if rel is None else np.asarray(rel, dtype=float)[where],
            np.ones(size, dtype=int) if counts is None else np.asarray(counts, dtype=int)[where])


class _PointsBasis(NamedTuple):
    """What a fit's ± rests on (`_points_basis`), a straight line's or a form-factor fit's.
    `rel` is each fitted point's
    relative standard error of its excess intensity where the ± comes from the points'
    repeats, else None; `kind` the token every ± field's `<f>_kind` takes
    (`core.notes.se_basis`), 'repeats' or 'fit'; `n_min` and `n_max` the smallest and the
    largest count of runs over the fitted points, 1 and 1 on the fit's scatter."""
    rel: Optional[np.ndarray]
    kind: str
    n_min: int
    n_max: int


def _points_basis(rel, counts) -> _PointsBasis:
    """The basis of a fit's ± (a straight line's, or a sphere, coil or Mie fit's) from its
    fitted points' replicate record (`rel`,
    `counts`, cut by the very selection, sort and drop that cut the points): the points' own
    standard errors carried through the fit where every point is a mean of two runs or more
    with a finite, positive one (`uncertainty.points_carry_measured_se`, the one home of that
    precondition), else the scatter of the points about the fit; anything else takes the
    scatter with no rule of its own. `counts` holds one entry per fitted point and is not
    empty: each caller asks after its own refusals, and the smallest of no counts raises."""
    if unc.points_carry_measured_se(rel, counts):
        counts = np.asarray(counts)
        return _PointsBasis(np.asarray(rel, dtype=float), 'repeats',
                            int(counts.min()), int(counts.max()))
    return _PointsBasis(None, 'fit', 1, 1)


def debye_analysis(rayleigh_result: RayleighRatioResult,
                   estimator: str = 'hc3',
                   cond_limit: float = unc.COND_LIMIT,
                   qrg_max_valid: float = QRG_MAX_VALID_DEFAULT) -> DebyeResult:
    """Single-concentration Debye plot: linear fit of Kc/dR vs q^2.

    Gives the apparent molecular weight (from the intercept) and apparent radius
    of gyration (from the slope-to-intercept ratio) at one concentration. Results
    are flagged apparent: the intercept is 1/Mw + 2 A2 c, not 1/Mw.

    Inputs not prescribed by the source: the conditioning ceiling ``cond_limit`` (default
    ``COND_LIMIT``, a numerical-health bound), the two-angle minimum (the line's mathematical
    minimum), the drop of a non-positive Kc/dR (stated on ``notes``) and the weighting
    (equal weights on every retained point); prescribed: the qRg regime ``qrg_max_valid``
    reads (Russo et al. 2021, pp. 517-518; Takahashi et al. 2019, pp. 1045-1046).

    Where the ± comes from: where every fitted point is a mean of two runs or more with a
    standard error (the series' replicate record), from those standard errors carried
    through the unweighted line, u(Kc/dR) = (Kc/dR) r at each point, r the relative standard
    error of its excess (the covariance of an ordinary least-squares estimate under a known
    covariance of the points, Draper & Smith 1998, § 9.2, p. 224, and the law of propagation,
    JCGM 100:2008, § 5.1.2, Eq. 10; their use with a measured standard error at each point is
    this program's derivation), its basis 'repeats' with the counts (`n_replicates`,
    `n_replicates_max`); otherwise from the scatter of the points about the line ('fit').

    Parameters
    ----------
    rayleigh_result : RayleighRatioResult
        One concentration's calibrated data (>= 2 angles).
    estimator : str
        Covariance estimator behind a ± from the scatter, 'hc3' (default) or the opt-in
        classical 'ols' (invariant 8 clause A), not consulted for a ± from the repeats;
        recorded on the result as `se_estimator`.
    cond_limit : float
        Numerical-health ceiling for the design's (column-normalized) condition number
        (default `uncertainty.COND_LIMIT`); above it the fit is flagged near-degenerate
        and `mw_reliable` and `rg_reliable` drop (values still reported).
    qrg_max_valid : float
        Upper q*Rg for the first-order angular term the apparent Rg and Mw rest on, the
        same term the Zimm plot reads (default `QRG_MAX_VALID_DEFAULT`; the controller seeds
        it from the one Setting). Past it ``rg_reliable`` and ``mw_reliable`` drop and one
        ``qrg_above_limit`` note about both names the failed precondition: the sources put
        the size under qRg < 1 (Russo et al. 2021, pp. 517-518) and the molecular weight
        too, in the Rayleigh region Rgq < 1 (Takahashi et al. 2019, p. 1045; p. 1046 places
        the Zimm plot's M at Rgq << 1). A fit with no extractable Rg has no qRg to judge, so
        its Mw verdict is not touched by the limit.

    Returns
    -------
    DebyeResult

    Raises
    ------
    ValueError
        If fewer than two finite angles are available.
    """
    q2 = rayleigh_result.q2_nm2
    y = rayleigh_result.kc_over_dR_mol_per_g
    finite = np.isfinite(q2) & np.isfinite(y)
    # Finite AND positive: Kc/dR <= 0 means dR <= 0, an over-subtracted blank. Such a
    # point has no place in a 1/Mw + ... model and, left in, dominates the least-squares
    # line. Disclosed on `notes` + a warning, never a refusal (invariant 4 flag-not-refuse).
    good = finite & (y > 0)
    notes: list = []
    n_drop = int((finite & ~good).sum())
    if n_drop:
        drop = _nonpositive_ordinate_note(n_drop, 'Kc/ΔR')
        notes.append(drop)
        _warn_note(drop, stacklevel=2)
    q2, y = q2[good], y[good]
    # Angles are counted as the angle levels a regression on q^2 tells apart, as the
    # Zimm fit counts them, so two texts of one angle are one angle.
    n_ang = _resolved_angle_count(np.asarray(rayleigh_result.angles_deg)[good], q2)
    if n_ang < 2:
        raise ValueError(
            "Debye analysis needs at least two angles with a finite, positive Kc/dR. "
            "Check the solvent blank."
        )

    basis = _points_basis(*_record_at(rayleigh_result, good))
    # On the repeats' basis each ordinate's standard error is u(Kc/dR) = (Kc/dR) r, the
    # reciprocal of dR carrying its relative standard error r to first order.
    fit = unc.linear_fit(q2, y, estimator, cond_limit,   # cov order [intercept, slope]
                         point_sens=None if basis.rel is None else y * basis.rel)
    slope, intercept = fit.slope, fit.intercept
    r2 = fit.r_squared
    # The intercept's sign, the one predicate behind the Rg value, the Mw's ±, its
    # precondition and the no-Rg note's branch below.
    intercept_ok = finite_positive(intercept)

    # Mw_app = 1/intercept. The intercept (Kc/dR at q->0 = 1/Mw + 2 A2 c) is physically
    # positive; a noisy NON-POSITIVE one gives a negative Mw, which is reported with
    # `mw_reliable` False and the `intercept_nonpositive` note (invariant 4: the number the
    # formula gives is shown with its flag). The signed reciprocal is NaN only where it has
    # no finite value: a zero or non-finite intercept, or one whose reciprocal overflows.
    mw_app = 1.0 / unc.power_or_nan(intercept, 1)
    # Rg^2 = 3 * slope / intercept  (apparent). Also requires a PHYSICAL (positive)
    # intercept: with both slope and intercept negative, ratio>0 would otherwise report
    # an Rg extracted from a fit whose intercept was just judged unphysical (failing Mw)
    # — guard the whole ratio on the same intercept>0, not just ratio>0.
    ratio = (slope / intercept
             if (math.isfinite(intercept) and intercept != 0) else float('nan'))
    rg_app = (math.sqrt(3.0 * ratio)
              if (math.isfinite(ratio) and ratio > 0 and intercept_ok) else float('nan'))

    # Statistical SEs by first-order propagation through the (intercept, slope) cov, each
    # gated on the standard errors it reads: Mw the intercept's, Rg both coefficients'. The
    # fit's own word on each (`LinearFit.*_se_absent`, '' where it is reported) is the gate
    # and the reason in one; Mw divides by the intercept, so takes no ± where it is not
    # positive; a propagation past the gates that still gives none keeps '', which the mint
    # rule names a value that is not finite (`no_pm_notes`).
    mw_se = rg_se = None
    mw_absent = 'intercept_nonpositive' if not intercept_ok else fit.intercept_se_absent
    if not mw_absent:
        mw_se = unc.se_or_none(unc.propagate(
            [-1.0 / unc.power_or_nan(intercept, 2), 0.0], fit.cov))
    rg_absent = fit.intercept_se_absent or fit.slope_se_absent
    if (not rg_absent
            and math.isfinite(rg_app) and rg_app > 0 and slope != 0 and intercept != 0):
        jac = [-rg_app / (2.0 * intercept), rg_app / (2.0 * slope)]
        rg_se = unc.se_or_none(unc.propagate(jac, fit.cov))

    # Numerical health of the Kc/dR-vs-q^2 design: a near-degenerate angle set makes
    # 1/intercept fragile even when calibrated and intercept>0 -> suppress mw_reliable
    # and carry the reason (value still shown; Rg from the slope-ratio stays reported).
    reasons = list(scale_notes(rayleigh_result, mw=('mw_apparent_g_per_mol',),
                               scale_free=('rg_apparent_nm',)))
    if not fit.well_conditioned:
        reasons.append(_ill_conditioned_note(
            fit.cond, cond_limit, ('mw_apparent_g_per_mol', 'rg_apparent_nm')))
    # The apparent Mw fails for its cause, the intercept, and is otherwise withheld for its
    # own non-finite reciprocal; the no-Rg note below names the size alone.
    if not intercept_ok:
        reasons.append(_non_positive_intercept_note(intercept, ('mw_apparent_g_per_mol',)))
    elif not math.isfinite(mw_app):
        reasons.append(Note('mw_not_finite', ('mw_apparent_g_per_mol',)))
    partition = mode_point_notes(rayleigh_result,
                                 about=('mw_apparent_g_per_mol', 'rg_apparent_nm'))
    reasons += partition
    if not (math.isfinite(rg_app) and rg_app > 0):
        # The size's own failed precondition, named (invariant 4): there is no Rg to
        # report -- the slope/intercept ratio is not positive (an angular dependence
        # inside the noise, or an over-corrected blank), or the intercept the ratio
        # divides by is not. Mw from the intercept is untouched by it.
        if intercept_ok:
            reasons.append(_no_rg_note(('rg_apparent_nm',), 'slope/intercept', ratio,
                                       'nm²', 'positive'))
        else:
            reasons.append(_no_rg_note(('rg_apparent_nm',), 'intercept', intercept,
                                       'mol/g', 'positive'))
    # The qRg regime over the points fitted, keyed as `zimm_analysis` keys it: a NaN qRg
    # (no Rg) is said above, and +inf falls on the flagging side (`not (qrg <= limit)`
    # reads an overflowed qRg as past the limit). `regime_valid` is the size's verdict,
    # False with no Rg as well; `regime_failed` is a MEASURED qRg past the limit, the one
    # predicate behind the note and the Mw's verdict alike, since no Rg is no failed
    # precondition of the intercept.
    qrg_max = (float(math.sqrt(float(np.max(q2))) * rg_app) if math.isfinite(rg_app)
               else float('nan'))
    regime_valid = bool(math.isfinite(qrg_max) and qrg_max <= qrg_max_valid)
    regime_failed = (not math.isnan(qrg_max)) and not (qrg_max <= qrg_max_valid)
    if regime_failed:
        reasons.append(_qrg_regime_note(('rg_apparent_nm', 'mw_apparent_g_per_mol'),
                                        qrg_max, qrg_max_valid, 'Debye'))
    notes += reasons
    notes += no_pm_notes(('mw_apparent_se', mw_app, mw_se, mw_absent),
                         ('rg_apparent_se', rg_app, rg_se, rg_absent))
    # The blank gate, read defensively like the provenance records beside it, so a
    # hand-built stand-in without this field reads as measured.
    blank_ok = bool(getattr(rayleigh_result, 'blank_measured', True))
    c_ok = bool(getattr(rayleigh_result, 'concentration_supplied', True))

    return DebyeResult(
        concentration_g_per_mL=rayleigh_result.concentration_g_per_mL,
        q2_nm2=q2, kc_over_dR=y,
        intercept_mol_per_g=float(intercept), slope=float(slope),
        mw_apparent_g_per_mol=float(mw_app), rg_apparent_nm=float(rg_app),
        r_squared=float(r2), is_apparent=True, n_angles=int(n_ang),
        calibrated=rayleigh_result.calibrated,
        dn_dc_supplied=rayleigh_result.dn_dc_supplied,
        concentration_supplied=c_ok,
        derived_provenance=str(getattr(rayleigh_result, 'derived_provenance', '') or ''),
        blank_provenance=str(getattr(rayleigh_result, 'blank_provenance', '') or ''),
        blank_measured=blank_ok,
        standard_index_known=bool(getattr(rayleigh_result, 'standard_index_known', True)),
        # intercept > 0 as well as calibrated: mw_app is reported at a non-positive
        # intercept above, the reciprocal's own number, so it must not read reliable there
        # (keeps the sign guard and the reliability flag consistent). well_conditioned adds
        # the numerical-degeneracy gate (invariant 4: scale-invariant, not a magnitude);
        # math.isfinite closes the float-overflow edge (consistent with Guinier/Zimm).
        # dn_dc_supplied and the concentration are the other SCALE gates (K = 1, c = 1 g/mL);
        # Rg, a slope/intercept ratio, takes none. A measured qRg past the limit fails the
        # intercept as it fails the slope.
        mw_reliable=compose_reliability(
            blank_measured=blank_ok, calibrated=rayleigh_result.calibrated,
            dn_dc_supplied=rayleigh_result.dn_dc_supplied, concentration_supplied=c_ok,
            well_conditioned=fit.well_conditioned, finite=(intercept, mw_app),
            method=(intercept > 0, not partition, not regime_failed)),
        # The size shares the design's conditioning verdict (it is a ratio of the same
        # two coefficients) but no scale gate; NaN'd sizes are not reliable. It
        # DOES take the blank gate: an absent or assumed blank is ADDITIVE, so it
        # survives the ratio the scales cancel in.
        rg_reliable=compose_reliability(
            blank_measured=blank_ok, well_conditioned=fit.well_conditioned,
            finite=(rg_app,), method=(rg_app > 0, regime_valid, not partition)),
        qrg_max=qrg_max, qrg_max_valid=float(qrg_max_valid),
        qrg_regime_valid=regime_valid,
        mw_apparent_se=mw_se, rg_apparent_se=rg_se,
        se_estimator=estimator, n_points=int(fit.n),
        well_conditioned=fit.well_conditioned, cond=fit.cond,
        notes=tuple(notes),
        mode_resolved=bool(getattr(rayleigh_result, 'mode_resolved', False)),
        mw_apparent_se_kind=basis.kind, rg_apparent_se_kind=basis.kind,
        n_replicates=basis.n_min, n_replicates_max=basis.n_max,
    )


def single_angle_mw(rayleigh_result: RayleighRatioResult, angle_deg: float) -> SingleAngleResult:
    """Apparent Mw from one angle of one concentration: Mw_app = dR/(Kc).

    No extrapolation in either angle or concentration. Use only as a rough check;
    the value contains both the form factor and the virial term.

    Its ± comes from the repeats of its one point alone: where the point is a mean of two
    runs or more with a standard error (the series' replicate record), |Mw_app| r, r the
    relative standard error of the point's excess, since Mw_app is linear in the excess
    (JCGM 100:2008, § 5.1.2, Eq. 10, for one input). No fit is made, so no estimator is
    read and no ± is formed from a scatter; any other point carries none, named by a
    ``no_pm`` note (one measurement, repeats that agree exactly, or a value that is not
    finite).

    Inputs not prescribed by the source: the measured standard error of the point's mean
    intensity in the place of its known uncertainty, the solvent blank taken as exact, and
    the precondition that the point is a mean of two runs or more
    (`analysis.uncertainty.points_carry_measured_se`).

    Parameters
    ----------
    rayleigh_result : RayleighRatioResult
    angle_deg : float
        Which measured angle to use: the first of the result's angles the angle identity
        calls this one (`angle_index`).

    Returns
    -------
    SingleAngleResult

    Raises
    ------
    ValueError
        If the angle is not present, or concentration is zero.
    """
    i = angle_index(rayleigh_result.angles_deg, angle_deg)
    if i is None:
        raise ValueError(
            f"angle {angle_deg} deg is not among the measured angles "
            f"{rayleigh_result.angles_deg.tolist()}."
        )
    c = rayleigh_result.concentration_g_per_mL
    # The blank is refused; a series with none entered is formed at the placeholder, so
    # the refusal reads the concentration the ordinate used, never the absence.
    if _used_concentration(rayleigh_result) == 0:
        raise ValueError("Cannot compute Mw at zero concentration.")
    y = rayleigh_result.kc_over_dR_mol_per_g[i]   # = K c / dR
    # Mw = 1/y is a molar mass only for a POSITIVE y (Kc/dR): a non-positive value
    # (over-subtracted solvent -> dR < 0) gives a negative Mw, reported with `mw_reliable`
    # False and the `kc_dr_nonpositive` note (the 1/coefficient sign rule, matching the
    # Zimm/Debye intercept>0 guards). The signed reciprocal is NaN only where it has no
    # finite value: a zero or non-finite y, or one whose reciprocal overflows.
    y_ok = bool(math.isfinite(y) and y > 0)   # Python bool (y is a numpy scalar; keep it native)
    mw_app = 1.0 / unc.power_or_nan(float(y), 1)
    # Numerical-health of the reciprocal (no design matrix for a single datum): a
    # SUBNORMAL divisor y (below the smallest normal float, ~2.2e-308 -- e.g. from an
    # extreme intensity scale) loses catastrophic precision in 1/y and yields a
    # huge-but-finite garbage Mw. This is a float-representation criterion, scale-
    # invariant, NOT a magnitude ceiling on Mw (invariant 4). Flag it and suppress
    # reliability while still showing the number.
    tiny = float(np.finfo(float).tiny)
    well_cond = bool(y_ok and y >= tiny and math.isfinite(mw_app))
    # Every not-well_cond branch carries a note (the "well_conditioned=False => note
    # present" contract the export/GUI surfacing relies on): a non-positive divisor
    # (over-subtracted solvent -> Mw undefined) vs. a subnormal divisor (finite but
    # numerically unreliable). A healthy result has only its scale notes, if any.
    notes = list(scale_notes(rayleigh_result, mw=('mw_apparent_g_per_mol',)))
    if well_cond:
        pass
    elif not y_ok:
        notes.append(Note('kc_dr_nonpositive', ('mw_apparent_g_per_mol',),
                          {'value': float(y), 'limit': 0.0}))
    else:
        notes.append(Note('subnormal_divisor', ('mw_apparent_g_per_mol',),
                          {'value': float(y), 'limit': tiny}))
    # The ± from the point's repeats: Mw_app is dR/(K c), linear in the excess, so its
    # relative standard error is the excess's r. A single run (or a series with no record)
    # has none, a mean whose repeats agree exactly has none, and over a non-positive excess r
    # is not a number; no fit is made here, so there is no scatter-based ± to fall back to.
    rel, counts = _record_at(rayleigh_result, [i])
    basis = _points_basis(rel, counts)
    mw_se = None
    if basis.rel is not None and y_ok:
        mw_absent = ''
        mw_se = unc.se_or_none(abs(mw_app) * float(basis.rel[0]))
    elif counts[0] < 2:
        mw_absent = 'one_measurement'
    else:
        mw_absent = 'repeats_agree' if y_ok else 'not_finite'
    notes += no_pm_notes(('mw_apparent_se', mw_app, mw_se, mw_absent))
    c_ok = bool(getattr(rayleigh_result, 'concentration_supplied', True))
    return SingleAngleResult(
        concentration_g_per_mL=c, angle_deg=float(rayleigh_result.angles_deg[i]),
        q2_nm2=float(rayleigh_result.q2_nm2[i]),
        mw_apparent_g_per_mol=float(mw_app), is_apparent=True,
        calibrated=rayleigh_result.calibrated,
        dn_dc_supplied=rayleigh_result.dn_dc_supplied,
        concentration_supplied=c_ok,
        derived_provenance=str(getattr(rayleigh_result, 'derived_provenance', '') or ''),
        blank_provenance=str(getattr(rayleigh_result, 'blank_provenance', '') or ''),
        blank_measured=bool(getattr(rayleigh_result, 'blank_measured', True)),
        standard_index_known=bool(getattr(rayleigh_result, 'standard_index_known', True)),
        # Mw_app = dR/(K c) here, so it is the one apparent quantity that consumes dn/dc
        # DIRECTLY rather than through a ratio -- there is no angular information for a
        # scale to cancel in. Every scale gate applies, the concentration's included, and
        # so does the blank gate: dR at this one angle still carries what the blank left.
        mw_reliable=compose_reliability(
            blank_measured=bool(getattr(rayleigh_result, 'blank_measured', True)),
            calibrated=rayleigh_result.calibrated,
            dn_dc_supplied=rayleigh_result.dn_dc_supplied, concentration_supplied=c_ok,
            well_conditioned=well_cond),
        well_conditioned=well_cond, notes=tuple(notes),
        mw_apparent_se=mw_se, n_replicates=basis.n_min, n_replicates_max=basis.n_max,
    )


def single_angle_ladder(
    rayleigh_results: Sequence[RayleighRatioResult],
    angle_deg: float,
    estimator: str = 'hc3',
    cond_limit: float = unc.COND_LIMIT,
) -> SingleAngleLadderResult:
    """Apparent Mw and A2 from a concentration series at ONE angle.
    (Theory-and-Equations-Guide, "One angle over a concentration series" -- the fixed-angle Debye plot)

    The classical Debye plot at fixed angle [Debye 1947, Eq. (5)]: a straight line
    Kc/dR_theta = 1/Mw_app + 2 A2_app c over the ladder, Mw from the intercept and
    A2 from the slope. This is the analysis a single-angle instrument -- or the
    Derived Intensity route, which materialises exactly one angle per
    concentration -- can reach; `zimm_analysis` needs two angles and refuses.

    Everything is APPARENT (invariant 7): there is no q -> 0 extrapolation, so the
    intercept is 1/(Mw P(q)) and the slope is angle-contingent. The method is Debye's
    own (1947). The fit is the shared `uncertainty.linear_fit`, and the Mw and 2 A2 Mw
    SEs are the delta method through the fitted covariance, the reciprocal of the
    intercept and the ratio slope/intercept; the A2 SE is the linear pass-through
    slope_se/2 of the same covariance.

    The covariance: where every fitted point is a mean of two runs or more with a standard
    error (the series' replicate record), those standard errors carried through the
    unweighted line, u(Kc/dR) = (Kc/dR) r at each point, r the relative standard error of its
    excess (Draper & Smith 1998, § 9.2, p. 224; JCGM 100:2008, § 5.1.2, Eq. 10; their use with
    a measured standard error at each point is this program's derivation), its basis
    'repeats' with the counts (`n_replicates`, `n_replicates_max`). Otherwise the scatter of
    the points about the line ('fit'), HC3 by default, on which basis both nonlinear SEs are
    Monte-Carlo-validated against the sampling SD on a short, high-leverage ladder, where
    each reads HC3's expected ratio for the design, wide of the spread by the leverage of so
    few points: about 1.4 and 1.6 on five concentrations, 1.7 and 2.0 on four, 2.4 on three
    (the Theory-and-Equations-Guide §6.1).

    Parameters
    ----------
    rayleigh_results
        One result per concentration (c = 0 entries are skipped, and a series with no
        concentration entered is left out, recorded by `series_without_concentration`);
        each must carry `angle_deg` among its angles to contribute.
    angle_deg
        The one angle to read the ordinate at, each series' point there found by the angle
        identity (`angle_index`). The result's `q2_nm2` is that level's (`level_q2`).
    estimator : str
        Covariance estimator behind a ± from the scatter, 'hc3' (default) or the opt-in
        classical 'ols' (invariant 8 clause A), not consulted for a ± from the repeats;
        recorded on the result as `se_estimator`.
    cond_limit : float
        Numerical-health ceiling for the [1, c] design's condition number (default
        `uncertainty.COND_LIMIT`); above it `mw_reliable`, `a2_reliable` and
        `two_a2_mw_reliable` drop (values still reported).

    Raises
    ------
    ValueError
        If fewer than two non-zero concentrations carry the angle, or dropping the
        non-positive Kc/dR points leaves fewer than two.

    Warns
    -----
    RuntimeWarning
        When a non-positive Kc/dR point is dropped before the fit.
    """
    pts = []
    n_without = 0
    for r in rayleigh_results:
        c = r.concentration_g_per_mL
        if c is None:
            # The line regresses on c, so a series without one is left out, never given
            # the placeholder, and counted when it had a point at this angle to give.
            n_without += _has_point_at(r, angle_deg, r.kc_over_dR_mol_per_g)
            continue
        if c == 0:
            continue
        i = angle_index(r.angles_deg, angle_deg)
        if i is None:
            continue
        # The point's replicate record rides in its tuple, so the sort and the drop below
        # cut it with the point.
        rel, counts = _record_at(r, [i])
        pts.append((float(c), float(r.kc_over_dR_mol_per_g[i]),
                    float(r.q2_nm2[i]), r, float(rel[0]), int(counts[0])))
    n_levels = int(_c_levels([p[0] for p in pts]).size)
    if n_levels < 2:
        raise ValueError(
            f"A single-angle ladder needs at least two non-zero concentrations "
            f"measured at {angle_deg} deg; found {n_levels}."
        )
    pts.sort(key=lambda t: t[0])
    conc = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    q2s = np.array([p[2] for p in pts])
    sources = [p[3] for p in pts]
    rel_se = np.array([p[4] for p in pts])
    n_rep = np.array([p[5] for p in pts], dtype=int)

    # Finite AND positive, the linear arms' rule: Kc/dR <= 0 is an over-subtracted
    # blank and has no place on a 1/Mw + 2 A2 c line. Disclosed, never a refusal,
    # unless nothing usable is left. A NON-finite point is the user's own mask
    # (masked_rayleigh writes NaN) and is dropped silently, exactly as Debye and
    # Guinier drop it: the note counts only the finite non-positive points, so it
    # never tells a user their mask is an over-subtracted blank.
    notes: list = _left_out_notes(n_without)
    finite = np.isfinite(y)
    good = finite & (y > 0)
    n_drop = int((finite & ~good).sum())
    if n_drop:
        drop = _nonpositive_ordinate_note(n_drop, 'Kc/ΔR')
        notes.append(drop)
        _warn_note(drop, stacklevel=2)
    if not good.all():
        conc, y, q2s = conc[good], y[good], q2s[good]
        rel_se, n_rep = rel_se[good], n_rep[good]
        sources = [src for src, keep in zip(sources, good, strict=True) if keep]
        n_levels = int(_c_levels(conc).size)
        if n_levels < 2:
            raise ValueError(
                "A single-angle ladder needs at least two concentrations with a "
                f"finite, positive Kc/dR at {angle_deg} deg; after dropping the masked "
                f"(non-finite) and non-positive points only {n_levels} remain. Check "
                "the mask and the solvent blank."
            )
    # The angle's q^2 as the FITTED points carry it (read after the drop, so it never
    # names a concentration that left the fit): the level's, the mean of theirs.
    q2 = level_q2(q2s)

    # On the repeats' basis each ordinate's standard error is u(Kc/dR) = (Kc/dR) r.
    basis = _points_basis(rel_se, n_rep)
    fit = unc.linear_fit(conc, y, estimator, cond_limit,   # cov order [intercept, slope]
                         point_sens=None if basis.rel is None else y * basis.rel)
    slope, intercept = fit.slope, fit.intercept

    # Mw_app = 1/intercept is a molar mass only for a PHYSICAL (positive) intercept -- the
    # same sign guard the Debye and Zimm intercepts carry; a noisy non-positive intercept
    # gives a negative Mw, reported and not reliable. The signed reciprocal is NaN only
    # where it has no finite value: a zero or non-finite intercept, or an overflow.
    intercept_ok = finite_positive(intercept)
    mw_app = 1.0 / unc.power_or_nan(intercept, 1)
    a2_app = slope / 2.0
    two_a2_mw = (float(slope / intercept)
                 if (math.isfinite(intercept) and intercept != 0) else float('nan'))

    # Each ± gated on the standard errors it reads, the fit's own word on each
    # (`LinearFit.*_se_absent`, '' where it is reported) the gate and the reason in one. Mw
    # and 2 A2 Mw divide by the intercept, so take no ± where it is not positive (the sign
    # guard of their values' verdicts); a propagation past the gates that still gives none
    # keeps '', which the mint rule names a value that is not finite (`no_pm_notes`).
    mw_se = a2_se = two_se = None
    mw_absent = 'intercept_nonpositive' if not intercept_ok else fit.intercept_se_absent
    if not mw_absent:
        # The reciprocal: d(1/a)/da = -1/a^2, through the covariance so the
        # (zero) slope entry is explicit -- the delta method, first order.
        mw_se = unc.se_or_none(unc.propagate(
            [-1.0 / unc.power_or_nan(intercept, 2), 0.0], fit.cov))
    # The ratio b/a reads both coefficients, so its ± is gated on both standard errors.
    two_absent = ('intercept_nonpositive' if not intercept_ok
                  else fit.intercept_se_absent or fit.slope_se_absent)
    if not two_absent:
        jac = [-slope / unc.power_or_nan(intercept, 2), 1.0 / intercept]
        two_se = unc.se_or_none(unc.propagate(jac, fit.cov))
    # A2 = slope/2: linear in one coefficient, so its SE is the pass-through, gated on the
    # slope's own standard error.
    a2_absent = fit.slope_se_absent
    if not a2_absent:
        a2_se = unc.se_or_none(fit.slope_se / 2.0)

    scaled = ('mw_apparent_g_per_mol', 'a2_apparent_mol_mL_per_g2')
    reasons = list(scale_notes(sources, mw=scaled[:1], a2=scaled[1:],
                               scale_free=('two_a2_mw',)))
    if not fit.well_conditioned:
        reasons.append(_ill_conditioned_note(fit.cond, cond_limit,
                                             scaled + ('two_a2_mw',)))
    if not intercept_ok:
        reasons.append(_non_positive_intercept_note(intercept, scaled + ('two_a2_mw',)))
    else:
        # A value withheld past the intercept's sign: its own reciprocal or ratio overflowed.
        if not math.isfinite(mw_app):
            reasons.append(Note('mw_not_finite', scaled[:1]))
        if not math.isfinite(two_a2_mw):
            reasons.append(Note('two_a2_mw_not_finite', ('two_a2_mw',)))
    if not math.isfinite(a2_app):
        reasons.append(Note('a2_not_finite', scaled[1:]))
    notes += reasons
    notes += no_pm_notes(('mw_apparent_se', mw_app, mw_se, mw_absent),
                         ('a2_apparent_se', a2_app, a2_se, a2_absent),
                         ('two_a2_mw_se', two_a2_mw, two_se, two_absent))
    all_calibrated = all(bool(getattr(r, 'calibrated', True)) for r in sources)
    all_dn_dc = all(bool(getattr(r, 'dn_dc_supplied', True)) for r in sources)
    all_blank = all(bool(getattr(r, 'blank_measured', True)) for r in sources)

    return SingleAngleLadderResult(
        angle_deg=float(angle_deg), q2_nm2=q2,
        concentrations_g_per_mL=conc, kc_over_dR=y,
        intercept_mol_per_g=float(intercept), slope=float(slope),
        mw_apparent_g_per_mol=float(mw_app),
        a2_apparent_mol_mL_per_g2=float(a2_app),
        two_a2_mw=two_a2_mw, r_squared=float(fit.r_squared),
        is_apparent=True, n_conc=int(_c_levels(conc).size),
        calibrated=all_calibrated, dn_dc_supplied=all_dn_dc,
        blank_measured=all_blank,
        standard_index_known=all(bool(getattr(r, 'standard_index_known', True))
                                 for r in sources),
        # Both SCALE gates (Kc/dR carries k_c through dR and K through dn/dc), the
        # blank gate, the sign guard, the design's health and finiteness -- the
        # ZimmBerryResult predicate, one angle down.
        mw_reliable=compose_reliability(
            blank_measured=all_blank, calibrated=all_calibrated, dn_dc_supplied=all_dn_dc,
            well_conditioned=fit.well_conditioned, finite=(mw_app,),
            method=(intercept_ok,)),
        a2_reliable=compose_reliability(
            blank_measured=all_blank, calibrated=all_calibrated, dn_dc_supplied=all_dn_dc,
            well_conditioned=fit.well_conditioned, finite=(a2_app,),
            method=(intercept_ok,)),
        # The product cancels both scales, but it is slope/INTERCEPT: the intercept's
        # sign is its precondition as much as Mw's (a negative intercept gave a
        # wrong-signed product flagged reliable), beside the design's health. The
        # blank gate DOES reach it -- an additive term survives the ratio.
        two_a2_mw_reliable=compose_reliability(
            blank_measured=all_blank, well_conditioned=fit.well_conditioned,
            finite=(two_a2_mw,), method=(intercept_ok,)),
        mw_apparent_se=mw_se, a2_apparent_se=a2_se, two_a2_mw_se=two_se,
        se_estimator=estimator, n_points=int(fit.n),
        well_conditioned=fit.well_conditioned, cond=fit.cond,
        notes=tuple(notes),
        derived_provenance=_shared_derived_provenance(sources),
        blank_provenance=_shared_blank_provenance(sources),
        mw_apparent_se_kind=basis.kind, a2_apparent_se_kind=basis.kind,
        two_a2_mw_se_kind=basis.kind,
        n_replicates=basis.n_min, n_replicates_max=basis.n_max,
    )


def guinier_analysis(rayleigh_result: RayleighRatioResult,
                     qrg_max_valid: float = QRG_MAX_VALID_DEFAULT,
                     estimator: str = 'hc3',
                     cond_limit: float = unc.COND_LIMIT) -> GuinierResult:
    """Single-concentration Guinier plot: linear fit of ln(dR) vs q^2.

    Fits ln(dR) = ln(dR(0)) - (Rg^2/3) q^2. Rg comes from the slope
    (Rg = sqrt(-3*slope)) and is scale-independent (reliable even uncalibrated);
    the apparent Mw comes from the intercept (dR(0) = K c Mw) and needs
    calibration. Only angles with a finite, POSITIVE excess Rayleigh ratio are
    used (ln requires dR > 0).

    The Guinier approximation is due to Guinier & Fournet (1955; originally
    Guinier 1939); Russo et al. (2021, Ch. 13, Guinier's law, Eq. 13.41) derive the
    plot, and Chu (1991, p. 18) prints the small-q expansion P = 1 - q^2 Rg^2/3 + ...
    it rests on, not the plot.

    Where the ± comes from: where every fitted point is a mean of two runs or more with a
    standard error (the series' replicate record), from those standard errors carried
    through the unweighted line, u(ln dR) = r at each point, r the relative standard error of
    its excess (Draper & Smith 1998, § 9.2, p. 224; JCGM 100:2008, § 5.1.2, Eq. 10; their use
    with a measured standard error at each point is this program's derivation), its basis
    'repeats' with the counts (`n_replicates`, `n_replicates_max`); otherwise from the
    scatter of the points about the line ('fit').

    Parameters
    ----------
    rayleigh_result : RayleighRatioResult
        One concentration's data (>= 2 angles with dR > 0).
    qrg_max_valid : float
        Upper q*Rg for the Guinier approximation (default `QRG_MAX_VALID_DEFAULT`, a
        general criterion, not system-specific). `guinier_valid` reflects this.
    estimator : str
        Covariance estimator behind a ± from the scatter, 'hc3' (default) or the opt-in
        classical 'ols' (invariant 8 clause A), not consulted for a ± from the repeats;
        recorded on the result as `se_estimator`.
    cond_limit : float
        Numerical-health ceiling for the ln(dR)-vs-q^2 design's condition number
        (default `uncertainty.COND_LIMIT`); above it `mw_reliable` and `rg_reliable`
        drop (values still reported).

    Returns
    -------
    GuinierResult

    Raises
    ------
    ValueError
        If fewer than two angles have a finite, positive excess Rayleigh ratio.
    """
    q2 = rayleigh_result.q2_nm2
    q = rayleigh_result.q_nm_inv
    dR = rayleigh_result.excess_rayleigh_cm_inv
    finite = np.isfinite(q2) & np.isfinite(dR)
    good = finite & (dR > 0)
    # The drop is disclosed, not silent: an over-subtracted blank can take several angles
    # out of the Rg fit, and nothing else would say so.
    notes: list = []
    n_drop = int((finite & ~good).sum())
    if n_drop:
        drop = _nonpositive_ordinate_note(n_drop, 'excess Rayleigh ratio')
        notes.append(drop)
        _warn_note(drop, stacklevel=2)
    q2g, qg, dRg = q2[good], q[good], dR[good]
    # Angles are counted as the angle levels a regression on q^2 tells apart, as the
    # Zimm fit counts them, so two texts of one angle are one angle.
    n_ang = _resolved_angle_count(np.asarray(rayleigh_result.angles_deg)[good], q2g)
    if n_ang < 2:
        raise ValueError(
            "Guinier analysis needs at least two angles with a finite, positive "
            "excess Rayleigh ratio (ln(dR) requires dR > 0). Check the solvent blank."
        )

    basis = _points_basis(*_record_at(rayleigh_result, good))
    y = np.log(dRg)
    # On the repeats' basis each ordinate's standard error is u(ln dR) = r, the relative
    # standard error of dR, to first order.
    fit = unc.linear_fit(q2g, y, estimator, cond_limit,  # cov order [intercept, slope]
                         point_sens=basis.rel)
    slope, intercept = fit.slope, fit.intercept
    r2 = fit.r_squared

    # Rg from the slope: slope = -Rg^2/3  (q^2 in nm^-2 -> Rg in nm).
    rg = math.sqrt(-3.0 * slope) if slope < 0 else float('nan')

    # A RISING profile flags no Mw: no SLS Mw verdict in this module gates on the slope --
    # Debye, Zimm/Berry and the form-factor fits all ask about the INTERCEPT -- so
    # flagging here would make Guinier the only one answering a question about the
    # trend. Its one note is the no-Rg precondition below, which carries the slope's
    # signed value (a rise and a flat profile read the same predicate).

    # Apparent Mw from the intercept: dR(0) = exp(intercept) = K c Mw. Use np.exp, which
    # SATURATES to +inf for a large intercept (>~709.78), where math.exp would raise a
    # bare OverflowError and crash the analysis. An infinite dR0 -> infinite Mw is then
    # caught by the math.isfinite gate on mw_reliable below.
    # The guard and the division read one value, the concentration the series' ordinate
    # was formed with (the placeholder when none was entered), so they cannot disagree.
    K = rayleigh_result.optical_constant_K
    c = rayleigh_result.concentration_g_per_mL
    c_used = _used_concentration(rayleigh_result)
    with np.errstate(over='ignore'):       # a large intercept saturates dR0 to +inf on purpose
        dR0 = float(np.exp(intercept))
    mw_app = (dR0 / (K * c_used)
              if (math.isfinite(K) and K > 0 and math.isfinite(c_used) and c_used > 0)
              else float('nan'))

    # Statistical SEs, each gated on the one standard error it reads: Rg from the slope
    # alone; Mw from the intercept alone (dMw/dint = Mw). The fit's own word on that
    # coefficient (`LinearFit.*_se_absent`) is the gate and the reason in one; a product
    # past the gate that still gives none keeps '', which the mint rule names a value that
    # is not finite (`no_pm_notes`).
    rg_se = mw_se = None
    rg_absent = fit.slope_se_absent
    if not rg_absent and math.isfinite(rg) and rg > 0:
        rg_se = unc.se_or_none((3.0 / (2.0 * rg)) * fit.slope_se)
    mw_absent = fit.intercept_se_absent
    if not mw_absent and math.isfinite(mw_app):
        mw_se = unc.se_or_none(abs(mw_app) * fit.intercept_se)

    qrg_max = float(qg.max() * rg) if math.isfinite(rg) else float('nan')
    valid = math.isfinite(qrg_max) and qrg_max <= qrg_max_valid

    # Numerical health of the ln(dR)-vs-q^2 design + a finiteness guard on Mw. Mw here
    # is exp(intercept)/(Kc): a large intercept (>~709) overflows to inf, so the flag
    # must require a finite Mw, as Debye's and Zimm's do. well_conditioned adds the
    # design gate.
    # A fit outside the Guinier regime is the second failed precondition, and it fails
    # for the whole line (slope AND intercept), so it names itself here and gates BOTH
    # flags below -- one wording, read by the SLS tab, the export and the Cross-Sample
    # candidate label alike. Joined with the conditioning note when both fire.
    reasons = list(scale_notes(rayleigh_result, mw=('mw_apparent_g_per_mol',),
                               scale_free=('rg_nm',)))
    if not fit.well_conditioned:
        reasons.append(_ill_conditioned_note(fit.cond, cond_limit,
                                             ('mw_apparent_g_per_mol', 'rg_nm')))
    if math.isfinite(qrg_max) and not valid:
        # Its own code, the Guinier limit: past it this fit's intercept Mw fails too, as
        # the Debye and Zimm intercepts fail past theirs (`qrg_above_limit`).
        reasons.append(Note('qrg_above_guinier_limit', ('rg_nm', 'mw_apparent_g_per_mol'),
                            {'qrg': float(qrg_max), 'limit': float(qrg_max_valid)}))
    elif not math.isfinite(qrg_max):
        # `valid` is also False when no Rg could be extracted, and that cause names
        # itself: the note states what the predicate READ -- a slope that is not
        # negative -- never why, since the same predicate matches a measurably RISING
        # profile too. The intercept Mw is not flagged for it: qRg could not be
        # measured, so the regime limit was never exceeded.
        reasons.append(_no_rg_note(('rg_nm',), 'slope', slope, 'nm²', 'negative'))
    # `valid` is False for two OPPOSITE reasons and only one is a failed precondition of
    # the INTERCEPT: a MEASURED qRg past the limit strains the parabola and biases it; a
    # NaN qRg means the angular dependence is unmeasurably small, the regime the form
    # assumes, so only the first flags the intercept Mw. Rg is withheld either way.
    # `isnan`, not `not isfinite`: +inf is a qRg past every limit -- the most strained
    # regime there is -- so it must fall on the FLAGGING side, the guard reading both
    # float tails (not constructible here, since an infinite qRg needs a non-finite
    # slope whose design fails `well_conditioned` first).
    regime_ok_for_mw = math.isnan(qrg_max) or bool(valid)
    # exp(intercept) saturates to inf past ~709.78, which withholds the apparent Mw.
    if not math.isfinite(mw_app):
        reasons.append(Note('mw_not_finite', ('mw_apparent_g_per_mol',)))
    partition = mode_point_notes(rayleigh_result, about=('mw_apparent_g_per_mol', 'rg_nm'))
    reasons += partition
    notes += reasons
    notes += no_pm_notes(('rg_se', rg, rg_se, rg_absent),
                         ('mw_apparent_se', mw_app, mw_se, mw_absent))
    blank_ok = bool(getattr(rayleigh_result, 'blank_measured', True))
    c_ok = bool(getattr(rayleigh_result, 'concentration_supplied', True))

    return GuinierResult(
        concentration_g_per_mL=c, q2_nm2=q2g, ln_excess_rayleigh=y,
        slope=float(slope), intercept=float(intercept), rg_nm=float(rg),
        mw_apparent_g_per_mol=float(mw_app), qrg_max=qrg_max,
        guinier_valid=bool(valid), r_squared=float(r2), n_angles=int(n_ang),
        is_apparent=True, calibrated=rayleigh_result.calibrated,
        dn_dc_supplied=rayleigh_result.dn_dc_supplied,
        concentration_supplied=c_ok,
        derived_provenance=str(getattr(rayleigh_result, 'derived_provenance', '') or ''),
        blank_provenance=str(getattr(rayleigh_result, 'blank_provenance', '') or ''),
        blank_measured=blank_ok,
        standard_index_known=bool(getattr(rayleigh_result, 'standard_index_known', True)),
        # Rg here comes from the SLOPE of ln(dR) vs q^2 and never touches K or c, so it
        # is bit-identical whether or not dn/dc or c was supplied. Only the intercept-derived
        # Mw = exp(intercept)/(K c) rides on those scales -- hence the scale gates
        # on mw_reliable and none on rg_reliable. `rg_reliable` carries the regime verdict
        # whole; `mw_reliable` carries only its MEASURED half (see `regime_ok_for_mw`) --
        # a qRg past the limit is a failed precondition of the intercept, an unmeasurable
        # qRg is not. Neither is a fit-quality score (invariant 4). `blank_ok` is the one
        # absence BOTH take: it is additive, so it bends the slope too.
        mw_reliable=compose_reliability(
            blank_measured=blank_ok, calibrated=rayleigh_result.calibrated,
            dn_dc_supplied=rayleigh_result.dn_dc_supplied, concentration_supplied=c_ok,
            well_conditioned=fit.well_conditioned, finite=(mw_app,),
            method=(regime_ok_for_mw, not partition)),
        rg_reliable=compose_reliability(
            blank_measured=blank_ok, well_conditioned=fit.well_conditioned,
            finite=(rg,), method=(rg > 0, valid, not partition)),
        qrg_max_valid=float(qrg_max_valid),
        rg_se=rg_se, mw_apparent_se=mw_se,
        se_estimator=estimator, n_points=int(fit.n),
        well_conditioned=fit.well_conditioned, cond=fit.cond,
        notes=tuple(notes),
        mode_resolved=bool(getattr(rayleigh_result, 'mode_resolved', False)),
        rg_se_kind=basis.kind, mw_apparent_se_kind=basis.kind,
        n_replicates=basis.n_min, n_replicates_max=basis.n_max,
    )


# ===========================================================================
# Full Zimm / Berry double extrapolation + calibration-free A2
# ===========================================================================
#
# Both models are linear in their parameters, so one multilinear regression -- on (1, q^2, c)
# for Zimm, on (1, q^2, c, q^2 c) for Berry -- resolves Mw, Rg and A2 together, the "global"
# fit. Model forms and inversions are on `zimm_analysis`; the derivations are in the
# Theory-and-Equations-Guide.


@dataclass
class ZimmBerryResult:
    """Thermodynamic Mw, Rg, and A2 from a Zimm or Berry double extrapolation."""
    method: str                       # 'zimm' or 'berry'
    mw_g_per_mol: float
    rg_nm: float                      # nan if the angular term is non-physical
    a2_mol_mL_per_g2: float
    # global multilinear fit  ord = a + b q^2 + d c  (ord = Kc/dR), or for Berry
    # sqrt(Kc/dR) = a' + b' q^2 + d' c + e' q^2 c -- the cross term is `coef_q2c` below
    coef_intercept: float             # a (or a')
    coef_q2: float                    # b (or b')
    coef_c: float                     # d (or d')
    r_squared: float
    n_points: int
    n_concentrations: int
    n_angles: int
    is_apparent: bool                 # False: thermodynamic (fully extrapolated)
    calibrated: bool                  # was the Rayleigh ratio calibrated?
    mw_reliable: bool                 # False if uncalibrated
    a2_reliable: bool                 # False if uncalibrated (absolute A2 needs Mw)
    # per-concentration q->0 intercepts (for the Zimm grid plot / cross-check)
    concentrations_g_per_mL: np.ndarray
    intercept_per_concentration: np.ndarray   # ordinate at q^2 -> 0, each c
    # per-angle c->0 intercepts, at each angle level's own q^2 (`level_q2`), in angle order
    q2_nm2: np.ndarray
    intercept_per_angle: np.ndarray           # ordinate at c -> 0, each angle
    # Berry's fitted q^2 c cross term e', free (see `zimm_analysis`). It vanishes on both
    # limit lines, so no reported quantity reads it. NaN for Zimm, and for a Berry fit whose
    # grid could not resolve it (the three-column fallback, disclosed on `notes`).
    coef_q2c: float = float('nan')
    # statistical (regression) standard errors, statistical only: no systematic
    # (calibration, dn/dc, the solvent index, the wavelength) enters them. None where none
    # is honest: too few points, a coefficient read with no standard error of its own, and
    # for Mw a non-positive intercept, which it divides by; each None beside its value is
    # named by a `no_pm` note.
    mw_se: Optional[float] = None
    rg_se: Optional[float] = None
    a2_se: Optional[float] = None
    # consistency cross-check: Mw from the two single-route extrapolations (the
    # q->0 intercepts extrapolated to c->0, and the c->0 intercepts to q->0) should
    # agree; extrapolation_agreement_rel is their relative difference. A route Mw is its
    # formula's number at a non-positive route intercept too (`route_intercept_nonpositive`
    # names it), None where it has none; the agreement is None unless both routes'
    # intercepts and Mws are positive.
    mw_from_c0_g_per_mol: Optional[float] = None
    mw_from_q0_g_per_mol: Optional[float] = None
    extrapolation_agreement_rel: Optional[float] = None
    # The estimator behind a ± from the fit's scatter; recorded as passed and not consulted
    # for a ± from repeats, which `<f>_kind` names (`core.notes.se_basis`).
    se_estimator: str = 'hc3'
    # numerical-health of the global design X = [1, q^2, c] (Berry: [1, q^2, c, q^2 c], or
    # the three columns after a fallback -- the design actually fitted). well_conditioned=
    # False -> near-degenerate (clustered angles / near-equal concentrations) ->
    # mw_reliable and a2_reliable are suppressed even when calibrated (value still shown).
    well_conditioned: bool = True
    cond: float = float('nan')                # condition number of the design
    # The SIZE's own flag (see DebyeResult.rg_reliable): Rg^2 = 3b/a (6b'/a')
    # is a ratio of two coefficients of the same near-singular solve, so it shares the
    # conditioning verdict and none of the scale gates. For Zimm it also carries the qRg
    # regime below; for Berry the regime is a qualifier. Value still reports.
    rg_reliable: bool = True
    # The qRg regime (`zimm_analysis`): the largest fitted q times the reported Rg, the
    # limit it was judged against (echoed, as `GuinierResult.qrg_max_valid` is), and
    # whether it held -- False also when no Rg was extracted, as `guinier_valid` is. A Zimm
    # fit past the limit names it in a precondition note and drops its Mw with its Rg; a
    # Berry fit holds no limit of its own, so its verdict is True wherever qRg(max) is finite
    # and a Berry Rg and Mw read past the Zimm limit are stated as a qualifier
    # (`core.notes.qualifiers`, `berry_past_zimm_limit`).
    qrg_max: float = float('nan')
    qrg_max_valid: float = QRG_MAX_VALID_DEFAULT
    qrg_regime_valid: bool = True
    # Every note of the fit, as Notes: its preconditions, the drop of non-positive Kc/dR
    # points (both methods; also emitted via warnings.warn, its message the note's export
    # clause), and a concentration or angle level whose grid intercept is a single ordinate
    # rather than a fit.
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult): False ->
    # no dn/dc was supplied, so K was 1 and Mw/A2 here are on an arbitrary optical
    # scale. The angular sizes are untouched -- K multiplies the whole Kc/dR ordinate
    # and cancels in every coefficient ratio.
    dn_dc_supplied: bool = True
    # Carried forward from the Rayleigh result(s) this fit consumed, so a number
    # cannot be read without its origin whichever exporter writes it. A record; it
    # enters no computation. Empty for an ordinary loaded measurement.
    derived_provenance: str = ''
    # Which solvent blank the contributing points were referenced against, when
    # it is not the sample reference; copied from the Rayleigh result(s) exactly as
    # derived_provenance is, and exported beside it. '' for the common case.
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Carried from the Rayleigh results: True when they are one mode's share of the excess
    # intensity (see DebyeResult.mode_resolved).
    mode_resolved: bool = False
    # Each ±'s basis and the counts of runs behind it (see DebyeResult.mw_apparent_se_kind).
    mw_se_kind: str = 'fit'
    rg_se_kind: str = 'fit'
    a2_se_kind: str = 'fit'
    n_replicates: int = 1                # see DebyeResult.n_replicates
    n_replicates_max: int = 1            # see DebyeResult.n_replicates_max


@dataclass
class CalibrationFreeA2Result:
    """A2 (times Mw) from intensity ratios alone -- no absolute calibration.

    Uses Y(c) = [I_excess(c_ref)/c_ref] / [I_excess(c)/c] at a fixed angle, which
    is linear in c with slope/intercept = 2 A2 Mw P(q), the product 2 A2 Mw at q -> 0
    (`calibration_free_a2`'s rearrangement). Because only intensity RATIOS
    enter, the optical constant and Rayleigh-ratio calibration cancel -- valuable
    when absolute calibration is uncertain (e.g. low-dn/dc systems). If Mw is
    supplied, A2 itself is returned.
    """
    angle_deg: float
    concentrations_g_per_mL: np.ndarray
    Y: np.ndarray
    slope: float
    intercept: float
    two_a2_mw: float                  # slope / intercept = 2 A2 Mw P(q), 2 A2 Mw at q -> 0  (mol*mL/g ... * g/mol)
    a2_mol_mL_per_g2: Optional[float] # if mw provided
    r_squared: float
    # These SEs are free of calibration/dn-dc systematics *by construction*:
    # 2*A2*Mw = slope/intercept is calibration- and dn/dc-independent (the point of
    # this estimator), so unlike the Zimm/Debye SEs there is no such systematic to exclude.
    # Neither is formed at a non-positive intercept, which both divide by; each None beside
    # its value is named by a `no_pm` note.
    two_a2_mw_se: Optional[float] = None   # statistical SE (slope/intercept covariance)
    a2_se: Optional[float] = None          # if mw provided (mw treated as exact)
    # The estimator behind a ± from the fit's scatter, as on DebyeResult.
    se_estimator: str = 'hc3'
    n_points: int = 0                      # points the Y-vs-c line took; a scatter ±'s count
    # numerical-health of the Y-vs-c design [1, c]: near-equal concentrations make it
    # near-collinear -> slope/intercept fragile. two_a2_mw_reliable is suppressed (value
    # still shown). There is no `calibrated` gate -- this estimator is calibration-free.
    well_conditioned: bool = True
    cond: float = float('nan')             # condition number of the design
    two_a2_mw_reliable: bool = True        # False if the design is ill-conditioned
    # The absolute A2's verdict: False where the product's design, blank or intercept
    # precondition failed, with or without an A2 formed, or where A2 itself is not finite
    # (a non-finite product reaches it only through A2); and where the Mw that divided the
    # product carries a failed check of its own, which only a caller holding that Mw's
    # record can say (the engine receives a number), adding the note.
    a2_reliable: bool = True
    # Every note of the fit, as Notes (e.g. dropped non-positive excess-Rayleigh points,
    # also emitted via warnings.warn, its message the note's export clause).
    notes: Tuple[Note, ...] = ()
    # APPARENT, always (invariant 7): Y(c) is formed at ONE finite angle, and there
    # slope/intercept = 2 A2 Mw P(q) -- the angle-contingent product, not its q -> 0
    # limit. Structural, like DebyeResult's; carried so the export and the
    # apparent/thermodynamic family gate can read it.
    is_apparent: bool = True
    # The provenance quartet every other fit built from RayleighRatioResults carries.
    # `calibrated` / `dn_dc_supplied` are RECORDS here, not gates: both scales
    # cancel in the ratio Y(c), which is the point of the estimator, so neither enters
    # `two_a2_mw_reliable`. They travel so a reader of the result knows what the inputs
    # were (an absolute A2 = product / 2Mw does NOT cancel them -- the controller decides
    # that with the sample's Mw). Aggregated over the contributing concentrations the
    # way `zimm_analysis` aggregates them.
    calibrated: bool = True
    dn_dc_supplied: bool = True
    # The THIRD absence, and the one that GATES `two_a2_mw_reliable` where the two above
    # only record. An unknown k_c and an absent dn/dc are MULTIPLICATIVE, so they divide
    # out of Y(c) = (Kc/dR) / (Kc/dR)_ref exactly -- that cancellation IS the estimator.
    # An unmeasured blank leaves an ADDITIVE term in each dR instead, which does not
    # cancel in a ratio: it biases slope and intercept differently, so the product is
    # wrong by an amount nothing here can bound. Normative home:
    # RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Where the intensities came from, and which solvent blank each concentration was
    # referenced against, when not an instrument reading against the sample reference.
    # These do NOT cancel in Y(c): a different blank moves every excess ratio, hence the
    # slope/intercept -- so a 2 A2 Mw cannot be read without them. Empty for the common
    # case; reduced by `_shared_derived_provenance` / `_shared_blank_provenance`.
    derived_provenance: str = ''
    blank_provenance: str = ''
    # Each ±'s basis and the counts of runs behind it (see DebyeResult.mw_apparent_se_kind).
    two_a2_mw_se_kind: str = 'fit'
    a2_se_kind: str = 'fit'
    n_replicates: int = 1                # see DebyeResult.n_replicates
    n_replicates_max: int = 1            # see DebyeResult.n_replicates_max


@dataclass
class SingleAngleLadderResult:
    """Single-angle concentration series -- the classical Debye plot at one angle.

    Kc/dR_theta = 1/Mw_app + 2 A2_app c over the ladder (Theory-and-Equations-Guide,
    "One angle over a concentration series", the fixed-angle form of the Debye
    intercept equation): Mw from the
    intercept, A2 from the slope. APPARENT, always (invariant 7): at one angle the
    q -> 0 extrapolation was never done, so the intercept is 1/(Mw P(q)) -- the
    apparent Mw is Mw P(q) <= Mw. A Zimm or Berry set over several angles is the
    route to the thermodynamic values.

    The calibration-free product 2 A2 Mw = slope/intercept is carried as well: it
    is what survives an uncalibrated run (CLAUDE.md, "Physics that must be enforced in
    code"), exactly as in the calibration-free construction, with the same
    reciprocal-tail caveat.
    """
    angle_deg: float
    q2_nm2: float
    concentrations_g_per_mL: np.ndarray
    kc_over_dR: np.ndarray
    # linear fit  Kc/dR = intercept + slope * c
    intercept_mol_per_g: float        # = 1/Mw_app
    slope: float                      # = 2 A2_app  (mol mL / g^2)
    mw_apparent_g_per_mol: float      # 1 / intercept
    a2_apparent_mol_mL_per_g2: float  # slope / 2
    two_a2_mw: float                  # slope / intercept, calibration-free
    r_squared: float
    is_apparent: bool                 # always True here
    n_conc: int                       # distinct concentrations (`_c_levels`); a repeat is a point
    calibrated: bool                  # was the Rayleigh ratio calibrated?
    mw_reliable: bool                 # False if uncalibrated / no dn/dc / degenerate
    # The absolute A2 needs both scales too -- and the line's intercept sign: a
    # non-positive 1/Mw is a failed model, A2's precondition as much as Mw's
    # (ZimmBerryResult.a2_reliable's rule; A2 = slope/2 is that same line's slope).
    a2_reliable: bool
    two_a2_mw_reliable: bool          # the product needs neither; design health only
    # Statistical (regression) SEs, statistical only (no systematic enters). The Mw SE
    # is a RECIPROCAL of the fitted intercept and the product's SE the RATIO
    # slope/intercept through the same covariance; on the scatter's basis both are
    # Monte-Carlo-validated, wide of the spread on a short ladder by HC3's expected ratio
    # (`single_angle_ladder`), and neither is formed at a non-positive intercept, which both
    # divide by. The A2 SE is the linear pass-through slope_se/2 and inherits the
    # covariance's validation. Each None beside its value is named by a `no_pm` note.
    mw_apparent_se: Optional[float] = None
    a2_apparent_se: Optional[float] = None
    two_a2_mw_se: Optional[float] = None
    # The estimator behind a ± from the fit's scatter; recorded as passed and not consulted
    # for a ± from repeats, which `<f>_kind` names (`core.notes.se_basis`).
    se_estimator: str = 'hc3'
    n_points: int = 0                         # points the line took, a scatter ±'s count (a repeat
    #                                           is a point here, one level in `n_conc`)
    # numerical health of the [1, c] design: near-equal concentrations -> fragile
    # 1/intercept -> mw_reliable / a2_reliable suppressed (value still shown).
    well_conditioned: bool = True
    cond: float = float('nan')                # condition number of the design
    # Every note of the fit, as Notes (its preconditions, the non-positive Kc/dR drop).
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult).
    dn_dc_supplied: bool = True
    # The provenance pair every fit built from RayleighRatioResults carries.
    derived_provenance: str = ''
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Each ±'s basis and the counts of runs behind it (see DebyeResult.mw_apparent_se_kind).
    mw_apparent_se_kind: str = 'fit'
    a2_apparent_se_kind: str = 'fit'
    two_a2_mw_se_kind: str = 'fit'
    n_replicates: int = 1                # see DebyeResult.n_replicates
    n_replicates_max: int = 1            # see DebyeResult.n_replicates_max


class _Design(NamedTuple):
    """The design a fit over several series assembles (`_collect_zimm_points`)."""
    q2: np.ndarray
    c: np.ndarray            # per point; NaN for a series with no concentration entered
    y: np.ndarray
    kept: list               # the series whose points entered: every flag and note reads it
    considered: list         # the input less the series left out: the records and optics
    n_without: int           # series without a concentration left out, each with a point
    angle: np.ndarray        # per point, degrees: the angle identity groups by it
    # Per point, from its series' `excess_relative_se` and `replicate_counts`: NaN and 1
    # where the series carries no replicate record.
    rel_se: np.ndarray
    n_rep: np.ndarray


def _has_shown_point(rayleigh_result) -> bool:
    """Whether a series offers a fit a point: at least one finite (q^2, Kc/dR) pair. A point
    the mask hid is NaN, and a series it hid whole is not handed in."""
    return bool(np.any(np.isfinite(rayleigh_result.q2_nm2)
                       & np.isfinite(rayleigh_result.kc_over_dR_mol_per_g)))


def _has_point_at(rayleigh_result, angle_deg: float, values) -> bool:
    """Whether a series offers a one-angle fit a point: a finite value of `values` at
    `angle_deg`, found by the angle identity (`angle_index`)."""
    i = angle_index(rayleigh_result.angles_deg, angle_deg)
    return i is not None and math.isfinite(float(values[i]))


def _collect_zimm_points(rayleigh_results: Sequence[RayleighRatioResult],
                         chosen: Optional[Sequence[int]] = None) -> _Design:
    """Flatten the series a fit reads into (q2, c, Kc/dR) arrays, with the series kept, the
    input less the series left out, and how many series without a concentration it left out
    that had a point to give (`_has_shown_point`).

    `chosen` is the load-order indices to read (`form_factor_series`). None reads every
    series with a finite concentration other than zero and leaves out every series with no
    concentration entered: a fit that regresses on c cannot place it, so it is never given
    the placeholder. Every aggregate a fit computes reads `kept`, so a left-out series'
    flags never gate it."""
    results = list(rayleigh_results)
    q2_all, c_all, y_all, angle_all, kept, left_out = [], [], [], [], [], set()
    rel_all, n_all = [], []
    for i, r in enumerate(results):
        conc = r.concentration_g_per_mL
        if chosen is not None and i not in chosen:
            # Not chosen: a series without a concentration, or one with a concentration and
            # no point when only series without one are shown. A blank is no series here.
            if conc is None or (math.isfinite(conc) and conc > 0):
                left_out.add(i)
            continue
        if chosen is None:
            if conc is None:
                left_out.add(i)
                continue
            if conc == 0:
                continue   # skip the solvent reference
            # The concentration is filtered alongside the two arrays, not assumed finite.
            # It is a scalar broadcast across the level, so a non-finite one drops the whole
            # level: it would otherwise reach the per-angle c->0 fit as a non-finite
            # ABSCISSA (np.polyfit raises there), and a NaN level survives np.unique while
            # matching no row, so `ordinate[m][0]` raised IndexError on an empty mask.
            if not math.isfinite(conc):
                continue
        good = np.isfinite(r.q2_nm2) & np.isfinite(r.kc_over_dR_mol_per_g)
        q2_all.append(r.q2_nm2[good])
        # A series without a concentration records the value as given, NaN, never the
        # placeholder its ordinate was formed with, so it counts no level (`_c_levels`).
        c_all.append(np.full(int(good.sum()), np.nan if conc is None else conc))
        y_all.append(r.kc_over_dR_mol_per_g[good])
        angle_all.append(np.asarray(r.angles_deg, dtype=float)[good])
        rel, counts = _record_at(r, good)
        rel_all.append(rel)
        n_all.append(counts)
        kept.append(r)
    if not q2_all:
        raise ValueError("No non-zero-concentration data to analyze.")
    n_without = sum(1 for i in left_out
                    if results[i].concentration_g_per_mL is None
                    and _has_shown_point(results[i]))
    return _Design(q2=np.concatenate(q2_all), c=np.concatenate(c_all),
                   y=np.concatenate(y_all), kept=kept,
                   considered=[r for i, r in enumerate(results) if i not in left_out],
                   n_without=int(n_without), angle=np.concatenate(angle_all),
                   rel_se=np.concatenate(rel_all), n_rep=np.concatenate(n_all))


def form_factor_series(concentrations: Sequence[Optional[float]],
                       shown: Sequence[bool]) -> Tuple[Tuple[int, ...], int]:
    """THE rule for the series a form-factor fit reads: (their load-order indices, the
    number of shown series without a concentration it leaves out).

    `concentrations` is each series' concentration in load order (None: not entered; 0:
    the blank) and `shown` whether it offers the fit a point (`_has_shown_point`).
      - A blank (c == 0) is never read and never counted, nor is a concentration that is
        not finite, which the design drops whole (`_collect_zimm_points`).
      - With a series above the blank shown, the fit reads every series with an entered
        concentration above zero (two or more make it thermodynamic) and leaves out every
        shown series without one, which a regression on c cannot place.
      - With none of those shown, it reads the first shown series without a concentration
        in load order (apparent, on an arbitrary concentration scale) and leaves out the
        other shown ones: pooling unknown concentrations would mix their ordinate scales.
      - With neither shown, it reads the series with an entered concentration, which offer
        no point, so the fit refuses as on any input with nothing to fit.
    Public because the SLS fit roster (`app/fit_requirements.py`) asks it too, so the greyed
    state and the fit choose one way."""
    entered = tuple(i for i, c in enumerate(concentrations)
                    if c is not None and math.isfinite(c) and c > 0)
    unentered = [i for i, (c, s) in enumerate(zip(concentrations, shown, strict=True))
                 if c is None and s]
    if any(shown[i] for i in entered) or not unentered:
        return entered, len(unentered)
    return (unentered[0],), len(unentered) - 1


def _angle_identities(angles_deg) -> np.ndarray:
    """Each angle of `angles_deg` (degrees) in its identity form, `round_angle_for_identity`."""
    return np.array([round_angle_for_identity(float(a)) for a in np.ravel(angles_deg)],
                    dtype=float)


def angle_levels(angles_deg) -> np.ndarray:
    """The distinct angles (degrees) of a flattened design, sorted, one level per bucket of
    `core.data_models.round_angle_for_identity`, the one angle identity: one angle measured
    at several concentrations is one level whatever q^2 each series carries there, its
    solvent index taken at its own temperature or as it states it. Public because the SLS
    fit roster (`app/fit_requirements.py`) counts a sample's angles with it, so the roster
    and the fits count one way."""
    return np.unique(_angle_identities(angles_deg))


def _at_angle_level(angles_deg, level: float) -> np.ndarray:
    """The points of `angles_deg` at one level of `angle_levels`, matched by identity, never
    by `==` or a tolerance."""
    return _angle_identities(angles_deg) == round_angle_for_identity(float(level))


def angle_index(angles_deg, angle_deg: float) -> Optional[int]:
    """The index of the first of `angles_deg` at the angle `angle_deg` names, as the angle
    identity judges them (`_at_angle_level`); None when none is. THE point a one-angle fit
    reads, and the one the SLS fit roster's count at the chosen angle finds
    (`app/fit_requirements.py`), so the two cannot disagree."""
    hit = np.flatnonzero(_at_angle_level(angles_deg, angle_deg))
    return int(hit[0]) if hit.size else None


def same_angles(angles_a, angles_b) -> bool:
    """Whether two series were measured at the same angles: as many of them, equal once
    sorted, each as the angle identity judges it. THE check `compute_excess_rayleigh_ratio`
    refuses a solvent blank by and the SLS fit roster's blank row asks
    (`app/fit_requirements.py`), so the roster never offers a fit the check refuses."""
    return bool(np.array_equal(np.sort(_angle_identities(angles_a)),
                               np.sort(_angle_identities(angles_b))))


def level_q2(q2) -> float:
    """The one q^2 (nm^-2) of a level of `angle_levels`: the mean of the q^2 its points
    carry, exactly that q^2 when they all carry one.

    A point keeps its own q^2 in every fit; only a level that needs an abscissa of its own
    reads this: the Zimm fit's c -> 0 route and its per-angle intercepts
    (`ZimmBerryResult.q2_nm2`), the ladder's angle, and the Zimm export's grid rows
    (`exporting/export.py`), which is why it is public. A sample has one wavelength and q^2
    goes as n^2 at one angle, so the points of a level differ by twice the relative
    difference of their series' solvent indices: for a solvent the library carries, its
    index at each run's own temperature (for toluene, under 1e-3 of q^2 per kelvin between
    runs), for any other the index each run states; and by angle texts inside one bucket."""
    q2 = np.asarray(q2, dtype=float).ravel()
    first = q2[0]
    # The shifted mean returns `first` exactly when every point carries it.
    return float(first + np.mean(q2 - first))


def _resolved_angle_count(angles_deg, q2) -> int:
    """How many levels of `angle_levels` a regression on q^2 can tell apart: the levels
    whose one q^2 (`level_q2`) differ. The fits' at-least-two-angles refusals read it, so the
    guard counts what the regression reads. It equals the level count
    wherever q^2 is formed, since distinct angles at one wavelength give distinct q^2; it is
    smaller only where q^2 underflows to 0 (a wavelength or index no instrument has), where a
    fit must refuse rather than read a size off a design with no q^2 spread. An angle that
    is not a number is no level: it matches no point, itself included, so it is not
    counted, and a point carrying one is counted under no angle."""
    angles_deg = np.ravel(angles_deg)
    q2 = np.asarray(q2, dtype=float).ravel()
    at_levels = (_at_angle_level(angles_deg, a) for a in angle_levels(angles_deg))
    return len({level_q2(q2[at]) for at in at_levels if at.any()})


def _c_identities(c) -> np.ndarray:
    """Each concentration of `c` in its identity form, `round_concentration_for_identity`."""
    return np.array([round_concentration_for_identity(float(v)) for v in np.ravel(c)],
                    dtype=float)


def _c_levels(c) -> np.ndarray:
    """The distinct concentrations of a flattened design, the sibling of `angle_levels`: the
    finite concentrations above zero, one level per `round_concentration_for_identity`
    bucket, sorted. One concentration entered by two routes (0.00045 g/mL parsed against
    0.45 mg/mL typed) differs in its last bit, and is one level, its points replicates of
    it as an exact repeat's are. Each level is the smallest concentration in its bucket,
    so a design without such twins has exactly the levels `np.unique` gives it."""
    # One concentration identity for every count and level, so every fit that counts
    # concentrations counts them one way.
    c = np.asarray(c, dtype=float).ravel()
    c = np.unique(c[np.isfinite(c) & (c > 0)])
    if c.size < 2:
        return c
    ident = _c_identities(c)
    return c[np.concatenate(([True], ident[1:] != ident[:-1]))]


def _at_c_level(c, level: float) -> np.ndarray:
    """The points of `c` at one level of `_c_levels`, matched by identity, never `==`."""
    return _c_identities(c) == round_concentration_for_identity(float(level))


def _aggregate_scale_flags(kept) -> Tuple[bool, bool, bool]:
    """(all_calibrated, all_dn_dc_supplied, all_blank_measured) over the series a fit kept
    (`_collect_zimm_points`' `kept`): each True only when every one carries it."""
    # One set for every flag, the series whose points entered: the solvent blank carries no
    # dn/dc of its own and none is ever read from it, and a series with no measured c = 0
    # point contributes no blank entry at all, so the set is what makes the blank flag an
    # honest `all` rather than a vacuous one; a series left out gates nothing. The blank flag
    # is not a scale: it gates every verdict (the RayleighRatioResult docstring says why).
    all_calibrated = all(r.calibrated for r in kept)
    all_dn_dc_supplied = all(r.dn_dc_supplied for r in kept)
    all_blank_measured = all(bool(getattr(r, 'blank_measured', True)) for r in kept)
    return all_calibrated, all_dn_dc_supplied, all_blank_measured


def _form_factor_inputs(rayleigh_results):
    """The form-factor fits' flattened design, (q2, c, y, q, n_conc, n_ang, thermodynamic,
    input_notes, design): the points of the series `form_factor_series` chooses
    (`_collect_zimm_points`; `design` carries the series kept and considered), less the
    non-positive Kc/dR ones, with q the root of q^2 for the form factor's q*Rg argument.
    `input_notes` records the series left out and the drop (`_drop_nonpositive_ordinate`
    hands an all-zero ordinate on whole). Two or more concentrations make the fit
    thermodynamic; a series without one carries NaN in c, so it counts none. `n_ang` counts
    the angle levels a regression on q^2 tells apart (`_resolved_angle_count`); each point
    keeps its own q^2. The returned `design`'s per-point arrays (its angle, rel_se and
    n_rep among them) are cut by the same drop, so they align with q2, c and y.
    No angle floor is applied here: the floor is the model's, set by how many shape
    parameters it fits."""
    results = list(rayleigh_results)
    chosen, n_without = form_factor_series(
        [r.concentration_g_per_mL for r in results], [_has_shown_point(r) for r in results])
    # The rule's count is the one the note and the result carry, the count the roster reads.
    design = _collect_zimm_points(results, chosen=chosen)._replace(n_without=n_without)
    input_notes: list = _left_out_notes(n_without)
    design = _drop_nonpositive_ordinate('Form-factor', design, input_notes)
    q2, c, y, angle = design.q2, design.c, design.y, design.angle
    q = np.sqrt(q2)
    n_conc = int(_c_levels(c).size)
    n_ang = _resolved_angle_count(angle, q2)
    thermodynamic = n_conc >= 2
    return q2, c, y, q, n_conc, n_ang, thermodynamic, input_notes, design


def zimm_analysis(
    rayleigh_results: Sequence[RayleighRatioResult],
    method: str = 'zimm',
    estimator: str = 'hc3',
    cond_limit: float = unc.COND_LIMIT,
    qrg_max_valid: float = QRG_MAX_VALID_DEFAULT,
) -> ZimmBerryResult:
    """Full Zimm or Berry double extrapolation for Mw, Rg, and A2.

    Performs the global first-order fit (multilinear regression of the ordinate
    on 1, q^2, and c, and for Berry q^2 c) over all angles and concentrations, and also
    returns the per-concentration and per-angle intercepts used to draw the classic Zimm
    grid (for visualization and as a cross-check on the global fit).

    The first-order Zimm equation ``Kc/dR = (1/Mw)(1 + q^2 Rg^2/3) + 2 A2 c`` (Russo et al.
    2021, Eq. 13.3, p. 501) is LINEAR in the parameters (a, b, d) of the model
    ``a + b q^2 + d c``, with ``a = 1/Mw``, ``b = (1/Mw)(Rg^2/3)``, ``d = 2 A2`` -- so one
    multilinear regression of Kc/dR on (1, q^2, c) over all points gives ``Mw = 1/a``,
    ``Rg = sqrt(3 b / a)``, ``A2 = d / 2``; Russo et al. fit the two lines one by one or
    the whole equation at once (pp. 500, 504), and this is the second.

    Berry takes the square root of Berry's own equation (Berry 1966, p. 4552:
    ``Kc/R = [M P(u,0)]^-1 (1 + 2 Gamma2 P(u,0) c)``, the virial term inside P -- the page's
    brace of Q and dP/dc taken as unity, as Berry finds it, and the c^2 terms dropped; Gamma2
    = A2 M is not printed and follows by matching the Zimm equation's 2 A2 c at P = 1) and fits
    ``sqrt(Kc/dR) = a' + b' q^2 + d' c + e' q^2 c``. Berry prints the two limit lines of
    that surface, his square-root plots of ``sqrt(Kc/dR)`` against c at q -> 0 and against
    q^2 at c -> 0 (pp. 4552-4553); the four-column surface through both is this program's
    construction, not a printed form. The cross term vanishes on both lines,
    so ``a' = 1/sqrt(Mw)``, ``b' = a' Rg^2/6``, ``d' = A2 sqrt(Mw)`` and ``Mw = 1/a'^2``,
    ``Rg = sqrt(6 b'/a')``, ``A2 = d' a'`` -- rearrangements of that equation at its limits,
    as Podzimek 2011 prints them (Eq. 2.28, p. 54; Eqs. 4.11 and 4.13, p. 221). On a
    complete angle x concentration grid this least squares IS Berry's line-by-line
    procedure in one solve: the bilinear basis separates over a product grid. The cross
    term e' is FREE, a named choice: Berry's equation predicts e' = -b'd'/a' to first order
    (its root carries sqrt(P) on the virial term), a product of the two lines gives
    +b'd'/a', and the free column recovers either; it is recorded as ``coef_q2c``. Without
    the column the global surface would be additive, a form no source prints, and biased on
    any product-form data. Where the four-column design is rank-deficient or above
    ``cond_limit`` (a ragged grid), the fit falls back to the three columns and says so on
    ``notes``, never on a flag.

    Neither construction is exact at finite qRg on Berry's own equation with a real form
    factor (on a Debye coil at qRg_max 1.37: four-column Berry Rg -1.9 %, Zimm +7.8 %, the
    direction Podzimek 2011 p. 230 reports for the first-order Zimm Rg). The sources place
    Zimm at Rgq << 1 and Berry at Rgq ~ 1 (Takahashi et al. 2019, p. 1046), the
    initial-slope Rg at qRg < 1 (Russo et al. 2021, pp. 517-518) and the molecular weight
    in the Rayleigh region, Rgq < 1 (Takahashi et al. 2019, p. 1045), the figure
    `QRG_MAX_VALID_DEFAULT` takes.

    Where the ± comes from: where every fitted point is a mean of two runs or more with a
    standard error (the series' replicate record), from those standard errors carried
    through the unweighted fit, u(Kc/dR) = (Kc/dR) r (Zimm) or u(sqrt(Kc/dR)) =
    sqrt(Kc/dR) r / 2 (Berry) at each point, r the relative standard error of its excess
    (Draper & Smith 1998, § 9.2, p. 224; JCGM 100:2008, § 5.1.2, Eq. 10; their use with a
    measured standard error at each point is this program's derivation), its basis 'repeats'
    with the counts (`n_replicates`, `n_replicates_max`); otherwise from the scatter of the
    points about the fit ('fit'). The grid lines and the two-route cross-check carry no ±.

    Inputs not prescribed by the source: the conditioning ceiling ``cond_limit`` (default
    ``COND_LIMIT``, a numerical-health bound), the angle identity (`angle_levels`: the
    angle to three decimals of a degree, each point fitted at its own q^2 and each angle
    level's c -> 0 line placed at the mean of its points' q^2, `level_q2`) and the
    concentration identity (`_c_levels`), the two-angle and
    two-concentration minimums (the design's mathematical minimums), the drop of a
    non-positive Kc/dR (stated on ``notes``), the agreement check between the two
    single-route Mw values, the weighting (equal weights on every retained point), the
    Berry four-column surface with its cross term free and its three-column fallback on a
    ragged grid (this program's construction, above); prescribed: the
    first-order Zimm equation (Russo et al. 2021 Eq. 13.3, p. 501; Chu 1991 Eq. 2.1.8,
    p. 18), fitted whole rather than line by line (Russo et al. 2021, pp. 500 and 504), the
    Berry square-root ordinate (Berry 1966, p. 4552) and its inversions by rearrangement
    (Podzimek 2011 Eqs. 2.28, 4.11 and 4.13), and the qRg regime ``qrg_max_valid`` reads
    (Russo et al. 2021, p. 517; Takahashi et al. 2019, pp. 1045-1046).

    The ladder deliberately carries NO identity machinery, since a hazard it cannot
    detect is the researcher's to recognize. The one hazard identity fields could not catch is an
    untagged multi-Mw series -- two ladders of different molar mass pooled into one
    fit whose 1/Mw intercept is a meaningless mix -- and Mw is an OUTPUT of this
    fit, not an input field, so no comparison here can detect it. The honest
    ceiling is the passive pooling hint the SLS tab already shows (duplicate
    concentrations / extra blanks), plus the user's Mw-fraction tags, which
    partition the series upstream (combination doctrine rule 2,
    core/data_models.py). Building identity into RayleighRatioResult was
    considered and rejected: cost on every SLS path, no detection power.

    Parameters
    ----------
    rayleigh_results : sequence of RayleighRatioResult
        One per concentration (the solvent reference, c = 0, is ignored; a series with no
        concentration entered is left out, recorded by `series_without_concentration`).
        Need at least two concentrations and two angles to resolve all three quantities.
    method : str
        'zimm' (ordinate = Kc/dR; default) or 'berry' (ordinate = sqrt(Kc/dR), the
        construction the sources place at qRg ~ 1).
    estimator : str
        Covariance estimator behind a ± from the scatter, 'hc3' (default) or the opt-in
        classical 'ols' (invariant 8 clause A), not consulted for a ± from the repeats;
        recorded on the result as `se_estimator`.
    cond_limit : float
        Numerical-health ceiling for the design's (column-normalized) condition
        number; above it the fit is flagged near-degenerate and mw_reliable/a2_reliable
        are suppressed (see uncertainty.COND_LIMIT). Overridable; default COND_LIMIT.
    qrg_max_valid : float
        Upper q*Rg for the first-order angular term (default `QRG_MAX_VALID_DEFAULT`, shared
        with every qRg verdict; the controller seeds it from the one Setting). Both methods
        report ``qrg_max`` -- the largest fitted q times the reported Rg -- and echo the
        limit. Past it a Zimm fit drops ``rg_reliable`` and ``mw_reliable`` and names the
        failed precondition in one note about both (``qrg_above_limit``): the sources put
        the Zimm plot's M, not only its Rg, at Rgq << 1 (Takahashi et al. 2019, p. 1046),
        and give the number where they choose samples for M, the Rayleigh region Rgq < 1
        (p. 1045). A fit
        with no extractable Rg has no qRg to judge and keeps its Mw verdict. A Berry fit
        drops nothing, the sources placing Berry at Rgq ~ 1 and printing no limit for it,
        and its Rg and Mw read past the Zimm limit are a qualifier read off ``qrg_max`` and
        ``qrg_max_valid`` (``berry_past_zimm_limit``). Neither drops A2: the regime is stated
        on the c -> 0 equations (Takahashi's Eqs. 4 and 5 are limits at C -> 0).

    Returns
    -------
    ZimmBerryResult

    Raises
    ------
    ValueError
        If method is invalid or there are too few concentrations/angles.
    """
    if method not in ('zimm', 'berry'):
        raise ValueError(f"method must be 'zimm' or 'berry', got {method!r}.")

    design = _collect_zimm_points(rayleigh_results)
    q2, c, kc_over_dR, kept = design.q2, design.c, design.y, design.kept
    angle, rel_se, n_rep = design.angle, design.rel_se, design.n_rep
    all_calibrated, all_dn_dc_supplied, all_blank_measured = _aggregate_scale_flags(kept)
    n_conc = _c_levels(c).size
    n_ang = _resolved_angle_count(angle, q2)
    if n_conc < 2:
        raise ValueError(
            f"Zimm/Berry analysis needs at least two concentrations, got {n_conc}."
        )
    if n_ang < 2:
        raise ValueError(
            f"Zimm/Berry analysis needs at least two angles, got {n_ang}."
        )

    notes: list = _left_out_notes(design.n_without)   # every note of the result, as Notes
    label = method.capitalize()
    # A non-positive Kc/dR (noise or an over-subtracted solvent reference, especially
    # at high angle) has no place in EITHER model: Berry cannot take its square root,
    # and Zimm's 1/Mw + ... line has no meaning for a solution scattering less than its
    # solvent -- left in, such a point dominates the global least squares. Both methods
    # drop the class and say so, through the one note every SLS arm uses. `~(x > 0)`
    # alone catches NaN (which compares False) but NOT +inf, which passes as "positive"
    # and survives sqrt(inf) = inf straight into the global fit, so the predicate is the
    # finite form the Guinier sibling uses.
    nonpos = ~(np.isfinite(kc_over_dR) & (kc_over_dR > 0))
    if np.any(nonpos):
        n_drop = int(nonpos.sum())
        # Single source of the message -> both the note and the warning.
        drop = _nonpositive_ordinate_note(n_drop, 'Kc/ΔR')
        notes.append(drop)
        _warn_note(drop, stacklevel=2)
        q2, c, kc_over_dR = q2[~nonpos], c[~nonpos], kc_over_dR[~nonpos]
        angle, rel_se, n_rep = angle[~nonpos], rel_se[~nonpos], n_rep[~nonpos]
        n_conc = _c_levels(c).size
        n_ang = _resolved_angle_count(angle, q2)
        if n_conc < 2 or n_ang < 2:
            raise ValueError(
                f"{label} analysis: after dropping non-positive Kc/dR points, "
                f"only {n_conc} concentration(s) and {n_ang} angle(s) remain "
                "(need at least two of each). Check the solvent blank."
            )
    ordinate = np.sqrt(kc_over_dR) if method == 'berry' else kc_over_dR
    # On the repeats' basis each ordinate's standard error, to first order in the relative
    # standard error r of its excess: u(Kc/dR) = (Kc/dR) r, and the root halves it,
    # u(sqrt(Kc/dR)) = sqrt(Kc/dR) r / 2. The global fit takes it, the three-column fallback
    # included; the per-level grid lines and the two-route check below carry no ±.
    basis = _points_basis(rel_se, n_rep)
    if basis.rel is None:
        sens = None
    elif method == 'berry':
        sens = 0.5 * ordinate * basis.rel
    else:
        sens = ordinate * basis.rel

    # Global multilinear fit: ordinate = a + b q^2 + d c, with its 3x3 covariance -- and for
    # Berry the free cross column e q^2 c as well (see the docstring), 4x4. The cross term
    # vanishes on both limit lines, so a, b, d keep their meaning and their inversions.
    A3 = np.column_stack([np.ones_like(q2), q2, c])
    mf = (unc.multilinear_fit(np.column_stack([A3, q2 * c]), ordinate, estimator, cond_limit,
                              point_sens=sens)
          if method == 'berry'
          else unc.multilinear_fit(A3, ordinate, estimator, cond_limit, point_sens=sens))
    if method == 'berry' and (mf.rank_deficient or not mf.well_conditioned):
        # A ragged grid can leave the cross column unresolvable. The three-column fit is
        # Berry's limit lines without the cross term, so falling back to it is a record
        # on `notes`, never a flag; its own conditioning then decides the flags below.
        notes.append(Note('berry_cross_term_dropped', (), {
            'reason': 'rank-deficient' if mf.rank_deficient else 'ill-conditioned'}))
        mf = unc.multilinear_fit(A3, ordinate, estimator, cond_limit, point_sens=sens)
    a, b, d = float(mf.coeffs[0]), float(mf.coeffs[1]), float(mf.coeffs[2])
    e = float(mf.coeffs[3]) if len(mf.coeffs) == 4 else float('nan')
    cov = mf.cov                          # order (a, b, d[, e])
    pad = [0.0] * (len(mf.coeffs) - 3)    # Mw, Rg, A2 never read e: a zero Jacobian entry
    r2 = mf.r_squared

    # The ordinate intercept a (Kc/dR extrapolated to q->0, c->0) is physically
    # POSITIVE: a = 1/Mw (Zimm) or 1/sqrt(Mw) (Berry). At a noisy NON-POSITIVE intercept
    # Mw and A2 are still the numbers their formulas give, reported with `mw_reliable` and
    # `a2_reliable` False and the `intercept_nonpositive` note (mirroring the Debye path);
    # each is NaN only where its formula gives no finite number. Rg is blank there: with
    # a<=0 the whole fit is unphysical, so an Rg read off its slope/intercept ratio is not.
    a_ok = finite_positive(a)
    if method == 'zimm':
        mw = 1.0 / unc.power_or_nan(a, 1)   # signed; NaN at a zero, non-finite or extreme a
        rg = (math.sqrt(3.0 * b / a)
              if a_ok and math.isfinite(b / a) and b / a > 0 else float('nan'))
        a2 = d / 2.0                      # independent of a (no sign guard needed)
    else:  # berry
        # Mw = 1/a^2, positive at either sign of a, so at a<=0 it reads as a plausible
        # molar mass from a failed fit: its flag and note are what mark it. The square is
        # the shared power_or_nan, NaN unless a^2 is a usable divisor at both tails (an
        # extreme scale can drive a to a denormal whose square underflows to 0.0).
        # A2 = d'*a' is a product, reported wherever it is finite and sign-dependent on a,
        # so it fails with Mw at a<=0. Named `a_sq`, NOT `_a2`: `a2` below is the second
        # virial coefficient, and two same-scope floats one underscore apart is a
        # one-character slip away from a silently wrong Mw or A2.
        a_sq = unc.power_or_nan(a, 2)
        mw = 1.0 / a_sq
        rg = (math.sqrt(6.0 * b / a)
              if a_ok and math.isfinite(b / a) and b / a > 0 else float('nan'))
        a2 = d * a                        # A2 = d'/sqrt(Mw) = d'*a'
        if not math.isfinite(a2):         # a non-finite a, or an overflowed product
            a2 = float('nan')

    # Statistical SEs by first-order propagation through Cov(a,b,d[,e]). Rg uses the same
    # Jacobian form for Zimm (Rg^2=3b/a) and Berry (Rg^2=6b/a): dRg/da=-Rg/2a, dRg/db=+Rg/2b.
    # Mw and A2 differ between the constructions; none reads Berry's e (`pad`'s zero entry).
    # No ± for a value that divides by a non-positive intercept, and for no other: Mw and Rg
    # divide by a, A2 (d/2, or d*a) by nothing. Each ± is gated on the standard errors of the
    # coefficients it reads, the fit's own word on each (`MultiFit.se_absent`) the gate and
    # the reason in one: Mw a, Rg a and b, the Zimm A2 d and Berry's a and d.
    a_absent, b_absent, d_absent = mf.se_absent[:3]
    # The Mw Jacobian's a^2 / a^3 come from the shared `power_or_nan`: at an extreme intensity
    # scale they can UNDERFLOW to 0.0 though a != 0, and its NaN reaches the withhold through
    # `propagate`, where -1/0.0 would raise.
    mw_se = rg_se = a2_se = None
    mw_absent = 'intercept_nonpositive' if not a_ok else a_absent
    if not mw_absent:
        if method == 'zimm':
            mw_se = unc.se_or_none(unc.propagate(
                [-1.0 / unc.power_or_nan(a, 2), 0.0, 0.0] + pad, cov))
        else:  # berry: Mw=1/a^2
            mw_se = unc.se_or_none(unc.propagate(
                [-2.0 / unc.power_or_nan(a, 3), 0.0, 0.0] + pad, cov))
    rg_absent = a_absent or b_absent
    if not rg_absent and math.isfinite(rg) and rg > 0 and b != 0:
        rg_se = unc.se_or_none(
            unc.propagate([-rg / (2.0 * a), rg / (2.0 * b), 0.0] + pad, cov))
    a2_absent = d_absent if method == 'zimm' else (a_absent or d_absent)
    if not a2_absent:
        a2_jac = [0.0, 0.0, 0.5] if method == 'zimm' else [d, 0.0, a]   # A2 = d/2, or d*a
        a2_se = unc.se_or_none(unc.propagate(a2_jac + pad, cov))

    # Per-concentration q->0 intercepts and per-angle c->0 intercepts (for the grid).
    # A level with a single usable point gets no per-level line: its lone ordinate IS
    # the grid intercept (no extrapolation at that level; the global fit above is
    # unaffected). Disclosed on `notes`, never refused -- the user's point selection
    # (a mask, a single-angle run at one concentration) is theirs to make (invariant 4
    # clause 2).
    conc_levels = _c_levels(c)
    inter_per_c = []
    single_point_conc = []
    for cl in conc_levels:
        m = _at_c_level(c, cl)
        if angle_levels(angle[m]).size >= 2:
            s_i, i_i = unc.polyfit_or_nan(q2[m], ordinate[m], 1)
        else:
            # One usable ANGLE at this level (one point, or several at one angle -- a
            # repeated run), so there is no line: its ordinate stands in (the mean of
            # the repeats), and the level is disclosed below.
            i_i = float(np.mean(ordinate[m]))
            single_point_conc.append(float(cl))
        inter_per_c.append(i_i)
    # Each angle level's c -> 0 line, placed at the level's own q^2 for the q -> 0 route.
    ang_levels = angle_levels(angle)
    at_angle = [_at_angle_level(angle, al) for al in ang_levels]
    angle_q2 = np.array([level_q2(q2[m]) for m in at_angle])
    inter_per_q = []
    single_point_q2 = []
    for ql, m in zip(angle_q2, at_angle, strict=True):
        if _c_levels(c[m]).size >= 2:
            s_i, i_i = unc.polyfit_or_nan(c[m], ordinate[m], 1)
        else:
            i_i = float(np.mean(ordinate[m]))
            single_point_q2.append(float(ql))
        inter_per_q.append(i_i)
    if single_point_conc:
        notes.append(Note('grid_level_single_angle', ('intercept_per_concentration',),
                          {'levels': tuple(single_point_conc)}))
    if single_point_q2:
        notes.append(Note('grid_level_single_concentration', ('intercept_per_angle',),
                          {'levels': tuple(single_point_q2)}))

    # Consistency cross-check: the two single-route extrapolations of the ordinate
    # intercept to (q->0, c->0) should agree. Route 1: q->0 intercepts (per c)
    # extrapolated to c->0. Route 2: c->0 intercepts (per angle) extrapolated to q->0.
    def _mw_from_intercept(a0: float) -> Optional[float]:
        # The method's formula on the route's own intercept, 1/a0 (Zimm) or 1/a0^2
        # (Berry), mirroring the main Mw: signed, and reported at a non-positive a0 with
        # the `route_intercept_nonpositive` note below. None, the field's no-number value,
        # where the power is no usable divisor (a zero, non-finite or extreme a0).
        a0_pow = unc.power_or_nan(a0, 1 if method == 'zimm' else 2)
        return 1.0 / a0_pow if math.isfinite(a0_pow) else None

    mw_q0 = mw_c0 = agree = None
    a0_q0 = a0_c0 = float('nan')
    # NB both size checks below are ALWAYS TRUE here, kept only as defence in depth:
    # conc_levels/angle_q2 come from the same arrays as n_conc/n_ang, which this function
    # already requires to be >= 2. So mw_q0/mw_c0 are always assigned and the agreement
    # cross-check cannot silently degrade to None -- do NOT read them as evidence that a
    # single-concentration or single-angle Zimm is possible; it is not. (The PER-LEVEL
    # `>= 2` guards in the grid loops above are a different thing and are genuinely
    # reachable: they handle ragged data, one concentration measured at a single angle or
    # vice versa.)
    if conc_levels.size >= 2:
        a0_q0 = float(unc.linear_fit(conc_levels, np.array(inter_per_c)).intercept)
        mw_q0 = _mw_from_intercept(a0_q0)
    if angle_q2.size >= 2:
        a0_c0 = float(unc.linear_fit(angle_q2, np.array(inter_per_q)).intercept)
        mw_c0 = _mw_from_intercept(a0_c0)
    # The cross-check compares two molar masses, so it reads a route only where its
    # intercept is positive and its Mw finite and positive: a Berry 1/a0^2 is positive at
    # either sign of a0, and two routes whose intercepts differ in sign would read as agreeing.
    if (finite_positive(a0_q0) and finite_positive(a0_c0)
            and finite_positive(mw_q0) and finite_positive(mw_c0)):
        agree = abs(mw_q0 - mw_c0) / (0.5 * abs(mw_q0 + mw_c0))

    # Numerical health of the global design actually fitted (X = [1, q^2, c], or Berry's
    # four columns): clustered angles or two
    # near-equal concentrations (or an extreme intensity scale) make it near-singular,
    # so 1/a (Mw) and d*a/d/2 (A2) are fragile even when calibrated and a>0. Suppress
    # both reliability flags and carry the reason (values still shown; Rg from the
    # slope-ratio stays reported). cond(X) is scale-invariant (invariant 4).
    scaled = ('mw_g_per_mol', 'a2_mol_mL_per_g2')
    reasons = list(scale_notes(kept, mw=scaled[:1], a2=scaled[1:], scale_free=('rg_nm',)))
    if not mf.well_conditioned:
        reasons.append(_ill_conditioned_note(mf.cond, cond_limit, scaled + ('rg_nm',)))
    # Mw and A2 fail for their cause, the intercept, and are otherwise withheld for their
    # own non-finite values; a Zimm A2 = d/2 reads no intercept, so its own may stand alone.
    if not a_ok:
        reasons.append(_non_positive_intercept_note(a, scaled))
    elif not math.isfinite(mw):
        reasons.append(Note('mw_not_finite', scaled[:1]))
    if not math.isfinite(a2) and (a_ok or method == 'zimm'):
        reasons.append(Note('a2_not_finite', scaled[1:]))
    # Each route's Mw at its own non-positive intercept: reported with this note and no
    # flag of its own, and it fails nothing else, since a route is a cross-check of the
    # global fit and not one of its inputs.
    if math.isfinite(a0_q0) and a0_q0 <= 0:
        reasons.append(Note('route_intercept_nonpositive', ('mw_from_q0_g_per_mol',),
                            {'route': 'q→0', 'value': a0_q0, 'limit': 0.0}))
    if math.isfinite(a0_c0) and a0_c0 <= 0:
        reasons.append(Note('route_intercept_nonpositive', ('mw_from_c0_g_per_mol',),
                            {'route': 'c→0', 'value': a0_c0, 'limit': 0.0}))
    partition = mode_point_notes(kept, about=('mw_g_per_mol', 'rg_nm', 'a2_mol_mL_per_g2'))
    reasons += partition
    if not (math.isfinite(rg) and rg > 0):
        # No size, and Mw and A2 untouched by it: the q^2-to-intercept coefficient ratio
        # is not positive, or the intercept it divides by is not.
        if a_ok:
            reasons.append(_no_rg_note(('rg_nm',), 'slope/intercept', b / a, 'nm²',
                                       'positive'))
        else:
            reasons.append(_no_rg_note(('rg_nm',), 'intercept', a,
                                       'mol/g' if method == 'zimm' else '(mol/g)^½',
                                       'positive'))
    # The qRg regime over the points actually fitted (post-drop). `regime_failed` keys on
    # `isnan`, not `not isfinite`, as `guinier_analysis` does: a NaN qRg (no Rg) is said
    # above, and +inf is a qRg past every limit, so an overflowed qRg lands on the flagging
    # side. `zimm_past_limit` is the one predicate behind the note and the Zimm Mw's
    # verdict, so a NaN qRg flags no Mw.
    # Berry is judged by no limit until the program holds one of its own; past the Zimm
    # limit its Rg is described, never flagged (`core.notes.qualifiers`), and its Mw kept.
    qrg_max = (float(math.sqrt(float(np.max(q2))) * rg) if math.isfinite(rg)
               else float('nan'))
    regime_valid = bool(math.isfinite(qrg_max)
                        and (method == 'berry' or qrg_max <= qrg_max_valid))
    regime_failed = (not math.isnan(qrg_max)) and not (qrg_max <= qrg_max_valid)
    zimm_past_limit = regime_failed and method == 'zimm'
    if zimm_past_limit:
        reasons.append(_qrg_regime_note(('rg_nm', 'mw_g_per_mol'), qrg_max, qrg_max_valid,
                                        'Zimm'))
    notes += reasons
    notes += no_pm_notes(('mw_se', mw, mw_se, mw_absent), ('rg_se', rg, rg_se, rg_absent),
                         ('a2_se', a2, a2_se, a2_absent))

    return ZimmBerryResult(
        method=method, mw_g_per_mol=float(mw), rg_nm=float(rg),
        a2_mol_mL_per_g2=float(a2),
        coef_intercept=a, coef_q2=b, coef_c=d, coef_q2c=e,
        r_squared=float(r2),
        n_points=int(q2.size), n_concentrations=int(n_conc), n_angles=int(n_ang),
        is_apparent=False,
        calibrated=all_calibrated,
        dn_dc_supplied=all_dn_dc_supplied,
        blank_measured=all_blank_measured,
        standard_index_known=all(bool(getattr(r, 'standard_index_known', True))
                                 for r in kept),
        derived_provenance=_shared_derived_provenance(design.considered),
        blank_provenance=_shared_blank_provenance(design.considered),
        # Two SCALE gates (all_calibrated; all_dn_dc_supplied -- K = 1 puts the intercept
        # a = 1/Mw on an arbitrary optical scale), and Rg is ungated by both. a > 0: a
        # non-positive ordinate intercept makes the whole extrapolation non-physical (a
        # negative Mw; for Berry a plausible 1/a'^2 and a sign-flipped A2 = d'*a'), so
        # neither Mw nor A2, both reported above, may read reliable. well_conditioned adds
        # the thin-design gate; math.isfinite closes the float-overflow edge.
        # None is a magnitude threshold on Mw (invariant 4; a huge Mw from bad input is GIGO).
        # A Zimm fit past the qRg limit fails its Mw; A2 (c -> 0) never reads the limit.
        mw_reliable=compose_reliability(
            blank_measured=all_blank_measured, calibrated=all_calibrated,
            dn_dc_supplied=all_dn_dc_supplied, well_conditioned=mf.well_conditioned,
            finite=(mw,), method=(a_ok, not partition, not zimm_past_limit)),
        a2_reliable=compose_reliability(
            blank_measured=all_blank_measured, calibrated=all_calibrated,
            dn_dc_supplied=all_dn_dc_supplied, well_conditioned=mf.well_conditioned,
            finite=(a2,), method=(a_ok, not partition)),
        # The size: ungated by SCALE, gated by the design it shares with Mw/A2 and by
        # all_blank_measured -- which gates all three, Rg included, because an unmeasured
        # blank is ADDITIVE and survives the q^2-to-intercept ratio the scales cancel in.
        rg_reliable=compose_reliability(
            blank_measured=all_blank_measured, well_conditioned=mf.well_conditioned,
            finite=(rg,), method=(rg > 0, regime_valid, not partition)),
        qrg_max=qrg_max, qrg_max_valid=float(qrg_max_valid),
        qrg_regime_valid=regime_valid,
        concentrations_g_per_mL=conc_levels,
        intercept_per_concentration=np.array(inter_per_c),
        q2_nm2=angle_q2, intercept_per_angle=np.array(inter_per_q),
        mw_se=mw_se, rg_se=rg_se, a2_se=a2_se,
        mw_from_c0_g_per_mol=mw_c0, mw_from_q0_g_per_mol=mw_q0,
        extrapolation_agreement_rel=agree,
        se_estimator=estimator,
        well_conditioned=mf.well_conditioned, cond=mf.cond,
        notes=tuple(notes),
        mode_resolved=any(bool(getattr(r, 'mode_resolved', False)) for r in kept),
        mw_se_kind=basis.kind, rg_se_kind=basis.kind, a2_se_kind=basis.kind,
        n_replicates=basis.n_min, n_replicates_max=basis.n_max,
    )


# ===========================================================================
# Full-angular form-factor P(q) fit (sphere / Gaussian coil)
# ===========================================================================
#
# Where the Zimm/Guinier expansion above uses only the small-qRg limit P(q) ~ 1 - q^2 Rg^2/3,
# this fit uses the FULL form factor (analysis/form_factor.py), so it stays valid to larger
# qRg. See the fit function below for the model and its apparent/thermodynamic split.

# Largest qRg at which a solid-sphere fit is trustworthy: the form factor's FIRST MINIMUM,
# u = qR = 4.49341 (the first root of tan u = u), converted via Rg = R*sqrt(3/5). Past it the
# amplitude (Mw) and the zero location trade off, so Mw can be badly wrong even at R^2 = 1 --
# and R^2 does not flag it. A sphere fit reaching past this has mw/a2 reliability suppressed.
# A general, documented physics criterion (invariant 4), not a system-specific threshold.
# Derivation and sources: Theory-and-Equations-Guide, "The sphere's first minimum"
# (Pedersen 1997 Eq. 55; Guinier & Fournet 1955 Fig. 6). The Debye coil P(q) is monotonic, so
# it has no such limit.
SPHERE_FIRST_MINIMUM_QRG = 4.49340945790906 * math.sqrt(3.0 / 5.0)   # ~= 3.4806

# Mie form-factor fit reliability floor. The Mie sphere is normally the CORRECT model past the
# analytic sphere's first minimum, BUT where the fitted P(q) dips to a deep minimum inside the
# angular range, that angle's ordinate 1/(Mw P) is a small difference of large intensities --
# noise-dominated -- and the Mw/A2 fit is ill-conditioned there, a wrong basin passing both
# `well_conditioned` and R^2. Reliable when the fitted min P over the angles stays >= this
# floor: P ~ 0.22 at qRg ~ 2 recovers to a few %, P ~ 2e-3 past the first minimum is 30%+
# wrong. 0.05 reads as "scattering < 5% of forward at some angle". A documented default
# (invariant 4), of `mie_p_min`. Rg is still reported; only Mw/A2 reliability is suppressed.
MIE_FIT_P_MIN = 0.05

# Smallest physically meaningful linear size (nm) for a form-factor fit -- the LOWER tail of
# the same reliability question the two thresholds above ask from above. Below it the fit has
# not measured a particle. Stated as an Rg, and set so it means the SAME PHYSICAL SIZE as the
# DLS floor: CUMULANT_MIN_RH_NM = 0.2 nm is a RADIUS, and a sphere of radius 0.2 nm has
# Rg = 0.2*sqrt(3/5) = 0.155 nm. A documented physics criterion (invariant 4), not tuned to
# any system, and the default of each form-factor fit's `form_factor_min_size_nm`; see
# _size_above_floor for what it binds on each result and why.
FORM_FACTOR_MIN_SIZE_NM = 0.155


def _size_above_floor(size_nm: float, floor_nm: float = FORM_FACTOR_MIN_SIZE_NM) -> bool:
    """True when a fitted form-factor size clears the size floor ``floor_nm``
    (``FORM_FACTOR_MIN_SIZE_NM`` by default).

    **Why a fit is flagged here: NON-PHYSICALITY, not information loss.** The load-bearing
    claim is only that the fitted body is smaller than any particle a light-scattering
    measurement could have seen -- 0.155 nm as an Rg is a 0.4 nm sphere diameter, narrower
    than a water molecule. It is deliberately NOT "P(q) is flat here, so Mw is meaningless":
    P > 0.995 over the whole angular range for any Rg below ~3 nm, and there Mw is the
    ordinary, correct Debye/Zimm intercept, which this predicate rightly leaves alone.

    **Why neither existing criterion catches it.** That is where P -> 1 does the work: as the
    size goes to zero the shape term drops out of the ordinate, so at ``rg -> 0`` the Mie
    kernel returns all ones -- ``min P = 1`` and ``qRg_max = 0`` -- and a collapsed fit passes
    both upper-tail tests. The floor exists to close that detection gap, not to describe why
    the number is wrong.

    **What it binds.** Rg on the coil/sphere/Mie and ellipsoid results; the OUTER RADIUS on
    the core-shell one, whose contrast-weighted Rg is undefined by design when the contrasts
    cancel. At 0.155 nm either reading is sub-molecular, which is the only claim it makes.

    **And every +/-.** Below the floor each value keeps its own +/- (invariant 8). The size
    carries none: it rests on its lower bound, so it is the bound and not a measurement, and
    there a linearized SE grows as 1/Rg. Mw and, across concentrations, A2 carry the +/- of
    the fit with the size held at its bound, the covariance of a least-squares fit whose
    binding constraint is given, its noise read from the fit with the size free (Liew 1976,
    p. 747, Eqs. 3.6-3.8; `_held_size_ses`, which says where the program's own steps are):
    a +/- over repeats of the measurement whose fits collapse too, absent where the fit with
    the size free has no point left over. With P = 1 there the fitted 1/Mw takes up the
    Guinier term q^2 Rg^2 / 3 of whatever size the particle has, a bias the floor's flag
    carries; a bias is a flag on the value and never a reason to withhold its +/-. An
    ellipsoid or core-shell zone below the floor reports no range of any value: its +/- are
    profile ranges, and one there needs a profile of the fit with the size held. Every value
    is still reported, flagged by the floor's note.

    **Flag, not refusal.** Below the floor the fit is FLAGGED and every fitted value is still
    reported, matching the two criteria this one joins. Its DLS sibling floor is
    ``CUMULANT_MIN_RH_NM`` (``analysis/dls/cumulants.py``); the two agree on the physical
    size -- see
    FORM_FACTOR_MIN_SIZE_NM for the sqrt(3/5) that converts them.

    Shared by all three form-factor builders so the floor cannot drift apart between them.
    A non-finite size returns True -- there is no size to judge, and the caller's own
    ``converged`` / ``rg_undefined`` flags already say so.
    """
    return not (math.isfinite(size_nm) and size_nm < floor_nm)


def _guinier_design(q, c, theta, thermodynamic: bool, *, rg_factor: float = 1.0) -> np.ndarray:
    """The exact Jacobian of a form-factor fit's normalized ordinate in the Guinier limit:
    the design a fit below the size floor takes its conditioning from.

    Every form-factor fit models y = theta_0 / P(q) + 2 theta_A2 c, theta_0 being the
    normalized 1/Mw the fit polishes. The particle scattering factor expands at small q as
    P_G = 1 - q^2 Rg^2 / 3 (Chu 1991, p. 18, the expansion of P(K) printed beneath
    Eq. 2.1.8), the leading term of the sphere, Gaussian-coil and ellipsoid kernels alike,
    so with P = P_G the columns, in the order (theta_0, Rg[, theta_A2]), are exactly

        dy/dtheta_0  = 1 / P_G
        dy/dRg       = theta_0 (2/3) q^2 Rg / P_G^2
        dy/dtheta_A2 = 2 c                          (thermodynamic only)

    `theta` is the fit's parameter vector, of which only theta_0 and Rg are read, so a fit
    with a further parameter (the ellipsoid's axial ratio) takes its core design from it.

    This is the leading Guinier-order derivative, not the model's full Jacobian, and below
    the floor it is the right one. There qRg is a few thousandths at visible wavelengths,
    so the full model's Rg column differs from this one by a relative O(q^2 Rg^2), under
    1e-4; yet P moves over a finite-difference step by no more than the kernels' own
    rounding, so a finite-difference column comes out zero or noise, and which follows the
    BLAS kernel's last bits. These columns are closed-form, so the verdict is the same on
    every machine: ill-conditioned only when the design itself is, as with too few distinct
    q^2, or at Rg = 0 exactly, where the Rg column is exactly zero. The sphere and coil fits
    also hand this design to their solver as its Jacobian below the floor.

    The Mie sphere's small-size angular term is P_G's times a factor c(m) set by the
    contrast, 1 only as m -> 1 (`form_factor.mie_guinier_factor`, from the series of Bohren &
    Huffman 1983, p. 131), so its fit passes `rg_factor` = c(m): P_G = 1 - c q^2 Rg^2 / 3, and
    the Rg column is theta_0 (2/3) c q^2 Rg / P_G^2. The default 1 is every other model's.
    """
    q = np.asarray(q, dtype=float)
    theta_0, rg = float(theta[0]), float(theta[1])
    qq = q * q
    p_g = 1.0 - rg_factor * qq * (rg * rg) / 3.0
    cols = [1.0 / p_g, theta_0 * (2.0 / 3.0) * rg_factor * qq * rg / (p_g * p_g)]
    if thermodynamic:
        cols.append(2.0 * np.asarray(c, dtype=float))
    return np.column_stack(cols)


def _sub_molecular_note(label: str, size_nm: float, about: Tuple[str, ...],
                        floor_nm: float = FORM_FACTOR_MIN_SIZE_NM) -> Note:
    """The precondition note of a fit that collapsed below the size floor: smaller than a
    solvent molecule, so not a particle this measurement could have seen.

    One code for all three builders; `label` names the quantity that tripped it,
    which differs by result -- see FORM_FACTOR_MIN_SIZE_NM.
    """
    return Note('sub_molecular_size', about,
                {'quantity': label, 'size': float(size_nm), 'floor': float(floor_nm)})


def _nonphysical_notes(inv_mw: float, mw: float, sizes, about: Tuple[str, ...]) -> List[Note]:
    """The precondition notes of a form-factor fit whose solver succeeded on a non-physical
    parameter, one per quantity: 1/Mw not a positive finite number, else Mw not finite (a
    reciprocal that overflowed), and each `(name, value)` of `sizes` not positive and
    finite. One helper for the three builders, so they cannot word it differently."""
    out = []
    if not finite_positive(inv_mw):
        out.append(Note('solution_nonphysical', about, {'quantity': '1/Mw'}))
    elif not math.isfinite(mw):
        out.append(Note('solution_nonphysical', about, {'quantity': 'Mw'}))
    for name, value in sizes:
        if not (math.isfinite(value) and value > 0):
            out.append(Note('solution_nonphysical', about, {'quantity': name}))
    return out


def _size_floor_reason(name: str) -> str:
    """Why the ± or range of the quantity `name` ('mw', 'a2', a size such as 'rg', or a shape
    fit's 'shape') is absent where the fit's size is on its bound 0 or below the size floor, a
    key of `core.notes.NO_PM_REASONS`: a size rests on its own bound, 'on_bound', on every
    form-factor fit; Mw, A2 and the shape rest on the fit's size bound without being sizes,
    'size_on_bound', on an ellipsoid or core-shell zone, which forms no range there. The
    sphere, coil and Mie fits form their Mw and A2 ± from the fit with the size held at its
    bound (`_held_size_ses`), so they read a size's word alone."""
    return 'size_on_bound' if name in ('mw', 'a2', 'shape') else 'on_bound'


def _ff_pm_withheld(success: bool, inv_mw: float, mw: float, rg: float, above_floor: bool,
                    jcov: unc.JacobianCovariance) -> Optional[Dict[str, str]]:
    """Why a sphere, coil or Mie fit whose ± gate is shut reports no ± of each value, by its ±
    field (`mw_se`, `rg_se`, `a2_se`; the radius's is Rg's): a key of
    `core.notes.NO_PM_REASONS`, the fit's own state read before its covariance, in the
    parameters' order (1/Mw, Rg[, A2]) where more than one fails. A solver that reported no
    success: 'not_converged'. One that succeeded on a non-physical parameter: 1/Mw, the
    fit's q -> 0, c -> 0 intercept, at or below its bound 0, 'intercept_nonpositive' (Mw then
    has no value); a 1/Mw, an Mw (a reciprocal that overflowed) or an Rg that is not finite,
    'not_finite'. A size on its bound 0 or below the size floor (`_size_above_floor`), every
    state before it holding: None, as the size alone rests on its bound, its ± absent for its
    `_size_floor_reason` and Mw's and A2's formed from the fit with the size held there
    (`_held_size_ses`). Else the covariance was withheld: each
    parameter's own word (`unc.JacobianCovariance.se_absent`), 'not_finite' where it gives
    none, a covariance overflowed in physical units."""
    fields = ('mw_se', 'rg_se', 'a2_se')
    if not success:
        return dict.fromkeys(fields, 'not_converged')
    if not finite_positive(inv_mw):
        return dict.fromkeys(fields, 'intercept_nonpositive' if inv_mw <= 0 else 'not_finite')
    if not (math.isfinite(mw) and math.isfinite(rg)):
        return dict.fromkeys(fields, 'not_finite')
    if rg <= 0 or not above_floor:
        return None
    words = tuple(jcov.se_absent) + ('',) * (len(fields) - len(jcov.se_absent))
    return {name: why or 'not_finite' for name, why in zip(fields, words, strict=True)}


def _ff_ill_conditioned_note(cond: float, limit: float, about: Tuple[str, ...]) -> Note:
    """The precondition note of a form-factor fit whose Jacobian is near-singular at the
    optimum (too few or clustered angles): its 1/Mw and A2 are numerically fragile. The
    size is not gated on it (each builder's `rg_reliable`), so the code is not the linear
    designs' `ill_conditioned`, whose ratio sizes share the design."""
    return Note('jacobian_ill_conditioned', about,
                {'cond': float(cond), 'limit': float(limit)})


@dataclass
class FormFactorResult:
    """Full-angular form-factor P(q) fit for Mw, Rg (and, for a sphere, R) and A2.

    `model` is 'sphere', 'debye' (Gaussian coil) or 'mie' (the Mie sphere). The fit is APPARENT at one
    concentration (`is_apparent=True`; the 2 A2 c term folds into an apparent Mw, as in
    the Debye/Guinier plots) and THERMODYNAMIC across concentrations (`is_apparent=False`,
    A2 resolved). Rg and the sphere radius R come from the angular shape and survive an
    uncalibrated run; Mw / A2 need calibration.

    The Mw (a reciprocal), Rg and resolved A2 SEs are Monte-Carlo-validated for all three fits
    in both regimes on either basis (invariant 8), and below the size floor Mw's and A2's. R's SE
    is Rg's times sqrt(5/3), a linear pass-through.
    """
    model: str                        # 'sphere' | 'debye' | 'mie'
    is_apparent: bool                 # True: single concentration; False: extrapolated
    converged: bool                   # least-squares success and physical parameters
    # fitted quantities
    mw_g_per_mol: float               # apparent at single c; thermodynamic across c
    rg_nm: float                      # radius of gyration (all models)
    r_nm: float                       # geometric sphere radius (sphere/Mie; nan for coil)
    a2_mol_mL_per_g2: Optional[float] # thermodynamic only (None when apparent)
    # fit context
    q_nm_inv: np.ndarray              # scattering vectors used (all points, sorted input)
    kc_over_dR: np.ndarray            # ordinate data fit
    concentrations_g_per_mL: np.ndarray  # per-point concentration
    n_points: int
    n_concentrations: int
    n_angles: int
    qrg_max: float                    # max q*Rg over the fitted points (regime indicator)
    r_squared: float
    calibrated: bool                  # was the Rayleigh ratio calibrated?
    mw_reliable: bool                 # False if uncalibrated / non-physical / ill-conditioned
    # Absolute A2 needs calibration and its OWN finiteness gate -- like Mw it can come out
    # non-finite from the (unbounded) fit even when Mw is fine, so it does NOT inherit
    # mw_reliable (mirrors ZimmBerryResult's separate a2_reliable). False when apparent
    # (no A2 is resolved at a single concentration).
    a2_reliable: bool = False
    # False when a SPHERE fit extends past the first form-factor minimum (qrg_max >
    # SPHERE_FIRST_MINIMUM_QRG), where the single-sphere fit is ill-conditioned and Mw can be
    # wrong even at R^2 = 1 -> mw/a2 reliability suppressed; when a MIE fit spans a deep
    # minimum (min P < MIE_FIT_P_MIN); or -- for EVERY model, the monotonic Debye coil
    # included -- when the fitted Rg falls below FORM_FACTOR_MIN_SIZE_NM, where P(q) has
    # collapsed to 1 and the shape term carries no information. Documented physics criteria
    # (invariant 4), not tuned.
    form_factor_valid: bool = True
    # Statistical SEs (no systematic enters), on one of two bases (each field's `<f>_kind`): the
    # scatter of the points about the fit ('fit') or, where every point is an average, the
    # points' own standard errors carried through the fit ('repeats'). None for a degenerate
    # Jacobian, no convergence, a 1/Mw not positive and finite or an Mw or Rg not finite, and
    # for Rg and R a size on its bound or below the size floor, where Mw's and A2's come from the
    # fit with the size held (`_size_above_floor`); on the scatter's basis also for too few
    # points (none left over), which the repeats' basis does not need. Each None is named by a
    # `no_pm` note (`_ff_pm_withheld`). Which SEs are Monte-Carlo-validated: the docstring.
    mw_se: Optional[float] = None
    rg_se: Optional[float] = None
    r_se: Optional[float] = None
    a2_se: Optional[float] = None
    # The estimator a ± from the scatter about the fit is formed by; recorded whatever the
    # basis, and not read for a ± from repeats (`core.notes.copied_estimator`).
    se_estimator: str = 'hc3'
    # The basis of each ± (`core.notes.se_basis`): 'repeats' where the fitted points' repeats
    # are carried through the fit's linearization (`form_factor_analysis`), 'fit' where it is
    # their scatter about the fitted curve.
    mw_se_kind: str = 'fit'
    rg_se_kind: str = 'fit'
    r_se_kind: str = 'fit'
    a2_se_kind: str = 'fit'
    # On a ± from repeats, the smallest and the largest count of runs over the fitted points;
    # 1 and 1 otherwise.
    n_replicates: int = 1
    n_replicates_max: int = 1
    # False when the fitted size is sub-molecular (below FORM_FACTOR_MIN_SIZE_NM), where the
    # SIZE is the defect -- not the amplitude. Carried separately from form_factor_valid
    # because that flag's two upper-tail reasons leave Rg sound (past a minimum it is the
    # amplitude that trades off), so gating Rg on it would wrongly withhold a good size.
    # False -> as a Cross-Sample candidate the Rg is listed with its cause, never the
    # passive default.
    rg_reliable: bool = True
    # numerical-health of the fit Jacobian (parameter identifiability). well_conditioned
    # =False -> near-degenerate (too few/clustered angles) -> mw_reliable suppressed.
    well_conditioned: bool = True
    cond: float = float('nan')
    # Every note of the fit, as Notes (its preconditions -- non-convergence among them --
    # and the non-positive Kc/dR drop).
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult): False ->
    # no dn/dc was supplied, so K was 1 and Mw/A2 here are on an arbitrary optical
    # scale. The angular sizes are untouched -- K multiplies the whole Kc/dR ordinate
    # and cancels in every coefficient ratio.
    dn_dc_supplied: bool = True
    # The third scale (see DebyeResult.concentration_supplied): False on a fit of the one
    # series without a concentration `form_factor_series` reads; the sizes are untouched.
    concentration_supplied: bool = True
    # How many shown series without a concentration the fit left out (`form_factor_series`),
    # recorded by the `series_without_concentration` note too; 0 when it left none.
    series_without_concentration: int = 0
    # Carried forward from the Rayleigh result(s) this fit consumed, so a number
    # cannot be read without its origin whichever exporter writes it. A record; it
    # enters no computation. Empty for an ordinary loaded measurement.
    derived_provenance: str = ''
    # Which solvent blank the contributing points were referenced against, when
    # it is not the sample reference; copied from the Rayleigh result(s) exactly as
    # derived_provenance is, and exported beside it. '' for the common case.
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Mie-model provenance (None for the analytic sphere/coil models). The relative index
    # m = n_solute/n_medium is a FIXED user-supplied input to the Mie fit (never fitted --
    # invariant 3), echoed here so it travels into display + export like the DLS reweighting.
    # wavelength_nm + n_medium also let a plot re-evaluate the Mie P(q) overlay (mie_P needs
    # the optical context to map q<->angle and Rg<->size parameter).
    m: Optional[float] = None
    n_solute: Optional[float] = None
    n_medium: Optional[float] = None
    wavelength_nm: Optional[float] = None
    # The thresholds the verdicts above read, echoed as `qrg_max_valid` is: the Mie
    # deep-minimum floor on the fitted P(q) and the size floor.
    mie_p_min: float = MIE_FIT_P_MIN
    form_factor_min_size_nm: float = FORM_FACTOR_MIN_SIZE_NM


# Shared least_squares STOPPING tolerances (ftol/xtol/gtol) for every form-factor fit. A
# stopping criterion, not a physics/basin choice: loosening cannot move a basin, only stop
# polishing sooner. 1e-10 is this program's choice, with no published source: tighter than
# scipy's 1e-8 default so a clean forward-model round trip converges to machine precision
# instead of stalling on its plateau, and looser than 1e-14 so noisy-data fits stop sooner.
# Keep the three equal, and re-check a clean round trip if a fit model changes.
_FF_LS_TOL = 1e-10

# The size start grids' extent in qRg_max, read by the sphere and Mie profile
# (`_profile_rg_starts`) and the ellipsoid's start grid (`_ellipsoid_grid`): from 0.3, where P
# is nearly flat, to 50, deep into a large particle's oscillations. A search setting with no
# published source.
_START_QRG_LO = 0.3
_START_QRG_HI = 50.0


def _profile_rg_starts(P_of_rg, q, yn, c, thermodynamic, n_grid=180, n_keep=4,
                       qrg_hi=_START_QRG_HI, *, P_of_rg_batch=None):
    """Robust Rg seeds for a MULTI-LOBED form factor (sphere/Mie), by profiling the residual
    over a dense geometric Rg grid.

    At a FIXED Rg the ordinate ``inv_Mw/P(q;Rg) [+ 2 A2 c]`` is LINEAR in (inv_Mw[, A2]), so
    the best-fit residual at that Rg is one exact linear solve -- cheap. Scanning Rg from
    ``qRg ~ 0.3`` (nearly flat) to ``qRg ~ qrg_hi`` (deep into a large particle's oscillations)
    and returning the ``n_keep`` lowest-residual grid points gives least_squares starts that
    reach the global basin even when the P(q) oscillates fast, where a few q-scaled starts
    miss it for a large Mie particle. Rg values whose optimal inv_Mw is non-physical
    (<= 0) are rejected. ``qrg_hi = 50`` covers Rg up to ~1.6 um (532 nm / water / 150 deg) --
    beyond typical SLS; the grid density (n_grid over the log range) keeps a few points per Mie
    oscillation across it. A particle larger still would escape the grid, but such a fit sits
    deep past the form-factor minima where the deep-minimum reliability gate flags Mw/A2 anyway.

    The scan rests on the problem being separable (Golub & Pereyra 1973): the residual
    minimized over the linear parameters at a fixed Rg is their reduced, variable-projection
    functional r2(alpha) = min over a of r(a, alpha) (Eq. (2.6), p. 416), and by their Theorem
    2.1 (p. 416), where the design has constant rank, a global minimizer of r2 gives the full
    problem's. Their p. 430 also recommends starting the linear parameters at the node's own
    least-squares solution; this helper returns Rg alone, and its caller starts inv_Mw (and A2)
    from its linear Zimm/Debye seed instead. Not from the source, and checked only against
    planted round trips: the node grid itself (an exhaustive search down to its spacing), its
    extent (qRg 0.3 to ``qrg_hi``), its density ``n_grid``, the kept count ``n_keep`` and the
    skip of a node whose solve gives inv_Mw <= 0, a bound the paper's unconstrained problem
    has no counterpart for.
    """
    q = np.asarray(q, dtype=float)
    q_max = float(np.max(q)) if q.size else 0.0
    if not (math.isfinite(q_max) and q_max > 0):
        return []
    rg_grid = np.geomspace(_START_QRG_LO / q_max, qrg_hi / q_max, n_grid)
    a2_col = 2.0 * np.asarray(c, dtype=float)
    # Optional batched evaluator: one call for the whole grid's P matrix instead of n_grid
    # scalar recurrences. Numerically interchangeable with the per-node path (the batched
    # Mie recurrence reproduces each node's scalar series to ~machine precision, and the
    # SELECTED seeds are identical grid floats); everything downstream of P is unchanged.
    P_rows = None
    if P_of_rg_batch is not None:
        P_rows = np.asarray(P_of_rg_batch(rg_grid), dtype=float)
    costs = np.full(rg_grid.size, np.inf)
    for i, rg in enumerate(rg_grid):
        P = P_rows[i] if P_rows is not None else np.asarray(P_of_rg(rg), dtype=float)
        # P is FLOORED (`_floored_inverse`, the floor every start grid applies; not the whole
        # node dropped) where the form factor grazes a null at a measured angle, for two
        # reasons: (a) a sphere P(q) has EXACT zeros, so a single grazing
        # angle would discard a competitive (possibly true-basin) Rg seed outright; (b)
        # keep-vs-drop would be a knife-edge decision on a ulp-scale quantity (batch and
        # scalar P can differ at ~1e-14 near the 1e-12 threshold), whereas flooring
        # deprioritizes a grazing node smoothly via its large-but-finite residual.
        inv_p = _floored_inverse(P)
        if not np.all(np.isfinite(inv_p)):
            continue                            # non-finite P (should not occur) -> skip node
        X = np.column_stack([inv_p, a2_col]) if thermodynamic else inv_p[:, None]
        beta, *_ = np.linalg.lstsq(X, yn, rcond=None)
        if not _physical_inv_mw(beta[0]):   # non-physical/non-finite amplitude
            continue
        resid = X @ beta - yn
        costs[i] = float(resid @ resid)
    # Stable: exactly-equal costs (the floored 1/P saturates over a run of large-Rg nodes)
    # then keep grid order.
    order = np.argsort(costs, kind='stable')
    return [float(rg_grid[i]) for i in order[:n_keep] if math.isfinite(costs[i])]


def _echoed_optics(rayleigh_results) -> Tuple[float, float]:
    """The (wavelength_nm, solvent_refractive_index) pair echoed onto a form-factor
    result — and, for Mie/core-shell, fed to the P(q) kernel's optical context.

    Normally the set is optically uniform and this is just the shared pair. The data
    model permits per-measurement optics (e.g. runs merged from two instruments); then
    the pair with the LARGEST k = n/λ is returned, so the plot layer's back-scatter
    cap 2k stays ≥ every measured q (each point's q ≤ 2k of its own optics) and the
    drawn model curve can never be truncated below a measured datum (reading the first
    entry instead could hand the plot a k belonging to a different measurement than the
    one defining q_max). Pairs are sorted before the max so ties break deterministically.
    """
    pairs = sorted({(float(r.wavelength_nm), float(r.solvent_refractive_index))
                    for r in rayleigh_results})
    return max(pairs, key=lambda p: p[1] / p[0])


#: The finite-difference scheme of a form-factor fit's solver Jacobian: central differences.
_FF_JAC_SCHEME = '3-point'

# The relative step of the central differences (`_FF_JAC_SCHEME`) that form the solver Jacobian
# of every form-factor fit without an analytic one, the Mie fit and every shape-fit polish.
# Rounding (delta/h, delta the kernel's relative error) and truncation (gamma h^2/6, Dennis &
# Schnabel 1996, Lemma 4.2.2, p. 79) balance at h = delta^(1/3) (their Eq. 5.6.4, p. 105, set for
# central differences on p. 106): 9e-4 for the Mie and coated kernels' delta of about 7e-10. One
# measured step for three kernels, it forms every size and shape column within 2.3e-3 from 0.2 to
# 80 nm but the ellipsoid's axial ratio at Rg <= 0.8 nm, which no step forms; the default forward
# step formed only rounding at a few nm, and pointed the core-shell's size column the wrong way.
_FF_JAC_REL_STEP = 9.0e-4


def form_factor_analysis(
    rayleigh_results,
    model: str = ff.SPHERE,
    estimator: str = 'hc3',
    cond_limit: float = unc.COND_LIMIT,
    m: Optional[float] = None,
    *,
    mie_p_min: float = MIE_FIT_P_MIN,
    form_factor_min_size_nm: float = FORM_FACTOR_MIN_SIZE_NM,
) -> FormFactorResult:
    """Fit the full form factor P(q) to Kc/dR across angles (and concentrations).

    The model is ``Kc/dR(q, c) = 1/(Mw P(q; Rg)) + 2 A2 c``. It is nonlinear in Rg (P is),
    so the parameters are found by least squares seeded from the linear Zimm/Debye
    estimate; the sphere and coil fits hand the solver the exact Jacobian
    (``form_factor.form_factor_dP_drg`` for the Rg column), the Mie fit central differences
    at the relative step ``_FF_JAC_REL_STEP``. With ONE concentration the ``+2 A2 c`` term
    is not separable from 1/Mw at q -> 0, so that fit is APPARENT (2 parameters: 1/Mw_app, Rg) exactly like the
    Debye/Guinier apparent plots; with two or more concentrations the full 3-parameter
    model is fit and the result is THERMODYNAMIC. Rg (and the sphere radius R) are
    scale-independent and survive an uncalibrated run; Mw / A2 inherit the usual
    calibration gate.

    Inputs not prescribed by the source: the deep-minimum reliability floor
    ``MIE_FIT_P_MIN`` (0.05; no source prints a floor on P(q)), the size floor
    ``FORM_FACTOR_MIN_SIZE_NM`` (0.155 nm, this program's DLS floor
    ``CUMULANT_MIN_RH_NM`` converted to an Rg), the sphere model's limit
    ``SPHERE_FIRST_MINIMUM_QRG`` (the form factor's first minimum, a mathematical value;
    suppressing Mw/A2 reliability past it is the program's choice), and the unweighted least
    squares on the normalised ordinate, where Pedersen 1997 Eq. 1 (p. 174) minimises a
    chi-square weighted by each point's standard deviation (the floor is this program's
    stand-in for that weighting near a minimum); prescribed: the model
    Kc/dR = 1/(Mw P) + 2 A2 c (Chu 1991 Eq. 2.1.8, p. 18). Not yet read against a source:
    the seed from the linear Zimm/Debye estimate, the Rg-grid multistart, the bounds and
    the solver tolerances. The Mie Jacobian's relative step ``_FF_JAC_REL_STEP`` is the
    program's, derived from the kernels' measured precision.

    Where the ± comes from: where every fitted point is a mean of two runs or more with a
    standard error (the series' replicate record), from those standard errors carried
    through the unweighted fit's linearization about its solution, theta_hat ~ theta + J+ e
    with J the Jacobian the covariance is formed on (below), u(Kc/dR) = (Kc/dR) r at each
    point, r the relative standard error of its excess (Draper & Smith 1998, § 9.2, p. 224;
    JCGM 100:2008, § 5.1.2, Eq. 10; both print the form for a linear map, and its use on this
    nonlinear fit's first-order linearization, with a measured standard error at each point,
    is this program's derivation), its basis 'repeats' with the counts (`n_replicates`,
    `n_replicates_max`); otherwise from the scatter of the points about the fitted curve
    ('fit'). Below the size floor the fit with the size held at its bound (`_held_size_ses`)
    takes the same basis.

    Parameters
    ----------
    rayleigh_results : RayleighRatioResult or sequence of them
        One per concentration (a c = 0 solvent reference is ignored). One non-zero
        concentration -> apparent fit (1/Mw_app, Rg); two or more -> thermodynamic fit
        (1/Mw, Rg, A2). A series with no concentration entered is read only when no
        series with one is shown, the first in load order, apparent and with Mw on an
        arbitrary concentration scale; one it does not read is left out and recorded
        (`form_factor_series`, the rule, and `series_without_concentration`).
    model : str
        'sphere' (solid sphere; returns geometric R and Rg), 'debye' (Gaussian coil;
        returns Rg), or 'mie' (full Mie sphere -- the general large-x / high-contrast case;
        returns geometric R and Rg, and REQUIRES ``m``). See analysis/form_factor.py.
    estimator : str
        Covariance estimator for a ± from the scatter about the fit, 'hc3' (default) or 'ols'
        (opt-in, invariant 8 clause A); not read for a ± from the points' repeats. Recorded
        on the result either way.
    cond_limit : float
        Numerical-health ceiling on the fit Jacobian's condition number.
    m : float, optional
        Relative refractive index ``n_solute/n_medium`` -- REQUIRED for model='mie' (it enters
        the Mie scattering arithmetic), unused otherwise. A FIXED user-supplied input, never
        fitted (invariant 3).
    mie_p_min, form_factor_min_size_nm : float
        The Mie deep-minimum floor on the fitted P(q) and the size floor (defaults
        ``MIE_FIT_P_MIN`` and ``FORM_FACTOR_MIN_SIZE_NM``), echoed on the result.

    Returns
    -------
    FormFactorResult

    Raises
    ------
    ValueError
        For an unknown model, model='mie' without a valid ``m``, or fewer than two angles
        (a two-parameter shape fit needs at least two distinct q-points to constrain Rg).
    """
    if model == ff.ELLIPSOID:
        raise ValueError(
            "the ellipsoid model is not fit by form_factor_analysis (it returns a single "
            "result, but an ellipsoid P(q) fit is multi-valued); call "
            "ellipsoid_form_factor_analysis, which returns a LIST of zones."
        )
    if model not in ff._RG_ONLY_MODELS and model != ff.MIE:
        raise ValueError(
            f"unknown form-factor model {model!r}; expected one of "
            f"{ff._RG_ONLY_MODELS + (ff.MIE,)}."
        )
    if model == ff.MIE and not (m is not None and math.isfinite(m) and m > 0):
        raise ValueError(
            "the Mie form-factor fit needs the relative refractive index m = "
            "n_solute/n_medium (a positive finite number, from the hand-entered solute "
            "refractive index); it is unset."
        )
    if isinstance(rayleigh_results, RayleighRatioResult):
        rayleigh_results = [rayleigh_results]

    q2, c, y, q, n_conc, n_ang, thermodynamic, drop_notes, design = _form_factor_inputs(
        rayleigh_results)
    kept = design.kept
    # Parameters: p = 2 (apparent 1/Mw, Rg) or 3 (thermodynamic +A2). Need >= 2 distinct
    # angles to constrain the shape Rg (two q-points, as Debye/Zimm need for their slope),
    # and >= p total points for identifiability. With >= 2 angles the apparent case has
    # n_points = n_ang >= 2 = p, and the thermodynamic case (n_conc >= 2) has >= 4 >= 3
    # points -- so a single angle floor of 2 covers both. (An SE from the scatter needs a
    # point left over, n - p >= 1; a fit with none, n = p, reports the point estimate with no
    # such SE, like a 2-angle Debye, while an SE from the points' repeats needs none.) This
    # matches zimm_analysis, which accepts 2 angles x >= 2 concentrations.
    if n_ang < 2:
        raise ValueError(
            "Form-factor P(q) fit needs at least two angles to resolve the shape; "
            f"got {n_ang}."
        )
    all_calibrated, all_dn_dc_supplied, all_blank_measured = _aggregate_scale_flags(kept)
    all_c_supplied = all(bool(getattr(r, 'concentration_supplied', True)) for r in kept)
    # Optical context: the Mie P(q) needs it in the arithmetic (size parameter + angle),
    # and it is echoed on EVERY result, the sphere and coil included, so the plot layer
    # can cap its model grid at back-scatter q = 2k. n_solute is Mie provenance.
    wl_nm, n_med = _echoed_optics(design.considered)
    n_sol = (m * n_med) if (model == ff.MIE and m is not None) else None

    # Fit a NORMALIZED ordinate yn = y / y_scale so the optimization is well-scaled at
    # any ordinate scale; the factor multiplies only 1/Mw and A2 and leaves Rg untouched.
    # Rescaled back to physical units after the fit. Why it refuses rather than falling
    # back to 1.0: see _ordinate_scale.
    y_scale = _ordinate_scale(y)
    yn = y / y_scale
    # On the repeats' basis each normalized ordinate's standard error, to first order in the
    # relative standard error r of its excess: u(yn) = yn r (a reciprocal of the excess). Both
    # covariance sites take it, the full fit's above the size floor and the held-size fit's
    # below it; the seed fits carry no ±.
    basis = _points_basis(design.rel_se, design.n_rep)
    sens = None if basis.rel is None else yn * basis.rel

    # ---- seed from the linear Zimm/Debye estimate (robust starting point) ----
    if thermodynamic:
        A = np.column_stack([np.ones_like(q2), q2, c])
        seed = unc.multilinear_fit(A, yn, estimator, cond_limit).coeffs
        inv_mw0, b0, a2_0 = float(seed[0]), float(seed[1]), float(seed[2]) / 2.0
    else:
        lf = unc.linear_fit(q2, yn, estimator, cond_limit)
        inv_mw0, b0, a2_0 = float(lf.intercept), float(lf.slope), 0.0
    # Rg^2 = 3 b / a from the linear seed (Zimm relation); fall back to a mild default if
    # the seed is non-physical (noise), so least_squares always starts inside the domain.
    if math.isfinite(inv_mw0) and inv_mw0 > 0 and b0 / inv_mw0 > 0:
        rg0 = math.sqrt(3.0 * b0 / inv_mw0)
    else:
        rg0 = 10.0
    if not (inv_mw0 > 0 and math.isfinite(inv_mw0)):
        pos = yn[yn > 0]
        inv_mw0 = float(pos.min()) if pos.size else 1.0

    # ---- nonlinear least squares on the FULL (normalized) form-factor ordinate ----
    def _P(rg):
        if model == ff.MIE:
            return ff.mie_P(q, rg, m, wavelength_nm=wl_nm, n_medium=n_med)
        return ff.form_factor_P(model, q, rg)

    def residuals(theta):
        P = _P(theta[1])                                   # theta = (inv_mw, rg[, a2])
        a2 = theta[2] if thermodynamic else None
        return ff.model_ordinate(P, theta[0], a2, c) - yn

    # The sphere and coil fits take the exact Jacobian of the ordinate, its Rg column from
    # the kernels' own derivative (a finite difference of P is rounding noise at a few nm);
    # below the size floor it is the Guinier-limit design the conditioning takes there.
    def jacobian(theta):
        if not _size_above_floor(theta[1], form_factor_min_size_nm):
            return _guinier_design(q, c, theta, thermodynamic)
        P = _P(theta[1])
        cols = [1.0 / P, -theta[0] * ff.form_factor_dP_drg(model, q, theta[1]) / (P * P)]
        if thermodynamic:
            cols.append(2.0 * c)
        return np.column_stack(cols)

    # Mie: central differences at `_FF_JAC_REL_STEP` (`diff_step` is read for it alone).
    solver_jac = jacobian if model in ff._RG_ONLY_MODELS else _FF_JAC_SCHEME

    if thermodynamic:
        lb = [0.0, 0.0, -np.inf]
        ub = [np.inf, np.inf, np.inf]
    else:
        lb = [0.0, 0.0]
        ub = [np.inf, np.inf]

    def _make_theta0(rg_start):
        return ([inv_mw0, rg_start, a2_0] if thermodynamic else [inv_mw0, rg_start])

    # MULTI-START over Rg. The sphere AND Mie P(q) are MULTI-LOBED (minima enter the angular
    # range around qRg ~ 4.5 for the sphere, and Mie oscillates ever faster with size), so a
    # single start from the linear Rg seed can land in a WRONG local minimum and return a
    # badly-wrong Mw/Rg that still "converges", with no goodness-of-fit signal to catch it --
    # and Mie stays VALID past the minimum at high contrast, so a wrong-basin Mie fit would
    # sail through every reliability gate. The ordinate is LINEAR in (inv_Mw[, A2]) at FIXED
    # Rg, so profile the residual over a dense geometric Rg grid and seed least_squares from
    # the best grid points. The monotonic Debye coil keeps the cheap q-scaled starts.
    q_typ = float(np.median(q[q > 0])) if np.any(q > 0) else 1.0
    if model in (ff.SPHERE, ff.MIE):
        # Mie seeds via the batched grid evaluator (one lockstep recurrence sweep instead
        # of 180 scalar ones -- results-neutral, see _profile_rg_starts); the analytic
        # sphere P is cheap numpy already, so it keeps the per-node path.
        _P_batch = None
        if model == ff.MIE:
            def _P_batch(rg_arr):
                return ff.mie_P_batch(q, rg_arr, m, wavelength_nm=wl_nm, n_medium=n_med)
        rg_starts = _profile_rg_starts(_P, q, yn, c, thermodynamic,
                                       P_of_rg_batch=_P_batch) + [rg0]
    else:
        # Debye coil (monotonic P, no lobes): the cheap q-scaled spread suffices.
        rg_starts = [rg0] + [tgt / q_typ for tgt in (1.0, 2.0, 3.0, 4.0)]
    cands = []
    for rg_start in rg_starts:
        if not (rg_start > 0 and math.isfinite(rg_start)):
            continue
        # x_scale='jac' auto-scales the parameter-magnitude spread; tolerances: _FF_LS_TOL.
        cands.append(least_squares(residuals, _make_theta0(rg_start), jac=solver_jac,
                                   diff_step=_FF_JAC_REL_STEP,
                                   bounds=(lb, ub), method='trf', x_scale='jac',
                                   ftol=_FF_LS_TOL, xtol=_FF_LS_TOL, gtol=_FF_LS_TOL))
    # Keep the lowest-cost start; a non-finite cost sorts to +inf so a NaN first candidate
    # can never win over a finite one (a plain `cand.cost < best.cost` would, since any
    # comparison with NaN is False).
    res = min(cands, key=lambda c: c.cost if math.isfinite(c.cost) else float('inf'))

    # ---- rescale the fitted parameters back to physical (Kc/dR) units ----
    # Physical param = D @ theta_n with D = diag([y_scale, 1, y_scale]) (Rg is untouched);
    # its covariance transforms as D cov_n D (a linear reparameterization).
    inv_mw = float(res.x[0]) * y_scale
    rg = float(res.x[1])
    a2 = float(res.x[2]) * y_scale if thermodynamic else None
    mw = 1.0 / inv_mw if finite_positive(inv_mw) else float('nan')
    # Sphere and Mie are both solid spheres, so R = Rg*sqrt(5/3) is meaningful for both; the
    # Gaussian coil has no geometric radius (nan).
    r_geom = (ff.sphere_radius_from_rg(rg) if model in (ff.SPHERE, ff.MIE)
              else float('nan'))
    converged = bool(res.success and finite_positive(inv_mw)
                     and math.isfinite(rg) and rg > 0 and math.isfinite(mw))

    # Covariance -> SEs. Below the size floor a finite-difference Jacobian follows the machine's
    # rounding, so the exact Guinier-limit design stands in (`_guinier_design`, with the Mie
    # sphere's factor c(m)) and gives the conditioning verdict; Mw's and A2's covariance there
    # is the linear Guinier fit's (`_held_size_ses`). Above it, the solver's own Jacobian,
    # exact for the sphere and coil. On that Jacobian the covariance is the points' own
    # standard errors carried through the linearization, J+ G G' J+' (G = diag(u(yn)),
    # `sens`), where every point is averaged, else `estimator`'s sandwich of the residuals;
    # one record either way, whose reasons feed `absent` and `_ff_pm_withheld` alike.
    above_floor = _size_above_floor(rg, form_factor_min_size_nm)
    rg_factor = ff.mie_guinier_factor(m) if model == ff.MIE else 1.0
    jac = (res.jac if above_floor
           else _guinier_design(q, c, res.x, thermodynamic, rg_factor=rg_factor))
    jcov = (unc.jacobian_covariance(jac, res.fun, estimator, cond_limit) if sens is None
            else unc.covariance_from_points(jac, sens, cond_limit))
    cov_n, cond, well_cond = jcov.cov, jcov.cond, jcov.well_conditioned
    scale_vec = np.array([y_scale, 1.0, y_scale][:cov_n.shape[0]])
    cov = cov_n * np.outer(scale_vec, scale_vec)
    mw_se = rg_se = r_se = a2_se = None
    # Each value's own +/- (invariant 8). A size on its bound 0 or below the size floor is
    # the bound, not a measurement, and carries none: there a linearized SE grows as 1/Rg.
    # Mw and A2 then carry the +/- of the fit with the size held at its bound, its noise
    # read from the fit with the size free (`_held_size_ses`); every value stays, flagged by
    # the size floor's note (`_size_above_floor`).
    if np.all(np.isfinite(cov)) and converged and above_floor:
        p = cov.shape[0]
        # Mw = 1/inv_mw (nonlinear reciprocal -> MC-validated, invariant 8) and A2.
        mw_se, a2_se = _collapse_ses(cov_n, inv_mw, y_scale, thermodynamic)
        # Rg is a direct fit parameter; R = Rg*sqrt(5/3) is a linear scaling of it (sphere
        # and Mie -- both solid spheres; the coil has no geometric radius).
        jac_rg = np.zeros(p); jac_rg[1] = 1.0
        rg_se = unc.se_or_none(unc.propagate(jac_rg, cov))
        if model in (ff.SPHERE, ff.MIE) and rg_se is not None:
            r_se = rg_se * ff._RG_TO_R
        # Each read off one parameter's variance, absent for that parameter's own word: ''
        # where the gate let it through, which the mint rule names a value that is not
        # finite should it still come out None (`no_pm_notes`).
        absent = {'mw_se': jcov.se_absent[0], 'rg_se': jcov.se_absent[1],
                  'a2_se': jcov.se_absent[2] if thermodynamic else ''}
    else:
        absent = _ff_pm_withheld(res.success, inv_mw, mw, rg, above_floor, jcov)
        if absent is None:                      # the size alone rests on its bound
            mw_se, a2_se, absent = _held_size_ses(q, c, yn, inv_mw, y_scale, thermodynamic,
                                                  estimator, cond_limit, point_sens=sens)
            absent['rg_se'] = _size_floor_reason('rg')

    # ---- flags + regime indicator ----
    # R^2 on the NORMALIZED ordinate the fit actually minimized (res.fun and yn share the
    # y_scale, so the ratio — and R^2 — is scale-invariant either way).
    ss_res = float(np.sum(res.fun ** 2))
    ss_tot = float(np.sum((yn - yn.mean()) ** 2))
    r2 = unc.r_squared_or_nan(ss_res, ss_tot)
    qrg_max = float(np.max(q) * rg) if (math.isfinite(rg) and rg > 0) else float('nan')

    # Reliability of the shape fit past a form-factor minimum. Sphere: flag when the largest
    # qRg passes the first minimum (Mw/zero-location trade off; R^2 does not catch it). Mie:
    # flag when the FITTED P(q) dips to a deep minimum in the angular range -- there the
    # ordinate 1/(Mw P) is noise-dominated and the Mw/A2 fit is ill-conditioned; that one
    # criterion covers both the low-contrast (m -> 1 -> RDG-like zero) and high-contrast
    # (deep first Mie minimum) failure modes. The size floor is the LOWER
    # tail of the same predicate and applies to EVERY model, the monotonic Debye coil
    # included: a sub-molecular Rg is not a shape result whatever P(q) does. Rg still reported.
    past_first_min = math.isfinite(qrg_max) and qrg_max > SPHERE_FIRST_MINIMUM_QRG
    if model == ff.SPHERE:
        form_factor_valid = above_floor and not past_first_min
    elif model == ff.MIE:
        mie_min_p = (float(np.min(_P(rg)))
                     if (math.isfinite(rg) and rg > 0 and converged) else float('nan'))
        form_factor_valid = above_floor and not (math.isfinite(mie_min_p)
                                                 and mie_min_p < mie_p_min)
    else:
        form_factor_valid = above_floor   # Debye coil (monotonic P) — no minimum above it

    scaled = ('mw_g_per_mol', 'a2_mol_mL_per_g2')
    notes: list = list(drop_notes)
    notes += scale_notes(kept, mw=scaled[:1], a2=scaled[1:], scale_free=('rg_nm',))
    if not res.success:
        not_converged = Note('ff_not_converged', scaled + ('rg_nm',))
        notes.append(not_converged)
        _warn_note(not_converged, stacklevel=2)
    elif not converged:
        notes += _nonphysical_notes(inv_mw, mw, (('Rg', rg),), scaled + ('rg_nm',))
    if thermodynamic and a2 is not None and not math.isfinite(a2):
        notes.append(Note('a2_not_finite', scaled[1:]))
    # The design's conditioning is its own criterion and is named beside the shape-fit
    # reasons, never instead. Between those two the size floor outranks the minimum: a
    # collapsed fit trips NEITHER minimum, so describing it as "past the first minimum"
    # would state the opposite of what happened (qRg_max -> 0).
    if not well_cond:
        notes.append(_ff_ill_conditioned_note(cond, cond_limit, scaled))
    if not above_floor:
        notes.append(_sub_molecular_note('Rg', rg, scaled + ('rg_nm',),
                                         form_factor_min_size_nm))
    elif not form_factor_valid and model == ff.MIE:
        notes.append(Note('deep_minimum', scaled, {'limit': float(mie_p_min)}))
    elif not form_factor_valid:
        notes.append(Note('past_first_minimum', scaled,
                          {'qrg': float(qrg_max), 'limit': float(SPHERE_FIRST_MINIMUM_QRG)}))
    # R's ± is Rg's times sqrt(5/3), so it is absent for Rg's reason.
    notes += no_pm_notes(('mw_se', mw, mw_se, absent['mw_se']),
                         ('rg_se', rg, rg_se, absent['rg_se']),
                         ('r_se', r_geom, r_se, absent['rg_se']),
                         ('a2_se', a2, a2_se, absent['a2_se']))

    return FormFactorResult(
        model=model, is_apparent=not thermodynamic, converged=converged,
        mw_g_per_mol=float(mw), rg_nm=float(rg), r_nm=float(r_geom),
        a2_mol_mL_per_g2=a2,
        q_nm_inv=q, kc_over_dR=y, concentrations_g_per_mL=c,
        n_points=int(q.size), n_concentrations=n_conc, n_angles=n_ang,
        qrg_max=qrg_max, r_squared=float(r2), form_factor_valid=form_factor_valid,
        calibrated=all_calibrated,
        dn_dc_supplied=all_dn_dc_supplied, blank_measured=all_blank_measured,
        concentration_supplied=all_c_supplied,
        series_without_concentration=design.n_without,
        standard_index_known=all(bool(getattr(r, 'standard_index_known', True))
                                 for r in kept),
        derived_provenance=_shared_derived_provenance(design.considered),
        blank_provenance=_shared_blank_provenance(design.considered),
        # Rg/R survive uncalibrated, dn/dc-absent and concentration-absent runs alike (the
        # ordinate scale cancels -- the same normalization the y_scale rescaling above
        # already encodes); Mw needs every scale known, a physical (converged, inv_mw>0)
        # fit, a well-conditioned Jacobian (invariant 4), and a fit within the sphere
        # form factor's first minimum (past it Mw is ill-conditioned).
        # `blank_measured` joins them, and unlike the scales it also gates the SIZE:
        # an unmeasured blank is ADDITIVE, so it does not cancel in the ordinate
        # normalization the sizes rely on (angle-dependence is an extra, not the reason).
        mw_reliable=compose_reliability(
            blank_measured=all_blank_measured, calibrated=all_calibrated,
            dn_dc_supplied=all_dn_dc_supplied, concentration_supplied=all_c_supplied,
            well_conditioned=well_cond, converged=converged, method=(form_factor_valid,)),
        # Absolute A2 (thermodynamic only) shares Mw's calibration/conditioning/validity gates
        # but carries its OWN finiteness check -- the unbounded virial parameter can diverge
        # while Mw stays finite (mirrors ZimmBerryResult.a2_reliable). Always False when
        # apparent (single c resolves no A2).
        a2_reliable=compose_reliability(
            blank_measured=all_blank_measured, calibrated=all_calibrated,
            dn_dc_supplied=all_dn_dc_supplied, well_conditioned=well_cond,
            converged=converged, finite=(a2,), method=(thermodynamic, form_factor_valid)),
        # The floor's tail is the one that condemns the SIZE, so it -- not the whole
        # form_factor_valid -- gates the Rg offer.
        rg_reliable=compose_reliability(
            blank_measured=all_blank_measured, converged=converged, method=(above_floor,)),
        mw_se=mw_se, rg_se=rg_se, r_se=r_se, a2_se=a2_se, se_estimator=estimator,
        mw_se_kind=basis.kind, rg_se_kind=basis.kind, r_se_kind=basis.kind,
        a2_se_kind=basis.kind, n_replicates=basis.n_min, n_replicates_max=basis.n_max,
        well_conditioned=well_cond, cond=cond,
        notes=tuple(notes),
        # m/n_solute are Mie-only provenance (None for the analytic models; m is a fixed
        # user input, not fitted). The wavelength/medium pair is echoed for EVERY model so
        # the plot layer can form k = 2πn/λ and cap the drawn grid at q = 2k.
        m=(m if model == ff.MIE else None),
        n_solute=n_sol, n_medium=float(n_med),
        wavelength_nm=float(wl_nm),
        mie_p_min=float(mie_p_min), form_factor_min_size_nm=float(form_factor_min_size_nm),
    )


# --------------------------------------------------------------------------------------
# Ellipsoid-of-revolution form-factor fit. A shape-from-scattering inverse is NOT
# single-valued: at low-to-moderate qRg a prolate and an oblate ellipsoid (and a sphere)
# reproduce the same P(q). So this returns a LIST, one EllipsoidFormFactorResult per zone of
# axial ratios the data allow, read off the profile of the weighted fit's sum of squares over
# the whole axis, each with the confidence at which the data exclude it, like the DPLS
# ellipsoid inverse (analysis/depolarization) in naming none silently; a no-fit a single
# `converged=False` sentinel.

# The axial ratio's search extent (epsilon = polar/equatorial), wide but finite. A zone that
# reaches either bound is open on that side: the bounds are the extent of the search, never
# a filter on its zones.
ELLIPSOID_EPS_MIN = 0.05
ELLIPSOID_EPS_MAX = 20.0
# The start grid (`_ellipsoid_grid`), search settings with no published source. Rg runs
# geometrically over the sphere and Mie profile's extent in qRg_max, `_START_QRG_LO` to
# `_START_QRG_HI`, the axial ratio over [ELLIPSOID_EPS_MIN, ELLIPSOID_EPS_MAX] with an odd
# count, so eps = 1 is the middle node; the density is the one measured to return every
# planted shape of a noise-free benchmark, kept. The grid seeds the shape profile and starts
# the weighting cycles.
_ELLIPSOID_N_RG = 150
_ELLIPSOID_N_EPS = 31
# The shape profile's nodes (`_shape_profile`): 121 axial ratios geometric over the search
# extent, eps = 1 the middle node, about fourteen nodes per factor of two, the profile read
# on a log axis. A setting with no published source; a zone's edges are solved on the
# profile within the bracket of two neighbouring nodes.
_ELLIPSOID_PROFILE_NODES = np.geomspace(ELLIPSOID_EPS_MIN, ELLIPSOID_EPS_MAX, 121)

# The confidence at which a rival zone leaves play: the zones in play are the shapes whose
# profile lies within the drop level, S_best (1 + t^2 / (N - P)) with t this confidence's
# two-sided Student-t quantile, so a shape the data exclude at more than this confidence is
# out of the verdict and the across-shape ranges and carries no +/-, though a separate minimum
# there is still listed with its value, its interval and its exclusion confidence. The
# default of both shape fits' `zone_drop_confidence`, a documented, overridable choice with no
# published source (invariant 4).
ZONE_DROP_CONFIDENCE = 0.95


# --------------------------------------------------------------------------------------
# The zone engine of the two shape fits, the ellipsoid and the core-shell sphere, whose shape
# parameters the data can leave undetermined. Each is weighted least squares under a modelled
# variance (Carroll & Ruppert 1988), its zones read off the profile of the weighted sum of
# squares over the whole shape axis (Bates & Watts 1988 Eq. 6.3, p. 205), and every range is
# the profile range of that weighted fit.

def _ff_polish(fun, theta0, lb, ub, gtol=_FF_LS_TOL):
    """One `least_squares` polish with the shape fits' settings (trust-region reflective,
    `x_scale='jac'`, the `_FF_LS_TOL` stopping tolerances, `gtol` the gradient test's, None
    turning it off), its Jacobian central differences (`_FF_JAC_SCHEME`) at the relative step
    `_FF_JAC_REL_STEP` the Mie fit shares (scipy's second-order one-sided formula within a step
    of a bound); or
    None where it cannot start: residuals that are not finite at the start, or bounds that
    leave no room. Every polish of the ellipsoid and core-shell fits is this call."""
    try:
        return least_squares(fun, theta0, jac=_FF_JAC_SCHEME, diff_step=_FF_JAC_REL_STEP,
                             bounds=(lb, ub), method='trf', x_scale='jac',
                             ftol=_FF_LS_TOL, xtol=_FF_LS_TOL, gtol=gtol)
    except ValueError:
        return None


def _polish_to_the_cost(fun, theta0, lb, ub):
    """`_ff_polish`, continued past its gradient test: where the polish stopped on the gradient
    (status 1), it is polished again from there with that test off, to its relative cost and
    step tests alone, and the lower kept. The gradient test is absolute, |g v| < `_FF_LS_TOL`
    with g = J^T r, so it scales with the residuals and stops a near-exact fit in a flat
    direction early; the relative tests do not. A shape candidate's sum of squares decides the
    best zone and every exclusion, so it is polished to them (a noise-free ellipsoid at
    qRg_max 0.5 stopped on its node at S 4e-13 where its minimum is 7e-29)."""
    res = _ff_polish(fun, theta0, lb, ub)
    if res is None or getattr(res, 'status', None) != 1:
        return res
    more = _ff_polish(fun, res.x, lb, ub, gtol=None)
    if more is None:
        return res
    return more if (more.success and more.cost <= res.cost) else res


#: The most times a profile point's polish that stopped on its evaluation budget is polished
#: again from where it stopped (`_polish_past_the_cap`), each time with scipy's default budget
#: of 100 evaluations per free parameter, so a point costs at most three budgets. A bound on
#: one point's cost: on 436 planted fits over the shape fits' designs, sizes and noise every
#: such polish converged within one continuation (measured 2026-11-12), and one still on its
#: budget after two reads as not converged. A search setting with no published source.
_POLISH_CAP_CONTINUATIONS = 2


def _polish_past_the_cap(fun, theta0, lb, ub):
    """`_ff_polish`, continued past its evaluation budget: where the polish stopped on it
    (status 0) rather than on a stopping tolerance, it is polished again from its last point,
    at most `_POLISH_CAP_CONTINUATIONS` times. Every accepted step lowers the cost, so each
    continuation starts no higher than the last stopped. A profile point far from the zone's
    own (a dimension's bracket at several times its value, started from the point before it)
    can need more steps than one budget allows, and a point that does not converge reads its
    profile NaN and leaves the quantity with no range."""
    res = _ff_polish(fun, theta0, lb, ub)
    for _ in range(_POLISH_CAP_CONTINUATIONS):
        if res is None or res.status != 0:
            return res
        more = _ff_polish(fun, res.x, lb, ub)
        if more is None:
            return res
        res = more
    return res


def _below_best(s_value: float, s_best: float) -> bool:
    """True when a residual sum of squares lies below a polished one's by more than the
    polish's relative stopping tolerance `_FF_LS_TOL`: a better solution than the polish
    found, not the same one polished again."""
    return s_value < s_best * (1.0 - _FF_LS_TOL)


def _polish_width(x: float) -> float:
    """The width the polish resolves about a parameter value x: its relative stopping
    tolerance `_FF_LS_TOL` of |x|, and of 1 where |x| is below 1, so a value at zero keeps a
    width."""
    return _FF_LS_TOL * max(1.0, abs(x))


class _Held(NamedTuple):
    """A quantity a profile holds at a value v, as a parameterization of the remaining
    coordinates phi: `embed(v, phi)` is the fit's full parameter vector, `reduce(theta)` the
    remaining coordinates of a full vector, and `boxes(v)` their bounds at v, as a list of
    `(lb, ub)` pieces: one, or two either side of a kink in the parameterization."""
    embed: Callable[[float, np.ndarray], np.ndarray]
    reduce: Callable[[np.ndarray], np.ndarray]
    boxes: Callable[[float], List[Tuple[np.ndarray, np.ndarray]]]


def _held_parameter(lb: np.ndarray, ub: np.ndarray, k: int) -> _Held:
    """Hold the fit's parameter k; the others stay free within the bounds given."""
    keep = np.array([i for i in range(lb.size) if i != k])
    lb_rest, ub_rest = lb[keep], ub[keep]

    def embed(v, phi):
        theta = np.empty(lb.size)
        theta[keep] = phi
        theta[k] = v
        return theta

    return _Held(embed, lambda theta: np.asarray(theta, dtype=float)[keep],
                 lambda v: [(lb_rest, ub_rest)])


def _held_size(lb: np.ndarray, ub: np.ndarray, size_for, shape_lo: Optional[float] = None,
               shape_hi: Optional[float] = None, kink: Optional[float] = None) -> _Held:
    """Hold a dimension D(size, shape) at v by a one-dimensional reparameterization in place of
    an equality-constrained minimization: the size is `size_for(v, shape)`, the value that puts
    D at v for that shape, so the constraint holds exactly at every point, and the remaining
    coordinates are phi = (inv_Mw, shape[, A2]), the shape within the bounds given, narrowed
    to [`shape_lo`, `shape_hi`] where those are set. Where `size_for` has a kink in the shape at
    `kink` inside those bounds, the shape is held in two pieces, at or below it and at or above
    it, so the kink is a bound of each and no polish steps across it. A kink within the polish's
    resolution of a bound (`_polish_width`) lies on that bound: a zone whose point sits on the
    kink has its box reach that far past it (`_zone_bounds`), and a
    piece that thin is narrower than the polish resolves: where no start converges in it, the
    profile reads NaN there and the quantity forms no range."""
    rest = np.array([0, 2] + list(range(3, lb.size)))
    lb_rest, ub_rest = lb[rest].copy(), ub[rest].copy()
    if shape_lo is not None:
        lb_rest[1] = max(lb_rest[1], shape_lo)
    if shape_hi is not None:
        ub_rest[1] = min(ub_rest[1], shape_hi)
    boxes = [(lb_rest, ub_rest)]
    width = 0.0 if kink is None else _polish_width(kink)
    if kink is not None and lb_rest[1] + width < kink < ub_rest[1] - width:
        below, above = ub_rest.copy(), lb_rest.copy()
        below[1] = above[1] = kink
        boxes = [(lb_rest, below), (above, ub_rest)]

    def embed(v, phi):
        theta = np.empty(lb.size)
        theta[0], theta[1], theta[2] = phi[0], size_for(v, phi[1]), phi[1]
        theta[3:] = phi[2:]
        return theta

    return _Held(embed, lambda theta: np.asarray(theta, dtype=float)[rest], lambda v: boxes)


class _ProfileRun:
    """One quantity's profile sum of squares S~(v): the residual sum of squares minimized over
    every other parameter with the quantity held at v (Bates & Watts Eq. 6.3, p. 205), the
    callable `analysis.uncertainty.profile_interval` steps along.

    Each point is a continuous minimization from several starts, the lowest result kept, so it
    reads the lowest conditional minimum its starts reach: the parameters at the evaluated
    points nearest v below it and above it (`neighbours`), the continuation of Bates & Watts'
    profile algorithm (each point starts from the previous one's conditional estimates, A3.5,
    p. 303) taken from both sides, so no start rests on the last bit of two equal distances
    (a root search's trial point lies midway between two evaluated ones); the start-grid nodes
    `seeds(v)` returns with the quantity set to v; and every local minimum `scan(v)` returns,
    a scan over the shape at v with the linear parameters solved exactly (`_shape_scan`,
    `_linear_scan`). Where the remaining shape has two minima at v, a neighbour often sits in
    the higher one, and the scan reaches the lower. Each start is polished past its evaluation
    budget (`_polish_past_the_cap`), never read at its own grid or scan value, which sits at or
    above the profile and would narrow a range. A parameterization held in pieces
    (`_Held.boxes`, either side of a kink) is minimized over each piece with room, from every
    start, and the lower kept. A point at
    which a piece with room converges from no start reads NaN, so no range is formed from it;
    one outside the held parameterization's domain, where no piece leaves room, reads inf, a
    value the quantity cannot take. Every point's sum of squares and full parameters are kept
    in `points`, so a point below the solution it was stepped out from can re-polish that
    solution. Not from the source: the second neighbour, the scan and its starts."""

    def __init__(self, residuals, held: _Held, v_hat: float, theta_hat, s_start: float,
                 seeds=None, scan=None):
        self.residuals, self.held, self.seeds, self.scan = residuals, held, seeds, scan
        self.points = {float(v_hat): (float(s_start), np.asarray(theta_hat, dtype=float))}

    def neighbours(self, v: float) -> List[float]:
        """The evaluated points nearest v below it and above it, ascending: one where v is
        itself evaluated or one side holds none."""
        below = [u for u in self.points if u <= v]
        above = [u for u in self.points if u >= v]
        ends = set()
        if below:
            ends.add(max(below))
        if above:
            ends.add(min(above))
        return sorted(ends)

    def __call__(self, v: float) -> float:
        v = float(v)
        boxes = [(lb, ub) for lb, ub in self.held.boxes(v) if np.all(ub > lb)]
        if not boxes:
            return math.inf        # no remaining coordinates put the quantity at v
        starts = [self.points[u][1] for u in self.neighbours(v)]
        starts += list(self.seeds(v)) if self.seeds else []
        starts += list(self.scan(v)) if self.scan else []
        best = None
        for lb, ub in boxes:
            piece = None
            for theta0 in starts:
                res = _polish_past_the_cap(lambda phi: self.residuals(self.held.embed(v, phi)),
                                           np.clip(self.held.reduce(theta0), lb, ub), lb, ub)
                if res is None or not (res.success and math.isfinite(res.cost)):
                    continue
                if piece is None or res.cost < piece.cost:
                    piece = res
            if piece is None:
                return float('nan')
            if best is None or piece.cost < best.cost:
                best = piece
        s = 2.0 * float(best.cost)
        self.points[v] = (s, self.held.embed(v, best.x))
        return s


class _ShapeQuantity(NamedTuple):
    """One reported quantity of a shape fit, in the fit's normalized units: `held(theta)` the
    parameterization that holds it about the zone's point theta (None where it is undefined
    there), `value(theta)` its value, `gradient(theta)` its derivative in theta (its classical
    standard error, the scale Bates & Watts' profile algorithm steps by, A3.5, p. 303),
    `extent` the search extent at which its profile opens, `seeds` the start-grid starts
    of a profile point as a function of v (None for a quantity the grid does not span), and
    `scan` the starts of a profile point's scan at v (`_shape_scan`, `_linear_scan`), kept
    apart from `seeds`."""
    held: Callable[[np.ndarray], Optional[_Held]]
    value: Callable[[np.ndarray], float]
    gradient: Callable[[np.ndarray], np.ndarray]
    extent: Tuple[float, float]
    seeds: Optional[Callable[[float], List[np.ndarray]]]
    scan: Callable[[float], List[np.ndarray]]


def _quantity_range(residuals, quantity: _ShapeQuantity, theta, s_hat: float, dof: float,
                    cov_ols):
    """One quantity's range at one standard error, |tau| <= 1 (the rule is
    `analysis.uncertainty.profile_t_level`'s), about a zone's point theta
    (`analysis.uncertainty.profile_interval`), measured against the zone's own sum of squares
    `s_hat` with its own variance s^2 = s_hat / (N - P); returns its `(lower, upper)`
    half-widths in normalized units, a side None where it opens, or None where no interval
    forms; the run that evaluated it; and why no interval formed, a key of
    `core.notes.NO_PM_REASONS` ('' beside one): the profile's own reason
    (`unc.profile_interval_and_reason`), or 'not_finite' where the quantity has no finite
    value at theta or no parameterization holds it there."""
    theta = np.asarray(theta, dtype=float)
    held = quantity.held(theta)
    v_hat = float(quantity.value(theta))
    if held is None or not math.isfinite(v_hat):
        return None, None, 'not_finite'
    s2 = s_hat / dof if (math.isfinite(dof) and dof > 0) else float('nan')
    step0 = unc.se_or_none(unc.propagate(quantity.gradient(theta), cov_ols))
    run = _ProfileRun(residuals, held, v_hat, theta, s_hat, quantity.seeds, quantity.scan)
    interval, reason = unc.profile_interval_and_reason(
        run, v_hat, s_hat, s2, dof, lower=min(quantity.extent[0], v_hat),
        upper=max(quantity.extent[1], v_hat), step0=step0)
    if interval is None:
        return None, run, reason
    return (interval.lower_half_width, interval.upper_half_width), run, ''


# The relative step of a central first difference, whose O(h^2) truncation and O(eps / h)
# rounding errors balance at h ~ eps^(1/3): a dimension's derivative in the shape.
_FD1_REL_STEP = float(np.finfo(float).eps) ** (1.0 / 3.0)


def _derivative(func, x: float) -> float:
    """d func / dx by a central difference of relative step `_FD1_REL_STEP`, one-sided where
    the central one leaves the function's domain (a NaN); NaN where neither forms. Only the
    scale a profile's first step is taken in reads it."""
    h = _FD1_REL_STEP * max(abs(x), 1.0e-300)
    for lo, hi in ((x - h, x + h), (x - h, x), (x, x + h)):
        d = (func(hi) - func(lo)) / (hi - lo)
        if math.isfinite(d):
            return float(d)
    return float('nan')


def _q_levels(q):
    """The distinct q of a design and each point's index into them, `(levels, back)`: a shape
    fit's kernel is evaluated once per distinct q, since a concentration series repeats its
    angles' q, and read back per point as `P(levels)[back]`."""
    levels, back = np.unique(np.asarray(q, dtype=float), return_inverse=True)
    return levels, back


# The most entries one shape fit's kernel memory holds (`_remember_kernel`), the oldest dropped
# first. A stored value is the kernel's own, so the bound changes how many evaluations are
# saved and never a number. An entry holds one value per distinct q of the fit's design, so at
# the bound the memory is about 60 MB at 24 distinct q and grows with their number.
_KERNEL_MEMORY_ENTRIES = 131_072


def _remember_kernel(kernel):
    """`kernel(a, b)`, a form factor of two floats at one fit's distinct q, remembered for that
    fit: a call with the same two floats, to the bit, returns the array the kernel returned for
    them, read-only, and does not evaluate it again. A shape fit asks for its form factor at a
    size and shape it has already evaluated many times over (a polish's finite differences in
    1/Mw and A2 move the ordinate, not the form factor), so the memory saves those evaluations
    and changes no number. Each fit builds its own and holds it only while it runs (nothing the
    fit returns refers to it), so no value crosses two fits and none is read at another fit's
    q. Arguments that are not two floats are passed to the kernel on every call and never
    stored; at most `_KERNEL_MEMORY_ENTRIES` are held, the oldest dropped first (the pattern of
    `analysis.mie._pi_tau_cached`)."""
    bound = _KERNEL_MEMORY_ENTRIES
    held: Dict[bytes, np.ndarray] = {}

    def remembered(a, b):
        if not (isinstance(a, float) and isinstance(b, float)):
            return kernel(a, b)
        key = struct.pack('<2d', a, b)
        out = held.get(key)
        if out is None:
            out = kernel(a, b)
            out.setflags(write=False)
            if len(held) >= bound:
                del held[next(iter(held))]        # dicts keep insertion order: the oldest
            held[key] = out
        return out
    return remembered


def _floored_inverse(P) -> np.ndarray:
    """1/P with P floored at 1e-12 where a form factor grazes a null at a measured angle, the
    floor every start grid applies: such a node keeps a large but finite sum of squares, so it
    is deprioritized smoothly rather than dropped on a ulp-scale decision."""
    return 1.0 / np.maximum(np.asarray(P, dtype=float), 1e-12)


def _physical_inv_mw(inv_mw):
    """True where a linear solve's 1/Mw is a positive finite number, elementwise: the one rule by
    which a start-grid or scan node that no physical fit reaches is skipped."""
    inv_mw = np.asarray(inv_mw, dtype=float)
    return np.isfinite(inv_mw) & (inv_mw > 0)


def _reduced_sum(inv_p, yn, c, sqrt_w, thermodynamic: bool):
    """The weighted variable-projection sum of squares at one (size, shape): at a fixed size and
    shape the ordinate inv_Mw / P [+ 2 A2 c] is linear in (inv_Mw[, A2]), so the weighted sum
    minimized over them is one linear solve, their reduced functional r2(alpha) = min over a
    of r(a, alpha) (Golub & Pereyra 1973, Eq. (2.6), p. 416). `inv_p` is 1/P at the points and
    `sqrt_w` the root of each point's weight. Returns (S, beta), beta the solution (inv_Mw,)
    or (inv_Mw, A2); (inf, None) where 1/P is not finite or the solve gives an inv_Mw that is
    not a positive finite number, a node no physical fit reaches."""
    inv_p = np.asarray(inv_p, dtype=float)
    if not np.all(np.isfinite(inv_p)):
        return math.inf, None
    X = np.column_stack([inv_p, 2.0 * c]) if thermodynamic else inv_p[:, None]
    Xw = X * sqrt_w[:, None]
    yw = yn * sqrt_w
    beta = unc._lstsq_coeffs(Xw, yw)
    if not _physical_inv_mw(beta[0]):
        return math.inf, None
    resid = Xw @ beta - yw
    return float(resid @ resid), beta


class _ShapeGrid(NamedTuple):
    """A shape fit's start grid: the size nodes (the ellipsoid's Rg, the core-shell's outer
    radius) and the shape nodes (the axial ratio, the core fraction), each ascending, and 1/P
    at every node (`inv_p`, (n_size, n_shape, N), floored by `_floored_inverse`); under one
    weighting (`_weighted_grid`) also each node's reduced sum of squares (`cost`, inf where
    skipped) and its linear solution by (size index, shape index)."""
    size: np.ndarray
    shape: np.ndarray
    inv_p: np.ndarray
    cost: Optional[np.ndarray] = None
    linear: Optional[Dict[Tuple[int, int], np.ndarray]] = None


def _weighted_grid(grid: _ShapeGrid, yn, c, sqrt_w, thermodynamic: bool) -> _ShapeGrid:
    """The start grid under one weighting: every node's weighted reduced sum of squares and
    linear solution (`_reduced_sum`). The grid itself is an exhaustive search down to its
    spacing; its extent and density are settings, not the source's (`_ELLIPSOID_N_RG` and
    siblings; Golub & Pereyra 1973's Theorem 2.1, p. 416, is what makes a grid in the
    nonlinear parameters alone a search of the whole problem)."""
    cost = np.full(grid.inv_p.shape[:2], np.inf)
    linear = {}
    for i in range(cost.shape[0]):
        for j in range(cost.shape[1]):
            s, beta = _reduced_sum(grid.inv_p[i, j], yn, c, sqrt_w, thermodynamic)
            if beta is not None:
                cost[i, j] = s
                linear[i, j] = beta
    return grid._replace(cost=cost, linear=linear)


def _grid_node(grid: _ShapeGrid, i: int, j: int, *, size=None, shape=None) -> np.ndarray:
    """The full normalized parameters (inv_Mw, size, shape[, A2]) of weighted grid node (i, j):
    its linear solution with its size and shape, either replaced where given."""
    lin = grid.linear[i, j]
    return np.array([lin[0], grid.size[i] if size is None else size,
                     grid.shape[j] if shape is None else shape, *lin[1:]], dtype=float)


def _zone_columns(grid: _ShapeGrid, shape_lo: float, shape_hi: float) -> List[int]:
    """The start grid's shape columns a zone's profile points start from: those inside
    [`shape_lo`, `shape_hi`], or the column nearest the interval's midpoint where none is."""
    cols = [j for j in range(grid.shape.size) if shape_lo <= grid.shape[j] <= shape_hi]
    if not cols:
        mid = 0.5 * (shape_lo + shape_hi)
        cols = [int(np.argmin(np.abs(grid.shape - mid)))]
    return cols


def _size_seeds(grid: _ShapeGrid, shape_lo: float, shape_hi: float, size_for):
    """The start-grid start of a profile point that holds a dimension at v: among the zone's
    shape columns (`_zone_columns`), the lowest node on the row nearest the size
    `size_for(v, shape)` that puts the dimension at v for that column's shape, with that size.
    One start, as the continuation is the other."""
    log_size = np.log(grid.size)
    cols = _zone_columns(grid, shape_lo, shape_hi)

    def at(v):
        cands = []
        for j in cols:
            size = size_for(v, float(grid.shape[j]))
            if not (math.isfinite(size) and size > 0):
                continue
            i = int(np.argmin(np.abs(log_size - math.log(size))))
            if math.isfinite(grid.cost[i, j]):
                cands.append((float(grid.cost[i, j]), i, j, size))
        if not cands:
            return []
        _cost, i, j, size = min(cands, key=lambda cand: cand[0])
        return [_grid_node(grid, i, j, size=size)]
    return at


#: The nodes of a profile point's scan over the shape (`_shape_scan`), across the zone's shape
#: interval. At a fixed value of a size quantity the remaining shape often has two minima (a
#: planted core-shell of outer radius 80 nm and core radius 40 nm, 1 % noise: core fractions
#: 0.855 and 0.489 at an outer radius of 79.6 nm), and the scan finds each one's basin for a
#: polish to start in. A search setting with no published source: on 240 planted core-shell
#: fits, a scan of 25 nodes read every size quantity's range as a brute-force profile does
#: (each point started from every evaluated point and from 17 shapes across the zone).
_PROFILE_SCAN_NODES = 25

#: How far above a scan's lowest sum a local minimum may lie and still be a start (`_scan_starts`),
#: as a factor. Each start costs a polish, and a scan's far minima are no competing basins: at a
#: held 1/Mw on the planted core-shell above, the start grid's table held 32 minima per point, at
#: 1, 1.8 and 4.2 times its lowest and the rest at 3.7e7 to 4e12, where the form factor nears a
#: null, and a fit took minutes. A search setting with no published source, measured 2026-11-17:
#: on that set and three planted core-shell fits whose 1/Mw edge a scan of the shape alone missed,
#: the outer radius's, Rg's and 1/Mw's edges at this factor are the brute-force profile's, as with
#: every minimum kept.
_PROFILE_SCAN_FACTOR = 10.0


def _local_minima(s) -> List[int]:
    """The local minima of sums `s` along one axis, ascending: each node with a finite sum no
    higher than each neighbour (`<=`, so every node of a run of equal minima is one). The rule
    the shape profile's starts (`_shape_profile`), its candidates (`_candidate_nodes`) and a
    profile point's scan (`_scan_minima`) read their minima by."""
    s = np.asarray(s, dtype=float)
    n = s.size
    return [i for i in range(n) if math.isfinite(s[i])
            and (i == 0 or s[i] <= s[i - 1]) and (i == n - 1 or s[i] <= s[i + 1])]


def _scan_minima(s) -> List[int]:
    """The local minima of a scan's sums `s` (`_local_minima`), of a run of equal minima only
    the first."""
    minima = _local_minima(s)
    # Two neighbouring minima are equal (each is no higher than the other): a run.
    return [k for k in minima if k - 1 not in minima]


def _table_minima(s) -> List[Tuple[int, int]]:
    """The local minima of a two-dimensional table of sums `s`: each node with a finite sum no
    higher than each of its up to eight neighbours, of a connected run of equal minima only its
    first node in index order; in index order."""
    s = np.asarray(s, dtype=float)
    n0, n1 = s.shape
    padded = np.full((n0 + 2, n1 + 2), np.inf)
    padded[1:-1, 1:-1] = s
    steps = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    is_min = np.isfinite(s)
    for di, dj in steps:
        is_min &= s <= padded[1 + di:1 + di + n0, 1 + dj:1 + dj + n1]
    out, seen = [], np.zeros_like(is_min)
    for i, j in zip(*np.nonzero(is_min), strict=True):
        if seen[i, j]:
            continue
        # Neighbouring minima are equal, so a run is a connected set of minima.
        out.append((int(i), int(j)))
        stack = [(int(i), int(j))]
        seen[i, j] = True
        while stack:
            a, b = stack.pop()
            for di, dj in steps:
                x, y = a + di, b + dj
                if 0 <= x < n0 and 0 <= y < n1 and is_min[x, y] and not seen[x, y]:
                    seen[x, y] = True
                    stack.append((x, y))
    return out


def _scan_starts(s, minima) -> list:
    """The local minima `minima` (indices into the sums `s`) that are a scan's starts: those
    whose sum is within `_PROFILE_SCAN_FACTOR` of the scan's lowest."""
    s = np.asarray(s, dtype=float)
    finite = s[np.isfinite(s)]
    if not finite.size:
        return []
    ceiling = _PROFILE_SCAN_FACTOR * float(np.min(finite))
    return [m for m in minima if s[m] <= ceiling]


def _shape_scan(at: '_ProfileAt', shape_lo: float, shape_hi: float, size_for):
    """The scan starts of a profile point that holds a dimension at v with the shape free: the
    shape at `_PROFILE_SCAN_NODES` nodes across [`shape_lo`, `shape_hi`] (geometric on a log
    axis), each node's size the held parameterization's own, `size_for(v, shape)`, and its
    linear parameters solved exactly by the weighted reduced sum (`_ProfileAt.reduced_at`,
    Golub & Pereyra 1973's reduced functional); every local minimum of the scan's sums
    (`_scan_minima`) within `_PROFILE_SCAN_FACTOR` of its lowest (`_scan_starts`) is a start,
    the full normalized parameters at its node. A node whose size is not a positive finite
    number, lies beyond the start grid's largest size (`_ShapeGrid.size`, the extent each size
    quantity's profile searches to, and where a coated sphere's series grows with the size), or
    whose solve gives no positive 1/Mw, is skipped."""
    fit = at.fit
    size_max = float(fit.grid.size[-1])
    nodes = (np.geomspace(shape_lo, shape_hi, _PROFILE_SCAN_NODES) if fit.log_axis
             else np.linspace(shape_lo, shape_hi, _PROFILE_SCAN_NODES))

    def scan(v):
        s = np.full(nodes.size, np.inf)
        thetas: List[Optional[np.ndarray]] = [None] * nodes.size
        for k, shape in enumerate(nodes):
            size = size_for(v, float(shape))
            if not (math.isfinite(size) and 0 < size <= size_max):
                continue
            s_k, beta = at.reduced_at(size, float(shape))
            if beta is not None:
                s[k] = s_k
                thetas[k] = np.array([beta[0], size, float(shape), *beta[1:]], dtype=float)
        return [thetas[k] for k in _scan_starts(s, _scan_minima(s))]
    return scan


def _linear_scan(at: '_ProfileAt', grid: _ShapeGrid, shape_lo: float, shape_hi: float,
                 k: int):
    """The scan starts of a profile point that holds a linear parameter at v, 1/Mw (`k` 0) or
    A2 (`k` 3), where the size and the shape are both free: the weighted start grid's nodes in
    the zone's shape columns (`_zone_columns`), their 1/P the grid's own, at each node the
    other linear parameter (A2 at a fixed 1/Mw, 1/Mw at a fixed A2) solved exactly by weighted
    least squares; every local minimum of that table of sums (`_table_minima`) within
    `_PROFILE_SCAN_FACTOR` of its lowest (`_scan_starts`) is a start, the full normalized
    parameters at its node. A node whose solve gives no positive 1/Mw is skipped
    (`_physical_inv_mw`, the reduced sum's rule). The solve is the one-column least-squares
    solution in closed form, over the whole table at once."""
    fit = at.fit
    cols = _zone_columns(grid, shape_lo, shape_hi)
    x = grid.inv_p[:, cols, :] * at.sqrt_w             # (size, shape, point), weighted 1/P
    yw = fit.yn * at.sqrt_w
    a2_col = 2.0 * fit.c * at.sqrt_w

    def scan(v):
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            if k == 0:
                inv_mw = np.full(x.shape[:2], v)
                r = v * x - yw
                if fit.thermodynamic:
                    a2 = -(r @ a2_col) / float(a2_col @ a2_col)
                    r = r + a2[..., None] * a2_col
            else:
                a2 = np.full(x.shape[:2], v)
                target = yw - v * a2_col
                inv_mw = (x @ target) / np.einsum('ijk,ijk->ij', x, x)
                r = inv_mw[..., None] * x - target
            s = np.einsum('ijk,ijk->ij', r, r)
        s = np.where(np.isfinite(s) & _physical_inv_mw(inv_mw), s, np.inf)
        out = []
        for i, j in _scan_starts(s, _table_minima(s)):
            theta = [float(inv_mw[i, j]), float(grid.size[i]), float(grid.shape[cols[j]])]
            if fit.thermodynamic:
                theta.append(float(a2[i, j]))
            out.append(np.array(theta, dtype=float))
        return out
    return scan


class _ShapeFit(NamedTuple):
    """One shape fit as the zone engine reads it, in its normalized parameters
    theta = (inv_Mw, size, shape[, A2]): `P(size, shape)` the form factor at the points, `c`
    and `yn` the concentrations and the normalized ordinate, `lb` and `ub` the bounds, `grid`
    the unweighted start grid's 1/P table, `nodes` the shape profile's nodes and `log_axis`
    whether its axis is ln(shape) or the shape itself, `size_floor` the size floor and `q_max`
    the largest q, `y_scale` the ordinate's normalization, `rg_of(theta)` the reported radius
    of gyration, `quantities(lb, ub, grid, at)` the zone's reported quantities with the shape
    bounded as `lb` and `ub` bound it, under the weighting of the weighted grid `grid` and the
    profile evaluator `at` (`_ProfileAt`) their profile points' scans read, and `sphere`
    whether the restricted fit at shape 1 (the ellipsoid's sphere) is formed."""
    P: Callable[[float, float], np.ndarray]
    c: np.ndarray
    yn: np.ndarray
    thermodynamic: bool
    lb: np.ndarray
    ub: np.ndarray
    grid: _ShapeGrid
    nodes: np.ndarray
    log_axis: bool
    size_floor: float
    q_max: float
    y_scale: float
    rg_of: Callable[[np.ndarray], float]
    quantities: Callable[[np.ndarray, np.ndarray, _ShapeGrid, Any], Dict[str, _ShapeQuantity]]
    sphere: bool

    def model(self, theta) -> np.ndarray:
        """The model ordinate inv_Mw / P [+ 2 A2 c] at theta, unweighted."""
        P = self.P(float(theta[1]), float(theta[2]))
        return ff.model_ordinate(P, theta[0], theta[3] if self.thermodynamic else None, self.c)

    def axis(self, shape):
        """The profile axis coordinate of a shape value (ln of it on a log axis)."""
        return np.log(shape) if self.log_axis else np.asarray(shape, dtype=float)

    def unaxis(self, x: float) -> float:
        """The shape value at an axis coordinate."""
        return float(math.exp(x)) if self.log_axis else float(x)

    def collapsed(self, theta) -> bool:
        """The fit's size at theta is below the size floor (`_size_above_floor`)."""
        return not _size_above_floor(float(theta[1]), self.size_floor)

    def accept(self, res) -> bool:
        """A polished solution the fit keeps: the solver succeeded with a positive inv_Mw and
        size and a finite cost. A solution on a bound is kept (the bounds are the search's
        extent), and so is one whose parameter overflowed, which the builder names
        (`_shape_fit_converged`)."""
        return bool(res.success and float(res.x[0]) > 0 and float(res.x[1]) > 0
                    and math.isfinite(res.cost))


def _shape_fit_converged(res, y_scale: float) -> bool:
    """A shape fit's solution is `converged`: the solver succeeded with a positive finite
    1/Mw (the normalized one times `y_scale`) whose reciprocal is finite (`_reciprocal`),
    and a positive finite size (the ellipsoid's Rg, the core-shell's outer radius, both
    the second parameter)."""
    size = float(res.x[1])
    return bool(res.success and not math.isnan(_reciprocal(float(res.x[0]) * y_scale))
                and math.isfinite(size) and size > 0)


# ---- the noise model -------------------------------------------------------------------

# What a shape fit of a set with usable replicates reports, its `noise_choice` argument and
# field: the fit under the replicates' variance function and the fit under equal relative
# noise combined (each range the hull of both, a zone in play where either keeps it, the
# lower exclusion confidence), the first fit alone, or the second alone. A set without
# usable replicates has the one fit under equal relative noise, whatever is asked. The two
# single-model choices' tokens are also the `noise_model` values a fit records.
SHAPE_NOISE_COMBINED = 'combined'
SHAPE_NOISE_REPLICATES = 'replicates'
SHAPE_NOISE_EQUAL_RELATIVE = 'equal_relative'
SHAPE_NOISE_CHOICES: Tuple[str, ...] = (SHAPE_NOISE_COMBINED, SHAPE_NOISE_REPLICATES,
                                        SHAPE_NOISE_EQUAL_RELATIVE)


def _check_noise_choice(noise_choice) -> None:
    """Refuse a `noise_choice` outside `SHAPE_NOISE_CHOICES`."""
    if noise_choice not in SHAPE_NOISE_CHOICES:
        raise ValueError(f"noise_choice must be one of {SHAPE_NOISE_CHOICES}, "
                         f"got {noise_choice!r}")


def shape_fit_noise_choice_applies(rayleigh_results) -> bool:
    """True when a shape fit of `rayleigh_results` takes the replicate arm
    (`_replicate_noise`), so its `noise_choice` decides what it reports; False where the
    points carry no usable replicates, or the set cannot be read as a shape fit's input."""
    if isinstance(rayleigh_results, RayleighRatioResult):
        rayleigh_results = [rayleigh_results]
    try:
        *_, y, _q, _n_conc, _n_ang, _thermo, _notes, design = _form_factor_inputs(
            rayleigh_results)
    except ValueError:
        return False
    return _replicate_noise(design.angle, design.c, y, design.rel_se,
                            design.n_rep)[1] is not None


def _replicate_noise(angle, c, y, rel_se, n_rep):
    """Which noise arm a shape fit takes, all or nothing: `(g, g_second, noise_model,
    refused)`, g each point's relative standard deviation under the arm's model up to one
    common factor, `g_second` the equal-relative-noise model the replicate arm also fits
    (None on the no-replicate arm), `noise_model` 'replicates' or 'equal_relative', and
    `refused` why a fit carrying replicate information took the no-replicate arm ('' where
    none was carried).

    Stored standard errors come first: where every point carries a stored relative standard
    error `rel_se` (finite and positive) of a mean of `n_rep` >= 2 runs, each point is a group
    of its own with the single-run relative SD rel_se sqrt(n_rep), the variance function
    (`analysis.uncertainty.fit_variance_function`) is fitted to them over angle, and each point
    takes g = VF(angle) / sqrt(n_rep), a mean of n_rep runs (Var of a mean, sigma^2 / n); its
    equal-relative model is then 1 / sqrt(n_rep). Otherwise, the points grouped by angle and
    concentration identity, where every group holds two points or more the replicates are read
    directly: each group's relative standard deviation is the sample SD of its ordinates over
    their mean, a group whose ordinates agree exactly (decided on the values,
    `analysis.uncertainty.replicate_mean_se`) refuses the arm ('no_spread'), and each point
    takes g = VF(angle). Otherwise g = 1, equal relative noise at every angle, refused 'mixed'
    where the set holds replicate information of both kinds, a mean of runs and points loaded
    more than once, but neither for every point, since the two cannot be read as one set of
    groups; 'no_spread' where a mean of two runs or more carries no standard error (its runs
    agreed exactly); 'incomplete' where replicate information of one kind is present but not
    for every point, or the variance function is not determined (fewer than three angles); and
    '' where none is."""
    angle = np.asarray(angle, dtype=float)
    y = np.asarray(y, dtype=float)
    rel = np.asarray(rel_se, dtype=float)
    counts = np.asarray(n_rep, dtype=int)
    ones = np.ones(y.size)
    a_id = _angle_identities(angle)
    c_id = _c_identities(c)
    has_se = np.isfinite(rel) & (rel > 0)
    if unc.points_carry_measured_se(rel, counts):
        root = np.sqrt(counts.astype(float))
        vf = unc.fit_variance_function(a_id, rel * root, counts)
        if vf is None:
            return ones, None, SHAPE_NOISE_EQUAL_RELATIVE, 'incomplete'
        return vf.relative_sd(a_id) / root, 1.0 / root, SHAPE_NOISE_REPLICATES, ''
    groups: Dict[Tuple[float, float], List[int]] = {}
    for i, (a, cc) in enumerate(zip(a_id, c_id, strict=True)):
        groups.setdefault((float(a), float(cc) if math.isfinite(cc) else -1.0), []).append(i)
    if all(len(members) >= 2 for members in groups.values()):
        x, sd, n = [], [], []
        for (a, _cc), members in groups.items():
            stats = unc.replicate_mean_se(y[members])
            if stats.sd is None:
                return ones, None, SHAPE_NOISE_EQUAL_RELATIVE, 'no_spread'
            x.append(a)
            sd.append(stats.sd / stats.mean)
            n.append(len(members))
        vf = unc.fit_variance_function(x, sd, n)
        if vf is None:
            return ones, None, SHAPE_NOISE_EQUAL_RELATIVE, 'incomplete'
        return vf.relative_sd(a_id), ones, SHAPE_NOISE_REPLICATES, ''
    stored = bool(np.any(counts >= 2))
    direct = any(len(members) >= 2 for members in groups.values())
    if stored and direct:
        refused = 'mixed'
    elif np.any((counts >= 2) & ~has_se):
        refused = 'no_spread'
    elif stored or direct:
        refused = 'incomplete'
    else:
        refused = ''
    return ones, None, SHAPE_NOISE_EQUAL_RELATIVE, refused


def _root_weights(g, mu, yn) -> np.ndarray:
    """The root of each point's weight w = 1 / (g^2 mu^2), mu the ordinate it is formed on,
    scaled to a mean weight of 1: the weights carry relative precision only, since every
    variance is estimated from the weighted residuals. Where mu is not a positive finite
    number the observed ordinate stands in, a fitted value no physical fit of positive data
    reaches."""
    mu = np.where(np.isfinite(mu) & (mu > 0), mu, yn)
    w = 1.0 / (g * g * mu * mu)
    return np.sqrt(w / np.mean(w))


def _gls_root_weights(fit: _ShapeFit, g) -> Optional[np.ndarray]:
    """Generalized least squares with estimated weights in two cycles (Carroll & Ruppert 1988,
    pp. 13-14 and 70, the number of cycles left to the experimenter): a preliminary fit
    weighted on the observed ordinate (the weighted start grid's lowest node, polished) gives
    fitted values mu0; the weights re-formed on mu0, the fit polished from that optimum gives
    mu1; the weights re-formed on mu1 are returned, to be held fixed as their F test of Eq. 2.17
    (p. 26) holds the full model's (p. 25). The weights are formed on the fitted mean, the mean
    their Eq. 2.1 (p. 10) is written in. None where the start grid holds no physical node."""
    sqrt_w = _root_weights(g, fit.yn, fit.yn)
    grid = _weighted_grid(fit.grid, fit.yn, fit.c, sqrt_w, fit.thermodynamic)
    if not np.any(np.isfinite(grid.cost)):
        return None
    i, j = np.unravel_index(int(np.argmin(grid.cost)), grid.cost.shape)
    theta = _grid_node(grid, int(i), int(j))
    for _cycle in range(2):
        res = _ff_polish(lambda th, s=sqrt_w: s * (fit.model(th) - fit.yn),
                         np.clip(theta, fit.lb, fit.ub), fit.lb, fit.ub)
        if res is not None and fit.accept(res):
            theta = np.asarray(res.x, dtype=float)
        sqrt_w = _root_weights(g, fit.model(theta), fit.yn)
    return sqrt_w


# ---- one fit's profile, candidates and zones -------------------------------------------

class _Profile(NamedTuple):
    """The shape profile on the fit's nodes: S~ at each node (inf where no size gives a positive
    inv_Mw) and the full normalized parameters at its minimum (None there)."""
    s: np.ndarray
    theta: List[Optional[np.ndarray]]


class _ProfileAt:
    """The shape profile S~ at any shape: the weighted sum of squares minimized over every other
    parameter with the shape held (Bates & Watts Eq. 6.3, p. 205; Raue et al. 2009's profile
    likelihood), the linear parameters by their weighted solve at each size (`_reduced_sum`)
    and the size by a bounded one-dimensional minimization in ln(size) from a start, refined
    within one start-grid step either side: continuous in the size, never the grid's own
    value."""

    def __init__(self, fit: _ShapeFit, sqrt_w, grid: _ShapeGrid):
        self.fit, self.sqrt_w = fit, sqrt_w
        self.log_size = np.log(grid.size)
        self.step = float(self.log_size[1] - self.log_size[0])
        # A refinement stopped at an error d in ln(size) leaves S above its minimum by about
        # S'' d^2 / 2. Over one grid step h, S changes by about S'' h^2 / 2 near a minimum,
        # so a stop at d = h sqrt(_FF_LS_TOL) leaves an error of _FF_LS_TOL times that change:
        # the polish's own relative stopping tolerance, on the scale the grid resolves.
        self.xatol = self.step * math.sqrt(_FF_LS_TOL)
        # Below qRg_max = sqrt(3 eps) the Guinier term is under the machine epsilon: P is 1
        # to the last bit there, so the reduced sum is flat and no lower size can do better.
        self.reach = min(math.log(math.sqrt(3.0 * float(np.finfo(float).eps)) / fit.q_max),
                         float(self.log_size[0]) - self.step)

    def reduced(self, u: float, shape: float):
        """`_reduced_sum` at size exp(u) and `shape`."""
        return self.reduced_at(math.exp(u), shape)

    def reduced_at(self, size: float, shape: float):
        """`_reduced_sum` at `size` and `shape`, 1/P floored (`_floored_inverse`)."""
        fit = self.fit
        return _reduced_sum(_floored_inverse(fit.P(size, shape)), fit.yn, fit.c, self.sqrt_w,
                            fit.thermodynamic)

    def around(self, u: float) -> Tuple[float, float]:
        """The bracket one grid step either side of ln(size) u, not below the reach; for a u a
        step or more below the reach (a collapsed polish), where the reduced sum is flat and
        that bracket would be empty, the bracket of the grid's smallest size (`bottom`)."""
        lo, hi = max(u - self.step, self.reach), u + self.step
        return (lo, hi) if lo < hi else self.bottom()

    def bottom(self) -> Tuple[float, float]:
        """The bracket of a start on the grid's smallest size: down to the reach, since a fit
        can collapse below the grid, as the polish can."""
        return self.reach, float(self.log_size[0]) + self.step

    def refine(self, shape: float, bracket: Tuple[float, float]):
        """`(S, theta)` of the size's minimization within `bracket` at `shape`; (inf, None)
        where no size there gives a positive inv_Mw."""
        # A size whose solve gives no positive inv_Mw reads S = inf; there the bounded Brent
        # search's parabolic step is NaN, its comparisons fail and it takes a golden-section
        # step instead, its designed fallback, so the invalid-value warning is not raised.
        with np.errstate(invalid='ignore'):
            found = minimize_scalar(lambda u: self.reduced(u, shape)[0], bounds=bracket,
                                    method='bounded', options={'xatol': self.xatol})
        u = float(found.x)
        s, beta = self.reduced(u, shape)
        if beta is None:
            return math.inf, None
        return s, np.array([beta[0], math.exp(u), shape, *beta[1:]], dtype=float)

    def refine_from(self, shape: float, u0: float):
        """`refine` within one grid step of ln(size) `u0` (`around`), the start itself kept
        where it is lower, so the result is never above the reduced sum at the start."""
        s, theta = self.refine(shape, self.around(u0))
        s0, beta = self.reduced(u0, shape)
        if beta is not None and not s0 >= s:
            return s0, np.array([beta[0], math.exp(u0), shape, *beta[1:]], dtype=float)
        return s, theta

    def wide(self, shape: float):
        """`(S, theta)` of the size's minimization over the whole size range at `shape`: the
        lowest of `refine` over `_RIDGE_BRACKETS` equal brackets in ln(size) spanning the
        grid one step beyond either end, and over the bracket below it (`bottom`), each
        bracket's own minimum; (inf, None) where no size gives a positive inv_Mw. A profile
        node read off one size branch sits above the profile wherever another branch is
        lower; this finds the lowest branch the brackets reach, wherever it lies."""
        edges = np.linspace(float(self.log_size[0]) - self.step,
                            float(self.log_size[-1]) + self.step, _RIDGE_BRACKETS + 1)
        best = (math.inf, None)
        for bracket in [self.bottom()] + list(zip(edges[:-1], edges[1:], strict=True)):
            s, theta = self.refine(shape, (float(bracket[0]), float(bracket[1])))
            if theta is not None and s < best[0]:
                best = (s, theta)
        return best


def _shape_profile(fit: _ShapeFit, sqrt_w, grid: _ShapeGrid) -> _Profile:
    """The profile of the shape parameter over its whole axis, at each of the fit's nodes
    (`_ProfileAt`). A node's starts are every local minimum in size of the weighted grid's
    column nearest it (one on the grid's smallest size reaching below the grid,
    `_ProfileAt.bottom`) and its neighbour's optimum, the nodes swept upward and then downward,
    the lower value kept: the profile is the minimum over the size, so no branch the grid
    holds is left out of a node's starts. Not from the source: the nodes, the starts and their
    brackets."""
    nodes = fit.nodes
    n = nodes.size
    at = _ProfileAt(fit, sqrt_w, grid)
    col_axis = fit.axis(grid.shape)
    node_axis = fit.axis(nodes)
    s_prof = np.full(n, np.inf)
    theta_prof: List[Optional[np.ndarray]] = [None] * n
    tried: List[set] = [set() for _ in range(n)]

    def refine(k, bracket):
        if bracket in tried[k]:
            return
        tried[k].add(bracket)
        s, theta = at.refine(float(nodes[k]), bracket)
        if theta is not None and s < s_prof[k]:
            s_prof[k], theta_prof[k] = s, theta

    for k in range(n):
        col = grid.cost[:, int(np.argmin(np.abs(col_axis - node_axis[k])))]
        minima = _local_minima(col)
        for i in sorted(minima, key=lambda i: col[i]):
            refine(k, at.bottom() if i == 0 else at.around(float(at.log_size[i])))
        if k > 0 and theta_prof[k - 1] is not None:
            refine(k, at.around(math.log(theta_prof[k - 1][1])))
    for k in range(n - 2, -1, -1):
        if theta_prof[k + 1] is not None:
            refine(k, at.around(math.log(theta_prof[k + 1][1])))
    return _Profile(s_prof, theta_prof)


def _rises_between(s, a: int, b: int, level: float) -> bool:
    """True when the profile `s` rises above `level` at some node strictly between a and b."""
    left, right = sorted((a, b))
    inner = s[left + 1:right]
    return bool(inner.size and np.max(inner) > level)


def _candidate_nodes(s, factor: float) -> List[int]:
    """The candidates on a shape profile `s`, ascending by node: the lowest node, then every
    other local minimum (no higher than its neighbours) taken in ascending S~ that the profile
    separates from every lower candidate by a rise above its own level S~ `factor`, the fit's
    `factor` = 1 + 1 / (N - P) (`_level_factor`, the level of the range at one standard error);
    a minimum that is not separated belongs to a lower candidate.
    So two minima are two shapes exactly when the data, read from the higher one, exclude the
    ridge between them at one standard error, and ripples along a flat valley merge. Where no
    level exists (`factor` NaN) the lowest node alone. The rule is this program's, not a
    source's."""
    finite = np.isfinite(s)
    if not finite.any():
        return []
    best = int(np.argmin(s))
    minima = [i for i in _local_minima(s) if i != best]
    accepted = [best]
    for m in sorted(minima, key=lambda i: (s[i], i)):
        level = float(s[m]) * factor
        if all(_rises_between(s, m, k, level) for k in accepted):
            accepted.append(m)
    return sorted(accepted)


def _candidate_basins(s, candidates: List[int]) -> List[Tuple[int, int]]:
    """Each candidate's basin as (first node, last node): between the highest profile nodes
    separating it from its neighbouring candidates, or the search ends."""
    seps = [left + 1 + int(np.argmax(s[left + 1:right]))
            for left, right in zip(candidates, candidates[1:], strict=False)]
    edges = [0] + seps + [s.size - 1]
    return list(zip(edges[:-1], edges[1:], strict=True))


class _Points(NamedTuple):
    """A fit's profile as the zones are read off it (`_WeightedFit.points`): its nodes and every
    point inserted into it, ascending on the axis (`x`), each sum floored (`s`), its full
    parameters (`theta`, None at a node no physical fit reaches) and its node's index (`node`,
    -1 for an inserted point between nodes), and each sum unfloored (`raw`)."""
    x: np.ndarray
    s: np.ndarray
    theta: List[Optional[np.ndarray]]
    node: np.ndarray
    raw: np.ndarray


class _Zone(NamedTuple):
    """One zone of a fit. `res` is its point, polished inside it, with sum of squares `s`;
    `lo` and `hi` its interval on the profile axis (None on a side it leaves open; `formed`
    False where no level exists): in play, a stretch of the fit's drop set, out of play its
    point's own one-standard-error interval within its candidate's basin. `shape_range` is the
    shape's range on the axis, the hull of the zone's points within one standard error of `s`
    (an end None where open; None out of play, below the size floor or where no level exists).
    `values` holds each quantity's normalized value at its point, `ranges` their profile
    ranges there (empty until profiled, `_WeightedFit.ranged`); then its exclusion confidence
    against the fit's best, whether it is in play, whether its point is below the size floor,
    and the root weights and noise model of its fit. `unformed` says why no level exists
    ('' where `formed`), and `absent` why each range of `ranges`, and its shape range
    ('shape'), is absent where it is, each a key of `core.notes.NO_PM_REASONS` ('' or no
    entry beside a range, and none on a zone out of play, which no range is formed for)."""
    res: Any
    s: float
    lo: Optional[float]
    hi: Optional[float]
    formed: bool
    shape_range: Optional[Tuple[Optional[float], Optional[float]]]
    values: Dict[str, float]
    ranges: Dict[str, Optional[Tuple[Optional[float], Optional[float]]]]
    exclusion: float
    in_play: bool
    collapsed: bool
    sqrt_w: np.ndarray
    noise_model: str
    unformed: str = ''
    absent: Mapping[str, str] = MappingProxyType({})


class _ZoneFit(NamedTuple):
    """One weighted fit's zones (`_WeightedFit.zones`), ascending by their point's shape."""
    profile: _Profile
    s_best: float
    dof: int
    zones: List[_Zone]
    best: int                    # the index of the zone with the lowest sum of squares
    sphere: float                # the nested F confidence of shape = 1; NaN where not formed
    sphere_out: bool             # the profile at shape = 1 lies above the drop level
    events: Dict[str, int]       # the profile's loops and re-polishes by cause, and its cap
    noise_model: str


def _level_factor(dof: float, confidence: Optional[float] = None) -> float:
    """1 + t^2 / (N - P), t the |tau| bound `analysis.uncertainty.profile_t_level` gives on
    `dof` = N - P degrees of freedom: by default t = 1, so 1 + 1 / (N - P), the level of the
    range at one standard error, whose rule that function states; at a two-sided `confidence`,
    Student's quantile, the level of Bates & Watts' interval at that confidence. It is the level
    as a multiple of a minimum's sum of squares S, the set S~ <= S (1 + t^2 / (N - P)) where
    the profile t of Bates & Watts Eq. 6.4 (p. 205), with s^2 = S / (N - P), stays within t.
    A value whose exclusion confidence against S is exactly `confidence` lies on it. NaN where
    no degree of freedom is left."""
    t = unc.profile_t_level(dof, confidence)
    return 1.0 + t * t / dof if math.isfinite(t) else float('nan')


def _crossing(fit: _ShapeFit, at: _ProfileAt, level: float, x_in: float, s_in: float, theta_in,
              x_out: float, s_out: float, theta_out) -> float:
    """Where the continuous profile crosses `level` between a point inside (axis coordinate
    `x_in`, sum `s_in` at or below the level) and one outside (`x_out`, `s_out` above it), solved
    by brentq to a few units in the last place: at each trial shape the profile is minimized over
    the size from both points' optimal sizes (`_ProfileAt.refine`). The crossing is solved, not
    interpolated: near a minimum the profile is convex, so a chord between the two points lies
    above it and would put the edge inside, and an interval of half-width w narrower than the
    point spacing h would read about w^2 / h."""
    starts = [math.log(th[1]) for th in (theta_in, theta_out) if th is not None]

    def excess(x):
        if x == x_in:
            return s_in - level
        s = s_out if x == x_out else min(
            (at.refine(fit.unaxis(x), at.around(u))[0] for u in starts), default=math.inf)
        return min(s, 2.0 * level) - level     # an infinite S keeps brentq's steps finite

    return float(brentq(excess, x_in, x_out, xtol=4.0 * math.ulp(max(abs(x_in), abs(x_out)))))


def _restricted_sphere_fit(fit: _ShapeFit, residuals, best_res, s_best: float,
                           grid: _ShapeGrid, prof: _Profile):
    """The restricted fit at shape = 1 (the ellipsoid's sphere): `(S, theta)`, a minimization of
    its own over every other parameter, started from the best polished point, the weighted grid's
    lowest node in its shape-1 column and the profile's node at shape 1."""
    held = _held_parameter(fit.lb, fit.ub, 2)
    seeds = []
    mid = int(np.argmin(np.abs(grid.shape - 1.0)))
    rows = [i for i in range(grid.size.size) if math.isfinite(grid.cost[i, mid])]
    if rows:
        seeds.append(_grid_node(grid, min(rows, key=lambda i: grid.cost[i, mid]), mid,
                                shape=1.0))
    node = int(np.argmin(np.abs(fit.nodes - 1.0)))
    if prof.theta[node] is not None:
        seeds.append(prof.theta[node])
    run = _ProfileRun(residuals, held, float(best_res.x[2]), best_res.x, s_best,
                      lambda v: seeds)
    s_sphere = run(1.0)
    return s_sphere, (run.points[1.0][1] if math.isfinite(s_sphere) else None)


def _zone_bounds(fit: _ShapeFit, lo: Optional[float], hi: Optional[float], shape: float):
    """The fit's bounds with the shape bounded to a zone's interval (the search bound on an
    open side), the zone's point at `shape`. A zone narrower than the polish resolves,
    `_polish_width` either side of the point (a noise-free fit's), is bounded at that width
    instead: a box tighter than the solver's own step would only stall it on the bound."""
    lb, ub = fit.lb.copy(), fit.ub.copy()
    if lo is not None:
        lb[2] = min(max(fit.unaxis(lo), fit.lb[2]), fit.ub[2])
    if hi is not None:
        ub[2] = max(min(fit.unaxis(hi), fit.ub[2]), fit.lb[2])
    half = _polish_width(shape)
    lb[2] = max(min(lb[2], shape - half), fit.lb[2])
    ub[2] = min(max(ub[2], shape + half), fit.ub[2])
    return lb, ub


def _within(x: float, lo: Optional[float], hi: Optional[float]) -> bool:
    """Axis coordinate `x` lies in the closed interval [lo, hi], an open side unbounded."""
    return (lo is None or x >= lo) and (hi is None or x <= hi)


#: The most passes one weighted fit makes over its profile after its first, before its zones
#: are read (`_WeightedFit.zones`, `events['profile_recut']`): a bound on the loop, not a choice
#: of answer. Each pass cuts the candidates, polishes them and the zones of the drop set, and
#: lowers the profile from every polished point; the loop ends at the first pass that moves
#: nothing. A fit stopped at the bound while its last pass still moved records it
#: (`events['profile_capped']`). Measured 2026-11-13 on the shape fits' Monte Carlo grid: of
#: the fits a bound of 10 had stopped, the 141 refitted under a bound of 40 all settled within 16.
_PROFILE_RECUTS = 20

#: The brackets in ln(size) over which a profile node that separates two zones is minimized
#: again before they are read as two (`_ProfileAt.wide`): enough that each holds a few of the
#: start grid's size steps, so a branch the node's own starts missed is found. A search
#: setting with no published source.
_RIDGE_BRACKETS = 12


class _WeightedFit:
    """One weighted fit, its weights `sqrt_w` held fixed throughout: its zones (`zones`) and the
    profile ranges of its zones in play (`ranged`).

    The drop set. The fit's profile (`_shape_profile`) holds the weighted sum of squares
    minimized over every other parameter at each shape; its best S_best is the lowest polished
    point. A shape is in play when its profile lies at or below the drop level
    L = S_best (1 + t^2 / (N - P)), t the two-sided `zone_drop_confidence` quantile of
    Student's t (`_level_factor`; Bates & Watts Eq. 6.4, p. 205, the likelihood-ratio set
    Carroll & Ruppert 1988 prefer, pp. 133-134): a shape whose exclusion confidence is exactly
    `zone_drop_confidence` lies on L. The zones in play are the connected stretches of that set,
    their edges solved on the continuous profile (`_crossing`); on the ellipsoid each stretch is
    split at the sphere, eps = 1, so each side is its own zone. The sphere is evaluated exactly:
    the restricted fit at eps = 1 (`_restricted_sphere_fit`) is the profile's value there, and
    each side's best is polished within its side, eps <= 1 and eps >= 1, and inserted into the
    profile, so a near-sphere's two dips are not merged by the node spacing. Every polished point
    is inserted into the profile (`points`).

    Each zone in play keeps its own +/-, read as its own fit, conditional on its branch being
    the right one: its point is its lowest polished point, with sum S_c; its shape range is the
    hull of its points with S~ <= S_c (1 + 1 / (N - P)), the range at one standard error,
    |tau| <= 1 (`analysis.uncertainty.profile_t_level`, which states the rule), each end solved
    on the profile; every other quantity is profiled with the shape bounded to the zone's
    interval against S_c with its own variance s^2 = S_c / (N - P) (`ranged`,
    `_quantity_range`); for a linear model that range is one classical standard error se on
    each side (by Bates & Watts Eq. 6.2; with weights held fixed, Carroll & Ruppert Eq. 2.17,
    pp. 25-26). Its exclusion confidence is that of S_c against S_best
    (`analysis.uncertainty.exclusion_confidence`).

    Out of play. The candidate rule (`_candidate_nodes`) on the profile's nodes decides which
    separate minima outside the drop set are listed: each candidate is polished within its basin
    (`_candidate_basins`), and one whose point lies outside every zone in play is listed with its
    value, its exclusion confidence and its own one-standard-error interval within its basin,
    and no +/-. The sphere's confidence (the ellipsoid) is the nested F confidence of the
    restricted fit against S_best (Bates & Watts Table 3.5, p. 104), not formed with the best
    below the size floor, where nothing is split.

    The profile is the minimum over the size. A node's starts are every local minimum of its
    start-grid column (`_shape_profile`); from every polished point its size branch is followed
    over the whole axis (`_lowered`); and before any two zones, or two candidates, are read as
    separate, the node between them that separates them is minimized again over the whole size
    range (`_confirm`). Each pass over the profile does all of this, and the passes repeat until
    one moves nothing, at most `_PROFILE_RECUTS` after the first (`events['profile_recut']`); a
    fit whose last pass still moved at that bound is capped (`events['profile_capped']`). A
    quantity's profile below its zone's S_c is a better solution the polish missed: it is
    inserted into the profile and the zones are read again, once (`restart`,
    `events['range_restart']`). The zones of one fit never overlap: the stretches are disjoint,
    and each candidate's interval stops at the ridges bounding its basin, which lie outside the
    drop set."""

    def __init__(self, fit: _ShapeFit, sqrt_w, noise_model: str, zone_drop_confidence: float):
        self.fit, self.sqrt_w, self.noise_model = fit, sqrt_w, noise_model
        self.events = {'profile_recut': 0, 'ridge_check': 0, 'range_restart': 0,
                       'profile_capped': False}
        self.restarted = False
        self.prof = None
        self.followed: set = set()
        self.confirmed: set = set()
        self.inserted: Dict[float, Tuple[float, np.ndarray]] = {}
        self.polished: List[Any] = []
        self.candidates: List[int] = []
        self.basins: List[Tuple[int, int]] = []
        self.cand: Dict[int, Any] = {}
        self.s_best = math.inf
        self.s_sphere = float('nan')
        self.split = False
        self.grid = _weighted_grid(fit.grid, fit.yn, fit.c, sqrt_w, fit.thermodynamic)
        if not np.any(np.isfinite(self.grid.cost)):
            return
        prof = _shape_profile(fit, sqrt_w, self.grid)
        if not np.any(np.isfinite(prof.s)):
            return
        self.at = _ProfileAt(fit, sqrt_w, self.grid)
        self.dof = int(fit.yn.size - fit.lb.size)
        self.factor = _level_factor(self.dof)
        self.drop = _level_factor(self.dof, zone_drop_confidence)
        # A sum of squares the polish cannot tell from zero: it stops at a relative step of
        # _FF_LS_TOL in the parameters, so it resolves each residual to about _FF_LS_TOL of its
        # ordinate and a sum below _FF_LS_TOL^2 sum(w yn^2) is zero to it. A noise-free fit's
        # profile there is rounding, whose ripples would otherwise read as shapes of their own.
        self.floor = _FF_LS_TOL * _FF_LS_TOL * float(np.sum((sqrt_w * fit.yn) ** 2))
        self._set_profile(prof.s, prof.theta)
        self.xs = fit.axis(fit.nodes)

    def residuals(self, theta) -> np.ndarray:
        """The weighted residuals sqrt(w) (f - yn) at theta."""
        return self.sqrt_w * (self.fit.model(theta) - self.fit.yn)

    def _missed(self, s_value: float, s_ref: float) -> bool:
        return _below_best(max(s_value, self.floor), max(s_ref, self.floor))

    def _set_profile(self, s, theta) -> None:
        self.prof = _Profile(np.asarray(s, dtype=float), list(theta))
        self.flat = self.prof._replace(s=np.maximum(self.prof.s, self.floor))

    # ---- the profile and the points inserted into it -----------------------------------

    def _insert(self, x: float, s: float, theta) -> None:
        """Insert the point (axis coordinate `x`, sum `s`, parameters `theta`) into the profile,
        the lower kept at a coordinate already held; a point on a node lowers the node."""
        x, s = float(x), float(s)
        if not (math.isfinite(x) and math.isfinite(s)):
            return
        held = self.inserted.get(x)
        if held is None or s < held[0]:
            self.inserted[x] = (s, np.asarray(theta, dtype=float))
        at_node = np.flatnonzero(self.xs == x)
        if at_node.size and s < float(self.prof.s[at_node[0]]):
            k = int(at_node[0])
            s_nodes, theta_nodes = self.prof.s.copy(), list(self.prof.theta)
            s_nodes[k], theta_nodes[k] = s, np.asarray(theta, dtype=float)
            self._set_profile(s_nodes, theta_nodes)

    def points(self) -> _Points:
        """The profile's nodes with every inserted point, ascending on the axis, each sum floored
        at `floor`; at a shared coordinate the lower kept."""
        entries = {float(x): (float(self.prof.s[k]), self.prof.theta[k], k)
                   for k, x in enumerate(self.xs)}
        for x, (s, theta) in self.inserted.items():
            held = entries.get(x)
            if held is None or s < held[0]:
                entries[x] = (s, theta, held[2] if held is not None else -1)
        keys = sorted(entries)
        raw = np.array([entries[x][0] for x in keys], dtype=float)
        return _Points(np.array(keys, dtype=float), np.maximum(raw, self.floor),
                       [entries[x][1] for x in keys],
                       np.array([entries[x][2] for x in keys], dtype=int), raw)

    def _lowest(self) -> float:
        """The lowest polished sum of squares, the fit's best S_best."""
        return min((s for s, _theta in self.inserted.values()), default=math.inf)

    def _lowered(self, polished) -> bool:
        """Lower the profile wherever a polish found a lower point than its nodes hold: from
        each polished point of `polished` (an iterable of solver results) its size branch is
        followed over every node of the axis, upward from the node above its shape to the last
        and downward from the node at or below it to the first, each node evaluated from the
        branch's size at the node before it (`_ProfileAt.refine_from`), the first from the
        polished size, and each node keeps the lower of its value and the branch's. The sweep
        runs to the axis's end whether or not a node moves, so a node left on a higher branch
        behind one the branch does not lower is still reached. A polish can find a size branch
        the profile's own starts missed, below its nodes, and a zone read off that profile
        would then run past a ridge it never had. A branch already followed from the same node
        interval and size step is not followed again. True when any node moved by more than
        the polish's tolerance."""
        fit = self.fit
        s, theta = self.prof.s.copy(), list(self.prof.theta)
        xs = self.xs
        moved = False
        for res in polished:
            size, x_c = float(res.x[1]), float(fit.axis(float(res.x[2])))
            if not (math.isfinite(size) and size > 0 and math.isfinite(x_c)):
                continue
            first_up = int(np.searchsorted(xs, x_c, side='right'))
            key = (first_up, int(round(math.log(size) / self.at.step)))
            if key in self.followed:
                continue
            self.followed.add(key)
            for order in (range(first_up - 1, -1, -1), range(first_up, xs.size)):
                u = math.log(size)
                for k in order:
                    s_new, theta_new = self.at.refine_from(float(fit.nodes[k]), u)
                    if theta_new is None:
                        continue
                    if self._missed(s_new, float(s[k])):
                        s[k], theta[k] = s_new, theta_new
                        moved = True
                    u = math.log(float(theta_new[1]))
        if moved:
            self._set_profile(s, theta)
        return moved

    def _confirm(self, k: int) -> bool:
        """Minimize profile node k again over the whole size range (`_ProfileAt.wide`), once
        per node, before it is read as a ridge that separates two zones: a node evaluated on a
        higher size branch than the profile's holds a ridge the data do not. The lower value is
        kept; True when it lowered the node by more than the polish's tolerance."""
        if k in self.confirmed:
            return False
        self.confirmed.add(k)
        self.events['ridge_check'] += 1
        s_new, theta_new = self.at.wide(float(self.fit.nodes[k]))
        if theta_new is None or not self._missed(s_new, float(self.prof.s[k])):
            return False
        s, theta = self.prof.s.copy(), list(self.prof.theta)
        s[k], theta[k] = s_new, theta_new
        self._set_profile(s, theta)
        return True

    def _cut(self) -> List[int]:
        """The candidate rule's candidates (`_candidate_nodes`) on the profile's nodes, every
        ridge that separates two neighbouring candidates first confirmed (`_confirm`): where a
        confirmation lowers a ridge the candidates are read again, until every such ridge has
        been minimized over the whole size range."""
        while True:
            candidates = _candidate_nodes(self.flat.s, self.factor)
            lowered = False
            for a, b in zip(candidates, candidates[1:], strict=False):
                if b > a + 1:
                    lowered |= self._confirm(a + 1 + int(np.argmax(self.flat.s[a + 1:b])))
            if not lowered:
                return candidates

    # ---- polishes and the drop set -----------------------------------------------------

    def _polish_over(self, lo: Optional[float], hi: Optional[float], first=None):
        """The fit polished with every parameter free and the shape bounded to [lo, hi] on the
        axis (the search bound on a side that is None), from `first` where given and from the
        lowest profile point inside, the lowest result kept and inserted into the profile; None
        where no start converges."""
        fit = self.fit
        pts = self.points()
        inside = [i for i in range(pts.x.size)
                  if _within(float(pts.x[i]), lo, hi) and pts.theta[i] is not None]
        ends = [e for e in (lo, hi) if e is not None]
        if not inside and ends:
            # No profile point inside a narrow interval: start from the nearest one outside.
            nearest = min((i for i in range(pts.x.size) if pts.theta[i] is not None),
                          key=lambda i: min(abs(pts.x[i] - e) for e in ends), default=None)
            inside = [] if nearest is None else [nearest]
        starts = ([np.asarray(first, dtype=float)] if first is not None else []) + [
            pts.theta[i] for i in sorted(inside, key=lambda i: pts.raw[i])[:1]]
        if not starts:
            return None
        lb, ub = _zone_bounds(fit, lo, hi, float(np.clip(starts[0][2], fit.lb[2], fit.ub[2])))
        best = None
        for theta0 in starts:
            res = _polish_to_the_cost(self.residuals, np.clip(theta0, lb, ub), lb, ub)
            if (res is not None and fit.accept(res)
                    and (best is None or res.cost < best.cost)):
                best = res
        if best is not None:
            self._insert(fit.axis(float(best.x[2])), 2.0 * float(best.cost), best.x)
            self.polished.append(best)
        return best

    def _sphere_point(self, best) -> None:
        """The restricted fit at eps = 1 (`_restricted_sphere_fit`), inserted as the profile's
        value there; `s_sphere` the profile's value at eps = 1."""
        s1, theta1 = _restricted_sphere_fit(self.fit, self.residuals, best, 2.0 * float(best.cost),
                                            self.grid, self.prof)
        if theta1 is not None:
            self._insert(0.0, s1, theta1)
        k = int(np.argmin(np.abs(self.fit.nodes - 1.0)))
        self.s_sphere = min(float(self.prof.s[k]), s1) if math.isfinite(s1) else float(
            self.prof.s[k])

    def _stretches(self, level: float, confirm: bool = True):
        """The zones in play as `(lo, hi)` intervals on the axis: the connected stretches of the
        points at or below `level`, each edge solved on the continuous profile (`_crossing`),
        None where a stretch reaches a search end; on the ellipsoid with the sphere formed each
        stretch holding eps = 1 is split there. With `confirm`, before two stretches are read
        as separate, the highest node between them is minimized again (`_confirm`) unless a
        node between them already was; None where that put it at or below the level, the
        stretches then to be read again."""
        pts = self.points()
        n = pts.x.size
        inside = [bool(pts.s[i] <= level and pts.theta[i] is not None) for i in range(n)]
        runs, i = [], 0
        while i < n:
            if not inside[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and inside[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        if confirm:
            for (_a0, a1), (b0, _b1) in zip(runs, runs[1:], strict=False):
                between = [i for i in range(a1 + 1, b0) if pts.node[i] >= 0]
                if not between or any(int(pts.node[i]) in self.confirmed for i in between):
                    continue
                k = int(pts.node[max(between, key=lambda i: pts.s[i])])
                if self._confirm(k) and max(float(self.prof.s[k]), self.floor) <= level:
                    return None
        out = []
        for i0, i1 in runs:
            lo = None if i0 == 0 else _crossing(
                self.fit, self.at, level, float(pts.x[i0]), float(pts.s[i0]), pts.theta[i0],
                float(pts.x[i0 - 1]), float(pts.s[i0 - 1]), pts.theta[i0 - 1])
            hi = None if i1 == n - 1 else _crossing(
                self.fit, self.at, level, float(pts.x[i1]), float(pts.s[i1]), pts.theta[i1],
                float(pts.x[i1 + 1]), float(pts.s[i1 + 1]), pts.theta[i1 + 1])
            if self.split and pts.x[i0] <= 0.0 <= pts.x[i1]:
                out += [(lo, 0.0), (0.0, hi)]
            else:
                out.append((lo, hi))
        return out

    def _settle(self) -> Optional[bool]:
        """One pass over the profile: the candidates cut (`_cut`) and each polished within its
        basin; on the ellipsoid, the sphere point and each side's best (`_sphere_point`); the
        drop set's stretches (`_stretches`), each polished within its interval; then every
        polished point's branch followed (`_lowered`). True when the pass moved the profile or
        the best, so another is due; None where no candidate polishes."""
        fit, xs = self.fit, self.xs
        self.candidates = self._cut()
        self.basins = _candidate_basins(self.flat.s, self.candidates)
        cand = {}
        for k, (b_lo, b_hi) in zip(self.candidates, self.basins, strict=True):
            res = self._polish_over(float(xs[b_lo]), float(xs[b_hi]), first=self.prof.theta[k])
            if res is not None:
                cand[k] = res
        if not cand:
            return None
        self.cand = cand
        best = min(cand.values(), key=lambda r: float(r.cost))
        sphere = fit.sphere and not fit.collapsed(best.x)
        self.split = bool(sphere and math.isfinite(self.drop))
        if sphere:
            self._sphere_point(best)
        else:
            self.s_sphere = float('nan')
        if self.split:
            self._polish_over(None, 0.0)
            self._polish_over(0.0, None)
        s_best = self._lowest()
        level = max(s_best, self.floor) * self.drop
        self.s_best = s_best
        if not math.isfinite(level):
            return False
        stretches = self._stretches(level)
        if stretches is None:
            return True
        for lo, hi in stretches:
            self._polish_over(lo, hi)
        moved = self._missed(self._lowest(), s_best)
        moved = self._lowered(list(self.polished)) or moved
        self.s_best = self._lowest()
        return moved

    def zones(self) -> Optional[_ZoneFit]:
        """The fit's zones, ascending by their point's shape, none yet profiled; None where
        nothing fits. The passes over the profile (`_settle`) repeat until one moves nothing, at
        most `_PROFILE_RECUTS` after the first; the zones are then read off it (`_read`).
        `events['profile_capped']` is True where the loop stopped at that bound with its last
        pass still moving, False where it settled, at the bound or before it."""
        if self.prof is None:
            return None
        self.events['profile_capped'] = False
        while True:
            moved = self._settle()
            if moved is None:
                return None
            if not moved or self.events['profile_recut'] >= _PROFILE_RECUTS:
                break
            self.events['profile_recut'] += 1
        # The loop leaves on a pass that moved only at the bound.
        self.events['profile_capped'] = bool(moved)
        return self._read()

    # ---- the zones read off the profile --------------------------------------------------

    def _shape_hull(self, lo: Optional[float], hi: Optional[float], s_c: float, level: float):
        """A zone in play's shape range on the axis, `(lower end, upper end)`: the hull of its
        points (those in [lo, hi]) at or below L1 = S_c (1 + 1 / (N - P)), the level at one
        standard error (`_level_factor`), each end solved where the profile crosses L1 between
        the outermost such point and the next point outward, or the zone's edge where that
        point lies outside the zone, whose profile there
        is the drop `level` (the edge itself where that is at or below L1); an end None where the
        zone reaches a search end open. Returned with why it is absent, a key of
        `core.notes.NO_PM_REASONS` ('' beside it): None where no level exists ('not_finite',
        since a zone is formed only on N - P above zero), and where no point within the zone
        lies at or below L1, its own polished point a polish width outside an interval narrower
        than the polish resolves, as on noise-free data ('exact_fit')."""
        l1 = max(s_c, self.floor) * self.factor
        if not math.isfinite(l1):
            return None, 'not_finite'
        pts = self.points()
        n = pts.x.size
        idx = [i for i in range(n) if _within(float(pts.x[i]), lo, hi) and pts.s[i] <= l1
               and pts.theta[i] is not None]
        if not idx:
            return None, 'exact_fit'

        def end(i_in: int, step: int, edge: Optional[float]):
            x_in, s_in, theta_in = float(pts.x[i_in]), float(pts.s[i_in]), pts.theta[i_in]
            j = i_in + step
            if 0 <= j < n and _within(float(pts.x[j]), lo, hi):
                return _crossing(self.fit, self.at, l1, x_in, s_in, theta_in, float(pts.x[j]),
                                 float(pts.s[j]), pts.theta[j])
            if edge is None or j < 0 or j >= n:
                return None if edge is None else edge
            if x_in == edge or level <= l1:
                return edge
            return _crossing(self.fit, self.at, l1, x_in, s_in, theta_in, edge, level, None)

        return (end(min(idx), -1, lo), end(max(idx), 1, hi)), ''

    def _own_interval(self, res, s_c: float, basin: Tuple[int, int]):
        """`(lo, hi)` of a candidate out of play: the run of points about its polished point,
        within its basin (the nodes `basin`), where the profile stays at or below its own level
        at one standard error, S_c (1 + 1 / (N - P)), each edge solved on the profile; a run
        that reaches its basin's end stops at the ridge there, open (None) at a search end."""
        level = max(s_c, self.floor) * self.factor
        pts = self.points()
        n = pts.x.size
        x_c = float(self.fit.axis(float(res.x[2])))
        i_c = int(np.argmin(np.abs(pts.x - x_c)))
        first = int(np.flatnonzero(pts.node == basin[0])[0])
        last = int(np.flatnonzero(pts.node == basin[1])[0])

        def edge(step: int):
            i = i_c
            while True:
                j = i + step
                if j < first or j > last:
                    return None if (j < 0 or j >= n) else float(pts.x[i])
                if pts.s[j] <= level:
                    i = j
                    continue
                return _crossing(self.fit, self.at, level, float(pts.x[i]), float(pts.s[i]),
                                 pts.theta[i], float(pts.x[j]), float(pts.s[j]), pts.theta[j])

        return edge(-1), edge(1)

    def _excluded(self, s_c: float) -> float:
        """The exclusion confidence of a sum of squares `s_c` against the fit's best, each sum
        floored at `floor` as the drop level reads them, so a zone the level keeps in play
        never reads excluded above it."""
        dof = self.dof
        s_best = max(self.s_best, self.floor)
        s2_best = s_best / dof if (math.isfinite(dof) and dof > 0) else float('nan')
        return unc.exclusion_confidence(max(s_c, self.floor), s_best, s2_best, dof)

    def _make_zone(self, res, lo, hi, formed, shape_range, in_play, unformed: str = '',
                   shape_absent: str = '') -> _Zone:
        fit = self.fit
        s_c = 2.0 * float(res.cost)
        quantities = fit.quantities(*_zone_bounds(fit, lo, hi, float(res.x[2])), self.grid,
                                    self.at)
        return _Zone(res, s_c, lo, hi, formed, shape_range,
                     {name: float(q.value(res.x)) for name, q in quantities.items()}, {},
                     self._excluded(s_c), in_play, fit.collapsed(res.x), self.sqrt_w,
                     self.noise_model, unformed, MappingProxyType({'shape': shape_absent}))

    def zone_over(self, lo: Optional[float], hi: Optional[float]) -> Optional[_Zone]:
        """The zone in play over the axis interval [lo, hi], not yet profiled: its point
        polished inside it from its lowest profile point (`_polish_over`), and its shape range
        (`_shape_hull`), none below the size floor, where the size rests on its bound; None
        where no polish converges."""
        res = self._polish_over(lo, hi)
        if res is None:
            return None
        level = max(self.s_best, self.floor) * self.drop
        if self.fit.collapsed(res.x):
            shape_range, shape_absent = None, _size_floor_reason('shape')
        else:
            shape_range, shape_absent = self._shape_hull(lo, hi, 2.0 * float(res.cost), level)
        return self._make_zone(res, lo, hi, True, shape_range, True, shape_absent=shape_absent)

    def _read(self) -> _ZoneFit:
        """The zones read off the settled profile: one per stretch of the drop set
        (`zone_over`), then each candidate out of play whose point lies outside them, with its
        own interval (`_own_interval`); where no level exists, the best polish alone, its zone
        not formed: no point left over where N = P, no number where the drop level is not
        finite otherwise, and a fit that did not converge where no stretch's polish did."""
        fit = self.fit
        level = max(self.s_best, self.floor) * self.drop
        zones: List[_Zone] = []
        if math.isfinite(level):
            for lo, hi in self._stretches(level, confirm=False):
                zone = self.zone_over(lo, hi)
                if zone is not None:
                    zones.append(zone)
        if not zones:
            best = min(self.cand.values(), key=lambda r: float(r.cost))
            unformed = ('not_converged' if math.isfinite(level)
                        else 'no_point_left_over' if self.dof <= 0 else 'not_finite')
            zones.append(self._make_zone(best, None, None, False, None, True,
                                         unformed=unformed, shape_absent=unformed))
        # The best is the lowest zone's own sum: each zone in play is polished from the lowest
        # point inside it, and every point outside them lies above the drop level.
        self.s_best = min(z.s for z in zones)
        zones = [z._replace(exclusion=self._excluded(z.s)) for z in zones]
        played = [(z.lo, z.hi) for z in zones if z.formed]
        listed = set()
        if math.isfinite(level):
            for k, res in self.cand.items():
                x_c = float(fit.axis(float(res.x[2])))
                s_c = 2.0 * float(res.cost)
                if (any(_within(x_c, lo, hi) for lo, hi in played)
                        or not max(s_c, self.floor) > level or x_c in listed):
                    continue
                listed.add(x_c)
                basin = self.basins[self.candidates.index(k)]
                lo, hi = self._own_interval(res, s_c, basin)
                zones.append(self._make_zone(res, lo, hi, True, None, False))
        zones.sort(key=lambda z: float(z.res.x[2]))
        best = min(range(len(zones)), key=lambda i: zones[i].s)
        sphere = float('nan')
        if fit.sphere and not fit.collapsed(zones[best].res.x):
            sphere = unc.nested_f_confidence(max(self.s_sphere, self.floor),
                                             max(self.s_best, self.floor), 1, self.dof)
        sphere_out = bool(math.isfinite(self.s_sphere)
                          and max(self.s_sphere, self.floor) > level)
        return _ZoneFit(self.prof, self.s_best, self.dof, zones, best, sphere, sphere_out,
                        self.events, self.noise_model)

    def ranged_zone(self, zone: _Zone):
        """`(zone, missed)`: `zone` with every quantity profiled inside its interval against its
        own sum of squares (`_quantity_range`), where it is in play, formed, above the size
        floor and converged (else unchanged), and `missed` the lowest point of its profiles
        below that sum, `(S, theta)`, a better solution its polish missed; None where none is.
        Why each range is absent goes on the zone (`_Zone.absent`), decided in the gate's
        order: none out of play, which no range is formed for; not formed, its own reason
        (`_Zone.unformed`); below the size floor, each quantity's `_size_floor_reason`; a
        solution whose 1/Mw or size is not finite in physical units (an
        accepted polish always succeeded, so never 'not_converged'), 'not_finite'; profiled,
        each quantity's own (`_quantity_range`)."""
        fit = self.fit
        res = zone.res
        if not zone.in_play:
            return zone, None
        if not zone.formed:
            why = dict.fromkeys(zone.values, zone.unformed)
        elif zone.collapsed:
            why = {name: _size_floor_reason(name) for name in zone.values}
        elif not _shape_fit_converged(res, fit.y_scale):
            why = dict.fromkeys(zone.values, 'not_finite')
        else:
            why = None
        if why is not None:
            return zone._replace(absent=MappingProxyType({**zone.absent, **why})), None
        quantities = fit.quantities(*_zone_bounds(fit, zone.lo, zone.hi, float(res.x[2])),
                                    self.grid, self.at)
        cov_ols = unc.covariance_from_jacobian(res.jac, res.fun, unc.OLS)[0]
        ranges, runs, why = {}, [], {}
        for name, quantity in quantities.items():
            ranges[name], run, why[name] = _quantity_range(self.residuals, quantity, res.x,
                                                           zone.s, self.dof, cov_ols)
            if run is not None:
                runs.append(run)
        below = [point for run in runs for point in run.points.values()
                 if math.isfinite(point[0]) and self._missed(point[0], zone.s)]
        missed = min(below, key=lambda point: point[0]) if below else None
        return zone._replace(ranges=ranges,
                             absent=MappingProxyType({**zone.absent, **why})), missed

    def ranged(self, zone_fit: _ZoneFit):
        """`(zone_fit, missed)`: `zone_fit` with each zone profiled (`ranged_zone`), and the
        first zone's `missed` point; None where none is."""
        zones, missed = [], None
        for zone in zone_fit.zones:
            out, below = self.ranged_zone(zone)
            if missed is None:
                missed = below
            zones.append(out)
        return zone_fit._replace(zones=zones), missed

    def restart(self, missed) -> bool:
        """Insert a point a zone's profile found below it, `(S, theta)`, into the profile where
        the fit's one restart is unspent; True when it was taken (the zones are then to be read
        again, `zones`)."""
        if self.restarted:
            return False
        s, theta = missed
        self._insert(float(self.fit.axis(float(theta[2]))), float(s), theta)
        self.restarted = True
        self.events['range_restart'] += 1
        return True


# ---- the two fits combined, and what a fit reports -------------------------------------

class _Reported(NamedTuple):
    """One reported zone: its representative zone (whose values it reports), its interval and
    shape range (each the hull of its members'; an end None where any member's is open), the
    hull of its members' ranges, its exclusion confidence (the smaller of the two fits'
    readings), the noise model it was found under, and whether it is the best and in play;
    `unformed` the first of its members' `_Zone.unformed` where it is not `formed`."""
    zone: _Zone
    lo: Optional[float]
    hi: Optional[float]
    formed: bool
    shape_range: Optional[Tuple[Optional[float], Optional[float]]]
    ranges: Dict[str, Optional[Tuple[Optional[float], Optional[float]]]]
    exclusion: float
    noise_model: str
    best: bool
    in_play: bool
    unformed: str = ''


def _interval(zone) -> Tuple[float, float]:
    """A zone's interval on the profile axis with its open sides at infinity; the whole axis
    where none is formed."""
    if not zone.formed:
        return -math.inf, math.inf
    return (-math.inf if zone.lo is None else zone.lo, math.inf if zone.hi is None else zone.hi)


def _hull_range(value: float, members, *, none_opens: bool):
    """The hull of members' ranges `(value, range, collapsed)` about `value`, as
    `(lower, upper)` half-widths, a side None where any member leaves it open; a member below
    the size floor carries no range and opens the side its value lies on. A member whose range
    is None opens both sides where another has one, and the hull is None where none has one,
    unless `none_opens` (an across-shape range, which is then open on both sides). Returned
    with whether any member carries a range, False where the hull is formed from none."""
    if not math.isfinite(value):
        return None, False
    lo_end = hi_end = value
    open_lo = open_hi = False
    ranged = unranged = False
    for v, rng, collapsed in members:
        if not math.isfinite(v):
            continue
        if collapsed:
            open_lo, open_hi = open_lo or v < value, open_hi or v > value
            continue
        if rng is None:
            unranged = True
            continue
        ranged = True
        lo_hw, hi_hw = rng
        if lo_hw is None:
            open_lo = True
        else:
            lo_end = min(lo_end, v - lo_hw)
        if hi_hw is None:
            open_hi = True
        else:
            hi_end = max(hi_end, v + hi_hw)
    if unranged and (ranged or none_opens):
        open_lo = open_hi = True
    if not (ranged or none_opens or open_lo or open_hi):
        return None, ranged
    return (None if open_lo else value - lo_end, None if open_hi else hi_end - value), ranged


def _overlap(za, zb) -> bool:
    """Two zones genuinely overlap: their intervals share a stretch of positive length, or one
    of no width (a noise-free fit's) lies inside the other's closed interval. Two zones that
    only touch, as two zones split at the sphere do, do not."""
    (lo_a, hi_a), (lo_b, hi_b) = _interval(za), _interval(zb)
    if max(lo_a, lo_b) < min(hi_a, hi_b):
        return True
    return bool((lo_a == hi_a and lo_b <= lo_a <= hi_b)
                or (lo_b == hi_b and lo_a <= lo_b <= hi_a))


def _hull_end(ends, lower: bool) -> Optional[float]:
    """The hull's end of interval ends `ends`: None where any is open, else the least (`lower`)
    or the greatest."""
    if any(e is None for e in ends):
        return None
    return min(ends) if lower else max(ends)


def _reported(zone: _Zone, best: bool) -> _Reported:
    """A zone reported as it stands, with no member beside it."""
    return _Reported(zone, zone.lo, zone.hi, zone.formed, zone.shape_range,
                     dict(zone.ranges) if zone.in_play else {}, zone.exclusion,
                     zone.noise_model, best, zone.in_play, zone.unformed)


def _widened(zone: _Zone, members: List[_Zone], best: bool) -> _Reported:
    """A primary zone in play widened by the second fit's pieces that overlap it: its values
    its own, its interval, shape range and every range the hull of its own and its members',
    and its exclusion confidence the smaller of the two fits' readings, each fit's own lowest
    sum over the interval against that fit's best: the primary's is its own point's, since
    outside it the primary's profile lies above its drop level, and the second fit's the lowest
    of its pieces', since outside them the second fit's does."""
    group = [zone] + members
    lo = _hull_end([z.lo for z in group], lower=True)
    hi = _hull_end([z.hi for z in group], lower=False)
    shape_range = None
    if zone.shape_range is not None:
        ranged = [z.shape_range for z in group if z.shape_range is not None]
        shape_range = (_hull_end([r[0] for r in ranged], lower=True),
                       _hull_end([r[1] for r in ranged], lower=False))
    ranges = {}
    if not zone.collapsed:
        for name, value in zone.values.items():
            ranges[name] = _hull_range(
                value, [(z.values.get(name, float('nan')), z.ranges.get(name), z.collapsed)
                        for z in group], none_opens=False)[0]
    exclusions = [z.exclusion for z in group if not math.isnan(z.exclusion)]
    return _Reported(zone, lo, hi, all(z.formed for z in group), shape_range, ranges,
                     min(exclusions) if exclusions else float('nan'), zone.noise_model, best,
                     True, next((z.unformed for z in group if not z.formed), ''))


def _clipped(fit: _ShapeFit, zone: _Zone,
             played: List[Tuple[Optional[float], Optional[float]]]) -> _Zone:
    """A zone out of play with its interval clipped at the zones in play `played` nearest its
    point on either side, so no reported zones overlap: a zone out of play lies outside both
    fits' drop sets, the zones in play inside one of them."""
    x_c = float(fit.axis(float(zone.res.x[2])))
    lo, hi = zone.lo, zone.hi
    for p_lo, p_hi in played:
        if p_hi is not None and p_hi <= x_c and (lo is None or lo < p_hi):
            lo = p_hi
        if p_lo is not None and p_lo >= x_c and (hi is None or hi > p_lo):
            hi = p_lo
    return zone._replace(lo=lo, hi=hi)


def _combined_zones(fit: _ShapeFit, primary: _ZoneFit, second: Optional[_ZoneFit],
                    piece: Optional[Callable[[Optional[float], Optional[float]],
                                             Optional[_Zone]]]) -> List[_Reported]:
    """The reported zones, ascending by their point's shape. Without a second fit, the
    primary's zones as they stand. With one (the replicate arm's fit under equal relative
    noise), two primary zones are never merged: each primary zone in play is one reported zone,
    with its own values; each second-fit zone in play that overlaps one primary zone widens it
    (`_widened`); one that overlaps several is cut at the inner edges of the primary zones it
    overlaps, each piece, the second fit's zone over that interval (`piece`), widening the
    primary zone it overlaps, and each piece between two of them a zone of its own; and one
    that overlaps none is a zone of its own, its values the second fit's, found under equal
    relative noise. So a shape is in play when it lies in either fit's drop set, and a rival
    leaves play only when both fits exclude it. The zones out of play of each fit whose point
    lies outside every zone in play follow, their intervals clipped at the zones in play
    (`_clipped`); a second-fit zone out of play that overlaps one of the primary's joins it, its
    interval the hull and its exclusion confidence the smaller. A zone out of play reports no
    range."""
    if second is None:
        return [_reported(z, i == primary.best) for i, z in enumerate(primary.zones)]
    primary_in = [(i, z) for i, z in enumerate(primary.zones) if z.in_play]
    members: Dict[int, List[_Zone]] = {i: [] for i, _z in primary_in}
    own: List[_Zone] = []
    for z2 in (z for z in second.zones if z.in_play):
        over = [(i, z) for i, z in primary_in if _overlap(z, z2)]
        if len(over) <= 1:
            (members[over[0][0]] if over else own).append(z2)
            continue
        for j, (i, z) in enumerate(over):
            left = z2.lo if j == 0 else z.lo
            right = z2.hi if j == len(over) - 1 else z.hi
            cut = piece(left, right) if piece is not None else None
            if cut is not None:
                members[i].append(cut)
            if j < len(over) - 1:
                gap_lo, gap_hi = z.hi, over[j + 1][1].lo
                if gap_lo is not None and gap_hi is not None and gap_lo < gap_hi:
                    gap = piece(gap_lo, gap_hi) if piece is not None else None
                    if gap is not None:
                        own.append(gap)
    out = [_widened(z, members[i], i == primary.best) for i, z in primary_in]
    out += [_reported(z, False)._replace(noise_model=SHAPE_NOISE_EQUAL_RELATIVE) for z in own]
    played = [(r.lo, r.hi) for r in out if r.formed]

    def outside(zone):
        x_c = float(fit.axis(float(zone.res.x[2])))
        return not any(_within(x_c, lo, hi) for lo, hi in played)

    rivals = [_reported(_clipped(fit, z, played), False) for z in primary.zones
              if not z.in_play and outside(z)]
    for z2 in (z for z in second.zones if not z.in_play and outside(z)):
        z2 = _clipped(fit, z2, played)
        hits = [k for k, r in enumerate(rivals) if _overlap(r, z2)]
        if len(hits) == 1:
            r = rivals[hits[0]]
            rivals[hits[0]] = r._replace(
                lo=_hull_end([r.lo, z2.lo], lower=True),
                hi=_hull_end([r.hi, z2.hi], lower=False),
                exclusion=min(r.exclusion, z2.exclusion))
        elif not hits:
            rivals.append(_reported(z2, False)._replace(noise_model=SHAPE_NOISE_EQUAL_RELATIVE))
    return sorted(out + rivals, key=lambda r: float(r.zone.res.x[2]))


def _across(reported: List[_Reported], name: str):
    """A quantity's (value, lower, upper) across every zone in play, normalized: the best
    zone's value and the hull of the in-play zones' ranges, a None half-width on a side any
    leaves open (`_hull_range`); None with the best below the size floor or its value
    undefined. Returned with why it is never formed where no zone in play carries a range of
    the quantity, both sides then open: the best zone's own reason (`_Zone.absent`), a key of
    `core.notes.NO_PM_REASONS`; '' where one carries a range, or no value is returned."""
    best = next(r for r in reported if r.best)
    value = best.zone.values.get(name, float('nan'))
    if best.zone.collapsed or not math.isfinite(value):
        return None, ''
    hull, ranged = _hull_range(value, [(r.zone.values.get(name, float('nan')),
                                        r.ranges.get(name), r.zone.collapsed)
                                       for r in reported if r.in_play], none_opens=True)
    if hull is None:
        return None, ''
    return (value,) + hull, ('' if ranged else best.zone.absent[name])


def _determined(reported: List[_Reported], fit: _ShapeFit, fits) -> bool:
    """The fit is determined: exactly one zone in play, closed on both sides, and (the
    ellipsoid) the profile at the sphere, eps = 1, above the drop level of every fit `fits`."""
    in_play = [r for r in reported if r.in_play]
    if len(in_play) != 1:
        return False
    zone = in_play[0]
    if not (zone.formed and zone.lo is not None and zone.hi is not None):
        return False
    return not fit.sphere or all(f.sphere_out for f in fits if f is not None)


def _shape_range(fit: _ShapeFit, r: _Reported):
    """A reported zone's shape range as half-widths about its point's shape, a side None where
    open; None where none is formed, the zone is below the size floor or it is out of play (a
    zone out of play carries no range). A closed side is at least 0: a zone split at the sphere
    whose point lands a unit in the last place past eps = 1 ends at its point there."""
    return _shape_range_and_absent(fit, r)[0]


def _shape_range_and_absent(fit: _ShapeFit, r: _Reported):
    """`_shape_range` with why it is None, a key of `core.notes.NO_PM_REASONS`, in the order
    `_WeightedFit.ranged_zone` reads a zone: '' out of play, where no range is formed by
    design; why no level exists where it is not formed (`_Reported.unformed`); the fit's size on
    its bound below the size floor ('size_on_bound'), the shape being no size of its own; and
    the zone's own (`_Zone.absent`) where its hull formed none. '' beside a range."""
    if not r.in_play:
        return None, ''
    if not r.formed:
        return None, r.unformed
    if r.zone.collapsed:
        return None, _size_floor_reason('shape')
    if r.shape_range is None:
        return None, r.zone.absent['shape']
    shape = float(r.zone.res.x[2])
    lo, hi = r.shape_range
    return (None if lo is None else max(shape - fit.unaxis(lo), 0.0),
            None if hi is None else max(fit.unaxis(hi) - shape, 0.0)), ''


def _range_pm_notes(r: _Reported, report: '_ShapeReport', rows, across) -> Tuple[Note, ...]:
    """The `no_pm` records of one reported zone's ranges, both shape fits' one mint rule.
    `rows` are `(range_field, value, range, why)`: a range that is None beside a finite value
    is named for `why`, its zone's reason (`_Zone.absent`, `_shape_range_and_absent`), on a
    zone in play only, since a zone out of play carries no range by design and its exclusion
    is the word. `across` are `(across_field, (value, lower, upper) or None, quantity)`: an
    across-shape range never formed (`_ShapeReport.across_absent`, the best zone's reason) is
    named beside its value, on every member, each of which reports it."""
    out = [(field, value, None, why) for field, value, rng, why in rows
           if r.in_play and rng is None]
    out += [(field, triple[0], None, report.across_absent.get(name, ''))
            for field, triple, name in across
            if triple is not None and report.across_absent.get(name, '')]
    return no_pm_notes(*out)


def _shape_interval(fit: _ShapeFit, r: _Reported):
    """A reported zone's interval of the shape, `(from, to)`, an end None where open: its
    interval on the profile axis (`_Zone.lo`, `_Zone.hi`) in the shape's own units. In play,
    its stretch of the fit's drop set, the set at `zone_drop_confidence` the verdict reads;
    out of play, its point's own one-standard-error interval within its basin. Not a +/-,
    which a zone in play reports as its range (`_shape_range`); None where none is formed."""
    if not r.formed:
        return None
    return (None if r.lo is None else fit.unaxis(r.lo),
            None if r.hi is None else fit.unaxis(r.hi))


def _zone_resolved(r: _Reported) -> bool:
    """True when a reported zone above the size floor is closed on both sides: a zone in play
    by its shape range, one out of play by its interval."""
    if r.zone.collapsed or not r.formed:
        return False
    if r.in_play:
        return r.shape_range is not None and None not in r.shape_range
    return r.lo is not None and r.hi is not None


class _ShapeReport(NamedTuple):
    """What every member of a shape fit's list shares (`_shape_report`); `across_absent` why
    each across-shape range is never formed ('' where it is, `_across`)."""
    reported: List[_Reported]
    degenerate: bool
    n_in_play: int
    sphere: float
    across: Dict[str, Optional[Tuple[float, Optional[float], Optional[float]]]]
    noise_model: str
    refused: str
    zone_drop_confidence: float
    profile: Dict[str, Any]
    noise_choice: str
    across_absent: Mapping[str, str] = MappingProxyType({})


def _reciprocal(x: float) -> float:
    """1 / x where x is a positive finite number with a finite reciprocal, else NaN."""
    return 1.0 / x if (math.isfinite(x) and x > 0 and math.isfinite(1.0 / x)) else float('nan')


def _profile_tau(zone_fit: Optional[_ZoneFit]):
    """A fit's profile t on its nodes, sqrt(max(S~ - S_best, 0) / s^2) with
    s^2 = S_best / (N - P), NaN at a node no physical fit reaches; None without a fit."""
    if zone_fit is None:
        return None
    dof = zone_fit.dof
    s2 = zone_fit.s_best / dof if (math.isfinite(dof) and dof > 0) else float('nan')
    return tuple(float(math.sqrt(max(s - zone_fit.s_best, 0.0) / s2))
                 if (math.isfinite(s) and math.isfinite(s2) and s2 > 0) else float('nan')
                 for s in zone_fit.profile.s)


def _shape_report(fit: _ShapeFit, primary: _ZoneFit, second: Optional[_ZoneFit], piece,
                  noise_model: str, refused: str, zone_drop_confidence: float,
                  noise_choice: str = '') -> _ShapeReport:
    """The combined zones (`_combined_zones`), the verdict (`_determined`), the across-shape
    Rg, Mw and A2 (`_across`, normalized), the sphere's confidence (the smaller of the two
    fits'), and the primary's profile in physical units with the second fit's profile t
    beside it and the level of profile t at one standard error
    (`analysis.uncertainty.profile_t_level`);
    `noise_choice` is the choice in force, '' where the set offered none."""
    reported = _combined_zones(fit, primary, second, piece)
    sphere_values = [f.sphere for f in (primary, second)
                     if f is not None and not math.isnan(f.sphere)]
    names = ('rg', 'mw') + (('a2',) if fit.thermodynamic else ())
    across, across_absent = {}, {}
    for name in names:
        across[name], across_absent[name] = _across(reported, name)
    thetas = primary.profile.theta
    nan = float('nan')
    profile = {
        'axis': tuple(float(v) for v in fit.nodes),
        'tau': _profile_tau(primary),
        'rg': tuple(nan if th is None else float(fit.rg_of(th)) for th in thetas),
        'mw': tuple(nan if th is None else _reciprocal(float(th[0]) * fit.y_scale)
                    for th in thetas),
        'a2': (tuple(nan if th is None else float(th[3] * fit.y_scale) for th in thetas)
               if fit.thermodynamic else None),
        'tau_equal_relative': _profile_tau(second),
        'tau_level': unc.profile_t_level(primary.dof),
    }
    return _ShapeReport(reported, not _determined(reported, fit, (primary, second)),
                        sum(r.in_play for r in reported),
                        min(sphere_values) if sphere_values else nan, across, noise_model,
                        refused, float(zone_drop_confidence), profile, noise_choice,
                        MappingProxyType(across_absent))


def _run_shape_fit(fit: _ShapeFit, design, y, known_weights, zone_drop_confidence: float,
                   noise_choice: str = SHAPE_NOISE_COMBINED):
    """A shape fit's zones under its noise model, or None where nothing fits. With
    `known_weights` (a weight per point on the normalized ordinate) one fit with those weights
    held fixed; otherwise the arm `_replicate_noise` selects, its weights from two cycles of
    generalized least squares (`_gls_root_weights`), and on the replicate arm what
    `noise_choice` asks: a second fit under equal relative noise, combined with the first
    (`_combined_zones`), the default; the first fit alone; or the second fit alone, which then
    reports under equal relative noise. Each fit's zones are found (`_WeightedFit.zones`) and
    its zones in play profiled (`_WeightedFit.ranged`); a zone out of play keeps its value,
    its interval and its exclusion confidence and carries no range. A profile that finds a
    better solution than its zone's polish inserts it, and that fit's zones are read and
    profiled again, once a fit. Each fit is computed as it is in the combination."""
    applied = ''
    if known_weights is not None:
        w = np.asarray(known_weights, dtype=float).ravel()
        if not (w.size == fit.yn.size and np.all(np.isfinite(w)) and np.all(w > 0)):
            raise ValueError("_known_weights needs one positive finite weight per point")
        fits = [_WeightedFit(fit, np.sqrt(w / np.mean(w)), 'known', zone_drop_confidence)]
        noise_model, refused = 'known', ''
    else:
        g, g_second, noise_model, refused = _replicate_noise(design.angle, design.c, y,
                                                             design.rel_se, design.n_rep)
        if g_second is not None:
            applied = noise_choice
            if noise_choice == SHAPE_NOISE_EQUAL_RELATIVE:
                g, g_second, noise_model = g_second, None, SHAPE_NOISE_EQUAL_RELATIVE
            elif noise_choice == SHAPE_NOISE_REPLICATES:
                g_second = None
        sqrt_w = _gls_root_weights(fit, g)
        if sqrt_w is None:
            return None
        fits = [_WeightedFit(fit, sqrt_w, noise_model, zone_drop_confidence)]
        if g_second is not None:
            sqrt_w2 = _gls_root_weights(fit, g_second)
            if sqrt_w2 is not None:
                fits.append(_WeightedFit(fit, sqrt_w2, SHAPE_NOISE_EQUAL_RELATIVE, zone_drop_confidence))
    zone_fits = [f.zones() for f in fits]
    while True:
        if zone_fits[0] is None:
            return None
        if len(zone_fits) > 1 and zone_fits[1] is None:
            fits, zone_fits = fits[:1], zone_fits[:1]
        ranged, again = [], False
        for i, (weighted, zone_fit) in enumerate(zip(fits, zone_fits, strict=True)):
            out, missed = weighted.ranged(zone_fit)
            if missed is not None and weighted.restart(missed):
                zone_fits[i] = weighted.zones()
                again = True
            ranged.append(out)
        if not again:
            break
    piece = None
    if len(fits) > 1:
        def piece(lo, hi, weighted=fits[1]):
            zone = weighted.zone_over(lo, hi)
            return None if zone is None else weighted.ranged_zone(zone)[0]
    return _shape_report(fit, ranged[0], ranged[1] if len(ranged) > 1 else None, piece,
                         noise_model, refused, zone_drop_confidence, applied)


def _guinier_covariance(q, c, theta_g, res, sqrt_w, thermodynamic: bool, estimator: str,
                        cond_limit: float):
    """`(cov, cond, well_conditioned)` of a shape fit's zone below the size floor, from the
    exact Guinier-limit design (`_guinier_design`) at `theta_g` = (its normalized 1/Mw, its
    Rg), the design the sphere, coil and Mie fits take there, its rows scaled by the root
    weights `sqrt_w` as the weighted residuals `res.fun` are; columns (1/Mw, Rg[, A2]). To that
    order the model depends on no other parameter, so the shape, or the radii beyond the Rg
    they give, reduce no residual and consume no degree of freedom: the design's own count is
    the fit's."""
    design = _guinier_design(q, c, theta_g, thermodynamic) * np.asarray(sqrt_w)[:, None]
    return unc.covariance_from_jacobian(design, res.fun, estimator, cond_limit)


def _scaled_half_widths(half_widths, scale: float):
    """Half-widths of a quantity linear in a normalized parameter, times its positive scale
    (A2 from the normalized A2); None stays None."""
    if half_widths is None:
        return None
    return tuple(None if h is None else h * scale for h in half_widths)


def _mw_half_widths(inv_mw_n: float, half_widths, y_scale: float):
    """Mw's profile range from 1/Mw's, in the fit's normalized 1/Mw (times `y_scale` in
    physical units). Mw = 1/(1/Mw) is monotone, so holding Mw holds 1/Mw and the profile sum of
    squares is the same function (Bates & Watts Eq. 6.3, p. 205): the interval maps endpoint
    to endpoint, 1/Mw's upper end to Mw's lower. A side whose 1/Mw end is open, or reaches
    1/Mw = 0, is open."""
    if half_widths is None:
        return None
    lo, hi = half_widths
    mw = 1.0 / (inv_mw_n * y_scale)
    # Mw - 1/(1/Mw + hi) and 1/(1/Mw - lo) - Mw, rearranged so no near-equal pair is
    # subtracted: a half-width far below Mw would otherwise round to 0.
    lower = None if hi is None else mw * (hi / (inv_mw_n + hi))
    upper = (None if (lo is None or not (math.isfinite(inv_mw_n - lo) and inv_mw_n - lo > 0))
             else mw * (lo / (inv_mw_n - lo)))
    return (lower, upper)


def _mw_across(across, y_scale: float):
    """`_mw_half_widths` for an across-shape `(value, lower, upper)` in normalized 1/Mw; None
    where the best zone's 1/Mw is not a positive finite number in physical units, so no Mw
    exists to range (an overflowed or underflowed parameter, which the builder names)."""
    if across is None:
        return None
    inv_n, lo, hi = across
    mw = _reciprocal(inv_n * y_scale)
    if math.isnan(mw):
        return None
    return (mw,) + _mw_half_widths(inv_n, (lo, hi), y_scale)


def _scaled_across(across, scale: float):
    """An across-shape `(value, lower, upper)` of a quantity linear in a normalized parameter,
    times its positive scale (A2); None stays None."""
    if across is None:
        return None
    return (across[0] * scale,) + _scaled_half_widths(across[1:], scale)


def _zone_core_design(r: _Reported, q, c, thermodynamic: bool, estimator: str,
                      cond_limit: float, rg: float):
    """`(cov, cond, well_conditioned)` of a reported zone: below the size floor the weighted
    exact Guinier design at (its normalized 1/Mw, `rg`) (`_guinier_covariance`), above it the
    CORE (1/Mw, size[, A2]) columns of its weighted Jacobian, the shape column left out, so
    Mw's verdict does not hinge on a shape the data leave undetermined. The covariance is
    read on neither side: a zone's +/- is its profile range above the floor, and below it
    none is reported."""
    res = r.zone.res
    if r.zone.collapsed:
        return _guinier_covariance(q, c, (float(res.x[0]), rg), res, r.zone.sqrt_w,
                                   thermodynamic, estimator, cond_limit)
    core = [0, 1] + ([3] if thermodynamic else [])
    return unc.covariance_from_jacobian(np.asarray(res.jac, dtype=float)[:, core], res.fun,
                                        estimator, cond_limit)


def _collapse_ses(cov_n, inv_mw: float, y_scale: float, thermodynamic: bool):
    """`(mw_se, a2_se)` from a covariance in normalized (1/Mw, size[, A2]), a sphere, coil or
    Mie fit's: above the size floor the full fit's, in (1/Mw, Rg[, A2]); below it the fit's
    with the size on its bound, its size row and column zero (`_held_size_ses`). Only the
    1/Mw and A2 entries are read. Mw = 1/inv_Mw through the delta method, A2 a linear
    read-out; None where the covariance is not finite."""
    scale_vec = np.array([y_scale, 1.0, y_scale][:cov_n.shape[0]])
    cov = cov_n * np.outer(scale_vec, scale_vec)
    if not np.all(np.isfinite(cov)):
        return None, None
    p = cov.shape[0]
    j = np.zeros(p)
    j[0] = -1.0 / unc.power_or_nan(inv_mw, 2)
    mw_se = unc.se_or_none(unc.propagate(j, cov))
    a2_se = None
    if thermodynamic:
        j = np.zeros(p)
        j[2] = 1.0
        a2_se = unc.se_or_none(unc.propagate(j, cov))
    return mw_se, a2_se


def _held_size_ses(q, c, yn, inv_mw: float, y_scale: float, thermodynamic: bool,
                   estimator: str, cond_limit: float, *, point_sens=None):
    """`(mw_se, a2_se, absent)` of a sphere, coil or Mie fit whose size rests on its bound: the
    covariance of the fit with the size held there, as the covariance of an inequality-
    constrained least-squares fit with its binding constraint given (Liew 1976, p. 747,
    Eqs. 3.6-3.9), read by `_collapse_ses`.

    Below the size floor the fit is linear in the Guinier limit (`_guinier_design`): the
    normalized ordinate `yn` = a + s q^2 [+ 2 A2 c], a the normalized 1/Mw and
    s = a c(m) Rg^2 / 3 (c(m) the Mie sphere's contrast factor, 1 for the other models), which
    the size's bound keeps at or above 0, and a fit below the floor is read as this one with s
    on its bound. Given the binding set, the estimate is linear in the unconstrained one,
    b* = M beta_hat (Eq. 3.6; its constant is 0 for a bound at 0), with
    M = I - (X'X)^-1 A'(A (X'X)^-1 A')^-1 A, A the row picking s (Eq. 3.9's form, on the one
    binding row), so V(b*) = M V(beta_hat) M' (Eq. 3.7), the noise read from the UNCONSTRAINED
    fit's residuals e = y - X beta_hat (Eq. 3.8). Its (1/Mw[, A2]) block is the held fit's
    estimate's covariance, and its s row and column are zero. The held fit's own residuals
    are not used: a fit collapses where its q^2 slope came out at or below zero, and its
    residuals then lack the q^2 component the bound removed, small by that selection.
    V(beta_hat) is formed by `estimator`: the classical opt-in is Eq. 3.8 itself, RSS/(n - k)
    times (X'X)^-1, k the columns; HC3, the default, stands in for that sigma^2 (X'X)^-1, the
    program's standing substitution of its estimator. Given `point_sens`, each normalized
    ordinate's own standard error (a fit whose every point is averaged), V(beta_hat) is the
    points' covariance X+ G G' X+' instead (`uncertainty.covariance_from_points`), no residual
    read and `estimator` not consulted; M is unchanged, so V(b*) = M V(beta_hat) M' is then
    exact for b* = M beta_hat, which is linear in the ordinates.

    Liew's covariance is for a given binding set, the matrix he calls "untruncated" (p. 748);
    reading the bound the data drove the fit onto as that set is the program's step. M is
    formed without inverting X'X: it is the identity with its s column replaced by (delta, 0),
    delta the least-squares coefficients of the q^2 column on the free columns, from the
    partitioned inverse of X'X (linear algebra, not Liew's). `absent` holds why each +/- is
    absent, by its field (`mw_se`, `a2_se`): the unconstrained covariance's own word
    ('no_point_left_over' at two angles of one concentration, where n = k, on the scatter's
    basis alone), '' where it gives one (and for A2 at one concentration)."""
    q = np.asarray(q, dtype=float)
    cols = [np.ones_like(q), q * q]
    if thermodynamic:
        cols.append(2.0 * np.asarray(c, dtype=float))
    design = np.column_stack(cols)
    free = [0, 2] if thermodynamic else [0]
    unconstrained = unc.multilinear_fit(design, yn, estimator, cond_limit,
                                        point_sens=point_sens)
    m = np.eye(design.shape[1])
    m[:, 1] = 0.0
    m[free, 1] = unc._lstsq_coeffs(design[:, free], design[:, 1])
    mw_se, a2_se = _collapse_ses(m @ unconstrained.cov @ m.T, inv_mw, y_scale, thermodynamic)
    words = unconstrained.se_absent
    return mw_se, a2_se, {'mw_se': words[0], 'a2_se': words[2] if thermodynamic else ''}


@dataclass
class EllipsoidFormFactorResult:
    """One zone of an ellipsoid-of-revolution P(q) fit (Pedersen 1997 Eq. 61).

    `ellipsoid_form_factor_analysis` returns a LIST of these, one per zone of axial ratios the
    data allow, in ascending axial ratio. The fit's shape profile, its weighted sum of squares
    minimized over every other parameter at each axial ratio across the whole search extent,
    is read at the drop level, the confidence `zone_drop_confidence` against the best fit: the
    zones in play are the connected stretches of the axial ratios within it, each split at the
    sphere, eps = 1, so each side is its own zone, and every value a member in play reports is
    its lowest point's. Each carries `exclusion_confidence`, the confidence at which the data
    exclude it against the best zone. A separate minimum outside that set is listed out of play
    (`excluded`): with its value, its exclusion confidence and its interval
    (`axial_ratio_interval`), but out of the verdict and the across-shape ranges and carrying
    no +/-. `degenerate` is True on every member unless the fit is determined: exactly one zone
    in play, closed on both sides, and the sphere outside the drop level's set. Size is the
    radius of gyration `rg_nm`; `axial_ratio`
    (epsilon = polar/equatorial: >1 prolate, <1 oblate) is the shape, with the equatorial
    radius R, the polar semi-axis eps*R and the long dimension 2 R max(1, eps), a prolate's
    length or an oblate's diameter, derived; `sphere_exclusion_confidence` says how strongly
    the data exclude a sphere. The fit is APPARENT at one concentration (`is_apparent=True`)
    and THERMODYNAMIC across concentrations. Rg and the axial ratio come from the angular
    shape and survive an uncalibrated run; Mw / A2 need calibration.

    Uncertainty (invariant 8) is one kind of +/-, the one-standard-error profile range of the
    weighted fit, under the noise model `noise_model` names: 'replicates', a variance function
    fitted to the replicates' spread over angle; 'equal_relative', equal relative noise at every
    angle, assumed where the points carry no replicates (`replicate_arm_refused` says why a
    fit carrying replicates did not use them). On a fit with replicates `noise_choice` says
    what it reports: 'combined' (the default), the variance-function fit and a second fit under
    equal relative noise together, a zone in play where either fit keeps it, each range the
    hull of the two fits' and each exclusion confidence the smaller of theirs; 'replicates',
    the variance-function fit alone; 'equal_relative', the equal-relative-noise fit alone, its
    `noise_model` 'equal_relative'. A zone in play carries each `*_range`, two half-widths, a
    None half-width on a side the profile leaves open within the search extent, profiled with
    the axial ratio bounded to the zone against its own lowest point, read as its own fit; the
    axial ratio's is the hull of the zone's points within one standard error of that point. A
    zone out of play is not profiled and every `*_range` of it is None, as the zones the data
    do not exclude are the only ones a +/- is formed for. Weights estimated from
    replicates are treated as known, which makes the ranges optimistic (Carroll & Ruppert
    1988, pp. 70 and 93; their bootstrap, the remedy, is not built). A zone below the size
    floor carries no +/- (`_size_above_floor`): no range, and no standard error in its place,
    so `mw_se` and `a2_se` are None on every zone. Rg, Mw and A2 across
    every zone in play are `rg_across_shapes`, `mw_across_shapes` and `a2_across_shapes`. The
    shape profile itself is carried, the same on every member (`profile_*`).
    """
    model: str                        # always 'ellipsoid' (uniform with FormFactorResult)
    is_apparent: bool
    converged: bool
    # The fit is NOT determined: more than one zone in play, the zone in play open on a side,
    # or it holds the sphere. The same on every member.
    degenerate: bool
    is_prolate: bool                  # axial_ratio > 1
    # fitted quantities, at this zone's own minimum
    mw_g_per_mol: float               # apparent at single c; thermodynamic across c
    rg_nm: float                      # radius of gyration
    axial_ratio: float                # epsilon = polar/equatorial semi-axis
    semi_axis_equatorial_nm: float    # R (derived from Rg, eps)
    semi_axis_polar_nm: float         # eps * R (derived)
    a2_mol_mL_per_g2: Optional[float] # thermodynamic only (None when apparent)
    # fit context
    q_nm_inv: np.ndarray
    kc_over_dR: np.ndarray
    concentrations_g_per_mL: np.ndarray
    n_points: int
    n_concentrations: int
    n_angles: int
    qrg_max: float                    # max q*Rg over the fitted points (regime indicator)
    r_squared: float                  # on the unweighted normalized ordinate
    calibrated: bool
    mw_reliable: bool                 # False if uncalibrated / non-physical / ill-conditioned
    a2_reliable: bool = False
    # The axial ratio's trust verdict: the fit converged, the blank was measured
    # (`blank_measured`, as on every reliability verdict here) and the size floor held
    # (below it P(q) has collapsed to 1). How well the data determine the ratio is its
    # range, the zone, not a verdict.
    axial_ratio_reliable: bool = True
    # True when this zone is closed on both sides, a reading of its uncertainty for the
    # surfaces that ask whether the data bound the ratio: a zone in play by its axial ratio's
    # range, a zone out of play by its interval. The blank never moves this field.
    axial_ratio_resolved: bool = True
    # Conservative proxy: past the sphere first-minimum qRg the single-particle fit is
    # ill-conditioned (Mw/zero-location trade off); the orientation-averaged ellipsoid P
    # smears the minimum, so this is a conservative (early) flag -- Mw/A2 reliability
    # suppressed past it, Rg still reported. Also False below FORM_FACTOR_MIN_SIZE_NM, the
    # same predicate's lower tail, where P(q) has collapsed to 1.
    form_factor_valid: bool = True
    # None on every zone: a zone's +/- are the *_range fields, and below the size floor it
    # reports none (`_size_above_floor`). Kept so the form-factor results share one shape.
    mw_se: Optional[float] = None
    a2_se: Optional[float] = None
    # False when the fitted Rg is sub-molecular -- see FormFactorResult.rg_reliable.
    rg_reliable: bool = True
    # The covariance estimator the fit was asked for, which no +/- of it reads.
    se_estimator: str = 'hc3'
    # Conditioning of the CORE (1/Mw, Rg[, A2]) columns of the weighted Jacobian at this zone's
    # point (below the size floor, of the weighted exact Guinier design), the axial ratio's
    # column left out, so Mw's reliability does not hinge on a shape the data leave
    # undetermined.
    well_conditioned: bool = True
    cond: float = float('nan')
    n_solutions: int = 1              # the number of zones listed, as `n_zones`
    # Every note of the zone, as Notes; its degeneracy is put into words by
    # core.shape_statement (read off `degenerate` and each zone's exclusion confidence),
    # never a note.
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult): False ->
    # no dn/dc was supplied, so K was 1 and Mw/A2 here are on an arbitrary optical
    # scale. The angular sizes are untouched -- K multiplies the whole Kc/dR ordinate
    # and cancels in every coefficient ratio.
    dn_dc_supplied: bool = True
    # The third scale and the series left out (see FormFactorResult's two fields).
    concentration_supplied: bool = True
    series_without_concentration: int = 0
    # Carried forward from the Rayleigh result(s) this fit consumed, so a number
    # cannot be read without its origin whichever exporter writes it. A record; it
    # enters no computation. Empty for an ordinary loaded measurement.
    derived_provenance: str = ''
    # Which solvent blank the contributing points were referenced against, when
    # it is not the sample reference; copied from the Rayleigh result(s) exactly as
    # derived_provenance is, and exported beside it. '' for the common case.
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Optical context (fixed user inputs), echoed like the Mie/core-shell siblings so the
    # plot layer can form k = 2*pi*n/lambda and cap the model grid at back-scatter q = 2k.
    # Always populated by the fit (the ellipsoid has one model, so no Mie-style
    # conditional); Optional only for hand-built stand-ins.
    n_medium: Optional[float] = None
    wavelength_nm: Optional[float] = None
    # The size floor the verdicts above read, echoed as `qrg_max_valid` is.
    form_factor_min_size_nm: float = FORM_FACTOR_MIN_SIZE_NM
    # The confidence at which the data exclude this zone against the best zone, the two-sided
    # Student-t probability of tau = sqrt((S_zone - S_best) / s^2) on N - P degrees of
    # freedom, s^2 = S_best / (N - P) (Bates & Watts Eq. 6.4, p. 205): 0 for the best, NaN
    # where no variance exists; under the combined `noise_choice` the smaller of the two fits'.
    # Neither book gives a rule for a separate local minimum; this use of the profile-t scale
    # is the program's.
    exclusion_confidence: float = float('nan')
    # How strongly the data exclude a sphere: the nested F confidence of the weighted
    # restricted fit eps = 1 against the best zone (Bates & Watts Table 3.5, p. 104), the
    # same on every member, under the combined `noise_choice` the smaller of the two fits'. At
    # a sphere the statistic's law is not the regular F law it is referred to: Rotnitzky et
    # al. 2000, Theorem 4, p. 262, print a half-and-half mixture for the simple null, and its
    # carrying over to this composite test is an inference, so the stated confidence is
    # conservative there. NaN with the best zone below the size floor, whose shape the data do
    # not see.
    sphere_exclusion_confidence: float = float('nan')
    # Out of play: a separate minimum whose profile lies above the drop level, excluded at more
    # than `zone_drop_confidence` against the best zone by every fit. Still listed with its
    # value, its interval and its exclusion confidence; out of the verdict and the across-shape
    # ranges, and carrying no +/- (every *_range None). The best never is.
    excluded: bool = False
    # This zone is the fit's best: the zone of the lowest weighted sum of squares (under the
    # combined `noise_choice`, the variance-function fit's), the one the fit's best reading
    # comes from and whose values every `*_across_shapes` carries. Exactly one zone of a fit
    # is. Another may read an exclusion confidence of 0 too: the smaller of the two fits'
    # readings, or a sum of squares the polish cannot tell from the best's, as on noise-free
    # data. False on the no-fit sentinel.
    is_best: bool = False
    # Profile ranges at one standard error, |tau| <= 1 (`analysis.uncertainty.profile_t_level`),
    # about this zone's lowest point, (lower, upper) half-widths in the quantity's units, a None
    # half-width on a side the profile does not close within the search extent; the axial
    # ratio's is the hull of the zone's points within one standard error of it. None on a zone
    # out of play (`excluded`), which is not profiled, below the size floor, and where no range
    # forms (no residual degree of freedom).
    mw_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    rg_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    axial_ratio_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    a2_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    # Rg's, Mw's and A2's (value, lower, upper) across every zone in play: the best zone's
    # value and the hull of the in-play zones' ranges, a None half-width on a side any leaves
    # open, as on the side of a zone below the size floor. The same on every member, on
    # every fit whose best zone is above the size floor (a determined fit's equals its
    # zone's); None otherwise, and A2's when apparent.
    rg_across_shapes: Optional[Tuple[float, Optional[float], Optional[float]]] = None
    mw_across_shapes: Optional[Tuple[float, Optional[float], Optional[float]]] = None
    a2_across_shapes: Optional[Tuple[float, Optional[float], Optional[float]]] = None
    # The zones listed and those in play, the same on every member.
    n_zones: int = 1
    n_zones_in_play: int = 1
    # The fit's noise model ('replicates' or 'equal_relative'), why a fit carrying replicate
    # information took equal relative noise ('incomplete': not every point or group carries
    # it; 'no_spread': replicates agreeing exactly; 'mixed': means of runs and points loaded
    # more than once, neither for every point; '' where none was carried), and the
    # model of the fit this zone was found under ('equal_relative' on the replicate arm for a
    # zone the second fit alone found).
    noise_model: str = SHAPE_NOISE_EQUAL_RELATIVE
    replicate_arm_refused: str = ''
    zone_noise_model: str = SHAPE_NOISE_EQUAL_RELATIVE
    # What the fit reports of its two fits on the replicate arm, the `noise_choice` it ran
    # under ('combined', 'replicates' or 'equal_relative', `SHAPE_NOISE_CHOICES`); '' where
    # the set offered no choice. The fit alone under equal relative noise reports
    # `noise_model` 'equal_relative'.
    noise_choice: str = ''
    # The confidence at which a rival zone leaves play, echoed as the size floor is.
    zone_drop_confidence: float = ZONE_DROP_CONFIDENCE
    # The shape profile, the same on every member: the axial ratios of its nodes, the profile
    # t sqrt(max(S~ - S_best, 0) / s^2) at each, and the Rg, Mw and A2 (None when apparent)
    # at each node's minimum, NaN at a node no physical fit reaches; on the replicate arm
    # under the combined choice the second fit's profile t on the same nodes (None
    # otherwise).
    profile_axis_values: Tuple[float, ...] = ()
    profile_tau: Tuple[float, ...] = ()
    profile_rg_nm: Tuple[float, ...] = ()
    profile_mw_g_per_mol: Tuple[float, ...] = ()
    profile_a2: Optional[Tuple[float, ...]] = None
    profile_tau_equal_relative: Optional[Tuple[float, ...]] = None
    # The profile t at one standard error above the best fit, 1 on any N - P
    # (`analysis.uncertainty.profile_t_level`; tau is Bates & Watts Eq. 6.4, p. 205): the
    # primary fit's best zone's range ends where its profile crosses it, the zone itself at
    # the drop level. The same on every member, both fits sharing N and P; NaN where no degree
    # of freedom is left.
    profile_tau_level: float = float('nan')
    # The long dimension 2 R max(1, eps), a prolate's length 2 eps R or an oblate's diameter
    # 2 R, and the profile ranges of it and of both semi-axes, as `rg_range` (None out of
    # play).
    long_dimension_nm: float = float('nan')
    long_dimension_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    semi_axis_equatorial_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    semi_axis_polar_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    # The zone's interval of the axial ratio, (from, to), an end None where it is open at a
    # search end: in play, its stretch of the drop set, the axial ratios within the
    # `zone_drop_confidence` level (the set the verdict reads); out of play, its own
    # one-standard-error interval about its point, within the ridges that separate it from
    # its neighbours. Not a +/-: a zone in play's is `axial_ratio_range`. None where no
    # level is formed.
    axial_ratio_interval: Optional[Tuple[Optional[float], Optional[float]]] = None


#: The no-fit precondition of the ellipsoid fit: on its sentinel, and its warning's message.
_ELLIPSOID_NO_FIT_NOTE = Note('no_ff_solution', (), {'model': 'ellipsoid of revolution'})


def _ellipsoid_no_fit(q, y, c, n_conc, n_ang, thermodynamic, calibrated, estimator,
                      n_med, wl_nm, *, dn_dc_supplied, blank_measured=True, derived_provenance='',
        blank_provenance='', notes=(), standard_index_known=True, thresholds=None,
        concentration_supplied=True, series_without_concentration=0):
    """The single converged=False sentinel returned when no ellipsoid fits (never []).
    `notes` is the drop and scale notes of the input; the no-fit note joins them."""
    return EllipsoidFormFactorResult(
        model=ff.ELLIPSOID, is_apparent=not thermodynamic, converged=False,
        degenerate=False, is_prolate=False,
        # Nothing was fitted, so the nan Rg is not a size to offer -- matching the
        # core-shell no-fit sentinel.
        rg_reliable=False,
        mw_g_per_mol=float('nan'), rg_nm=float('nan'), axial_ratio=float('nan'),
        semi_axis_equatorial_nm=float('nan'), semi_axis_polar_nm=float('nan'),
        a2_mol_mL_per_g2=None,
        q_nm_inv=q, kc_over_dR=y, concentrations_g_per_mL=c,
        n_points=int(q.size), n_concentrations=n_conc, n_angles=n_ang,
        qrg_max=float('nan'), r_squared=float('nan'), calibrated=calibrated,
        dn_dc_supplied=dn_dc_supplied,
        concentration_supplied=concentration_supplied,
        series_without_concentration=series_without_concentration,
        blank_measured=blank_measured,
        derived_provenance=derived_provenance,
        blank_provenance=blank_provenance,
        mw_reliable=False, a2_reliable=False, axial_ratio_reliable=False,
        axial_ratio_resolved=False, standard_index_known=standard_index_known,
        se_estimator=estimator, well_conditioned=False,
        n_solutions=0, n_zones=0, n_zones_in_play=0,
        notes=tuple(notes) + (_ELLIPSOID_NO_FIT_NOTE,),
        n_medium=float(n_med), wavelength_nm=float(wl_nm), **(thresholds or {}))


def _ellipsoid_grid(P_of, q) -> Optional[_ShapeGrid]:
    """The ellipsoid fit's start grid over (Rg, eps) (`_ShapeGrid`): Rg geometric over
    qRg_max `_START_QRG_LO` to `_START_QRG_HI`, the axial ratio geometric over the
    search extent, `_ELLIPSOID_N_RG` by `_ELLIPSOID_N_EPS` nodes, with 1/P at each
    (`_floored_inverse`; a non-finite P leaves its node to be skipped). None without a
    positive finite q. The grid is the separable problem's (Golub & Pereyra 1973): at fixed
    (Rg, eps) the linear parameters are one solve (`_reduced_sum`), and by their Theorem 2.1
    (p. 416) a global minimizer over the nonlinear parameters gives the full problem's."""
    q = np.asarray(q, dtype=float)
    q_max = float(np.max(q)) if q.size else 0.0
    if not (math.isfinite(q_max) and q_max > 0):
        return None
    rg_grid = np.geomspace(_START_QRG_LO / q_max, _START_QRG_HI / q_max, _ELLIPSOID_N_RG)
    eps_grid = np.geomspace(ELLIPSOID_EPS_MIN, ELLIPSOID_EPS_MAX, _ELLIPSOID_N_EPS)
    inv_p = np.empty((rg_grid.size, eps_grid.size, q.size))
    for i, rg in enumerate(rg_grid):
        for j, eps in enumerate(eps_grid):
            inv_p[i, j] = _floored_inverse(P_of(float(rg), float(eps)))
    return _ShapeGrid(rg_grid, eps_grid, inv_p)


def _ellipsoid_dimension(name: str):
    """d(eps) of an ellipsoid dimension D = Rg d(eps): the equatorial semi-axis R, the polar
    semi-axis eps R (`form_factor.ellipsoid_semi_axes_from_rg`), or the long dimension
    2 R max(1, eps), with R = Rg sqrt(5 / (2 + eps^2))
    (`form_factor.ellipsoid_equatorial_radius_from_rg`)."""
    def equatorial(eps):
        return ff.ellipsoid_equatorial_radius_from_rg(1.0, eps)
    if name == 'semi_axis_equatorial':
        return equatorial
    if name == 'semi_axis_polar':
        return lambda eps: ff.ellipsoid_semi_axes_from_rg(1.0, eps)[1]
    return lambda eps: 2.0 * max(1.0, eps) * equatorial(eps)


def _ellipsoid_quantities(lb: np.ndarray, ub: np.ndarray, grid: _ShapeGrid, at: '_ProfileAt',
                          thermodynamic: bool) -> Dict[str, _ShapeQuantity]:
    """The ellipsoid zone's reported quantities, in its normalized parameters
    (1/Mw, Rg, eps[, A2]) with the axial ratio bounded as `lb` and `ub` bound it: 1/Mw, Rg and
    (thermodynamic) A2 held directly, and the long dimension and the two semi-axes held by a
    one-dimensional reparameterization (`_held_size`: Rg = v / d(eps)), the long dimension in
    two pieces either side of eps = 1 where the zone holds the sphere. Every profile point
    starts also from its scan at v: over the axial ratio for a held size (`_shape_scan`, the
    size at each node the parameterization's own), over the weighted grid's nodes for a held
    1/Mw or A2 (`_linear_scan`). A profile point of Rg, the grid's own size axis, starts also
    from the weighted grid (`_size_seeds`); the dimensions take no grid seed: on planted sets
    at qRg_max 1.2 to 4 it moved no dimension's range past the polish's tolerance and cost a
    third of the fit's time (measured 2026-11-12). The extents are the fit's own bounds --
    1/Mw >= 0, A2 unbounded -- and for a dimension 0 up to its value at the grid's largest Rg
    over the zone: the grid's smallest node is a start-search setting the polish itself
    searches below, so a profile does too."""
    n_par = lb.size
    eps_lo, eps_hi = float(lb[2]), float(ub[2])
    rg_max = float(grid.size[-1])

    def unit(k):
        vec = np.zeros(n_par)
        vec[k] = 1.0
        return vec

    def direct(k, extent, seeds, scan):
        held = _held_parameter(lb, ub, k)
        return _ShapeQuantity(lambda theta: held, lambda theta: float(theta[k]),
                              lambda theta: unit(k), extent, seeds, scan)

    def dimension(name):
        d = _ellipsoid_dimension(name)

        def size_for(v, eps):
            return v / d(eps)

        # The long dimension's d(eps) = 2 max(1, eps) R / Rg has its V-shaped minimum at the
        # sphere, eps = 1, where a polish stepping across it stalls: held in two pieces there.
        held = _held_size(lb, ub, size_for, kink=1.0 if name == 'long_dimension' else None)

        def gradient(theta):
            grad = np.zeros(n_par)
            grad[1] = d(float(theta[2]))
            grad[2] = float(theta[1]) * _derivative(d, float(theta[2]))
            return grad

        ends = [eps_lo, eps_hi] + ([1.0] if eps_lo <= 1.0 <= eps_hi else [])
        return _ShapeQuantity(lambda theta: held,
                              lambda theta: float(theta[1]) * d(float(theta[2])), gradient,
                              (0.0, rg_max * max(d(e) for e in ends)), None,
                              _shape_scan(at, eps_lo, eps_hi, size_for))

    def rg_held(v, _eps):
        return v

    out = {'mw': direct(0, (0.0, math.inf), None, _linear_scan(at, grid, eps_lo, eps_hi, 0)),
           'rg': direct(1, (0.0, rg_max), _size_seeds(grid, eps_lo, eps_hi, rg_held),
                        _shape_scan(at, eps_lo, eps_hi, rg_held))}
    if thermodynamic:
        out['a2'] = direct(3, (-math.inf, math.inf), None,
                           _linear_scan(at, grid, eps_lo, eps_hi, 3))
    for name in ('long_dimension', 'semi_axis_equatorial', 'semi_axis_polar'):
        out[name] = dimension(name)
    return out


def ellipsoid_form_factor_analysis(
    rayleigh_results,
    estimator: str = 'hc3',
    cond_limit: float = unc.COND_LIMIT,
    *,
    form_factor_min_size_nm: float = FORM_FACTOR_MIN_SIZE_NM,
    zone_drop_confidence: float = ZONE_DROP_CONFIDENCE,
    noise_choice: str = SHAPE_NOISE_COMBINED,
    _known_weights=None,
) -> List[EllipsoidFormFactorResult]:
    """Fit the ellipsoid-of-revolution form factor P(q) to Kc/dR across angles (and c).

    Returns a LIST of EllipsoidFormFactorResult -- one per zone of axial ratios the data allow
    (a prolate and an oblate ellipsoid, and at limited q a sphere, can reproduce the same
    P(q)), in ASCENDING axial ratio, each with the confidence at which the data exclude it and
    the ranges profiled inside it; `degenerate` is set on every member unless the fit is
    determined. A no-fit yields a single `converged=False` sentinel, never an empty list.

    The ordinate is Kc/dR = 1/(Mw P(q; Rg, eps)) + 2 A2 c, with P the orientation-averaged
    ellipsoid form factor (analysis/form_factor.ellipsoid_P, Pedersen 1997 Eq. 61). One
    non-zero concentration -> apparent (1/Mw_app, Rg, eps); two or more -> thermodynamic
    (1/Mw, Rg, eps, A2). The fit minimizes the weighted sum of squares on the normalized
    ordinate, sum w_i (y_i - f_i)^2, w_i = 1 / (g_i^2 mu_i^2), g_i the point's relative
    standard deviation under the noise model and mu_i the fitted ordinate (Carroll & Ruppert
    1988, Eq. 2.1, p. 10), the weights estimated by generalized least squares in two cycles
    and then held fixed (`_gls_root_weights`). g comes from the replicates where every
    point carries them (`_replicate_noise`), and is otherwise equal relative noise at every
    angle; a fit with replicates runs twice, under the replicates' variance function and under
    equal relative noise, and reports the two combined (`_combined_zones`). Each fit's shape
    profile over the axial ratio (`_shape_profile`), its zones in play, the stretches of the
    profile within the drop level `zone_drop_confidence` split at the sphere, and the separate
    minima listed out of play (`_WeightedFit`), the profile ranges of the zones in play (a zone
    out of play is not profiled and carries no +/-) and the verdict follow. The sphere's
    confidence is that of the weighted restricted fit eps = 1, the profile's value there.

    Inputs not prescribed by the source: the equal-relative-noise default; the variance
    function's predictor and form (`analysis.uncertainty.fit_variance_function`); the two
    weighting cycles; the profile's nodes (`_ELLIPSOID_PROFILE_NODES`) and the search extent;
    the profile's starts and the wide re-minimization of a separating node; the split of the
    drop set at the sphere; each zone's range measured from its own lowest point with its own
    variance, and its shape range the hull of its points within one standard error of it; the
    candidate rule that lists the minima out of play, and their intervals within their basins;
    the +/- formed only for the zones in play; the scale s^2 of every range where the weights
    are relative (the level, one standard error, is the rule
    `analysis.uncertainty.profile_t_level` states), and that level's use for the candidate
    rule and a zone out of play's interval; the hull across a reported zone's members and
    across the zones in play; the combination of the two fits of a replicated set;
    `ZONE_DROP_CONFIDENCE`; the dimensions' search extents (`_ellipsoid_quantities`); and the
    use of the profile-t scale for a separate zone's exclusion.

    Parameters
    ----------
    rayleigh_results : RayleighRatioResult or sequence of them
        One per concentration (a c = 0 solvent reference is ignored). A series loaded more
        than once at a concentration, or whose points carry a stored relative standard error
        and replicate count, gives the fit its replicates.
    estimator : str
        'hc3' (default) or 'ols' (invariant 8 clause A), echoed as `se_estimator`. No +/- of
        this fit reads it: its +/- are profile ranges, which no covariance estimator
        touches, and a zone below the size floor reports none.
    cond_limit : float
        Numerical-health ceiling on the design condition number.
    form_factor_min_size_nm : float
        The size floor (default ``FORM_FACTOR_MIN_SIZE_NM``), echoed on every result.
    zone_drop_confidence : float
        The exclusion confidence above which a rival zone leaves play (default
        ``ZONE_DROP_CONFIDENCE``), echoed on every result.
    noise_choice : str
        What a fit with usable replicates reports (``SHAPE_NOISE_CHOICES``): the two fits
        combined, 'combined' (default); the fit under the replicates' variance function
        alone, 'replicates'; or the fit under equal relative noise alone, 'equal_relative'.
        Recorded on every result where it applied ('' where the set offered no choice).
    _known_weights : array, optional
        One weight per fitted point on the normalized ordinate, held fixed in place of the
        noise model and its two cycles: one fit, for tests.

    Raises
    ------
    ValueError
        For fewer than three distinct angles (a three-parameter shape fit -- 1/Mw, Rg, eps
        -- needs at least three angular points to constrain the axial ratio), and for a
        `noise_choice` outside ``SHAPE_NOISE_CHOICES``.
    """
    _check_noise_choice(noise_choice)
    if isinstance(rayleigh_results, RayleighRatioResult):
        rayleigh_results = [rayleigh_results]

    q2, c, y, q, n_conc, n_ang, thermodynamic, drop_notes, design = _form_factor_inputs(
        rayleigh_results)
    kept = design.kept
    # The ellipsoid adds an axial-ratio parameter over the sphere/coil fit, so it needs
    # angular CURVATURE to constrain the shape: at least three distinct angles (two only fix
    # a slope -> Rg, blind to eps). This is stricter than the >= 2 angles the Rg-only sphere/
    # coil fit accepts, by design.
    if n_ang < 3:
        raise ValueError(
            "Ellipsoid form-factor P(q) fit needs at least three angles to resolve the "
            f"axial ratio; got {n_ang}."
        )
    all_calibrated, all_dn_dc_supplied, all_blank_measured = _aggregate_scale_flags(kept)
    all_c_supplied = all(bool(getattr(r, 'concentration_supplied', True)) for r in kept)
    # Optical context for the result (display/plot provenance; the Pedersen P(q) itself
    # never needs it) — the cap-safe extraction shared with the Mie and core-shell paths.
    wl_nm, n_med = _echoed_optics(design.considered)

    # Normalize the ordinate (as in form_factor_analysis) so Rg/eps are scale-invariant and
    # the fit is stable at any scale; the factor multiplies only 1/Mw and A2.
    y_scale = _ordinate_scale(y)
    yn = y / y_scale

    q_levels, q_back = _q_levels(q)
    at_levels = _remember_kernel(lambda rg, eps: ff.ellipsoid_P(q_levels, rg, eps))

    def _P(rg, eps):
        return at_levels(rg, eps)[q_back]

    if thermodynamic:
        lb = [0.0, 0.0, ELLIPSOID_EPS_MIN, -np.inf]
        ub = [np.inf, np.inf, ELLIPSOID_EPS_MAX, np.inf]
    else:
        lb = [0.0, 0.0, ELLIPSOID_EPS_MIN]
        ub = [np.inf, np.inf, ELLIPSOID_EPS_MAX]

    scaled = ('mw_g_per_mol', 'a2_mol_mL_per_g2')
    input_notes = tuple(drop_notes) + scale_notes(
        kept, mw=scaled[:1], a2=scaled[1:], scale_free=('rg_nm', 'axial_ratio'))
    all_index_known = all(bool(getattr(r, 'standard_index_known', True)) for r in kept)
    thresholds = dict(form_factor_min_size_nm=float(form_factor_min_size_nm))
    concentration = dict(concentration_supplied=all_c_supplied,
                         series_without_concentration=design.n_without)
    provenance = dict(derived_provenance=_shared_derived_provenance(design.considered),
                      blank_provenance=_shared_blank_provenance(design.considered))

    grid = _ellipsoid_grid(_P, q)
    report = None
    if grid is not None:
        fit = _ShapeFit(
            P=_P, c=c, yn=yn, thermodynamic=thermodynamic, lb=np.asarray(lb, dtype=float),
            ub=np.asarray(ub, dtype=float), grid=grid, nodes=_ELLIPSOID_PROFILE_NODES,
            log_axis=True, size_floor=float(form_factor_min_size_nm),
            q_max=float(np.max(q)), y_scale=y_scale, rg_of=lambda theta: float(theta[1]),
            quantities=lambda lb_z, ub_z, g, at: _ellipsoid_quantities(lb_z, ub_z, g, at,
                                                                       thermodynamic),
            sphere=True)
        report = _run_shape_fit(fit, design, y, _known_weights, zone_drop_confidence,
                                noise_choice)
    if report is None:
        # Emit the same RuntimeWarning the sphere/coil form_factor_analysis raises on a
        # non-converged fit, so a warning-based QC gate sees the ellipsoid no-fit too,
        # rather than the sentinel passing silently.
        _warn_note(_ELLIPSOID_NO_FIT_NOTE, stacklevel=2)
        return [_ellipsoid_no_fit(q, y, c, n_conc, n_ang, thermodynamic,
                                  all_calibrated, estimator, n_med, wl_nm,
                                  dn_dc_supplied=all_dn_dc_supplied,
                                  blank_measured=all_blank_measured, notes=input_notes,
                                  standard_index_known=all_index_known,
                                  thresholds=thresholds, **provenance, **concentration)]
    context = dict(q=q, y=y, c=c, yn=yn, y_scale=y_scale, thermodynamic=thermodynamic,
                   n_conc=n_conc, n_ang=n_ang, calibrated=all_calibrated,
                   estimator=estimator, cond_limit=cond_limit, n_med=n_med, wl_nm=wl_nm,
                   dn_dc_supplied=all_dn_dc_supplied, blank_measured=all_blank_measured,
                   drop_notes=input_notes, standard_index_known=all_index_known,
                   thresholds=thresholds, **provenance, **concentration)
    return [_build_ellipsoid_result(r, report, fit, **context) for r in report.reported]


def _build_ellipsoid_result(r: _Reported, report: _ShapeReport, fit: _ShapeFit, *, q, y, c,
                            yn, y_scale, thermodynamic, n_conc, n_ang, calibrated, estimator,
                            cond_limit, n_med, wl_nm, dn_dc_supplied, blank_measured=True,
                            derived_provenance='', blank_provenance='', drop_notes=(),
                            standard_index_known=True, thresholds=None,
                            concentration_supplied=True, series_without_concentration=0):
    """Assemble one EllipsoidFormFactorResult from a reported zone `r` (`_Reported`) of the
    fit's report (`_ShapeReport`). `thresholds` holds the size floor the verdicts read (the
    default where None), echoed on the result.

    Every value is the zone's own minimum's. Its ranges are the profile ranges in physical
    units (`_mw_half_widths` maps 1/Mw's, A2's scaled), the axial ratio's its interval
    (`_shape_range`); `well_conditioned` reads the core (1/Mw, Rg[, A2]) design. Below the
    size floor the conditioning is the exact Guinier design's (`_guinier_covariance`), and the
    zone carries no +/- (`_size_above_floor`).
    """
    thresholds = {'form_factor_min_size_nm': FORM_FACTOR_MIN_SIZE_NM, **(thresholds or {})}
    res = r.zone.res
    inv_mw = float(res.x[0]) * y_scale
    rg = float(res.x[1])
    eps = float(res.x[2])
    a2 = float(res.x[3]) * y_scale if thermodynamic else None
    mw = 1.0 / inv_mw if finite_positive(inv_mw) else float('nan')
    r_eq, r_pol = ff.ellipsoid_semi_axes_from_rg(rg, eps)
    long_dimension = rg * _ellipsoid_dimension('long_dimension')(eps)
    converged = _shape_fit_converged(res, y_scale)

    # The zone's +/- are its profile ranges, and below the size floor it reports none, no
    # standard error standing in for them (`_size_above_floor` says why), so its design is
    # read for the conditioning alone.
    _cov, cond, well_cond = _zone_core_design(r, q, c, thermodynamic, estimator, cond_limit,
                                              rg)
    ranges = r.ranges
    mw_range = _mw_half_widths(float(res.x[0]), ranges.get('mw'), y_scale)
    a2_range = _scaled_half_widths(ranges.get('a2'), y_scale)
    axial_ratio_range, axial_ratio_absent = _shape_range_and_absent(fit, r)

    # ---- flags + regime indicator ----
    resid = fit.model(res.x) - yn
    ss_res = float(resid @ resid)
    ss_tot = float(np.sum((yn - yn.mean()) ** 2))
    r2 = unc.r_squared_or_nan(ss_res, ss_tot)
    qrg_max = float(np.max(q) * rg) if (math.isfinite(rg) and rg > 0) else float('nan')
    # Conservative validity proxy: past the sphere first-minimum qRg the single-particle fit
    # is ill-conditioned. The orientation average smears the ellipsoid minimum, so flagging
    # at the sphere threshold is conservative (early). Suppresses Mw/A2 reliability past it.
    # The size floor is the same predicate's lower tail -- see FORM_FACTOR_MIN_SIZE_NM.
    above_floor = _size_above_floor(rg, thresholds['form_factor_min_size_nm'])
    form_factor_valid = above_floor and (not math.isfinite(qrg_max)
                                         or qrg_max <= SPHERE_FIRST_MINIMUM_QRG)

    # The degeneracy is put into words by core.shape_statement (read off `degenerate` and
    # each zone's exclusion confidence), never a note. (Only accepted solutions are assembled
    # here -- converged, 1/Mw and Rg positive -- so a zone that is not `converged` has an Mw
    # that overflowed, named below.)
    scaled = ('mw_g_per_mol', 'a2_mol_mL_per_g2')
    notes: list = list(drop_notes)
    if not converged:
        notes += _nonphysical_notes(inv_mw, mw, (('Rg', rg),), scaled + ('rg_nm',))
    if thermodynamic and a2 is not None and not math.isfinite(a2):
        notes.append(Note('a2_not_finite', scaled[1:]))

    # The design's conditioning beside the shape-fit reasons, never instead; between
    # those, the floor outranks the first minimum -- see the sphere/Mie chain for why.
    if not well_cond:
        notes.append(_ff_ill_conditioned_note(cond, cond_limit, scaled))
    if not above_floor:
        notes.append(_sub_molecular_note(
            'Rg', rg, scaled + ('rg_nm', 'axial_ratio', 'long_dimension_nm'),
            thresholds['form_factor_min_size_nm']))
    elif not form_factor_valid:
        notes.append(Note('past_first_minimum', scaled,
                          {'qrg': float(qrg_max), 'limit': float(SPHERE_FIRST_MINIMUM_QRG)}))
    absent = r.zone.absent
    rg_across = report.across.get('rg')
    mw_across = _mw_across(report.across.get('mw'), y_scale)
    a2_across = _scaled_across(report.across.get('a2'), y_scale)
    notes += _range_pm_notes(r, report, (
        ('mw_range', mw, mw_range, absent.get('mw', '')),
        ('rg_range', rg, ranges.get('rg'), absent.get('rg', '')),
        ('axial_ratio_range', eps, axial_ratio_range, axial_ratio_absent),
        ('a2_range', a2, a2_range, absent.get('a2', '')),
        ('long_dimension_range', long_dimension, ranges.get('long_dimension'),
         absent.get('long_dimension', '')),
        ('semi_axis_equatorial_range', r_eq, ranges.get('semi_axis_equatorial'),
         absent.get('semi_axis_equatorial', '')),
        ('semi_axis_polar_range', r_pol, ranges.get('semi_axis_polar'),
         absent.get('semi_axis_polar', ''))),
        (('rg_across_shapes', rg_across, 'rg'), ('mw_across_shapes', mw_across, 'mw'),
         ('a2_across_shapes', a2_across, 'a2')))

    profile = report.profile
    n_zones = len(report.reported)
    return EllipsoidFormFactorResult(
        model=ff.ELLIPSOID, is_apparent=not thermodynamic, converged=converged,
        degenerate=report.degenerate, is_prolate=eps > 1.0,
        mw_g_per_mol=float(mw), rg_nm=float(rg), axial_ratio=float(eps),
        semi_axis_equatorial_nm=float(r_eq), semi_axis_polar_nm=float(r_pol),
        a2_mol_mL_per_g2=a2,
        q_nm_inv=q, kc_over_dR=y, concentrations_g_per_mL=c,
        n_points=int(q.size), n_concentrations=n_conc, n_angles=n_ang,
        qrg_max=qrg_max, r_squared=float(r2), calibrated=calibrated,
        dn_dc_supplied=dn_dc_supplied,
        concentration_supplied=concentration_supplied,
        series_without_concentration=series_without_concentration,
        blank_measured=blank_measured,
        standard_index_known=standard_index_known,
        derived_provenance=derived_provenance,
        blank_provenance=blank_provenance,
        # Rg/eps survive an uncalibrated, dn/dc-absent or concentration-absent run alike
        # (the ordinate scale cancels); Mw needs every scale known, a physical fit,
        # a well-conditioned core design, and a fit within the sphere first-minimum proxy.
        # `blank_measured` joins them, and unlike the scales it also gates the SIZE: an
        # unmeasured blank is ADDITIVE, so it does not cancel in the ordinate normalization
        # the sizes rely on (angle-dependence is an extra, not the reason).
        mw_reliable=compose_reliability(
            blank_measured=blank_measured, calibrated=calibrated,
            dn_dc_supplied=dn_dc_supplied, concentration_supplied=concentration_supplied,
            well_conditioned=well_cond, converged=converged, method=(form_factor_valid,)),
        a2_reliable=compose_reliability(
            blank_measured=blank_measured, calibrated=calibrated,
            dn_dc_supplied=dn_dc_supplied, well_conditioned=well_cond, converged=converged,
            finite=(a2,), method=(thermodynamic, form_factor_valid)),
        # The trust verdict takes the blank like every reliability verdict here (the rule's
        # home is RayleighRatioResult's docstring), the fit's convergence and the size
        # floor; how well the data determine the ratio is its zone, which
        # `axial_ratio_resolved` reads.
        axial_ratio_reliable=compose_reliability(
            blank_measured=blank_measured, converged=converged, method=(above_floor,)),
        axial_ratio_resolved=_zone_resolved(r),
        form_factor_valid=form_factor_valid,
        rg_reliable=compose_reliability(   # see the field's comment
            blank_measured=blank_measured, converged=converged, method=(above_floor,)),
        se_estimator=estimator, well_conditioned=well_cond, cond=cond,
        n_solutions=n_zones, notes=tuple(notes),
        n_medium=float(n_med), wavelength_nm=float(wl_nm),
        form_factor_min_size_nm=float(thresholds['form_factor_min_size_nm']),
        exclusion_confidence=float(r.exclusion),
        sphere_exclusion_confidence=float(report.sphere),
        excluded=not r.in_play, is_best=bool(r.best),
        mw_range=mw_range, rg_range=ranges.get('rg'), axial_ratio_range=axial_ratio_range,
        a2_range=a2_range,
        rg_across_shapes=rg_across, mw_across_shapes=mw_across, a2_across_shapes=a2_across,
        n_zones=n_zones, n_zones_in_play=report.n_in_play,
        noise_model=report.noise_model, replicate_arm_refused=report.refused,
        zone_noise_model=r.noise_model, noise_choice=report.noise_choice,
        zone_drop_confidence=report.zone_drop_confidence,
        profile_axis_values=profile['axis'], profile_tau=profile['tau'],
        profile_rg_nm=profile['rg'], profile_mw_g_per_mol=profile['mw'],
        profile_a2=profile['a2'], profile_tau_equal_relative=profile['tau_equal_relative'],
        profile_tau_level=profile['tau_level'],
        long_dimension_nm=float(long_dimension),
        long_dimension_range=ranges.get('long_dimension'),
        semi_axis_equatorial_range=ranges.get('semi_axis_equatorial'),
        semi_axis_polar_range=ranges.get('semi_axis_polar'),
        axial_ratio_interval=_shape_interval(fit, r),
    )


# --------------------------------------------------------------------------------------
# Core-shell (coated-sphere) form-factor fit. Like the ellipsoid, this returns a LIST of
# zones, here of the core fraction R_core / R_outer: two radii and two FIXED user-supplied
# contrasts, and two radii from ONE angular P(q) are frequently under-determined. The fit is
# the ellipsoid's on the same engine, its parameters (1/Mw, R_outer, f[, A2]), each zone with
# the confidence at which the data exclude it; a no-fit a single `converged=False` sentinel
# (never []). The optics: analysis.form_factor.core_shell_P.

# Deep-form-factor-minimum reliability floor for the FITTED coated P(q) over the angles, the
# same physical criterion (and value) as the homogeneous-Mie MIE_FIT_P_MIN: at an angle where
# P(q) dips below this, the ordinate 1/(Mw P) is a noise-dominated small difference of large
# intensities and the Mw/A2 fit is ill-conditioned there (Rg is still reported -- the shape is
# constrained by the whole curve). A documented default (invariant 4) of
# `core_shell_form_factor_analysis`'s `core_shell_p_min` -- the same shape as MIE_FIT_P_MIN.
CORE_SHELL_FIT_P_MIN = 0.05
# The start grid (`_core_shell_grid`): the outer radius over qR_outer in [0.3, 50] (sub-nm
# to ~1.6 um at 532 nm / water / 150 deg), the core as a fraction of it. The coated P(q)
# oscillates fast, so the grid is dense in the outer radius; a particle larger still sits deep
# past the form-factor minima where the deep-minimum gate flags Mw/A2 anyway. Search
# settings with no published source.
_CORE_SHELL_QROUTER_LO = 0.3
_CORE_SHELL_QROUTER_HI = 50.0
_CORE_SHELL_N_OUTER = 90
_CORE_SHELL_CORE_FRACTIONS = (0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
# The core fraction's lower bound, far below any physical core and never a core of zero,
# where `core_shell_P` returns the point scatterer's P = 1 rather than the homogeneous sphere
# of the shell's index; the upper bound is 1, a shell of zero thickness. A setting with no
# published source.
CORE_SHELL_FRACTION_MIN = 1.0e-6
# The shape profile's nodes (`_shape_profile`): the fraction floor and 0.01, 0.02, ..., 1.00,
# the profile read on a linear axis. A setting with no published source.
_CORE_SHELL_PROFILE_NODES = np.concatenate(([CORE_SHELL_FRACTION_MIN],
                                            np.linspace(0.01, 1.0, 100)))
# The core fractions scanned for the stretch on which the contrast-weighted Rg is defined,
# the domain of a profile that holds Rg (`_held_core_shell_rg`): steps of 0.001 over (0, 1].
# A search setting with no published source.
_CORE_SHELL_FRACTION_SCAN = np.linspace(0.0, 1.0, 1001)[1:]


@dataclass
class CoreShellFormFactorResult:
    """One zone of a coated-sphere (core-shell) P(q) fit (Aden-Kerker / Bohren & Huffman 1983
    Eq. 8.2).

    `core_shell_form_factor_analysis` returns a LIST of these, one per zone of core fractions
    f = R_core / R_outer the data allow, in ascending core fraction, read off the fit's shape
    profile exactly as the ellipsoid's zones of axial ratio are (`EllipsoidFormFactorResult`):
    the zones in play the stretches of the core fraction within the drop level
    `zone_drop_confidence` (the core-shell has no sphere to split them at), each member's values
    its zone's lowest point's, `exclusion_confidence` how strongly the data exclude it against
    the best zone; a separate minimum outside that set is listed out of play (`excluded`) with
    its interval (`core_fraction_interval`) and carries no +/- (every `*_range` None), and
    `degenerate` is True on every member unless exactly one zone is in play and it is closed on
    both sides. The two
    contrasts `m1` (core) and `m2` (shell) are FIXED user inputs, never fitted (invariant 3).
    The reported size `rg_nm` is the **contrast-weighted** radius of gyration (the
    Rayleigh-Gans value of the two weighted regions, `core_shell_contrast_weighted_rg`), which
    is `nan` for a contrast-matched object. The fit is APPARENT at one concentration
    (`is_apparent=True`) and THERMODYNAMIC across concentrations. Rg and the radii come from
    the angular shape and survive an uncalibrated run; Mw / A2 need calibration.

    Uncertainty (invariant 8) is one kind of +/-, the one-standard-error profile range of the
    weighted fit under the noise model `noise_model` names, as on the ellipsoid: Mw's, A2's,
    the outer radius's, the core radius's, the shell thickness's and the contrast-weighted
    Rg's ranges (`*_range`) are profiled with the core fraction bounded to the zone against its
    own lowest point, on a zone in play only, and the core fraction's is the hull of the zone's
    points within one standard error of that point. A zone whose outer radius is below the
    size floor carries no +/- (`_size_above_floor`), as on the ellipsoid, so `mw_se` and
    `a2_se` are None on every zone. Rg, Mw and A2 across every zone in play are
    `rg_across_shapes`, `mw_across_shapes` and `a2_across_shapes`; the shape profile is
    `profile_*`.
    """
    model: str                        # always 'core_shell' (uniform with FormFactorResult)
    is_apparent: bool
    converged: bool
    # The fit is NOT determined: more than one zone in play or the zone in play open on a
    # side. The same on every member.
    degenerate: bool
    rg_undefined: bool                # the contrast-weighted Rg is not physically defined:
                                      # near-zero net contrast (matched) OR an opposite-sign
                                      # core/shell radial moment (Rg^2 <= 0, hollow-like)
    # fitted quantities, at this zone's own minimum
    mw_g_per_mol: float               # apparent at single c; thermodynamic across c
    rg_nm: float                      # contrast-weighted radius of gyration (nan if matched)
    r_core_nm: float                  # fitted core radius, f * R_outer
    r_outer_nm: float                 # fitted outer radius
    shell_thickness_nm: float         # r_outer - r_core (derived)
    a2_mol_mL_per_g2: Optional[float] # thermodynamic only (None when apparent)
    # fit context
    q_nm_inv: np.ndarray
    kc_over_dR: np.ndarray
    concentrations_g_per_mL: np.ndarray
    n_points: int
    n_concentrations: int
    n_angles: int
    qrg_max: float                    # max q*Rg over the fitted points (regime indicator)
    r_squared: float                  # on the unweighted normalized ordinate
    calibrated: bool
    mw_reliable: bool                 # False if uncalibrated / non-physical / ill-conditioned
    a2_reliable: bool = False
    # False for THREE causes, and a reader must distinguish them: the contrast-weighted Rg
    # is undefined (contrast-matched/hollow -- see `rg_undefined`), the fit did not converge,
    # or the fitted OUTER RADIUS is below FORM_FACTOR_MIN_SIZE_NM. Only the first implies a
    # nan Rg, so a display that maps False onto "contrast-matched" alone mislabels a
    # collapsed fit. Rg survives an uncalibrated run, so calibration does NOT gate it.
    rg_reliable: bool = True
    # False when the fitted coated P(q) spans a deep form-factor minimum (min P < the floor) --
    # Mw/A2 ill-conditioned there, Rg still reported -- or when the fitted OUTER RADIUS falls
    # below FORM_FACTOR_MIN_SIZE_NM, the same predicate's lower tail, where P(q) has collapsed
    # to 1. The floor binds r_outer rather than rg_nm here because this result's Rg is a
    # contrast-weighted moment that is undefined by design when the contrasts cancel.
    # Documented physics criteria (invariant 4).
    form_factor_valid: bool = True
    # None on every zone, and `se_estimator` read by no +/-, as on the ellipsoid.
    mw_se: Optional[float] = None
    a2_se: Optional[float] = None
    se_estimator: str = 'hc3'
    # Conditioning of the CORE (1/Mw, R_outer[, A2]) columns of the weighted Jacobian at this
    # zone's point (below the size floor, of the weighted exact Guinier design), the core
    # fraction's column left out, as on the ellipsoid.
    well_conditioned: bool = True
    cond: float = float('nan')
    n_solutions: int = 1              # the number of zones listed, as `n_zones`
    # Every note of the zone, as Notes; its degeneracy is put into words by
    # core.shape_statement (read off `degenerate` and each zone's exclusion confidence),
    # never a note.
    notes: Tuple[Note, ...] = ()
    # `calibrated`'s sibling for the OPTICAL scale (see RayleighRatioResult): False ->
    # no dn/dc was supplied, so K was 1 and Mw/A2 here are on an arbitrary optical
    # scale. The angular sizes are untouched -- K multiplies the whole Kc/dR ordinate
    # and cancels in every coefficient ratio.
    dn_dc_supplied: bool = True
    # The third scale and the series left out (see FormFactorResult's two fields).
    concentration_supplied: bool = True
    series_without_concentration: int = 0
    # Carried forward from the Rayleigh result(s) this fit consumed, so a number
    # cannot be read without its origin whichever exporter writes it. A record; it
    # enters no computation. Empty for an ordinary loaded measurement.
    derived_provenance: str = ''
    # Which solvent blank the contributing points were referenced against, when
    # it is not the sample reference; copied from the Rayleigh result(s) exactly as
    # derived_provenance is, and exported beside it. '' for the common case.
    blank_provenance: str = ''
    # Carried from the Rayleigh result(s) this fit consumed: False -> the blank was not
    # measured at every angle (typed 90 deg value, or no subtraction). ANDed into every
    # reliability verdict on this result, because an additive blank does not cancel the
    # way an unknown SCALE does. See RayleighRatioResult.blank_measured.
    blank_measured: bool = True
    # Carried from the Rayleigh result(s) this fit consumed: False -> k_c was applied with
    # the standard's refractive index blank, so `calibrated` is False for that cause alone
    # (the scale gates name it). See RayleighRatioResult.standard_index_known.
    standard_index_known: bool = True
    # Contrast provenance (fixed user inputs), echoed for display + export like the Mie fields.
    m1: Optional[float] = None        # core relative index n_core/n_medium
    m2: Optional[float] = None        # shell relative index n_shell/n_medium
    n_core: Optional[float] = None
    n_shell: Optional[float] = None
    n_medium: Optional[float] = None
    wavelength_nm: Optional[float] = None
    # The thresholds the verdicts above read, echoed as `qrg_max_valid` is: the deep-minimum
    # floor on the fitted P(q), the size floor and the contrast-match tolerance of the Rg.
    core_shell_p_min: float = CORE_SHELL_FIT_P_MIN
    form_factor_min_size_nm: float = FORM_FACTOR_MIN_SIZE_NM
    core_shell_contrast_match_rel: float = ff._CORE_SHELL_CONTRAST_MATCH_REL
    # This zone's exclusion confidence, as on EllipsoidFormFactorResult (which has the
    # sphere's confidence besides).
    exclusion_confidence: float = float('nan')
    # Out of play, as on EllipsoidFormFactorResult: listed with its value, its interval and
    # its exclusion confidence, carrying no +/-. The best never is.
    excluded: bool = False
    # This zone is the fit's best, the one the across-shape values come from, as on
    # EllipsoidFormFactorResult. False on the no-fit sentinel.
    is_best: bool = False
    # Profile ranges at one standard error, |tau| <= 1, about this zone's minimum, (lower,
    # upper) half-widths in the quantity's units, a None half-width on a side the profile does
    # not close within the search extent; None on a zone out of play (`excluded`), which is not
    # profiled, below the size floor, and where no range forms.
    mw_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    r_core_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    r_outer_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    a2_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    rg_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    # Rg's, Mw's and A2's (value, lower, upper) across every zone in play, as on
    # EllipsoidFormFactorResult; Rg's None where the best zone's Rg is undefined.
    rg_across_shapes: Optional[Tuple[float, Optional[float], Optional[float]]] = None
    mw_across_shapes: Optional[Tuple[float, Optional[float], Optional[float]]] = None
    a2_across_shapes: Optional[Tuple[float, Optional[float], Optional[float]]] = None
    # The zones listed and in play, the noise model, the refusal, the zone's own model, the
    # noise choice and the drop confidence, as on EllipsoidFormFactorResult.
    n_zones: int = 1
    n_zones_in_play: int = 1
    noise_model: str = SHAPE_NOISE_EQUAL_RELATIVE
    replicate_arm_refused: str = ''
    zone_noise_model: str = SHAPE_NOISE_EQUAL_RELATIVE
    noise_choice: str = ''
    zone_drop_confidence: float = ZONE_DROP_CONFIDENCE
    # The shape profile over the core fraction, as on EllipsoidFormFactorResult, its Rg the
    # contrast-weighted one at each node (NaN where undefined).
    profile_axis_values: Tuple[float, ...] = ()
    profile_tau: Tuple[float, ...] = ()
    profile_rg_nm: Tuple[float, ...] = ()
    profile_mw_g_per_mol: Tuple[float, ...] = ()
    profile_a2: Optional[Tuple[float, ...]] = None
    profile_tau_equal_relative: Optional[Tuple[float, ...]] = None
    # The profile t at one standard error above the best fit, as on
    # EllipsoidFormFactorResult.
    profile_tau_level: float = float('nan')
    # The core fraction R_core / R_outer, its range (the hull of the zone's points within one
    # standard error of its lowest) and the shell thickness's profile range, both None out of
    # play as every *_range is.
    core_fraction: float = float('nan')
    core_fraction_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    shell_thickness_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    # The zone's interval of the core fraction, (from, to), an end None where it is open at
    # a search end: in play, its stretch of the drop set, as on the ellipsoid's
    # `axial_ratio_interval`; out of play, its own one-standard-error interval about its
    # point, within the ridges that separate it from its neighbours. Not a +/-: a zone in
    # play's is `core_fraction_range`. None where no level is formed.
    core_fraction_interval: Optional[Tuple[Optional[float], Optional[float]]] = None


#: The no-fit precondition of the core-shell fit: on its sentinel, and its warning's message.
_CORE_SHELL_NO_FIT_NOTE = Note('no_ff_solution', (), {'model': 'core-shell sphere'})


def _core_shell_no_fit(q, y, c, n_conc, n_ang, thermodynamic, calibrated, estimator,
                       m1, m2, n_core, n_shell, n_med, wl_nm, *, dn_dc_supplied, blank_measured=True, derived_provenance='',
        blank_provenance='', notes=(), standard_index_known=True, thresholds=None,
        concentration_supplied=True, series_without_concentration=0):
    """The single converged=False sentinel returned when no coated sphere fits (never []).
    `notes` is the drop and scale notes of the input; the no-fit note joins them."""
    return CoreShellFormFactorResult(
        model=ff.CORE_SHELL, is_apparent=not thermodynamic, converged=False,
        degenerate=False, rg_undefined=False,
        mw_g_per_mol=float('nan'), rg_nm=float('nan'), r_core_nm=float('nan'),
        r_outer_nm=float('nan'), shell_thickness_nm=float('nan'), a2_mol_mL_per_g2=None,
        q_nm_inv=q, kc_over_dR=y, concentrations_g_per_mL=c,
        n_points=int(q.size), n_concentrations=n_conc, n_angles=n_ang,
        qrg_max=float('nan'), r_squared=float('nan'), calibrated=calibrated,
        dn_dc_supplied=dn_dc_supplied,
        concentration_supplied=concentration_supplied,
        series_without_concentration=series_without_concentration,
        blank_measured=blank_measured,
        derived_provenance=derived_provenance,
        blank_provenance=blank_provenance,
        # form_factor_valid stays True: nothing was fitted, so there is no size for the
        # FORM_FACTOR_MIN_SIZE_NM floor to judge, and every *_reliable flag is already False.
        mw_reliable=False, a2_reliable=False, rg_reliable=False, form_factor_valid=True,
        standard_index_known=standard_index_known,
        se_estimator=estimator, well_conditioned=False,
        n_solutions=0, n_zones=0, n_zones_in_play=0,
        notes=tuple(notes) + (_CORE_SHELL_NO_FIT_NOTE,),
        m1=m1, m2=m2, n_core=n_core, n_shell=n_shell, n_medium=n_med, wavelength_nm=wl_nm,
        **(thresholds or {}))


def _core_shell_grid(P_of, q, *, P_of_batch=None) -> Optional[_ShapeGrid]:
    """The core-shell fit's start grid over (R_outer, f) (`_ShapeGrid`): the outer radius
    geometric over qR_outer `_CORE_SHELL_QROUTER_LO` to `_CORE_SHELL_QROUTER_HI` in
    `_CORE_SHELL_N_OUTER` nodes, the core fractions `_CORE_SHELL_CORE_FRACTIONS`, with 1/P at
    each (`_floored_inverse`; a non-finite P leaves its node to be skipped), `P_of(r_core,
    r_outer)` the coated form factor. None without a positive finite q. The grid is the
    separable problem's, as the ellipsoid's (`_ellipsoid_grid`). The optional `P_of_batch`
    evaluates the whole grid in one lockstep coated-sphere sweep, its nodes in the same
    order (outer over the radius, inner over the fractions, identical float products), so it
    returns the same table to the kernels' agreement."""
    q = np.asarray(q, dtype=float)
    q_max = float(np.max(q)) if q.size else 0.0
    if not (math.isfinite(q_max) and q_max > 0):
        return None
    r_outer_grid = np.geomspace(_CORE_SHELL_QROUTER_LO / q_max,
                                _CORE_SHELL_QROUTER_HI / q_max, _CORE_SHELL_N_OUTER)
    fractions = np.asarray(_CORE_SHELL_CORE_FRACTIONS, dtype=float)
    P_rows = None
    if P_of_batch is not None:
        rc_nodes = np.array([frac * r_outer for r_outer in r_outer_grid
                             for frac in _CORE_SHELL_CORE_FRACTIONS])
        ro_nodes = np.repeat(r_outer_grid, len(_CORE_SHELL_CORE_FRACTIONS))
        P_rows = np.asarray(P_of_batch(rc_nodes, ro_nodes), dtype=float)
    inv_p = np.empty((r_outer_grid.size, fractions.size, q.size))
    node = 0
    for i, r_outer in enumerate(r_outer_grid):
        for k, frac in enumerate(_CORE_SHELL_CORE_FRACTIONS):
            P = (P_rows[node] if P_rows is not None
                 else np.asarray(P_of(frac * r_outer, r_outer), dtype=float))
            inv_p[i, k] = _floored_inverse(P)
            node += 1
    return _ShapeGrid(r_outer_grid, fractions, inv_p)


def _held_core_shell_rg(lb: np.ndarray, ub: np.ndarray, g, f_hat: float) -> Optional[_Held]:
    """Hold the contrast-weighted Rg at v, by a one-dimensional reparameterization in place of
    an equality-constrained minimization. Rg is homogeneous of degree one in the two radii
    (`analysis.form_factor.core_shell_contrast_weighted_rg`: scaling both scales its numerator
    by the fifth power and its denominator by the third, and leaves the contrast-match test
    unchanged), so Rg = R_outer g(f) with g(f) the Rg of a unit outer radius. Holding Rg at v
    leaves f free with R_outer = v / g(f) (`_held_size`), so the constraint holds exactly at
    every point; f runs over the stretch of `_CORE_SHELL_FRACTION_SCAN` holding the zone's own
    f on which g is defined, within the bounds' core fraction. None where the Rg is undefined
    at f_hat."""
    if not math.isfinite(g(f_hat)):
        return None
    defined = [math.isfinite(g(f)) for f in _CORE_SHELL_FRACTION_SCAN]
    usable = [k for k, ok in enumerate(defined) if ok]
    if not usable:
        return None
    k0 = min(usable, key=lambda k: abs(_CORE_SHELL_FRACTION_SCAN[k] - f_hat))
    lo = hi = k0
    while lo > 0 and defined[lo - 1]:
        lo -= 1
    while hi < len(defined) - 1 and defined[hi + 1]:
        hi += 1
    f_lo = min(float(_CORE_SHELL_FRACTION_SCAN[lo]), f_hat)
    f_hi = max(float(_CORE_SHELL_FRACTION_SCAN[hi]), f_hat)
    return _held_size(lb, ub, lambda v, f: v / g(f), shape_lo=f_lo, shape_hi=f_hi)


def _held_radius(lb: np.ndarray, ub: np.ndarray, core: bool) -> _Held:
    """Hold one of the core-shell's two radial lengths at v, the core radius (`core`) or the
    shell thickness, by a linear reparameterization: the other stays free as phi's second
    coordinate u, with R_outer = v + u and f the core's share of it, v / R_outer or
    u / R_outer; u is bounded so f stays within the bounds' core fraction (u is monotone in f).
    Linear in u, so no step sends the outer radius to infinity the way R_outer = v / f would
    as f falls, or v / (1 - f) as the shell thins."""
    rest = np.array([0, 2] + list(range(3, lb.size)))
    f_lo, f_hi = float(lb[2]), float(ub[2])

    def ratio(f):
        # u / v at core fraction f: (1 - f) / f for a held core, f / (1 - f) for a held shell.
        num, den = (1.0 - f, f) if core else (f, 1.0 - f)
        return num / den if (math.isfinite(den) and den > 0) else math.inf

    def embed(v, phi):
        u = float(phi[1])
        r_outer = v + u
        theta = np.empty(lb.size)
        theta[0], theta[1] = phi[0], r_outer
        theta[2] = (((v if core else u) / r_outer)
                    if (math.isfinite(r_outer) and r_outer > 0) else 1.0)
        theta[3:] = phi[2:]
        return theta

    def reduce(theta):
        theta = np.asarray(theta, dtype=float)
        share = (1.0 - theta[2]) if core else theta[2]
        return np.concatenate([[theta[0], theta[1] * share], theta[3:]])

    def boxes(v):
        # An infinite ratio (a shell of zero thickness allowed) leaves u unbounded at any v,
        # a held shell of zero among them; a box with no room is outside the domain.
        lb_rest, ub_rest = lb[rest].copy(), ub[rest].copy()
        ends = sorted(math.inf if math.isinf(ratio(f)) else v * ratio(f) for f in (f_lo, f_hi))
        lb_rest[1], ub_rest[1] = ends
        return [(lb_rest, ub_rest)]

    return _Held(embed, reduce, boxes)


def _core_shell_quantities(lb: np.ndarray, ub: np.ndarray, grid: _ShapeGrid, at: '_ProfileAt',
                           thermodynamic: bool, rg_of_radii) -> Dict[str, _ShapeQuantity]:
    """The core-shell zone's reported quantities, in its normalized parameters
    (1/Mw, R_outer, f[, A2]) with the core fraction bounded as `lb` and `ub` bound it: 1/Mw,
    the outer radius and (thermodynamic) A2 held directly, the contrast-weighted Rg
    R_outer g(f) by a one-dimensional reparameterization in the core fraction
    (`_held_core_shell_rg`), and the core radius and the shell thickness each by a linear one in
    the other (`_held_radius`). Every profile point starts also from its scan at v, as on the
    ellipsoid (`_ellipsoid_quantities`): over the core fraction for a held size
    (`_shape_scan`), the outer radius at each node the parameterization's own (v / g(f) for
    Rg, v / f for the core radius, v / (1 - f) for the shell thickness), over the weighted
    grid's nodes for a held 1/Mw or A2 (`_linear_scan`). A profile point of the outer radius,
    the grid's own size axis, starts also from the weighted grid (`_size_seeds`). The extents
    are the fit's own bounds -- 1/Mw >= 0, A2 unbounded -- and for each size 0 up to its value
    at the grid's largest outer radius over the zone (for Rg the grid's largest outer radius
    itself)."""
    n_par = lb.size
    f_lo, f_hi = float(lb[2]), float(ub[2])
    r_max = float(grid.size[-1])

    def unit(k):
        vec = np.zeros(n_par)
        vec[k] = 1.0
        return vec

    def direct(k, extent, seeds, scan):
        held = _held_parameter(lb, ub, k)
        return _ShapeQuantity(lambda theta: held, lambda theta: float(theta[k]),
                              lambda theta: unit(k), extent, seeds, scan)

    def g(f):
        return rg_of_radii(f, 1.0)

    def outer_for(share):
        # The outer radius that puts a length R_outer share(f) at v; none where the share is
        # not a positive finite number (a shell of zero thickness, a matched contrast's Rg).
        def size_for(v, f):
            d = share(f)
            return v / d if (math.isfinite(d) and d > 0) else math.inf
        return size_for

    def scan(share):
        return _shape_scan(at, f_lo, f_hi, outer_for(share))

    def gradient(dvalue_dr, dvalue_df):
        def of(theta):
            grad = np.zeros(n_par)
            grad[1] = dvalue_dr(float(theta[1]), float(theta[2]))
            grad[2] = dvalue_df(float(theta[1]), float(theta[2]))
            return grad
        return of

    core_held = _held_radius(lb, ub, core=True)
    shell_held = _held_radius(lb, ub, core=False)
    out = {
        'mw': direct(0, (0.0, math.inf), None, _linear_scan(at, grid, f_lo, f_hi, 0)),
        'r_outer': direct(1, (0.0, r_max), _size_seeds(grid, f_lo, f_hi, lambda v, f: v),
                          scan(lambda f: 1.0)),
        'r_core': _ShapeQuantity(
            lambda theta: core_held, lambda theta: float(theta[1] * theta[2]),
            gradient(lambda r, f: f, lambda r, f: r), (0.0, r_max * f_hi), None,
            scan(lambda f: f)),
        'shell_thickness': _ShapeQuantity(
            lambda theta: shell_held, lambda theta: float(theta[1] * (1.0 - theta[2])),
            gradient(lambda r, f: 1.0 - f, lambda r, f: -r), (0.0, r_max * (1.0 - f_lo)),
            None, scan(lambda f: 1.0 - f)),
        'rg': _ShapeQuantity(
            lambda theta: _held_core_shell_rg(lb, ub, g, float(theta[2])),
            lambda theta: float(rg_of_radii(theta[1] * theta[2], theta[1])),
            gradient(lambda r, f: g(f), lambda r, f: r * _derivative(g, f)), (0.0, r_max),
            None, scan(g)),
    }
    if thermodynamic:
        out['a2'] = direct(3, (-math.inf, math.inf), None, _linear_scan(at, grid, f_lo, f_hi, 3))
    return out


def core_shell_form_factor_analysis(
    rayleigh_results,
    m1: float,
    m2: float,
    estimator: str = 'hc3',
    cond_limit: float = unc.COND_LIMIT,
    *,
    core_shell_p_min: float = CORE_SHELL_FIT_P_MIN,
    form_factor_min_size_nm: float = FORM_FACTOR_MIN_SIZE_NM,
    core_shell_contrast_match_rel: float = ff._CORE_SHELL_CONTRAST_MATCH_REL,
    zone_drop_confidence: float = ZONE_DROP_CONFIDENCE,
    noise_choice: str = SHAPE_NOISE_COMBINED,
    _known_weights=None,
) -> List[CoreShellFormFactorResult]:
    """Fit the coated-sphere (core-shell) form factor P(q) to Kc/dR across angles (and c).

    Returns a LIST of CoreShellFormFactorResult -- one per zone of core fractions
    f = R_core / R_outer the data allow (two radii from one angular curve are often
    under-determined), in ASCENDING core fraction, each with the confidence at which the data
    exclude it; `degenerate` is set on every member unless the fit is determined. A no-fit
    yields a single `converged=False` sentinel, never an empty list. The fit is the
    ellipsoid's (`ellipsoid_form_factor_analysis`) on the same engine: its weighted sum of
    squares, noise model and weighting cycles, its shape profile over the core fraction, its
    candidates, zones and ranges, and the two fits of a replicated set combined; the core
    shell has no sphere test.

    The ordinate is Kc/dR = 1/(Mw P(q; R_core, R_outer)) + 2 A2 c, with P the coated form factor
    (analysis/form_factor.core_shell_P; Bohren & Huffman 1983 Eq. 8.2). The relative refractive
    indices `m1` (core) and `m2` (shell), formed from the hand-entered core/shell refractive
    indices and the solvent index, are FIXED inputs -- never fitted (invariant 3). The fit's
    parameters are (1/Mw, R_outer, f[, A2]), R_outer >= 0 and f between
    `CORE_SHELL_FRACTION_MIN` and 1.

    Inputs not prescribed by the source: those of the ellipsoid fit, with the core fraction's
    floor `CORE_SHELL_FRACTION_MIN` and the profile's nodes `_CORE_SHELL_PROFILE_NODES` in
    place of the axial ratio's, the sizes' search extents (`_core_shell_quantities`) and the
    scanned core fractions of an Rg profile.

    Parameters
    ----------
    rayleigh_results : RayleighRatioResult or sequence of them
        One per concentration (a c = 0 solvent reference is ignored); replicates as for the
        ellipsoid fit.
    m1, m2 : float
        Core and shell relative refractive indices (n_core/n_medium, n_shell/n_medium),
        positive and finite. Fixed user inputs.
    estimator : str
        'hc3' (default) or 'ols' (invariant 8 clause A), echoed as `se_estimator`. No +/- of
        this fit reads it: its +/- are profile ranges, which no covariance estimator
        touches, and a zone below the size floor reports none.
    cond_limit : float
        Numerical-health ceiling on the fit Jacobian's condition number.
    core_shell_p_min, form_factor_min_size_nm, core_shell_contrast_match_rel : float
        The deep-minimum floor on the fitted P(q), the size floor on the outer radius and
        the net-contrast tolerance below which the contrast-weighted Rg is undefined;
        defaults ``CORE_SHELL_FIT_P_MIN``, ``FORM_FACTOR_MIN_SIZE_NM`` and
        ``form_factor._CORE_SHELL_CONTRAST_MATCH_REL``, echoed on every result.
    zone_drop_confidence : float
        The exclusion confidence above which a rival zone leaves play (default
        ``ZONE_DROP_CONFIDENCE``), echoed on every result.
    noise_choice : str
        What a fit with usable replicates reports, as the ellipsoid fit's (default
        'combined'), recorded on every result where it applied.
    _known_weights : array, optional
        One weight per fitted point, held fixed, for tests (as the ellipsoid fit's).

    Raises
    ------
    ValueError
        For a non-positive/non-finite m1 or m2, or fewer than three distinct angles (two radii
        plus 1/Mw need angular curvature -- at least three angular points to constrain them),
        and for a `noise_choice` outside ``SHAPE_NOISE_CHOICES``.
    """
    _check_noise_choice(noise_choice)
    for name, mm in (("m1", m1), ("m2", m2)):
        if not (mm is not None and math.isfinite(mm) and mm > 0):
            raise ValueError(
                f"the core-shell fit needs a positive finite {name} "
                f"(= n_{'core' if name == 'm1' else 'shell'}/n_medium, from the hand-entered "
                f"refractive index); got {mm!r}."
            )
    if isinstance(rayleigh_results, RayleighRatioResult):
        rayleigh_results = [rayleigh_results]

    q2, c, y, q, n_conc, n_ang, thermodynamic, drop_notes, design = _form_factor_inputs(
        rayleigh_results)
    kept = design.kept
    # Two radii + 1/Mw is a three-parameter shape fit; it needs angular CURVATURE, so at least
    # three distinct angles (two only fix a slope -> one size). Stricter than the >= 2 the
    # Rg-only sphere/coil fit accepts, matching the ellipsoid's three-angle floor.
    if n_ang < 3:
        raise ValueError(
            "Core-shell form-factor P(q) fit needs at least three angles to resolve the two "
            f"radii; got {n_ang}."
        )
    all_calibrated, all_dn_dc_supplied, all_blank_measured = _aggregate_scale_flags(kept)
    all_c_supplied = all(bool(getattr(r, 'concentration_supplied', True)) for r in kept)
    wl_nm, n_med = _echoed_optics(design.considered)
    n_core = m1 * n_med
    n_shell = m2 * n_med

    # Normalize the ordinate so the radii are scale-invariant and the fit is stable at any
    # scale; the factor multiplies only 1/Mw and A2 (as in form_factor_analysis).
    y_scale = _ordinate_scale(y)
    yn = y / y_scale

    q_levels, q_back = _q_levels(q)
    at_levels = _remember_kernel(lambda r_core, r_outer: ff.core_shell_P(
        q_levels, r_core, r_outer, m1, m2, wavelength_nm=wl_nm, n_medium=n_med))

    def _radii_P(r_core, r_outer):
        return at_levels(r_core, r_outer)[q_back]

    # The batched start grid's rows are not stored in the kernel memory, which holds only what
    # the two-float kernel returned: `core_shell_P_batch` promises `core_shell_P`'s values to
    # about machine precision, not its bits (its docstring).
    def _P_batch(rc_arr, ro_arr):
        return ff.core_shell_P_batch(q_levels, rc_arr, ro_arr, m1, m2,
                                     wavelength_nm=wl_nm, n_medium=n_med)[:, q_back]

    def _P(r_outer, f):
        return _radii_P(f * r_outer, r_outer)

    def rg_of_radii(r_core, r_outer):
        return ff.core_shell_contrast_weighted_rg(
            r_core, r_outer, m1, m2, contrast_match_rel=core_shell_contrast_match_rel)

    # The core fraction's floor is far below any physical core and never zero, where the
    # guard in core_shell_P returns the flat point limit P = 1 (to keep the coated solver's
    # x > 0), a discontinuity from the homogeneous-outer-sphere curve at R_core -> 0+.
    if thermodynamic:
        lb = [0.0, 0.0, CORE_SHELL_FRACTION_MIN, -np.inf]
        ub = [np.inf, np.inf, 1.0, np.inf]
    else:
        lb = [0.0, 0.0, CORE_SHELL_FRACTION_MIN]
        ub = [np.inf, np.inf, 1.0]

    scaled = ('mw_g_per_mol', 'a2_mol_mL_per_g2')
    # The blank is about every size the angular shape gives -- the radii and the shell
    # they bound beside the Rg -- and about the core fraction, as it is about the
    # ellipsoid's axial ratio.
    input_notes = tuple(drop_notes) + scale_notes(
        kept, mw=scaled[:1], a2=scaled[1:],
        scale_free=('rg_nm', 'r_core_nm', 'r_outer_nm', 'shell_thickness_nm',
                    'core_fraction'))
    all_index_known = all(bool(getattr(r, 'standard_index_known', True)) for r in kept)
    thresholds = dict(core_shell_p_min=float(core_shell_p_min),
                      form_factor_min_size_nm=float(form_factor_min_size_nm),
                      core_shell_contrast_match_rel=float(core_shell_contrast_match_rel))
    concentration = dict(concentration_supplied=all_c_supplied,
                         series_without_concentration=design.n_without)
    provenance = dict(derived_provenance=_shared_derived_provenance(design.considered),
                      blank_provenance=_shared_blank_provenance(design.considered))

    grid = _core_shell_grid(_radii_P, q, P_of_batch=_P_batch)
    report = None
    if grid is not None:
        fit = _ShapeFit(
            P=_P, c=c, yn=yn, thermodynamic=thermodynamic, lb=np.asarray(lb, dtype=float),
            ub=np.asarray(ub, dtype=float), grid=grid, nodes=_CORE_SHELL_PROFILE_NODES,
            log_axis=False, size_floor=float(form_factor_min_size_nm),
            q_max=float(np.max(q)), y_scale=y_scale,
            rg_of=lambda theta: float(rg_of_radii(theta[1] * theta[2], theta[1])),
            quantities=lambda lb_z, ub_z, g, at: _core_shell_quantities(
                lb_z, ub_z, g, at, thermodynamic, rg_of_radii),
            sphere=False)
        report = _run_shape_fit(fit, design, y, _known_weights, zone_drop_confidence,
                                noise_choice)
    if report is None:
        _warn_note(_CORE_SHELL_NO_FIT_NOTE, stacklevel=2)
        return [_core_shell_no_fit(q, y, c, n_conc, n_ang, thermodynamic, all_calibrated,
                                   estimator, m1, m2, n_core, n_shell, n_med, wl_nm,
                                   dn_dc_supplied=all_dn_dc_supplied,
                                   blank_measured=all_blank_measured, notes=input_notes,
                                   standard_index_known=all_index_known,
                                   thresholds=thresholds, **provenance, **concentration)]
    context = dict(q=q, y=y, c=c, yn=yn, y_scale=y_scale, thermodynamic=thermodynamic,
                   n_conc=n_conc, n_ang=n_ang, calibrated=all_calibrated,
                   estimator=estimator, cond_limit=cond_limit, rg_of_radii=rg_of_radii,
                   m1=m1, m2=m2, n_core=n_core, n_shell=n_shell, n_med=n_med, wl_nm=wl_nm,
                   dn_dc_supplied=all_dn_dc_supplied, blank_measured=all_blank_measured,
                   drop_notes=input_notes, standard_index_known=all_index_known,
                   thresholds=thresholds, **provenance, **concentration)
    return [_build_core_shell_result(r, report, fit, **context) for r in report.reported]


def _build_core_shell_result(r: _Reported, report: _ShapeReport, fit: _ShapeFit, *, q, y, c,
                             yn, y_scale, thermodynamic, n_conc, n_ang, calibrated, estimator,
                             cond_limit, rg_of_radii, m1, m2, n_core, n_shell, n_med, wl_nm,
                             dn_dc_supplied, blank_measured=True, derived_provenance='',
                             blank_provenance='', drop_notes=(), standard_index_known=True,
                             thresholds=None, concentration_supplied=True,
                             series_without_concentration=0):
    """Assemble one CoreShellFormFactorResult from a reported zone `r` (`_Reported`) of the
    fit's report (`_ShapeReport`), as `_build_ellipsoid_result` does. `thresholds` holds the
    deep-minimum, size-floor and contrast-match thresholds the verdicts read (the defaults
    where None), echoed on the result."""
    thresholds = {'core_shell_p_min': CORE_SHELL_FIT_P_MIN,
                  'form_factor_min_size_nm': FORM_FACTOR_MIN_SIZE_NM,
                  'core_shell_contrast_match_rel': ff._CORE_SHELL_CONTRAST_MATCH_REL,
                  **(thresholds or {})}
    res = r.zone.res
    inv_mw = float(res.x[0]) * y_scale
    r_outer = float(res.x[1])
    f = float(res.x[2])
    r_core = f * r_outer
    t = r_outer * (1.0 - f)
    a2 = float(res.x[3]) * y_scale if thermodynamic else None
    mw = 1.0 / inv_mw if finite_positive(inv_mw) else float('nan')
    rg = rg_of_radii(r_core, r_outer)
    # rg is nan for EITHER a near-zero net contrast (contrast-matched) OR an opposite-sign
    # core/shell radial moment (Rg^2 <= 0, a hollow-like profile with a large net contrast) --
    # in both the scattering Rg is not physically defined, so the wording below stays true of
    # both (a "contrast-matched" label would mislabel the second case).
    rg_undefined = not math.isfinite(rg)
    converged = _shape_fit_converged(res, y_scale)

    # As on the ellipsoid: the zone's +/- are its profile ranges, none below the size floor
    # (`_size_above_floor`), so its design is read for the conditioning alone.
    _cov, cond, well_cond = _zone_core_design(r, q, c, thermodynamic, estimator, cond_limit,
                                              rg)
    ranges = r.ranges

    # ---- flags + regime indicator ----
    resid = fit.model(res.x) - yn
    ss_res = float(resid @ resid)
    ss_tot = float(np.sum((yn - yn.mean()) ** 2))
    r2 = unc.r_squared_or_nan(ss_res, ss_tot)
    qrg_max = float(np.max(q) * rg) if (math.isfinite(rg) and rg > 0) else float('nan')
    # Deep-minimum reliability: flag when the fitted coated P(q) dips below the floor within the
    # angular range (same criterion as the Mie sphere). Rg still reported.
    min_p = float(np.min(fit.P(r_outer, f))) if converged else float('nan')
    # The size floor binds the OUTER RADIUS here, not Rg: this result's Rg is a contrast-weighted
    # moment that is undefined by design when the contrasts cancel (rg_undefined), so it is not a
    # size to judge. r_outer is the particle's outer radius and is finite on any converged fit.
    above_floor = _size_above_floor(r_outer, thresholds['form_factor_min_size_nm'])
    form_factor_valid = above_floor and not (math.isfinite(min_p)
                                             and min_p < thresholds['core_shell_p_min'])

    # The undefined Rg fails the size's verdict alone; the degeneracy is put into words by
    # core.shape_statement (read off `degenerate` and each zone's exclusion confidence),
    # never a note.
    scaled = ('mw_g_per_mol', 'a2_mol_mL_per_g2')
    notes: list = list(drop_notes)
    if rg_undefined:
        notes.append(Note('rg_undefined', ('rg_nm',)))
    # Only accepted solutions are assembled, so one that is not `converged` reached a
    # non-physical parameter. The core radius f R_outer is a positive finite number exactly
    # when the outer radius is (f is at least the fraction floor and at most 1).
    if not converged:
        notes += _nonphysical_notes(inv_mw, mw, (('R_core', r_core),), scaled + ('rg_nm',))
    if thermodynamic and a2 is not None and not math.isfinite(a2):
        notes.append(Note('a2_not_finite', scaled[1:]))

    # The design's conditioning beside the shape-fit reasons, never instead; between
    # those, the floor outranks the deep minimum -- see the sphere/Mie chain for why.
    if not well_cond:
        notes.append(_ff_ill_conditioned_note(cond, cond_limit, scaled))
    if not above_floor:
        notes.append(_sub_molecular_note('outer radius', r_outer,
                                         scaled + ('rg_nm', 'r_core_nm', 'r_outer_nm',
                                                   'shell_thickness_nm', 'core_fraction'),
                                         thresholds['form_factor_min_size_nm']))
    elif not form_factor_valid:
        notes.append(Note('deep_minimum', scaled,
                          {'limit': float(thresholds['core_shell_p_min'])}))
    mw_range = _mw_half_widths(float(res.x[0]), ranges.get('mw'), y_scale)
    a2_range = _scaled_half_widths(ranges.get('a2'), y_scale)
    core_fraction_range, core_fraction_absent = _shape_range_and_absent(fit, r)
    absent = r.zone.absent
    rg_across = report.across.get('rg')
    mw_across = _mw_across(report.across.get('mw'), y_scale)
    a2_across = _scaled_across(report.across.get('a2'), y_scale)
    notes += _range_pm_notes(r, report, (
        ('mw_range', mw, mw_range, absent.get('mw', '')),
        ('r_core_range', r_core, ranges.get('r_core'), absent.get('r_core', '')),
        ('r_outer_range', r_outer, ranges.get('r_outer'), absent.get('r_outer', '')),
        ('a2_range', a2, a2_range, absent.get('a2', '')),
        ('rg_range', rg, ranges.get('rg'), absent.get('rg', '')),
        ('core_fraction_range', f, core_fraction_range, core_fraction_absent),
        ('shell_thickness_range', t, ranges.get('shell_thickness'),
         absent.get('shell_thickness', ''))),
        (('rg_across_shapes', rg_across, 'rg'), ('mw_across_shapes', mw_across, 'mw'),
         ('a2_across_shapes', a2_across, 'a2')))

    profile = report.profile
    n_zones = len(report.reported)
    return CoreShellFormFactorResult(
        model=ff.CORE_SHELL, is_apparent=not thermodynamic, converged=converged,
        degenerate=report.degenerate, rg_undefined=rg_undefined,
        mw_g_per_mol=float(mw), rg_nm=float(rg), r_core_nm=float(r_core),
        r_outer_nm=float(r_outer), shell_thickness_nm=float(t), a2_mol_mL_per_g2=a2,
        q_nm_inv=q, kc_over_dR=y, concentrations_g_per_mL=c,
        n_points=int(q.size), n_concentrations=n_conc, n_angles=n_ang,
        qrg_max=qrg_max, r_squared=float(r2), calibrated=calibrated,
        dn_dc_supplied=dn_dc_supplied,
        concentration_supplied=concentration_supplied,
        series_without_concentration=series_without_concentration,
        blank_measured=blank_measured,
        standard_index_known=standard_index_known,
        derived_provenance=derived_provenance,
        blank_provenance=blank_provenance,
        # Radii/Rg survive an uncalibrated, dn/dc-absent or concentration-absent run alike
        # (the ordinate scale cancels); Mw needs every scale known, a physical fit, a
        # well-conditioned design, and a fit within a deep form-factor minimum.
        # `blank_measured` joins them, and unlike the scales it also gates the SIZE:
        # an unmeasured blank is ADDITIVE, so it does not cancel in the ordinate
        # normalization the sizes rely on (angle-dependence is an extra, not the reason).
        mw_reliable=compose_reliability(
            blank_measured=blank_measured, calibrated=calibrated,
            dn_dc_supplied=dn_dc_supplied, concentration_supplied=concentration_supplied,
            well_conditioned=well_cond, converged=converged, method=(form_factor_valid,)),
        a2_reliable=compose_reliability(
            blank_measured=blank_measured, calibrated=calibrated,
            dn_dc_supplied=dn_dc_supplied, well_conditioned=well_cond, converged=converged,
            finite=(a2,), method=(thermodynamic, form_factor_valid)),
        # `above_floor` is on r_outer here (rg is a contrast-weighted moment, undefined by
        # design when the contrasts cancel), so a collapsed coated sphere withholds its Rg too.
        rg_reliable=compose_reliability(
            blank_measured=blank_measured, converged=converged, finite=(rg,),
            method=(above_floor,)),
        form_factor_valid=form_factor_valid,
        se_estimator=estimator, well_conditioned=well_cond, cond=cond,
        n_solutions=n_zones, notes=tuple(notes),
        m1=float(m1), m2=float(m2), n_core=float(n_core), n_shell=float(n_shell),
        n_medium=float(n_med), wavelength_nm=float(wl_nm),
        core_shell_p_min=float(thresholds['core_shell_p_min']),
        form_factor_min_size_nm=float(thresholds['form_factor_min_size_nm']),
        core_shell_contrast_match_rel=float(thresholds['core_shell_contrast_match_rel']),
        exclusion_confidence=float(r.exclusion),
        excluded=not r.in_play, is_best=bool(r.best),
        mw_range=mw_range,
        r_core_range=ranges.get('r_core'), r_outer_range=ranges.get('r_outer'),
        a2_range=a2_range, rg_range=ranges.get('rg'),
        rg_across_shapes=rg_across, mw_across_shapes=mw_across, a2_across_shapes=a2_across,
        n_zones=n_zones, n_zones_in_play=report.n_in_play,
        noise_model=report.noise_model, replicate_arm_refused=report.refused,
        zone_noise_model=r.noise_model, noise_choice=report.noise_choice,
        zone_drop_confidence=report.zone_drop_confidence,
        profile_axis_values=profile['axis'], profile_tau=profile['tau'],
        profile_rg_nm=profile['rg'], profile_mw_g_per_mol=profile['mw'],
        profile_a2=profile['a2'], profile_tau_equal_relative=profile['tau_equal_relative'],
        profile_tau_level=profile['tau_level'],
        core_fraction=float(f), core_fraction_range=core_fraction_range,
        shell_thickness_range=ranges.get('shell_thickness'),
        core_fraction_interval=_shape_interval(fit, r),
    )


def calibration_free_a2(
    sample_results,
    angle_deg: float,
    reference_index: int = 0,
    mw_g_per_mol: Optional[float] = None,
    estimator: str = 'hc3',
    cond_limit: float = unc.COND_LIMIT,
) -> CalibrationFreeA2Result:
    """A2 from intensity ratios at a fixed angle, without absolute calibration.

    A rearrangement of the Zimm equation's general form, Kc/dR = 1/(Mw P(q)) + 2 A2 c
    (Chu 1991, Eq. 2.1.8, printed p. 18). At a fixed angle it makes the excess intensity
    I_excess proportional to c Mw P /(1 + 2 A2 Mw P c), so forming

        Y(c) = [I_excess(c_ref)/c_ref] / [I_excess(c)/c] = (1 + 2 A2 Mw P c) / (1 + 2 A2 Mw P c_ref)

    gives a line in c whose slope/intercept = 2 A2 Mw P(q): the product 2 A2 Mw in the
    q -> 0 limit, apparent at a finite angle. The optical constant and the Rayleigh-ratio
    calibration cancel in the ratio, and so does c_ref: the reference only scales every
    Y(c) by one constant, so any concentration serves as it. This is useful when absolute
    calibration is uncertain, e.g. low-dn/dc systems.

    Inputs not prescribed by the source: the angle (the caller's; the source's product is
    its q -> 0 limit), the reference concentration (any; it cancels), the two-concentration
    minimum (the line's mathematical minimum), the drop of a point the mask hid (silent, the
    user's own choice) and of a non-positive excess (stated on ``notes``), the conditioning
    ceiling ``cond_limit`` (default ``COND_LIMIT``, a numerical-health bound) and the
    weighting (equal weights on every retained point).

    Where the ± comes from: where every fitted point, the reference's included, is a mean of
    two runs or more with a standard error (the series' replicate record), from those
    standard errors carried through the unweighted line; since every Y divides by the
    reference's excess, they enter as the points' independent excesses, each Y moving by
    -Y r at its own point and by +Y r_ref at the reference's, r the relative standard error
    of an excess (Draper & Smith 1998, § 9.2, p. 224, with V formed from those effects; JCGM
    100:2008, § 5.1.2, Eq. 10, on the excesses; their use with a measured standard error at
    each point is this program's derivation), its basis 'repeats' with the counts
    (`n_replicates`, `n_replicates_max`); otherwise from the scatter of the points about the
    line ('fit'). The A2 ± is the product's over 2 Mw, Mw taken as exact, on either basis.

    Parameters
    ----------
    sample_results : sequence
        Objects exposing ``concentration_g_per_mL``, ``angles_deg`` and
        ``excess_rayleigh_cm_inv`` (e.g. RayleighRatioResult). The excess Rayleigh
        ratio at the chosen angle is the excess-intensity proxy; the calibration
        constants cancel in Y, so their absolute scale is irrelevant. A series with no
        concentration entered is left out, recorded by `series_without_concentration`.
    angle_deg : float
        Angle at which to form the ratios (ideally the lowest available, closest
        to q -> 0), each series' point there found by the angle identity (`angle_index`).
    reference_index : int
        Which concentration (after sorting ascending, excluding c = 0, any whose point
        at the angle the mask hid and any whose excess there is non-positive) is the
        reference c_ref. Default 0 (the lowest shown non-zero concentration with a
        positive excess). Every choice gives the same slope/intercept.
    mw_g_per_mol : float, optional
        If provided, A2 is returned (= (slope/intercept) / (2 Mw)).

    Returns
    -------
    CalibrationFreeA2Result

    Raises
    ------
    ValueError
        If fewer than two non-zero concentrations have the requested angle, or fewer
        than two once the points the mask hid are dropped, or once the non-positive
        excess points are dropped; or if ``reference_index`` is out of range for the
        concentrations left.

    Warns
    -----
    RuntimeWarning
        If any point with a non-positive excess Rayleigh ratio is dropped before the
        reference is chosen and Y(c) is formed.
    """
    # Build (c, excess) at the requested angle from each result, keeping the result
    # itself beside each point so the provenance of what actually entered Y(c) can be
    # reduced afterwards (the provenance every sibling fit carries).
    pts = []
    n_without = 0
    for r in sample_results:
        c = r.concentration_g_per_mL
        if c is None:
            # Y(c) is a line in c: a series without one is left out (the ladder's rule).
            n_without += _has_point_at(r, angle_deg, r.excess_rayleigh_cm_inv)
            continue
        if c == 0:
            continue
        i = angle_index(r.angles_deg, angle_deg)
        if i is None:
            continue
        excess = float(r.excess_rayleigh_cm_inv[i])
        # The point's replicate record rides in its tuple, so the sort and the drops below
        # cut it with the point.
        rel, counts = _record_at(r, [i])
        pts.append((c, excess, r, float(rel[0]), int(counts[0])))
    n_levels = int(_c_levels([p[0] for p in pts]).size)
    if n_levels < 2:
        raise ValueError(
            f"Need at least two non-zero concentrations measured at "
            f"{angle_deg} deg; found {n_levels}."
        )
    pts.sort(key=lambda t: t[0])
    # A non-finite excess carries no measurement; a point the mask hid is its ordinary
    # source (`masked_rayleigh` writes NaN). It leaves silently before the reference is
    # chosen, as `single_angle_ladder` drops it, so a hidden point never refuses the fit as
    # its reference and is never named as a non-positive excess below. Which remaining
    # concentration becomes the reference does not matter: it scales every Y(c) by one
    # constant (the docstring's rearrangement).
    pts = [p for p in pts if math.isfinite(p[1])]
    n_levels = int(_c_levels([p[0] for p in pts]).size)
    if n_levels < 2:
        raise ValueError(
            f"calibration-free A2: after dropping the non-finite points (such as those the "
            f"mask hid), only {n_levels} concentration(s) remain at {angle_deg} deg (need "
            "at least two). Check the mask and the dark count rate."
        )

    # Drop the non-positive excess points, also before the reference is chosen, so a
    # measured one gets one treatment wherever it sits, the reference included. A
    # negative or zero excess (noise floor or an over-subtracted solvent reference --
    # common in exactly the low-contrast systems this calibration-free estimator
    # targets) would give a negative or infinite Y and silently corrupt the
    # slope/intercept. Mirror the Berry non-positive-Kc/dR drop above. Unlike a hidden
    # point it is a measured value, so the note and its warning say it left.
    notes: list = _left_out_notes(n_without)   # every note of the result, as Notes
    # Every point here is finite (the hidden ones left above), so the note counts only the
    # measured non-positive excesses; `isfinite` stays in the predicate as a structural
    # guard, so a +inf could never pass as positive if that drop changes.
    n_drop = sum(1 for p in pts if not (math.isfinite(p[1]) and p[1] > 0))
    if n_drop:
        # Single source of the message -> both the note and the warning.
        drop = _nonpositive_ordinate_note(n_drop, 'excess Rayleigh ratio', ('two_a2_mw',))
        notes.append(drop)
        _warn_note(drop, stacklevel=2)
        pts = [p for p in pts if math.isfinite(p[1]) and p[1] > 0]
        n_levels = int(_c_levels([p[0] for p in pts]).size)
        if n_levels < 2:
            raise ValueError(
                "calibration-free A2: after dropping non-positive excess points, "
                f"only {n_levels} concentration(s) remain (need at least two). "
                "Check the solvent blank."
            )
    conc = np.array([p[0] for p in pts])
    excess = np.array([p[1] for p in pts])
    sources = [p[2] for p in pts]
    rel_se = np.array([p[3] for p in pts])
    n_rep = np.array([p[4] for p in pts], dtype=int)

    if not (0 <= reference_index < conc.size):
        raise ValueError(
            f"reference_index {reference_index} out of range for {conc.size} "
            f"concentrations."
        )
    c_ref = conc[reference_index]
    e_ref = excess[reference_index]
    # The reference sets the numerator of every ratio, so it must be finite and positive.
    # Both drops above guarantee it; the negated form is what fires if either changes.
    if not (math.isfinite(e_ref) and e_ref > 0):
        raise ValueError(
            f"calibration-free A2: the reference concentration "
            f"(index {reference_index}, c = {c_ref:g} g/mL) has a non-positive or "
            f"non-finite excess Rayleigh ratio ({e_ref:g}); its ratio is undefined."
        )

    # Y(c) = (e_ref / c_ref) / (excess / c)
    Y = (e_ref / c_ref) / (excess / conc)
    # On the repeats' basis the ordinates are not independent: every Y divides by the
    # reference's excess. The independent inputs are the points' excesses, so the sensitivity
    # is the n x n matrix of their effects at one standard error each, column j input j:
    # dY_i = -Y_i r_i from point i's own and +Y_i r_ref from the reference's, a zero row for
    # the reference itself (Y_ref = 1, its two terms cancel exactly).
    basis = _points_basis(rel_se, n_rep)
    sens = None
    if basis.rel is not None:
        sens = np.diag(-Y * basis.rel)
        sens[:, reference_index] += Y * basis.rel[reference_index]
        sens[reference_index, :] = 0.0
    fit = unc.linear_fit(conc, Y, estimator, cond_limit,  # cov order [intercept, slope]
                         point_sens=sens)
    slope, intercept = fit.slope, fit.intercept
    r2 = fit.r_squared

    two_a2_mw = (float(slope / intercept)
                 if (math.isfinite(intercept) and intercept != 0) else float('nan'))
    a2 = (two_a2_mw / (2.0 * mw_g_per_mol)) if mw_g_per_mol else None

    # The intercept's sign (the single-angle ladder's rule): Y(c_ref) = 1 by construction, so
    # a non-positive fitted intercept is a line the data do not describe, and the product
    # built on it is undefined. Read by the product's ± and its verdict alike.
    intercept_ok = finite_positive(intercept)

    # SE of slope/intercept (2A2Mw P(q), 2A2Mw at q -> 0): slope & intercept are correlated (same fit),
    # so propagate through the 2x2 covariance, not as an independent ratio. On the scatter's
    # basis, on a short concentration ladder, this HC3 SE reads wide of the sampling spread by
    # HC3's expected ratio for the design (Monte-Carlo-validated: about 1.6 on five
    # concentrations, 2.4 on three), the leverage of few points, and narrows toward the spread
    # as the ladder lengthens. See the Theory-and-Equations-Guide §4.5 and §6.1.
    two_a2_mw_se = a2_se = None
    # The ratio reads both coefficients, so its ± is gated on both standard errors, the
    # fit's own word on each the gate and the reason in one; it divides by the intercept, so
    # takes none where that is not positive. A2 is its pass-through over 2 Mw, none where
    # that leaves no finite number (an Mw near the float's floor).
    two_absent = ('intercept_nonpositive' if not intercept_ok
                  else fit.intercept_se_absent or fit.slope_se_absent)
    if not two_absent:
        jac = [-slope / unc.power_or_nan(intercept, 2),
               1.0 / intercept]                            # order [intercept, slope]
        two_a2_mw_se = unc.se_or_none(unc.propagate(jac, fit.cov))
        if two_a2_mw_se is not None and mw_g_per_mol:
            a2_se = unc.se_or_none(two_a2_mw_se / (2.0 * mw_g_per_mol))   # Mw treated as exact

    # Numerical health of the Y-vs-c design [1, c]: near-equal concentrations make it
    # near-collinear, so slope/intercept (= 2 A2 Mw) is fragile even though the intercept
    # is ~1 by construction (Y(c_ref)=1, not the a->0 failure mode of the other methods).
    # Suppress two_a2_mw_reliable and carry the reason; the value is still returned.
    all_blank = all(bool(getattr(s, 'blank_measured', True)) for s in sources)
    # Both scales cancel in Y(c), so only the blank is a precondition here: the two scale
    # flags below are records of the inputs, not gates (see the dataclass).
    product = ('two_a2_mw', 'a2_mol_mL_per_g2')
    reasons = list(scale_notes(sources, scale_free=product))
    if not fit.well_conditioned:
        reasons.append(_ill_conditioned_note(fit.cond, cond_limit, product))
    if not intercept_ok:
        reasons.append(_non_positive_intercept_note(intercept, product))
    elif not math.isfinite(two_a2_mw):
        reasons.append(Note('two_a2_mw_not_finite', ('two_a2_mw',)))
    if a2 is not None and not math.isfinite(a2):
        reasons.append(Note('a2_not_finite', ('a2_mol_mL_per_g2',)))
    notes += reasons
    notes += no_pm_notes(('two_a2_mw_se', two_a2_mw, two_a2_mw_se, two_absent),
                         ('a2_se', a2, a2_se, two_absent))

    return CalibrationFreeA2Result(
        angle_deg=float(angle_deg), concentrations_g_per_mL=conc, Y=Y,
        slope=float(slope), intercept=float(intercept), two_a2_mw=two_a2_mw,
        a2_mol_mL_per_g2=a2, r_squared=float(r2),
        two_a2_mw_se=two_a2_mw_se, a2_se=a2_se,
        se_estimator=estimator, n_points=int(fit.n),
        well_conditioned=fit.well_conditioned, cond=fit.cond,
        # `and math.isfinite(two_a2_mw)`, as the Debye, Zimm/Berry and Guinier flags carry
        # it: cond(X) is computed from the concentration design alone, so without it a
        # non-finite product would read reliable -- and this product is the quantity that
        # survives an uncalibrated run (CLAUDE.md, "Physics that must be enforced in code").
        # `all_blank`: the one absence this estimator does NOT shrug off -- see the
        # dataclass field for why an additive term survives the Y(c) ratio.
        two_a2_mw_reliable=compose_reliability(
            blank_measured=all_blank, well_conditioned=fit.well_conditioned,
            finite=(two_a2_mw,), method=(intercept_ok,)),
        # The absolute A2 is the product over 2 Mw: the product's preconditions are its
        # own. Its scale is the Mw's, which the caller gates by withholding the Mw.
        a2_reliable=compose_reliability(
            blank_measured=all_blank, well_conditioned=fit.well_conditioned,
            finite=() if a2 is None else (a2,), method=(intercept_ok,)),
        notes=tuple(notes),
        is_apparent=True,
        # Records, not gates (see the dataclass): aggregated over the points that
        # entered Y(c), the way `zimm_analysis` aggregates them. getattr with the
        # "known" default because the inputs are duck-typed (see `sample_results`).
        calibrated=all(bool(getattr(s, 'calibrated', True)) for s in sources),
        dn_dc_supplied=all(bool(getattr(s, 'dn_dc_supplied', True)) for s in sources),
        blank_measured=all_blank,
        standard_index_known=all(bool(getattr(s, 'standard_index_known', True))
                                 for s in sources),
        derived_provenance=_shared_derived_provenance(sources),
        blank_provenance=_shared_blank_provenance(sources),
        two_a2_mw_se_kind=basis.kind, a2_se_kind=basis.kind,
        n_replicates=basis.n_min, n_replicates_max=basis.n_max,
    )
