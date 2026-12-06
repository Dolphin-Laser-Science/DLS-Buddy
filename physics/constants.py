"""
physics/constants.py
====================

Physical constants and the core light-scattering formulas, in sections: the
fundamental constants (BOLTZMANN_K and AVOGADRO_NA, the exact SI values of CODATA
2022 / NIST SP 961); the scattering vector q; the Stokes-Einstein relation;
the toluene Rayleigh ratio by scattering geometry; the refractive-index
correction; the optical constant K; the depolarization ratios, the Cabannes
factor and the optical anisotropy; and the rod, sphere and ellipsoid diffusion
models the depolarized analysis inverts. Analysis modules call these functions
rather than re-implementing them.

The functions in this module are deliberately simple: they take explicit
numerical arguments and return explicit numerical results. There are no
default values for physical parameters (wavelength, temperature, viscosity,
etc.) because this platform never assumes anything about the experiment.

Units contract
--------------
Inputs follow the canonical internal units of core/data_models.py (wavelength
in nm, angle in degrees, temperature in K, viscosity in Pa.s, a diffusion
coefficient D_t in m^2/s and D_r in rad^2/s where a function takes one), with exceptions
named in each function's signature and docstring: `rayleigh_ratio_toluene` and
`toluene_temperature_extrapolation_reason` take temperature in degrees Celsius,
the unit of the toluene tables; `optical_constant_K` takes dn/dc in mL/g; the
shape models take lengths in m. Outputs carry the unit their use needs: q in
nm^-1 (`scattering_vector_q`) or m^-1 (`scattering_vector_q_m`), radii and
lengths in m, D_t in m^2/s, D_r in rad^2/s, Rayleigh ratios in cm^-1, K in
mol cm^2 / g^2. The calling code converts inputs before calling, and every
function documents its units.
"""

import math
import warnings
from typing import Optional


# ---------------------------------------------------------------------------
# Fundamental physical constants
# ---------------------------------------------------------------------------

BOLTZMANN_K: float = 1.380649e-23
"""Boltzmann constant in J/K (exact, CODATA 2022 / NIST SP 961)."""

AVOGADRO_NA: float = 6.02214076e23
"""Avogadro's number in mol^-1 (exact, CODATA 2022 / NIST SP 961)."""

KELVIN_AT_ZERO_CELSIUS = 273.15
"""The offset between the Celsius and kelvin scales, in K: T/K = t/°C + 273.15. The one
home of the conversion, which `core.data_models` re-exports for the rest of the program."""


# ---------------------------------------------------------------------------
# Scattering geometry — the scattering vector q
# ---------------------------------------------------------------------------

def scattering_vector_q(
    angle_deg: float,
    wavelength_nm: float,
    solvent_refractive_index: float,
) -> float:
    """Magnitude of the scattering vector q, in nm^-1.

    Definition:
        q = (4 * pi * n / lambda) * sin(theta / 2)

    where lambda is the vacuum wavelength and n is the solvent refractive
    index at that wavelength and temperature. Both are always user-supplied;
    nothing is assumed.

    This form of q is the standard definition for solution scattering
    (Chu 1991). The factor of n converts the vacuum wavelength to the
    in-medium wavelength.

    Parameters
    ----------
    angle_deg : float
        Scattering angle in degrees. Must be strictly between 0 and 180.
    wavelength_nm : float
        Vacuum wavelength of the laser in nanometres (e.g. 532.0 for a
        532 nm Nd:YAG laser).
    solvent_refractive_index : float
        Refractive index of the solvent at the measurement wavelength and
        temperature.

    Returns
    -------
    float
        q in nm^-1.

    Notes
    -----
    Wavelength is kept in nm here (not converted to m) because nm^-1 is
    the natural unit for q in polymer solution scattering -- Rg values
    are typically tens of nm, so qRg is conveniently of order 1.
    The Stokes-Einstein function uses q in m^-1 (see scattering_vector_q_m).
    """
    if not (0.0 < angle_deg < 180.0):
        raise ValueError(
            f"angle_deg must be strictly between 0 and 180, "
            f"got {angle_deg!r}."
        )
    angle_rad = math.radians(angle_deg)
    return (4.0 * math.pi * solvent_refractive_index / wavelength_nm) * math.sin(angle_rad / 2.0)


def scattering_vector_q_m(
    angle_deg: float,
    wavelength_nm: float,
    solvent_refractive_index: float,
) -> float:
    """Magnitude of the scattering vector q, in m^-1.

    Identical to scattering_vector_q() but returns SI units (m^-1) for
    use in the Stokes-Einstein equation, where D is in m^2/s.

    Parameters
    ----------
    angle_deg : float
        Scattering angle in degrees. Must be strictly between 0 and 180.
    wavelength_nm : float
        Vacuum wavelength in nanometres.
    solvent_refractive_index : float
        Solvent refractive index at measurement wavelength and temperature.

    Returns
    -------
    float
        q in m^-1.
    """
    # 1 nm^-1 = 1e9 m^-1
    return scattering_vector_q(angle_deg, wavelength_nm, solvent_refractive_index) * 1.0e9


def optical_wavevector_k(
    wavelength_nm: float,
    solvent_refractive_index: float,
) -> float:
    """In-medium optical wavevector k = 2 * pi * n / lambda, in nm^-1.

    The scattering vector q = 2k * sin(theta/2) reaches its back-scatter
    maximum at q(180 deg) = 2k, so 2k bounds the physically reachable q range.
    Used to cap drawn P(q) model grids: the Mie and coated-sphere form factors
    are undefined past back-scatter (they clamp there, and a curve drawn past
    2k would flatline). Both parameters are user-supplied; nothing is assumed.

    Parameters
    ----------
    wavelength_nm : float
        Vacuum wavelength of the laser in nanometres.
    solvent_refractive_index : float
        Refractive index of the medium at the measurement wavelength and
        temperature.

    Returns
    -------
    float
        k in nm^-1.
    """
    return 2.0 * math.pi * solvent_refractive_index / wavelength_nm


# ---------------------------------------------------------------------------
# Dynamic light scattering — Stokes-Einstein equation
# ---------------------------------------------------------------------------

def _is_positive_finite(value) -> bool:
    """True when a physical scalar is strictly positive AND a real number.

    A bare ``value > 0`` rejects NaN (every comparison with NaN is False) but ADMITS
    ``+inf``, and the two failure modes look identical at a glance. That asymmetry matters
    here: these functions divide by their arguments, so an infinite D turns
    Rh = kT/(6 pi eta D) into a finite, plausible-looking **0.0** rather than an error --
    a wrong size reported with no ± to warn anyone.

    One predicate for the whole module, used by every rate<->size function and its
    inverse, so their guards cannot drift apart.
    """
    return math.isfinite(value) and value > 0


def stokes_einstein_rh(
    diffusion_coefficient_m2_per_s: float,
    temperature_K: float,
    viscosity_Pa_s: float,
) -> float:
    """Hydrodynamic radius Rh from the Stokes-Einstein equation, in metres.

    Definition:
        Rh = k_B * T / (6 * pi * eta * D)

    The Stokes-Einstein relation: the Einstein relation D = k_B T / zeta (Berne &
    Pecora 2000, p. 86, Eq. 5.9.22) with the Stokes friction of a sphere of radius a,
    zeta = 6 pi eta a for stick boundary conditions (p. 85; slip boundary conditions
    give zeta = 4 pi eta a). The 6 pi is therefore the stick value, and Rh is the
    radius of the sphere that, under stick conditions, diffuses with the measured D.
    (Chu 1991 does not print this relation -- it converts D->size by an empirical
    D=k_D M^-alpha scaling -- so it is not the source of record for it.)

    Parameters
    ----------
    diffusion_coefficient_m2_per_s : float
        Translational diffusion coefficient D in m^2/s, as extracted from
        a cumulant fit or CONTIN analysis: D = Gamma / q^2.
    temperature_K : float
        Absolute temperature in kelvin. Always user-supplied.
    viscosity_Pa_s : float
        Solvent dynamic viscosity in Pa.s at the measurement temperature.
        Always user-supplied. (1 mPa.s = 1e-3 Pa.s; conversion happens
        at the parser / confirmation layer before this function is called.)

    Returns
    -------
    float
        Hydrodynamic radius Rh in metres.
        To convert to nanometres, multiply by 1e9.

    Notes
    -----
    This function returns the apparent Rh at a single angle and
    concentration. Extrapolation to q->0 and c->0 to obtain the true
    thermodynamic Rh is the responsibility of the calling analysis code.

    Raises
    ------
    ValueError
        If any argument is non-positive or non-finite (all three must be
        strictly positive, finite physical quantities).
    """
    # Refuse at the OPERATION rather than rely on each caller's gate being sized right:
    # an infinite D would otherwise be reported as Rh = 0.0 nm. All three arguments, not
    # only D: eta = inf gives Rh = 0.0 and T = inf gives Rh = inf.
    if not _is_positive_finite(diffusion_coefficient_m2_per_s):
        raise ValueError(
            f"diffusion_coefficient_m2_per_s must be a positive finite number, "
            f"got {diffusion_coefficient_m2_per_s!r}."
        )
    if not _is_positive_finite(temperature_K):
        raise ValueError(
            f"temperature_K must be a positive finite number, got {temperature_K!r}."
        )
    if not _is_positive_finite(viscosity_Pa_s):
        raise ValueError(
            f"viscosity_Pa_s must be a positive finite number, got {viscosity_Pa_s!r}."
        )
    return BOLTZMANN_K * temperature_K / (6.0 * math.pi * viscosity_Pa_s * diffusion_coefficient_m2_per_s)


def stokes_einstein_diffusion_coefficient(
    rh_m: float,
    temperature_K: float,
    viscosity_Pa_s: float,
) -> float:
    """Translational diffusion coefficient D from Rh (inverse Stokes-Einstein).

    Definition:
        D = k_B * T / (6 * pi * eta * Rh)

    This is the inverse of stokes_einstein_rh(): given a hydrodynamic radius,
    return the diffusion coefficient. Used, for example, when generating a
    synthetic correlogram from a specified particle size.

    Parameters
    ----------
    rh_m : float
        Hydrodynamic radius in metres.
    temperature_K : float
        Absolute temperature in kelvin.
    viscosity_Pa_s : float
        Solvent dynamic viscosity in Pa.s.

    Returns
    -------
    float
        Diffusion coefficient D in m^2/s.

    Raises
    ------
    ValueError
        If any argument is non-positive or non-finite.
    """
    if not _is_positive_finite(rh_m):
        raise ValueError(f"rh_m must be a positive finite number, got {rh_m!r}.")
    if not _is_positive_finite(temperature_K):
        raise ValueError(
            f"temperature_K must be a positive finite number, got {temperature_K!r}.")
    if not _is_positive_finite(viscosity_Pa_s):
        raise ValueError(
            f"viscosity_Pa_s must be a positive finite number, got {viscosity_Pa_s!r}.")
    return BOLTZMANN_K * temperature_K / (6.0 * math.pi * viscosity_Pa_s * rh_m)


# ---------------------------------------------------------------------------
# Static light scattering — toluene Rayleigh ratio (geometry-aware)
# ---------------------------------------------------------------------------
#
# The Rayleigh ratio of toluene depends on scattering GEOMETRY (the polarization
# of the incident and detected light) because toluene is optically anisotropic.
# For a vertically polarized laser the three relevant geometries are:
#   VV  vertical incident, vertical analyzer           R_VV
#   VU  vertical incident, NO analyzer                 R_VU = R_VV (1 + rho_v)
#   VH  vertical incident, horizontal analyzer         R_VH = R_VV rho_v
# where rho_v = I_VH/I_VV is the (vertical) depolarization ratio, so R_VH = rho_v R_VV
# is its definition. R_VU = R_VV + R_VH = R_VV (1 + rho_v) is the additivity of the
# detected vertical and horizontal intensities: with no analyzer the detector collects
# both, and the sum holds on the assumption that the detector's efficiency does not
# depend on the polarization of the light it collects. The identity is not stated by
# Wu 2010; it is consistent with Chu 1991, p. 19, Table 2.1.1 footnote (b),
# R_u = (1/2) R_v (1 + rho_u) = (1/2) R_vv (1 + 3 rho_v), which it satisfies with
# rho_u = 2 rho_v / (1 + rho_v) (depolarization_ratio_unpolarized below). The Brookhaven
# BI-200SM goniometer is typically run with a vertically polarized laser and no
# polarization analyzer (its manual, Sec. VIII, p. 8-5), i.e. in VU. The geometry MUST
# match the geometry in which the calibrant intensity was measured, or the absolute
# scale is wrong by a factor of (1 + rho_v) ~ 1.35 for toluene.
#
# The base quantity is the POLARIZED ratio R_VV at 25 °C, a function of the laser
# wavelength built from two measured anchors (the anchors, the exponents and the note
# are defined below the temperature and depolarization data the second anchor's
# carry needs). Sivokhin & Kazantsev 2021 (ChemistrySelect 6, 9499) is the source of
# the temperature coefficient and rho_v below; its 25 °C value at 660 nm is not used,
# since its absolute scale is Wu 2010's correlation (S&K p. 9500), not a measurement.

# Temperature coefficient of R_VV: fractional change per °C. POSITIVE -- the
# Rayleigh ratio rises with temperature. Value = Sivokhin & Kazantsev 2021 Eq. (9)
# fitted coefficient (0.00421 /°C, referenced to 25 °C); consistent with their Table 2
# (Rvv 8.00e-6 @10 °C -> 9.41e-6 @50 °C, ~+0.42 %/°C) and with benzene's +0.368 %/°C
# (Wu 2010 Eq. 3). S&K assume the same fractional coefficient at all wavelengths.
_TOLUENE_RVV_TEMP_COEFFICIENT: float = 0.00421   # per °C  (relative, positive; S&K Eq. 9)

# Vertical depolarization ratio of toluene, rho_v = I_VH / I_VV.
# Sivokhin & Kazantsev 2021, Table 1: 0.346 at 25 °C (at 660 nm by their Conclusions,
# p. 9502; the table names no wavelength), decreasing ~linearly with temperature (0.364
# at 10 °C to 0.310 at 50 °C). S&K measure one wavelength only. The wavelength
# independence rests on Wu 2010, p. 45: toluene's rho_u "does not vary significantly"
# with wavelength (within 7.3 % of its 0.492 average), and rho_v is assumed to share
# that. So this 660 nm value is used at other wavelengths unless the user supplies one.
# It is the key uncertain parameter for converting between geometries.
_TOLUENE_DEPOL_V_25C: float = 0.346
_TOLUENE_DEPOL_V_TEMP_COEFFICIENT: float = -0.00135   # per °C  (absolute)

_TOLUENE_RAYLEIGH_REF_TEMP_C: float = 25.0

# --- R_VV(lambda, 25 °C): two measured anchors, scaled between them -----------------
#
# The wavelength dependence is scaled between measured lines, not read off one
# correlation curve. Two absolute measurements are the anchors; between them the value
# follows the power law through both, and beyond them the power law from the nearer
# anchor with a within-laboratory measured exponent. Outside the anchors' span (with
# the tolerance below) the value is EXTRAPOLATED and the note says so with its size,
# never refused: the Theory-and-Equations-Guide §1.6.2 states the rule and its sources.
#
# Anchor 1, 532 nm: 2.34e-5 cm^-1 -- Takahashi, Takano, Kinugasa & Sakurai, Anal. Sci.
# 2019, 35, 1045, Eq. (11), p. 1048 (a redetermination through certified reference
# polymers with an uncertainty budget; by its own account the first accurate
# determination at 532 nm, p. 1050).
#
# Anchor 2, 632.8 nm -- Pike, Pomeroy & Vaughan, J. Chem. Phys. 1975, 62, 3188, Table I,
# p. 3191: toluene R_90,V,V+H = 13.59 x 10^-6 at 22 °C and 90°, absolute photon
# counting against the attenuated direct beam, errors "less than 2%" (abstract,
# p. 3188). V,V+H is vertically polarized incident light with both scattered
# polarizations collected (p. 3191), the program's VU. Pike prints "633 nm" for a
# He-Ne laser (p. 3188), whose red line is 632.8 nm. Pike prints no unit: p. 3188
# defines the ratio per unit path length into unit solid angle. The unit is cm^-1
# because Table I sets Pike's values beside Kaye & Havlik 1973's under one "(x10^6)"
# header (toluene R_90,u 10.31), and Kaye & Havlik print the same 10.31 x 10^-6 in their
# Table VIII (p. 549) beside the 4° value 13.45 x 10^-6 that their abstract gives in
# cm^-1 (Appl. Opt. 1973, 12, 541, p. 541).
# The carry to R_VV at 25 °C inverts this module's own forward map, the geometry
# conversion and the temperature correction below, at Pike's 22 °C:
#     R_VV(632.8 nm, 25 °C) = R_VU(22 °C) / { [1 + rho_v(22 °C)] [1 + a_T (22 - 25)] }
#                           = 13.59e-6 / (1.35005 x 0.98737) = 1.0195e-5 cm^-1,
# so `rayleigh_ratio_toluene(632.8, 22.0, 'VU')` returns Pike's printed value with the
# tabulated rho_v. A caller's own `depolarization_ratio_v` rescales VU here as at every
# wavelength, so the VU value then departs from Pike's by (1 + rho_v) / (1 + rho_v(22 C)).
_PIKE_TOLUENE_RVU: float = 13.59e-6           # cm^-1, VU, 90°, Pike et al. 1975 Table I
_PIKE_TEMPERATURE_C: float = 22.0             # Table I, footnote b
_PIKE_RHO_V: float = (_TOLUENE_DEPOL_V_25C + _TOLUENE_DEPOL_V_TEMP_COEFFICIENT
                      * (_PIKE_TEMPERATURE_C - _TOLUENE_RAYLEIGH_REF_TEMP_C))
_TOLUENE_RVV_25C: dict = {
    532.0: 2.34e-5,                           # cm^-1, Takahashi et al. 2019, Eq. (11)
    632.8: _PIKE_TOLUENE_RVU / ((1.0 + _PIKE_RHO_V) * (
        1.0 + _TOLUENE_RVV_TEMP_COEFFICIENT
        * (_PIKE_TEMPERATURE_C - _TOLUENE_RAYLEIGH_REF_TEMP_C))),
}
_TOLUENE_RVV_ANCHOR_LOW_NM: float = min(_TOLUENE_RVV_25C)
_TOLUENE_RVV_ANCHOR_HIGH_NM: float = max(_TOLUENE_RVV_25C)

# The anchors' own exponent k in R ~ lambda^-k (about 4.79): computed from the two
# anchor constants, never typed, so it cannot drift from them. Between the anchors the
# value is the power law through both. It is also the steep bound of the note's size.
_TOLUENE_RVV_ANCHOR_EXPONENT: float = (
    math.log(_TOLUENE_RVV_25C[_TOLUENE_RVV_ANCHOR_LOW_NM]
             / _TOLUENE_RVV_25C[_TOLUENE_RVV_ANCHOR_HIGH_NM])
    / math.log(_TOLUENE_RVV_ANCHOR_HIGH_NM / _TOLUENE_RVV_ANCHOR_LOW_NM))

# Beyond the anchors: the exponent of Moreels, De Ceuninck & Finsy, J. Chem. Phys. 1987,
# 86, 618, Table III, p. 621, toluene R_v,v at 25 °C and 90°: 24.2 at 514.5 nm and 8.50
# at 647.1 nm (in 10^-4 m^-1). Moreels prints no exponent; k = ln(24.2/8.50) /
# ln(647.1/514.5) = 4.56 is derived from those two printed values, a measurement within
# one laboratory (a fit to its three lines gives 4.58). Only their ratio is used: their
# absolute values sit 8-11 % below the anchors' scale at the same lines. This one
# exponent scales the value outside 532-632.8 nm.
_MOREELS_TOLUENE_RVV: dict = {514.5: 24.2e-6, 647.1: 8.50e-6}   # cm^-1, Table III
_TOLUENE_RVV_OUTER_EXPONENT: float = (
    math.log(_MOREELS_TOLUENE_RVV[min(_MOREELS_TOLUENE_RVV)]
             / _MOREELS_TOLUENE_RVV[max(_MOREELS_TOLUENE_RVV)])
    / math.log(max(_MOREELS_TOLUENE_RVV) / min(_MOREELS_TOLUENE_RVV)))

# Wu, Chem. Phys. 2010, 367, 44, Eq. (4), p. 45: R_u = 4.90 x 10^6 lambda^-4.17 for toluene,
# a power law fitted to averaged literature values over 420-700 nm, the values at one
# wavelength differing by "from 3% to 17%" between laboratories (p. 45). Its exponent is
# the shallow bound of the note's size and scales no value. (S&K 2021 Eqs. (10)-(11),
# p. 9501, fold the same exponent and Wu's absolute scale into an R(lambda, T) formula,
# 11.6 % below Takahashi at 532 nm, which is why neither is used for the value.)
_TOLUENE_RVV_WU_EXPONENT: float = 4.17

# How far outside the anchors' span a declared laser wavelength may sit before the note
# appears. A house convenience tolerance with no literature source: it only suppresses
# the note, so a nominal "532" laser typed as 531.9 or a "633" one is not told it is
# extrapolated; the value itself always follows the power law, with no step at the
# window's edge. Its price on the note's size rule is about 0.2 % at 2 nm.
_WAVELENGTH_MATCH_TOLERANCE_NM: float = 2.0

# Temperature validity range for the R_VV(T), rho_v(T) corrections: the span of the
# Sivokhin & Kazantsev 2021 tables (Rvv and rho_v tabulated 10-50 C). Outside this
# the linear coefficients above are unvalidated extrapolation; we WARN, not raise, so
# elevated-temperature calibrations still run, but the extrapolation is never silent.
_TOLUENE_RAYLEIGH_TEMP_MIN_C: float = 10.0
_TOLUENE_RAYLEIGH_TEMP_MAX_C: float = 50.0

_RAYLEIGH_GEOMETRIES = ('VV', 'VU', 'VH')


def toluene_temperature_extrapolation_reason(temperature_C: float) -> Optional[str]:
    """The extrapolation note for a toluene-standard temperature, or None if in range.

    Single source of truth for the wording: `rayleigh_ratio_toluene` emits it via
    `warnings.warn` (the headless channel), and the GUI surfaces the same string as a
    neutral note next to the calibration k_c. Glyph-less and self-contained so either
    surface can lead it with its own preamble/marker.

    `temperature_C` is in degrees Celsius, the unit of the source's table.

    Returns None when `temperature_C` is inside the S&K 10-50 C table; otherwise a
    message stating the value is extrapolated (the value is used, not blocked -- so
    elevated-temperature calibrations still run).
    """
    if _TOLUENE_RAYLEIGH_TEMP_MIN_C <= temperature_C <= _TOLUENE_RAYLEIGH_TEMP_MAX_C:
        return None
    # No author-year citation here: this string is also rendered on-screen (the GUI
    # calibration note), and citations stay out of on-screen prose; they live in the
    # Theory-and-Equations-Guide. The source (Sivokhin & Kazantsev 2021) is cited in this
    # function's docstring and in that guide.
    return (
        f"Temperature {temperature_C:g} C is outside the "
        f"{_TOLUENE_RAYLEIGH_TEMP_MIN_C:g}-{_TOLUENE_RAYLEIGH_TEMP_MAX_C:g} C table of "
        f"the toluene Rayleigh-ratio temperature correction; the value is EXTRAPOLATED "
        f"and its accuracy is not validated there."
    )


def toluene_wavelength_extrapolation_reason(wavelength_nm: float) -> Optional[str]:
    """The extrapolation note for a toluene-standard wavelength, or None.

    The wavelength counterpart of `toluene_temperature_extrapolation_reason`: the two
    axes of the standard's value are disclosed the same way. None inside the span of
    the two measured anchors, 532-632.8 nm, widened by `_WAVELENGTH_MATCH_TOLERANCE_NM`
    on each side, and None for a wavelength that is not a positive finite number
    (`rayleigh_ratio_toluene` raises there, and the raise is that case's surface).
    Outside the span the value is the nearer anchor's, scaled by the exponent of Moreels
    et al. 1987's values, and this names the extrapolation with its size: the full-width spread of
    the sourced exponents carried from the nearer anchor,
    |(lambda/lambda_a)^-4.17 / (lambda/lambda_a)^-k_a - 1|, between Wu 2010's 4.17
    (Eq. 4) and the anchors' own k_a (about 4.79). Single source of the wording:
    `rayleigh_ratio_toluene` emits it via `warnings.warn` and the GUI shows the same
    string next to k_c.
    """
    if not _is_positive_finite(wavelength_nm):
        return None
    if (_TOLUENE_RVV_ANCHOR_LOW_NM - _WAVELENGTH_MATCH_TOLERANCE_NM
            <= wavelength_nm
            <= _TOLUENE_RVV_ANCHOR_HIGH_NM + _WAVELENGTH_MATCH_TOLERANCE_NM):
        return None
    anchor = (_TOLUENE_RVV_ANCHOR_LOW_NM if wavelength_nm < _TOLUENE_RVV_ANCHOR_LOW_NM
              else _TOLUENE_RVV_ANCHOR_HIGH_NM)
    # The two exponents differ by about 0.62, so the power stays far inside the float
    # range for any positive finite wavelength (at 1e-300 nm it is about 1e-188).
    spread = (wavelength_nm / anchor) ** (_TOLUENE_RVV_ANCHOR_EXPONENT
                                          - _TOLUENE_RVV_WU_EXPONENT)
    pct = abs(spread - 1.0) * 100.0
    # No author-year citation here for the same reason as the temperature note (this
    # string renders on-screen); the sources are on the module constants and in the
    # Theory-and-Equations-Guide.
    return (
        f"Wavelength {wavelength_nm:g} nm is outside the "
        f"{_TOLUENE_RVV_ANCHOR_LOW_NM:g}-{_TOLUENE_RVV_ANCHOR_HIGH_NM:g} nm span of the "
        f"toluene Rayleigh-ratio measurements; the value is EXTRAPOLATED from the "
        f"{anchor:g} nm one, and the published wavelength exponents disagree enough to "
        f"move it, and with it k_c, Mw and A2, by about {pct:.2g} %."
    )


def _toluene_rvv_25c(wavelength_nm: float) -> float:
    """R_VV of toluene at 25 °C in cm^-1 at a positive finite wavelength in nm.

    Between the anchors, the power law through both, written as the geometric
    interpolation R_low^(1-t) R_high^t, t = ln(lambda/lambda_low) / ln(lambda_high/
    lambda_low), so it returns each anchor's constant exactly at its wavelength; beyond
    them, the nearer anchor scaled by `_TOLUENE_RVV_OUTER_EXPONENT`. Continuous at both
    anchors, never snapped to one. Raises ValueError where the value leaves the float
    range (a wavelength below about 1.5e-65 nm or above about 4e72 nm, a subnormal one
    included, whose ratio to the anchor underflows to zero), since a Rayleigh ratio of 0 or
    inf would pass as a calibration.
    """
    low, high = _TOLUENE_RVV_ANCHOR_LOW_NM, _TOLUENE_RVV_ANCHOR_HIGH_NM
    r_low, r_high = _TOLUENE_RVV_25C[low], _TOLUENE_RVV_25C[high]
    try:
        if wavelength_nm < low:
            r = r_low * (wavelength_nm / low) ** (-_TOLUENE_RVV_OUTER_EXPONENT)
        elif wavelength_nm > high:
            r = r_high * (wavelength_nm / high) ** (-_TOLUENE_RVV_OUTER_EXPONENT)
        else:
            t = math.log(wavelength_nm / low) / math.log(high / low)
            r = r_low ** (1.0 - t) * r_high ** t
    except (OverflowError, ZeroDivisionError):
        # A float ** raises on overflow, and 0.0 ** -k raises when a subnormal wavelength's
        # ratio to the anchor underflows to zero (underflow of the result gives 0.0).
        r = math.inf
    if not _is_positive_finite(r):
        raise ValueError(
            f"Wavelength {wavelength_nm!r} nm is too far from the toluene Rayleigh-ratio "
            f"measurements ({low:g}-{high:g} nm) for the extrapolated value to be a "
            f"finite positive number.")
    return r


def rayleigh_ratio_toluene(
    wavelength_nm: float,
    temperature_C: float,
    geometry: Optional[str] = None,
    depolarization_ratio_v: Optional[float] = None,
) -> float:
    """Rayleigh ratio of toluene in cm^-1, for a chosen scattering geometry.

    Computed from the polarized value R_VV at 25 °C at the laser wavelength
    (Takahashi et al. 2019 at 532 nm and Pike et al. 1975 at 632.8 nm, a power law
    through both between them, beyond them the exponent of Moreels et al. 1987's
    514.5 and 647.1 nm values),
    temperature-corrected (Sivokhin & Kazantsev 2021), then converted to the
    requested geometry using toluene's depolarization ratio. This is the
    value to use for SLS calibration; the value embedded in instrument software
    must NOT be used in its place.

    Geometry conversions (vertically polarized incident light):
        VV : R_VV                       (vertical analyzer)
        VU : R_VV * (1 + rho_v)         (NO analyzer)
        VH : R_VV * rho_v               (horizontal analyzer)
    The geometry MUST match the geometry in which the calibrant intensity was
    measured; otherwise the absolute scale is wrong by ~(1 + rho_v) ~ 1.35.

    Parameters
    ----------
    wavelength_nm : float
        Laser vacuum wavelength in nm, any positive finite value. Outside
        532-632.8 nm (+/- 2 nm) the value is extrapolated and a warning says so.
    temperature_C : float
        Measurement temperature in degrees Celsius, not kelvin. A kelvin value is not
        detected: 298.15 is read as 298.15 C, the VV value then comes out about 2.15
        times R_VV(25 C) under an extrapolation warning, and VU and VH raise there
        (the tabulated rho_v(T) is negative at that temperature).
    geometry : str
        'VV', 'VU', or 'VH' -- REQUIRED (no default). Use 'VU' for an instrument
        with a vertically polarized laser and no polarization analyzer.
        Passing None (or omitting it) raises: the geometry must be
        explicit, since VV vs VU differ by (1 + rho_v) ~ 1.35 on the absolute
        scale and a wrong default would silently corrupt every calibrated Mw/A2.
    depolarization_ratio_v : float, optional
        rho_v = I_VH / I_VV for toluene, used by the VU and VH geometries only (VV
        ignores it). If omitted, the temperature-dependent value from Sivokhin &
        Kazantsev 2021 is used (0.346 at 25 C). A supplied value rescales VU and VH at
        every wavelength, the 632.8 nm anchor included: that anchor was measured in VU
        and stored as VV with the tabulated rho_v(22 C) (`_PIKE_TOLUENE_RVU`), so with
        any other rho_v the VU value there departs from Pike's measurement by
        (1 + rho_v) / (1 + rho_v(22 C)). For VU and VH it must be in
        [0, 0.75], the physical range for vertically polarized incident light (see
        RHO_V_DEPOLARIZATION_LIMIT).

    Returns
    -------
    float
        Rayleigh ratio of toluene in cm^-1 for the requested geometry.

    Raises
    ------
    ValueError
        If the geometry is unspecified (None) or not VV/VU/VH, if the wavelength
        is not a positive finite number (or so far from the measurements, below about
        1.5e-65 nm or above about 4e72 nm, that the value leaves the float range), or,
        for VU and VH, if rho_v is outside [0, 0.75]: the
        supplied depolarization_ratio_v, or the tabulated rho_v(T), whose linear form
        turns negative near 281 C. VV returns before rho_v is read, so it never raises
        on rho_v.

    Warns
    -----
    UserWarning
        If the temperature is outside the 10-50 C table of the S&K correction (the
        value is extrapolated, not blocked -- so elevated-temperature calibrations
        still work, but the extrapolation is flagged). Likewise if the wavelength is
        outside 532-632.8 nm by more than 2 nm: the value is extrapolated from the
        nearer anchor and the warning names it with its approximate size
        (`toluene_wavelength_extrapolation_reason`).

    Notes
    -----
    R_VV(lambda, 25) = R_VV(lambda_a) (lambda / lambda_a)^-k, with k the anchors' own
    exponent (about 4.79) between 532 and 632.8 nm and, beyond them, 4.56, the slope
    between Moreels et al. 1987's 514.5 and 647.1 nm values (they print no exponent).
    R_VV(T) = R_VV(25) * (1 + alpha (T - 25)), alpha = +0.00421 /C (S&K 2021 Eq. 9;
    the coefficient is POSITIVE -- the Rayleigh ratio rises with temperature).
    rho_v(T) = 0.346 - 0.00135 (T - 25) (S&K Table 1) unless overridden.
    The temperature correction is S&K 2021 Eq. (9) (p. 9501) verbatim, applied as the
    same fractional coefficient at every wavelength, as S&K assume. S&K measured it at
    660 nm, where its R(T)/R(25) reproduces their Table 2 within 1 % over 10-50 C (the
    table is slightly convex, so the linear form sits 0.9 % low at 10 C and 0.6 % low
    at 50 C -- the residual of S&K's own linear fit).
    """
    if geometry is None:
        raise ValueError(
            "geometry must be specified: one of 'VV', 'VU', or 'VH' (VU for a "
            "vertically polarized laser with no analyzer). "
            "There is no default — VV vs VU differ by (1 + rho_v) ~ 1.35 on the "
            "absolute scale, so a silent default would corrupt calibrated Mw/A2."
        )
    geometry = geometry.upper()
    if geometry not in _RAYLEIGH_GEOMETRIES:
        raise ValueError(
            f"geometry must be one of {_RAYLEIGH_GEOMETRIES}, got {geometry!r}."
        )

    # A wavelength that is not a positive finite number is a category error, not an
    # extrapolation: refused before any note is issued.
    if not _is_positive_finite(wavelength_nm):
        raise ValueError(
            f"wavelength_nm must be a positive finite number, got {wavelength_nm!r}.")
    r_vv_25 = _toluene_rvv_25c(wavelength_nm)

    # The S&K temperature correction is tabulated only over 10-50 C; outside it the
    # linear R_VV(T)/rho_v(T) coefficients are EXTRAPOLATED. WARN (do not raise) so
    # elevated-temperature calibrations still work, but the extrapolation is never
    # silent. The same reason string is shown in the GUI as a neutral note next to the
    # calibration k_c; this warning is the headless channel.
    reason = toluene_temperature_extrapolation_reason(temperature_C)
    if reason is not None:
        warnings.warn(reason, stacklevel=2)

    # Outside the anchors' span: extrapolated, never silently. The wavelength
    # counterpart of the temperature warning above, on the same two channels (this
    # warning headless, the same string in the GUI).
    wl_reason = toluene_wavelength_extrapolation_reason(wavelength_nm)
    if wl_reason is not None:
        warnings.warn(wl_reason, stacklevel=2)

    # Temperature-corrected polarized value R_VV(T).
    dT = temperature_C - _TOLUENE_RAYLEIGH_REF_TEMP_C
    r_vv = r_vv_25 * (1.0 + _TOLUENE_RVV_TEMP_COEFFICIENT * dT)

    if geometry == 'VV':
        return r_vv

    # Depolarization ratio (temperature-dependent default, or user-supplied).
    if depolarization_ratio_v is None:
        rho_v = _TOLUENE_DEPOL_V_25C + _TOLUENE_DEPOL_V_TEMP_COEFFICIENT * dT
        origin = (f"the tabulated rho_v(T) evaluated at {temperature_C!r} C — its "
                  f"linear form turns negative near 281 C, far past the 10-50 C table")
    else:
        rho_v = float(depolarization_ratio_v)
        origin = 'the supplied value'
    # Same physical-range guard as the other rho_v functions in this module
    # (depolarization_ratio_unpolarized, cabannes_isotropic_factor,
    # optical_anisotropy_squared), on both the tabulated and the supplied value: a
    # negative Rayleigh ratio is not an extrapolation the warn-not-raise rule for the
    # table covers. The `not (0.0 <= x <= limit)` form also rejects NaN and inf.
    if not (0.0 <= rho_v <= RHO_V_DEPOLARIZATION_LIMIT):
        raise ValueError(
            f"rho_v must be in [0, {RHO_V_DEPOLARIZATION_LIMIT}] for the toluene "
            f"calibrant's depolarization ratio, got {rho_v!r} ({origin})."
        )

    if geometry == 'VU':
        return r_vv * (1.0 + rho_v)
    else:  # 'VH'
        return r_vv * rho_v


# ---------------------------------------------------------------------------
# Static light scattering — refractive index mismatch correction
# ---------------------------------------------------------------------------

def refractive_index_correction(
    solvent_refractive_index: float,
    standard_refractive_index: float,
) -> float:
    """Correction factor for excess Rayleigh ratio when solvent != standard.

    When the scattering standard (toluene) and the sample solvent are
    different liquids, their refractive indices differ, and the scattering
    volume seen by the detector is refracted differently at the cell wall.
    This factor corrects for that geometric effect.

    Definition:
        f = (n_solvent / n_standard)^2

    The corrected excess Rayleigh ratio is:
        Delta_R_theta = R_theta_measured * f

    Parameters
    ----------
    solvent_refractive_index : float
        Refractive index of the sample solvent at the measurement
        wavelength and temperature.
    standard_refractive_index : float
        Refractive index of the calibration standard (typically toluene)
        at the measurement wavelength and temperature.

    Returns
    -------
    float
        Dimensionless correction factor f = (n_solvent / n_standard)^2.

    Notes
    -----
    When solvent == standard (e.g. toluene in toluene), f = 1 exactly, so the
    factor can be applied whenever the standard's refractive index is known, with
    no test for a matching solvent.

    The general correction is (n_solvent / n_standard)^x with x between 1 and 2,
    set by the detection optics (Chu 1991, p. 294, Eq. 8.4.19): x = 1 when the
    detection optics use a slit that cuts a section of the incident beam, so the
    scattering volume is the beam cross section times a fixed slit width; x = 2
    when a pinhole is so small that the beam's intensity profile perpendicular to
    the scattering plane is constant over its field of view; a larger pinhole
    gives 1 <~ x <~ 2. This function fixes x = 2 and does not take x as a
    parameter, so data from slit optics (x = 1) carry an extra factor of
    n_solvent / n_standard.

    The fixed (n/n_std)^2 form is derived from cell-wall refraction of the
    observed scattering volume and solid angle (Helmholtz-Lagrange), and
    Coumou proves it holds regardless of cell shape -- rectangular and
    cylindrical alike [@coumou1960, Eq. [2a], p. 413].
    """
    if not _is_positive_finite(standard_refractive_index):
        raise ValueError(
            f"standard_refractive_index must be a positive finite number, "
            f"got {standard_refractive_index!r}."
        )
    if not _is_positive_finite(solvent_refractive_index):
        raise ValueError(
            f"solvent_refractive_index must be a positive finite number, "
            f"got {solvent_refractive_index!r}."
        )
    # `r * r`, not `r ** 2`: both indices are user-supplied and guarded only for
    # positive-finiteness, so their RATIO can reach the edge where a Python float `**`
    # raises OverflowError while `*` saturates to inf. The squares in
    # `optical_constant_K`, which takes the same user-supplied refractive index, are
    # spelled the same way for the same reason.
    ratio = solvent_refractive_index / standard_refractive_index
    return ratio * ratio


# ---------------------------------------------------------------------------
# Static light scattering — optical constant K
# ---------------------------------------------------------------------------

def optical_constant_K(
    solvent_refractive_index: float,
    dn_dc_mL_per_g: float,
    wavelength_nm: float,
) -> float:
    """Optical constant K for SLS in units of mol*cm^2 / g^2.

    Definition:
        K = 4 * pi^2 * n^2 * (dn/dc)^2 / (Na * lambda^4)

    This is the prefactor in the Zimm / Debye / Berry equations:
        Kc / R_theta = 1/Mw * P(q)^-1 + 2*A2*c + ...

    Parameters
    ----------
    solvent_refractive_index : float
        Refractive index of the solvent at the measurement wavelength
        and temperature.
    dn_dc_mL_per_g : float
        Refractive index increment in mL/g, at the measurement wavelength.
        Always user-supplied.
    wavelength_nm : float
        Vacuum wavelength of the laser in nanometres.

    Returns
    -------
    float
        Optical constant K in mol*cm^2 / g^2.

    Notes
    -----
    Unit derivation (using 1 mL = 1 cm^3, so dn/dc in mL/g = cm^3/g):
        lambda is converted from nm to cm internally (1 nm = 1e-7 cm).
        (dn/dc)^2 is in (cm^3/g)^2 = cm^6 / g^2.
        Na is in mol^-1.
        Result: [cm^6 / g^2] / ([mol^-1] * [cm^4])
               = mol * cm^2 / g^2.
        This is consistent with the Zimm equation Kc/R_theta = 1/Mw + ...:
        K * c / R_theta = [mol*cm^2/g^2] * [g/cm^3] / [cm^-1] = mol/g = 1/Mw,
        with c in g/mL (= g/cm^3) and R_theta in cm^-1.

    The factor of 4 pi^2 is the optical constant for vertically polarized
    incident light (Chu 1991, pp. 17-18, Eq. 2.1.6); for unpolarized incident
    light it is 2 pi^2, with a (1 + cos^2 theta) factor in the Rayleigh ratio
    (Eq. 2.1.7), "a factor of 2 difference ... because of the nature of the
    polarization of the incident beam" (p. 18). K is therefore set by the
    incident polarization, not by an analyzer on the detection side. Chu's form
    takes the depolarized scattered intensity as negligible (p. 18): for such an
    isotropic scatterer the light reaching the detector is all vertically
    polarized, so data taken with no analyzer (VU) and with a vertical analyzer
    (VV) take this same K. Do not modify K for VU data; the depolarized part of an
    anisotropic scatterer is removed from the Rayleigh ratio instead
    (`cabannes_isotropic_factor`).
    """
    # Every square and fourth power is spelled as repeated MULTIPLICATION, never `**`.
    # On a Python float `**` RAISES OverflowError where `*` saturates to inf
    # (`1e300 ** 2` raises; `1e300 * 1e300` is inf), and a raise happens before any
    # caller's guard can run -- so `**` here would make an out-of-range input a crash
    # rather than a flaggable value. All three arguments are user-supplied and only
    # range-checked for sign/finiteness, so all three can reach the edge. Callers guard
    # the RESULT (analysis.sls.compute_excess_rayleigh_ratio), which is the one
    # quantity that actually has to be usable.
    wavelength_cm = wavelength_nm * 1.0e-7   # nm -> cm
    n2 = solvent_refractive_index * solvent_refractive_index
    dn_dc2 = dn_dc_mL_per_g * dn_dc_mL_per_g
    lambda2 = wavelength_cm * wavelength_cm
    numerator = 4.0 * math.pi * math.pi * n2 * dn_dc2
    denominator = AVOGADRO_NA * lambda2 * lambda2
    if denominator == 0.0:
        # lambda^4 underflowed to zero, so the quotient has no representable value.
        # Saturate rather than raise, for the same reason the squares above use `*`:
        # a ZeroDivisionError here kills the analysis before the caller's K guard can
        # flag the run. Sign-free -- the numerator is a sum of squares, so it is never
        # negative -- and NaN when both ends collapse, which the caller's
        # `isfinite(K) and K > 0` test rejects exactly as it rejects inf.
        return float('inf') if numerator > 0.0 else float('nan')
    return numerator / denominator


# ---------------------------------------------------------------------------
# Depolarized light scattering (static) -- depolarization ratios, the Cabannes
# factor, and the optical-anisotropy parameter
# ---------------------------------------------------------------------------
#
# An optically anisotropic scatterer (a molecule or particle whose polarisability
# is not the same in every direction) rotates the polarization of some of the
# light it scatters. With VERTICALLY polarized incident light -- the default for
# essentially every modern instrument -- this shows up as a horizontally polarized
# ("depolarized") component in the scattered light. Two quantities describe it:
#
#   rho_v = I_VH / I_VV   depolarization ratio, vertically polarized incident light
#                         (I_VH = horizontal analyzer, I_VV = vertical analyzer).
#                         This is the quantity modern instruments measure and the
#                         one this module carries for toluene.
#   rho_u = I_h  / I_v    depolarization ratio, UNPOLARIZED (natural) incident
#                         light. The older light-scattering literature (Coumou,
#                         Cabannes) is written in terms of rho_u.
#
# They describe the same physics in two geometries and convert exactly (no
# approximation) via  rho_u = 2 rho_v / (1 + rho_v)  -- verified to reproduce the
# Sivokhin & Kazantsev (2021) toluene table (rho_v = 0.346 -> rho_u = 0.514 at
# 25 C). See depolarization_ratio_unpolarized below.
#
# Why this matters for SLS: the anisotropic component inflates the measured VV
# Rayleigh ratio, so an uncorrected Mw comes out too high (Mw_app = Mw (1 + 4/5
# delta^2); Chu 1991 Eq. 8.4.8). The Cabannes factor removes that inflation,
# recovering the ISOTROPIC Rayleigh ratio that the Zimm/Debye analysis actually
# wants. For vertically polarized incident light the factor is 1 - (4/3) rho_v
# (derived below); for natural light it is the classic (6 - 7 rho_u)/(6 + 6 rho_u).
#
# Physical range: for vertically polarized incident light rho_v lies in [0, 3/4].
# rho_v = 0 is an optically isotropic scatterer (no depolarization, no
# correction). The upper limit rho_v = 3/4 is the fully-anisotropic limit, where
# the isotropic part vanishes (delta^2 -> infinity, Cabannes factor -> 0). Small
# flexible polymer coils sit very near 0; small anisotropic molecules like toluene
# are ~0.3-0.35; rigid rods and many particles fall in between.

# Largest physically meaningful rho_v for vertically polarized incident light.
# At this value the isotropic scattering vanishes (see module notes above).
RHO_V_DEPOLARIZATION_LIMIT: float = 0.75


def depolarization_ratio_unpolarized(rho_v: float) -> float:
    """Unpolarized depolarization ratio rho_u from the vertical ratio rho_v.

    Definition:
        rho_u = 2 rho_v / (1 + rho_v)

    Converts a measured vertical-incident depolarization ratio (what modern
    instruments report) to the natural/unpolarized-incident depolarization ratio
    used throughout the classical light-scattering literature (Coumou, Cabannes).
    The relation is exact, not an approximation.

    Parameters
    ----------
    rho_v : float
        Depolarization ratio for vertically polarized incident light,
        rho_v = I_VH / I_VV. Must satisfy 0 <= rho_v <= 3/4 (the physical range;
        see module notes).

    Returns
    -------
    float
        Depolarization ratio rho_u for unpolarized incident light.

    Raises
    ------
    ValueError
        If rho_v is outside [0, 3/4].

    Notes
    -----
    Verified against Sivokhin & Kazantsev (2021) Table 1 (toluene, 660 nm):
    rho_v = 0.364/0.346/0.310 at 10/25/50 C give rho_u = 0.534/0.514/0.473.
    """
    if not (0.0 <= rho_v <= RHO_V_DEPOLARIZATION_LIMIT):
        raise ValueError(
            f"rho_v must be in [0, {RHO_V_DEPOLARIZATION_LIMIT}] for vertically "
            f"polarized incident light, got {rho_v!r}."
        )
    return 2.0 * rho_v / (1.0 + rho_v)


def depolarization_ratio_vertical(rho_u: float) -> float:
    """Vertical depolarization ratio rho_v from the unpolarized ratio rho_u.

    Inverse of depolarization_ratio_unpolarized():
        rho_v = rho_u / (2 - rho_u)

    Use this to read a classical-literature rho_u (natural-light) value into the
    vertical-incident convention the instrument and the rest of this code use.

    Parameters
    ----------
    rho_u : float
        Depolarization ratio for unpolarized incident light. Must satisfy
        0 <= rho_u <= 6/7 (the image of [0, 3/4] under the forward relation).

    Returns
    -------
    float
        Depolarization ratio rho_v for vertically polarized incident light.

    Raises
    ------
    ValueError
        If rho_u is outside [0, 6/7].
    """
    rho_u_limit = 2.0 * RHO_V_DEPOLARIZATION_LIMIT / (1.0 + RHO_V_DEPOLARIZATION_LIMIT)  # 6/7
    if not (0.0 <= rho_u <= rho_u_limit + 1e-12):
        raise ValueError(
            f"rho_u must be in [0, {rho_u_limit:.6g}] (= 6/7), got {rho_u!r}."
        )
    return rho_u / (2.0 - rho_u)


def cabannes_isotropic_factor(rho_v: float) -> float:
    """Cabannes isotropic factor for VERTICALLY polarized incident light.

    Definition:
        f = 1 - (4/3) rho_v

    Multiply a measured VV excess Rayleigh ratio by this factor to recover the
    ISOTROPIC excess Rayleigh ratio (the part that carries Mw / Rg / A2):
        R_iso = R_VV * (1 - (4/3) rho_v).

    Derivation (Chu 1991, Sec. 8.4.1.A). With vertically polarized incident
    light the apparent molecular weight and the depolarized Rayleigh ratio are
        Mw_app    = Mw (1 + (4/5) delta^2)            (Chu Eq. 8.4.8)
        R_HV/(Hc) = (3/5) delta^2 Mw     (c,K -> 0)   (Chu Eq. 8.4.10)
    so rho_v = R_HV / R_VV = (3/5) delta^2 / (1 + (4/5) delta^2). Eliminating
    delta^2 gives R_VV (1 - (4/3) rho_v) = R_iso exactly. Equivalently, the
    per-molecule optics I_VV ~ abar^2 + (4/45) gamma^2, I_VH ~ (3/45) gamma^2
    give the same 4/3 = (4/45)/(3/45) (Kerker 1969, Ch. 10 Sec. 10.2; Berne &
    Pecora 2000) -- the two routes agree.

    Parameters
    ----------
    rho_v : float
        Vertical-incident depolarization ratio, 0 <= rho_v <= 3/4.

    Returns
    -------
    float
        Isotropic factor f in [0, 1]. f = 1 when rho_v = 0 (no anisotropy, no
        correction); f -> 0 at the depolarization limit rho_v = 3/4.

    Raises
    ------
    ValueError
        If rho_v is outside [0, 3/4].

    Notes
    -----
    This is the vertically-polarized-incident analog of the classical natural-
    light Cabannes factor (6 - 7 rho_u)/(6 + 6 rho_u); see
    cabannes_isotropic_factor_natural(). The two are NOT interchangeable, even
    at small anisotropy: with rho_u = 2 rho_v/(1 + rho_v) the natural-light
    factor removes (13/3) rho_v to first order against this function's
    (4/3) rho_v (a ratio of 3.25), because the unpolarized total it corrects
    already contains the horizontal component. Sources for the two forms:
    Kerker 1969 Ch. 9 Sec. 9.1c (p. 498) states the natural-light factor; Chu
    1991 Sec. 8.4.1.A the vertical-incident relations above. The anisotropic
    FRACTION removed is 1 - f = (4/3) rho_v.
    """
    if not (0.0 <= rho_v <= RHO_V_DEPOLARIZATION_LIMIT):
        raise ValueError(
            f"rho_v must be in [0, {RHO_V_DEPOLARIZATION_LIMIT}], got {rho_v!r}."
        )
    return 1.0 - (4.0 / 3.0) * rho_v


def cabannes_isotropic_factor_natural(rho_u: float) -> float:
    """Cabannes isotropic factor for UNPOLARIZED (natural) incident light.

    Definition (the classical Cabannes factor):
        f = (6 - 7 rho_u) / (6 + 6 rho_u)

    Multiply a total Rayleigh ratio measured with unpolarized incident light at
    90 degrees by this factor to recover the isotropic part:
        R_iso = R_total * (6 - 7 rho_u) / (6 + 6 rho_u).

    Provided for completeness and for reading older (natural-light) datasets;
    modern vertically-polarized instruments use cabannes_isotropic_factor().

    Parameters
    ----------
    rho_u : float
        Unpolarized-incident depolarization ratio, 0 <= rho_u <= 6/7.

    Returns
    -------
    float
        Isotropic factor f in [0, 1].

    Raises
    ------
    ValueError
        If rho_u is outside [0, 6/7].

    Notes
    -----
    The (6 - 7 rho_u)/(6 + 6 rho_u) form is Kerker 1969, Ch. 9 Sec. 9.1c (p. 498).
    Coumou, Mackor & Hijmans (1964); verified to reproduce Coumou's Table 3
    (benzene rho_u = 0.42 -> total/isotropic = 1/f = 2.78).
    """
    rho_u_limit = 6.0 / 7.0
    if not (0.0 <= rho_u <= rho_u_limit + 1e-12):
        raise ValueError(
            f"rho_u must be in [0, {rho_u_limit:.6g}] (= 6/7), got {rho_u!r}."
        )
    return (6.0 - 7.0 * rho_u) / (6.0 + 6.0 * rho_u)


def optical_anisotropy_squared(rho_v: float) -> float:
    """Optical-anisotropy parameter delta^2 from the vertical depolarization ratio.

    Definition (inverting Chu 1991 rho_v = (3/5) delta^2 / (1 + (4/5) delta^2)):
        delta^2 = 5 rho_v / (3 - 4 rho_v)

    delta^2 is the mean-square optical anisotropy in Chu's parametrization: 0 for
    an optically isotropic scatterer, growing without bound as rho_v -> 3/4.

    Parameters
    ----------
    rho_v : float
        Vertical-incident depolarization ratio, 0 <= rho_v < 3/4. (rho_v = 3/4 is
        excluded: delta^2 diverges there.)

    Returns
    -------
    float
        delta^2 (dimensionless), >= 0.

    Raises
    ------
    ValueError
        If rho_v is outside [0, 3/4).

    Notes
    -----
    This is Chu's delta^2; other texts use a differently normalized anisotropy
    (e.g. gamma^2 with the per-molecule I_VV ~ abar^2 + (4/45) gamma^2 form).
    Convert via the depolarization ratio, which is convention-independent, not by
    equating delta^2 and gamma^2 directly.
    """
    if not (0.0 <= rho_v < RHO_V_DEPOLARIZATION_LIMIT):
        raise ValueError(
            f"rho_v must be in [0, {RHO_V_DEPOLARIZATION_LIMIT}) for a finite "
            f"delta^2, got {rho_v!r}."
        )
    return 5.0 * rho_v / (3.0 - 4.0 * rho_v)


# ---------------------------------------------------------------------------
# Shape models -- diffusion coefficients of a rigid rod and of a sphere
# ---------------------------------------------------------------------------
#
# These map a particle's GEOMETRY to its diffusion coefficients (the forward
# direction). The depolarized dynamic analysis runs them BACKWARDS -- given the
# measured D_t and D_r, solve for the dimensions -- which is a model-dependent
# inverse problem and lives in analysis/depolarization.py. These forward formulas
# (and their algebraic inverses) are the only physics; the solver only calls them.
#
# Rigid circular cylinder (length L, diameter d, axial ratio p = L/d):
#   Tirado, Lopez Martinez & Garcia de la Torre, J. Chem. Phys. 81, 2047 (1984),
#   Eqs. (3),(5),(9),(10). The authors state the end-effect correction polynomials
#   as correct for approximately 2 < p < 30 (p. 2048); outside that range the
#   formulas are unsupported extrapolations.
#
# Sphere (radius R):
#   translational D_t = kT/(6 pi eta R)         (Stokes-Einstein; stokes_einstein_rh)
#   rotational    D_r = kT/(8 pi eta R^3)        (Stokes-Einstein-Debye; e.g. Balog
#                                                 et al., Nanoscale 7, 5991 (2015))

# Aspect-ratio (p = L/d) range over which the Tirado (1984) rod corrections are
# fitted. A documented validity bound, not a hard domain limit (the formulas
# evaluate for any p > 1); callers flag results outside it.
ROD_ASPECT_RATIO_MIN: float = 2.0
ROD_ASPECT_RATIO_MAX: float = 30.0


def rod_end_corrections(aspect_ratio_p: float) -> tuple:
    """Tirado (1984) end-effect corrections (nu_translational, delta_perp_rotational).

        nu      = 0.312 + 0.565/p - 0.100/p^2      (Eq. 9, translational)
        delta_perp = -0.662 + 0.917/p - 0.050/p^2  (Eq. 10, end-over-end rotational)

    Defined for p > 0; physically meaningful (and fitted) for 2 < p < 30. Returned
    as a pair so the rod diffusion functions and the inverse solver share one source.
    """
    p = aspect_ratio_p
    if not _is_positive_finite(p):
        raise ValueError(
            f"aspect ratio p must be a positive finite number, got {p!r}.")
    nu = 0.312 + 0.565 / p - 0.100 / p ** 2
    delta_perp = -0.662 + 0.917 / p - 0.050 / p ** 2
    return nu, delta_perp


def rod_translational_diffusion(length_m: float, diameter_m: float,
                                temperature_K: float, viscosity_Pa_s: float) -> float:
    """Translational diffusion coefficient D_t of a rigid cylinder, in m^2/s.

        D_t = kT / (3 pi eta L) * (ln p + nu),   p = L/d   (Tirado 1984 Eqs. 3, 9)

    Valid for 2 < p < 30 (rod_aspect_ratio_valid); evaluates outside but the
    correction is then an extrapolation.
    """
    _require_positive_lengths(length_m, diameter_m, temperature_K, viscosity_Pa_s)
    p = length_m / diameter_m
    nu, _ = rod_end_corrections(p)
    return (BOLTZMANN_K * temperature_K
            / (3.0 * math.pi * viscosity_Pa_s * length_m)) * (math.log(p) + nu)


def rod_rotational_diffusion(length_m: float, diameter_m: float,
                             temperature_K: float, viscosity_Pa_s: float) -> float:
    """End-over-end rotational diffusion coefficient D_r of a rigid cylinder, rad^2/s.

        D_r = 3 kT / (pi eta L^3) * (ln p + delta_perp),  p = L/d
        (Tirado 1984 Eqs. 5, 10)

    This is the rotation DDLS observes (the symmetry-axis spin is not seen).
    """
    _require_positive_lengths(length_m, diameter_m, temperature_K, viscosity_Pa_s)
    p = length_m / diameter_m
    _, delta_perp = rod_end_corrections(p)
    return (3.0 * BOLTZMANN_K * temperature_K
            / (math.pi * viscosity_Pa_s * length_m ** 3)) * (math.log(p) + delta_perp)


def rod_length_from_translational_diffusion(diffusion_coefficient_m2_per_s: float,
                                            aspect_ratio_p: float,
                                            temperature_K: float,
                                            viscosity_Pa_s: float) -> float:
    """Cylinder length L (m) from D_t at a KNOWN aspect ratio p (inverse of D_t).

        L = kT (ln p + nu(p)) / (3 pi eta D_t)

    The algebraic inverse of rod_translational_diffusion for fixed p. The depolarized
    rod inversion uses it to reduce the 2-D (L, d) solve to a 1-D root find in p.
    """
    if not _is_positive_finite(diffusion_coefficient_m2_per_s):
        raise ValueError(
            f"D_t must be a positive finite number, "
            f"got {diffusion_coefficient_m2_per_s!r}.")
    if not (_is_positive_finite(temperature_K) and _is_positive_finite(viscosity_Pa_s)):
        raise ValueError("temperature_K and viscosity_Pa_s must be positive finite "
                         "numbers.")
    nu, _ = rod_end_corrections(aspect_ratio_p)
    return (BOLTZMANN_K * temperature_K * (math.log(aspect_ratio_p) + nu)
            / (3.0 * math.pi * viscosity_Pa_s * diffusion_coefficient_m2_per_s))


def rod_aspect_ratio_valid(aspect_ratio_p: float) -> bool:
    """True if p = L/d is in the range Tirado (1984) state as valid, 2 < p < 30."""
    return ROD_ASPECT_RATIO_MIN < aspect_ratio_p < ROD_ASPECT_RATIO_MAX


def sphere_rotational_diffusion(radius_m: float, temperature_K: float,
                                viscosity_Pa_s: float) -> float:
    """Rotational diffusion coefficient of a sphere, in rad^2/s (Stokes-Einstein-Debye).

        D_r = kT / (8 pi eta R^3)

    The rotational analog of Stokes-Einstein. Used by the depolarized analysis as
    the simple (single-unknown) shape model for an anisotropic NEAR-spherical
    particle (Balog et al. 2015).
    """
    if not _is_positive_finite(radius_m):
        raise ValueError(f"radius_m must be a positive finite number, got {radius_m!r}.")
    if not (_is_positive_finite(temperature_K) and _is_positive_finite(viscosity_Pa_s)):
        raise ValueError("temperature_K and viscosity_Pa_s must be positive finite "
                         "numbers.")
    return BOLTZMANN_K * temperature_K / (8.0 * math.pi * viscosity_Pa_s * radius_m ** 3)


def sphere_radius_from_rotational_diffusion(diffusion_coefficient_rad2_per_s: float,
                                            temperature_K: float,
                                            viscosity_Pa_s: float) -> float:
    """Sphere radius (m) from the rotational diffusion coefficient.

        R = ( kT / (8 pi eta D_r) )^(1/3)

    Inverse of sphere_rotational_diffusion. For a true sphere this equals the
    Stokes (translational) radius; comparing the two is a sphericity check.
    """
    if not _is_positive_finite(diffusion_coefficient_rad2_per_s):
        raise ValueError(
            f"D_r must be a positive finite number, "
            f"got {diffusion_coefficient_rad2_per_s!r}.")
    if not (_is_positive_finite(temperature_K) and _is_positive_finite(viscosity_Pa_s)):
        raise ValueError("temperature_K and viscosity_Pa_s must be positive finite "
                         "numbers.")
    return (BOLTZMANN_K * temperature_K
            / (8.0 * math.pi * viscosity_Pa_s
               * diffusion_coefficient_rad2_per_s)) ** (1.0 / 3.0)


def _require_positive_lengths(length_m, diameter_m, temperature_K, viscosity_Pa_s):
    """Raise ValueError unless both lengths (m), the temperature (K) and the viscosity
    (Pa.s) are all positive finite numbers.

    The shared argument check of the rod and ellipsoid forward functions; despite its
    name it checks the temperature and viscosity as well as the two lengths (for an
    ellipsoid, the polar semi-axis and the equatorial radius).
    """
    if not (_is_positive_finite(length_m) and _is_positive_finite(diameter_m)):
        raise ValueError(
            f"length_m and diameter_m must be positive finite numbers, got "
            f"{length_m!r}, {diameter_m!r}.")
    if not (_is_positive_finite(temperature_K) and _is_positive_finite(viscosity_Pa_s)):
        raise ValueError("temperature_K and viscosity_Pa_s must be positive finite "
                         "numbers.")


# ---------------------------------------------------------------------------
# Ellipsoid of revolution (prolate/oblate) -- Perrin friction factors.
#
# Semi-axes: a = polar (symmetry-axis) semi-axis, b = equatorial radius. Axial
# ratio p = a/b (prolate p > 1, oblate p < 1, sphere p = 1). The Perrin
# expressions are naturally written in rho = b/a = 1/p; the equal-volume sphere
# radius is R0 = (a b^2)^(1/3). Callers work in p = a/b (parity with the rod);
# this module converts to rho internally.
#
# Perrin's dimensionless elliptic factor (Koenig 1975 Eqs. 6/7 with S0 = 2/a,
# aS = a*S; ln[(1+sqrt(1-rho^2))/rho] = artanh(sqrt(1-rho^2))):
#     prolate (rho<1):  aS = 2 artanh(sqrt(1-rho^2)) / sqrt(1-rho^2)
#     oblate  (rho>1):  aS = 2 atan (sqrt(rho^2-1)) / sqrt(rho^2-1)
#   aS -> 2 as rho -> 1 (sphere). Shared by BOTH friction factors below.
#
# Translational (Tanford 1961, Physical Chemistry of Macromolecules, Eqs.
#   19-14/19-15; Perrin 1936): f0 = 6 pi eta R0, f/f0 = 2/(rho^(2/3) aS), so
#     D_t = kT/f = kT / (6 pi eta R0 . 2/(rho^(2/3) aS)).
#   Reduces to Stokes-Einstein kT/(6 pi eta R) at a = b.
#
# Rotational -- end-over-end tumbling of the symmetry axis, the coefficient DDLS
#   observes (the spin about the symmetry axis is invisible). Koenig 1975
#   (Biopolymers 14, 2421, correcting Perrin 1934), friction about the equatorial
#   axis (his Eq. 9):
#     C2 = 4 C0 (1-rho^4) / {3 rho^2 [aS (2-rho^2) - 2]},  C0 = 8 pi eta a b^2
#     D_perp = kT/C2   (the Einstein relation applied to it; Koenig prints the
#                       friction coefficients only, no diffusion coefficient).
#   Koenig corrects a sign in Perrin's expression for tau_2, the orientational
#   relaxation time of the two equatorial axes (his Eq. 11, and Eqs. 13 and 15).
#   The quantities used here are not affected: C2 (his Eq. 9) and the relaxation of
#   the symmetry axis it governs, tau_1/tau_0 = C2/C0 (his Eq. 1), the tumbling DDLS
#   sees, were already right in Perrin; C2 is taken as Koenig restates it.
#   Reduces to kT/(8 pi eta R^3) (Stokes-Einstein-Debye) at a=b.
#
# Validity band: Koenig graphs the friction coefficients and relaxation times over
# 0.1 <= rho <= 10 (his Fig. 1, p. 2422: "for the range 0.1 <= rho <= 10"; symmetric,
# so 0.1 <= p <= 10). `ellipsoid_aspect_ratio_valid` tests that closed interval, so the
# two graphed endpoints themselves are inside it.

# Aspect-ratio (p = a/b) range over which Koenig (1975) graphs the ellipsoid
# friction factors. A documented validity bound, not a hard domain limit.
ELLIPSOID_ASPECT_RATIO_MIN: float = 0.1
ELLIPSOID_ASPECT_RATIO_MAX: float = 10.0


def ellipsoid_aspect_ratio_valid(aspect_ratio_p: float) -> bool:
    """True if p = a/b is inside Koenig's (1975) graphed range, 0.1 <= p <= 10.

    Closed at both ends, as his Fig. 1 (p. 2422) covers them: p = 0.1 and p = 10 read
    True.
    """
    return ELLIPSOID_ASPECT_RATIO_MIN <= aspect_ratio_p <= ELLIPSOID_ASPECT_RATIO_MAX


def _perrin_elliptic_aS(rho: float) -> float:
    """Perrin's dimensionless elliptic factor aS(rho) (= a*S; Koenig 1975 Eqs. 6/7).

        prolate (rho<1):  aS = 2 artanh(sqrt(1-rho^2)) / sqrt(1-rho^2)
        oblate  (rho>1):  aS = 2 atan (sqrt(rho^2-1)) / sqrt(rho^2-1)

    rho = b/a (equatorial/polar). Shared by the ellipsoid translational and
    rotational friction. Tends to 2 as rho -> 1 (sphere); the exact sphere is
    guarded (the closed forms are 0/0 there).
    """
    if not _is_positive_finite(rho):
        raise ValueError(
            f"axial ratio rho = b/a must be a positive finite number, got {rho!r}.")
    if abs(rho - 1.0) < 1e-9:
        return 2.0
    if rho < 1.0:                                   # prolate
        s = math.sqrt(1.0 - rho * rho)
        return 2.0 * math.atanh(s) / s
    s = math.sqrt(rho * rho - 1.0)                  # oblate
    return 2.0 * math.atan(s) / s


def _ellipsoid_f_ratio(rho: float) -> float:
    """Perrin translational friction ratio f/f0 = 2/(rho^(2/3) aS) of an ellipsoid of
    revolution (rho = b/a); 1 at the sphere (rho = 1). Shared by the forward D_t
    (ellipsoid_translational_diffusion) and its size inverse
    (ellipsoid_semi_axes_from_translational_diffusion) so the two stay EXACT inverses --
    a single edit to the friction form can never desynchronize them.
    """
    if abs(rho - 1.0) < 1e-9:
        return 1.0                                  # sphere: f = f0
    return 2.0 / (rho ** (2.0 / 3.0) * _perrin_elliptic_aS(rho))


def ellipsoid_translational_diffusion(polar_semi_axis_m: float,
                                      equatorial_radius_m: float,
                                      temperature_K: float,
                                      viscosity_Pa_s: float) -> float:
    """Translational diffusion coefficient D_t of an ellipsoid of revolution, m^2/s.

        D_t = kT / f,   f = 6 pi eta R0 . (f/f0),   R0 = (a b^2)^(1/3)
        f/f0 = 2 / (rho^(2/3) aS),   rho = b/a       (Tanford 1961 Eqs. 19-14/19-15)

    a = polar semi-axis, b = equatorial radius. Reduces to Stokes-Einstein
    kT/(6 pi eta R) at a = b (sphere).
    """
    a, b = polar_semi_axis_m, equatorial_radius_m
    _require_positive_lengths(a, b, temperature_K, viscosity_Pa_s)
    rho = b / a
    r0_m = (a * b * b) ** (1.0 / 3.0)
    f0 = 6.0 * math.pi * viscosity_Pa_s * r0_m
    return BOLTZMANN_K * temperature_K / (f0 * _ellipsoid_f_ratio(rho))


def ellipsoid_rotational_diffusion(polar_semi_axis_m: float,
                                   equatorial_radius_m: float,
                                   temperature_K: float,
                                   viscosity_Pa_s: float) -> float:
    """End-over-end rotational diffusion coefficient D_perp of an ellipsoid, rad^2/s.

        D_perp = kT / C2,   C0 = 8 pi eta a b^2,   rho = b/a
        C2 = 4 C0 (1 - rho^4) / {3 rho^2 [aS (2 - rho^2) - 2]}
        (C2: Perrin 1934, as Koenig 1975 Eq. 9 restates it; D_perp = kT/C2 is the
        Einstein relation applied to it, which Koenig does not print)

    This is the tumbling of the symmetry axis -- the rotation DDLS observes (the
    spin about the symmetry axis is not seen). Reduces to the sphere value
    kT/(8 pi eta R^3) at a = b. Near rho = 1 the closed form is 0/0 (both the
    numerator 1-rho^4 and the bracket vanish); the sphere value is used for
    |rho - 1| < 1e-4. That cutoff is this program's choice, wider than the 1e-9 of
    `_perrin_elliptic_aS` and `_ellipsoid_f_ratio`, and it costs little either side:
    C2/C0 - 1 is about -0.2 (rho - 1) near the sphere, so inside the cutoff the
    sphere value is within about 2e-5 of the exact C2, and just outside it the
    closed form's cancellation error is about 1e-12 relative (at most 2e-12).
    """
    a, b = polar_semi_axis_m, equatorial_radius_m
    _require_positive_lengths(a, b, temperature_K, viscosity_Pa_s)
    rho = b / a
    c0 = 8.0 * math.pi * viscosity_Pa_s * a * b * b
    if abs(rho - 1.0) < 1e-4:
        c2 = c0                                     # sphere limit (avoids the 0/0)
    else:
        a_s = _perrin_elliptic_aS(rho)
        c2 = (4.0 * c0 * (1.0 - rho ** 4)
              / (3.0 * rho * rho * (a_s * (2.0 - rho * rho) - 2.0)))
    return BOLTZMANN_K * temperature_K / c2


def ellipsoid_semi_axes_from_translational_diffusion(
        diffusion_coefficient_m2_per_s: float, aspect_ratio_p: float,
        temperature_K: float, viscosity_Pa_s: float) -> tuple:
    """Semi-axes (a, b) in m from D_t at a KNOWN axial ratio p = a/b.

    Inverse of ellipsoid_translational_diffusion for fixed p: D_t fixes the total
    friction f = kT/D_t, hence the equal-volume-sphere radius R0 = f/(6 pi eta .
    f/f0); then a = R0 p^(2/3), b = R0 p^(-1/3) (so a/b = p, a b^2 = R0^3). The
    depolarized ellipsoid inversion uses it to reduce the 2-D (a, b) solve to a
    1-D root find in p.
    """
    if not _is_positive_finite(diffusion_coefficient_m2_per_s):
        raise ValueError(
            f"D_t must be a positive finite number, "
            f"got {diffusion_coefficient_m2_per_s!r}.")
    if not _is_positive_finite(aspect_ratio_p):
        raise ValueError(
            f"aspect ratio p must be a positive finite number, got {aspect_ratio_p!r}.")
    if not (_is_positive_finite(temperature_K) and _is_positive_finite(viscosity_Pa_s)):
        raise ValueError("temperature_K and viscosity_Pa_s must be positive finite "
                         "numbers.")
    rho = 1.0 / aspect_ratio_p
    f = BOLTZMANN_K * temperature_K / diffusion_coefficient_m2_per_s
    r0_m = f / (6.0 * math.pi * viscosity_Pa_s * _ellipsoid_f_ratio(rho))
    return (r0_m * aspect_ratio_p ** (2.0 / 3.0),
            r0_m * aspect_ratio_p ** (-1.0 / 3.0))
