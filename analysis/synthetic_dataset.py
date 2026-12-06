"""
analysis/synthetic_dataset.py
=============================

Synthetic light-scattering **dataset** generation: the reusable engine behind
both the developer test-data generator and the in-app *Utilities ▸ Synthetic data*
generator.

What lives here
---------------
* **Forward models** (pure): the same optical-constant / Rayleigh / Zimm physics
  the analysis code uses, run *forwards* (parameters → intensities/correlograms),
  so that loading and analyzing the output recovers the ground truth.
* **Builders** (pure): assemble the artifacts the GUI offers — a single
  correlogram (delegated to :func:`analysis.utilities.generate_synthetic_correlogram`),
  a multi-angle DLS set, an SLS intensity set (a full Zimm grid or a single-angle
  / single-concentration slice), and a count-rate trace — each returned as a plain
  data object, never written or plotted here.

The writers that turn a built artifact into a *loadable instrument file*, and the
orchestrators that regenerate a whole ``test-data/Synthetic`` folder, live in
:mod:`exporting.instrument_files`: this module performs no file I/O.

Deliberately **no plotting**. The analytic SLS-side forward models -- the Zimm and
Berry ordinates, the sphere / coil / ellipsoid form factors, the Rayleigh and RDG sphere
intensities behind the composition reweighting, the depolarization closed forms -- are **transcribed
here rather than imported from the analysis engine**, so a generate → analyze round trip
checks the engine's version of each against an independent one. Everything else is
SHARED with the engine, so an error in it cancels in the round trip, which therefore
does not check it:

* from :mod:`physics.constants`: the scattering vector q, the optical constant K, the
  toluene Rayleigh ratio behind the calibration, Stokes–Einstein (D and Rh), the optical
  wavevector, and the rod, ellipsoid and sphere translational and rotational diffusion
  coefficients with the rod's validity range;
* every DLS correlogram, through :func:`analysis.utilities.generate_synthetic_correlogram`,
  which uses those same q and Stokes–Einstein functions and draws its per-channel noise
  with :mod:`analysis.dls.channel_noise`, the module the DLS fits weight by;
* from :mod:`analysis.form_factor`: the sphere and Debye series-switch thresholds, and
  the Mie and core-shell form factors and the core-shell contrast-weighted Rg, where a
  second implementation would add bugs rather than catch them (each import site says
  why); and :mod:`analysis.mie` for the Mie sphere intensity;
* the solvent library's values: water's index and viscosity through
  :func:`core.sample.library_value` (the defaults below) and the toluene standard's index
  through :func:`physics.solvents.toluene_standard_index` (`CalibrationSpec`), the lookups
  the analysis composes and the calibration panel proposes, so a set drawn at them recovers
  its planted truth whatever the library holds.

This module never analyzes its own output: the round trip is run by loading and
analyzing what it builds. Preview figures are drawn by the plotting layer from the GUI.

Seeding convention (every builder): one caller-supplied ``seed`` fans out into
independent streams by ADDITIVE offsets in disjoint bands, so that adding an angle,
a concentration or a blank later never moves the noise of anything already built --
    + round(100 * angle_deg)                 per-angle correlogram (0 .. 18 000); the matched
                                             traces of with_intensity_matched_traces too
    + 500 000                                the second run of a pair (VH; the blank) --
                                             also the SLS blank's own noise draw, which
                                             `blank_seed` overrides outright (+ r for
                                             run r of an SLS replicate set)
    + 1 000 000 000 + k * 100 000            per-concentration correlograms, k = µg/mL;
                                             the SLS intensities at k too, + r for run r
                                             of a replicate set (r = 0 a single set's own)
    + 2 000 000 000 + k * 100 000            per-concentration matched traces
    + 30 000                                 the calibrant trace
    + 3 000 000 000 + k * 100 000            replicate k of a repeat set
    + 4 000 000 000 + round(100 * angle_deg) build_multi_angle_dls's per-angle count-rate
                                             trace -- never the correlogram's bare offset:
                                             both draws begin with standard_normal, so each
                                             trace's noise would repeat its correlogram's
and the batch writers (:mod:`exporting.instrument_files`) draw one seed per RUN from a
profile-seeded stream (never the literal profile seed for every run).

The default constants describe the canonical test system (PEG in water, calibrated
against a toluene VU standard at 532 nm). They are defaults only: every builder
takes the physical parameters explicitly, so the in-app generator drives them from
user input and nothing system-specific is baked into a generated artifact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.data_models import KCPS_TO_CPS
from core.sample import library_value
from physics import constants as phys
from physics import solvents as _solvents
# The switch constants only -- a threshold, not a formula, so the models below stay
# independent transcriptions while the P > 1 cancellation window is closed everywhere.
from analysis.form_factor import _DEBYE_SERIES_X_MAX, _SPHERE_SERIES_U_MAX
from analysis.utilities import (
    SyntheticPopulation, SyntheticCorrelogramResult,
    draw_seed, generate_synthetic_correlogram, require_noise_level,
)


# ===========================================================================
# Default test-data system (PEG in water vs a toluene VU standard at 532 nm)
# ===========================================================================
DEFAULT_WAVELENGTH_NM = 532.0
DEFAULT_TEMPERATURE_C = 25.0
DEFAULT_TEMPERATURE_K = 298.15
# The canonical test system's water: the solvent library's index and viscosity at the
# default condition, read through the lookup a measurement composes with
# (`core.sample.library_value`), never typed. A solvent the library carries takes both
# values from it always, so a set drawn at these is analysed at these and recovers its
# planted truth. They are also the builders' default arguments and the fallback for a
# solvent the library does not carry when the caller gives no values. The toluene
# standard's index is the library's at each spec's own condition (`CalibrationSpec`).
DEFAULT_N_SOLVENT = library_value('solvent_refractive_index', 'water', DEFAULT_TEMPERATURE_K,
                                  DEFAULT_WAVELENGTH_NM).value
DEFAULT_VISCOSITY_PA_S = library_value('viscosity_Pa_s', 'water', DEFAULT_TEMPERATURE_K).value
DEFAULT_VISCOSITY_CP = DEFAULT_VISCOSITY_PA_S * 1.0e3
DEFAULT_GEOMETRY = 'VU'                     # VU: vertical laser, no analyzer
DEFAULT_DN_DC = 0.135
DEFAULT_CALIBRANT_INTENSITY = 1.0e5        # toluene count rate at 90° (a.u.)
DEFAULT_SOLVENT_INTENSITY_90 = 6000.0      # water baseline at 90° (a.u.)
DEFAULT_KD_ML_G = 30.0                      # diffusion interaction kD (good solvent)

# Angle / concentration grids for the full test set.
DEFAULT_SLS_ANGLES = [35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145]
DEFAULT_DLS_ANGLES = [35, 50, 65, 80, 95, 110, 125, 140]
DEFAULT_SLS_CONCS_MG = [0.0, 0.2, 0.4, 0.6, 1.0, 1.4]    # mg/mL; the 0.0 is the ref

# Homologous Mw series for the full test set (Mw g/mol, Rg nm, Rh nm, A2 mol mL/g^2).
DEFAULT_SERIES = {
    'PEG 100k': dict(mw=1.0e5, rg=14.0, rh=9.5, a2=1.5e-4),
    'PEG 300k': dict(mw=3.0e5, rg=27.0, rh=18.0, a2=1.2e-4),
    'PEG 1M':   dict(mw=1.0e6, rg=55.0, rh=37.0, a2=9.5e-5),
    'PEG 3M':   dict(mw=3.0e6, rg=105.0, rh=70.0, a2=7.0e-5),
}
DEFAULT_DLS_CONCS_MG = {'PEG 1M': [0.2, 0.6, 1.4]}      # one sample gets a c-series
DEFAULT_DLS_SINGLE_MG = 0.6                              # the rest: one concentration

# The one series re-emitted in Brookhaven's SECOND SLS layout (single angular scan +
# its blank), so the corpus exercises `BrookhavenSLSScanParser` end to end. PEG 1M
# because Rg = 55 nm gives a scan with real angular dependence to fit; the
# concentration is one of DEFAULT_SLS_CONCS_MG so the column already exists and no
# extra random draw is taken.
DEFAULT_SLS_SCAN_SERIES = 'PEG 1M'
DEFAULT_SLS_SCAN_MG = 0.6

# Noise/realism profiles for the full test set.
PROFILES = {
    'Synthetic Clean': dict(corr_noise=0.005, sls_noise=0.005, trace_cv=0.03,
                            drift=0.0, spikes=0, seed=11),
    'Synthetic Messy': dict(corr_noise=0.030, sls_noise=0.025, trace_cv=0.06,
                            drift=0.12, spikes=4, seed=29),
}


# ===========================================================================
# Calibration specification
# ===========================================================================
@dataclass
class CalibrationSpec:
    """The SLS calibration used to scale generated excess intensities.

    ``k_c`` (= R_standard / I_calibrant) maps an intensity to a Rayleigh ratio,
    exactly as the analysis calibration does in reverse. ``include_in_files``
    controls only whether the *written* Brookhaven file carries calibration
    metadata: with it on (the default) the file documents the standard + constant,
    so a user who enters the matching calibrant gets an absolute Mw; with it off
    the file omits that metadata, so an analysis run is flagged uncalibrated
    (arbitrary-scale Mw). Either way the intensities themselves are generated with
    the same ``k_c`` — "uncalibrated" is a property of how the data is *used*, not
    of the numbers.

    ``n_standard``, the toluene standard's refractive index, is by default the solvent
    library's at THIS spec's wavelength and temperature, extrapolated outside toluene's
    validity box: `physics.solvents.toluene_standard_index`, the lookup the calibration
    panel proposes from, so an injected calibrated set carries exactly the index the
    panel would propose there. A caller may name its own. ``n_standard_source`` records
    which, 'library' or 'user', in the calibration panel's own words, because provenance
    is a stored tag and never an inference from the value
    (`app.calibration.CalibrationState`).
    """
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM
    temperature_C: float = DEFAULT_TEMPERATURE_C
    geometry: str = DEFAULT_GEOMETRY
    n_standard: Optional[float] = None
    calibrant_intensity: float = DEFAULT_CALIBRANT_INTENSITY
    include_in_files: bool = True
    n_standard_source: str = field(init=False, default='user')

    def __post_init__(self) -> None:
        if self.n_standard is None:
            form = _solvents.toluene_standard_index(self.wavelength_nm, self.temperature_C)
            if form.value is None:
                raise ValueError(
                    f"The solvent library gives no toluene refractive index at "
                    f"{self.wavelength_nm!r} nm / {self.temperature_C!r} C for the "
                    f"calibration standard; pass n_standard.")
            self.n_standard = form.value
            self.n_standard_source = 'library'

    def rayleigh(self) -> float:
        """Rayleigh ratio of the toluene standard (cm^-1) for this geometry."""
        return phys.rayleigh_ratio_toluene(
            self.wavelength_nm, self.temperature_C, geometry=self.geometry)

    def k_c(self) -> float:
        """Calibration constant k_c = R_standard / I_calibrant."""
        return self.rayleigh() / self.calibrant_intensity


# ===========================================================================
# SLS noise profiles over angle
# ===========================================================================
@dataclass(frozen=True)
class SLSNoiseProfile:
    """The shape over angle of an SLS set's relative intensity scatter.

    A generated SLS point's intensity is drawn as I (1 + noise_level f z), z a standard
    normal draw and f this profile's factor at the point's angle (`factors`). The shape is a
    relative standard deviation at each of ``angles_deg``, in any one unit since only its
    ratios are read, taken log-linear in angle between those angles and held at the end
    values outside them; the factors are scaled to a median of 1 over the set's own angles,
    so ``noise_level`` stays the set's median relative scatter whatever the shape. A profile
    with no angles is flat, f = 1 at every angle: equal relative scatter, the generator's
    default. ``provenance`` says where the shape comes from, for the set's ground truth.
    """
    name: str
    angles_deg: Tuple[float, ...] = ()
    relative_sd: Tuple[float, ...] = ()
    provenance: str = ''

    def __post_init__(self) -> None:
        a = np.asarray(self.angles_deg, dtype=float)
        s = np.asarray(self.relative_sd, dtype=float)
        if not (a.ndim == 1 and a.shape == s.shape and np.all(np.isfinite(a))
                and np.all(np.diff(a) > 0) and np.all(np.isfinite(s)) and np.all(s > 0)):
            raise ValueError(
                f"noise profile {self.name!r} needs one positive finite relative standard "
                f"deviation per angle, at strictly increasing finite angles; got angles "
                f"{self.angles_deg!r} and relative SDs {self.relative_sd!r}.")

    def factors(self, angles_deg) -> np.ndarray:
        """Each of ``angles_deg``'s multiplier on a set's noise level: the shape at that
        angle over its median across ``angles_deg``; 1 everywhere for a flat profile."""
        angles = np.asarray(angles_deg, dtype=float)
        if len(self.angles_deg) == 0:
            return np.ones(angles.shape)
        shape = np.exp(np.interp(angles, np.asarray(self.angles_deg, dtype=float),
                                 np.log(np.asarray(self.relative_sd, dtype=float))))
        return shape / np.median(shape)


#: The run-to-run scatter of the mean count rate over angle in the bundled latex
#: multi-angle set (test-data/Real/ALV/Latex NPs (multi-angle), ten runs of eight angles):
#: at each angle, the sample standard deviation over the mean of the ten runs' recorded
#: mean count rates, in percent, measured from the files. A measured shape of that one set,
#: one sample on one instrument, never an instrument or vendor constant. The instrument is a
#: SMALS; "ALV" in this name and in the folder's is the files' format (ALV `.ASC`), not the
#: instrument that measured them.
ALV_LATEX_REPLICATE_SCATTER = SLSNoiseProfile(
    name='Bundled latex replicates',
    angles_deg=(44.0, 50.0, 64.0, 81.0, 99.0, 117.0, 134.0, 147.0),
    relative_sd=(4.47, 1.76, 1.06, 0.54, 0.38, 0.48, 0.25, 0.33),
    provenance=('the run-to-run coefficient of variation of the mean count rate at each '
                'angle over the ten runs of the bundled latex multi-angle set, a '
                'measured shape of that one set, not an instrument constant'))

#: The SLS noise profiles a generated set may take, by name: equal relative scatter at every
#: angle, the default, and the bundled latex set's measured shape.
SLS_NOISE_PROFILES: Dict[str, SLSNoiseProfile] = {
    'flat': SLSNoiseProfile('flat', provenance='equal relative scatter at every angle'),
    ALV_LATEX_REPLICATE_SCATTER.name: ALV_LATEX_REPLICATE_SCATTER,
}


def sls_noise_profile(profile=None) -> SLSNoiseProfile:
    """The noise profile ``profile`` names: a key of `SLS_NOISE_PROFILES`, an
    `SLSNoiseProfile` as given, or the flat profile for None."""
    if profile is None:
        return SLS_NOISE_PROFILES['flat']
    if isinstance(profile, SLSNoiseProfile):
        return profile
    if profile not in SLS_NOISE_PROFILES:
        raise ValueError(f"no SLS noise profile is named {profile!r}; the presets are "
                         f"{sorted(SLS_NOISE_PROFILES)}.")
    return SLS_NOISE_PROFILES[profile]


# ===========================================================================
# Forward models (pure)
# ===========================================================================
def solvent_intensity(angle_deg: float, i_ref_90: float) -> float:
    """Isotropic solvent baseline: I ∝ 1/sin θ (constant scattering volume × 1/sinθ)."""
    return i_ref_90 / math.sin(math.radians(angle_deg))


def _form_factor_P(model: str, q_nm_inv: float, rg_nm: float,
                   ellipsoid_axial_ratio: float = 1.0, *,
                   m: Optional[float] = None, wavelength_nm: Optional[float] = None,
                   n_solvent: Optional[float] = None,
                   r_core_nm: Optional[float] = None, r_outer_nm: Optional[float] = None,
                   m1: Optional[float] = None, m2: Optional[float] = None) -> float:
    """Single-particle form factor P(q), parameterized by Rg (sphere/coil are closed-form;
    the ellipsoid orientation average is evaluated numerically -- see below).

    The analytic models are deliberately inlined here (NOT imported from analysis.form_factor)
    so the generate->analyze round trip stays an independent check — the same convention the
    Cabannes/DDLS forward models follow. 'sphere' forms the geometric radius R = Rg·sqrt(5/3)
    and u = qR; 'debye' uses x = (q Rg)². 'ellipsoid' averages the sphere amplitude over
    orientation (Pedersen Eq. 61) with axial ratio `ellipsoid_axial_ratio` (eps =
    polar/equatorial), using an INDEPENDENT trapezoid rule in alpha (the engine uses
    Gauss-Legendre in u), so this stays a genuine cross-check. Series limits guard 0/0.

    'mie' (full Mie, needs the relative index `m` = n_solute/n_solvent + the optics) is the ONE
    model that does NOT inline an independent copy: a second hand-rolled Mie solver would be far
    more likely to introduce a bug than to catch one, so this uses the engine's own solver,
    analysis.mie via analysis.form_factor.mie_P. A Mie round trip therefore checks the fit, not
    the solver, whose correctness rests on its cross-check against two independent Mie codes,
    miepython and PyMieScatt, which the program does not ship.

    'core_shell' (coated sphere, needs the two radii `r_core_nm`/`r_outer_nm` and contrasts
    `m1`/`m2` + the optics) follows the SAME reasoned deviation as Mie -- it reuses the vendored
    Aden-Kerker/BHCOAT solver via analysis.form_factor.core_shell_P rather than a second inlined
    copy, so its round trip likewise checks the fit and not the solver. `rg_nm` is ignored for
    this model (the coated P(q) is set by the two radii, not a single Rg).
    """
    if model == 'sphere':
        u = q_nm_inv * rg_nm * math.sqrt(5.0 / 3.0)
        if abs(u) < _SPHERE_SERIES_U_MAX:
            u2 = u * u
            return 1.0 - u2 / 5.0 + 3.0 * u2 * u2 / 175.0
        return (3.0 * (math.sin(u) - u * math.cos(u)) / u ** 3) ** 2
    if model == 'debye':
        x = (q_nm_inv * rg_nm) ** 2
        if abs(x) < _DEBYE_SERIES_X_MAX:
            return 1.0 - x / 3.0 + x * x / 12.0
        return (2.0 / x ** 2) * (math.exp(-x) - 1.0 + x)
    if model == 'ellipsoid':
        eps = ellipsoid_axial_ratio
        R = rg_nm * math.sqrt(5.0 / (2.0 + eps * eps))       # equatorial radius
        alpha = np.linspace(0.0, math.pi / 2.0, 257)
        r = R * np.sqrt(np.sin(alpha) ** 2 + eps * eps * np.cos(alpha) ** 2)
        u = q_nm_inv * r
        small = np.abs(u) < _SPHERE_SERIES_U_MAX
        u_safe = np.where(small, 1.0, u)
        F2 = np.where(small, 1.0 - u ** 2 / 5.0 + 3.0 * u ** 4 / 175.0,
                      (3.0 * (np.sin(u_safe) - u_safe * np.cos(u_safe)) / u_safe ** 3) ** 2)
        return float(np.trapezoid(F2 * np.sin(alpha), alpha))
    if model == 'mie':
        if m is None or wavelength_nm is None or n_solvent is None:
            raise ValueError("form_factor_model='mie' needs m, wavelength_nm, and n_solvent.")
        from analysis.form_factor import mie_P
        return float(mie_P(np.array([q_nm_inv]), rg_nm, m,
                           wavelength_nm=wavelength_nm, n_medium=n_solvent)[0])
    if model == 'core_shell':
        if (r_core_nm is None or r_outer_nm is None or m1 is None or m2 is None
                or wavelength_nm is None or n_solvent is None):
            raise ValueError("form_factor_model='core_shell' needs r_core_nm, r_outer_nm, "
                             "m1, m2, wavelength_nm, and n_solvent.")
        from analysis.form_factor import core_shell_P
        return float(core_shell_P(np.array([q_nm_inv]), r_core_nm, r_outer_nm, m1, m2,
                                  wavelength_nm=wavelength_nm, n_medium=n_solvent)[0])
    raise ValueError(
        f"form_factor_model must be 'sphere', 'debye', 'ellipsoid', 'mie', or 'core_shell', "
        f"got {model!r}.")


def excess_rayleigh(angle_deg: float, c_g_per_mL: float, mw: float, rg_nm: float,
                    a2_mol_mL_per_g2: float, *, wavelength_nm: float,
                    n_solvent: float, dn_dc: float,
                    form_factor_model: str = 'guinier',
                    ellipsoid_axial_ratio: float = 1.0,
                    m: Optional[float] = None,
                    r_core_nm: Optional[float] = None, r_outer_nm: Optional[float] = None,
                    m1: Optional[float] = None, m2: Optional[float] = None,
                    concentration_form: str = 'first-order') -> float:
    """Excess Rayleigh ratio ΔR (cm^-1) from the Zimm equation, run forwards.

    `form_factor_model` selects the angular dependence:

      - 'guinier' (default): the small-qRg Zimm expansion
            Kc/ΔR = (1/Mw)(1 + q² Rg²/3) + 2 A2 c
        (valid only at small qRg).
      - 'sphere' / 'debye' / 'ellipsoid' / 'mie': the FULL form factor
            Kc/ΔR = 1/(Mw · P(q; Rg)) + 2 A2 c
        so the set carries genuine large-qRg curvature the form-factor fit recovers
        (and Zimm/Berry do not). ⇒ ΔR = K c / (that ordinate). `ellipsoid_axial_ratio`
        (eps = polar/equatorial) is used only for 'ellipsoid'; `m` (= n_solute/n_solvent, the
        relative index) is REQUIRED only for 'mie' and emits genuine large-x Mie curvature.

    `concentration_form` selects how the concentration enters:

      - 'first-order' (default): the two forms above, first order in c. This is also
        Berry's own form (Berry 1966, p. 4552: Kc/R = [M P]^-1 (1 + 2 Γ2 P c) with
        Γ2 = A2 M, the bracket of Q and ∂P/∂c taken as unity), which multiplies out to
        1/(Mw P) + 2 A2 c exactly -- so it needs no value of its own.
      - 'bilinear-squared': a planted truth whose square root is EXACTLY bilinear in q² and
        c, the product of Berry's two first-order square-root lines,
            sqrt(Kc/ΔR) = (1 + q² Rg²/6)(1 + A2 Mw c) / sqrt(Mw),
        so it carries the q²c cross term (+ b'd'/a' in the Berry coefficients). It defines
        its own angular factor, so it takes `form_factor_model='guinier'` only. It is a
        test truth for the four-column Berry fit, not a physical model: Berry's own form
        gives the cross term the opposite sign.
    """
    if concentration_form not in ('first-order', 'bilinear-squared'):
        raise ValueError(
            f"concentration_form must be 'first-order' or 'bilinear-squared', "
            f"got {concentration_form!r}.")
    if concentration_form == 'bilinear-squared' and form_factor_model != 'guinier':
        raise ValueError(
            "concentration_form='bilinear-squared' defines its own angular factor, so it "
            f"takes form_factor_model='guinier' only, got {form_factor_model!r}.")
    q = phys.scattering_vector_q(angle_deg, wavelength_nm, n_solvent)   # nm^-1
    K = phys.optical_constant_K(n_solvent, dn_dc, wavelength_nm)
    if concentration_form == 'bilinear-squared':
        root = ((1.0 + q * q * rg_nm * rg_nm / 6.0)
                * (1.0 + a2_mol_mL_per_g2 * mw * c_g_per_mL) / math.sqrt(mw))
        return K * c_g_per_mL / (root * root)
    if form_factor_model == 'guinier':
        inv_P_term = (1.0 / mw) * (1.0 + q * q * rg_nm * rg_nm / 3.0)
    else:
        inv_P_term = 1.0 / (mw * _form_factor_P(form_factor_model, q, rg_nm,
                                                ellipsoid_axial_ratio, m=m,
                                                wavelength_nm=wavelength_nm,
                                                n_solvent=n_solvent,
                                                r_core_nm=r_core_nm, r_outer_nm=r_outer_nm,
                                                m1=m1, m2=m2))
    ordinate = inv_P_term + 2.0 * a2_mol_mL_per_g2 * c_g_per_mL
    return K * c_g_per_mL / ordinate


def sample_intensity(angle_deg: float, c_g_per_mL: float, mw: float, rg_nm: float,
                     a2_mol_mL_per_g2: float, *, wavelength_nm: float,
                     n_solvent: float, dn_dc: float, k_c: float, n_standard: float,
                     i_ref_90: float, form_factor_model: str = 'guinier',
                     ellipsoid_axial_ratio: float = 1.0,
                     m: Optional[float] = None,
                     r_core_nm: Optional[float] = None, r_outer_nm: Optional[float] = None,
                     m1: Optional[float] = None, m2: Optional[float] = None,
                     concentration_form: str = 'first-order') -> float:
    """Measured intensity = solvent baseline + the excess from ΔR, un-calibrated.

    Inverts the analysis path ΔR = k_c · sinθ · (I_sample − I_solvent) · (n/n_std)²,
    so the program recovers ΔR (and hence Mw/Rg/A2) from the generated intensity.
    `form_factor_model` (+ `ellipsoid_axial_ratio` / `m` / the core-shell radii+contrasts) and
    `concentration_form` are passed to `excess_rayleigh`.
    """
    base = solvent_intensity(angle_deg, i_ref_90)
    if c_g_per_mL == 0:
        return base
    dR = excess_rayleigh(angle_deg, c_g_per_mL, mw, rg_nm, a2_mol_mL_per_g2,
                         wavelength_nm=wavelength_nm, n_solvent=n_solvent, dn_dc=dn_dc,
                         form_factor_model=form_factor_model,
                         ellipsoid_axial_ratio=ellipsoid_axial_ratio, m=m,
                         r_core_nm=r_core_nm, r_outer_nm=r_outer_nm, m1=m1, m2=m2,
                         concentration_form=concentration_form)
    s = math.sin(math.radians(angle_deg))
    return base + dR / (k_c * s * (n_solvent / n_standard) ** 2)


def rh_at_concentration(rh0_nm: float, c_g_per_mL: float,
                        kd_mL_g: float = DEFAULT_KD_ML_G) -> float:
    """Apparent Rh shrinking with concentration: D(c)=D0(1+kD c) ⇒ Rh = Rh0/(1+kD c)."""
    return rh0_nm / (1.0 + kd_mL_g * c_g_per_mL)


def _sphere_i1_inline(model: str, r_nm: float, q_nm_inv: float, *,
                      wavelength_nm: Optional[float] = None,
                      n_solvent: Optional[float] = None,
                      m: Optional[float] = None) -> float:
    """Relative per-particle sphere scattering I1(R, q), the forward direction of the
    intensity-to-composition reweighting `analysis.optical_model.reweight_distribution`
    performs. The analytic models are inlined here (NOT imported from analysis.optical_model)
    so the generate->reweight->recover round trip stays an independent check.
    'rayleigh': I1 ∝ R^6; 'rdg': I1 ∝ R^6 P(qR). Series limit guards the 0/0.

    'mie' (needs wavelength/n_solvent/m) is the exception that does NOT inline an independent
    copy -- a second Mie solver would be more likely to add a bug than catch one, so it uses
    the engine's analysis.mie directly (|S1(x, m, theta)|^2), and a Mie round trip checks the
    reweighting, not the solver."""
    r6 = r_nm ** 6
    if model == 'rayleigh':
        return r6
    if model == 'rdg':
        u = q_nm_inv * r_nm
        if abs(u) < _SPHERE_SERIES_U_MAX:
            P = 1.0 - u * u / 5.0 + 3.0 * u * u * u * u / 175.0
        else:
            P = (3.0 * (math.sin(u) - u * math.cos(u)) / u ** 3) ** 2
        return r6 * P
    if model == 'mie':
        if m is None or wavelength_nm is None or n_solvent is None:
            raise ValueError("sphere model 'mie' needs wavelength_nm, n_solvent, and m.")
        from analysis import mie
        k = phys.optical_wavevector_k(wavelength_nm, n_solvent)   # nm^-1
        x = k * r_nm
        sin_half = min(1.0, max(0.0, q_nm_inv / (2.0 * k)))
        cos_theta = 1.0 - 2.0 * sin_half * sin_half
        return float(mie.mie_phase_vv(x, m, cos_theta))
    raise ValueError(f"sphere model must be 'rayleigh', 'rdg', or 'mie', got {model!r}.")


def intensity_populations_from_composition(
    specs: Sequence[Tuple[float, float]], weighting: str, *,
    angle_deg: float, wavelength_nm: float, n_solvent: float,
    model: str = 'rayleigh', m: Optional[float] = None) -> List[SyntheticPopulation]:
    """Forward-model INTENSITY-weighted populations from a known number/volume/surface
    composition, so the reweighting inverse (`analysis.optical_model.reweight_distribution`)
    can be exercised end-to-end from a specified composition.

    ``specs`` is a list of ``(rh_nm, composition_weight)`` in the given ``weighting``
    ('number' | 'surface' | 'volume'). Each is converted to a NUMBER weight
    (N ∝ comp / R^p, p = 0/2/3) and then to an intensity/g1 amplitude via the per-particle
    sphere scattering ``I1(R, q)`` at this angle's q -- the exact inverse of
    ``analysis.optical_model.reweight_distribution``. The returned monodisperse
    SyntheticPopulation list drops straight into ``build_correlogram`` /
    ``build_multi_angle_dls`` (whose ``weight`` is an intensity amplitude), so the emitted
    correlogram's recovered intensity distribution reweights back to the input composition.

    Rayleigh's I1 ∝ R^6 is angle-independent; RDG's and Mie's carry the angular form factor, so
    their intensity weighting is angle-specific (reweight at the SAME angle to recover the
    composition). ``model='mie'`` (the general high-contrast/large-x case, e.g. latex in water
    that RDG refuses) REQUIRES the relative index ``m`` = n_solute/n_solvent.
    """
    p_exp = {'number': 0, 'surface': 2, 'volume': 3}.get(weighting)
    if p_exp is None:
        raise ValueError(
            f"weighting must be 'number', 'surface', or 'volume', got {weighting!r}.")
    q_nm_inv = phys.scattering_vector_q(angle_deg, wavelength_nm, n_solvent)   # nm^-1
    pops: List[SyntheticPopulation] = []
    for rh_nm, comp in specs:
        if not (math.isfinite(rh_nm) and rh_nm > 0
                and math.isfinite(comp) and comp > 0):
            raise ValueError(
                f"composition entry needs a positive finite rh_nm and weight, "
                f"got ({rh_nm!r}, {comp!r}).")
        number = comp / rh_nm ** p_exp
        intensity = number * _sphere_i1_inline(model, rh_nm, q_nm_inv,
                                               wavelength_nm=wavelength_nm,
                                               n_solvent=n_solvent, m=m)
        pops.append(SyntheticPopulation(rh_nm=float(rh_nm), weight=float(intensity)))
    return pops


# ===========================================================================
# Artifact data containers
# ===========================================================================
@dataclass
class SyntheticTrace:
    """A generated count-rate trace in canonical units (s, cps)."""
    times_s: np.ndarray
    count_rates_cps: np.ndarray
    label: str = ''


@dataclass
class MultiAngleDLS:
    """Correlograms (and a count-rate trace) at several angles, one ALV-file's worth."""
    angles_deg: List[float]
    delay_times_s: np.ndarray
    signals: Dict[float, np.ndarray]          # angle -> g2-1 column
    trace_times_s: np.ndarray
    trace_cps: Dict[float, np.ndarray]        # angle -> count rate (cps)
    mean_cr_kHz: Dict[float, float]
    # context (for writing + building measurements)
    label: str
    concentration_g_per_mL: float
    temperature_K: float
    viscosity_Pa_s: float
    n_solvent: float
    wavelength_nm: float
    output_form: str = 'g2m1'
    # The draws' own per-channel sample times (one axis, shared by every angle) with the
    # grid they were made on, and, per angle, the mean count rate THAT angle's shot-noise
    # terms consumed (None when no draw consumed one). The rate is per angle because it
    # is the set's brightness model evaluated at that angle -- the same number the
    # angle's count-rate trace is built around -- so a consumer that commits it beside
    # the trace commits one quantity, not two. Only a 'multitau' grid's sample times are
    # the layout's own; the consumer that seeds a measurement decides on `grid`.
    sample_times_s: Optional[np.ndarray] = None
    noise_rate_cps: Optional[Dict[float, float]] = None   # angle -> cps
    grid: Optional[str] = None
    # The run duration T in seconds: the span `build_multi_angle_dls` gives the count-rate
    # traces, the `Duration` the ALV writer states, and, under an exact-in-Gamma noise
    # model, the T every angle's Eq. (9) draw consumed. One quantity, so a file written
    # from the set hands the engine the duration its noise was drawn at.
    run_duration_s: float = 60.0


@dataclass
class SyntheticSLSSet:
    """An SLS intensity set: intensities over an angle grid for several concentrations.

    ``concentrations_g_per_mL`` always includes 0.0 (the solvent reference) first.
    A full Zimm set has many angles × many concentrations; a single-concentration
    slice has many angles × one concentration; a single-angle slice has one angle ×
    many concentrations. The writer and the measurement-builder handle all three.
    """
    angles_deg: np.ndarray
    concentrations_g_per_mL: List[float]
    intensities: Dict[float, np.ndarray]      # concentration -> intensity over angles
    # context
    label: str
    polymer_name: str
    solvent_name: str
    temperature_K: float
    wavelength_nm: float
    n_solvent: float
    dn_dc: float
    cal: CalibrationSpec
    kind: str = 'zimm'                        # 'zimm' | 'single_concentration' | 'single_angle'
    # Hand-entered solute refractive index for a Mie set (n_solute = m * n_solvent); for a
    # core-shell set this is the CORE index (n_core = m1 * n_solvent). None for every other
    # model. Carried so an injected artifact reaches the workspace WITH the RI and is fittable
    # end-to-end (the Mie fit forms m = n_solute/n_solvent; core-shell forms m1 from it).
    solute_refractive_index: Optional[float] = None
    # Shell refractive index for a core-shell set (n_shell = m2 * n_solvent); None otherwise.
    # Carried so an injected core-shell artifact reaches the workspace with BOTH contrasts.
    shell_refractive_index: Optional[float] = None
    # Whether the WRITTEN file (and an injected measurement) carries the dn/dc. The
    # intensities are always generated with the real ``dn_dc`` -- they are physical --
    # but with this off the number is withheld, exactly as ``cal.include_in_files``
    # withholds the calibration block: the parser then leaves dn/dc None and the SLS
    # engine runs at K = 1 on a disclosed arbitrary optical scale (CLAUDE.md invariant
    # 3). It exists so that shipped path is reachable from synthetic ground truth;
    # dn/dc is still never proposed or defaulted by the program.
    dn_dc_in_files: bool = True
    # The blank's own noise realisation. `blank_noise_level` is the
    # fractional scatter applied to the c = 0 row -- 0.0, the default, makes the blank
    # EXACT, which no instrument's is. `blank_seed`, when set,
    # draws that row from a stream independent of `seed`, so two sets built from one spec
    # differ in the blank alone: one is the blank that was SUBTRACTED, the other the blank
    # that was TRUE. Carried so a generated set says which it is.
    blank_noise_level: float = 0.0
    blank_seed: Optional[int] = None
    # The scatter the c > 0 rows were drawn with: `noise_level`, the median relative SD over
    # the angles, shaped over angle by `noise_profile` (None, a hand-built set, reads as
    # flat), and which run of a replicate set this is (0 for a set built on its own).
    noise_level: float = 0.0
    noise_profile: Optional[SLSNoiseProfile] = None
    replicate: int = 0

    @property
    def calibrated(self) -> bool:
        return self.cal.include_in_files

    @property
    def noise_relative_sd(self) -> np.ndarray:
        """The relative standard deviation each angle's c > 0 intensities were drawn with,
        `noise_level` times the profile's factor there (`SLSNoiseProfile.factors`)."""
        return self.noise_level * sls_noise_profile(self.noise_profile).factors(
            self.angles_deg)


# ===========================================================================
# Builders (pure — return data, no I/O, no plotting)
# ===========================================================================
# The generator's two noise models whose relative shape keeps the run duration T, and so
# consume one (`generate_synthetic_correlogram`'s `duration_s`); every other model
# refuses a T.
_EXACT_NOISE_MODELS = ('biganzoli_classical', 'biganzoli_full')

# The multi-angle set's count-rate trace sample, in seconds.
_MULTI_ANGLE_TRACE_DT_S = 0.05

# The seed band of a multi-angle set's per-angle count-rate traces (the module docstring's
# seeding convention lists every band and why each is disjoint from the others).
_TRACE_SEED_BAND = 4_000_000_000


def build_correlogram(populations: Sequence[SyntheticPopulation], *, angle_deg: float,
                      wavelength_nm: float, solvent_refractive_index: float,
                      temperature_K: float, viscosity_Pa_s: float, beta: float = 0.8,
                      noise_level: float = 0.0, n_points: int = 200,
                      output_form: str = 'g2m1',
                      seed: Optional[int] = None,
                      baseline: float = 0.0,
                      **axis_kw) -> SyntheticCorrelogramResult:
    """A single correlogram (thin pass-through to the utilities generator).

    ``axis_kw`` forwards the lag-axis and noise-model parameters -- ``grid``,
    ``noise_model``, the ``multitau_*`` set, ``mean_count_rate_cps``,
    ``noise_correlation`` and ``duration_s`` -- so a caller can ask for the multi-tau
    staircase a real correlator emits, and for the noise it produces. Defaults are the
    generator's, i.e. the uniform log grid with constant noise.

    ``baseline`` plants a FLAT offset on g2-1 (0.0 = none): the residual instrument
    baseline a correlator leaves when its measured baseline misses its calculated one.
    It is named here explicitly rather than left to ``axis_kw`` because it is neither a
    lag-axis nor a noise-model parameter, and because it is the ground truth a
    floating-baseline fit is checked against. NOT the ``offset_*`` family on
    :func:`build_count_rate_trace` -- that is a count-rate step on a different builder.
    See :func:`analysis.utilities.generate_synthetic_correlogram` for the g1 refusal.
    """
    return generate_synthetic_correlogram(
        populations, angle_deg=angle_deg, wavelength_nm=wavelength_nm,
        solvent_refractive_index=solvent_refractive_index, temperature_K=temperature_K,
        viscosity_Pa_s=viscosity_Pa_s, beta=beta, noise_level=noise_level,
        n_points=n_points, output_form=output_form, seed=seed, baseline=baseline,
        **axis_kw)


def build_count_rate_trace(*, duration_s: float = 120.0, dt_s: float = 0.1,
                           mean_kHz: float = 300.0, trace_cv: float = 0.03,
                           drift: float = 0.0, spikes: int = 0,
                           offset_start_s: Optional[float] = None,
                           offset_duration_s: float = 0.0,
                           offset_amplitude: float = 0.0,
                           sine_frequency_hz: float = 0.0,
                           sine_amplitude: float = 0.0,
                           seed: Optional[int] = None,
                           label: str = 'synthetic trace') -> SyntheticTrace:
    """A noisy count-rate trace: fractional-CV scatter + optional slow drift + dust spikes.

    The scatter is ``trace_cv * mean`` Gaussian, i.e. a FIXED relative width -- not
    shot noise. A Poisson count rate r sampled over dt has SD sqrt(r/dt) (the count
    in a sample, r*dt, has its mean as its variance), so at the defaults -- 300 kHz,
    dt = 0.1 s, trace_cv = 0.03 -- the planted scatter of 9 kcps is about 5x the
    shot-noise SD of 1.7 kcps. The distinction is load-bearing: against scatter
    wider than shot noise, a Poisson-width outlier envelope flags about half the
    samples at these defaults rather than the spikes planted here, which is why the trace flagger
    (`analysis.trace_analysis.flag_outliers`) uses a robust scale instead.

    LONG-RESIDENCE OFFSET (``offset_*``). A step that persists for
    ``offset_duration_s`` from ``offset_start_s``, raising the level by
    ``offset_amplitude * mean`` -- fractional, like ``drift``. Distinct from the
    point ``spikes`` above: it is the settled contamination a dust particle
    produces when it sits still in a viscous medium rather than passing through.
    It exists so the windowed Hampel layer's structural blind spot is
    demonstrable from ground truth -- an offset much longer than the analysis
    window must appear in that layer's recovered BASELINE and raise no impulse
    flags at all, while a shorter one flags. Planted before the spikes, so a
    spike landing inside the offset rides on the elevated level.

    PERIODIC COMPONENT (``sine_*``). A pure sinusoid of ``sine_frequency_hz``
    whose amplitude is ``sine_amplitude * mean`` -- fractional again, like
    ``drift`` and the offset. This is the ground truth for the frequency-domain
    diagnostics: the Welch spectrum must show a line at the planted frequency,
    and the periodogram's false-alarm test must call it significant while the
    same trace without it stays below the line. It is deliberately a clean
    sinusoid rather than a realistic vibration signature, because what is being
    validated is frequency RECOVERY against a number that is known exactly.

    Frequencies at or above Nyquist (1 / 2 dt_s) alias, exactly as they would on
    a real instrument; nothing here prevents that, since a diagnostic that hides
    aliasing would misteach the very thing this generator exists to show.
    """
    require_noise_level(trace_cv, 'trace_cv')
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s, dt_s)
    cr = mean_kHz * (1.0 + trace_cv * rng.standard_normal(t.size))
    if drift and t.size and t[-1] > 0:                # t[-1]>0 guards a single-sample
        cr = cr + mean_kHz * drift * (t / t[-1])      # t[-1]>0 avoids a grid (t=[0.0]) -> 0/0
    if sine_frequency_hz and sine_amplitude:
        cr = cr + mean_kHz * sine_amplitude * np.sin(2.0 * np.pi
                                                     * sine_frequency_hz * t)
    if offset_start_s is not None and offset_duration_s > 0 and offset_amplitude:
        within = (t >= offset_start_s) & (t < offset_start_s + offset_duration_s)
        cr[within] += mean_kHz * offset_amplitude
    for _ in range(int(spikes)):
        cr[rng.integers(t.size)] *= rng.uniform(2.0, 3.5)
    cr = np.clip(cr, 1.0, None)
    return SyntheticTrace(times_s=t, count_rates_cps=cr * KCPS_TO_CPS, label=label)


def build_multi_angle_dls(populations_at_angle, *, angles_deg: Sequence[float],
                          wavelength_nm: float, solvent_refractive_index: float,
                          temperature_K: float, viscosity_Pa_s: float, beta: float = 0.85,
                          noise_level: float = 0.0, n_points: int = 200,
                          trace_cv: float = 0.03, drift: float = 0.0, spikes: int = 0,
                          label: str = '', concentration_g_per_mL: float = 0.0,
                          seed: Optional[int] = None,
                          mean_count_rate_cps: Optional[float] = None,
                          intensity_cps: Optional[Dict[float, float]] = None,
                          run_duration_s: float = 60.0,
                          **axis_kw) -> MultiAngleDLS:
    """Correlograms at every angle (+ a count-rate trace per angle), for one sample.

    ``populations_at_angle`` is either a fixed list of SyntheticPopulation (same
    sizes at every angle) or a callable ``angle_deg -> list`` (rarely needed). The
    per-angle seed is offset by the angle in hundredths of a degree (the resolution a
    goniometer reads to) so the curves are independent for any two angles the GUI
    accepts -- an integer offset would collapse 90.0 and 90.4 onto one noise vector.

    The count-rate trace at each angle follows the SAME angular law as the module's
    static forward model (``solvent_intensity``: I proportional to 1/sin(theta), the
    scattering-volume factor). Trace and static intensity are forward models of one
    observable, so a static series derived from these traces carries the solvent /
    scattering-volume angular shape (the 1/sin(theta) factor only -- no P(q): a derived
    static series from a bare multi-angle set is flat after the volume correction; the
    sample's own angular structure lives in the consistency tuple's matched traces).

    ONE brightness model serves the traces AND the correlograms' shot noise -- the two
    describe one physical quantity, the count rate at each angle, and are never allowed
    to disagree:

    * ``mean_count_rate_cps`` is the set's count rate AT 90 DEG (the ``i_ref_90``
      convention of ``solvent_intensity``; sin 90 = 1 exactly, so an angle of 90 deg
      consumes the entered number verbatim). Each angle's rate is that value / sin(theta);
      its correlogram's noise is drawn at that rate and its trace's mean is that rate. The
      anchor ALONE switches the draw rate on: it reaches ``generate_synthetic_correlogram``
      as its ``mean_count_rate_cps``, which that function accepts only under the full
      noise models (``'schatzel_full'``, ``'biganzoli_full'``) and requires there (its own
      refusals -- no second guard here).
    * ``intensity_cps`` (angle -> cps) names each angle's brightness outright and wins
      over the anchor's value; the consistency and mode-resolved tuples pass their static
      truth here so the correlograms are drawn at the very intensities their matched
      traces carry. It sets the traces always, and the draw rate only when the anchor is
      also given (a rate is refused under every other noise model).
    * Neither given: the traces take the module's fixed anchor, 350 kHz at 95 deg,
      and no draw consumes a rate (``noise_rate_cps`` is None).

    ``noise_rate_cps`` on the returned set records, per angle, the rate the draw consumed
    (the generator echoes it), so a consumer committing it beside the trace commits one
    quantity.

    ``run_duration_s`` is the set's run duration T, held to the same rule: the span of
    every angle's count-rate trace, the ``Duration``
    :func:`exporting.instrument_files.write_alv_asc` states, and,
    under an exact-in-Gamma noise model (``'biganzoli_classical'`` / ``'biganzoli_full'``),
    the ``duration_s`` every angle's Eq. (9) draw consumes -- the models whose relative
    shape keeps T (``generate_synthetic_correlogram``). The Schaetzel and constant models
    cancel T, so their draws take none and it sets the traces alone. Under every model it
    must outlast the axis's longest lag, since the set states it for every angle and a fit
    weights by it. It is recorded on the
    set as ``run_duration_s``, and ``duration_s`` in ``axis_kw`` is refused so the draw and
    the trace cannot be handed two different runs. (A set whose traces are rebuilt by
    :func:`with_intensity_matched_traces` keeps the T its draws consumed; that function's
    own ``duration_s`` sets only the rebuilt traces' span, so the linked-set builders pass
    one value to both.)

    ``axis_kw`` forwards the lag-axis and noise-model parameters (see
    :func:`build_correlogram`). Every angle shares one axis, as a real instrument's
    angles do -- which is what lets the set be written to a single multi-angle .ASC.
    """
    if 'duration_s' in axis_kw:
        raise ValueError(
            "build_multi_angle_dls: the set's run duration is run_duration_s — the span of "
            "its count-rate traces and, under an exact-in-Gamma noise model, the T of every "
            "angle's draw — so it is not an axis parameter; pass run_duration_s instead "
            "of duration_s.")
    if not (math.isfinite(run_duration_s) and run_duration_s > _MULTI_ANGLE_TRACE_DT_S):
        raise ValueError(
            f"build_multi_angle_dls: run_duration_s must be a finite number of seconds "
            f"longer than one {_MULTI_ANGLE_TRACE_DT_S} s trace sample, got "
            f"{run_duration_s!r}.")
    draw_kw = dict(axis_kw)
    if axis_kw.get('noise_model') in _EXACT_NOISE_MODELS:
        draw_kw['duration_s'] = float(run_duration_s)
    angles = [float(a) for a in angles_deg]

    def _brightness_cps(a: float) -> Optional[float]:
        # Computed ONCE, in cps: the trace base is this / 1000 and the draw rate is this
        # unchanged, so the two consumers cannot part company by a rounding of the unit
        # seam (rate / 1000 * 1000 is not bit-equal to rate).
        if intensity_cps is not None:
            return float(intensity_cps[a])
        if mean_count_rate_cps is not None:
            return solvent_intensity(a, float(mean_count_rate_cps))
        return None

    signals: Dict[float, np.ndarray] = {}
    delay = None
    sample_times = None
    grid = None
    rates: Dict[float, float] = {}
    for a in angles:
        pops = populations_at_angle(a) if callable(populations_at_angle) else populations_at_angle
        draw_rate = None if mean_count_rate_cps is None else _brightness_cps(a)
        g = generate_synthetic_correlogram(
            pops, angle_deg=a, wavelength_nm=wavelength_nm,
            solvent_refractive_index=solvent_refractive_index, temperature_K=temperature_K,
            viscosity_Pa_s=viscosity_Pa_s, beta=beta, noise_level=noise_level,
            n_points=n_points, output_form='g2m1',
            seed=(None if seed is None else seed + int(round(100.0 * a))),
            mean_count_rate_cps=draw_rate, **draw_kw)
        delay = g.delay_times_s
        sample_times = g.sample_times_s
        grid = g.grid
        if g.mean_count_rate_cps is not None:
            rates[a] = float(g.mean_count_rate_cps)
        signals[a] = g.signal
    # The set states its one T for every angle -- the traces, the written file's Duration,
    # the injected measurements -- so T must outlast the longest lag under EVERY noise
    # model, not only the exact ones whose draw refuses it above: the fit weights by T.
    if not run_duration_s > float(delay[-1]):
        raise ValueError(
            f"build_multi_angle_dls: run_duration_s = {run_duration_s!r} s does not outlast "
            f"the delay axis, whose longest delay is {float(delay[-1])!r} s. The set states this "
            f"run duration for every angle, and the exact-in-Gamma weight a fit builds from "
            f"it needs T longer than every lag: lengthen the run or shorten the axis.")

    # count-rate traces: more scattering at low angle, each angle's from the shared
    # `build_count_rate_trace` (fractional-CV scatter, NOT shot noise -- see its
    # docstring -- plus drift and spikes). Each draws from its own stream, in the module's
    # per-angle trace band, so adding an angle to the grid never moves another angle's
    # trace.
    t = np.arange(0.0, run_duration_s, _MULTI_ANGLE_TRACE_DT_S)
    trace_cps: Dict[float, np.ndarray] = {}
    mean_cr: Dict[float, float] = {}
    for a in angles:
        b = _brightness_cps(a)
        # The fixed anchor is written operation-for-operation as it is: the corpora in
        # test-data/Synthetic regenerate byte-identical only while this expression, and
        # the shared builder's draw order, stay as they are.
        base = (b / KCPS_TO_CPS if b is not None
                else solvent_intensity(a, 350.0 * math.sin(math.radians(95.0))))    # kHz
        cps = build_count_rate_trace(
            duration_s=run_duration_s, dt_s=_MULTI_ANGLE_TRACE_DT_S, mean_kHz=base,
            trace_cv=trace_cv, drift=drift, spikes=spikes,
            seed=(None if seed is None
                  else seed + _TRACE_SEED_BAND + int(round(100.0 * a)))).count_rates_cps
        trace_cps[a] = cps
        mean_cr[a] = float(cps.mean() / KCPS_TO_CPS)   # kHz

    return MultiAngleDLS(
        angles_deg=angles, delay_times_s=delay, signals=signals,
        trace_times_s=t, trace_cps=trace_cps, mean_cr_kHz=mean_cr,
        label=label, concentration_g_per_mL=concentration_g_per_mL,
        temperature_K=temperature_K, viscosity_Pa_s=viscosity_Pa_s,
        n_solvent=solvent_refractive_index, wavelength_nm=wavelength_nm,
        sample_times_s=sample_times, noise_rate_cps=(rates or None), grid=grid,
        run_duration_s=float(run_duration_s))


@dataclass
class SyntheticKWW:
    """A stretched-exponential (KWW) correlogram plus the ground truth used to make it.

    ``g2(tau) - 1 = baseline + beta * exp(-2 (tau/tau_c)^stretch)``.

    **AT baseline = 0 THIS IS THE MODEL ``analysis.dls.exponentials.fit_kww`` FITS**, so a
    fit of ``signal`` returns ``tau_c_s``, ``stretch`` and ``beta``, and both of its Rh
    channels return the two carried here. **At a non-zero baseline it is not**: the fit
    has no free baseline term (``_kww_model`` carries no B; ``fit_kww`` only subtracts an
    offset its caller pins through its ``baseline`` argument), so an offset it is not
    handed is absorbed into ``stretch`` and ``tau_c``, NO field here is recovered, and the
    recovered Rh can move by tens of percent and turn ``rh_reliable`` False. That is the
    condition the baseline knob exists to make reachable. Assert the additive property at
    a non-zero baseline; assert recovery only at zero, or with the planted baseline pinned
    on the fit.

    ``stretch = 1`` is a single exponential, which is the degenerate case worth keeping
    reachable: it is the control that says the KWW path agrees with the exponential one
    where the physics says it must.

    Not a :class:`~analysis.utilities.SyntheticCorrelogramResult`: that object's curve is
    a SUM of exponentials over size populations, and a stretched exponential is not one
    of those -- it is a continuous relaxation-time spectrum with no discrete population
    list and no cumulant ground truth to report. Giving it a ``populations`` field would
    have to invent one.
    """
    delay_times_s: np.ndarray
    signal: np.ndarray                 # g2(tau) - 1
    tau_c_s: float                     # characteristic relaxation time
    stretch: float                     # KWW exponent s, in (0, 1]
    mean_tau_s: float                  # <tau> = (tau_c/s) * Gamma(1/s)
    beta: float
    baseline: float
    # both Rh channels fit_kww reports, from Gamma = 1/tau_c and Gamma = 1/<tau>
    rh_from_tau_c_nm: float
    rh_from_mean_tau_nm: float
    q_m_inv: float
    angle_deg: float
    wavelength_nm: float
    solvent_refractive_index: float
    temperature_K: float
    viscosity_Pa_s: float
    noise_level: float = 0.0
    seed: Optional[int] = None


def build_kww_correlogram(*, tau_c_s: float, stretch: float, angle_deg: float,
                          wavelength_nm: float, solvent_refractive_index: float,
                          temperature_K: float, viscosity_Pa_s: float,
                          beta: float = 0.9, noise_level: float = 0.0,
                          baseline: float = 0.0, n_points: int = 200,
                          delay_min_s: float = 1.0e-7, delay_max_s: float = 1.0,
                          seed: Optional[int] = None) -> SyntheticKWW:
    """A Kohlrausch-Williams-Watts (stretched-exponential) correlogram with its truth.

        g1(tau) = exp(-(tau/tau_c)^s)     ->     g2 - 1 = B + beta * g1^2

    The ground truth for the KWW fit: the correlogram kernel
    (`analysis.utilities.generate_synthetic_correlogram`) emits sums of exponentials
    and log-normal-broadened populations only, so a stretch exponent can be planted
    nowhere else in the generator.

    ``stretch`` must be in (0, 1]: 1 is a single exponential and values above 1 are
    COMPRESSED, which ``fit_kww``'s own bounds exclude, so generating one would produce
    data the shipped fit cannot return. The mean relaxation time uses the same closed
    form the fit reports, ``<tau> = (tau_c/s) * Gamma(1/s)``, and both Rh channels are
    the Stokes radii of ``Gamma = 1/tau_c`` and ``Gamma = 1/<tau>``.

    ``baseline`` plants the same flat g2-1 offset as :func:`build_correlogram`; it is
    here because the KWW data-form decay criterion reads an un-baselined correlogram and
    is the analysis most sensitive to one.

    An unseeded call draws its seed and records it on the result, so the curve can be
    reproduced from it.
    """
    if not (0.0 < stretch <= 1.0):
        raise ValueError(
            f"stretch must be in (0, 1] — 1 is a single exponential and fit_kww's own "
            f"bounds exclude a compressed exponent; got {stretch!r}.")
    if not (math.isfinite(tau_c_s) and tau_c_s > 0):
        raise ValueError(f"tau_c_s must be a positive finite number, got {tau_c_s!r}.")
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"beta must be in (0, 1], got {beta!r}.")
    require_noise_level(noise_level)
    if seed is None:
        seed = draw_seed()
    tau = np.geomspace(delay_min_s, delay_max_s, n_points)
    g1 = np.exp(-(tau / tau_c_s) ** stretch)
    signal = baseline + beta * g1 ** 2
    if noise_level:
        # Channel-INDEPENDENT draws, and permanently so -- this builder has no
        # `noise_model` option, so it is always the flat case. The two ways that is
        # unlike an instrument's noise (real lag-1 channel correlation +0.27..+0.43
        # against ~0 here; too narrow an SD span) are stated in full on
        # `utilities.generate_synthetic_correlogram`'s `noise_level` parameter and in the
        # Theory-and-Equations-Guide, "The Per-Channel Noise". They apply here identically,
        # so read them before drawing a correctness conclusion from data it produced.
        signal = signal + np.random.default_rng(seed).normal(0.0, noise_level,
                                                             size=signal.shape)
    mean_tau = (tau_c_s / stretch) * math.gamma(1.0 / stretch)
    q = phys.scattering_vector_q_m(angle_deg, wavelength_nm, solvent_refractive_index)

    def _rh(gamma: float) -> float:
        return phys.stokes_einstein_rh(gamma / (q * q), temperature_K,
                                       viscosity_Pa_s) * 1e9

    return SyntheticKWW(
        delay_times_s=tau, signal=signal, tau_c_s=float(tau_c_s),
        stretch=float(stretch), mean_tau_s=float(mean_tau), beta=float(beta),
        baseline=float(baseline), rh_from_tau_c_nm=_rh(1.0 / tau_c_s),
        rh_from_mean_tau_nm=_rh(1.0 / mean_tau), q_m_inv=q, angle_deg=float(angle_deg),
        wavelength_nm=float(wavelength_nm),
        solvent_refractive_index=float(solvent_refractive_index),
        temperature_K=float(temperature_K), viscosity_Pa_s=float(viscosity_Pa_s),
        noise_level=float(noise_level), seed=seed)


@dataclass
class ReplicateCorrelograms:
    """N repeat correlograms of ONE sample, plus the truth they share.

    True replicates in the sense ``analysis.dls.replicate`` requires: one lag grid, one
    set of optics and conditions, one population -- differing ONLY in the noise
    realisation. That is the point: the replicate path is the platform's only honest
    dynamic +/- (CLAUDE.md invariant 8 forbids a +/- from a single correlogram,
    Schaetzel 1990), and a repeat set built here keeps the identity fields consistent
    across its runs, where a hand-rolled one can get them subtly wrong.
    """
    runs: List[SyntheticCorrelogramResult]
    rh_nm: float                       # the planted size every run shares
    n_replicates: int
    seed: Optional[int]

    @property
    def delay_times_s(self) -> np.ndarray:
        return self.runs[0].delay_times_s


def build_replicate_correlograms(populations: Sequence[SyntheticPopulation], *,
                                 n_replicates: int, angle_deg: float,
                                 wavelength_nm: float,
                                 solvent_refractive_index: float,
                                 temperature_K: float, viscosity_Pa_s: float,
                                 beta: float = 0.9, noise_level: float = 0.01,
                                 n_points: int = 200, seed: Optional[int] = None,
                                 **axis_kw) -> ReplicateCorrelograms:
    """``n_replicates`` independent repeats of one measurement.

    Every run shares the populations, the optics, the conditions and the lag grid, and
    differs only in its noise draw -- so the set passes ``check_replicate_identity`` by
    construction and ``average_replicate_correlograms`` can be driven from ground truth.
    A replicate set with ``noise_level = 0`` is N identical curves and averaging it has
    nothing to average, so the default noise is non-zero (0.01), not 0.

    Seeding follows the module convention: replicate k draws from
    ``seed + 3_000_000_000 + k * 100_000``, a band disjoint from the per-angle,
    per-concentration, blank and trace bands, so adding a replicate never moves the
    noise of the ones already built. An unseeded call draws ``seed`` and records it, so
    the whole set reproduces from that one value.
    """
    n = int(n_replicates)
    if n < 2:
        raise ValueError(
            f"a replicate set needs at least two runs (that is what "
            f"average_replicate_correlograms requires); got "
            f"n_replicates={n_replicates!r}.")
    if seed is None:
        seed = draw_seed()
    runs = [generate_synthetic_correlogram(
        list(populations), angle_deg=angle_deg, wavelength_nm=wavelength_nm,
        solvent_refractive_index=solvent_refractive_index, temperature_K=temperature_K,
        viscosity_Pa_s=viscosity_Pa_s, beta=beta, noise_level=noise_level,
        n_points=n_points, output_form='g2m1',
        seed=seed + 3_000_000_000 + k * 100_000,
        **axis_kw) for k in range(n)]
    return ReplicateCorrelograms(runs=runs, rh_nm=runs[0].rh_eff_nm,
                                 n_replicates=n, seed=seed)


@dataclass
class TwoModeDLS:
    """A two-mode (fast + slow) multi-angle DLS set WITH its ground truth.

    The substrate for validating mode-resolved dynamics: the fast mode is a
    real diffusive population (Gamma_f = q^2 D_f); the slow mode is either
    diffusive too, or Q-INDEPENDENT (constant Gamma_s -- the relaxation-mode
    class), expressed through the effective-Rh bookkeeping trick
    (`vh_effective_population`'s precedent; the per-angle effective radius is
    never written out and reading it back as a size is meaningless).

    Ground truth is stored per angle so a recovery test asserts against what
    was actually generated -- and so a later linked "consistency tuple"
    (correlograms + trace + per-angle static intensities from ONE truth) can
    extend this record rather than invent a sibling.

    `crossing_angle_deg` is where Gamma_f(theta) = Gamma_s -- the regime where
    any rank-based mode association breaks, which is why it must be the TESTED
    case; NaN when the modes never cross (e.g. both diffusive).
    """
    data: MultiAngleDLS
    # ground truth
    rh_fast_nm: float
    d_fast_m2_s: float
    gamma_fast_s_inv: Dict[float, float]     # per angle
    gamma_slow_s_inv: Dict[float, float]     # per angle (constant if q-independent)
    a_fast_fraction: float                   # normalized g1 amplitude fractions
    a_slow_fraction: float
    slow_kind: str                           # 'diffusive' | 'q_independent'
    rh_slow_nm: float                        # NaN for a q-independent slow mode
    d_slow_m2_s: float                       # NaN for a q-independent slow mode
    crossing_angle_deg: float                # NaN when the modes never cross


def two_mode_populations(rh_fast_nm: float, gamma_slow_s_inv: float, *,
                         a_fast: float, a_slow: float,
                         wavelength_nm: float, n_solvent: float,
                         temperature_K: float, viscosity_Pa_s: float):
    """Callable ``angle_deg -> [fast, slow]`` populations for a q-independent slow mode.

    The fast population is a real Stokes-Einstein size; the slow one is the
    effective-Rh bookkeeping of a CONSTANT decay rate (chosen per angle so
    q^2 D_eff = Gamma_s), the `vh_effective_population` trick. The effective
    radius is never written out; a q-independent mode has no size. The slow
    population runs with `spread_cv = 0` by construction -- a width on a
    bookkeeping radius would model nothing.
    """
    def pops(angle_deg: float) -> List[SyntheticPopulation]:
        q = phys.scattering_vector_q_m(angle_deg, wavelength_nm, n_solvent)
        d_eff = gamma_slow_s_inv / (q * q)
        rh_eff_nm = phys.stokes_einstein_rh(d_eff, temperature_K, viscosity_Pa_s) * 1e9
        return [SyntheticPopulation(rh_nm=rh_fast_nm, weight=a_fast),
                SyntheticPopulation(rh_nm=rh_eff_nm, weight=a_slow)]
    return pops


def build_two_mode_dls(*, rh_fast_nm: float = 20.0, a_fast: float = 0.6,
                       a_slow: float = 0.4,
                       gamma_slow_s_inv: Optional[float] = None,
                       rh_slow_nm: Optional[float] = None,
                       crossing_angle_deg: Optional[float] = None,
                       angles_deg: Sequence[float], wavelength_nm: float,
                       n_solvent: float, temperature_K: float,
                       viscosity_Pa_s: float, beta: float = 0.85,
                       noise_level: float = 0.0, n_points: int = 200,
                       label: str = 'Two-mode DLS',
                       concentration_g_per_mL: float = 0.0,
                       seed: Optional[int] = None, **axis_kw) -> TwoModeDLS:
    """A fast+slow two-mode multi-angle set with known per-angle ground truth.

    The slow mode is specified by AT MOST one of:

      * ``rh_slow_nm``          -- a second diffusive population (no crossing);
      * ``gamma_slow_s_inv``    -- a q-independent mode at that constant rate;
      * ``crossing_angle_deg``  -- a q-independent mode whose rate is DERIVED
        so the fast mode's Gamma_f(theta) sweeps past it exactly there
        (Gamma_s = q(theta_c)^2 D_f).

    With none given, the default is a q-independent slow mode crossing at 82
    degrees -- the angle where Provencher & Stepanek's simulated fast and
    slow modes exactly overlap (printed p. 292: at q = (q1*q5)^(1/2), i.e.
    theta = 82 deg, in five angles from 60 to 120 deg) [provencherstepanek1996] -- which
    sits mid-range for a typical goniometer's span, so the default dataset
    exercises exactly the case where rank-based association breaks.

    ``a_fast`` / ``a_slow`` are relative g1 amplitudes (the generator's
    population weights); the stored ground-truth fractions are normalized.
    """
    if not (math.isfinite(a_fast) and a_fast > 0
            and math.isfinite(a_slow) and a_slow > 0):
        raise ValueError(
            f"a_fast and a_slow must be positive finite g1 amplitudes, got "
            f"a_fast={a_fast!r}, a_slow={a_slow!r}."
        )
    n_specs = sum(v is not None
                  for v in (gamma_slow_s_inv, rh_slow_nm, crossing_angle_deg))
    if n_specs > 1:
        raise ValueError(
            "Give at most one of gamma_slow_s_inv, rh_slow_nm and "
            "crossing_angle_deg — they are three ways to specify the ONE "
            "slow mode."
        )

    # D_f from the fast size (raises out of physics.constants for a bad size --
    # the operation-level guard, the build_ddls_set_from_diffusion precedent).
    d_fast = phys.stokes_einstein_diffusion_coefficient(
        rh_fast_nm * 1e-9, temperature_K, viscosity_Pa_s)

    angles = [float(a) for a in angles_deg]

    def _gamma_at(angle: float, d: float) -> float:
        q = phys.scattering_vector_q_m(angle, wavelength_nm, n_solvent)
        return d * (q * q)               # `*`, not `**` (the Python-scalar trap)

    if rh_slow_nm is not None:
        # Both modes diffusive: the plain two-population path; no crossing
        # (Gamma_f/Gamma_s is angle-independent).
        slow_kind = 'diffusive'
        d_slow = phys.stokes_einstein_diffusion_coefficient(
            rh_slow_nm * 1e-9, temperature_K, viscosity_Pa_s)
        pops = [SyntheticPopulation(rh_nm=rh_fast_nm, weight=a_fast),
                SyntheticPopulation(rh_nm=float(rh_slow_nm), weight=a_slow)]
        gamma_slow = {a: _gamma_at(a, d_slow) for a in angles}
        crossing = float('nan')
    else:
        slow_kind = 'q_independent'
        if gamma_slow_s_inv is None:
            theta_c = 82.0 if crossing_angle_deg is None else float(crossing_angle_deg)
            q_c = phys.scattering_vector_q_m(theta_c, wavelength_nm, n_solvent)
            gamma_slow_s_inv = d_fast * q_c * q_c
        gamma_slow_s_inv = float(gamma_slow_s_inv)
        d_slow = float('nan')
        rh_slow_nm = float('nan')
        pops = two_mode_populations(
            rh_fast_nm, gamma_slow_s_inv, a_fast=a_fast, a_slow=a_slow,
            wavelength_nm=wavelength_nm, n_solvent=n_solvent,
            temperature_K=temperature_K, viscosity_Pa_s=viscosity_Pa_s)
        gamma_slow = {a: gamma_slow_s_inv for a in angles}
        # Where Gamma_f(theta) = Gamma_s: sin(theta/2) = q_c * lambda/(4 pi n),
        # with q_c = sqrt(Gamma_s / D_f). NaN when outside the physical range.
        sin_half = (math.sqrt(gamma_slow_s_inv / d_fast)
                    * (wavelength_nm * 1e-9) / (4.0 * math.pi * n_solvent))
        crossing = (2.0 * math.degrees(math.asin(sin_half))
                    if 0.0 < sin_half <= 1.0 else float('nan'))

    data = build_multi_angle_dls(
        pops, angles_deg=angles, wavelength_nm=wavelength_nm,
        solvent_refractive_index=n_solvent, temperature_K=temperature_K,
        viscosity_Pa_s=viscosity_Pa_s, beta=beta, noise_level=noise_level,
        n_points=n_points, label=label,
        concentration_g_per_mL=concentration_g_per_mL, seed=seed, **axis_kw)

    gamma_fast = {a: _gamma_at(a, d_fast) for a in angles}
    total = a_fast + a_slow
    return TwoModeDLS(
        data=data, rh_fast_nm=float(rh_fast_nm), d_fast_m2_s=float(d_fast),
        gamma_fast_s_inv=gamma_fast, gamma_slow_s_inv=gamma_slow,
        a_fast_fraction=float(a_fast / total),
        a_slow_fraction=float(a_slow / total),
        slow_kind=slow_kind, rh_slow_nm=float(rh_slow_nm),
        d_slow_m2_s=float(d_slow), crossing_angle_deg=float(crossing))


@dataclass
class ConsistencyTuple:
    """Correlograms, count-rate traces and static intensities from ONE ground truth.

    The generator's other builders parameterise a correlogram set and a static set
    independently, so their numbers are unrelated: ``build_multi_angle_dls`` bases
    its trace on the bare volume law ``1/sin theta`` (anchored at its ``mean_count_rate_cps``
    at 90 deg when given, else at a fixed 350 kHz at 95 deg), while
    ``sample_intensity`` builds intensity as ``I_solvent(theta) + dR/(k_c sin theta
    (n/n_std)^2)``. That is fine for exercising each surface alone, and useless for
    the trace-derived static chain, whose whole claim is that the two ARE the same
    number.

    Here they are the same number by construction: the traces are built to have the
    static intensities as their means, so `sum` closure and Mw recovery are
    structural rather than asserted. ``dls`` is keyed by concentration and includes
    0.0 (the solvent blank), so injecting it lands the blank in the sample's
    reference slot by the slot rule every membership change applies
    (`Workspace.attach_run`), with no special routing.

    Intensity IS a count rate in cps here, and that is a choice of unit rather than
    a physical claim: k_c = R_standard / I_calibrant, so scaling every intensity --
    sample, solvent AND calibrant -- by any positive factor leaves the excess
    Rayleigh ratio, and therefore Mw, exactly unchanged. Emitting the calibrant
    trace is what makes the convention self-evidencing: the calibrant intensity can
    be read off a trace like every other intensity in the set.
    """
    dls: Dict[float, MultiAngleDLS]                 # concentration -> set (incl. 0.0)
    sls: SyntheticSLSSet                            # the SAME intensities, statically
    calibrant_trace: Optional[SyntheticTrace]
    # ground truth
    mw: float
    rg_nm: float
    a2_mol_mL_per_g2: float
    rh_nm: float
    kd_mL_g: float
    angles_deg: List[float]
    concentrations_g_per_mL: List[float]
    static_intensity_cps: Dict[Tuple[float, float], float]   # (c, angle) -> truth
    cal: CalibrationSpec
    dn_dc: float
    # honesty / diagnostics
    exact_mean: bool
    trace_cv: float
    n_trace_points: int
    max_count_rate_cps: float


def with_intensity_matched_traces(
        dls: MultiAngleDLS, intensity_cps: Dict[float, float], *,
        duration_s: float = 60.0, dt_s: float = 0.05, trace_cv: float = 0.03,
        drift: float = 0.0, spikes: int = 0, exact_mean: bool = True,
        seed: Optional[int] = None) -> MultiAngleDLS:
    """A copy of `dls` whose per-angle trace means ARE `intensity_cps`.

    Additive by design: `build_multi_angle_dls` is called, not edited, and the set
    it returns is replaced rather than mutated. Its own traces are discarded, which
    cannot disturb the correlograms it already produced: they are drawn after the
    correlograms, each angle's from its own stream.

    The per-angle trace comes from the SHARED `build_count_rate_trace`, the builder
    the multi-angle set's own traces come from, so the two paths cannot drift apart
    in how a trace is drawn. With ``exact_mean`` the finished array is rescaled so its
    mean is the target to float rounding; the scatter, drift and spikes survive the
    rescale because it is a positive factor. Without it the mean carries the honest
    sampling error ``trace_cv / sqrt(n)``.

    NOTE ``drift`` with ``exact_mean=False`` biases the mean by ``drift/2`` -- a
    coherent multiplicative error on the derived intensity that no tolerance derived
    from ``trace_cv / sqrt(n)`` covers. Use drift with ``exact_mean=True``.

    A set whose correlograms consumed a per-angle rate (``noise_rate_cps``) is refused
    when a target disagrees with that rate: the set's noise and its brightness are one
    quantity, so hand the same dict to ``build_multi_angle_dls`` as ``intensity_cps``.
    """
    times = None
    trace_cps: Dict[float, np.ndarray] = {}
    mean_cr: Dict[float, float] = {}
    for angle in dls.angles_deg:
        target = float(intensity_cps[angle])
        if not np.isfinite(target) or target <= 0.0:
            raise ValueError(
                'with_intensity_matched_traces: the target intensity at '
                '{0:g} deg is {1!r} cps, which cannot be a count rate.'.format(
                    angle, target))
        drawn = (dls.noise_rate_cps or {}).get(angle)
        if drawn is not None and not math.isclose(drawn, target, rel_tol=1e-9):
            raise ValueError(
                'with_intensity_matched_traces: the set\'s correlograms at {0:g} deg '
                'were drawn at {1!r} cps but the traces are being matched to {2!r} '
                'cps; a set\'s noise and its brightness are one quantity — pass the '
                'same intensities to build_multi_angle_dls as intensity_cps.'.format(
                    angle, drawn, target))
        trace = build_count_rate_trace(
            duration_s=duration_s, dt_s=dt_s, mean_kHz=target / KCPS_TO_CPS,
            trace_cv=trace_cv, drift=drift, spikes=spikes,
            seed=(None if seed is None else seed + int(round(100.0 * angle))))
        cps = np.asarray(trace.count_rates_cps, dtype=float)
        if exact_mean:
            # No guard on the divisor: build_count_rate_trace ends in
            # np.clip(cr, 1.0, None) * KCPS_TO_CPS, so every sample it returns is at
            # least 1000 cps and the mean is structurally positive. A predicate
            # here would be a second boundary policing a gap that does not exist,
            # and no input could reach it. If that clip ever goes, this divide is
            # where it will be felt.
            cps = cps * (target / float(cps.mean()))
        times = np.asarray(trace.times_s, dtype=float)
        trace_cps[angle] = cps
        # Recomputed from the array that ships, never from the target: the ALV
        # header must describe the block written beside it.
        mean_cr[angle] = float(cps.mean() / KCPS_TO_CPS)
    return replace(dls, trace_times_s=times, trace_cps=trace_cps,
                   mean_cr_kHz=mean_cr)


def _tuple_multi_angle(*args, **kw):
    """`build_multi_angle_dls` for the linked-set builders, translating ONE refusal.

    The tuple builders spend their `trace_duration_s` as the set's `run_duration_s`,
    because those are one quantity (the trace span, the written file's Duration and the
    draw's T are the same number). When that duration does not outlast the lag axis the
    set is incoherent and `build_multi_angle_dls` refuses it -- correctly, and this does
    not soften that. What it fixes is the VOCABULARY: a caller of `build_consistency_tuple`
    never passed `run_duration_s` and cannot act on a message naming it. The predicate
    stays in one place; only the name the error uses is the caller's own.
    """
    try:
        return build_multi_angle_dls(*args, **kw)
    except ValueError as exc:
        if 'does not outlast' not in str(exc):
            raise
        raise ValueError(
            f"trace_duration_s = {kw.get('run_duration_s')!r} s does not outlast this "
            f"set's delay axis. A linked set states one run duration for its traces, its "
            f"written files and the T its fits weight by, so a run shorter than the "
            f"longest lag describes a measurement that could not have happened: lengthen "
            f"trace_duration_s or shorten the axis. ({exc})") from exc


def build_consistency_tuple(
        *, mw: float, rg_nm: float, a2_mol_mL_per_g2: float, rh_nm: float,
        angles_deg: Sequence[float], concentrations_g_per_mL: Sequence[float],
        wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
        temperature_K: float = DEFAULT_TEMPERATURE_K,
        n_solvent: float = DEFAULT_N_SOLVENT,
        viscosity_Pa_s: float = DEFAULT_VISCOSITY_PA_S,
        dn_dc: float = DEFAULT_DN_DC,
        cal: Optional[CalibrationSpec] = None,
        solvent_intensity_90_cps: float = DEFAULT_SOLVENT_INTENSITY_90,
        kd_mL_g: float = DEFAULT_KD_ML_G,
        populations_at_angle=None,
        solvent_populations: Optional[Sequence] = None,
        form_factor_model: str = 'guinier',
        beta: float = 0.85, noise_level: float = 0.0, n_points: int = 200,
        trace_duration_s: float = 60.0, trace_dt_s: float = 0.05,
        trace_cv: float = 0.03, drift: float = 0.0, spikes: int = 0,
        exact_mean: bool = True, include_calibrant_trace: bool = True,
        polymer_name: str = '', solvent_name: str = '',
        label: str = 'Consistency tuple',
        seed: Optional[int] = None, **axis_kw) -> ConsistencyTuple:
    """Correlograms, traces and static intensities from one ground truth.

    The static set is built ONCE, by `build_sls_set`, and the traces are then made
    to have those intensities as their means. Nothing recomputes `sample_intensity`,
    so there is no second copy of the truth to disagree with the first.

    A note on the recipe: with the default calibrant and solvent levels, a PEG 1M or
    3M ladder emits count rates above the ~1.5 Mcps ceiling a real photon counter
    reaches, so those recipes generate traces no detector could produce. PEG 300k
    (mw=3e5, rg=27, a2=1.2e-4) keeps every point inside the ordinary working window.
    `max_count_rate_cps` on the returned record makes any excursion visible without
    refusing it -- flags, not filters.

    Parameters
    ----------
    mw, rg_nm, a2_mol_mL_per_g2 : float
        The static truth (g/mol, nm, mol mL/g^2), handed to `build_sls_set`.
    rh_nm : float
        The infinite-dilution hydrodynamic radius, in nm. Each concentration's DLS
        population is `rh_at_concentration(rh_nm, c, kd_mL_g)` unless
        `populations_at_angle` is given.
    angles_deg, concentrations_g_per_mL : sequence of float
        The grid, in degrees and g/mL; the blank, c = 0.0, is added when absent.
    kd_mL_g : float
        The diffusion interaction parameter kD, in mL/g, in D(c) = D0 (1 + kD c), so
        Rh(c) = Rh0 / (1 + kD c). Default `DEFAULT_KD_ML_G`. Unused when
        `populations_at_angle` is given.
    populations_at_angle : callable, optional
        ``(concentration_g_per_mL, angle_deg) -> list of SyntheticPopulation``, called
        for every c > 0 at every angle. Note the TWO arguments: this is not
        `build_multi_angle_dls`'s one-argument ``angle_deg -> list``, because the
        populations here may depend on the concentration as well. None (default)
        plants one monodisperse population of Rh(c) at every angle.
    solvent_populations : sequence of SyntheticPopulation, optional
        The blank's (c = 0) populations, the same at every angle. None (default)
        plants a 1 nm bookkeeping population, only so the blank loads as a run;
        pass one to plant a real solvent mode.
    cal, solvent_intensity_90_cps, form_factor_model
        The calibration (default a `CalibrationSpec` at this wavelength), the
        solvent's count rate at 90 deg, and the angular model, for `build_sls_set`.
    beta, noise_level, n_points, **axis_kw
        The correlograms', passed to `build_multi_angle_dls`.
    trace_duration_s, trace_dt_s, trace_cv, drift, spikes, exact_mean
        The matched count-rate traces', passed to `with_intensity_matched_traces`;
        `trace_duration_s` is also every set's run duration (`run_duration_s`), so
        it must outlast the lag axis.
    include_calibrant_trace : bool
        Also emit the calibrant's trace, at `cal.calibrant_intensity`.
    seed : int, optional
        One seed, fanned out into the module's per-concentration bands.
    """
    cal = cal or CalibrationSpec(wavelength_nm=wavelength_nm)
    sls = build_sls_set(
        mw=mw, rg_nm=rg_nm, a2_mol_mL_per_g2=a2_mol_mL_per_g2,
        angles_deg=angles_deg, concentrations_g_per_mL=concentrations_g_per_mL,
        wavelength_nm=wavelength_nm, temperature_K=temperature_K,
        n_solvent=n_solvent, dn_dc=dn_dc, cal=cal,
        solvent_intensity_90=solvent_intensity_90_cps,
        noise_level=0.0, seed=seed, polymer_name=polymer_name,
        solvent_name=solvent_name, label=label, kind='zimm',
        form_factor_model=form_factor_model)

    angles = [float(a) for a in sls.angles_deg]
    truth: Dict[Tuple[float, float], float] = {}
    for conc in sls.concentrations_g_per_mL:
        for i, angle in enumerate(angles):
            truth[(float(conc), angle)] = float(sls.intensities[conc][i])

    if solvent_populations is None:
        # Bookkeeping, not a size claim: the blank must be loadable as a run, and a
        # correlogram needs some population. Override it to plant a real solvent
        # mode (the neat-reline mesoscale slow mode is the motivating case).
        solvent_populations = [SyntheticPopulation(rh_nm=1.0, weight=1.0)]

    def _pops(conc: float):
        if conc == 0.0:
            return solvent_populations
        if populations_at_angle is not None:
            return (lambda a: populations_at_angle(conc, a))
        return [SyntheticPopulation(
            rh_nm=rh_at_concentration(rh_nm, conc, kd_mL_g), weight=1.0)]

    dls: Dict[float, MultiAngleDLS] = {}
    for conc in sls.concentrations_g_per_mL:
        conc = float(conc)
        # Per-POINT seeding, not one stream walked over the grid: adding an angle or
        # a concentration later must not move the noise of the others -- for the
        # correlograms AND the traces (the bands are the module docstring's).
        k = int(round(conc * 1e6))
        corr_seed = None if seed is None else seed + 1_000_000_000 + k * 100_000
        point_seed = None if seed is None else seed + 2_000_000_000 + k * 100_000
        # The point's static truth is the brightness its correlograms are drawn at (when
        # a noise model consumes a rate) AND the mean its traces are matched to -- one
        # dict, handed to both, so the matcher's agreement guard cannot fire here.
        point_intensity = {a: truth[(conc, a)] for a in angles}
        built = _tuple_multi_angle(
            _pops(conc), angles_deg=angles, wavelength_nm=wavelength_nm,
            solvent_refractive_index=n_solvent, temperature_K=temperature_K,
            viscosity_Pa_s=viscosity_Pa_s, beta=beta, noise_level=noise_level,
            n_points=n_points, label='{0} c={1:g}'.format(label, conc),
            concentration_g_per_mL=conc, seed=corr_seed,
            intensity_cps=point_intensity, run_duration_s=trace_duration_s, **axis_kw)
        dls[conc] = with_intensity_matched_traces(
            built, point_intensity,
            duration_s=trace_duration_s, dt_s=trace_dt_s, trace_cv=trace_cv,
            drift=drift, spikes=spikes, exact_mean=exact_mean, seed=point_seed)

    calibrant_trace = None
    if include_calibrant_trace:
        t = build_count_rate_trace(
            duration_s=trace_duration_s, dt_s=trace_dt_s,
            mean_kHz=cal.calibrant_intensity / KCPS_TO_CPS, trace_cv=trace_cv,
            seed=(None if seed is None else seed + 30000),
            label='calibrant (toluene)')
        cps = np.asarray(t.count_rates_cps, dtype=float)
        if exact_mean and cps.mean() > 0:
            cps = cps * (cal.calibrant_intensity / float(cps.mean()))
        calibrant_trace = SyntheticTrace(times_s=np.asarray(t.times_s, dtype=float),
                                         count_rates_cps=cps, label=t.label)

    n_points_trace = int(next(iter(dls.values())).trace_times_s.size) if dls else 0
    return ConsistencyTuple(
        dls=dls, sls=sls, calibrant_trace=calibrant_trace,
        mw=mw, rg_nm=rg_nm, a2_mol_mL_per_g2=a2_mol_mL_per_g2, rh_nm=rh_nm,
        kd_mL_g=kd_mL_g, angles_deg=angles,
        concentrations_g_per_mL=[float(c) for c in sls.concentrations_g_per_mL],
        static_intensity_cps=truth, cal=cal, dn_dc=dn_dc,
        exact_mean=exact_mean, trace_cv=trace_cv,
        n_trace_points=n_points_trace,
        max_count_rate_cps=(max(truth.values()) if truth else 0.0))


@dataclass
class ModeResolvedTuple:
    """Two-mode correlograms, matched traces and per-angle static intensities
    from ONE ground truth -- the mode-resolved scattering oracle.

    `ConsistencyTuple`'s sibling, not an extension of it: that record's truth
    block is Zimm-shaped (one population's mw/rg/a2), while this one's truth is
    the PARTITION -- per-angle per-mode excess Rayleigh ratios whose fractions
    are the DLS amplitudes by construction. The static model is two-component:

      * the FAST mode's excess is angle-flat, dR_f(theta) = const (Sedlak's own
        phenomenology, and the flatness diagnostic's positive case);
      * the SLOW mode's follows the Guinier-type form
        dR_s(theta) = dR_s0 / (1 + Rg_s^2 q^2 / 3), so the per-angle amplitude
        fractions are q-DEPENDENT and carry exactly the known `slow_rg_nm` --
        the amplitude-Guinier fit recovers it in closed form at zero noise
        (1/dR_s is linear in q^2).

    The mode fractions are domain-free: the k_c sin(theta) (n/n_std)^2 factor
    converting excess counts to dR is shared by both modes at one angle, so
    A_i on raw excess counts equals A_i on Rayleigh ratios -- which is what
    lets one truth serve the DLS amplitudes AND the static partition.

    The slow mode's DYNAMICS are an independent truth choice (a domain-like
    scatterer can relax q-independently while its static envelope carries a
    size): by default q-independent, crossing the fast branch at 82 degrees --
    the association-breaking configuration stays the tested one.

    `dls` is keyed by concentration and includes 0.0 (the solvent blank), so
    injecting it lands the blank in the reference slot by the slot rule every
    membership change applies (`Workspace.attach_run`). Traces are intensity-matched
    exactly as in `ConsistencyTuple` (same unit convention: intensity IS a count rate in cps;
    the calibrant trace makes the convention self-evidencing).
    """
    dls: Dict[float, MultiAngleDLS]                 # {0.0: blank, c: two-mode}
    sls: SyntheticSLSSet                            # the SAME intensities, statically
    calibrant_trace: Optional[SyntheticTrace]
    # per-angle ground truth (angle -> value)
    a_fast: Dict[float, float]                      # intensity fractions (sum to 1)
    a_slow: Dict[float, float]
    dr_fast_cm_inv: Dict[float, float]              # per-mode excess Rayleigh truth
    dr_slow_cm_inv: Dict[float, float]
    dr_total_cm_inv: Dict[float, float]             # = fast + slow by construction
    static_intensity_cps: Dict[Tuple[float, float], float]   # (c, angle) -> counts
    gamma_fast_s_inv: Dict[float, float]
    gamma_slow_s_inv: Dict[float, float]
    # scalar truth
    slow_rg_nm: float                               # what amplitude-Guinier recovers
    a_fast_q0: float                                # fast fraction at q -> 0
    rh_fast_nm: float
    d_fast_m2_s: float
    slow_kind: str                                  # 'q_independent' | 'diffusive'
    rh_slow_dynamic_nm: float                       # NaN for a q-independent slow mode
    crossing_angle_deg: float                       # NaN when the modes never cross
    concentration_g_per_mL: float
    angles_deg: List[float]
    cal: CalibrationSpec
    dn_dc: float
    # honesty / diagnostics
    exact_mean: bool
    trace_cv: float
    max_count_rate_cps: float


def build_mode_resolved_tuple(
        *, slow_rg_nm: float = 120.0, a_fast_q0: float = 0.3,
        excess_cps_90: float = 2.4e5,
        rh_fast_nm: float = 5.0,
        gamma_slow_s_inv: Optional[float] = None,
        rh_slow_nm: Optional[float] = None,
        crossing_angle_deg: Optional[float] = None,
        concentration_g_per_mL: float = 0.005,
        angles_deg: Sequence[float] = tuple(DEFAULT_DLS_ANGLES),
        wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
        temperature_K: float = DEFAULT_TEMPERATURE_K,
        n_solvent: float = DEFAULT_N_SOLVENT,
        viscosity_Pa_s: float = DEFAULT_VISCOSITY_PA_S,
        dn_dc: float = DEFAULT_DN_DC,
        cal: Optional[CalibrationSpec] = None,
        solvent_intensity_90_cps: float = DEFAULT_SOLVENT_INTENSITY_90,
        beta: float = 0.85, noise_level: float = 0.0, n_points: int = 200,
        trace_duration_s: float = 60.0, trace_dt_s: float = 0.05,
        trace_cv: float = 0.03, exact_mean: bool = True,
        include_calibrant_trace: bool = True,
        polymer_name: str = '', solvent_name: str = '',
        label: str = 'Mode-resolved tuple',
        seed: Optional[int] = None, **axis_kw) -> ModeResolvedTuple:
    """Build the linked two-mode set with its partition ground truth.

    The static truth is set by three knobs: `slow_rg_nm` (the slow mode's
    Guinier size), `a_fast_q0` (the fast mode's intensity fraction at q -> 0)
    and `excess_cps_90` (the total excess count rate at 90 degrees, fixing the
    absolute scale). The slow mode's DYNAMICS mirror `build_two_mode_dls`'s
    contract: at most one of `gamma_slow_s_inv` / `rh_slow_nm` /
    `crossing_angle_deg`; with none given, q-independent crossing at 82
    degrees (the Provencher & Stepanek configuration -- rank-based
    association's breaking case stays the tested one).

    Deliberately a SIBLING of `build_consistency_tuple` sharing its low-level
    blocks: the two-component static model above is not expressible through
    `build_sls_set`'s single (mw, rg, a2) form, and forcing mode truth into
    `ConsistencyTuple` as Optionals would make every consumer None-check.
    """
    if not (math.isfinite(a_fast_q0) and 0.0 < a_fast_q0 < 1.0):
        raise ValueError(
            f"a_fast_q0 must be a fraction strictly between 0 and 1, got "
            f"{a_fast_q0!r}.")
    if not (math.isfinite(slow_rg_nm) and slow_rg_nm > 0):
        raise ValueError(
            f"slow_rg_nm must be a positive finite size, got {slow_rg_nm!r}.")
    if not (math.isfinite(excess_cps_90) and excess_cps_90 > 0):
        raise ValueError(
            f"excess_cps_90 must be a positive finite count rate, got "
            f"{excess_cps_90!r}.")
    n_specs = sum(v is not None
                  for v in (gamma_slow_s_inv, rh_slow_nm, crossing_angle_deg))
    if n_specs > 1:
        raise ValueError(
            "Give at most one of gamma_slow_s_inv, rh_slow_nm and "
            "crossing_angle_deg — they are three ways to specify the ONE "
            "slow mode's dynamics."
        )

    cal = cal or CalibrationSpec(wavelength_nm=wavelength_nm)
    k_c = cal.k_c()
    ri2 = (n_solvent / cal.n_standard) ** 2
    angles = [float(a) for a in angles_deg]
    conc = float(concentration_g_per_mL)

    # --- static truth in the dR domain -------------------------------------
    # dR_f = F (flat); dR_s(theta) = S * P_s(theta), P_s = 1/(1 + Rg^2 q^2/3).
    # F/(F+S) = a_fast_q0 at q -> 0 fixes the ratio; the total excess counts at
    # 90 deg fix the scale (counts = dR / (k_c sin(theta) ri2), the
    # sample_intensity inversion).
    def _p_slow(angle: float) -> float:
        q = phys.scattering_vector_q(angle, wavelength_nm, n_solvent)   # nm^-1
        return 1.0 / (1.0 + slow_rg_nm * slow_rg_nm * q * q / 3.0)

    ratio_f_over_s = a_fast_q0 / (1.0 - a_fast_q0)          # F / S
    s90 = math.sin(math.radians(90.0))
    denom = (ratio_f_over_s + _p_slow(90.0))
    S = excess_cps_90 * k_c * s90 * ri2 / denom
    F = S * ratio_f_over_s

    dr_fast = {a: F for a in angles}
    dr_slow = {a: S * _p_slow(a) for a in angles}
    dr_total = {a: dr_fast[a] + dr_slow[a] for a in angles}
    a_fast_map = {a: dr_fast[a] / dr_total[a] for a in angles}
    a_slow_map = {a: dr_slow[a] / dr_total[a] for a in angles}

    truth: Dict[Tuple[float, float], float] = {}
    for a in angles:
        base = solvent_intensity(a, solvent_intensity_90_cps)
        s = math.sin(math.radians(a))
        truth[(0.0, a)] = base
        truth[(conc, a)] = base + dr_total[a] / (k_c * s * ri2)

    intensities = {
        0.0: np.array([truth[(0.0, a)] for a in angles], dtype=float),
        conc: np.array([truth[(conc, a)] for a in angles], dtype=float),
    }
    sls = SyntheticSLSSet(
        angles_deg=np.asarray(angles, dtype=float),
        concentrations_g_per_mL=[0.0, conc], intensities=intensities,
        label=label, polymer_name=polymer_name, solvent_name=solvent_name,
        temperature_K=temperature_K, wavelength_nm=wavelength_nm,
        n_solvent=n_solvent, dn_dc=dn_dc, cal=cal,
        kind='single_concentration')

    # --- dynamic truth (mirrors build_two_mode_dls's slow-mode contract) ----
    d_fast = phys.stokes_einstein_diffusion_coefficient(
        rh_fast_nm * 1e-9, temperature_K, viscosity_Pa_s)

    def _gamma_at(angle: float, d: float) -> float:
        q = phys.scattering_vector_q_m(angle, wavelength_nm, n_solvent)
        return d * (q * q)               # `*`, not `**` (the Python-scalar trap)

    if rh_slow_nm is not None:
        slow_kind = 'diffusive'
        d_slow = phys.stokes_einstein_diffusion_coefficient(
            rh_slow_nm * 1e-9, temperature_K, viscosity_Pa_s)
        gamma_slow = {a: _gamma_at(a, d_slow) for a in angles}
        crossing = float('nan')

        def _slow_rh_at(_angle: float) -> float:
            return float(rh_slow_nm)
    else:
        slow_kind = 'q_independent'
        if gamma_slow_s_inv is None:
            theta_c = 82.0 if crossing_angle_deg is None else float(crossing_angle_deg)
            q_c = phys.scattering_vector_q_m(theta_c, wavelength_nm, n_solvent)
            gamma_slow_s_inv = d_fast * q_c * q_c
        gamma_slow_s_inv = float(gamma_slow_s_inv)
        rh_slow_nm = float('nan')
        gamma_slow = {a: gamma_slow_s_inv for a in angles}
        sin_half = (math.sqrt(gamma_slow_s_inv / d_fast)
                    * (wavelength_nm * 1e-9) / (4.0 * math.pi * n_solvent))
        crossing = (2.0 * math.degrees(math.asin(sin_half))
                    if 0.0 < sin_half <= 1.0 else float('nan'))

        def _slow_rh_at(angle: float) -> float:
            # the effective-Rh bookkeeping of a constant rate (the
            # two_mode_populations trick); never a size claim
            q = phys.scattering_vector_q_m(angle, wavelength_nm, n_solvent)
            d_eff = gamma_slow_s_inv / (q * q)
            return phys.stokes_einstein_rh(
                d_eff, temperature_K, viscosity_Pa_s) * 1e9

    # Per-angle populations with PER-ANGLE weights -- the q-dependent slow
    # amplitude is this builder's whole point, so the constant-weight
    # `two_mode_populations` is not reused.
    def _pops(angle: float) -> List[SyntheticPopulation]:
        return [SyntheticPopulation(rh_nm=rh_fast_nm, weight=a_fast_map[angle]),
                SyntheticPopulation(rh_nm=_slow_rh_at(angle),
                                    weight=a_slow_map[angle])]

    # The blank is an independent measurement: its correlograms take the module's
    # second-run band, never the sample's seed (sample-minus-blank must not cancel the
    # noise to zero). Traces follow the per-concentration band, k = 0 for the blank.
    k = int(round(conc * 1e6))
    dls: Dict[float, MultiAngleDLS] = {}
    # Each run's static truth is the brightness its correlograms are drawn at (when a
    # noise model consumes a rate) AND the mean its traces are matched to -- one dict,
    # handed to both, so the matcher's agreement guard cannot fire here.
    sample_intensity_cps = {a: truth[(conc, a)] for a in angles}
    blank_intensity_cps = {a: truth[(0.0, a)] for a in angles}
    built = _tuple_multi_angle(
        _pops, angles_deg=angles, wavelength_nm=wavelength_nm,
        solvent_refractive_index=n_solvent, temperature_K=temperature_K,
        viscosity_Pa_s=viscosity_Pa_s, beta=beta, noise_level=noise_level,
        n_points=n_points, label='{0} c={1:g}'.format(label, conc),
        concentration_g_per_mL=conc, seed=seed,
        intensity_cps=sample_intensity_cps, run_duration_s=trace_duration_s, **axis_kw)
    dls[conc] = with_intensity_matched_traces(
        built, sample_intensity_cps,
        duration_s=trace_duration_s, dt_s=trace_dt_s, trace_cv=trace_cv,
        exact_mean=exact_mean,
        seed=(None if seed is None else seed + 2_000_000_000 + k * 100_000))
    blank = _tuple_multi_angle(
        # bookkeeping population: the blank must be loadable as a run
        [SyntheticPopulation(rh_nm=1.0, weight=1.0)],
        angles_deg=angles, wavelength_nm=wavelength_nm,
        solvent_refractive_index=n_solvent, temperature_K=temperature_K,
        viscosity_Pa_s=viscosity_Pa_s, beta=beta, noise_level=noise_level,
        n_points=n_points, label='{0} blank'.format(label),
        concentration_g_per_mL=0.0,
        seed=(None if seed is None else seed + 500_000),
        intensity_cps=blank_intensity_cps, run_duration_s=trace_duration_s, **axis_kw)
    dls[0.0] = with_intensity_matched_traces(
        blank, blank_intensity_cps,
        duration_s=trace_duration_s, dt_s=trace_dt_s, trace_cv=trace_cv,
        exact_mean=exact_mean,
        seed=(None if seed is None else seed + 2_000_000_000))

    calibrant_trace = None
    if include_calibrant_trace:
        t = build_count_rate_trace(
            duration_s=trace_duration_s, dt_s=trace_dt_s,
            mean_kHz=cal.calibrant_intensity / KCPS_TO_CPS, trace_cv=trace_cv,
            seed=(None if seed is None else seed + 30000),
            label='calibrant (toluene)')
        cps = np.asarray(t.count_rates_cps, dtype=float)
        if exact_mean and cps.mean() > 0:
            cps = cps * (cal.calibrant_intensity / float(cps.mean()))
        calibrant_trace = SyntheticTrace(
            times_s=np.asarray(t.times_s, dtype=float),
            count_rates_cps=cps, label=t.label)

    return ModeResolvedTuple(
        dls=dls, sls=sls, calibrant_trace=calibrant_trace,
        a_fast=a_fast_map, a_slow=a_slow_map,
        dr_fast_cm_inv=dr_fast, dr_slow_cm_inv=dr_slow,
        dr_total_cm_inv=dr_total, static_intensity_cps=truth,
        gamma_fast_s_inv={a: _gamma_at(a, d_fast) for a in angles},
        gamma_slow_s_inv=gamma_slow,
        slow_rg_nm=float(slow_rg_nm), a_fast_q0=float(a_fast_q0),
        rh_fast_nm=float(rh_fast_nm), d_fast_m2_s=float(d_fast),
        slow_kind=slow_kind, rh_slow_dynamic_nm=float(rh_slow_nm),
        crossing_angle_deg=float(crossing),
        concentration_g_per_mL=conc, angles_deg=angles, cal=cal, dn_dc=dn_dc,
        exact_mean=exact_mean, trace_cv=trace_cv,
        max_count_rate_cps=(max(truth.values()) if truth else 0.0))


def build_sls_set(*, mw: float, rg_nm: float, a2_mol_mL_per_g2: float,
                  angles_deg: Sequence[float], concentrations_g_per_mL: Sequence[float],
                  wavelength_nm: float, temperature_K: float, n_solvent: float,
                  dn_dc: float, cal: CalibrationSpec, solvent_intensity_90: float,
                  noise_level: float = 0.0, seed: Optional[int] = None,
                  blank_noise_level: float = 0.0, blank_seed: Optional[int] = None,
                  polymer_name: str = '', solvent_name: str = '', label: str = '',
                  kind: str = 'zimm',
                  form_factor_model: str = 'guinier',
                  ellipsoid_axial_ratio: float = 1.0,
                  m: Optional[float] = None,
                  r_core_nm: Optional[float] = None, r_outer_nm: Optional[float] = None,
                  m1: Optional[float] = None, m2: Optional[float] = None,
                  dn_dc_in_files: bool = True,
                  concentration_form: str = 'first-order',
                  noise_profile=None, replicate: int = 0) -> SyntheticSLSSet:
    """Build an SLS intensity set (a Zimm grid or a single-angle/-concentration slice).

    The solvent reference (c = 0) is always included as the first concentration; it
    is what the analysis subtracts to form the excess Rayleigh ratio.

    THE NOISE. Each ``c > 0`` intensity is drawn as I (1 + noise_level f z), z a standard
    normal draw, f the factor ``noise_profile`` gives its angle (`sls_noise_profile`: a
    preset's name in `SLS_NOISE_PROFILES`, an `SLSNoiseProfile`, or None for flat, f = 1),
    so ``noise_level`` is the median relative scatter over the set's angles. ``replicate``
    is which run of a replicate set this is (`build_replicate_sls_sets`): run r draws its
    concentrations' streams r past the single set's, so run 0 is the single set itself.

    ``dn_dc_in_files=False`` builds a dn/dc-LESS set: the intensities still use
    ``dn_dc`` (the physics needs a contrast), but the written file and an injected
    measurement carry none, so the analysis takes the K = 1 arbitrary-scale path.

    THE BLANK (``blank_noise_level``, ``blank_seed``). ``noise_level`` reaches the
    ``c > 0`` rows only, so at the defaults the ``c = 0`` solvent reference is EXACT and
    identical across runs -- a sample can then be pushed arbitrarily close to its blank
    and the excess still recovers cleanly, because the blank it subtracts is perfect. No
    instrument's is: two blanks of one cell measured minutes apart can differ by
    several percent.
    ``blank_noise_level`` is the fractional scatter on that row, and ``blank_seed``
    draws it from a stream INDEPENDENT of ``seed`` -- so two sets from one spec, built
    with two blank seeds, differ in the blank alone: one is the blank that was
    SUBTRACTED, the other the blank that was TRUE. The defaults are an exact blank
    (0.0) on the stream derived from ``seed``.

    `form_factor_model` selects the angular model of the generated intensities:
    'guinier' (default, the small-qRg Zimm expansion) or the full form factor
    'sphere' / 'debye' / 'ellipsoid' / 'mie' / 'core_shell' — the latter emitting genuine
    large-qRg (or, for Mie/core-shell, large-x/high-contrast) curvature that the Form factor P(q)
    fit recovers and Zimm/Berry cannot (see `excess_rayleigh`). `ellipsoid_axial_ratio` (eps =
    polar/equatorial) applies to 'ellipsoid'; `m` (= n_solute/n_solvent) is REQUIRED for 'mie';
    the core/outer radii `r_core_nm`/`r_outer_nm` and contrasts `m1`/`m2` (= n_core/n_solvent,
    n_shell/n_solvent) are REQUIRED for 'core_shell'. `concentration_form` ('first-order', the
    default, or the 'bilinear-squared' planted truth of the four-column Berry fit) is
    `excess_rayleigh`'s.
    """
    require_noise_level(noise_level)
    require_noise_level(blank_noise_level, 'blank_noise_level')
    profile = sls_noise_profile(noise_profile)
    if not (isinstance(replicate, (int, np.integer)) and 0 <= replicate < 100_000):
        raise ValueError(
            f"replicate must be a whole number from 0 to 99999, so its seed offset stays "
            f"inside its concentration's band; got {replicate!r}.")
    k_c = cal.k_c()
    angles = np.asarray([float(a) for a in angles_deg], dtype=float)
    factors = profile.factors(angles)
    concs = sorted({float(c) for c in concentrations_g_per_mL})
    if not any(c == 0.0 for c in concs):
        concs = [0.0] + concs
    intensities: Dict[float, np.ndarray] = {}
    for c in concs:
        I = np.array([sample_intensity(
            a, c, mw, rg_nm, a2_mol_mL_per_g2, wavelength_nm=wavelength_nm,
            n_solvent=n_solvent, dn_dc=dn_dc, k_c=k_c, n_standard=cal.n_standard,
            i_ref_90=solvent_intensity_90,
            form_factor_model=form_factor_model,
            ellipsoid_axial_ratio=ellipsoid_axial_ratio, m=m,
            r_core_nm=r_core_nm, r_outer_nm=r_outer_nm, m1=m1, m2=m2,
            concentration_form=concentration_form)
            for a in angles], dtype=float)
        if c > 0:
            # Per-POINT seeding (the trace path's rule): one stream per concentration,
            # keyed on the concentration value, so editing the ladder never moves the
            # noise of the points already on it.
            level = noise_level * factors
            stream = (None if seed is None
                      else seed + 1_000_000_000 + int(round(c * 1e6)) * 100_000
                      + int(replicate))
        else:
            # The blank is its own measurement, so it gets its own level and its own
            # stream: `blank_seed` when given, else the module's +500_000 blank band
            # (see the seeding convention in the module docstring). Independence is the
            # whole point -- a blank drawn from the sample's stream would move whenever
            # the ladder moved, which defeats a blank measured on its own. The noise
            # profile shapes the sample rows only; the blank's scatter is flat.
            level = blank_noise_level
            stream = (blank_seed if blank_seed is not None
                      else (None if seed is None else seed + 500_000 + int(replicate)))
        if np.any(level):
            rng = np.random.default_rng(stream)
            I = I * (1.0 + level * rng.standard_normal(I.size))
        intensities[c] = np.clip(I, 1.0, None)
    # A Mie set records the solute RI (n_solute = m * n_solvent); a core-shell set records the
    # CORE (m1) and SHELL (m2) indices -- so an injected artifact is fittable end-to-end. None
    # for every other model.
    solute_ri = shell_ri = None
    if form_factor_model == 'mie' and m is not None:
        solute_ri = float(m) * n_solvent
    elif form_factor_model == 'core_shell' and m1 is not None and m2 is not None:
        solute_ri = float(m1) * n_solvent
        shell_ri = float(m2) * n_solvent
    return SyntheticSLSSet(
        angles_deg=angles, concentrations_g_per_mL=concs, intensities=intensities,
        label=label, polymer_name=polymer_name, solvent_name=solvent_name,
        temperature_K=temperature_K, wavelength_nm=wavelength_nm, n_solvent=n_solvent,
        dn_dc=dn_dc, cal=cal, kind=kind, solute_refractive_index=solute_ri,
        shell_refractive_index=shell_ri, dn_dc_in_files=bool(dn_dc_in_files),
        blank_noise_level=float(blank_noise_level), blank_seed=blank_seed,
        noise_level=float(noise_level), noise_profile=profile, replicate=int(replicate))


@dataclass
class ReplicateSLSSets:
    """N repeat SLS sets of ONE sample, plus the seed they share.

    Every run has the same optics, conditions, angles, concentration ladder, calibration and
    noise profile and differs only in its noise draw, so the runs loaded together are the
    replicate series an SLS shape fit reads directly: each (angle, concentration) group then
    holds one point per run, and their spread is the noise
    (`analysis.sls.ellipsoid_form_factor_analysis`).
    """
    runs: List[SyntheticSLSSet]
    n_replicates: int
    seed: Optional[int]


def build_replicate_sls_sets(*, n_replicates: int, seed: Optional[int] = None,
                             **set_kw) -> ReplicateSLSSets:
    """``n_replicates`` independent repeats of one SLS set, each `build_sls_set` with the
    arguments ``set_kw`` and ``seed``.

    Run r is ``build_sls_set(replicate=r)``, its concentration streams r past the single
    set's (the module's seeding convention), so run 0 is the single set built from the same
    seed and adding a run never moves the noise of the ones already built. Each run's blank
    is its own measurement, drawn from its own stream when ``blank_noise_level`` is set, or
    the one stream ``blank_seed`` names for every run. An unseeded call draws ``seed`` and
    records it, so the whole set reproduces from that one value.
    """
    n = int(n_replicates)
    if n < 2:
        raise ValueError(
            f"a replicate set needs at least two runs, the fewest whose spread is a noise "
            f"estimate; got n_replicates={n_replicates!r}.")
    if seed is None:
        seed = draw_seed()
    runs = [build_sls_set(seed=seed, replicate=k, **set_kw) for k in range(n)]
    return ReplicateSLSSets(runs=runs, n_replicates=n, seed=seed)


# ===========================================================================
# Depolarized light scattering (DPLS / DDLS) builders
# ===========================================================================

# Static: a VV/VH intensity pair from a chosen depolarization ratio rho_v (vertical incident
# light). rho_v is the ground truth; delta^2 and the Cabannes f are what the static analysis
# must return for it. Their closed forms (Chu, *Laser Light Scattering* 2nd ed. 1991) are
# replicated in `_depolarized_derived` rather than imported, deliberately: it leaves the
# generate->analyze round trip an independent check of them. (Their home is
# physics/constants.py, which this file DOES import for the physics it shares.)

# Dynamic (DDLS): paired VV + VH multi-angle correlograms for a rod or an ellipsoid. The VV
# correlogram is planted with its isotropic term only, decaying at q^2 D_t (the source's VV
# also carries an anisotropic term at q^2 D_t + 6 D_r); the VH decay carries the rotational
# term 6 D_r (Berne & Pecora 2000 Eqs. 7.3.17-7.3.18; Zero & Pecora 1982 Eqs. III.1/III.2). D_t and D_r come from the dimensions via Tirado & Garcia de
# la Torre 1984 / Tanford 1961 + Koenig 1975 (physics.constants). The VH correlogram runs
# through the SAME size-based generator via an angle-dependent EFFECTIVE radius chosen so its
# single exponential has exactly Gamma_VH -- bookkeeping only, never written out.
@dataclass
class DepolarizedPair:
    """A static VV/VH intensity pair (arbitrary units) + its ground-truth anisotropy.

    Only the ratio I_VH / I_VV = rho_v is physical; ``i_vv`` is an arbitrary reference
    level (the SLS Cabannes readout takes both intensities and forms the ratio). There
    is no loadable file for a static pair -- it surfaces as a ground-truth readout the
    user copies into the SLS anisotropy panel.
    """
    i_vv: float
    i_vh: float
    rho_v: float                       # I_VH / I_VV (vertical incident)
    rho_u: float                       # 2 rho_v / (1 + rho_v) (natural-light equiv.)
    optical_anisotropy_sq: float       # delta^2 = 5 rho_v / (3 - 4 rho_v)
    cabannes_isotropic_factor: float   # f = 1 - (4/3) rho_v
    dark_count: float = 0.0


def _depolarized_derived(rho_v: float) -> Tuple[float, float, float]:
    """``(rho_u, delta^2, f_iso)`` for a depolarization ratio -- the ONE home for the
    three closed forms, so the strict builder and the intensity form cannot drift apart.

    Each caller passes the quantity IT is responsible for: the intensity form passes the
    ratio it recovered, the strict builder passes the ratio its guard checked. That is the
    whole point of the split: gating these on a re-derived value while the guard checked a
    different one would size the gate to a different expression than the one the guard
    validated, and it would silently NaN legal input.

    Range-gated, not pole-gated. The poles (rho_v = -1, 3/4) are exact zeros in the two
    denominators, but the NEIGHBOURHOOD is the hazard: past them the closed forms return
    finite, plausible, WRONG numbers (delta^2 goes negative, rho_u comes back positive),
    so both degrade to nan outside their domain rather than reporting nonsense as ground
    truth. Note the ranges differ -- rho_u's is CLOSED at 3/4, delta^2's is half-open.

    The forms and ranges are replicated here rather than imported: their home is
    ``physics/constants.py`` (``RHO_V_DEPOLARIZATION_LIMIT`` plus the three closed
    forms), and hand-writing them keeps the generate -> analyze round trip an
    independent check instead of a tautology. Note this file DOES import that module as
    ``phys``, so the duplication is a deliberate choice, not an oversight.
    """
    rho_u = (2.0 * rho_v / (1.0 + rho_v)) if 0.0 <= rho_v <= 0.75 else float('nan')
    delta_sq = ((5.0 * rho_v / (3.0 - 4.0 * rho_v))
                if 0.0 <= rho_v < 0.75 else float('nan'))
    return rho_u, delta_sq, 1.0 - (4.0 / 3.0) * rho_v


def build_depolarized_pair_from_intensities(i_vv: float, i_vh: float, *,
                                            dark_count: float = 0.0) -> DepolarizedPair:
    """Static VV/VH pair straight from the two measured intensities.

    The primitive form, and the instrument-faithful one: a photometer reads I_VV and
    I_VH, and rho_v = (I_VH - dark)/(I_VV - dark) falls out of the pair, so there is no
    range left to check. NO physicality check -- the caller owns the physics. rho_v may
    come out negative (I_VH below the dark count: an over-subtracted baseline) or at or
    above the 3/4 depolarization limit (polarizer/analyzer leakage). Both are real
    instrument conditions, and both are generated on request. Only the RATIO is
    physical; ``i_vv`` is an arbitrary reference level, exactly as for the strict
    builder.

    Outside [0, 3/4] rho_u and delta^2 degrade to nan (see ``_depolarized_derived``).
    For FINITE input that is what the static analysis returns for the same pair, so
    ground truth and analysis agree field for field. The Cabannes factor is linear in
    rho_v, so for finite rho_v it is always reported, raw, and may sit outside [0, 1].

    The dark-subtracted I_VV must be POSITIVE and FINITE -- the same requirement
    ``depolarization_ratio`` enforces, and for the same reasons, so the generator and the
    analysis accept exactly the same pairs. Zero leaves rho_v undefined. NEGATIVE means
    the polarized channel read below its own dark count, so both intensities are noise
    and the ratio of two noise floors is not a depolarization (it comes out looking
    healthy: I_VV=1e3, I_VH=1.4e3, dark=2e3 gives rho_v = 0.6, delta^2 = 5.0, no flag).
    Non-finite launders a broken input into a clean answer -- an infinite I_VV gives
    rho_v = vh/inf = 0.0, a perfectly isotropic scatterer with no correction and no flag,
    the input ``analysis.depolarization.depolarization_ratio`` refuses for the same reason.

    "The caller owns the physics" licenses relaxing PHYSICALITY, never arithmetic
    well-definedness. Note only the DENOMINATOR is guarded: a non-finite or
    below-dark I_VH is a real reading (a saturated or dropped VH channel, or the
    over-subtracted baseline this module exists to generate), and the range gates above
    already withhold the derived fields for it.
    """
    vv, vh, dark = float(i_vv), float(i_vh), float(dark_count)
    # One predicate on one computation: `vv - dark` is the quantity the division uses,
    # so the guard is on it, never on either input alone.
    if not (math.isfinite(vv - dark) and vv - dark > 0.0):
        raise ValueError(
            f"dark-subtracted I_VV must be a positive finite number for rho_v to be "
            f"defined; got i_vv={i_vv!r} with dark_count={dark_count!r}.")
    rho_v = (vh - dark) / (vv - dark)
    rho_u, delta_sq, f_iso = _depolarized_derived(rho_v)
    return DepolarizedPair(i_vv=vv, i_vh=vh, rho_v=rho_v, rho_u=rho_u,
                           optical_anisotropy_sq=delta_sq,
                           cabannes_isotropic_factor=f_iso, dark_count=dark)


def build_depolarized_pair(*, rho_v: float,
                           i_vv_ref: float = DEFAULT_CALIBRANT_INTENSITY,
                           dark_count: float = 0.0) -> DepolarizedPair:
    """Static VV/VH intensity pair from a target depolarization ratio ``rho_v``.

    ``i_vh`` is built so ``(i_vh - dark)/(i_vv - dark)`` recovers ``rho_v``, so the SLS
    Cabannes analysis returns the given ``rho_v`` (and hence delta^2, f). ``rho_v`` must
    be in the physical range [0, 3/4) (delta^2 diverges at 3/4).

    This is the STRICT builder: the range check is the only thing it adds over
    ``build_depolarized_pair_from_intensities``, and it is the property the clean
    corpus's trustworthiness rests on. To build a pair with no range restriction -- a
    leaky polarizer at rho_v >= 3/4, an over-subtracted baseline at rho_v < 0 -- call
    the intensity form and own the physics yourself.

    The derived fields are computed from the CHECKED ``rho_v``, not from the ratio
    re-read off the emitted intensities, and the stored ``rho_v`` is the checked value.
    The two differ: ``i_vh = dark + rho_v*(i_vv - dark)`` rounds the small term to the
    spacing of ``dark``, so reading the ratio back carries an error of about
    ``ulp(dark)/(i_vv - dark)`` -- up to 2e-12 at dark_count = 99998.2, and enough at any
    dark_count to push an ``rho_v`` just under 3/4 over the pole. Gating the closed forms
    on the re-read value would therefore NaN input this function had just accepted. So a
    caller who recomputes the ratio from ``i_vv``/``i_vh`` may see the last bits differ
    from ``rho_v``; the stored value is the one that was validated.
    """
    if not (0.0 <= rho_v < 0.75):
        raise ValueError(
            f"depolarization ratio rho_v must be in [0, 3/4); got {rho_v:g}.")
    i_vv = float(i_vv_ref)
    dark = float(dark_count)
    if not (math.isfinite(i_vv - dark) and i_vv - dark > 0.0):
        raise ValueError(
            f"dark-subtracted I_VV must be a positive finite number for rho_v to be "
            f"defined; got i_vv_ref={i_vv_ref!r} with dark_count={dark_count!r}.")
    rho_u, delta_sq, f_iso = _depolarized_derived(float(rho_v))
    return DepolarizedPair(i_vv=i_vv, i_vh=dark + rho_v * (i_vv - dark),
                           rho_v=float(rho_v), rho_u=rho_u,
                           optical_anisotropy_sq=delta_sq,
                           cabannes_isotropic_factor=f_iso, dark_count=dark)


def rod_diffusion(length_m: float, diameter_m: float, temperature_K: float,
                  viscosity_Pa_s: float):
    """Translational D_t (m^2/s), rotational D_r (rad^2/s), and (p, nu, delta_perp) of a
    rigid cylinder. Thin wrapper over physics.constants (Tirado & Garcia de la Torre
    1984). Raises outside the fitted axial-ratio range 2 < p < 30, where the end-effect
    polynomials are unsupported.
    """
    p = length_m / diameter_m
    if not phys.rod_aspect_ratio_valid(p):
        raise ValueError(
            f"axial ratio p = L/d = {p:.3g} is outside the rod model's validity "
            f"range 2 < p < 30 (Theory Guide §3.6.5); pick different "
            f"L, d.")
    nu, delta_perp = phys.rod_end_corrections(p)
    d_t = phys.rod_translational_diffusion(length_m, diameter_m,
                                           temperature_K, viscosity_Pa_s)
    d_r = phys.rod_rotational_diffusion(length_m, diameter_m,
                                        temperature_K, viscosity_Pa_s)
    return d_t, d_r, p, nu, delta_perp


def sphere_diffusion(radius_m: float, temperature_K: float,
                     viscosity_Pa_s: float):
    """Translational D_t (m^2/s), rotational D_r (rad^2/s), and axial ratio (1.0) of a
    sphere. Thin wrapper over physics.constants -- D_t Stokes-Einstein, D_r
    Stokes-Einstein-Debye (D_r = kT / (8 pi eta R^3)).

    The sphere is the DPLS shape model with ONE unknown, which is what makes it the
    natural control for the other two: R from D_r and R from D_t must agree, so
    ``analysis.depolarization.sphere_dimensions_from_diffusion`` must return a
    sphericity ratio of 1. This wrapper is the strict builder's sphere path, so that
    exact ground truth is reachable without hand-computing D_r.
    """
    d_t = phys.stokes_einstein_diffusion_coefficient(
        radius_m, temperature_K, viscosity_Pa_s)
    d_r = phys.sphere_rotational_diffusion(radius_m, temperature_K, viscosity_Pa_s)
    return d_t, d_r, 1.0


def ellipsoid_diffusion(polar_semi_axis_m: float, equatorial_radius_m: float,
                        temperature_K: float, viscosity_Pa_s: float):
    """Translational D_t (m^2/s), end-over-end rotational D_perp (rad^2/s), and axial
    ratio p = a/b of an ellipsoid of revolution. Thin wrapper over physics.constants
    (D_t Tanford 1961; D_perp Koenig 1975 -- the end-over-end tumbling DDLS observes).
    a = polar (symmetry) semi-axis, b = equatorial radius.
    """
    a, b = polar_semi_axis_m, equatorial_radius_m
    d_t = phys.ellipsoid_translational_diffusion(a, b, temperature_K, viscosity_Pa_s)
    d_r = phys.ellipsoid_rotational_diffusion(a, b, temperature_K, viscosity_Pa_s)
    return d_t, d_r, a / b


def _lognormal_scale_grid(spread_cv: float, n_grid: int = 25):
    """Discretize a log-normal spread of a LINEAR dimension into (scale, weight) pairs.

    ``spread_cv`` is the coefficient of variation of the dimension, converted to the
    log-space width exactly (sigma_ln = sqrt(ln(1 + CV^2))) and sampled on a geometric
    grid spanning +/-3 sigma_ln, i.e. ~99.7 % of the mass -- the same convention
    ``analysis.utilities.generate_synthetic_correlogram`` uses for a polydisperse
    population, INCLUDING the ``pdf * r`` Jacobian a geometric grid needs (omitting it
    shifts the emitted geometric mean by -8 % at CV = 0.3). Weights sum to 1.

    Returned as SCALE FACTORS about 1.0 rather than as sizes, because a DDLS body has
    two dimensions that must scale together: a polydisperse rod is a distribution of
    LENGTHS at fixed axial ratio, not a distribution of shapes.
    """
    sigma_ln = math.sqrt(math.log(1.0 + spread_cv ** 2))
    lo, hi = math.exp(-3.0 * sigma_ln), math.exp(3.0 * sigma_ln)
    scales = np.geomspace(lo, hi, n_grid)
    pdf = (1.0 / (scales * sigma_ln * math.sqrt(2.0 * math.pi))) * \
        np.exp(-(np.log(scales)) ** 2 / (2.0 * sigma_ln ** 2))
    w = pdf * scales                 # geometric-grid Jacobian: dr = r d(ln r)
    return scales, w / w.sum()


def vh_effective_population(d_t, d_r, *, wavelength_nm: float,
                           n_solvent: float, temperature_K: float,
                           viscosity_Pa_s: float,
                           weights: Optional[Sequence[float]] = None):
    """Return a callable ``angle_deg -> [SyntheticPopulation]`` whose Stokes-Einstein
    decay equals Gamma_VH(angle) = q^2 D_t + 6 D_r, so the generated single exponential
    carries the rotational term. The effective radius is pure bookkeeping (never written
    out); reading it back as a "size" is meaningless -- DDLS works with decay rates.

    ``d_t`` and ``d_r`` may be scalars (one body) or EQUAL-LENGTH sequences (a
    polydisperse body: one rate pair per component, with ``weights``, default
    equal). The polydisperse form is built component by component
    rather than by spreading one effective radius, because D_t and D_r do not scale
    with the same power of the dimension -- D_t goes as 1/R and D_r as 1/R^3 for a
    sphere -- so a log-normal spread of the EFFECTIVE radius is not the spread any real
    size distribution produces.
    """
    d_ts = np.atleast_1d(np.asarray(d_t, dtype=float))
    d_rs = np.atleast_1d(np.asarray(d_r, dtype=float))
    if d_ts.size != d_rs.size:
        raise ValueError(
            f"d_t and d_r must have the same number of components; got "
            f"{d_ts.size} and {d_rs.size}.")
    w = (np.full(d_ts.size, 1.0 / d_ts.size) if weights is None
         else np.asarray(weights, dtype=float))
    if w.size != d_ts.size:
        raise ValueError(
            f"weights must have one entry per rate pair; got {w.size} for "
            f"{d_ts.size} components.")

    def pops(angle_deg: float) -> List[SyntheticPopulation]:
        q = phys.scattering_vector_q_m(angle_deg, wavelength_nm, n_solvent)
        out = []
        for dt_i, dr_i, w_i in zip(d_ts, d_rs, w, strict=True):
            d_eff = dt_i + 6.0 * dr_i / (q * q)      # so q^2 * d_eff = Gamma_VH
            rh_eff_nm = phys.stokes_einstein_rh(
                d_eff, temperature_K, viscosity_Pa_s) * 1e9
            out.append(SyntheticPopulation(rh_nm=rh_eff_nm, weight=float(w_i)))
        return out
    return pops


@dataclass
class DDLSSet:
    """A paired VV + VH multi-angle correlogram set for DDLS (rotational diffusion).

    VV carries only translation (Gamma = q^2 D_t) unless a rotating share of its amplitude
    is planted (`build_ddls_set_from_diffusion`'s `vv_rotating_share`); VH carries the
    extra 6 D_r rotational term. Ground truth (shape, dimensions, D_t, D_r, axial ratio,
    Rh_t) is stored for the readout; the analysis reads D_t off the VV runs and D_r off
    the VH runs (`analysis.depolarization.analyze_ddls`). ``dims_nm`` is (L, d) for a rod
    and (a, b) for an ellipsoid.
    """
    vv: MultiAngleDLS
    vh: MultiAngleDLS
    shape: str                         # 'rod' | 'ellipsoid'
    dims_nm: Tuple[float, float]
    d_t_m2_s: float
    d_r_rad2_s: float
    axial_ratio: float
    rh_t_nm: float
    # Polydisperse sets only. One rate pair per component
    # with its weight; the scalar `d_t_m2_s` / `d_r_rad2_s` above are then the
    # WEIGHTED MEANS, which is what the first cumulant of each channel recovers
    # (Gamma_VV = q^2 <D_t>, Gamma_VH = q^2 <D_t> + 6 <D_r>, both linear in the rates).
    # A monodisperse set leaves these empty rather than storing a one-element copy, so
    # `if set.component_weights:` is the honest test for "is this polydisperse".
    size_spread_cv: float = 0.0
    d_t_components_m2_s: Tuple[float, ...] = ()
    d_r_components_rad2_s: Tuple[float, ...] = ()
    component_weights: Tuple[float, ...] = ()


def build_ddls_set_from_diffusion(d_t_m2_s, d_r_rad2_s, *,
                                  angles_deg: Sequence[float], wavelength_nm: float,
                                  n_solvent: float, temperature_K: float,
                                  viscosity_Pa_s: float, beta: float = 0.9,
                                  vh_noise_level: float = 0.02, n_points: int = 200,
                                  seed: Optional[int] = None, label: str = 'DDLS',
                                  shape: str = 'unspecified',
                                  dims_nm: Optional[Tuple[float, float]] = None,
                                  axial_ratio: Optional[float] = None,
                                  concentration_g_per_mL: float = 0.0,
                                  weights: Optional[Sequence[float]] = None,
                                  size_spread_cv: float = 0.0,
                                  baseline: float = 0.0,
                                  vv_rotating_share: float = 0.0) -> DDLSSet:
    """Paired VV/VH multi-angle set from the two diffusion rates directly.

    The primitive form. DDLS measures RATES -- Gamma_VV = q^2 D_t and
    Gamma_VH = q^2 D_t + 6 D_r -- and every particle model in this module exists only to
    produce a (D_t, D_r) pair. Taking that pair itself generates data for models the
    library does not implement (a wormlike chain, a literature (D_t, D_r) table, a
    different end-correction scheme) and for rate pairs no rigid body produces at all.
    NO physicality check -- the caller owns the physics. D_r may be zero or negative
    (Gamma_VH at or below Gamma_VV, which a weak VH channel yields from noise alone),
    and the pair need not be reproducible by any rod or ellipsoid.

    Two arithmetic requirements survive, and they are Stokes-Einstein's rather than this
    function's: ``d_t_m2_s`` must be positive and finite (the VV channel is built from
    the Stokes radius it implies), and the VH effective radius needs
    d_t + 6 d_r / q^2 > 0 at EVERY requested angle -- so a negative D_r has to stay
    small against q^2 D_t at the LOWEST angle. Either violation raises out of
    ``physics.constants`` at the operation, not from a screen added here.

    ``shape``, ``dims_nm`` and ``axial_ratio`` are carried into the returned ground
    truth as LABELS only; nothing is derived from them. Left unset they read
    'unspecified' and nan, which is the honest answer when the caller started from rates
    and never had a geometry.

    ``concentration_g_per_mL`` is likewise a label -- DDLS reads rates, and nothing here
    depends on c. It is settable because the workspace groups a sample WITHOUT
    concentration (core.workspace.sample_group_key), so two sets at two concentrations
    land in one sample, and generating that pair is the only way to exercise the
    identity refusal in the controller's DDLS averaging. Default 0.0.

    POLYDISPERSE SETS. ``d_t_m2_s`` and ``d_r_rad2_s`` may
    each be a SEQUENCE of equal length -- one rate pair per component of a size
    distribution -- with ``weights`` (default equal). Both channels are then genuine
    multi-population sums rather than the single exponentials of a monodisperse body
    (VV one population, VH one effective one). The reported scalar
    ``d_t_m2_s`` / ``d_r_rad2_s`` on the
    result are the WEIGHTED MEANS, because both channels' first cumulants are linear in
    the rates (Gamma_VV = q^2 <D_t>; Gamma_VH = q^2 <D_t> + 6 <D_r>), so those means are
    exactly what an ideal analysis of the pair recovers. ``size_spread_cv`` is carried
    as a LABEL here (the rates-first form never saw a dimension); ``build_ddls_set``
    sets it from the spread it actually applied.

    ``baseline`` plants the same flat g2-1 offset as :func:`build_correlogram` on BOTH
    channels' correlograms (0.0 = none), which is what lets a DDLS run be checked
    against a user-placed baseline region.

    ``vv_rotating_share`` plants the VV field correlation of an optically anisotropic
    particle: a share f of its amplitude decays at q^2 D_t + 6 D_r, the rest at q^2 D_t.
    Berne & Pecora 2000, Eq. 7.3.17, p. 122, prints the VV function as that sum of two
    exponentials, weights alpha^2 and (4/45) beta^2; f is given here directly, the second
    weight's share of the two. The rotating part is the VH channel's own population
    (`vh_effective_population`), at each component's weight. 0.0 (the default) plants the
    single VV exponential exactly as before; f must lie in [0, 1).
    """
    dims = ((float('nan'), float('nan')) if dims_nm is None
            else (float(dims_nm[0]), float(dims_nm[1])))
    p = float('nan') if axial_ratio is None else float(axial_ratio)
    d_ts = np.atleast_1d(np.asarray(d_t_m2_s, dtype=float))
    d_rs = np.atleast_1d(np.asarray(d_r_rad2_s, dtype=float))
    if d_ts.size != d_rs.size:
        raise ValueError(
            f"d_t_m2_s and d_r_rad2_s must have the same number of components; got "
            f"{d_ts.size} and {d_rs.size}.")
    w = (np.full(d_ts.size, 1.0 / d_ts.size) if weights is None
         else np.asarray(weights, dtype=float))
    if w.size != d_ts.size:
        raise ValueError(
            f"weights must have one entry per rate pair; got {w.size} for "
            f"{d_ts.size} components.")
    if not (np.all(np.isfinite(w)) and np.all(w > 0)):
        raise ValueError("weights must all be positive and finite.")
    w = w / w.sum()
    f_rot = float(vv_rotating_share)
    if not (0.0 <= f_rot < 1.0):
        raise ValueError(
            f"vv_rotating_share is the share of the VV amplitude that decays with the "
            f"rotation, 0 <= f < 1; got {vv_rotating_share!r}.")
    # The reported truth is the weighted mean, which is what the VH channel's first
    # cumulant recovers -- its Gamma is linear in the rates -- and the VV channel's at
    # f = 0; at f > 0 the VV first cumulant is q^2 D_t + f 6 D_r (derived from Berne &
    # Pecora 2000, Eq. 7.3.17), whose slope against q^2 is the planted D_t and whose
    # intercept is f 6 D_r. For one component this is the component itself, bit for bit,
    # so a monodisperse call is unchanged.
    d_t = float(d_ts[0]) if d_ts.size == 1 else float(np.sum(w * d_ts))
    d_r = float(d_rs[0]) if d_rs.size == 1 else float(np.sum(w * d_rs))
    rh_t_nm = phys.stokes_einstein_rh(d_t, temperature_K, viscosity_Pa_s) * 1e9
    common = dict(angles_deg=angles_deg, wavelength_nm=wavelength_nm,
                  solvent_refractive_index=n_solvent, temperature_K=temperature_K,
                  viscosity_Pa_s=viscosity_Pa_s, beta=beta, n_points=n_points,
                  concentration_g_per_mL=float(concentration_g_per_mL),
                  baseline=float(baseline))
    vv_pops = [SyntheticPopulation(
        rh_nm=phys.stokes_einstein_rh(float(dt_i), temperature_K,
                                      viscosity_Pa_s) * 1e9, weight=float(w_i))
        for dt_i, w_i in zip(d_ts, w, strict=True)]
    rotating = vh_effective_population(d_ts, d_rs, wavelength_nm=wavelength_nm,
                                       n_solvent=n_solvent, temperature_K=temperature_K,
                                       viscosity_Pa_s=viscosity_Pa_s, weights=w)
    if f_rot == 0.0:
        vv_at_angle = vv_pops
    else:
        def vv_at_angle(angle_deg: float) -> List[SyntheticPopulation]:
            # Eq. 7.3.17's two terms: the translating share at q^2 D_t, the rotating share
            # at q^2 D_t + 6 D_r, each component at its own weight.
            return ([replace(pop, weight=(1.0 - f_rot) * pop.weight) for pop in vv_pops]
                    + [replace(pop, weight=f_rot * pop.weight)
                       for pop in rotating(angle_deg)])
    vv = build_multi_angle_dls(
        vv_at_angle, noise_level=0.0, label=f'{label} VV', seed=seed, **common)
    vh = build_multi_angle_dls(
        rotating, noise_level=vh_noise_level, label=f'{label} VH',
        seed=(None if seed is None else seed + 500_000), **common)
    poly = d_ts.size > 1
    return DDLSSet(vv=vv, vh=vh, shape=shape, dims_nm=dims,
                   d_t_m2_s=d_t, d_r_rad2_s=d_r, axial_ratio=p, rh_t_nm=rh_t_nm,
                   size_spread_cv=float(size_spread_cv),
                   d_t_components_m2_s=(tuple(float(x) for x in d_ts) if poly else ()),
                   d_r_components_rad2_s=(tuple(float(x) for x in d_rs) if poly else ()),
                   component_weights=(tuple(float(x) for x in w) if poly else ()))


DDLS_SHAPES = ('rod', 'ellipsoid', 'sphere')


def _shape_diffusion(shape: str, x_nm: float, y_nm: float,
                     temperature_K: float, viscosity_Pa_s: float):
    """(D_t, D_r, axial_ratio) for one body of the named shape, dimensions in nm.

    The one place the three shape models are dispatched, so the monodisperse and the
    polydisperse paths cannot drift apart -- a polydisperse set is this function called
    once per scale factor, not a second transcription of the same three branches.
    """
    if shape == 'rod':
        d_t, d_r, p, _nu, _dp = rod_diffusion(
            x_nm * 1e-9, y_nm * 1e-9, temperature_K, viscosity_Pa_s)
    elif shape == 'ellipsoid':
        d_t, d_r, p = ellipsoid_diffusion(
            x_nm * 1e-9, y_nm * 1e-9, temperature_K, viscosity_Pa_s)
    elif shape == 'sphere':
        d_t, d_r, p = sphere_diffusion(x_nm * 1e-9, temperature_K, viscosity_Pa_s)
    else:
        raise ValueError(
            f"shape must be one of {DDLS_SHAPES}; got {shape!r}.")
    return d_t, d_r, p


def build_ddls_set(*, shape: str, dims_nm: Tuple[float, float],
                   angles_deg: Sequence[float], wavelength_nm: float, n_solvent: float,
                   temperature_K: float, viscosity_Pa_s: float, beta: float = 0.9,
                   vh_noise_level: float = 0.02, n_points: int = 200,
                   seed: Optional[int] = None, label: str = 'DDLS',
                   concentration_g_per_mL: float = 0.0,
                   size_spread_cv: float = 0.0, n_size_grid: int = 25) -> DDLSSet:
    """Build a paired VV/VH multi-angle correlogram set for a rod, ellipsoid or sphere.

    ``dims_nm`` is (L, d) for ``shape='rod'`` (Tirado), (a, b) for
    ``shape='ellipsoid'`` (Perrin), or (R, R) for ``shape='sphere'`` -- a sphere has one
    dimension, and the two entries must be EQUAL rather than the second being quietly
    ignored, because a body with two different semi-axes is an ellipsoid and that is the
    shape to ask for. The VV set is generated clean (it is the D_t ground truth); the VH
    set carries the rotational term and the (weak-signal) ``vh_noise_level``.

    This is the STRICT builder: the dimensions go through ``rod_diffusion`` /
    ``ellipsoid_diffusion`` / ``sphere_diffusion``, so the rod's Tirado-fitted
    2 < p < 30 range still raises here and the (D_t, D_r) handed on is by construction a
    real rigid body's. For a set built from rates no rigid body produces, call
    ``build_ddls_set_from_diffusion`` and own the physics yourself.

    POLYDISPERSITY (``size_spread_cv``). Non-zero spreads the
    body's dimensions log-normally about ``dims_nm`` at FIXED shape -- a polydisperse
    rod is a distribution of lengths at one axial ratio, not a distribution of shapes --
    and evaluates the shape model at each scale, so every component carries its own
    exact (D_t, D_r). That matters: D_t goes as 1/R and D_r as 1/R^3, so no single
    spread of one effective radius reproduces the pair, which is why the knob lives here
    (where the geometry is known) and not on the rates-first builder. ``n_size_grid``
    sets the discretization; the grid spans +/-3 sigma_ln, as the correlogram kernel's
    own polydisperse populations do.
    """
    return _ddls_set_for_shape(
        shape=shape, dims_nm=dims_nm, angles_deg=angles_deg, wavelength_nm=wavelength_nm,
        n_solvent=n_solvent, temperature_K=temperature_K, viscosity_Pa_s=viscosity_Pa_s,
        beta=beta, vh_noise_level=vh_noise_level, n_points=n_points, seed=seed,
        label=label, concentration_g_per_mL=concentration_g_per_mL,
        size_spread_cv=size_spread_cv, n_size_grid=n_size_grid, baseline=0.0)


def _ddls_set_for_shape(*, shape, dims_nm, angles_deg, wavelength_nm, n_solvent,
                        temperature_K, viscosity_Pa_s, beta, vh_noise_level, n_points,
                        seed, label, concentration_g_per_mL, size_spread_cv, n_size_grid,
                        baseline: float) -> DDLSSet:
    """`build_ddls_set`'s body, with the flat offset the rates-first builder plants.

    Private so the strict builder keeps its exact public signature while the Depolarized
    artifact can still carry the generator's Baseline offset: the offset is applied by
    `build_ddls_set_from_diffusion`, the one place a DDLS set's correlograms are built,
    after the strict shape checks here have run."""
    x_nm, y_nm = float(dims_nm[0]), float(dims_nm[1])
    if shape == 'sphere' and x_nm != y_nm:
        raise ValueError(
            f"a sphere has ONE dimension: pass dims_nm=(R, R); got "
            f"({x_nm!r}, {y_nm!r}). Two different semi-axes is an ellipsoid — use "
            f"shape='ellipsoid'.")
    if not (math.isfinite(size_spread_cv) and size_spread_cv >= 0):
        raise ValueError(
            f"size_spread_cv must be a finite number >= 0, got {size_spread_cv!r}.")
    # Refused, not clamped, and refused for the SPREAD as a whole rather than for the
    # array index that happens to break first. The grid spans +/-3 sigma_ln, so a
    # two-point grid is nothing but its own tails and a one-point grid is only the LOWER
    # tail -- `np.geomspace(lo, hi, 1)` returns `[lo]`, so the set would report the lower
    # tail's D_t while `component_weights` still said monodisperse. Below three points
    # there is no interior point to be a median of.
    if size_spread_cv > 0 and n_size_grid < 3:
        raise ValueError(
            f"n_size_grid must be at least 3 to represent a spread (the grid spans "
            f"+/-3 sigma_ln, so fewer points are its tails and nothing else); got "
            f"{n_size_grid!r} with size_spread_cv={size_spread_cv!r}.")
    if size_spread_cv == 0:
        d_t, d_r, p = _shape_diffusion(shape, x_nm, y_nm,
                                       temperature_K, viscosity_Pa_s)
        rates_t, rates_r, weights = d_t, d_r, None
    else:
        scales, weights = _lognormal_scale_grid(size_spread_cv, n_size_grid)
        # Every scale goes through the SAME shape model, so the axial ratio is one
        # number for the whole distribution and the rod validity range is checked at
        # every component (the smallest and largest included) rather than at the median
        # alone -- the guard has to cover the bodies actually generated.
        pairs = [_shape_diffusion(shape, x_nm * f, y_nm * f,
                                  temperature_K, viscosity_Pa_s) for f in scales]
        rates_t = [q[0] for q in pairs]
        rates_r = [q[1] for q in pairs]
        p = pairs[len(pairs) // 2][2]
    return build_ddls_set_from_diffusion(
        rates_t, rates_r, angles_deg=angles_deg, wavelength_nm=wavelength_nm,
        n_solvent=n_solvent, temperature_K=temperature_K,
        viscosity_Pa_s=viscosity_Pa_s, beta=beta, vh_noise_level=vh_noise_level,
        n_points=n_points, seed=seed, label=label,
        shape=shape, dims_nm=(x_nm, y_nm), axial_ratio=p,
        concentration_g_per_mL=concentration_g_per_mL,
        weights=weights, size_spread_cv=size_spread_cv, baseline=baseline)


@dataclass
class DepolarizedArtifact:
    """The full "Depolarized (VV/VH)" artifact: a static intensity pair (drives the SLS
    Cabannes readout) + a dynamic VV/VH correlogram set (drives DDLS)."""
    pair: DepolarizedPair
    ddls: DDLSSet


def build_depolarized(*, rho_v: float, shape: str, dims_nm: Tuple[float, float],
                      angles_deg: Sequence[float], wavelength_nm: float, n_solvent: float,
                      temperature_K: float, viscosity_Pa_s: float, beta: float = 0.9,
                      vh_noise_level: float = 0.02, n_points: int = 200,
                      i_vv_ref: float = DEFAULT_CALIBRANT_INTENSITY,
                      seed: Optional[int] = None, label: str = 'DDLS',
                      concentration_g_per_mL: float = 0.0,
                      baseline: float = 0.0) -> DepolarizedArtifact:
    """Compose the static pair + the dynamic DDLS set into one artifact. `baseline` is a
    flat offset planted on both the VV and the VH correlograms (the generator's Baseline
    offset field), through the rates-first builder; 0 is the textbook set."""
    pair = build_depolarized_pair(rho_v=rho_v, i_vv_ref=i_vv_ref)
    ddls = _ddls_set_for_shape(
        shape=shape, dims_nm=dims_nm, angles_deg=angles_deg, wavelength_nm=wavelength_nm,
        n_solvent=n_solvent, temperature_K=temperature_K, viscosity_Pa_s=viscosity_Pa_s,
        beta=beta, vh_noise_level=vh_noise_level, n_points=n_points, seed=seed, label=label,
        concentration_g_per_mL=concentration_g_per_mL, size_spread_cv=0.0,
        n_size_grid=25, baseline=baseline)
    return DepolarizedArtifact(pair=pair, ddls=ddls)


# ===========================================================================
# Branching-architecture series builder (Cross-Sample g / h / n feature)
# ===========================================================================
_ARCH_K, _ARCH_NU = 0.05, 0.5             # the exact linear law Rg = k * Mw^nu (nm, g/mol)


def g_star(f: int) -> float:
    """Regular f-arm star contraction factor g = (3f-2)/f^2 (Zimm & Stockmayer 1949 Eq. 15a)."""
    return (3 * f - 2) / f ** 2


def g_random_fraction(n: float, f: int) -> float:
    """Scattering g for a randomly-branched FRACTION of f-functional branch units carrying
    n branch units per molecule (Zimm & Stockmayer 1949 Eqs. 47a/47b = Burchard Eqs. 65/66).
    Only f=3 and f=4 have the tabulated closed form; other functionalities are unsupported."""
    if f == 3:
        return ((1.0 + n / 7.0) ** 0.5 + 4.0 * n / (9.0 * math.pi)) ** -0.5
    if f == 4:
        return ((1.0 + n / 6.0) ** 0.5 + 4.0 * n / (3.0 * math.pi)) ** -0.5
    raise ValueError(f'random-branching fraction g is tabulated only for f=3,4, got {f!r}')


def build_architecture_series() -> Dict[str, dict]:
    """``{name: dict(mw, rg, rh, a2, role, model, f, n, g)}`` -- a homologous LINEAR
    Rg-Mw series (Rg = 0.05 Mw^0.5), two regular stars, and two randomly-branched
    fractions (tri- and tetra-functional), to exercise the Cross-Sample Architecture tab.
    ``model``/``f``/``n`` document the ground-truth architecture behind each Branched
    sample's g; they do not enter the written instrument files. The branched Mw all sit
    inside the linear reference span [1e5, 9e5] so the g -> n/f_eff inversion is anchored.
    """
    def rg_lin(mw):
        return _ARCH_K * mw ** _ARCH_NU

    series: Dict[str, dict] = {}
    for mw, rho in [(1.0e5, 1.5), (4.0e5, 1.5), (9.0e5, 1.5)]:       # linear coil, rho=1.5
        rg = rg_lin(mw)
        series[f'PS linear {mw/1e3:.0f}k'] = dict(
            mw=mw, rg=round(rg, 3), rh=round(rg / rho, 3), a2=1.2e-4,
            role='linear', model=None, f=None, n=None, g=None)
    for mw, f, rho in [(2.0e5, 3, 1.40), (6.0e5, 4, 1.35)]:          # regular stars
        g = g_star(f)
        rg = rg_lin(mw) * math.sqrt(g)
        series[f'PS star {f}-arm'] = dict(
            mw=mw, rg=round(rg, 3), rh=round(rg / rho, 3), a2=1.0e-4,
            role='branched', model='regular_star', f=f, n=None, g=round(g, 4))
    for name, mw, f, n, rho in [
            ('PS random tri', 3.0e5, 3, 6, 1.42),                    # trifunctional, n=6
            ('PS random tetra', 7.0e5, 4, 4, 1.38)]:                 # tetrafunctional, n=4
        g = g_random_fraction(n, f)
        rg = rg_lin(mw) * math.sqrt(g)
        model = 'random_tri' if f == 3 else 'random_tetra'
        series[name] = dict(
            mw=mw, rg=round(rg, 3), rh=round(rg / rho, 3), a2=1.0e-4,
            role='branched', model=model, f=f, n=n, g=round(g, 4))
    return series


# ===========================================================================
# Alpha-selection gap-case dataset (stresses CONTIN's regularization selector)
# ===========================================================================
# Correlograms the Clean/Messy homologous series lacks: a broad/polydisperse unimodal, a
# closely-spaced bimodal, and a well-separated bimodal at three noise levels. They exercise
# CONTIN alpha selection (GCV / L-curve / F-test) on the hard inversion cases -- a broad mode
# that legitimately needs heavier smoothing, and noisy bimodals a poor selector over-smooths
# into a single peak. (name, populations, noise level, seed, sample label.)
ALPHA_SELECTION_CASES = [
    ('DLS - Broad unimodal (Rh 50nm, CV 0.5)',
     [SyntheticPopulation(rh_nm=50.0, weight=1.0, spread_cv=0.5)],
     0.003, 101, 'Broad unimodal in Water'),
    ('DLS - Close bimodal (40nm + 90nm)',
     [SyntheticPopulation(rh_nm=40.0, weight=1.0),
      SyntheticPopulation(rh_nm=90.0, weight=1.0)],
     0.003, 102, 'Close bimodal in Water'),
    ('DLS - Wide bimodal (30nm + 200nm) noise 0.001',
     [SyntheticPopulation(rh_nm=30.0, weight=1.0),
      SyntheticPopulation(rh_nm=200.0, weight=1.0)],
     0.001, 111, 'Wide bimodal in Water, noise 0.001'),
    ('DLS - Wide bimodal (30nm + 200nm) noise 0.003',
     [SyntheticPopulation(rh_nm=30.0, weight=1.0),
      SyntheticPopulation(rh_nm=200.0, weight=1.0)],
     0.003, 113, 'Wide bimodal in Water, noise 0.003'),
    ('DLS - Wide bimodal (30nm + 200nm) noise 0.010',
     [SyntheticPopulation(rh_nm=30.0, weight=1.0),
      SyntheticPopulation(rh_nm=200.0, weight=1.0)],
     0.010, 120, 'Wide bimodal in Water, noise 0.010'),
]


# ===========================================================================
# Form-factor SETS (SLS form-factor P(q) + paired DLS) for Cross-Sample
# ===========================================================================
# Each sample is an SLS form-factor set + a paired multi-angle DLS whose Rh is Rg / rho for
# a target rho, so fitting the form factor for Rg and a cumulant/Gamma-q2 for Rh and pairing
# them on the Cross-Sample tab reproduces a known rho shape verdict. Two targets are not the
# body's own rho (build_form_factor_series says which). The panel exercises the cross-sample
# tagging axes (test-data/Synthetic/Form-Factor/parameters.txt lists them).
_FF_SPHERE_RG_K = 0.4          # hard-sphere Rg = k * Mw^(1/3) (constant-density sphere), nm
_FF_SPHERE_RG_NU = 1.0 / 3.0
_FF_RHO_SPHERE = 0.775         # sqrt(3/5): hard sphere
_FF_RHO_SOFT = 1.0             # dendrimer / soft sphere / core-shell object
_FF_RHO_COIL = 1.5             # linear random coil (theta)
_FF_RHO_ROD = 2.5              # extended / rod-like


def build_form_factor_series() -> Dict[str, dict]:
    """``{name: dict(mw, rg, rh, a2, model, params, rho, verdict, role, calibrated,
    single_conc, degenerate)}`` — a panel of form-factor SLS sets, each paired with a DLS
    Rh set from a target rho, to drive the Cross-Sample ρ / scaling /
    degenerate-selection surfaces from loadable data. ``rh`` is derived (rg / rho) so the
    ρ shape verdict is what's under test. ``params`` holds the model's shape parameters
    (axial ratio / core+outer radii + contrasts); ``degenerate`` is the fit's expected
    `degenerate` flag: True for the core-shell, whose shape the data leave ambiguous, so
    Cross-Sample offers its Rg and Mw across every shape the data allow and each solution as
    an explicit pick; False elsewhere, the ellipsoid included, whose fit lists several
    solutions and excludes every rival of its best.

    The target rho is the shape's textbook value for the coil and the spheres. For two
    samples it is NOT the body's own: they are fixtures that drive a verdict label, not
    physical bodies, and their Rh is smaller than the body that carries it.

    * 'FF ellipsoid' (axial ratio 3, Rg 120 nm) plants rho = 2.5 for the 'rod / extended'
      label, so Rh = 48 nm against the body's own 81 nm equatorial semi-axis; the
      program's ellipsoid translational diffusion
      (`physics.constants.ellipsoid_translational_diffusion`) gives this body
      Rh ≈ 130 nm, rho ≈ 0.92.
    * 'FF core-shell' (outer radius 90 nm) plants rho = 1.0 for the 'dendrimer / soft
      sphere' label, so Rh equals its contrast-weighted Rg, about 65 nm, inside the
      90 nm outer radius.

    Making them physical would move their verdicts, which is what they exist to show.
    """
    from analysis.form_factor import core_shell_contrast_weighted_rg
    series: Dict[str, dict] = {}

    # --- shape-verdict panel (one Mw each; rho the verdict each fixture targets) --------
    series['FF coil'] = dict(
        mw=8.0e5, rg=55.0, a2=8.0e-5, model='debye', params={},
        rho=_FF_RHO_COIL, verdict='random (Gaussian) coil', role=None,
        calibrated=True, single_conc=False, degenerate=False)
    series['FF ellipsoid'] = dict(
        mw=3.0e6, rg=120.0, a2=5.0e-5, model='ellipsoid',
        params=dict(ellipsoid_axial_ratio=3.0),
        rho=_FF_RHO_ROD, verdict='rod / extended', role=None,
        calibrated=True, single_conc=False, degenerate=False)
    # At Rc35/Ro90 (qRg ~2) a second pair of radii fits within one standard error of the
    # planted one, so the shape is ambiguous: Cross-Sample offers the Rg and Mw across every
    # shape the data allow, and each solution as an explicit pick.
    _rc, _ro, _m1, _m2 = 35.0, 90.0, 1.20, 1.05
    _cs_rg = float(core_shell_contrast_weighted_rg(_rc, _ro, _m1, _m2))
    series['FF core-shell'] = dict(
        mw=4.0e6, rg=round(_cs_rg, 3), a2=6.0e-5, model='core_shell',
        params=dict(r_core_nm=_rc, r_outer_nm=_ro, m1=_m1, m2=_m2),
        rho=_FF_RHO_SOFT, verdict='dendrimer / soft sphere', role=None,
        calibrated=True, single_conc=False, degenerate=True)

    # --- model-dependent scaling series (homologous hard spheres, Rg ~ Mw^(1/3)) --------
    # Tagged Linear so the Cross-Sample scaling plot fits nu ~ 1/3 on a MODEL-DEPENDENT Rg
    # (distinct from the Architecture set's agnostic nu = 0.5).
    for mw in (5.0e5, 1.0e6, 2.0e6):
        rg = _FF_SPHERE_RG_K * mw ** _FF_SPHERE_RG_NU
        series[f'FF sphere {mw/1e6:g}M'] = dict(
            mw=mw, rg=round(rg, 3), a2=7.0e-5, model='sphere', params={},
            rho=_FF_RHO_SPHERE, verdict='hard sphere', role='linear',
            calibrated=True, single_conc=False, degenerate=False)

    # --- apparent variant (single concentration -> the form-factor Rg is apparent) ------
    series['FF sphere apparent'] = dict(
        mw=1.0e6, rg=40.0, a2=7.0e-5, model='sphere', params={},
        rho=_FF_RHO_SPHERE, verdict='hard sphere', role=None,
        calibrated=True, single_conc=True, degenerate=False)

    # --- uncalibrated variant (load in its own session / clear calibration) -------------
    series['FF sphere uncal'] = dict(
        mw=1.0e6, rg=40.0, a2=7.0e-5, model='sphere', params={},
        rho=_FF_RHO_SPHERE, verdict='hard sphere', role=None,
        calibrated=False, single_conc=False, degenerate=False)

    # --- large-Mie latex (the wrong-basin regime) ---------------------------------------
    # A latex sphere (m = 1.585/1.3348 ~ 1.19) at Rg 250 nm puts qRg ~ 7.5, past the first Mie
    # minimum -- the regime where a single-seed Mie fit can land in a WRONG basin with Mw
    # 50-99% off while still reading reliable. Committed so that regime is reachable from
    # in-app ground truth and any grid/tolerance change is exercised end-to-end. Expect the
    # deep-minimum flag: Rg recovers exactly, Mw/A2 read ill-conditioned. Kept LAST -- the
    # per-sample SLS seeds are drawn sequentially from one RNG stream in dict order, so
    # appending (never inserting) leaves the earlier samples' generated files byte-identical.
    series['FF Mie latex'] = dict(
        mw=6.0e5, rg=250.0, a2=2.0e-4, model='mie',
        params=dict(m=1.585 / DEFAULT_N_SOLVENT),
        rho=_FF_RHO_SPHERE, verdict='hard sphere', role=None,
        calibrated=True, single_conc=False, degenerate=False)

    for p in series.values():
        p['rh'] = round(p['rg'] / p['rho'], 3)          # DLS Rh set from the target rho
    return series
