"""
analysis/dls
============

Dynamic light scattering (DLS) correlation-function analysis.

This package recovers particle dynamics from a measured intensity autocorrelation
function g2(tau) - 1. It provides seven analysis methods in two families:

  Parametric models (fit a fixed functional form):
    - fit_cumulants            cumulant expansion, orders 1-4 (linear, the default,
                               or nonlinear)
    - fit_single_exponential   single decay mode
    - fit_double_exponential   two discrete decay modes
    - fit_kww                  Kohlrausch-Williams-Watts (stretched exponential)

  Distribution methods (recover a full decay-rate distribution):
    - fit_nnls                 non-negative least squares (no smoothing)
    - fit_contin               regularized (smoothed) inversion; alpha by robust GCV
                               (the default), the L-curve corner or the F-test
    - fit_lognormal            single-mode lognormal (parametric distribution)

Shared front-end: multi-angle Gamma/q^2, concentration extrapolation, replicate
averaging.

Package layout (everything public is re-exported here, so
`from analysis.dls import fit_cumulants` works):

    _common.py        shared helpers (q, viscosity, tau-window, rh-convert, rms,
                      distribution baseline/beta/grid)
    cumulants.py      fit_cumulants (linear Koppel 1972 + nonlinear Frisken 2001)
    exponentials.py   single / double / KWW fits
    distributions.py  NNLS / CONTIN / lognormal + peaks + Rh<->Gamma axis helper
    angular.py        Gamma-q^2, concentration extrapolation, the per-point fit both
                      run (fit_point -> PointFit), Rh<->Gamma converters
    replicate.py      true-replicate correlogram averaging
    modes.py          mode-resolved dynamics: per-run mode extraction (the mode
                      map), per-family Gamma-q^2 fits, fast/slow amplitude report
    channel_noise.py  the per-channel noise models the fits weight their residuals
                      by, and the per-channel sample-time rule (private names, not
                      re-exported; the synthetic generator draws from them too)

Formulation and conventions
---------------------------
The field autocorrelation is g1(tau) = sum_i A_i exp(-Gamma_i tau), where the
decay rate of a mode is Gamma = D q^2, D is the translational diffusion
coefficient, and q is the scattering vector. The MEASURED quantity is related by
the Siegert relation:

    g2(tau) - 1 = beta |g1(tau)|^2

where beta is the coherence factor (intercept). The single/double/KWW exponential fits
and the nonlinear cumulant fit g2(tau) - 1 directly (beta floating), rather than
linearizing to g1 by taking a square root, because the noise lives on g2 - 1 and a
naive square-root transform distorts that noise and fails where g2 - 1 dips negative
in the baseline. The linear cumulant, `fit_cumulants`' default method, instead fits
ln(g2 - 1) over the high-amplitude retained range, as the cumulant relation below
writes it. The DISTRIBUTION methods (NNLS/CONTIN/lognormal) DO invert
the field ACF g1 -- a Laplace inversion of g1 as a superposition of exponentials -- but recover it with a
SIGN-PRESERVING square root (so the baseline noise stays zero-mean, not rectified
into a pedestal) and statistically WEIGHTED residuals; see analysis/dls/distributions.py.

A consequence of the Siegert relation is a FACTOR OF 2 in the decay exponent of the
PARAMETRIC fits: for a single mode, g2 - 1 = beta exp(-2 Gamma tau), and those fits
carry the factor of 2 explicitly. The distribution methods instead invert g1 with a
single-Gamma kernel exp(-Gamma tau) (no factor of 2). Either way we always report
Gamma as the physical g1 decay rate, from which D = Gamma / q^2 and the hydrodynamic
radius follows by Stokes-Einstein, Rh = kB T / (6 pi eta D).

The cumulant relation (Koppel 1972; Frisken 2001; Salazar et al. 2023 Eqs. 8-9)
in this convention is:

    ln(g2 - 1) = ln(beta) - 2 Gamma tau + mu2 tau^2 - (mu3 / 3) tau^3 + ...

so a weighted polynomial fit of ln(g2 - 1) versus tau yields beta, Gamma, and the
moments directly. PDI = mu2 / Gamma^2; the program treats the cumulant expansion as
reliable only for PDI <= 0.3, its own rule (see CUMULANT_PDI_VALIDITY_LIMIT).

References (in project knowledge)
---------------------------------
  Provencher 1982, Comput. Phys. Commun. 27, 213 and 229  (CONTIN)
  Salazar et al. 2023, the user-friendly DLS GUI paper, + its DLS_GUI.py code.
    Used here as a cross-check, NOT as an authority: their SLSQP sum-constrained
    solver and some implementation details are deliberately not followed (see the
    distribution methods). Where the GUI and the Provencher papers or
    first-principles formulation diverge, this package follows the latter.
  Brookhaven Particle Explorer and TurboCorr DLSW manuals: instrument references for
    the Brookhaven file formats and sampling structure, never a method's source.
  Koppel 1972; Frisken 2001 (cumulants)

Design contract
---------------
Every function is PURE: it takes a DLSMeasurement (and parameters) and returns a
result object. No function plots, writes files, or mutates inputs. Result objects
carry plot-ready arrays (fitted curve, residuals) so plotting/plots.py can render
without recomputation.
"""

from __future__ import annotations

from analysis.dls._common import (
    apply_tau_window,
    d_from_gamma,
    baseline_over_window,
    MIN_DECAY_COMPLETENESS,
    FREE_LINE_FIELDS,
    FREE_LINE_VALUES,
    PooledViscosity,
    pooled_stokes_einstein_inputs,
)
from core.data_models import RATE_LINES
from analysis.dls.cumulants import (
    CUMULANT_MIN_RH_NM,
    CUMULANT_MAX_RH_NM,
    CUMULANT_PDI_VALIDITY_LIMIT,
    CumulantResult,
    fit_cumulants,
)
from analysis.dls.exponentials import (
    DoubleExponentialResult,
    ExponentialMode,
    KWWResult,
    SingleExponentialResult,
    fit_double_exponential,
    fit_kww,
    fit_single_exponential,
)
from analysis.dls.distributions import (
    DEFAULT_AMPLITUDE_FLOOR,
    ContinResult,
    DistributionPeak,
    DistributionResult,
    LCurveResult,
    distribution_axis,
    LobeMean,
    find_distribution_peaks,
    fit_contin,
    fit_lognormal,
    fit_nnls,
    integrate_between,
    lobe_geometric_mean,
    log_grid_step,
    one_node_resolution_log_step,
    peak_lobe_geometric_mean_nm,
    validate_integration_bounds,
)
from analysis.dls.angular import (
    ConcentrationExtrapolationResult,
    GammaQ2Result,
    PointFit,
    analyze_gamma_q2,
    extrapolate_diffusion_vs_concentration,
    fit_point,
    gamma_to_rh_nm,
    rh_nm_to_gamma,
)
from analysis.dls.replicate import (
    AveragedCorrelogramResult,
    AveragedParameter,
    AveragedPeakPosition,
    ReplicateIdentityReport,
    average_distribution_peaks,
    average_fit_parameters,
    average_replicate_correlograms,
    check_replicate_identity,
)
from analysis.dls.modes import (
    MODE_SOURCES,
    AmplitudeRatioResult,
    ModeExtraction,
    ModeFamilyFitResult,
    ModeMapRun,
    ModePoint,
    ModeRunOutcome,
    amplitude_vs_q,
    extract_mode_runs,
    extract_modes,
    fit_mode_family,
    plotted_gamma_s_inv,
)

__all__ = [
    # constants
    'CUMULANT_MIN_RH_NM',
    'CUMULANT_MAX_RH_NM',
    'CUMULANT_PDI_VALIDITY_LIMIT',
    'MIN_DECAY_COMPLETENESS',
    'RATE_LINES',
    'FREE_LINE_FIELDS',
    'FREE_LINE_VALUES',
    # shared helpers
    'baseline_over_window',
    'PooledViscosity',
    'pooled_stokes_einstein_inputs',
    # cumulants
    'CumulantResult',
    'fit_cumulants',
    # exponentials
    'ExponentialMode',
    'SingleExponentialResult',
    'DoubleExponentialResult',
    'KWWResult',
    'fit_single_exponential',
    'fit_double_exponential',
    'fit_kww',
    # distributions
    'DistributionResult',
    'LCurveResult',
    'ContinResult',
    'DistributionPeak',
    'fit_nnls',
    'fit_lognormal',
    'fit_contin',
    'distribution_axis',
    'find_distribution_peaks',
    'integrate_between',
    'LobeMean',
    'lobe_geometric_mean',
    'log_grid_step',
    'one_node_resolution_log_step',
    'peak_lobe_geometric_mean_nm',
    'validate_integration_bounds',
    # angular / front-end
    'GammaQ2Result',
    'ConcentrationExtrapolationResult',
    'gamma_to_rh_nm',
    'rh_nm_to_gamma',
    'analyze_gamma_q2',
    'extrapolate_diffusion_vs_concentration',
    'PointFit',
    'fit_point',
    # replicate averaging
    'AveragedCorrelogramResult',
    'AveragedParameter',
    'AveragedPeakPosition',
    'ReplicateIdentityReport',
    'average_distribution_peaks',
    'average_fit_parameters',
    'average_replicate_correlograms',
    'check_replicate_identity',
    # mode-resolved dynamics (the mode map)
    'DEFAULT_AMPLITUDE_FLOOR',
    'MODE_SOURCES',
    'ModePoint',
    'ModeExtraction',
    'ModeRunOutcome',
    'ModeMapRun',
    'ModeFamilyFitResult',
    'AmplitudeRatioResult',
    'extract_modes',
    'extract_mode_runs',
    'fit_mode_family',
    'plotted_gamma_s_inv',
    'amplitude_vs_q',
    # the delay-window helper used by the headless DLS validators
    'apply_tau_window',
    # D = Gamma/q^2 with its guards (signed for any finite Gamma; NaN for a non-finite
    # Gamma, a q outside the representable range, or a quotient that over- or underflows)
    # -- public so the controller's per-point vetting table computes D with those guards
    # rather than an inline division.
    'd_from_gamma',
]
