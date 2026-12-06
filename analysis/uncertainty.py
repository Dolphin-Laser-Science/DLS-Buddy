"""
analysis/uncertainty.py
=======================

Statistical-uncertainty toolkit for the analysis layer.

Scope and philosophy (see the Theory-and-Equations-Guide, "Uncertainty"):
we report the **statistical** (regression) uncertainty of a fit, and only where the
fitted points are genuinely independent measurements (SLS angle/concentration series,
Gamma-vs-q^2 over angles, D-vs-c over concentrations, the cross-sample scaling fit).
We do NOT manufacture uncertainties where none is defensible: a single-correlogram DLS
dynamic fit (cumulant/single/double/KWW/lognormal) has strongly correlated lag channels
(Schaetzel 1990, p. 304: at count rates of about 10 photons per coherence time and above;
at small count rates the covariance is nearly diagonal, p. 294, and the rule is kept there
as the safe direction), so an ordinary-least-squares covariance from one correlogram
under-reports the truth; that uncertainty belongs to repeat measurements (ISO 22412),
handled by the replicate-averaging path (analysis/dls/replicate.py), not here. Ill-posed inversions (NNLS/CONTIN)
and single data points (single-angle Mw) get no uncertainty.

All functions are pure (NumPy, and SciPy's distributions and root-finder in the
nonlinear-inference section and its digamma function in the variance-function section).
Equations are documented here AND in the
Theory-and-Equations-Guide.

**Nonlinear least squares beyond the linear approximation** (Bates & Watts 1988; Seber & Wild
1989). A nonlinear fit's HC3 standard error rests on the linear approximation about its optimum.
The nonlinear-inference section supplies what the books report beyond it: the profile range
at one standard error (Pedersen 1997's rule, `profile_t_level`) or, at a stated confidence,
Bates & Watts' profile-t interval, and the confidence at which the data exclude a rival value,
by the profile t scale or by the extra-sum-of-squares F test of a nested special case. Every
function there is model-free; the caller supplies the profile sum of squares or the sums of
squares it compares.

Notation: for a linear model y = X b with n points and p parameters and residuals e,
the parameter covariance is the **heteroscedasticity-consistent HC3 "sandwich"**
estimator, in the simplified form Long & Ervin 2000 print (p. 218):

    Cov(b) = (X^T X)^-1 [ sum_i x_i x_i^T e_i^2 / (1 - h_ii)^2 ] (X^T X)^-1,

with leverage h_ii = x_i^T (X^T X)^-1 x_i. MacKinnon & White 1985 named HC3 for the
jackknife form (Eq. 12, p. 309), which also carries a factor (n - 1)/n and a centring term;
the program uses the simplified form. HC3 does NOT assume the points share a
common error variance, so it follows each point's own variance where precision varies
across angles/concentrations (e.g. a per-angle Gamma whose precision changes with q). The
classical sigma^2 (X^T X)^-1 is right under equal noise and reads narrow where the noisier
points sit at the ends of the range: for the slope of five evenly spaced points whose ends
are three times as noisy, the classical ± reads 0.65 of the sampling spread and HC3's 1.21.
Under homoscedastic errors HC3 does NOT reduce to the classical sigma^2 (X^T X)^-1. The
sources print the premise: even then the OLS residuals have E[e_i^2] = sigma^2 (1 - h_ii)
(Long & Ervin 2000, p. 218, Eq. 4; MacKinnon & White 1985, p. 307, Eq. 7). The rest is
this program's derivation from it: E[e_i^2 / (1 - h_ii)^2] = sigma^2 / (1 - h_ii) >= sigma^2,
so under equal noise the HC3 variance of a quantity a^T y exceeds its sampling variance in
expectation, and its ± reads wide on few points by the ratio
sqrt(sum_i a_i^2 / (1 - h_ii) / sum_i a_i^2): 2.45, 1.77, 1.51 and 1.30 for the slope of
three, four, five and seven evenly spaced points (the Theory-and-Equations-Guide §6.1). It
holds in expectation only, and on a single sample HC3 can come
out below the OLS estimate; that the root mean square of a reported SE reads its ratio
against the sampling spread is what invariant 8's Monte-Carlo validation checks. A scalar
f(b) propagates as var(f) = J^T Cov(b) J with J the gradient of f (first-order delta
method).

(X^T X)^-1 is obtained from an SVD of the column-equilibrated design and X^T X is never
formed -- see `_normal_equations`. That is a numerical choice, not a statistical one: the estimator
above is unchanged, but forming the normal equations explicitly squares the condition
number and costs two significant digits per decade instead of one.

The covariance estimator is selectable via an `estimator` argument on the fitters
('hc3', the default, vs 'ols', the classical s^2 (X^T X)^-1). HC3 is the default because
it does not assume equal noise at every point; classical OLS is an opt-in for comparability
with legacy/literature SEs, and reads narrow where the noisier points sit at the ends of the
range (invariant 8 clause A). The choice
is recorded on the fit objects `LinearFit`, `MultiFit` and `ThroughOriginFit` (`.estimator`).
`linear_fit_through_origin` and `covariance_from_jacobian` return bare tuples and do not
record it, nor does `JacobianCovariance`, so a caller that reports their SE records the
estimator it passed.

**The covariance from the points' own standard errors** (`covariance_from_points`, and the
`point_sens` keyword of `linear_fit` and `multilinear_fit`): where each fitted point carries a
measured standard error (`points_carry_measured_se`), the unweighted fit's covariance is
X^+ G G^T X^+T, the points' errors carried through the fit's linear map (`_points_cov`). It
reads no residual and consults no estimator; `LinearFit` and `MultiFit` record which basis
produced their covariance (`.basis`).

**Why a +/- is absent.** Each result that reports one says, beside it, why it is absent: a key
of `core.notes.NO_PM_REASONS` (`*_se_absent`, `se_absent`, `sem_absent`), '' where it is
reported. The key is decided in the branch that withholds, never re-derived from the output:
the count of points against coefficients, a non-finite value, the design's conditioning and
HC3's leverage rule in `_sandwich_cov`, a non-finite value and the design's conditioning in
`covariance_from_points`, a zero variance per coefficient in `_diag_se_and_reason`, and the
replicates' own rules in `replicate_mean_se`. The two tuple
returns have siblings that carry it, `through_origin_fit` and `jacobian_covariance`, and so
does `profile_interval`'s None, `profile_interval_and_reason`.

**This module also owns the shared least-squares PRIMITIVES** — `_normal_equations`
(the single SVD), `_lstsq_coeffs`, and `polyfit_or_nan` — even though the last of those
produces no ± and so sits oddly beside the rest of the toolkit. That is deliberate: each
of them pairs a raising numpy call with the finiteness and conditioning guard sized to
it, and the failure this layout prevents is a guard that drifts onto a different object
than the operation it protects. One home for the primitive means one home for its
guard. Do not tidy them out into a utilities module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, special, stats


# ---------------------------------------------------------------------------
# Linear regression with parameter covariance
# ---------------------------------------------------------------------------

# Estimator vocabulary — one spelling, no drift. The default HC3 does not assume equal
# precision at every point; classical OLS is an opt-in for comparability with
# legacy/literature/spreadsheet SEs and reads narrow where the noisier points sit at the
# ends of the range (invariant 8 clause A).
HC3 = 'hc3'
OLS = 'ols'
_ESTIMATORS = (HC3, OLS)

# Basis vocabulary: what a fit's covariance rests on, recorded on `LinearFit` and `MultiFit`
# (`.basis`). The scatter of the points about the fit, by the estimator above; or the
# points' own standard errors carried through the fit (`covariance_from_points`), where the
# estimator is not consulted.
BASIS_SCATTER = 'scatter'
BASIS_POINTS = 'points'


def _check_estimator(estimator: str) -> None:
    """Refuse an estimator outside `_ESTIMATORS`: a programming error, never data."""
    if estimator not in _ESTIMATORS:
        raise ValueError(f"unknown estimator {estimator!r}; expected one of {_ESTIMATORS}")


# Reporting threshold: the condition-number ceiling for a healthy linear design X. A
# NUMERICAL-health criterion, not a physics threshold and not a magnitude of any fitted
# quantity -- it is measured on the COLUMN-NORMALIZED design (`_design_cond`), so it is
# unit-invariant and reflects genuine collinearity only, not "Mw too large" (invariant 4).
# A healthy design conditions at O(1-100) and float64 loses ~one digit per decade of cond,
# so 1e12 leaves ~4 of ~16 digits: near-singular, yet far above healthy. It targets
# NUMERICAL singularity, not statistical thinness -- sparse but well-separated
# concentrations condition fine. Overridable per-fit (`cond_limit`).
COND_LIMIT = 1e12


# COMPUTABILITY boundary for the COVARIANCE path, distinct from COND_LIMIT above: that one
# says "this extrapolation's VALUE is numerically unreliable, flag it", this one says "we
# cannot compute an honest covariance at all, so withhold the +/-". Its derivation is its
# own (see `_normal_equations`), and it merely coincides in magnitude. Deliberately NOT
# per-fit overridable: `cond_limit` is a reporting preference the caller may tune, whereas
# whether float64 can carry this covariance is not a matter of taste. How the two interact
# for a user, and how the shipped documentation reflects that, is on `_design_cond`.
COV_COND_LIMIT = 1e12

# A leverage within this of 1 is a point that alone pins a parameter, where HC3's weight is
# 0/0 (`_hc3_cov`). Leverages come from the orthonormal U of the SVD, so their roundoff is
# ~1e-15: 1e-10 sits five decades above it and still far from any genuinely high leverage
# (h = 0.99 is 1e-2 away), which keeps its legitimate, large-but-finite HC3 SE.
_HC3_LEVERAGE_ONE_TOL = 1e-10


def _column_equilibrate(X: np.ndarray):
    """Scale each column of X to unit 2-norm; return `(Xn, norms)` with `X = Xn * norms`.

    The single source of the column scaling, shared by `_design_cond` (which reports the
    conditioning) and `_normal_equations` (which inverts). That sharing is the point: the guard and
    the operation it protects then measure THE SAME matrix by the same definition, which a
    `matrix_rank(X)` guard in front of an inversion of X^T X would not (the condition
    number of X^T X is the square of X's).

    A zero-norm column (an all-zero regressor) is itself degenerate; it is left unscaled
    so the matrix stays singular -> cond = inf, the correct verdict.

    The norm is computed SCALED -- each column divided by its own max |entry| before
    squaring -- rather than as a direct sqrt(sum(x^2)). Squaring first breaks at both ends
    of the float range, where an extreme but perfectly representable input would walk
    past the guard: a column of ~1e160 overflows to norm = inf, so a well-conditioned
    design is scaled to zeros, reads cond = inf and has its covariance withheld; a column
    of ~1e-200 underflows to norm = 0 and is then treated as an all-zero regressor.
    `np.linalg.norm` squares the same way and is NOT a fix (it returns inf on the 1e160
    column too).

    The property scaling buys is that the norm is computed without overflow or underflow
    for every column whose NORM is itself representable -- NOT bit-exactness, which neither
    form has, and not immunity for every finite column. A column whose entries approach
    DBL_MAX has a norm of |entry|*sqrt(n) that can exceed it (measured: 1e307 is fine,
    1e308 with n = 5 overflows), and it is then reported degenerate. That verdict is
    correct rather than a residual gap: the parameter variance for such a column is of
    order 1/norm^2, which underflows to exactly 0.0, so the alternative to withholding is
    an SE of precisely zero -- a spuriously perfect uncertainty, the cardinal invariant-8
    failure. Withholding is the honest answer at that end; at 1e160, where the direct form
    breaks, the scaled form computes the norm. It agrees with the direct form to a few
    eps wherever both are representable (measured over random designs across the
    ordinary range of sizes and column scales). Since
    cond is a ratio of singular values of a matrix perturbed at that level, a COND_LIMIT or
    COV_COND_LIMIT verdict can only move for a design already within ~1e-16 of the
    threshold, so the documented "unit 2-norm" definition, COND_LIMIT's meaning and the
    unit-invariance property all stand (the pre-divisor is max|entry|, itself exactly
    proportional to the column's unit, so unit-invariance is preserved exactly).
    """
    scale = np.max(np.abs(X), axis=0) if X.size else np.zeros(X.shape[1])
    nz = scale > 0
    norms = np.zeros(X.shape[1], dtype=float)
    norms[nz] = scale[nz] * np.sqrt(np.sum((X[:, nz] / scale[nz]) ** 2, axis=0))
    safe = np.where(norms > 0, norms, 1.0)
    return X / safe, safe


def _normal_equations(X: np.ndarray):
    """The building blocks every covariance here is formed from, or None when they cannot be
    computed: `(A, U)`, where `A = D^-1 V S^-1` (p x p) and `U` (n x p) come from ONE SVD
    of the COLUMN-EQUILIBRATED design. X^T X is never formed.

    Writing X = Xn D (D the diagonal matrix of column norms) and Xn = U S V^T, every
    quantity the estimators use is a product of these two:

        (X^T X)^-1 = A A^T,          the parameter dispersion
        X^+        = A U^T,          the pseudo-inverse (X^T X)^-1 X^T
        h_ii       = ||U_i||^2,      the leverage of point i (row i of U)

    all exact algebra. The leverage identity holds because h_ii is a diagonal entry of
    the orthogonal projector onto col(X), and col(X D) = col(X) for any invertible
    diagonal D -- so the equilibrated U gives the leverages of the ORIGINAL design.

    **Why factored rather than assembled.** Handing back A and U instead of (X^T X)^-1
    lets each estimator write its covariance as a GRAM product B B^T (see `_hc3_cov`,
    `_ols_cov`), which is positive semi-definite by construction no matter how the
    rounding falls. Assembling (X^T X)^-1 first and sandwiching it does not have that
    property: on a Zimm ladder at cond 2.9e9 the assembled form came back INDEFINITE,
    with negative variances on the diagonal, so `_diag_se` withheld the SE by accident
    (a negative float) rather than by any designed rule -- and HC3 withheld where OLS,
    on the very same design, still reported. The factored form also carries only one
    factor of S^-1 where the assembled one carries two, so it loses one digit per decade
    instead of two.

    The same two-digits-per-decade cancellation is why the leverages come from U. The
    triple product x_i^T (X^T X)^-1 x_i multiplies entries of order cond^2 by entries of
    X and must cancel back to a number in [0, 1]; measured on that same ladder it
    returned h_ii up to 32, summing to 96 where the true values lie in [0, 1] and sum to
    p = 3. From U they are in [0, 1] and sum to the rank by construction.

    Forming the normal equations explicitly "can lead to loss of information in
    finite-precision arithmetic" (Hansen 1998, p. 101, Sec. 5.1.1); concretely the singular values of
    X^T X are the squares of those of X, so cond(X^T X) = cond(X)^2. Equilibrating first
    also removes the arbitrary per-column UNIT scales (q^2 in nm^-2, c in g/mL, intercept
    1), which would otherwise inflate the raw condition number without any genuine
    collinearity -- the same reasoning as `_design_cond`.

    **Where `COV_COND_LIMIT` comes from.** This route loses roughly ONE significant digit
    per decade of cond, measured against an exact rational (`fractions.Fraction`) inverse
    of the same design: cond 2.9e6 -> 1.1e-12 relative error, 2.9e8 -> 7.4e-9, 2.9e9 ->
    1.7e-7, 2.9e11 -> 4.8e-7. Requiring >= 4 significant digits of the covariance -- the
    same usable-precision bar `COND_LIMIT` sets for the coefficients -- puts the ceiling at
    1e12. The two constants therefore agree in magnitude for a stated reason rather than by
    copying: the coefficient path and this covariance path both lose one digit per
    decade, which is what the SVD route buys.

    Returns None -- which the caller turns into a NaN covariance, the honest "cannot
    compute here" of invariant 8 -- in four cases:

      - an EMPTY or UNDERDETERMINED design (no rows, or n < p). The thin SVD of such a
        design yields fewer than p singular values, so reading s[0]/s[-1] would raise
        IndexError on an empty one -- the guard against an uncaught exception throwing one
        itself. n < p also makes X^T X
        singular by construction, so withholding is the right answer on its own terms and
        not merely a shape defence; `_sandwich_cov`'s count of points against coefficients
        reaches the same verdict before it asks for the decomposition.
      - a non-finite entry in X (an infinite/NaN intensity already propagated into the
        design). Checked explicitly: np.linalg.svd RAISES on non-finite input, and so does
        np.linalg.matrix_rank, so a rank-test guard would crash the analysis it was meant
        to protect.
      - the SVD does not converge (LinAlgError). Not reachable for finite input in
        practice; kept as a backstop so no path out of here can raise.
      - cond(Xn) > COV_COND_LIMIT, i.e. the covariance would carry fewer than ~4
        significant digits. A rank-deficient design (collinear columns -- a Zimm/Berry
        [1, q^2, c] fit at a single angle *and* a single concentration, or q^2
        proportional to c; or a nonlinear Jacobian with an unidentifiable parameter) is
        the limiting case of this, with cond = inf, so this subsumes a rank test rather
        than needing one beside it.

    We do NOT fall back to np.linalg.pinv: a pseudo-inverse would hand back a small,
    plausible, UNDER-reported SE for an unidentifiable parameter, the cardinal invariant-8
    failure. Withholding is the honest direction.
    """
    return _normal_equations_and_reason(X)[0]


def _normal_equations_and_reason(X: np.ndarray):
    """`_normal_equations` with why it withheld: `((A, U), '')`, or `(None, reason)` with
    `reason` the key of `core.notes.NO_PM_REASONS` naming the case of its docstring that
    fired: 'no_point_left_over' for an empty or underdetermined design, 'not_finite' for a
    non-finite entry, 'ill_conditioned' for an SVD that does not converge or a design past
    `COV_COND_LIMIT` (inf and NaN included)."""
    n, p = X.shape
    if min(X.shape) == 0 or n < p:
        return None, 'no_point_left_over'
    if not np.all(np.isfinite(X)):
        return None, 'not_finite'
    Xn, norms = _column_equilibrate(X)
    try:
        U, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, 'ill_conditioned'
    # isfinite: an infinite smallest singular value gives cond = nan, which the
    # `not (cond <= LIMIT)` test below would then treat as 'too ill-conditioned' by
    # accident rather than by measurement. inf is the honest verdict for an
    # unusable decomposition.
    cond = (float(s[0] / s[-1])
            if (math.isfinite(s[-1]) and s[-1] > 0) else float('inf'))
    if not (cond <= COV_COND_LIMIT):          # `not <=` also catches a NaN cond
        return None, 'ill_conditioned'
    A = (Vt.T / s) / norms[:, None]           # D^-1 V S^-1
    return (A, U), ''


def _lstsq_coeffs_and_rank(X: np.ndarray, y: np.ndarray):
    """Least-squares coefficients AND the rank the solver actually used.

    The rank is reported because `np.linalg.lstsq` decides, on the RAW design, which
    singular directions to keep -- and that decision is invisible to `_design_cond`, which
    normalizes the columns first (deliberately, so the flag is unit-invariant). At an
    extreme column magnitude the raw singular values span hundreds of decades, `lstsq`
    truncates a direction, and the coefficients returned are the min-norm answer to a
    REDUCED problem. On the Zimm-shaped design `[1e120*ones, 1..5]` the truncated solve's
    residual sum of squares is 10 where a full-rank solve reaches ~1e-30.

    It is a SEPARATE field rather than a contribution to `cond`/`well_conditioned`.
    Folding it in would make the health flag magnitude-dependent, which is exactly what
    column equilibration removes: the conditioning flag must stay invariant to the units
    the columns are in. Conditioning is scale-free collinearity, and "the solver dropped
    a direction" is a different statement. Both can be true at once; they are not the
    same flag.

    Returns `(beta, rank)`, with `rank = 0` alongside the NaN coefficients when the data
    are not finite.

    `np.linalg.lstsq` RAISES `LinAlgError: SVD did not converge` on a non-finite entry in
    the DESIGN -- an opaque crash for something that is simply unanswerable. (A non-finite
    RESPONSE does not raise; it already returns NaN coefficients. The check covers both so
    the two inputs behave alike, but only the design half prevents an exception.) Either
    way there is no least-squares solution, so we return NaN coefficients. Degrading to
    NaN or raising a CLEAR error -- never a bare library exception -- is the house rule
    for extreme-but-representable input.

    What the caller then reports differs between the two, and callers should know it: a
    non-finite DESIGN also drives `_design_cond` to `inf`, so the fit reports
    `well_conditioned = False`; a non-finite RESPONSE leaves the design healthy, so `cond`
    stays finite and `well_conditioned` stays True while every value is NaN. Neither can
    mis-report an uncertainty -- the covariance is all-NaN in both cases, so `se_or_none`
    yields None -- but only the first is described by the conditioning flag.

    The finite check lives here as well as in `_normal_equations` on purpose: the
    coefficient path and the covariance path are separate operations, and each carries
    its own guard.
    """
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        return np.full(X.shape[1], np.nan), 0
    beta, _residues, rank, _sv = np.linalg.lstsq(X, y, rcond=None)
    return beta, int(rank)


def _lstsq_coeffs(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares coefficients only, for callers that do not report a rank flag."""
    return _lstsq_coeffs_and_rank(X, y)[0]


def _rescale_weights(w: np.ndarray) -> np.ndarray:
    """Bring a weight vector into a sane binary exponent range, changing nothing else.

    A huge weight silently ZEROES a `np.polyfit`. Its internal column scaling is
    ``scale = sqrt((lhs*lhs).sum(axis=0))`` with ``lhs = vander * w[:, None]``; at
    ``w ~ 1e160`` the square overflows, ``scale`` becomes ``inf``, ``lhs /= inf`` zeroes
    the design, and the fit returns ``[0, 0, 0]``. In the cumulant path that is
    ``beta = exp(0) = 1`` and ``Gamma = 0``: finite, plausible and wrong, with every
    INPUT finite, so the finiteness check in `polyfit_or_nan` cannot see it. At the far
    tail, ``w ~ 1e-200``, an unscaled ``np.polyfit`` raises ``LinAlgError`` instead.
    Rescaled, both tails fit normally.

    Weights are scale-invariant in least squares: multiplying them all by a constant
    multiplies the objective by that constant and leaves the minimizer alone. So this
    normalization is a mathematical no-op, which is why it is applied unconditionally
    rather than behind a magnitude threshold.

    One boundary does remain: the shift is by a single factor for the whole vector, so a
    weight vector whose own DYNAMIC RANGE exceeds the exponent budget (max/min ~ 2^1074)
    drives its smallest entries subnormal and eventually to zero. `[1e300, 1e-10, 1.0]`
    leaves the middle entry at ~7e-311, subnormal and with about ten bits of precision
    lost. No real `g2-1` amplitude vector spans anything like that range.

    The scale factor is a POWER OF TWO (`frexp`/`ldexp`), not ``max(|w|)``. Halving an
    exponent is exact in binary floating point, so the numbers the engine returns on real
    data are unchanged BIT FOR BIT; dividing by the max would have perturbed the last few
    ulps of every weighted fit in the platform to fix a 1e160 edge case.
    """
    m = float(np.max(np.abs(w))) if w.size else 0.0
    if not (math.isfinite(m) and m > 0):
        return w                       # all-zero (or unusable) weights: nothing to scale
    _, exponent = math.frexp(m)        # m == mantissa * 2**exponent, mantissa in [0.5, 1)
    return np.ldexp(w, -exponent)      # exact: only the binary exponents move


def r_squared_or_nan(ss_res: float, ss_tot: float) -> float:
    """Coefficient of determination 1 - ss_res/ss_tot, or NaN when it is unanswerable.

    Analysis code forms that ratio only here, the same one-call-node discipline
    `polyfit_or_nan` holds over `np.polyfit`: R2 is a criterion several fits report and
    compare verdicts on, so it has one body rather than one per caller.

    isfinite as well as > 0: around |y| ~ 1e155-1e160 there is a window where ss_tot
    overflows to inf while ss_res is still finite, which would report R2 = 1.0 off a
    denominator that is not a representable number. The true R2 in that window IS ~1.0
    (the window only exists when the fit is near-perfect), so this withholds a correct
    value in a physically absurd corner -- robustness, not a correctness fix.

    The guard is on the DENOMINATOR only, deliberately: `ss_res` is left unchecked so a
    NaN numerator rides through to a NaN R2. That is the path by which `polyfit_or_nan`'s
    NaN coefficients reach the result, and closing it would swallow a withheld fit.
    """
    return (1.0 - ss_res / ss_tot
            if (math.isfinite(ss_tot) and ss_tot > 0) else float('nan'))


def polyfit_or_nan(x: np.ndarray, y: np.ndarray, deg: int,
                   w: Optional[np.ndarray] = None) -> np.ndarray:
    """Polynomial coefficients for y ~ p(x), or a NaN vector when they are unanswerable.

    The `_lstsq_coeffs` of the polynomial fits: analysis code calls `np.polyfit` only
    through this helper, so the guard below and the call cannot drift apart.
    Returns coefficients HIGHEST-degree-first, exactly as `np.polyfit` does, so a caller
    can be routed through here without touching how it unpacks the result.

    `np.polyfit` RAISES `LinAlgError: SVD did not converge` on a non-finite entry in the
    ABSCISSA or in the WEIGHTS -- an opaque crash for something that is simply
    unanswerable. (A non-finite RESPONSE does not raise; it already returns NaN
    coefficients. All three are checked so the channels behave alike, but only the first
    two prevent an exception.) Degrading to NaN or raising a CLEAR error -- never a bare
    library exception -- is the house rule for extreme-but-representable input.

    Two boundaries are worth stating because callers depend on them:

    - **What is caught.** `LinAlgError` is also caught as a backstop, so no data condition
      can raise out of here. `ValueError` and `TypeError` are NOT caught: a bad `deg` or a
      length mismatch is a programming error, and swallowing it into NaN would hide the
      very bugs this helper exists to make legible. Note `LinAlgError` SUBCLASSES
      `ValueError`, so the order of the `except` clauses at any call site matters -- an
      `except ValueError` written above it silently absorbs it.
    - **Degenerate shapes withhold.** With fewer than `deg + 1` points `np.polyfit` returns
      a min-norm fit and a `RankWarning`, and on an empty input it raises `TypeError` from
      inside numpy. Neither is an answer, so we return NaN instead -- matching
      `_normal_equations`' treatment of an underdetermined design, and sparing every caller
      its own `size` check.

    The check lives here as well as in `_lstsq_coeffs` on purpose: the polynomial path and
    the covariance path are separate operations, and each carries its own guard.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_coeffs = int(deg) + 1
    if x.size < n_coeffs:
        return np.full(n_coeffs, np.nan)
    finite = np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    if w is not None:
        finite = finite and np.all(np.isfinite(np.asarray(w, dtype=float)))
    if not finite:
        return np.full(n_coeffs, np.nan)
    # ONE call node, not a `w is None` ternary over two: a single np.polyfit call in all
    # of analysis/ keeps the guard above and the operation on the same call site.
    kwargs = {} if w is None else {'w': _rescale_weights(np.asarray(w, dtype=float))}
    try:
        return np.polyfit(x, y, deg, **kwargs)
    except np.linalg.LinAlgError:
        return np.full(n_coeffs, np.nan)


def power_or_nan(x: float, n: int) -> float:
    """``x ** n`` for a small positive integer ``n``, or NaN unless it is a usable divisor.

    THE divisor of every reciprocal-power SE Jacobian in the engine — d(1/x)/dx = -1/x²,
    d(1/x²)/dx = -2/x³, d(slope/x)/dx = -slope/x². A predicate about ``x`` ALONE cannot
    say whether that divisor is usable: ``x`` being positive and finite says nothing about
    ``x ** n``. Written inline, an ``intercept = 1e200`` raises ``OverflowError`` and an
    ``intercept = 1e-200`` raises ``ZeroDivisionError``, from an SE path whose whole
    contract is to withhold rather than fail.

    Two things make one shared helper the right shape rather than a corrected guard at
    each call site, so the guard and the operation come from one computation instead of
    being aligned by hand:

    - **The square is built by repeated multiplication, never ``**``.** On a Python float
      ``**`` RAISES where ``*`` saturates: ``1e300 ** 2`` is an ``OverflowError`` while
      ``1e300 * 1e300`` is ``inf``. A saturating value is guardable; a raise happens before
      any guard can run. (NumPy is unaffected — this is a Python-scalar trap only.)
    - **NaN is a working withhold with no branch at the call site.** A NaN Jacobian entry
      makes ``propagate``'s variance NaN, which it already maps to NaN → ``se_or_none`` →
      ``None``. So a caller writes ``-1.0 / power_or_nan(x, 2)`` and gets the existing
      "no defensible uncertainty" path for free; there is no second predicate to mis-size.

    Sign is preserved (an odd power of a negative base stays negative) and the base **is
    not required to be positive**: a caller whose quantity may be negative (the
    slope/intercept SE of `analysis.sls.single_angle_ladder` guards only
    ``intercept != 0``) gets the signed power, where a positive-only helper would
    withhold an SE that has an honest value. The predicate
    matches the property it protects -- "is the result a usable divisor", i.e. finite,
    non-zero and with a finite reciprocal -- and holds at both float tails.
    """
    if not math.isfinite(x):
        return float('nan')
    out = 1.0
    for _ in range(n):
        out *= x                 # `*` saturates to inf; `**` would RAISE -- see above
    # The test is on the RECIPROCAL, because that is the operation a divisor caller
    # performs; a caller that multiplies by the result gets the same test, as the
    # conservative bound on a representable value. `out != 0.0` is not the same question:
    # across the subnormal window the result is finite and non-zero yet its reciprocal is
    # not -- (1e-160)^2 is 1e-320 and `1.0 / 1e-320` is `inf`, which would make every
    # Jacobian entry built on it infinite. So the predicate is sized to the operation the
    # callers perform, not to the value this helper holds.
    if not (math.isfinite(out) and out != 0.0 and math.isfinite(1.0 / out)):
        return float('nan')
    return out


def _hc3_cov(X: np.ndarray, resid: np.ndarray, A: np.ndarray,
             U: np.ndarray) -> Optional[np.ndarray]:
    """HC3 heteroscedasticity-consistent covariance from a design X and residuals e.

    Cov = (X^T X)^-1 [sum_i x_i x_i^T e_i^2/(1-h_ii)^2] (X^T X)^-1, the simplified form
    (Long & Ervin 2000, p. 218) without the jackknife's (n - 1)/n factor and centring term
    (MacKinnon & White 1985, Eq. 12, p. 309). `_sandwich_cov` has ruled n - p >= 1 before
    this runs, the floor both estimators share: at n = p every leverage is 1, so the
    leverage rule below would withhold there too, under the wrong reason. For a
    linear fit X is the design and e = y - X beta; for a converged NONLINEAR fit X is
    the model Jacobian at the optimum and e the fit residuals (see
    `covariance_from_jacobian`) -- the sandwich is identical once linearized.

    Evaluated in the algebraically identical GRAM form. With X^+ = (X^T X)^-1 X^T the
    pseudo-inverse and w_i = e_i^2/(1-h_ii)^2, the sandwich above is exactly

        Cov = [X^+ diag(sqrt(w))] [X^+ diag(sqrt(w))]^T = B B^T,

    so it is positive semi-definite by CONSTRUCTION and can never hand back a negative
    variance on the diagonal. `A` and `U` come from `_sandwich_cov` via
    `_normal_equations` (X^+ = A U^T, h_ii = ||U_i||^2), so the module has exactly one
    decomposition site and it cannot drift from its guard.

    It returns None, which `_sandwich_cov` reports as 'leverage_one', when any leverage is
    numerically 1 (`_HC3_LEVERAGE_ONE_TOL`): a point that alone pins a parameter has a zero
    residual and a zero 1 - h_ii, so its HC3 weight is 0/0 -- roundoff over roundoff, which
    on a ragged Zimm/Berry grid read as an SE of 1e137. HC3 is undefined there, so no SE is
    the honest answer (invariant 8)."""
    h = np.einsum('ij,ij->i', U, U)                   # leverages h_ii = ||U_i||^2
    if np.any(1.0 - h <= _HC3_LEVERAGE_ONE_TOL):
        return None
    w = resid ** 2 / np.clip((1.0 - h) ** 2, 1e-300, None)
    B = (A @ U.T) * np.sqrt(w)                        # X^+ diag(sqrt(w)), p x n
    return B @ B.T


def _ols_cov(X: np.ndarray, resid: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Classical homoscedastic OLS covariance Cov = s^2 (X^T X)^-1, s^2 = RSS/(n-p).

    The textbook estimator: assumes every point shares one error variance. Offered as
    an opt-in for comparability with classical software / literature tables (invariant 8
    clause A). Right under equal noise, it reads narrow where precision varies and the
    noisier points sit at the ends of the range (0.65 of the sampling spread for the slope
    of five evenly spaced points whose ends are three times as noisy), which is why HC3,
    not this, is the default. `_sandwich_cov` has ruled n - p >= 1 before this runs, so a
    residual degree of freedom is left to estimate the spread. X/resid follow the same
    linear-or-Jacobian convention as `_hc3_cov`, and `A` arrives the same way.

    Also evaluated as a Gram product: (X^T X)^-1 = A A^T, so Cov = (sA)(sA)^T is
    positive semi-definite by construction (s^2 = RSS/(n-p) >= 0)."""
    n, p = X.shape
    s2 = float(resid @ resid) / (n - p)
    B = A * math.sqrt(s2)
    return B @ B.T


def _points_cov(A: np.ndarray, U: np.ndarray, sens: np.ndarray) -> np.ndarray:
    """The covariance of an unweighted least-squares estimate when the covariance of the points
    is known: Cov(b) = X^+ G G^T X^+T, with G = diag(sens) for a length-n `sens` (each point's
    standard error, the ordinates independent) or G = sens for an n x m one (each column one
    independent input's effect on every ordinate, for ordinates that share an input).

    This is (X'X)^-1 X'VX (X'X)^-1 with V = G G^T, the variance Draper & Smith 1998 print for the
    ordinary least-squares b0 under a known covariance V sigma^2 of the observations (§ 9.2,
    p. 224, unnumbered); MacKinnon & White 1985, Eq. 3, p. 307, and Long & Ervin 2000, Eq. 1,
    p. 218, print the same matrix. Each diagonal entry is the law of propagation of uncertainty
    for independent inputs (JCGM 100:2008, § 5.1.2, Eq. 10, p. 19) applied to the fit's linear
    map. Its use with a measured s_i^2/n_i at each point in the place of the known variance is
    this program's application of those forms, a derivation, printed by none of them.

    Formed from `_normal_equations`' factors (X^+ = A U^T) as the Gram product B B^T,
    B = X^+ G, so it is positive semi-definite by construction, like `_hc3_cov` and `_ols_cov`.
    No residual enters it, so it needs no point left over: with as many points as parameters
    X^+ is X^-1 and the covariance stands."""
    B = A @ U.T                                       # X^+, p x n
    B = B * sens if sens.ndim == 1 else B @ sens      # X^+ G
    return B @ B.T


def _sandwich_cov(X: np.ndarray, resid: np.ndarray,
                  estimator: str = HC3) -> Tuple[np.ndarray, str]:
    """Parameter covariance from a design/Jacobian X and residuals e, by the selected
    estimator (default HC3 sandwich; OLS opt-in), with why it was withheld.

    Returns `(cov, reason)`: `reason` is '' beside an all-finite covariance, and beside an
    all-NaN one the key of `core.notes.NO_PM_REASONS` naming the one branch below that
    withheld it, ruled in this order: no point left over (n - p < 1, the floor both
    estimators share, ruled first because at n = p every HC3 leverage is 1); a non-finite
    residual ('not_finite'); the normal equations' own reason (`_normal_equations_and_reason`);
    HC3's leverage rule ('leverage_one', `_hc3_cov`); a covariance float64 cannot hold
    ('not_finite').

    The single dispatch point, and the single place the normal-equations quantities are
    obtained. When `_normal_equations` cannot produce them -- an empty, underdetermined,
    non-finite, rank-deficient, or too-ill-conditioned design (see its docstring for the
    boundary and the reasoning) -- we return a
    NaN-filled covariance, the honest "cannot compute here" (invariant 8), which flows
    through se_or_none -> None, a case every caller already handles. Never np.linalg.pinv:
    a pseudo-inverse would hand back a small, plausible, UNDER-reported SE for an
    unidentifiable parameter, the cardinal invariant-8 failure.

    The RESIDUALS are checked here for the same reason the design is checked in
    `_normal_equations`: both estimators multiply `resid` into the covariance, so a
    non-finite residual against a perfectly healthy design would give a covariance of
    mixed inf and NaN entries -- neither all-finite nor all-NaN, and so a violation of the
    contract below rather than an honest withholding.

    Nothing on any path out of here raises for a real-valued X, and every return is either
    all-finite or all-NaN, across the whole conditioning range, both estimators,
    degenerate shapes, and non-finite designs, responses and residuals.
    """
    n, p = X.shape
    _check_estimator(estimator)
    withheld = np.full((p, p), np.nan)
    if n - p < 1:
        return withheld, 'no_point_left_over'
    if not np.all(np.isfinite(resid)):
        return withheld, 'not_finite'
    normal, reason = _normal_equations_and_reason(X)
    if normal is None:
        return withheld, reason
    A, U = normal
    cov = _ols_cov(X, resid, A) if estimator == OLS else _hc3_cov(X, resid, A, U)
    if cov is None:
        return withheld, 'leverage_one'
    # Final structural check on the OUTPUT, not just the inputs. A design can be perfectly
    # well conditioned and still have a variance that float64 cannot hold -- a regressor of
    # order 1e-200 implies var ~ 1e400 -- and the result is then a covariance of mixed
    # finite and infinite entries. Partially non-finite is the one shape worse than either
    # answer, since a caller reading a single diagonal entry never sees the degeneracy. An
    # unrepresentable variance is a "cannot compute here", so it withholds like any other.
    if not np.all(np.isfinite(cov)):
        return withheld, 'not_finite'
    return cov, ''


def _cov(X: np.ndarray, y: np.ndarray, beta: np.ndarray,
         estimator: str = HC3) -> Tuple[np.ndarray, str]:
    """Parameter covariance of a LINEAR fit y = X beta (default HC3; OLS opt-in), with why
    it was withheld (`_sandwich_cov`'s pair).

    Thin wrapper: forms the residuals e = y - X beta and defers to `_sandwich_cov`.
    """
    return _sandwich_cov(X, np.asarray(y, dtype=float) - X @ beta, estimator)


def covariance_from_jacobian(jac: np.ndarray, resid: np.ndarray, estimator: str = HC3,
                             cond_limit: float = COND_LIMIT):
    """HC3 (default) or OLS covariance for a converged NONLINEAR least-squares fit.

    Given the model Jacobian `jac` (n x p, d f(x_i; theta)/d theta_j at the optimum) and
    the residuals `resid` (e_i = y_i - f(x_i; theta)), returns
    `(cov, cond, well_conditioned)`. `estimator` is 'hc3' (the default) or 'ols'; the
    returned tuple does not record it, so a caller that reports the SE records the
    estimator it passed. `cond_limit` is the condition-number ceiling for
    `well_conditioned` (default `COND_LIMIT`); it does not decide whether a covariance is
    computed, which `COV_COND_LIMIT` does (see `_design_cond`).

      - `cov`  : the p x p parameter covariance from the same sandwich the linear fits
                 use, applied to the local linearization f(x; theta) ~ J theta + const
                 about the optimum. HC3 follows each point's own variance under the
                 non-uniform precision of an angle/concentration series (invariant 8).
      - `cond` : condition number of the column-normalized Jacobian (`_design_cond`),
                 the numerical-health measure of parameter identifiability.
      - `well_conditioned` : `cond <= cond_limit`.

    A Jacobian too ill-conditioned to carry a covariance (an unidentifiable parameter is
    the limiting case) yields a NaN covariance, so a downstream `propagate`/`_diag_se` ->
    `se_or_none` returns None ("no defensible SE") rather than a spuriously tight one --
    see `_normal_equations` for that boundary, which is `COV_COND_LIMIT` and is deliberately NOT
    the `cond_limit` reported here. Because a nonlinear-fit SE is an asymptotic /
    linearized quantity, any SE built on it and propagated through a further nonlinear
    transform (e.g. Mw = 1/inv_Mw) must still be Monte-Carlo-validated before it ships
    (invariant 8).

    The tuple is the first three values of `jacobian_covariance`, whose result also says why
    each +/- is absent.
    """
    fit = jacobian_covariance(jac, resid, estimator, cond_limit)
    return fit.cov, fit.cond, fit.well_conditioned


@dataclass(frozen=True)
class JacobianCovariance:
    """A parameter covariance with why each +/- is absent, the record both
    `jacobian_covariance` (the covariance from the scatter about the fit) and
    `covariance_from_points` (from the points' own standard errors) return.

    `cov`, `cond` and `well_conditioned` are `covariance_from_jacobian`'s three values, or
    their counterparts for the points' covariance. `reason` is '' beside an all-finite `cov`
    and, beside an all-NaN one, the key of `core.notes.NO_PM_REASONS` naming why it was
    withheld (`_sandwich_cov`, or `covariance_from_points`' own rules). `se_absent` holds
    one key per parameter in the design's column order, '' where that parameter's
    variance gives a standard error, else why not (`_diag_se_and_reason`): `reason` where the
    covariance was withheld, 'exact_fit' for a zero variance on a finite one."""
    cov: np.ndarray
    cond: float
    well_conditioned: bool
    reason: str
    se_absent: Tuple[str, ...]


def jacobian_covariance(jac: np.ndarray, resid: np.ndarray, estimator: str = HC3,
                        cond_limit: float = COND_LIMIT) -> JacobianCovariance:
    """`covariance_from_jacobian` as a result that also says why each +/- is absent
    (`JacobianCovariance`); its arguments and its three values are that function's."""
    jac = np.asarray(jac, dtype=float)
    resid = np.asarray(resid, dtype=float)
    cov, reason = _sandwich_cov(jac, resid, estimator)
    cond = _design_cond(jac)
    se_absent = tuple(_diag_se_and_reason(var, reason)[1] for var in np.diag(cov))
    return JacobianCovariance(cov, cond, cond <= cond_limit, reason, se_absent)


def covariance_from_points(design: np.ndarray, sens: np.ndarray,
                           cond_limit: float = COND_LIMIT) -> JacobianCovariance:
    """The covariance of an unweighted least-squares fit on `design` (n x p, a linear design or
    a converged fit's Jacobian) from its points' own standard errors (`_points_cov`), with why
    each +/- is absent, as the sibling `jacobian_covariance` records it from the scatter.

    `sens` is each ordinate's standard error, length n, for ordinates independent of each
    other; or an n x m matrix whose column k is the change of every ordinate under one standard
    uncertainty of the k-th of m independent inputs, for ordinates that share an input. Any
    other shape raises ValueError, a programming error. `cond` and `well_conditioned` are
    `_design_cond(design)` and `cond <= cond_limit`, as on the sibling.

    Withheld, all-NaN and with its reason, in this order: a non-finite entry of `sens`
    ('not_finite'); a design `_normal_equations` cannot decompose, with its reason, except
    that an empty or underdetermined design (n < p) is 'ill_conditioned', a rank-deficient
    design: this covariance needs no point left over, so 'no_point_left_over' is never its
    reason; and a product float64 cannot hold ('not_finite'). Never `np.linalg.pinv`, which
    would hand back an under-reported SE for an unidentifiable parameter. Every return is
    all-finite or all-NaN, and nothing raises for a real-valued input of a valid shape."""
    X = np.asarray(design, dtype=float)
    G = np.asarray(sens, dtype=float)
    n, p = X.shape
    if not (G.shape == (n,) or (G.ndim == 2 and G.shape[0] == n and G.shape[1] >= 1)):
        raise ValueError(f"sens must have shape ({n},) or ({n}, m) with m >= 1 for a design "
                         f"of {n} rows; got {G.shape}")
    withheld = np.full((p, p), np.nan)
    if not np.all(np.isfinite(G)):
        cov, reason = withheld, 'not_finite'
    else:
        normal, reason = _normal_equations_and_reason(X)
        if normal is None:
            cov = withheld
            reason = 'ill_conditioned' if reason == 'no_point_left_over' else reason
        else:
            cov = _points_cov(*normal, G)
            # The output check `_sandwich_cov` ends with: a variance float64 cannot hold.
            if not np.all(np.isfinite(cov)):
                cov, reason = withheld, 'not_finite'
    cond = _design_cond(X)
    se_absent = tuple(_diag_se_and_reason(var, reason)[1] for var in np.diag(cov))
    return JacobianCovariance(cov, cond, cond <= cond_limit, reason, se_absent)


def points_carry_measured_se(se, counts) -> bool:
    """Whether a fit's +/- is formed from its points' measured standard errors: every point an
    average of two runs or more with a finite, positive standard error `se`, `counts` the runs
    behind each point. The one home of that precondition; a point whose repeats agree exactly
    carries a NaN standard error and fails it, as does a single run (a count of 1).

    Read element-wise over arrays of one length and vacuously True on empty input, as `np.all`
    reads it."""
    se = np.asarray(se, dtype=float)
    counts = np.asarray(counts)
    return bool(np.all(np.isfinite(se) & (se > 0) & (counts >= 2)))


def _diag_se_and_reason(var: float, withheld: str = '') -> Tuple[float, str]:
    """The rule `_diag_se` and every coefficient's reason read, so the two cannot disagree:
    `(sqrt(var), '')` for a variance that is finite and strictly positive, else NaN with the
    key of `core.notes.NO_PM_REASONS` saying why. `withheld` is the covariance's own reason
    (`_sandwich_cov`), which a coefficient of a withheld covariance takes; on a finite
    covariance a variance of zero or below is 'exact_fit' (see `_diag_se` for its two causes);
    a non-finite variance with no reason given is 'not_finite'."""
    if np.isfinite(var) and var > 0:
        return math.sqrt(var), ''
    if withheld:
        return float('nan'), withheld
    return float('nan'), ('exact_fit' if np.isfinite(var) else 'not_finite')


def _diag_se(var: float) -> float:
    """Square-root of a covariance-diagonal variance, or NaN unless it is a finite,
    strictly positive number.

    NaN flows to `se_or_none` -> None, "no defensible SE". Besides a non-finite variance,
    two cases withhold:

    - A NEGATIVE variance. A near-singular design can make an HC3/OLS covariance diagonal
      come out as a tiny negative number in float arithmetic (it should be >= 0), and
      math.sqrt would then raise a bare ValueError('math domain error') and crash the
      analysis.
    - A variance of exactly ZERO, the same rule `propagate` applies to its delta-method
      variance and `replicate_mean_se` applies to a zero replicate spread. **An SE of
      exactly zero is not a measurement claim; it asserts infinite precision** (invariant
      8). Two causes reach it, and both are withheld for that one reason:

        1. An EXACT fit. Whether a residual-free design leaves bitwise-zero residuals or
           residuals at ~1e-15 depends on the design AND on the machine: numpy ships
           OpenBLAS built DYNAMIC_ARCH, so `lstsq` picks its kernel from the running CPU,
           and the same exact design can give a zero diagonal on one machine and a
           positive one on another. Which branch an exact fit takes is therefore not
           portable, and no caller may rely on it.
        2. UNDERFLOW. A variance that is genuinely positive can round to exactly 0.0 at
           an extreme magnitude -- a noisy through-origin design at |x| ~ 1e-200 does --
           which would report SE = 0.0: a genuine UNDER-report, the one direction
           invariant 8 forbids outright, reached by a float-boundary accident rather than
           by a decision.

      Cause 1 is honest-but-uninformative and cause 2 is an under-report, so telling them
      apart would buy a number only where there is no measurement information to report
      anyway. A finer rule, trusting a zero variance only when the residuals are
      genuinely zero, is more precise and more code; it is the fallback if a caller ever
      needs a number for an exact fit.

      Both causes are named 'exact_fit' (`_diag_se_and_reason`); cause 2 is the one where
      those words are inexact, and it is unreachable from the program's inputs."""
    return _diag_se_and_reason(var)[0]


def _design_cond(X: np.ndarray) -> float:
    """2-norm condition number of a design matrix X after COLUMN-NORMALIZING it, robust
    to a singular design.

    We scale each column to unit 2-norm before taking the condition number. This is
    deliberate: the raw cond([1, q^2, c]) is dominated by the arbitrary UNIT scales of
    the columns (q^2 in nm^-2 ~ 1e-4, c in g/mL ~ 1e-3, intercept = 1), so it would
    change if concentration were expressed in mg/mL instead of g/mL -- making a "raw
    cond" flag depend on the unit choice, not the physics. Column-normalizing removes
    that per-column scaling and leaves the genuine collinearity (near-equal
    concentrations, clustered angles), so the criterion is invariant to the units the
    abscissas happen to be in -- the scale-invariance invariant 4 asks for. A healthy
    design then conditions at O(1-100); a degenerate one explodes.

    np.linalg.cond returns +inf for an exactly singular design; we also map a NaN (from
    a non-finite entry, e.g. an infinite intensity already propagated into X, or a
    zero-norm column) to +inf, so `cond <= cond_limit` cleanly reads False for any
    degenerate design rather than letting a NaN slip through the comparison.

    The column scaling comes from the shared `_column_equilibrate`, the same helper
    `_normal_equations` uses, so the reported conditioning and the covariance's own computability
    verdict can never be measured on different matrices.

    **`cond_limit` vs `COV_COND_LIMIT`.** The two are independent thresholds, which matters
    when reading the shipped documentation. `cond_limit` has no Settings, GUI or controller
    surface -- it is a function default that is always `COND_LIMIT` in the shipped program
    -- so for every configuration a user can reach the two coincide, and "the
    ill-conditioning flag fired" and "no +/- is reported" are the same statement. That is
    why the guide and the tooltip say exactly that and no more. They come apart only from a
    caller passing a different `cond_limit`, i.e. from test or library code: raising it
    suppresses the flag while the covariance is still withheld, lowering it fires the flag
    while the covariance is still computed: a tuned `cond_limit` never changes whether an
    SE exists.
    """
    X = np.asarray(X, dtype=float)
    if not np.all(np.isfinite(X)):
        return float('inf')          # np.linalg.cond RAISES on non-finite input
    Xn, _ = _column_equilibrate(X)
    try:
        c = float(np.linalg.cond(Xn))
    except np.linalg.LinAlgError:
        return float('inf')
    return c if math.isfinite(c) else float('inf')


@dataclass
class LinearFit:
    """OLS y = intercept + slope*x with standard errors and covariance.

    `cov` is the 2x2 covariance of (intercept, slope), in that order. On the scatter basis
    SEs are NaN when there are too few points to estimate the residual variance: both
    estimators need n - p >= 1 residual dof (n >= 3 for p = 2); the points basis needs none.
    `estimator` records which covariance estimator produced `cov`/the SEs ('hc3' | 'ols') on
    the scatter basis (`basis`, below).

    `cond` is the condition number of the design X = [1, x] and `well_conditioned` is
    `cond <= cond_limit` (the numerical-health flag, default ceiling `COND_LIMIT`). A
    False here means the design is near-degenerate and any 1/coefficient extrapolation
    (Mw = 1/intercept, etc.) is numerically unreliable regardless of magnitude; callers
    that build such a quantity gate their reliability flag on it.

    `rank` is the rank `np.linalg.lstsq` used on the RAW design and `rank_deficient` is
    `rank < 2`, i.e. **the solver did not use the full design**. It is deliberately NOT
    part of `well_conditioned`: `cond` is a scale-free collinearity measure (see
    `_design_cond`), while this says the solve itself was reduced. Both can be true at
    once and neither implies the other.

    Two ways to be reduced, and the flag covers both rather than pretending to separate
    them: the solver TRUNCATED a direction (the interesting case), or the input was not
    finite so no solve happened at all and `rank` is 0. A caller that needs to tell them
    apart should read the coefficients, which are all-NaN in the second case.
    Both fitters use 0 as the "not recorded" default, so the two agree.

    `intercept_se_absent` and `slope_se_absent` say why each SE is NaN: '' where it is
    reported, else the key of `core.notes.NO_PM_REASONS` the withholding branch decided
    (`_sandwich_cov` or `covariance_from_points` for the covariance, `_diag_se_and_reason`
    for one coefficient).

    `basis` records what `cov` rests on: `BASIS_SCATTER`, the scatter of the points about the
    line by `estimator`; or `BASIS_POINTS`, the points' own standard errors carried through the
    fit (`linear_fit`'s `point_sens`, `covariance_from_points`), where `estimator` is recorded
    as passed and not consulted. The coefficients are the same on either basis.

    **On `LinearFit`, `rank_deficient` is a DIAGNOSTIC, recorded rather than propagated,
    with one reader.** Unlike `well_conditioned`, which result types copy and gate their
    `*_reliable` flags on, no result copies a `LinearFit`'s flag: propagating it means
    deciding, per analysis, whether a truncated solve should suppress a reliability flag
    and what the note should say. The one analysis that has decided is
    `analysis.utilities.fit_power_law`, which reads it to refuse a log-log line whose
    points share one abscissa (`fit_valid` False, with its note). `MultiFit`'s flag is
    read (see there).
    """
    slope: float
    intercept: float
    slope_se: float
    intercept_se: float
    cov: np.ndarray              # 2x2, order [intercept, slope]
    r_squared: float
    n: int
    estimator: str = HC3
    cond: float = float('nan')
    well_conditioned: bool = True
    cond_limit: float = COND_LIMIT
    rank: int = 0                # rank lstsq used on the RAW design (0 = not recorded)
    rank_deficient: bool = False  # rank < number of columns -> the full design was not used
    intercept_se_absent: str = ''  # why intercept_se is NaN; '' where it is reported
    slope_se_absent: str = ''      # why slope_se is NaN; '' where it is reported
    basis: str = BASIS_SCATTER     # what cov rests on: BASIS_SCATTER or BASIS_POINTS


def linear_fit(x: Sequence[float], y: Sequence[float], estimator: str = HC3,
               cond_limit: float = COND_LIMIT, *, point_sens=None) -> LinearFit:
    """OLS y = a + b x with robust HC3 (default) or classical OLS standard errors.
    (Theory-and-Equations-Guide, "The Estimator: HC3 Heteroscedasticity-Consistent Standard Errors": HC3/OLS covariance & slope-intercept SE)

    Also reports the design condition number `cond = cond([1, x])` and the numerical-health
    flag `well_conditioned = cond <= cond_limit` (see `COND_LIMIT`).

    `estimator` is 'hc3' (the default) or 'ols' and is recorded on the result.
    `cond_limit` is the ceiling for `well_conditioned` (default `COND_LIMIT`); it does not
    decide whether the SEs are computed, which `COV_COND_LIMIT` does (see `_design_cond`).

    `point_sens`, given, is the standard error of each ordinate (length n), or the n x m
    sensitivity matrix of ordinates that share an input (`covariance_from_points`); the
    covariance is then the points' own carried through the fit, `basis` is `BASIS_POINTS`, and
    the estimator is validated and recorded but not consulted. The coefficients do not change.
    A non-finite response, which leaves no coefficient, withholds it whole ('not_finite'), as
    on the scatter basis.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = int(xa.size)
    X = np.column_stack([np.ones_like(xa), xa])
    beta, rank = _lstsq_coeffs_and_rank(X, ya)
    a, b = float(beta[0]), float(beta[1])
    ss_res = float(np.sum((ya - X @ beta) ** 2))
    ss_tot = float(np.sum((ya - ya.mean()) ** 2))
    r2 = r_squared_or_nan(ss_res, ss_tot)
    if point_sens is None:
        cov, reason = _cov(X, ya, beta, estimator)   # order [intercept, slope]
        basis = BASIS_SCATTER
    else:
        _check_estimator(estimator)
        points = covariance_from_points(X, point_sens, cond_limit)
        cov, reason, basis = points.cov, points.reason, BASIS_POINTS
        if not np.all(np.isfinite(ya)):          # no coefficient, so no ± beside it
            cov, reason = np.full_like(cov, np.nan), 'not_finite'
    a_se, a_absent = _diag_se_and_reason(cov[0, 0], reason)
    b_se, b_absent = _diag_se_and_reason(cov[1, 1], reason)
    cond = _design_cond(X)
    return LinearFit(b, a, b_se, a_se, cov, r2, n, estimator,
                     cond=cond, well_conditioned=cond <= cond_limit, cond_limit=cond_limit,
                     rank=rank, rank_deficient=rank < X.shape[1],
                     intercept_se_absent=a_absent, slope_se_absent=b_absent, basis=basis)


def linear_fit_through_origin(x: Sequence[float], y: Sequence[float], estimator: str = HC3):
    """`through_origin_fit`'s slope and its SE as the tuple `(slope, slope_se)`.

    `estimator` is 'hc3' (the default) or 'ols'; the returned tuple does not record it, so a
    caller that reports `slope_se` records the estimator it passed. The fit, its SE and why
    the SE is absent are `through_origin_fit`'s.
    """
    fit = through_origin_fit(x, y, estimator)
    return fit.slope, fit.slope_se


@dataclass(frozen=True)
class ThroughOriginFit:
    """The slope of y = b x (no intercept) with its SE and why the SE is absent.

    `slope_se` is NaN where no SE is honest, and `slope_se_absent` says why: '' where it is
    reported, else the key of `core.notes.NO_PM_REASONS`: 'no_point_left_over' for n <= 1,
    'ill_conditioned' for an all-zero abscissa (whose slope is NaN as well), else the
    covariance's reason (`_sandwich_cov`) or a zero variance's (`_diag_se_and_reason`).
    `estimator` records which estimator produced the SE ('hc3' | 'ols')."""
    slope: float
    slope_se: float
    slope_se_absent: str
    n: int
    estimator: str


def through_origin_fit(x: Sequence[float], y: Sequence[float],
                       estimator: str = HC3) -> ThroughOriginFit:
    """OLS slope of y = b x (no intercept) with robust HC3 (default) or classical OLS SE.
    (Theory-and-Equations-Guide, "The Estimator: HC3 Heteroscedasticity-Consistent Standard Errors": through-origin slope SE)

    b = sum(xy)/sum(x^2). Returns a `ThroughOriginFit`; with p = 1 fitted parameter,
    slope_se is NaN for n < 2 under either estimator (both need n - p >= 1).
    `estimator` is 'hc3' (the default) or 'ols' and is recorded on the result.

    The slope comes from the shared `_lstsq_coeffs` so that this function handles awkward
    input EXACTLY as `linear_fit` does. The direct form sum(xy)/sum(x^2) is algebraically
    identical and agrees wherever both are representable, but it differs in two regimes:

      - a NON-FINITE response makes `x @ y` infinite, so the direct form returns
        slope = +inf, a finite-looking and wildly wrong number, where `linear_fit`
        returns NaN;
      - an extreme but perfectly FINITE abscissa (|x| >~ 1e160) overflows `x @ x`, so the
        direct ratio evaluates to inf/inf = NaN and withholds the slope by accident: at
        |x| ~ 1e200 with y = 3x it gives NaN where the shared path gives 3.0 to within
        an ulp.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = int(xa.size)
    # The question this gate asks is "is the abscissa all zeros?", where the slope is
    # genuinely undefined (`_lstsq_coeffs` would hand back a min-norm 0.0). Ask it of x
    # directly, not as `float(x @ x) > 0`: that sum of squares underflows to exactly 0.0
    # for |x| <~ 1e-165 while every entry is a perfectly good number, and would refuse the
    # slope on a representable design (at |x| ~ 1e-200, y = 3x has slope exactly 3). It is the
    # small-magnitude end of the same float-range hazard `_column_equilibrate` handles.
    has_abscissa = bool(np.any(xa != 0.0))
    b = float(_lstsq_coeffs(xa.reshape(-1, 1), ya)[0]) if has_abscissa else float('nan')
    if n > 1 and has_abscissa:
        cov, reason = _cov(xa.reshape(-1, 1), ya, np.array([b]), estimator)
        b_se, absent = _diag_se_and_reason(cov[0, 0], reason)
    elif n <= 1:
        b_se, absent = float('nan'), 'no_point_left_over'
    else:
        b_se, absent = float('nan'), 'ill_conditioned'
    return ThroughOriginFit(b, b_se, absent, n, estimator)


@dataclass
class MultiFit:
    """Multilinear OLS y = X b (caller supplies the full design X, incl. intercept).

    `estimator` records which covariance estimator produced `cov` ('hc3' | 'ols') on the
    scatter basis. `basis` records what `cov` rests on: `BASIS_SCATTER`, the scatter of the
    points about the fit by `estimator`; or `BASIS_POINTS`, the points' own standard errors
    carried through the fit (`multilinear_fit`'s `point_sens`, `covariance_from_points`),
    where `estimator` is recorded as passed and not consulted. The coefficients are the same
    on either basis.
    `cond` is the condition number of the supplied design X and `well_conditioned` is
    `cond <= cond_limit` (numerical-health flag, default ceiling `COND_LIMIT`) — a False
    means the Zimm/Berry extrapolation design is near-degenerate (clustered angles or
    near-equal concentrations) and the 1/intercept Mw is numerically unreliable.

    `se_absent` holds one key per coefficient, in the coefficients' order: '' where that
    coefficient's variance gives a standard error, else the key of `core.notes.NO_PM_REASONS`
    saying why not (`_diag_se_and_reason`): the covariance's reason (`_sandwich_cov` or
    `covariance_from_points`) where it was withheld, 'exact_fit' for a zero variance beside an
    SE the fit still reports on another coefficient."""
    coeffs: np.ndarray
    cov: np.ndarray             # p x p covariance of coeffs
    r_squared: float
    n: int
    estimator: str = HC3
    cond: float = float('nan')
    well_conditioned: bool = True
    cond_limit: float = COND_LIMIT
    rank: int = 0                 # rank lstsq used on the RAW design (0 = not recorded)
    rank_deficient: bool = False  # rank < p -> a direction was truncated; read by a caller
    #                              that drops an optional column (Berry's cross term) and notes it
    se_absent: Tuple[str, ...] = ()  # why each coefficient's SE is absent; '' where reported
    basis: str = BASIS_SCATTER       # what cov rests on: BASIS_SCATTER or BASIS_POINTS


def multilinear_fit(X: np.ndarray, y: Sequence[float], estimator: str = HC3,
                    cond_limit: float = COND_LIMIT, *, point_sens=None) -> MultiFit:
    """OLS point estimate for a supplied design matrix X (n x p) with the selected covariance.

    The coefficients are ordinary least squares; the parameter covariance is, by default,
    the HC3 heteroscedasticity-consistent (sandwich) estimator (`_hc3_cov`), NOT the classical
    Cov(b) = s^2 (X^T X)^-1 -- so it does not assume equal precision at every point. Passing
    estimator='ols' selects the classical form for comparability (invariant 8 clause A).
    Used for the Zimm/Berry global fit ordinate = a + b q^2 + d c (X = [1, q^2, c]; Berry adds
    the cross column q^2 c).
    Also reports `cond = cond(X)` and `well_conditioned = cond <= cond_limit` (see `COND_LIMIT`).
    (Theory-and-Equations-Guide, "The Estimator: HC3 Heteroscedasticity-Consistent Standard Errors": Zimm/Berry multilinear design)

    `estimator` ('hc3' default, or 'ols') is recorded on the result. `cond_limit` is the
    ceiling for `well_conditioned` (default `COND_LIMIT`); it does not decide whether the
    covariance is computed, which `COV_COND_LIMIT` does (see `_design_cond`).

    `point_sens`, given, is the standard error of each ordinate (length n), or the n x m
    sensitivity matrix of ordinates that share an input (`covariance_from_points`); the
    covariance is then the points' own carried through the fit, `basis` is `BASIS_POINTS`, and
    the estimator is validated and recorded but not consulted. The coefficients do not change.
    A non-finite response, which leaves no coefficient, withholds it whole ('not_finite'), as
    on the scatter basis.
    """
    X = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    n, p = X.shape
    beta, rank = _lstsq_coeffs_and_rank(X, ya)
    ss_res = float(np.sum((ya - X @ beta) ** 2))
    ss_tot = float(np.sum((ya - ya.mean()) ** 2))
    r2 = r_squared_or_nan(ss_res, ss_tot)
    if point_sens is None:
        cov, reason = _cov(X, ya, beta, estimator)
        basis = BASIS_SCATTER
    else:
        _check_estimator(estimator)
        points = covariance_from_points(X, point_sens, cond_limit)
        cov, reason, basis = points.cov, points.reason, BASIS_POINTS
        if not np.all(np.isfinite(ya)):          # no coefficient, so no ± beside it
            cov, reason = np.full_like(cov, np.nan), 'not_finite'
    cond = _design_cond(X)
    # The solver's rank is reported here as on `linear_fit`. Here it is read: a ragged
    # concentration-angle grid can leave an optional column (Berry's cross term) unresolved,
    # and the caller drops that column on a reduced solve.
    return MultiFit(beta, cov, r2, n, estimator,
                    cond=cond, well_conditioned=cond <= cond_limit, cond_limit=cond_limit,
                    rank=rank, rank_deficient=rank < p,
                    se_absent=tuple(_diag_se_and_reason(var, reason)[1]
                                    for var in np.diag(cov)),
                    basis=basis)


# ---------------------------------------------------------------------------
# Nonlinear least squares beyond the linear approximation (Bates & Watts 1988)
# ---------------------------------------------------------------------------

#: Bates & Watts' profile search (Appendix A3.5, pp. 302-303): the first step is se/8; each later
#: step is the inverse slope of tau against the scaled step count, aiming at a rise of 1/8 in tau,
#: held between 1/16 and 4 scaled steps; at most 30 steps on a side.
_PROFILE_STEP_DIVISOR = 8.0
_PROFILE_INVSLOPE_MIN = 1.0 / 16.0
_PROFILE_INVSLOPE_MAX = 4.0
_PROFILE_MAX_STEPS = 30


def profile_t_level(dof: float, confidence: Optional[float] = None) -> float:
    """The |tau| bound of a profile range on `dof` = N - P degrees of freedom. By default 1: the
    profile range at one standard error, |tau| <= 1. With a two-sided `confidence`,
    t(dof; alpha/2), alpha = 1 - `confidence`, the upper alpha/2 quantile of Student's t. NaN for
    a `dof` that is not a positive finite number, where s^2 has no value, or a `confidence`
    outside (0, 1).

    The default is the rule Pedersen 1997 prints for a variance estimated from the fit (p. 185):
    a parameter's standard error is "the value for which chi-squared increases by one, when a_j
    is fixed at a_j + sigma(a_j) and the other parameters are optimized", and "If the reduced
    chi-squared is not equal to one for the optimum values of the parameters, the increase in
    chi-squared should be taken as chi^2_r at the minimum instead of one". On the fit's relative
    weights chi^2_r = S(theta_hat) / (N - P) = s^2, so that increase is
    S~(theta) - S(theta_hat) = s^2, that is |tau| = 1, where
    tau(theta) = sign(theta - theta_hat) sqrt(S~(theta) - S(theta_hat)) / s is Bates & Watts'
    profile t (Eq. 6.4, p. 205) and S~(theta) the sum of squares minimized over every other
    parameter with theta held. Bevington & Robinson (2003) print the same Delta chi^2 = 1
    points, the other parameters optimized, for a chi^2 formed with the data's stated
    uncertainties (pp. 147 and 210-211), and s^2 for equal unknown ones (Eqs. 6.14-6.15, p. 107).
    Derived here, not printed by these sources: that Pedersen's increase is |tau| = 1, and, by
    Bates & Watts' Eq. 6.2 (p. 205), that tau = -1 and tau = +1 of a linear model lie one
    classical standard error s sqrt([(X^T W X)^-1]_jj) from the estimate, one on each side.

    With a `confidence` the set -t(N - P; alpha/2) <= tau <= t(N - P; alpha/2) is Bates &
    Watts' nominal 1 - alpha likelihood interval (p. 205), an interval at a stated level, which
    is where Student's t belongs, as in the GUM's expanded uncertainty
    U_p = t_p(nu) u_c(y) (JCGM 100:2008, G.3.2, Eq. G.1d, p. 72). A value whose
    `exclusion_confidence` is exactly `confidence` lies on that bound.

    Inputs not prescribed by the source: the scale s^2 = S(theta_hat) / (N - P) of chi^2 where
    the weights are relative, known only up to one common factor.
    """
    if not (math.isfinite(dof) and dof > 0):
        return float('nan')
    if confidence is None:
        return 1.0
    if not (math.isfinite(confidence) and 0.0 < confidence < 1.0):
        return float('nan')
    return float(stats.t.ppf(0.5 * (1.0 + confidence), dof))


def exclusion_confidence(s_value: float, s_hat: float, s2: float, dof: float) -> float:
    """The confidence at which the data exclude a value whose profile sum of squares is
    `s_value`: the two-sided Student-t probability P(|T| <= tau) on `dof` = N - P degrees of
    freedom, where tau = sqrt(max(S - S_hat, 0) / s2) is Bates & Watts' profile t (Eq. 6.4,
    p. 205) and s2 = S_hat / (N - P) (p. 6).

    It is the level of the narrowest profile-t interval that excludes the value, so a value on
    the edge of the range at one standard error, |tau| = 1 (`profile_t_level`), reads Student's
    probability of +/-1, 2 T_nu(1) - 1 with T_nu Student's t cdf on nu = `dof`: 1/2 at nu = 1
    and 1/sqrt(3) at nu = 2. A value at or below S_hat reads 0. NaN where no confidence is
    honest: `s2` not a positive finite number (a zero variance asserts infinite precision),
    `s_hat` not a non-negative finite number, `dof` not a positive finite number, or a NaN
    `s_value`. A sum of squares so far above `s_hat` that the ratio saturates gives tau = inf
    and a confidence of 1.

    Inputs not prescribed by the source: the reading of an interval's level as the confidence
    at which a value is excluded, and its use for a value that is not on the profile, such as a
    separate local solution, for which neither book gives a rule.
    """
    if (not (math.isfinite(s_hat) and s_hat >= 0 and math.isfinite(s2) and s2 > 0
             and math.isfinite(dof) and dof > 0) or math.isnan(s_value)):
        return float('nan')
    # max(.., 0) is tau's own definition; an infinite excess stays infinite, tau = inf, and the
    # confidence reads 1 rather than being refused.
    tau = math.sqrt(max(s_value - s_hat, 0.0) / s2)
    return float(1.0 - 2.0 * stats.t.sf(tau, dof))


def nested_f_confidence(s_restricted: float, s_full: float, n_restrictions: float,
                        dof: float) -> float:
    """The confidence at which the data reject a nested special case of a model: the F
    distribution's cdf, on `n_restrictions` and `dof` = N - P degrees of freedom, of the
    extra-sum-of-squares ratio

        F = [(S_restricted - S_full) / n_restrictions] / [S_full / dof]

    (Bates & Watts Table 3.5, p. 104, recommended over the t test since parameter effects
    nonlinearity does not affect it, p. 107; Seber & Wild Eq. 5.23, p. 198). With one restriction
    it equals `exclusion_confidence`, since F(1, nu) = t(nu)^2. A restricted sum of squares at or
    below the full one reads 0. NaN where no confidence is honest: `s_full` not a positive finite
    number (a zero variance), `n_restrictions` or `dof` not a positive finite number, or a NaN
    `s_restricted`.

    Inputs not prescribed by the source: the report of the F probability as a confidence, where
    the books compare the ratio with a quantile at a chosen level (Bates & Watts p. 103).
    """
    if (not (math.isfinite(s_full) and s_full > 0 and math.isfinite(n_restrictions)
             and n_restrictions > 0 and math.isfinite(dof) and dof > 0)
            or math.isnan(s_restricted)):
        return float('nan')
    f_ratio = (max(s_restricted - s_full, 0.0) / s_full) * (dof / n_restrictions)
    return float(stats.f.cdf(f_ratio, n_restrictions, dof))


@dataclass(frozen=True)
class ProfileInterval:
    """A profile range about a fitted value (`profile_interval`): at one standard error by
    default, or Bates & Watts' profile-t interval at a stated level (`profile_t_level`).

    `lower_half_width` and `upper_half_width` are the positive distances from the fitted value to
    where |tau| reaches `tau_level`, or None on a side the profile leaves open within the search
    extent, the books' sign that the data carry little information on that side (Bates & Watts
    pp. 206, 211, 213; Seber & Wild p. 203). `improved_value` and `improved_s` are the value and
    profile sum of squares of the lowest profile point found below the fit's own sum of squares,
    or None when the profile never went below it: a better solution than the fit's, reported and
    not absorbed, so the caller re-polishes from it before trusting half-widths measured against
    the fit's sum of squares. `evaluations` counts the profile calls.
    """
    lower_half_width: Optional[float]
    upper_half_width: Optional[float]
    tau_level: float
    improved_value: Optional[float] = None
    improved_s: Optional[float] = None
    evaluations: int = 0


class _ProfileNotANumber(Exception):
    """A profile call returned NaN, so no interval can be formed."""


def profile_interval(profile: Callable[[float], float], value_hat: float, s_hat: float,
                     s2: float, dof: float, *, lower: float, upper: float,
                     step0: Optional[float], tau_level: Optional[float] = None,
                     max_steps: int = _PROFILE_MAX_STEPS) -> Optional[ProfileInterval]:
    """The profile range of one fitted quantity: where the profile t function
    tau(v) = sign(v - v_hat) sqrt(S~(v) - S_hat) / s (Bates & Watts Eqs. 6.3-6.4, p. 205) reaches
    `tau_level` on each side of the fitted value `value_hat`.

    `profile(v)` returns S~(v), the residual sum of squares minimised over every other parameter
    with the profiled quantity held at v; the caller owns that minimisation. `s_hat` is the fit's
    own sum of squares, `s2` = S_hat / (N - P) and `dof` = N - P. `tau_level` defaults to
    `profile_t_level(dof)`, 1: the range at one standard error, |tau| <= 1, whose rule and
    source that function states; another level reproduces Bates & Watts' printed interval at
    its own confidence.

    Each side is searched by Bates & Watts' profile algorithm (Appendix A3.5, pp. 302-303), as
    far as it applies to one interval: steps outward of `step0`/8, then of `step0`/8 times the
    inverse slope of tau against the step in units of `step0`, which aims at a rise of 1/8 in tau
    per step, held between 1/16 and 4 such steps; the slope is the secant through the last two
    profile points, where the book reads it from the Jacobian. `step0` is the quantity's linear
    standard error, the book's se; where none is available (None, zero, negative or non-finite)
    the scale is |`value_hat`|. When a step takes |tau| to the level or past it, the crossing is
    solved by `scipy.optimize.brentq` on the last bracket to a few units in the last place of the
    bracket's magnitude, within Brent's bound on its evaluations; inside that search a finite
    tau is read as it is and one that is not finite as twice the level.

    A side is OPEN, half-width None, when the search reaches its bound (`lower` or `upper`, the
    fit's search extent; pass -inf or inf for none) without crossing, the case Bates & Watts
    note for a tau approaching an asymptote below the level. After `max_steps` steps without a
    crossing (the book's 30), a finite bound is evaluated directly and decides the side; an
    infinite one leaves it open, the book's own stopping rule. A `value_hat` on a bound has that
    side open without a search: there is no room on it to step outward.

    A profile point below `s_hat`, a better solution than the fit's, is recorded in the result
    (`ProfileInterval.improved_value`) and the search goes on with tau = 0 there. The returned
    half-widths are measured against `s_hat` and are stale once a better solution exists.

    Returns None where no interval can be formed: `s2` not a positive finite number, `s_hat` not
    a non-negative finite number, a level that is not a positive finite number, no scale to step
    on (no usable `step0` and `value_hat` = 0), or a profile call that returned NaN; why it is
    None is `profile_interval_and_reason`'s. Raises ValueError on a non-finite `value_hat`, one
    outside [`lower`, `upper`], or `max_steps` < 1.

    Inputs not prescribed by the source: the secant slope in place of the book's Jacobian slope,
    the scale |`value_hat`| where no standard error is given, the evaluation at a finite bound
    after the last step, brentq in place of the book's interpolating spline, its tolerance, and
    a tau that is not finite read as twice the level inside it; the default level's own are
    `profile_t_level`'s.
    """
    return profile_interval_and_reason(profile, value_hat, s_hat, s2, dof, lower=lower,
                                       upper=upper, step0=step0, tau_level=tau_level,
                                       max_steps=max_steps)[0]


def profile_interval_and_reason(profile: Callable[[float], float], value_hat: float,
                                s_hat: float, s2: float, dof: float, *, lower: float,
                                upper: float, step0: Optional[float],
                                tau_level: Optional[float] = None,
                                max_steps: int = _PROFILE_MAX_STEPS
                                ) -> Tuple[Optional[ProfileInterval], str]:
    """`profile_interval` with why its interval is absent: `(interval, reason)`, the interval
    that function returns and `reason` '' beside it or, beside None, the key of
    `core.notes.NO_PM_REASONS` naming why: 'no_point_left_over' for a `dof` of zero or below
    (N = P, where s^2 has no value); 'exact_fit' for `s2` = 0 on a positive `dof` (a sum of
    squares of zero); 'not_finite' for each other case `profile_interval` lists (a non-finite
    `s_hat` or `s2`, a level that is not a positive finite number, no scale to step on, a
    profile call that returned NaN). Its arguments and its ValueError are that function's.

    Inputs not prescribed by the source: those `profile_interval` names."""
    v_hat, lo, hi = float(value_hat), float(lower), float(upper)
    if not math.isfinite(v_hat) or not (lo <= v_hat <= hi) or max_steps < 1:
        raise ValueError(f"value_hat must be finite and inside [lower, upper], and max_steps >= 1; "
                         f"got value_hat={value_hat!r}, lower={lower!r}, upper={upper!r}, "
                         f"max_steps={max_steps!r}")
    level = profile_t_level(dof) if tau_level is None else float(tau_level)
    if not (math.isfinite(level) and level > 0 and math.isfinite(s_hat) and s_hat >= 0
            and math.isfinite(s2) and s2 > 0):
        if dof <= 0:
            return None, 'no_point_left_over'
        return None, ('exact_fit' if s2 == 0 else 'not_finite')
    se = float(step0) if step0 is not None else float('nan')
    if not (math.isfinite(se) and se > 0):
        se = abs(v_hat)
        if not (math.isfinite(se) and se > 0):
            return None, 'not_finite'

    seen = {v_hat: 0.0}                 # tau by profiled value; the fit's own value has tau = 0
    record = {'calls': 0, 'best_v': None, 'best_s': float(s_hat)}

    def tau_at(v: float) -> float:
        if v in seen:
            return seen[v]
        s_val = float(profile(v))
        record['calls'] += 1
        if math.isnan(s_val):
            raise _ProfileNotANumber
        if s_val < record['best_s']:
            record['best_v'], record['best_s'] = v, s_val
        seen[v] = math.sqrt(max(s_val - s_hat, 0.0) / s2)    # an infinite S gives tau = inf
        return seen[v]

    def excess(u: float) -> float:
        # A tau that is not finite (an infinite sum of squares, or one whose quotient by s^2
        # overflows) is read as twice the level, so brentq's interpolation stays finite; a
        # finite tau is read as it is, so the search can interpolate from it. Either way brentq
        # returns a point where tau meets the level; where the bracket holds more than one,
        # which it returns depends on the values it reads.
        tau = tau_at(u)
        return (tau if math.isfinite(tau) else 2.0 * level) - level

    def crossing(inside: float, outside: float) -> float:
        xtol = 4.0 * math.ulp(max(abs(inside), abs(outside)))
        # The iteration limit is Brent's bound on his algorithm's evaluations, (k + 1)^2 - 2
        # with k = ceil(log2((b - a) / delta)) (Brent 1973, Eqs. 3.2 and 3.4, p. 53). His
        # stopping tolerance 2 delta is a relative 4 eps plus an absolute 2t (Eq. 2.9, p. 51),
        # and scipy stops at xtol + rtol |x|, so xtol is the book's 2t and delta is at least
        # xtol / 2. It is the book's bound for its own algorithm; scipy's code takes a different
        # formula for the extrapolation step (its docstring). scipy's default of 100
        # iterations is too few where tau jumps across the level by many decades: read as it
        # is, such a jump can cost two evaluations for each halving of the bracket.
        k = max(1, math.ceil(math.log2(2.0 * abs(outside - inside) / xtol)))
        root = optimize.brentq(excess, inside, outside, xtol=xtol, maxiter=(k + 1) * (k + 1) - 2)
        return abs(root - v_hat)

    def side(direction: float) -> Optional[float]:
        bound = hi if direction > 0 else lo
        if bound == v_hat:              # the fitted value sits on this bound (lo <= v_hat <= hi)
            return None
        delta = se / _PROFILE_STEP_DIVISOR
        t, inv_slope = 0.0, 1.0
        prev_v, prev_tau = v_hat, 0.0
        for _ in range(max_steps):
            t += inv_slope
            v = v_hat + direction * delta * t
            on_bound = direction * (v - bound) >= 0
            if on_bound:
                v = bound
            tau = tau_at(v)
            if tau >= level:
                return crossing(prev_v, v)
            if on_bound:
                return None
            # The inverse slope of tau against the step in units of se; a flat or falling tau
            # takes the longest step.
            rise, moved = tau - prev_tau, abs(v - prev_v) / se
            inv_slope = (min(_PROFILE_INVSLOPE_MAX, max(moved / rise, _PROFILE_INVSLOPE_MIN))
                         if math.isfinite(rise) and rise > 0 else _PROFILE_INVSLOPE_MAX)
            prev_v, prev_tau = v, tau
        if not math.isfinite(bound):
            return None
        return crossing(prev_v, bound) if tau_at(bound) >= level else None

    try:
        lower_hw, upper_hw = side(-1.0), side(1.0)
    except _ProfileNotANumber:
        return None, 'not_finite'
    best_v = record['best_v']
    return ProfileInterval(lower_hw, upper_hw, level,
                           improved_value=best_v,
                           improved_s=record['best_s'] if best_v is not None else None,
                           evaluations=record['calls']), ''


# ---------------------------------------------------------------------------
# Error propagation (first-order / delta method)
# ---------------------------------------------------------------------------

def se_or_none(x: Optional[float]) -> Optional[float]:
    """Normalize a standard error: return None unless it is a finite NON-NEGATIVE number
    (so 'no defensible uncertainty' is a clean None throughout, and NaN from a
    too-small fit never leaks into a displayed ±).

    Note the predicate admits exactly 0.0 and passes it through, which is why the
    zero-variance decision is taken at each PRODUCER -- at the operation that still knows
    what its zero means, rather than here, where the causes are already
    indistinguishable. The REGRESSION-side producers agree: `_diag_se`, `propagate` and
    `replicate_mean_se` all withhold a zero.

    That is a claim about those producers and NOT about the platform. **Known unguarded
    case:** the Monte-Carlo sites in `analysis/depolarization.py` hand this function a raw
    sample SD, and a collapsed Monte-Carlo spread passes through here as an SE of exactly
    0.0: `rod_dimensions_from_diffusion(1e-11, 1e4, temperature_K=298.15,
    viscosity_Pa_s=8.9e-4, d_t_se=1e-30, d_r_se=1e-25, n_mc=50)` returns
    `length_se = 0.0`. Input SEs that small are not reachable from the program's inputs,
    and the case is not guarded. The predicate is left admitting a zero so a future
    caller with a defensible one is not silently rewritten."""
    if x is None or not math.isfinite(x) or x < 0:
        return None
    return float(x)


def propagate(jac: Sequence[float], cov: np.ndarray) -> float:
    """Standard error of a scalar f(b): sqrt(J^T Cov J).
    (Theory-and-Equations-Guide, "Propagating a Covariance to a Derived Quantity (Delta Method)": delta-method propagation)

    `jac` is the gradient of f w.r.t. the parameters; `cov` their covariance.
    Returns NaN if the covariance is not finite, or if the propagated variance is not
    strictly positive: a near-singular covariance can make J^T Cov J cancel to a tiny
    negative or exactly-zero value in float arithmetic, and reporting that as SE = 0.0
    would be a spuriously tight, UNDER-reported uncertainty (the cardinal invariant-8
    failure). We return NaN instead, which `se_or_none` maps to None ("no defensible
    uncertainty") — a case every caller already handles.
    """
    jac_a = np.asarray(jac, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if not np.all(np.isfinite(cov)):
        return float('nan')
    var = float(jac_a @ cov @ jac_a)
    # isfinite: sqrt(inf) is inf, and an infinite SE is not an uncertainty. se_or_none
    # already rejects it downstream, so this is defence in depth -- but it keeps the
    # 'withhold rather than report a meaningless +/-' rule at the operation.
    return math.sqrt(var) if (math.isfinite(var) and var > 0) else float('nan')


def ratio_se(a: float, a_se: Optional[float],
             b: float, b_se: Optional[float]) -> Optional[float]:
    """SE of r = a/b for INDEPENDENT a, b: |a/b| sqrt((a_se/a)^2 + (b_se/b)^2).
    (Theory-and-Equations-Guide, "Propagating a Covariance to a Derived Quantity (Delta Method)": ratio propagation)

    Returns None unless both SEs are available and a, b are non-zero (so the
    fractional terms are defined). Used for rho = Rg/Rh (Rg from SLS, Rh from DLS —
    independent measurements) and rho_v = I_VH/I_VV (depolarization).

    Monte-Carlo-characterized (see the Theory-and-Equations-Guide, "Propagating a
    Covariance to a Derived Quantity (Delta Method)"). This first-order (delta-method) ratio
    SE, evaluated at each draw's values, reads wide of the sampling SD as the DENOMINATOR's
    fractional error grows, on the root mean square of the SE over that SD, for lognormal
    inputs at the coefficients of variation named (the reciprocal of a normal input has no
    finite variance): 1.008 for rho = Rg/Rh with Rg at 3 % and Rh, the noisy channel of a
    viscous solvent, at 5 %, and 1.090 with Rh at 15 %, by the heavy tail of 1/b as b
    approaches zero. The direction is set by which channel is noisy: rho_v = I_VH/I_VV,
    whose noisy channel I_VH is the numerator, reads 1.000 with I_VH at 15 % and at 30 %. A
    weak denominator's ± narrows with more points/replicates (a smaller denominator CV)."""
    if a_se is None or b_se is None:
        return None
    if a == 0 or b == 0 or not (math.isfinite(a_se) and math.isfinite(b_se)):
        return None
    # math.hypot, not sqrt(x**2 + y**2): the fractional errors are SQUARED, so a small
    # value overflows the square long before the fraction itself is remarkable -- with
    # the direct form, `ratio_se(1e-160, 1.0, 1.0, 1.0)` would raise OverflowError from
    # inside an SE helper whose contract is to return None when it cannot answer. hypot
    # is the canonical overflow-safe form of exactly this expression (it scales
    # internally), so it removes the intermediate rather than guarding it.
    out = abs(a / b) * math.hypot(a_se / a, b_se / b)
    return out if (math.isfinite(out) and out > 0) else None


def power_law_se(f_value: float, x_value: float, x_se: Optional[float],
                 exponent: float) -> Optional[float]:
    """SE of f = k * x^exponent from x's SE: |exponent| |f| (x_se/|x|).
    (Theory-and-Equations-Guide, "Propagating a Covariance to a Derived Quantity (Delta Method)": power-law propagation)

    For Rh = kT/(6 pi eta D) ~ D^-1, exponent = -1 gives sigma_Rh/Rh = sigma_D/D.
    Returns None if x_se is None/non-finite or x is zero.

    Invariant-8 note for the reciprocal (exponent = -1, e.g. Rh = C/D and Rh0 = C/D0).
    This is the first-order (delta-method) SE of a nonlinear transform, NOT a linear
    pass-through: it is the exact fractional relation sigma_f/f = |exponent| sigma_x/x,
    Monte-Carlo-validated against the sampling SD of C/D: evaluated at each draw's D, for a
    lognormal D at the coefficient of variation named, it reads wide of that SD as sigma_D/D
    grows, on the root mean square of the SE over the SD 1.010 where a real multi-angle
    Gamma-q^2 fit lives (sigma_D/D about 0.05) and 1.093 at 0.15,
    with the reciprocal tail dominating beyond about 0.3 — see ratio_se and the
    Theory-and-Equations-Guide, "Propagating a Covariance to a Derived Quantity (Delta Method)". The
    sphere radius R_rot ∝ D_r^(-1/3) (analysis.depolarization) is a second reciprocal-tail
    case, at one third the slope of the D^-1 case above, Monte-Carlo-validated on its
    own. The branching contraction factor g = (Rg / Rg_lin)^2 (exponent 2, from one
    branched Rg's SE, `analysis.utilities.branching_contraction_factor`) is a squared case,
    Monte-Carlo-validated on its own; h = Rh / Rh_lin (exponent 1) is a linear pass-through.
    Any new fractional-exponent call site needs its own Monte-Carlo gate before it ships
    (invariant 8) — this analysis does not extend to an untested exponent."""
    if x_se is None or not math.isfinite(x_se) or x_value == 0:
        return None
    # The RESULT is tested, not only the inputs: at a subnormal x the fractional error
    # saturates to `inf`, and callers assign this value straight onto a result object
    # (RodShapeResult, DDLSResult) without passing it through `se_or_none`, so an
    # infinite "uncertainty" would reach the result.
    out = abs(exponent) * abs(f_value) * (x_se / abs(x_value))
    return out if (math.isfinite(out) and out > 0) else None


# ---------------------------------------------------------------------------
# Replicate (repeat-measurement) statistics  --  the DLS uncertainty at one angle and concentration
# ---------------------------------------------------------------------------

@dataclass
class ReplicateStats:
    """Mean and standard error of a quantity measured across true replicates.

    This is the only honest uncertainty for a single-angle DLS dynamic result.
    A single correlogram cannot supply one (its lag channels are correlated,
    Schaetzel 1990 -> a within-curve OLS covariance under-reports). The defensible
    estimate is the spread of the per-replicate values from repeat measurements,
    the basis on which ISO 22412 states precision (as a standard deviation of
    repeats: sec. 10.1, p. 13, and sec. 10.3, p. 14). The estimator is GUM's
    (sec. 4.2.3, Eq. 5): the standard error of the mean, sem = sd / sqrt(n), with the
    sample SD (ddof = 1). `sem` is None for n < 2, where no spread is defined,
    and also when the replicates agree exactly -- see `replicate_mean_se`.

    `sem_absent` says why `sem` is None: '' where it is reported, else the key of
    `core.notes.NO_PM_REASONS` the withholding branch of `replicate_mean_se` decided:
    'one_measurement' for fewer than two finite values, 'repeats_agree' for exact agreement
    with no resolution, 'not_finite' where no finite positive ± is left: values that differ
    by a spread that underflowed or saturated, or a resolution that is not a positive finite
    number.
    """
    mean: float
    sd: Optional[float]              # sample SD (ddof=1); None for n < 2 or exact agreement
    sem: Optional[float]            # sd / sqrt(n); None wherever `sd` is, unless a
                                    # resolution term entered (`resolution_u`)
    n: int
    # The rectangular resolution term delta / sqrt(12) when the caller passed a
    # `resolution` and it entered `sem` in quadrature; None otherwise.
    resolution_u: Optional[float] = None
    sem_absent: str = ''             # why sem is None; '' where it is reported


def replicate_mean_se(values: Sequence[float],
                      resolution: Optional[float] = None) -> ReplicateStats:
    """Mean +/- standard error of a parameter across replicate measurements.
    (Theory-and-Equations-Guide, "Repeat Measurements: a DLS Dynamic Uncertainty from Replicates": replicate mean/SEM)

    For n independent repeats x_1..x_n of one quantity (e.g. Rh fitted from each
    of a SMALS 10-run replicate set):

        mean = (1/n) sum_i x_i
        sd   = sqrt( sum_i (x_i - mean)^2 / (n - 1) )       (sample SD)
        sem  = sd / sqrt(n)

    Non-finite values are dropped first. Returns sd = sem = None when fewer than
    two finite values remain (a single datum has no spread). This is the
    repeat-measurement uncertainty (GUM sec. 4.2.3, Eq. 5; ISO 22412 prints the
    standard deviation of repeats, not this estimator), the estimator behind the
    platform's DLS dynamic ± from repeats -- deliberately NOT derived from one correlogram.

    Replicates that AGREE EXACTLY, with no `resolution` given, are WITHHELD too (sd = sem =
    None), which reaches the user as an empty ± cell rather than `0`: they have no spread,
    so no spread-based ± is honest, and invariant 8 omits a ± when none is
    honest (with a `resolution`, below, they report its ± alone). The
    test is equality of the finite values themselves, not a computed SD compared with
    zero, because floating-point rounding in the mean can leave identical replicates with
    an SD of ~1e-15. The zero
    is real -- identical replicates are a genuine measurement that really did agree to
    the last bit, unlike an exact fit's residual-free covariance -- but reporting it
    would still be a claim of infinite precision, and 0.0 is the maximal under-report,
    the one direction invariant 8 forbids in the default path. It is rare on continuous fitted
    values (a zero-noise synthetic set, the same run loaded twice) but routine on values fixed
    to a grid: replicate distribution peak radii sit on grid nodes and often all agree. It is
    the same zero rule `_diag_se` and `propagate` apply to a variance; `n` is still
    reported, so "how many repeats" is not lost with the ±. Only this function holds the
    values whose agreement is the condition: `_diag_se` and `propagate` receive or form a
    variance, and a variance of exactly zero is their condition.

    `resolution` is for values that are QUANTIZED readings: the step delta, in the values'
    own unit, of the ladder they were read off. Each reading then stands for any value
    within half a step of it, a rectangular distribution with standard uncertainty
    delta / sqrt(12) (GUM F.2.2.1, p. 64; 4.3.7, p. 13), and identical repeats do not make
    it zero. It enters in quadrature with the spread, the GUM's own combination for a mean
    of repeated readings off a display of resolution delta (H.6.3.1, Eq. H.35, p. 105):

        sem = sqrt( sd^2 / n + delta^2 / 12 )

    so identical values report sem = delta / sqrt(12) instead of being withheld, with `sd`
    still None (they have no spread to report). The combination is `math.hypot`, which
    neither underflows nor overflows where its terms are representable, so no further guard
    has to be aligned with it by hand. Readings that DIFFER and leave no honest spread (the SD
    underflowing or saturating, the numeric arms below) still withhold: the resolution term
    alone would under-report the spread the arithmetic lost. Fewer than two values still
    withhold: a single reading is not a replicate statistic. A `resolution` that is not a
    positive finite number withholds as well, since the caller asked for a term it could
    not size.
    """
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return ReplicateStats(mean=float('nan'), sd=None, sem=None, n=0,
                              sem_absent='one_measurement')
    mean = float(arr.mean())
    if n < 2:
        return ReplicateStats(mean=mean, sd=None, sem=None, n=n, sem_absent='one_measurement')
    # Replicates that agree exactly have no spread: with no resolution they carry no ± (the
    # cell is empty, never 0), and with one the quantized arm below reports its ± alone. The
    # agreement is decided on the VALUES, never on the SD it should
    # produce: for a value- and n-dependent share of doubles, `mean([x] * n)` is one ulp
    # off x unless n is a power of two, and identical replicates then have an SD of ~1e-15.
    agreed = bool(arr.min() == arr.max())
    sd = float(arr.std(ddof=1))
    sem = sd / math.sqrt(n) if math.isfinite(sd) else float('nan')
    # The numeric arms guard both float tails. `sd > 0` withholds replicates that differ
    # by so little that their squared deviations underflow (`[1e-162, 0.0]` gives sd = 0.0).
    # `math.isfinite(sd)` closes the other tail, where replicates ~1e300 apart saturate the
    # SD to inf. `sem > 0` is defence only: a nonzero sample SD is at least ~1e-162, so
    # dividing it by sqrt(n) cannot underflow at any reachable n.
    spread_ok = not agreed and math.isfinite(sd) and sd > 0 and math.isfinite(sem) and sem > 0
    if resolution is None:
        if not spread_ok:
            return ReplicateStats(mean=mean, sd=None, sem=None, n=n,
                                  sem_absent='repeats_agree' if agreed else 'not_finite')
        return ReplicateStats(mean=mean, sd=se_or_none(sd), sem=se_or_none(sem), n=n)
    # The quantized arm. Only readings that AGREE contribute a zero spread, and the
    # resolution then carries the whole ±. Readings that differ but whose SD underflowed
    # (the 1e-300 tail) or saturated (the 1e+300 tail) withhold exactly as above: a real
    # spread the arithmetic lost cannot be replaced by the resolution term alone, which
    # would under-report it.
    res = float(resolution)
    u_res = res / math.sqrt(12.0) if (math.isfinite(res) and res > 0) else float('nan')
    if not (math.isfinite(u_res) and u_res > 0) or not (agreed or spread_ok):
        return ReplicateStats(mean=mean, sd=None, sem=None, n=n, sem_absent='not_finite')
    sem_spread = 0.0 if agreed else sem
    combined = math.hypot(sem_spread, u_res)
    if not (math.isfinite(combined) and combined > 0):
        return ReplicateStats(mean=mean, sd=None, sem=None, n=n, sem_absent='not_finite')
    return ReplicateStats(mean=mean, sd=se_or_none(sd) if spread_ok else None,
                          sem=combined, n=n, resolution_u=u_res)


# ---------------------------------------------------------------------------
# A variance function from replicates (Carroll & Ruppert 1988)
# ---------------------------------------------------------------------------

def log_sd_offset(n_replicates: int) -> float:
    """E[ln s] - ln sigma for the sample standard deviation s (ddof = 1) of `n_replicates`
    independent normal observations with standard deviation sigma.

    With nu = n - 1, nu s^2 / sigma^2 follows chi-square on nu degrees of freedom, whose
    logarithm has mean digamma(nu / 2) + ln 2, so

        E[ln s] - ln sigma = (1/2) [digamma(nu / 2) + ln(2 / nu)],

    -0.6352, -0.2886 and -0.1845 for 2, 3 and 4 replicates, always negative (ln is concave,
    and E[s] <= sigma). Carroll & Ruppert 1988 (p. 89, after Raab 1981) print this intercept
    for 2, 3 and 4 replicates as 0.635, 0.288 and 0.182 with a plus sign, and say "one should
    subtract" it from the logarithm of a sample standard deviation before regressing on it:
    their magnitudes for 2 and 3 replicates match to the printed digits, their 0.182 for 4
    reads 0.1845 here, and their sign cannot hold, since the expectation lies below ln sigma
    (a Monte Carlo of two million samples reads -0.6357, -0.2894 and -0.1849). Subtracting
    this function's value is their correction with the sign that holds.

    NaN for fewer than two replicates, where no standard deviation exists.

    Inputs not prescribed by the source: the closed form in place of the printed table, and
    its sign, the one the normal distribution gives.
    """
    n = int(n_replicates)
    if n < 2:
        return float('nan')
    nu = n - 1
    return float(0.5 * (special.digamma(0.5 * nu) + math.log(2.0 / nu)))


def variance_function_degree(n_distinct: int) -> Optional[int]:
    """The degree in the predictor of the logarithm of the relative standard deviation a
    variance function fits over groups holding `n_distinct` distinct predictor values:
    quadratic (2) from four, linear (1) at three, None below three.

    Carroll & Ruppert 1988 name both forms, the logarithm of the standard deviations "linear or
    quadratic in the predictors" (p. 65), and rule out weights taken point by point from a few
    replicates, which are "wildly unstable" (p. 12). A quadratic over three distinct predictor
    values passes through each one's mean logarithm, a weight read at each predictor point by
    point; the linear form keeps a residual degree of freedom there, smoothing over the design
    as the quadratic does from four. The fits that read the function take three angles at the
    least, so no minimum beyond that is set.

    Inputs not prescribed by the source: the choice between the two forms by the count of
    distinct predictor values.
    """
    n = int(n_distinct)
    if n < 3:
        return None
    return 1 if n == 3 else 2


@dataclass(frozen=True)
class VarianceFunction:
    """A fitted variance function: the relative standard deviation of one observation as
    exp(c0 + c1 u [+ c2 u^2]), u = (x - `x_center`) / `x_scale`, `coeffs` (c0, c1[, c2]) in
    ascending power (`fit_variance_function`)."""
    coeffs: tuple
    x_center: float
    x_scale: float
    n_groups: int

    def relative_sd(self, x) -> np.ndarray:
        """The fitted relative standard deviation of one observation at each x."""
        u = (np.asarray(x, dtype=float) - self.x_center) / self.x_scale
        log_g = np.zeros_like(u)
        for power, c in enumerate(self.coeffs):
            log_g = log_g + c * u ** power
        return np.exp(log_g)


def fit_variance_function(x, sd, n_replicates) -> Optional[VarianceFunction]:
    """The logarithm of the relative standard deviation of one observation, fitted linear or
    quadratic in a predictor x over groups of replicates (Carroll & Ruppert 1988, p. 65: "the
    logarithm of the standard deviations as linear or quadratic in the predictors"), the form
    `variance_function_degree` gives for the groups' count of distinct x: quadratic from four,
    linear at three.

    Group j has predictor `x[j]`, the sample standard deviation `sd[j]` of its replicates
    (relative to their level, so dimensionless) and its replicate count `n_replicates[j]`.
    Each ln sd[j] is first relieved of the intercept its own count gives the expected
    logarithm of a sample standard deviation (`log_sd_offset`; Carroll & Ruppert p. 89), so
    groups with different counts estimate one curve; the polynomial is then fitted to them by
    ordinary least squares. The groups are smoothed into one function rather than each
    weighting its own points, since a weight taken point by point from a few replicates is
    unstable (Carroll & Ruppert p. 12). x is centred and scaled to half its range before the
    fit, which leaves the fitted curve unchanged and conditions the design.

    Returns None when the groups hold fewer than three distinct x. Raises ValueError on a
    group the fit cannot read: a predictor or standard deviation that is not finite, a
    standard deviation at or below zero, or fewer than two replicates; the caller decides
    which groups enter.

    Inputs not prescribed by the source: the form by the count of distinct x
    (`variance_function_degree`), the predictor, chosen by the caller, and ordinary least
    squares on the logarithms.
    """
    x = np.asarray(x, dtype=float).ravel()
    sd = np.asarray(sd, dtype=float).ravel()
    n = np.asarray(n_replicates).ravel()
    if not (x.size == sd.size == n.size):
        raise ValueError(f"x, sd and n_replicates must have one entry per group; got "
                         f"{x.size}, {sd.size} and {n.size}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(sd)) and np.all(sd > 0)):
        raise ValueError("every group needs a finite predictor and a finite positive "
                         "standard deviation")
    if not np.all(n >= 2):
        raise ValueError("every group needs two or more replicates")
    degree = variance_function_degree(np.unique(x).size)
    if degree is None:
        return None
    center = 0.5 * (float(x.max()) + float(x.min()))
    scale = 0.5 * (float(x.max()) - float(x.min()))
    u = (x - center) / scale
    z = np.log(sd) - np.array([log_sd_offset(int(m)) for m in n])
    design = np.column_stack([u ** power for power in range(degree + 1)])
    coeffs = _lstsq_coeffs(design, z)
    return VarianceFunction(tuple(float(v) for v in coeffs), center, scale, int(x.size))
