"""
analysis/dls/channel_noise.py
=============================

The per-channel noise models of a photon-correlation estimate g2(tau) - 1, and the
per-channel sample-time rule they need. The DLS fits weight their residuals by these
standard deviations, and the synthetic correlogram generator
(analysis/utilities.generate_synthetic_correlogram) draws its noise from the same
functions, so a planted noise level and the weight later built from it are one
computation.

  * Schaetzel (1990) Eq. (49), the variance of a single-exponential correlation estimate,
    in full (`_schatzel_sd`) and in its infinite-count-rate classical limit
    (`_schatzel_classical_sd`).
  * Biganzoli and Ferri (2018) Eq. (9) with Eq. (10), the same variance exact in the decay
    per sample time Gamma_k (`_biganzoli_sd`), which refuses an input it is not written
    for with a `_Eq9Refused` carrying the cause.
  * The sample time Delta_t_k of an axis that states none (`_channel_sample_times`), read
    off its lags so that each lag is a whole number of sample times; the engine's entry
    point, and the rule's normative home, is
    analysis/dls/_common.channel_sample_times.

Each noise model returns a RELATIVE shape in arbitrary units: only ratios between its
channels mean anything. Pure functions: arrays and scalars in, arrays out, inputs never
mutated. The equations, with their printed pages, are in the Theory-and-Equations-Guide,
"The Noise on a Correlogram".
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


def _schatzel_sd(tau: np.ndarray, sample_times: np.ndarray, gamma_bar: float,
                 beta: float,
                 mean_count_rate_cps: Optional[float] = None) -> np.ndarray:
    """Relative per-channel SD of g2-1 from Schaetzel (1990) Eq. (49), ALL SIX groups.

    Eq. (49) (printed p. 296) is the variance of the normalized correlation estimator for
    gamma-Lorentzian light, whose field correlation is chi_k = exp(-Gamma |k|) (Sec. 2.5,
    Eq. (42), printed p. 295) -- a single exponential, Gamma the decay per sample time:

        var(g_n(k)) = M^-1 beta^2 {
              coth(2 Gamma) + e^(-4 Gamma k) [2k + coth(2 Gamma)]
            + 2 beta e^(-4 Gamma k) [-2k + coth(2 Gamma) - 2 coth(Gamma)]
            + 4 beta e^(-2 Gamma k) coth(Gamma)
            + 2 beta^-1 n_bar^-1 [1 + e^(-4 Gamma k) + 2 beta e^(-2 Gamma k)]
            + beta^-2 n_bar^-2 [1 + beta e^(-2 Gamma k)] }

    with, per channel, beta the intercept, Gamma_k = gamma_bar * Delta_t_k, k =
    tau_k / Delta_t_k the channel index within its block, M_k = T / Delta_t_k the number
    of products averaged, and n_bar the mean counts per sample time. The first four groups
    are the CLASSICAL ones and depend only on beta, Gamma_k and k; the last two, the cross
    and shot-noise contributions, carry n_bar and vanish as the mean count rate goes to
    infinity.

    `mean_count_rate_cps=None` (the default) drops those two, which is the
    infinite-count-rate CLASSICAL LIMIT that `_schatzel_classical_sd` exposes as its own
    entry point; this function is the computation both go through, so the two forms cannot
    drift apart. With a rate, n_bar_k = mean_count_rate_cps * Delta_t_k -- mean counts per
    sample time, evaluated per block, the multi-tau substitution of Biganzoli and Ferri
    (2018, p. 29381).

    THE RUN DURATION T CANCELS, with or without the shot groups: M_k enters only as
    1/M_k = Delta_t_k / T, in which T is the same for every channel, and neither shot group
    carries an M of its own. So no T is taken, and the return is a RELATIVE shape in
    arbitrary units -- only ratios between its entries mean anything. The per-channel
    Delta_t_k survives, which is what makes the coarse blocks the noisy ones.

    THREE STATED APPROXIMATIONS, shared by both forms. (1) Eq. (49) is derived for a SINGLE
    exponential; a multimodal spectrum is fed in through its amplitude-weighted mean decay
    rate gamma_bar, which is the generator's own ground truth rather than a fitted guess,
    but it is still an effective-Gamma substitution. (2) Only the SHAPE is used: the caller
    sets the absolute scale (the generator through `noise_level`, see
    `generate_synthetic_correlogram`), because an absolute prediction would need a real
    photon count rate and the acquisition's normalisation convention, neither of which a
    generator can honestly supply.
    (3) Eq. (49) is a CLOSED FORM derived for Gamma = Delta_t / tau_c << 1 (Biganzoli and
    Ferri 2018, p. 29378). A multi-tau axis violates that in its coarsest blocks by
    construction, which is where this shape is least trustworthy. Their Eq. (9) is the
    exact-in-Gamma generalisation and the canonical replacement, implemented beside this
    function as `_biganzoli_sd`; the generator offers that exact form as
    noise_model='biganzoli_classical' / 'biganzoli_full' and keeps this closed form as its
    'schatzel_*' models. This closed form weights no real data: the nonlinear cumulant's
    sourced weight evaluates the exact form, of which this is the Gamma << 1 limit -- kept
    as the generator's 'schatzel_*' models and as the limit the exact form is checked
    against, never as a user-selectable weighting.

    The Theory-and-Equations-Guide, "The Noise on a Correlogram" carries the equation
    for a reader who does not have this file.
    """
    dt = sample_times
    gamma_dt = gamma_bar * dt
    # Guarded on the COMPUTED product, not on gamma_bar or dt separately: coth(Gamma)
    # is 1/tanh, so a Gamma that underflows to 0.0 divides by zero, and neither input
    # alone can be blamed -- a small gamma_bar with a fine sample time is what gets
    # there. The other tail is safe: a huge Gamma sends tanh to 1 and every
    # exponential to 0.
    if not (np.all(np.isfinite(gamma_dt)) and np.min(gamma_dt) > 0):
        raise ValueError(
            f"the Schaetzel noise model needs a positive finite decay-per-sample-time "
            f"gamma_bar * Delta_t on every channel; the smallest is "
            f"{float(np.min(gamma_dt))!r} for gamma_bar = {gamma_bar!r} s^-1. Check the "
            f"population sizes and multitau_dt0_s."
        )
    k = tau / dt
    coth_2g = 1.0 / np.tanh(2.0 * gamma_dt)
    coth_g = 1.0 / np.tanh(gamma_dt)
    e4 = np.exp(-4.0 * gamma_dt * k)
    e2 = np.exp(-2.0 * gamma_dt * k)
    braces = (
        coth_2g
        + e4 * (2.0 * k + coth_2g)
        + 2.0 * beta * e4 * (-2.0 * k + coth_2g - 2.0 * coth_g)
        + 4.0 * beta * e2 * coth_g
    )
    # 1/M_k = Delta_t_k / T, with the common 1/T dropped -- see the docstring.
    if mean_count_rate_cps is None:
        var = (beta * beta * dt) * braces
    else:
        # n_bar is COMPUTED from two inputs, so the guard is on it and on the variance
        # it produces rather than on the count rate alone, and it is two-sided: a huge
        # rate is harmless (the shot groups vanish, recovering the classical limit)
        # while a tiny one sends 1/n_bar^2 to inf long before n_bar itself underflows
        # to 0. Computing first and testing the result is what keeps the predicate and
        # the operation the same expression. `nbar * nbar`, never `nbar ** 2`: on a
        # Python float `**` RAISES OverflowError where `*` saturates to inf, which
        # would beat the guard to the answer.
        nbar = mean_count_rate_cps * dt
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            braces = braces + (
                (2.0 / (beta * nbar)) * (1.0 + e4 + 2.0 * beta * e2)
                + (1.0 / (beta * beta * nbar * nbar)) * (1.0 + beta * e2)
            )
            var = (beta * beta * dt) * braces
        if not (np.all(np.isfinite(nbar)) and np.min(nbar) > 0
                and np.all(np.isfinite(var))):
            raise ValueError(
                f"mean_count_rate_cps = {mean_count_rate_cps!r} gives mean counts per "
                f"sample time that the Schätzel variance's shot-noise terms cannot use "
                f"(Theory Guide §2.3): the smallest "
                f"n_bar over the channels is {float(np.min(nbar))!r}, and the terms in "
                f"1/n_bar and 1/n_bar^2 must stay finite on every channel. Use a "
                f"realistic photon count rate (a real file's is tens to hundreds of kHz)."
            )
    # The third group is negative-going, so floating cancellation can leave a variance
    # a few ulp below zero where the true value is ~0; clamping keeps that from
    # becoming a nan SD. It is a rounding floor, not a physical one.
    return np.sqrt(np.maximum(var, 0.0))


def _schatzel_classical_sd(tau: np.ndarray, sample_times: np.ndarray,
                           gamma_bar: float, beta: float) -> np.ndarray:
    """Relative per-channel SD of g2-1 from Schaetzel (1990) Eq. (49), CLASSICAL LIMIT.

    The `mean_count_rate_cps=None` branch of `_schatzel_sd`: Eq. (49)'s four classical
    groups, with the two n_bar groups dropped -- the limit as the mean count rate goes to
    infinity. `_schatzel_sd`'s docstring prints the equation, defines its symbols, states
    the approximations both forms share and why the run duration cancels (so none is taken
    here); both go through that one computation, so the limit cannot drift from the
    equation it is a limit of. The return is a relative shape in arbitrary units.

    What is specific to the limit is how far it is from real data. Peters (1993, p. 152)
    reports, for one latex sample (0.25 ms decay time, 300 kHz mean count rate, ALV-5000),
    that this classical intensity noise "dominates in almost every correlation channel
    except the first 32 channels, where photon noise still contributes significantly". On
    that run the limit describes most of the axis; the channel count belongs to that sample
    and count rate, not to axes in general. That the limit degrades at low count rate is
    this program's own reading of the two dropped groups, not Peters'.

    And it is at its worst where a fit looks. Dropping the two n_bar groups is not a small
    approximation over the channels that carry fit weight: a cumulant's retained range IS
    the short-lag region, which is where Peters says shot noise still matters. So the shot
    groups are available opt-in: they take one input, a photon count rate, which the ALV
    and Brookhaven headers carry, and `generate_synthetic_correlogram`'s
    `noise_model='schatzel_full'` turns them on. The Theory-and-Equations-Guide, "The Noise
    on a Correlogram" carries this limit and its figures for the reader who does not have
    this file.
    """
    return _schatzel_sd(tau, sample_times, gamma_bar, beta,
                        mean_count_rate_cps=None)


#: Above this decay per sample time Gamma_k, `_biganzoli_sd` evaluates Eq. (9) in its
#: large-Gamma asymptotic form rather than directly: sinh^6(Gamma) leaves float near
#: Gamma ~ 120, and past 30 every factor the asymptote drops is 1 to below float
#: resolution (6 e^(-60) ~ 5e-26). On k = 1..30, beta in {1, 0.8, 0.5}, classical and
#: n_bar in {1, 0.1}, with and without a run duration, the two forms agree on the
#: variance to 1.0e-15 just below the switch and 6.7e-16 just above it, and each to
#: 8.9e-16 of Eq. (9) in 250-digit arithmetic (never above 7e-15 on 15..100).
_BIGANZOLI_ASYMPTOTE_GAMMA = 30.0

#: Below this Gamma, Eq. (10)'s chi0^2 is summed from its Taylor series rather than
#: formed as written, whose cancellation costs ~eps / Gamma. On [0.05, 0.2] against
#: 60-digit arithmetic the series is good to 2.2e-16 and the closed form to 3.6e-15, the
#: two within 3.4e-15 of each other on either side of the switch.
_BIGANZOLI_CHI0_SERIES_GAMMA = 0.1
#: chi0^2 = 2 * sum_{n >= 0} (-2 Gamma)^n / (n + 2)!, coefficients of Gamma^n.
_BIGANZOLI_CHI0_SERIES = tuple(2.0 * (-2.0) ** n / math.factorial(n + 2)
                               for n in range(14))

#: How far from an integer, relative to it, a lag index k = tau / Delta_t is still that
#: integer in `_biganzoli_sd`: the tolerance the Brookhaven parser matches a delay written
#: as '%.9e' to (`parsers.brookhaven_dat._HS_DELAY_RTOL`). Why it is needed: near k = 1
#: Eq. (9)'s S5 group grows as (k - 1) e^Gamma, so k = 1 + ulp moves the SD by -15 % at
#: Gamma = 48 and k = 1 - ulp inflates it x153 at Gamma = 60.
_BIGANZOLI_LAG_INDEX_RTOL = 1e-6


class _Eq9Refused(ValueError):
    """`_biganzoli_sd` refused its inputs, and on which: `cause` is the refusal's key
    (`decay_per_sample_time`, `zero_lag`, `lag_index`, `run_duration`, `count_rate`,
    `channel_sd`),
    the one a weight that falls back names (`cumulants._WEIGHT_CAUSES`), and the message
    names the input to change. A `ValueError`, so a caller that catches one still does."""

    def __init__(self, cause: str, message: str) -> None:
        super().__init__(message)
        self.cause = cause


def _biganzoli_sd(tau: np.ndarray, sample_times: np.ndarray, gamma_bar: float,
                  beta: float, mean_count_rate_cps: Optional[float] = None,
                  duration_s: Optional[float] = None) -> np.ndarray:
    """Relative per-channel SD of g2-1 from Biganzoli and Ferri (2018) Eq. (9), exact in Gamma.

    The synthetic generator's two 'biganzoli_*' noise models draw through this same
    function, so a planted correlogram's SD and a weight built from it are one
    computation.

    Eq. (9) with Eq. (10) (printed p. 29378) is the variance of a photon-correlation
    estimate for a single exponential with triangular averaging carried to all orders,
    so it holds for any decay per sample time Gamma = Delta_t / tau_c, not only
    Gamma << 1. With k the lag index, M = T / Delta_t the number of sample times in the
    run, n_bar the mean counts per sample time, and the shorthands
    S_n = sinh^n(Gamma) / Gamma^n, E2 = e^(-2 Gamma k), E4 = e^(-4 Gamma k):

        sigma^2(k) = beta^2 / (M - k) * {
              2 S2 chi0^2 E4 + 4 beta S2 chi0^2 E2 + 8 beta S3 chi0 E4
            + S4 [coth(2 Gamma) - 1 + 4 beta E2 (coth(Gamma) - 1)
                  + E4 (a coth(2 Gamma) + c)]
            + 4 beta S6 E4 (coth(Gamma) - 1) - 8 beta S5 E4 (k - 2 + coth(Gamma))
            + chi0^4
            + 2 beta^-1 n_bar^-1 [chi0^2 + S2 E2 (E2 + 2 beta chi0)
                                  + 2 beta S3 E4 - 2 beta S4 E4]
            + beta^-2 n_bar^-2 [1 + beta S2 E2] }

    with, from Eq. (10), chi0^2 = (2 Gamma - 1 + e^(-2 Gamma)) / (2 Gamma^2),
    a = 1 + 2 beta and c = 2k + 4 beta k - 2 - 8 beta + 4 beta chi0^2 - 16 beta chi0.
    The same page states that Eq. (9) tends to Schaetzel (1990) Eq. (49), printed p. 296
    (`_schatzel_sd`), as Gamma << 1; the sum converges at O(Gamma^2), though its term
    groups do not map one to one onto Eq. (49)'s. The paper's own restatement of
    Eq. (49), its printed Eq. (7), carries a misprint (-2 coth(2 Gamma) where Schaetzel
    has -2 coth(Gamma)); the paper's Fig. 2 was computed with Schaetzel's form, so
    Eq. (49) is the reference and Eq. (7) is not coded from.

    THE RUN DURATION NO LONGER CANCELS. Eq. (9) replaces Eq. (49)'s 1/M by 1/(M - k),
    the effective number of products at lag k (p. 29378), and on a channel of sample
    time Delta_t_k that is Delta_t_k / (T - tau_k). The tau_k in it differs per channel,
    so T drops out of the RELATIVE shape only when T >> tau_max. Given `duration_s`, the
    prefactor is Delta_t_k / (T - tau_k); without one it is Delta_t_k, the T -> infinity
    form with the common 1/T dropped, exactly the convention `_schatzel_sd` uses for its
    1/M. Either way the return is a relative shape in arbitrary units. A lag at or past
    the end of the run has no products and is refused, never returned as an infinite or
    negative variance.

    Per channel, Gamma_k = gamma_bar * Delta_t_k, k = tau_k / Delta_t_k and
    n_bar_k = mean_count_rate_cps * Delta_t_k, with beta the same on every stage -- the
    multi-tau substitution of Biganzoli and Ferri (2018, p. 29381). k enters Eq. (9) as
    a whole lag index of at least 1 (tau_k = k Delta_t_k, their Eq. (2), p. 29376), which
    a multi-tau axis satisfies, so a k within `_BIGANZOLI_LAG_INDEX_RTOL` of an integer --
    the rounding a written delay carries -- is evaluated AT that integer. Any other k on a
    channel with tau_k > 0 is REFUSED before anything is evaluated, naming the channel's
    lag, sample time and index: off the integers the expression is not a variance (near
    k = 1 its S5 group grows as (k - 1) e^Gamma, so a k below 1 can give an SD inflated
    without limit, and one just above 1 a collapsed one, both finite and positive). A
    sample time that does not divide its lag a whole number of times contradicts it. The
    axis stand-in (`_channel_sample_times`) always gives a whole index, so only a stated
    sample time can reach the refusal. A tau = 0 channel (k = 0 exactly) is REFUSED under
    its own cause, before any part of Eq. (9) is evaluated: the source derives the zero-lag
    factor apart from Eq. (9)'s and prints no k = 0 form of it (the comment at the refusal
    gives the loci), so the caller takes its recorded fallback rather than a variance evaluated
    where Eq. (9) is not written. The estimator it describes
    uses the symmetric normalization of their Eqs. (2)-(3) (p. 29376). That premise is
    inherited from Eq. (49) and disclosed here, not chosen: no export records which
    normalization the correlator applied.

    METHOD STATUS: the canonical form. Eq. (9) is the exact-in-Gamma variance and
    supersedes Eq. (49) outside Gamma << 1. Three named divergences for practicality,
    each a limit or a rewriting of Eq. (9), none a different model:
    (1) the CLASSICAL LIMIT when `mean_count_rate_cps` is None -- the two n_bar brackets
        are dropped, as `_schatzel_sd` drops Eq. (49)'s;
    (2) the T -> INFINITY FORM when `duration_s` is None -- 1/(M - k) taken as 1/M, the
        common 1/T dropped;
    (3) the LARGE-GAMMA ASYMPTOTIC BRANCH above `_BIGANZOLI_ASYMPTOTE_GAMMA`. Direct
        evaluation leaves float range near Gamma ~ 120, where sinh^6(Gamma) overflows,
        and a correlator's coarsest blocks reach past that on slow samples. Above the
        switch every S_n is taken as e^(n Gamma) / (2 Gamma)^n and every coth as 1 plus
        its leading exponential; the factors dropped are 1 to below float resolution
        there. Each surviving exponential is merged with the E2 or E4 it multiplies into
        one exp of an integer multiple of Gamma, and the classical braces are carried
        scaled by Gamma^2, since they fall as chi0^4 ~ 1/Gamma^2 and the variance would
        otherwise underflow past Gamma ~ 1e154 while the SD stays representable. The
        switch sits at Gamma = 30, where the two forms agree with each other and with
        Eq. (9) in 250-digit arithmetic to about 1e-15 relative on the variance, on both
        sides (the constant's comment carries the figures).

    Below `_BIGANZOLI_CHI0_SERIES_GAMMA`, chi0^2 is summed from its Taylor series,
    1 - 2 Gamma / 3 + Gamma^2 / 3 - ..., because the closed form cancels to a relative
    error ~ eps / Gamma and reaches zero or below near Gamma ~ 1e-16. Every coth - 1 is
    formed as 2 / expm1(2 x), and k - 2 + coth(Gamma) as (k - 1) + (coth(Gamma) - 1), so
    the k = 1 channel does not cancel.

    Raises `_Eq9Refused`, a ValueError carrying the refusal's cause key, naming the input
    to change, unless Gamma_k, n_bar_k (when a rate is given) and T - tau_k (when a
    duration is given) are finite and positive on every channel, no channel has
    tau_k = 0, every channel with tau_k > 0 has a whole lag index of at least 1, and the
    SD returned is finite and positive on every channel.
    """
    tau, dt = np.broadcast_arrays(np.asarray(tau, dtype=float),
                                  np.asarray(sample_times, dtype=float))
    gamma_dt = gamma_bar * dt
    # Guarded on the COMPUTED product, as in `_schatzel_sd`: an underflowed Gamma divides
    # by zero in every coth, and no single input is to blame for the product.
    if not (np.all(np.isfinite(gamma_dt)) and np.min(gamma_dt) > 0):
        raise _Eq9Refused(
            'decay_per_sample_time',
            f"the Biganzoli-Ferri variance needs a positive finite decay-per-sample-time "
            f"gamma_bar * Delta_t on every channel; the smallest is "
            f"{float(np.min(gamma_dt))!r} for gamma_bar = {gamma_bar!r} s^-1."
        )
    # Eq. (9) is a function of an INTEGER lag index, and k = tau / Delta_t comes from two
    # floats a file or a layout wrote: a k one rounding from an integer IS that integer.
    # Snapped here, where k is formed, so no second predicate stands beside it (this
    # comment is the rule's normative home).
    with np.errstate(over='ignore', invalid='ignore'):
        k = tau / dt
        k_int, whole = _whole_lag_index(k)
    k = np.where(whole, k_int, k)
    # A zero lag (k = 0) is refused before any part of Eq. (9) is evaluated. Biganzoli & Ferri
    # derive the zero-lag factor apart in Appendix B, Eq. (22) "for k = 0" against Eq. (23)
    # "for k != 0", whose sinh(Gamma)/Gamma factors are Eq. (9)'s S_n (printed p. 29389);
    # the variance sums behind Eq. (9) (Eq. (26), printed p. 29390) meet chi_0 at i = 0 and
    # at i = -2k, which coincide at k = 0. They print no k = 0 form of Eq. (9), though
    # their stage s = 0 lags start at k = 0 (Eq. (11)(a), printed p. 29380). So the channel
    # is refused and the caller takes its recorded fallback; no k = 0 variance is derived.
    zero_lag = tau == 0.0
    if np.any(zero_lag):
        bad = int(np.argmax(zero_lag))
        raise _Eq9Refused(
            'zero_lag',
            f"The Biganzoli–Ferri variance is written for a lag index k = tau / Delta_t "
            f"of at least 1 (Theory Guide §3.2.9), and the channel at lag "
            f"tau = {float(tau[bad])!r} s has k = 0, where the source derives the zero-lag "
            f"factor apart and prints no form of this variance. Drop the zero-lag channel "
            f"with the first-channel skip (skip_initial_channels = 1)."
        )
    # What the snap leaves off the integers is refused before anything is evaluated: Eq. (9)
    # is written on tau_k = k Delta_t with k a whole number of at least 1, and off that
    # premise the expression is not a variance.
    off_index = (tau > 0) & ~whole
    if np.any(off_index):
        bad = int(np.argmax(off_index))
        raise _Eq9Refused(
            'lag_index',
            f"The Biganzoli–Ferri variance is written on a whole lag index k = tau / "
            f"Delta_t of at least 1 (Theory Guide §3.2.9), and "
            f"the channel at lag tau = {float(tau[bad])!r} s has sample time Delta_t = "
            f"{float(dt[bad])!r} s, so k = {float(k[bad])!r}: the sample time contradicts "
            f"its lag. Give each channel the sample time its correlator accumulated it over, "
            f"which divides its lag a whole number of times."
        )
    if duration_s is None:
        inv_products = dt
    else:
        # The guard names the prefactor the variance multiplies, not only T - tau_k: a
        # positive but subnormal remainder still overflows dt / (T - tau_k).
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            remaining = duration_s - tau
            inv_products = dt / remaining
        usable = (np.isfinite(remaining) & (remaining > 0)
                  & np.isfinite(inv_products))
        if not (math.isfinite(duration_s) and duration_s > 0 and np.all(usable)):
            bad = int(np.argmin(usable))
            raise _Eq9Refused(
                'run_duration',
                f"duration_s = {duration_s!r} s leaves no products at lag tau = "
                f"{float(tau[bad])!r} s: the Biganzoli–Ferri variance's 1/(M - k) = "
                f"Delta_t / (T - tau) needs a finite run duration longer than every lag "
                f"(Theory Guide §3.2.9). Give the run "
                f"duration, or None for the T -> infinity form."
            )
    nbar = None if mean_count_rate_cps is None else mean_count_rate_cps * dt

    asymptotic = gamma_dt > _BIGANZOLI_ASYMPTOTE_GAMMA
    direct = ~asymptotic
    root_braces = np.empty(gamma_dt.shape)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        if np.any(direct):
            root_braces[direct] = np.sqrt(_biganzoli_direct_braces(
                k[direct], gamma_dt[direct], beta,
                None if nbar is None else nbar[direct]))
        if np.any(asymptotic):
            root_braces[asymptotic] = _biganzoli_asymptotic_root_braces(
                k[asymptotic], gamma_dt[asymptotic], beta,
                None if nbar is None else nbar[asymptotic])
        # The square roots are taken apart so neither product can underflow on the way.
        sd = beta * np.sqrt(inv_products) * root_braces

    if nbar is not None:
        # Two-sided, as in `_schatzel_sd`: a huge rate is harmless (the shot brackets
        # vanish), a tiny one sends 1/n_bar^2 to inf long before n_bar underflows. The
        # predicate names the shot terms themselves, which is what the message blames: an
        # SD left non-finite by anything else (a negative beta) is the guard below's.
        with np.errstate(over='ignore', divide='ignore'):
            inv_nbar2 = 1.0 / (nbar * nbar)
        if not (np.all(np.isfinite(nbar)) and np.min(nbar) > 0
                and np.all(np.isfinite(inv_nbar2))):
            raise _Eq9Refused(
                'count_rate',
                f"mean_count_rate_cps = {mean_count_rate_cps!r} gives mean counts per "
                f"sample time that the Biganzoli–Ferri variance's shot-noise terms cannot "
                f"use (Theory Guide §3.2.9): the smallest "
                f"n_bar over the channels is {float(np.min(nbar))!r}, and the terms in "
                f"1/n_bar and 1/n_bar^2 must stay finite on every channel. Use a "
                f"realistic photon count rate (a real file's is tens to hundreds of kHz)."
            )
    if not (np.all(np.isfinite(sd)) and np.min(sd) > 0):
        bad = int(np.argmin(np.isfinite(sd) & (sd > 0)))
        raise _Eq9Refused(
            'channel_sd',
            f"The Biganzoli–Ferri variance (Theory Guide §3.2.8) gives no "
            f"finite positive SD at lag tau = {float(tau[bad])!r} s "
            f"(Gamma_k = {float(gamma_dt[bad])!r}, k = {float(k[bad])!r}) for "
            f"gamma_bar = {gamma_bar!r} s^-1 and beta = {beta!r}. Check beta, the fitted "
            f"intercept (0 < beta <= 1); that gamma_bar * Delta_t is not so small that "
            f"1/Gamma_k overflows; that every tau / Delta_t is a lag index of at least 1 "
            f"and a whole number; and, with a count rate, that it is not so low that the "
            f"1/n_bar^2 term overflows."
        )
    return sd


def _whole_lag_index(k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The nearest whole lag index to k, at least 1, and where k already is that index.

    "Already is" means within `_BIGANZOLI_LAG_INDEX_RTOL` of it, relative -- the rounding a
    written delay carries. One computation for the two sites that ask the question:
    `_biganzoli_sd` snaps such a k onto the integer and refuses the rest, and
    `_channel_sample_times` keeps the forward spacing wherever it already gives such a k.
    k = 0 is not whole (its nearest index is 1), and a non-finite k never is.
    """
    k_int = np.maximum(np.round(k), 1.0)
    return k_int, np.abs(k - k_int) <= _BIGANZOLI_LAG_INDEX_RTOL * k_int


def _biganzoli_direct_braces(k: np.ndarray, gamma: np.ndarray, beta: float,
                             nbar: Optional[np.ndarray]) -> np.ndarray:
    """The braces of Eq. (9), evaluated as printed, for `_biganzoli_sd` below its switch.

    `nbar=None` drops the two shot-noise brackets. The closed forms are rearranged only
    where float would cancel; the docstring of `_biganzoli_sd` says which and why.
    """
    series = gamma < _BIGANZOLI_CHI0_SERIES_GAMMA
    g_closed = np.maximum(gamma, _BIGANZOLI_CHI0_SERIES_GAMMA)
    chi2 = np.where(
        series,
        np.polynomial.polynomial.polyval(gamma, _BIGANZOLI_CHI0_SERIES),
        (2.0 * g_closed + np.expm1(-2.0 * g_closed)) / (2.0 * g_closed * g_closed))
    chi = np.sqrt(chi2)
    s1 = np.sinh(gamma) / gamma
    s2 = s1 * s1
    s3 = s2 * s1
    s4 = s2 * s2
    s5 = s4 * s1
    s6 = s4 * s2
    e2 = np.exp(-2.0 * gamma * k)
    e4 = np.exp(-4.0 * gamma * k)
    coth_g_m1 = 2.0 / np.expm1(2.0 * gamma)           # coth(Gamma) - 1
    coth_2g_m1 = 2.0 / np.expm1(4.0 * gamma)          # coth(2 Gamma) - 1
    a = 1.0 + 2.0 * beta
    c = (2.0 * k + 4.0 * beta * k - 2.0 - 8.0 * beta
         + 4.0 * beta * chi2 - 16.0 * beta * chi)
    braces = (
        2.0 * s2 * chi2 * e4
        + 4.0 * beta * s2 * chi2 * e2
        + 8.0 * beta * s3 * chi * e4
        + s4 * (coth_2g_m1 + 4.0 * beta * e2 * coth_g_m1
                + e4 * (a * (1.0 + coth_2g_m1) + c))
        + 4.0 * beta * s6 * e4 * coth_g_m1
        - 8.0 * beta * s5 * e4 * ((k - 1.0) + coth_g_m1)
        + chi2 * chi2
    )
    if nbar is not None:
        braces = braces + (
            (2.0 / (beta * nbar)) * (chi2 + s2 * e2 * (e2 + 2.0 * beta * chi)
                                     + 2.0 * beta * s3 * e4 - 2.0 * beta * s4 * e4)
            + (1.0 / (beta * beta * nbar * nbar)) * (1.0 + beta * s2 * e2)
        )
    return braces


def _biganzoli_asymptotic_root_braces(k: np.ndarray, gamma: np.ndarray, beta: float,
                                      nbar: Optional[np.ndarray]) -> np.ndarray:
    """Square root of Eq. (9)'s braces in the large-Gamma form, for `_biganzoli_sd`.

    With u = 1/Gamma: S_n -> e^(n Gamma) u^n / 2^n, coth(Gamma) - 1 -> 2 e^(-2 Gamma),
    coth(2 Gamma) - 1 -> 2 e^(-4 Gamma), coth(2 Gamma) -> 1 inside a coth(2 Gamma) + c,
    and Gamma chi0^2 -> 1 - u/2. Every exponential is merged with the E2 or E4 it
    multiplies. The classical braces are formed times Gamma^2 and square-rooted before
    the 1/Gamma is put back; the shot-noise brackets, which do not fall with Gamma, are
    added in quadrature unscaled. `nbar=None` drops them.
    """
    u = 1.0 / gamma
    u2 = u * u
    q = 1.0 - 0.5 * u                                  # Gamma * chi0^2
    chi = np.sqrt(u * q)
    x24 = np.exp((2.0 - 4.0 * k) * gamma)              # S2 E4 without its u^2 / 4
    x22 = np.exp((2.0 - 2.0 * k) * gamma)              # S2 E2, S4 E2 (coth(Gamma) - 1)
    x34 = np.exp((3.0 - 4.0 * k) * gamma)              # S3 E4, S5 E4 (coth(Gamma) - 1)
    x44 = np.exp((4.0 - 4.0 * k) * gamma)              # S4 E4, S6 E4 (coth(Gamma) - 1)
    km1 = k - 1.0
    # (k - 1) S5 E4: zero on k = 1 exactly, where exp(Gamma) alone would overflow.
    x54 = np.where(km1 == 0.0, 0.0, km1 * np.exp((5.0 - 4.0 * k) * gamma))
    a = 1.0 + 2.0 * beta
    c = (2.0 * k + 4.0 * beta * k - 2.0 - 8.0 * beta
         + 4.0 * beta * u * q - 16.0 * beta * chi)
    classical_scaled = (
        0.5 * u * q * x24
        + beta * u * q * x22
        + beta * u * chi * x34
        + 0.125 * u2
        + 0.5 * beta * u2 * x22
        + 0.0625 * u2 * (a + c) * x44
        + 0.125 * beta * u2 * u2 * x44
        - 0.25 * beta * u2 * u * (x54 + 2.0 * x34)
        + q * q
    )
    root = np.sqrt(classical_scaled) * u
    if nbar is None:
        return root
    shot = (
        (2.0 / (beta * nbar)) * (u * q + 0.25 * u2 * (x24 + 2.0 * beta * chi * x22)
                                 + 0.25 * beta * u2 * u * x34
                                 - 0.125 * beta * u2 * u2 * x44)
        + (1.0 / (beta * beta * nbar * nbar)) * (1.0 + 0.25 * beta * u2 * x22)
    )
    return np.hypot(root, np.sqrt(shot))


#: How far from a half-integer, relative to it, a lag-to-spacing ratio still counts as that
#: half-integer in `_channel_sample_times`, so a tie rounds up on every channel. Sized just
#: above the precision real instrument delay axes are written to. Its own constant, not
#: `_BIGANZOLI_LAG_INDEX_RTOL`, which decides when Eq. (9) is evaluated AT an integer, a
#: different question. Wider than needed is harmless: a ratio that near a tie has no
#: preferred direction, and above k = 1 / (2 * this), where it covers every ratio, rounding
#: up moves Delta_t by at most 1 / k.
_SAMPLE_TIME_HALF_SNAP_RTOL = 1e-4


def _channel_sample_times(tau: np.ndarray) -> np.ndarray:
    """Per-channel sample time for an axis that does not carry one explicitly.

    On a multi-tau axis Delta_t_k is a property of the block and comes from
    `MultiTauAxis`; an axis that states none gets a stand-in read off its lags, which
    Eq. (9) (`_biganzoli_sd`) then evaluates at the lag index k = tau_k / Delta_t_k. The
    rule has two halves.

    WHERE THE LAGS ARE WHOLE MULTIPLES, THE FORWARD SPACING. Each channel's step to the one
    after it, the last channel borrowing the one before it, is kept wherever it already
    gives a whole lag index (`_whole_lag_index`). That is the reading under which Schaetzel's printed
    multi-tau layout (Sec. 3.2, p. 300; what `multi_tau_lag_axis` builds) comes back
    exactly on every channel: block j spans the lags L*Delta_t_j ... (2L-1)*Delta_t_j, so
    block j begins one fine step after block j-1 ends, at L*Delta_t_j = 2L*Delta_t_(j-1)
    -- no lag is shared -- and that channel's forward step is its own block's sample time.
    The backward spacing reads half of it there, so the forward spacing is the one used,
    which follows the paper's layout (the engine's
    `analysis.dls._common.channel_sample_times` is the rule's home).

    ELSEWHERE, THE NEAREST SAMPLE TIME WITH A WHOLE LAG INDEX. On a plain log or linear
    grid, or a real staircase whose written lags carry rounding or sit offset from their
    block's multiples, the forward spacing s_k gives a fractional k, on which Eq. (9) is
    not a variance. There Delta_t_k =
    tau_k / n_k, with n_k = tau_k / s_k rounded half up and at least 1: a lag shorter than
    its spacing takes Delta_t_k = tau_k. A ratio within `_SAMPLE_TIME_HALF_SNAP_RTOL` of a
    half-integer counts as that half-integer first, so a tie rounds up on every channel,
    exact or carrying float noise either side; above k = 5000 that relative window covers
    every ratio and the ratio simply rounds up. This is a stand-in with no source -- no
    source evaluates the variance off the integers or says what sample time to use when
    a file states none -- chosen so Eq. (9) stays on the premise it is written on, not as
    a more accurate Delta_t (`channel_sample_times`'s docstring in
    `analysis.dls._common` is the rule's home).

    A tau = 0 channel keeps its forward spacing, as does a channel whose ratio is not
    finite. Only an infinite lag gets there, and the data model refuses one: on a strictly
    increasing finite axis no step is zero (gradual underflow), and tau / step stays below
    2^53. A one-channel axis returns Delta_t = tau (k = 1).
    Used by the generator's per-channel noise models on non-staircase axes, and by the
    engine, so a planted SD and the weight built from it are one computation.
    """
    tau = np.asarray(tau, dtype=float)
    if tau.size < 2:
        return tau.copy()
    step = np.diff(tau)
    spacing = np.concatenate((step, [step[-1]]))
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        ratio = tau / spacing
        _nearest, whole = _whole_lag_index(ratio)
        half = np.floor(ratio) + 0.5
        tied = np.abs(ratio - half) <= _SAMPLE_TIME_HALF_SNAP_RTOL * half
        n = np.maximum(np.floor(np.where(tied, half, ratio) + 0.5), 1.0)
        rounded = tau / n
    replace = (tau > 0) & np.isfinite(ratio) & ~whole
    return np.where(replace, rounded, spacing)
