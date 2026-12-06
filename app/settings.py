"""
app/settings.py
===============

Global user preferences (the Settings module's data), as a framework-agnostic
dataclass owned by the controller.

The platform's rule (a locked decision, CLAUDE.md "Current state") is **seed, never
override**: a setting is the *initial* value a module's per-run control starts at,
and the per-run value the user actually chooses is what is applied and recorded in
the result. A setting never silently multiplies or replaces a computed number. So
every analysis-affecting field here is consumed as a default the GUI control is
seeded with (or that a controller method falls back to when the caller passes None)
— not as a hidden global. Appearance fields (theme) are the one exception: they are
purely global presentation.

Because the values live here, decoupled from where they are edited, moving a setting
between modules later is a localized GUI change (relocate the widget, bind it to the
same field) — no data migration.

Persistence: a JSON file at the repo root (resolved from this file's location, not
the CWD), gitignored. NOTE: if the program is ever packaged and installed to a
read-only location, switch `default_path()` to a per-user config directory.
"""

from __future__ import annotations

import json
import math
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, get_type_hints

SETTINGS_FILENAME = 'settings.json'

# Fields whose TYPE is not their whole contract: the value must also lie in a range, or
# its consumer refuses it. A value failing EITHER check reverts to the default WITH a
# report, so a hand-edited settings.json cannot leave the program in a state where every
# fit raises with nothing pointing back at Settings.
# `(lo, hi, lo_open, hi_open)` -- the bounds, and whether each is exclusive.
# Deliberately NOT a sweep of every numeric field: a range belongs here when its consumer
# REFUSES out-of-range input, never when it merely produces a poor result, since reverting
# that would override a deliberate choice. `fit_cumulants` refuses outside (0, 1).
_FIELD_RANGES: Dict[str, Tuple[float, float, bool, bool]] = {
    'cumulant_fit_cutoff': (0.0, 1.0, True, True),
    # (0, 1]: `fit_contin` refuses a robustness parameter outside it, and a hand-edited
    # settings.json reaches the replicate fit through the seed home, and the Mode Map
    # through its field's exact seed, far from the setting -- the same criterion that
    # put the cutoff above here.
    'contin_gcv_gamma': (0.0, 1.0, True, False),
    # [1, 4]: `fit_cumulants` refuses any other order, and the replicate average runs the
    # Settings order with no per-run box in between to clamp it.
    'cumulant_order': (1, 4, False, False),
    # (0, inf): `fit_contin` refuses a non-positive α end, and the seed reaches the Mode
    # Map's fields and the CONTIN replicate average with nothing between to catch it. The
    # upper bound is open and unreachable (the float coercion above already refuses a
    # non-finite value); the ORDER of the two ends is the fields' check, not this table's.
    'lcurve_alpha_min': (0.0, math.inf, True, True),
    'lcurve_alpha_max': (0.0, math.inf, True, True),
}


@dataclass
class SettingsState:
    """Seed defaults + appearance. Add fields here as more settings are wired."""

    # --- DLS analysis defaults ---
    cumulant_method: str = 'nonlinear'      # 'nonlinear' (Frisken 2001) or 'linear' (Koppel 1972)
    cumulant_order: int = 2                 # cumulant expansion order (1-4)
    skip_initial_channels: int = 0          # leading lag channels to drop (afterpulsing); 0 = keep all
    cumulant_fit_cutoff: float = 0.1        # amplitude at which the linear cumulant's
    #                                         retained RANGE stops, as a fraction of the
    #                                         correlogram peak. Settings-seeded, no per-run
    #                                         widget -- same category as cumulant_method /
    #                                         skip_initial_channels. ISO 22412 Annex A.1.2
    #                                         prescribes 0.01; 0.1 is a benchmarked
    #                                         deviation after Mailer, Clegg & Pusey (2015)
    #                                         Sec. 3. The engine refuses anything outside
    #                                         (0, 1); see fit_cumulants.
    cumulant_weighting: str = 'sourced'     # the cumulant residual-weighting POLICY:
    #                                         'sourced' (each arm's own sourced default)
    #                                         or 'uniform' (unweighted, a labelled opt-in).
    #                                         A policy token, never the engine's request
    #                                         token: the controller maps it
    #                                         (`_cumulant_weighting_request`) and refuses
    #                                         any other value. Settings-seeded, no per-run
    #                                         widget, like the three fields above.
    distribution_weighting: str = 'sourced' # the CONTIN/NNLS/lognormal residual-weighting
    #                                         POLICY: 'sourced' (the arms' own sourced
    #                                         default) or 'g1-squared' (the older
    #                                         constant-variance form, a labelled opt-in
    #                                         kept to reproduce a result reported under
    #                                         it). A policy token, never an engine request
    #                                         token: `distribution_weighting_request` maps
    #                                         it and refuses any other value. Seeded here,
    #                                         overridable per run on the DLS tab.
    rh_grid_min_nm: float = 1.0             # CONTIN/NNLS Rh grid lower bound
    rh_grid_max_nm: float = 1000.0          # CONTIN/NNLS Rh grid upper bound
    rh_grid_points: int = 100               # CONTIN/NNLS Rh grid resolution
    lcurve_alpha_min: float = 1.0e-4        # CONTIN alpha sweep floor; derivation on fit_contin
    lcurve_alpha_max: float = 1.0e2         # CONTIN L-curve alpha sweep upper bound
    contin_alpha_method: str = 'gcv'        # CONTIN alpha selection: 'gcv' (the GCV family,
    #                                         default -- robust GCV at contin_gcv_gamma
    #                                         below), 'lcurve' (Hansen max-curvature
    #                                         corner), or 'ftest' (Provencher F-test)
    contin_ftest_prob_reject: float = 0.5   # F-test probability-to-reject level (CONTIN's
    #                                         default PLEVEL 0.5); higher -> smoother
    contin_gcv_gamma: float = 0.1           # robustness parameter of Lukas's robust GCV
    #                                         (RGCV), on (0, 1]: 0.1 (the default, the
    #                                         value its sources print) is robust GCV, the
    #                                         default selector; 1 = classical GCV. The
    #                                         ruling and its sources are in fit_contin's
    #                                         docstring. Seeds the Distribution sub-tab's
    #                                         per-run control.
    dls_rate_line: str = 'origin'           # the line of decay rates against q^2 D is
    #                                         read from: 'origin' or 'free' (a free
    #                                         intercept), core.data_models.RATE_LINES.
    #                                         Seeds the switches the user has not set
    #                                         (Gamma vs q^2, Mode Map, DDLS), each fit
    #                                         of an unset Mode Map included; the
    #                                         Cross-Sample builders' lines fit through
    #                                         the origin. Other tokens are refused.

    # --- file loading ---
    brookhaven_dat_baseline: str = 'calculated'   # which baseline normalizes a Brookhaven
    #                                               raw ASCII .dat correlogram: 'calculated'
    #                                               (total_A*total_B/n_samples, a whole-run
    #                                               statistic) or 'measured' (the mean of the
    #                                               file's baseline channels). Consulted ONLY
    #                                               when the file's own header does not name
    #                                               one; an explicit in-file choice wins.

    # --- SLS defaults ---
    standard_geometry: str = 'VU'           # toluene Rayleigh geometry: VU / VV / VH
    guinier_qrg_max: float = 1.0            # the q*Rg validity limit every qRg verdict reads;
    #                                         equals analysis.sls.QRG_MAX_VALID_DEFAULT, the
    #                                         default the verdicts themselves take
    shape_fit_noise_choice: str = 'combined'  # what an ellipsoid or core-shell fit of a set
    #                                         with replicates reports: 'combined' (both
    #                                         noise models, the default), 'replicates' or
    #                                         'equal_relative' (one alone); one of
    #                                         analysis.sls.SHAPE_NOISE_CHOICES. Seeds the
    #                                         SLS tab's per-fit Noise model box.

    # --- solvent library ---
    default_solvent: str = 'water'          # preselects the Solvent Explorer combo
    #                                         (seed, not a physics override)

    # --- uncertainty (applies to every regression SE: SLS + DLS Gamma-q^2/kD) ---
    se_estimator: str = 'hc3'               # 'hc3' (robust, default; reads wide on few
    #                                         points) or 'ols' (classical s^2(X'X)^-1,
    #                                         opt-in for comparability; reads narrow where
    #                                         the noisier points sit at the ends). See the
    #                                         Theory-and-Equations-Guide, "The Estimator: HC3 Heteroscedasticity-Consistent Standard Errors".

    # NOTE: the synthetic-generator (β/noise/points) and intensity-trace (outlier k,
    # baseline, block-variance, ADF) defaults used to live here. They were moved into
    # their own tabs as plain session-only fields (Synthetic generator / Traces),
    # seeded each launch from in-module code constants, and the controller's trace
    # methods fall back to the constants in app/controller_traces.py. They are intentionally
    # no longer persisted settings.

    # --- result display (GUI-global; applies directly, not a seed) ---
    no_uncertainty_sig_figs: int = 3        # significant figures for a result that has
    #                                         NO honest ± (single correlogram, NNLS/CONTIN,
    #                                         single-angle Mw). NEVER governs a value that
    #                                         HAS a ± — that place is σ-driven.

    # --- appearance (GUI-global; may apply directly, not seed) ---
    theme: str = 'system'                   # 'system' / 'light' / 'dark'
    ui_density: str = 'comfortable'         # app-wide font size: 'compact' / 'comfortable'
    #                                         / 'large' (accessibility + screen real-estate)
    show_tooltips: bool = True              # passive hover tooltips on/off
    plot_palette: str = 'okabe_ito'         # 'okabe_ito' / 'tab10' / 'grayscale'
    plot_match_theme: bool = False          # theme the ON-SCREEN plot to the dark app
    #                                         theme (opt-in). Export ALWAYS stays white
    #                                         regardless, so saved images are clean and
    #                                         print the same (locked).
    # Plot-axis display units: {quantity: unit}. Empty = the human-scale defaults
    # from plotting.plots. Applied globally to the plots.
    plot_units: Dict[str, str] = field(default_factory=dict)

    # --- session (interface) ---
    confirm_run_replaces_pick: bool = False  # ask before an explicit Run replaces an
    #                                          explicitly picked value (off: the run's
    #                                          summary/status still disclose it -- the
    #                                          disclosure is not a setting and never
    #                                          turns off). Pure interaction behaviour,
    #                                          global like show_tooltips; no number is
    #                                          touched, so it is not per-run seeded.
    reopen_last_session: bool = False       # auto-save the workspace on exit and reopen
    #                                         it on the next launch (off by default)
    last_session_path: str = ''             # app-managed autosave file (set by the GUI;
    #                                         resolved beside settings.json, never CWD)
    last_export_dir: str = ''               # app-managed: folder of the last successful
    #                                         CSV/plot save (seeds the save dialogs)
    last_open_dir: str = ''                 # app-managed: folder of the last successful
    #                                         data-file open (seeds the open dialogs)

    # ---- serialization ----
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def _defaults(cls) -> Dict[str, Any]:
        """Each field's default value (resolving default_factory), without building a full
        instance -- used to name the value a reverted field falls back to."""
        out: Dict[str, Any] = {}
        for f in fields(cls):
            if f.default is not MISSING:
                out[f.name] = f.default
            elif f.default_factory is not MISSING:   # type: ignore[misc]
                out[f.name] = f.default_factory()     # type: ignore[misc]
        return out

    @classmethod
    def _coerce_field(cls, name: str, value: Any, hint: Any,
                      default: Any) -> Tuple[Any, bool, Optional[str]]:
        """Validate/coerce one loaded field against its declared type.

        Returns ``(coerced_value, ok, problem)``. ``ok`` True means use ``coerced_value``
        (possibly coerced from a recoverable form -- "2"->2, 2.0->2, 2->2.0); ``ok`` False
        means the value is unrecoverable, so the caller reverts to the default and surfaces
        ``problem`` (a human-readable one-liner) to the user. bool is handled before int
        because ``bool`` is a subclass of ``int`` (a stray ``true`` must not pass as 1)."""
        def bad(expected: str) -> Tuple[Any, bool, str]:
            return None, False, (f"{name}: expected {expected}, got {value!r} — "
                                 f"using default ({default!r})")

        if hint is bool:
            if isinstance(value, bool):
                return value, True, None
            if isinstance(value, int) and value in (0, 1):   # recoverable 0/1
                return bool(value), True, None
            return bad("true or false")

        if hint is int:
            if isinstance(value, bool):
                return bad("a whole number")
            if isinstance(value, int):
                return value, True, None
            if isinstance(value, float) and math.isfinite(value) and value.is_integer():
                return int(value), True, None                # recoverable 2.0 -> 2
            if isinstance(value, str):
                try:
                    f = float(value)
                except ValueError:
                    return bad("a whole number")
                if math.isfinite(f) and f.is_integer():
                    return int(f), True, None                # recoverable "2" / "2.0"
            return bad("a whole number")

        if hint is float:
            if isinstance(value, bool):
                return bad("a number")
            if isinstance(value, (int, float)):
                f = float(value)                             # recoverable int -> float
            elif isinstance(value, str):
                try:
                    f = float(value)                         # recoverable "1.3" -> 1.3
                except ValueError:
                    return bad("a number")
            else:
                return bad("a number")
            if not math.isfinite(f):
                return bad("a finite number")
            return f, True, None

        if hint is str:
            # Every string setting (free-form paths/solvent names AND the method/appearance
            # enums) is accepted on a type check alone -- deliberately NOT validated against a
            # hard-coded allow-list. An unknown-but-string value (a typo, or a choice from a
            # newer build) passes to its consumer, which is already safe: the analysis SE
            # falls back to HC3, an unknown Rayleigh geometry raises loudly at calibration,
            # and the method selectors fall back to their defaults. This keeps forward
            # compatibility and avoids a drift-prone hand list.
            if isinstance(value, str):
                return value, True, None
            return bad("text")

        if isinstance(default, dict):                        # plot_units (Dict[str, str])
            if isinstance(value, dict):
                return value, True, None
            return bad("an object")

        return value, True, None                             # unknown future type: accept

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'SettingsState':
        """Tolerant: unknown keys are ignored, missing keys take the default, so a
        settings.json written by an older or newer build still loads. Invalid-typed values
        are coerced when recoverable and otherwise reverted to the default (see
        :meth:`from_dict_with_report` for the reversion report)."""
        return cls.from_dict_with_report(d)[0]

    @classmethod
    def from_dict_with_report(cls, d: Any) -> Tuple['SettingsState', List[str]]:
        """Like :meth:`from_dict`, but also returns a list of human-readable problems for
        every field that was reverted to its default because its value could not be honored.
        A non-dict top level (``42`` / ``"x"`` / ``[1]``) yields all-defaults plus one
        problem -- a corrupt file must never block startup, but the user is told."""
        if not isinstance(d, dict):
            return cls(), [f"settings file is not a settings object (got "
                           f"{type(d).__name__}); using all defaults"]
        known = {f.name for f in fields(cls)}
        hints = get_type_hints(cls)
        defaults = cls._defaults()
        accepted: Dict[str, Any] = {}
        problems: List[str] = []
        for k, v in d.items():
            if k not in known:
                continue                                     # unknown key ignored (tolerant)
            coerced, ok, problem = cls._coerce_field(k, v, hints.get(k), defaults.get(k))
            if ok and k in _FIELD_RANGES:
                # The range half of the contract, checked AFTER coercion so "0.02" and
                # 0.02 are judged alike. Reverting is the safe landing: the alternative
                # is a value the consumer refuses, surfacing later as an unexplained
                # failure far from the setting that caused it.
                lo, hi, lo_open, hi_open = _FIELD_RANGES[k]
                below = coerced <= lo if lo_open else coerced < lo
                above = coerced >= hi if hi_open else coerced > hi
                if below or above:
                    ok = False
                    upper = ('' if math.isinf(hi) else
                             f" and {'below' if hi_open else 'at or below'} {hi:g}")
                    problem = (
                        f"{k}: expected a number "
                        f"{'above' if lo_open else 'at or above'} {lo:g}{upper}, "
                        f"got {v!r} — using default ({defaults.get(k)!r})")
            if ok:
                accepted[k] = coerced
            elif problem:
                problems.append(problem)                     # field reverts to its default
        return cls(**accepted), problems

    # ---- persistence ----
    @staticmethod
    def default_path() -> Path:
        # app/settings.py -> repo root is two levels up.
        return Path(__file__).resolve().parent.parent / SETTINGS_FILENAME

    @classmethod
    def load(cls, path: Optional[str] = None) -> 'SettingsState':
        """Load settings from JSON, or return defaults if the file is absent or
        unreadable (a corrupt file must never block startup). Thin wrapper over
        :meth:`load_with_report` for callers that don't surface the reversion report."""
        return cls.load_with_report(path)[0]

    @classmethod
    def load_with_report(cls, path: Optional[str] = None) -> Tuple['SettingsState', List[str]]:
        """Load settings and also return a list of human-readable problems (see
        :meth:`from_dict_with_report`) so the GUI can tell the user which saved settings were
        invalid and reverted to defaults. An ABSENT file is normal -> (defaults, no problems);
        a present-but-unreadable/corrupt file -> (defaults, one problem). A corrupt file must
        never block startup."""
        p = Path(path) if path else cls.default_path()
        if not p.exists():
            return cls(), []                       # absent is the ordinary first-run case
        try:
            with open(p, encoding='utf-8') as fh:
                raw = json.load(fh)
        except (OSError, ValueError) as exc:
            return cls(), [f"settings file at {p} could not be read "
                           f"({exc.__class__.__name__}); using all defaults"]
        return cls.from_dict_with_report(raw)

    def save(self, path: Optional[str] = None) -> str:
        p = Path(path) if path else self.default_path()
        with open(p, 'w', encoding='utf-8') as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return str(p)
