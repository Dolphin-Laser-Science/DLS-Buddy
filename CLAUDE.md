# CLAUDE.md — Light Scattering Analysis Platform ("DLS Buddy")

Orientation for working on this project: the subset needed to be productive without re-deriving
things or breaking an invariant. For a human/forker map of the code see `docs/4. Code-Map.md`;
for the science and the numbered equations see `docs/3. Theory-and-Equations-Guide.pdf`, and for
usage see `docs/1. Quickstart-Guide.pdf` and `docs/2. User-Manual.pdf`.

**How to read this file.** Every rule is an imperative with its scope. The architecture
invariants and the physics block are firm: follow them, and do not relitigate them. Text enters
this file only if it binds before work starts or shapes every task; reference material lives in
its own home (the Code-Map, the guides, a module's docstring) with a pointer here.

---

## What this is

A general-purpose Python platform for analyzing **static and dynamic light
scattering (SLS/DLS)** data from polymer solutions. Deliberately
**instrument-agnostic**. Built module by module, correctness-first, each module
validated numerically against synthetic ground truth and real datasets before
moving on.

## How to work on this code

- **Correctness first.** A number or a claim about the program is never asserted without its
  check: track units explicitly, and validate numerically against a known answer before claiming
  something works.
- **Ground physical claims in primary literature and cite them:** authors and year; never invent
  a citation, and say so when unsure. The user-facing citation index is
  `docs/5. Citation-Index.md`.
- **When corrected, acknowledge the specific error and re-derive from scratch;** never defend a
  wrong result for consistency.
- **Flag hard-to-reverse choices before acting on them**, with the reasoning.

## Working rhythm (followed every module so far)

1. Implement a focused unit of work.
2. **Validate** against synthetic ground truth and/or the real test data.
3. When user-facing behaviour changes, keep the in-program help current and describe the change
   for the guides (their sources are maintained outside this distribution; `docs/` ships the
   built PDFs).
4. Keep modules independently testable.

**Keep the in-program help current (not optional).** A change that adds, renames, moves or
alters a user-facing control updates its help in the same change: the section's `?` `HelpBadge`
(`gui/help.py`: `section_header` / `add_help_to_groupbox`) for how-to-use (concise, lists, no
citations) and/or the passive `setToolTip` for calculation nuance (brief, pointing at the
Theory-and-Equations-Guide). Tooltips honour the global Settings "Show tooltips on hover" gate;
`?` badges always work on click.

---
<!-- BEGIN GENERATED SECTIONS -->
## Architecture invariants — NEVER violate these

All nine are firm.

1. **Pure analysis functions.** No GUI dependencies, no file I/O, no plotting, no mutation of
   inputs. They take data + parameters and return result objects.
2. **Two-layer parsers.** Instrument-specific parsers translate native files into the common
   internal data model; all analysis and GUI code operate ONLY on that common model. Adding a new
   instrument format = one new parser file; analysis and GUI are never touched.
3. **No hidden, hard-coded, or unoverridable physics.** Pure analysis functions contain nothing
   instrument-, solvent- or polymer-specific; they operate only on the explicit physical
   parameters handed to them (refractive index, wavelength, temperature, viscosity, dn/dc, angle),
   and every such parameter is user-owned. The program may *offer* a physical value, as the
   solvent-property library supplies refractive index and viscosity for a
   chosen solvent, temperature and wavelength, but only as a **transparent, provenance-tagged,
   freely-overridable default that reaches the analysis solely through the user's explicit
   commit**; for a solvent's viscosity and refractive index, choosing a solvent the library
   carries is that commit, and naming one's own solvent is the override; what an
   instrument file records about its own run (its actual temperature, angle, concentration and
   the solvent index it states) loads with the file as that run's record, tagged as the file's
   and overridable, and the identity the file states (polymer, solvent, temperature and
   wavelength) decides which sample the run joins, while a material property a file states for
   the sample (a viscosity, dn/dc, a particle index) is an offer the user adopts; beyond
   what a file records about its own run and its sample's identity, the engine
   never receives a value the user has not confirmed, and no solvent constant
   is baked into an analysis function. **dn/dc follows the same mechanism:** no library exists
   yet, and when one does its value is keyed by polymer, solvent, wavelength and temperature,
   provenance-tagged, freely overridable, reaches the engine only through the user's commit, and
   travels to the export beside Mw with its source named. dn/dc MAY be left absent: the SLS engine then computes on a disclosed
   **arbitrary optical scale** (K = 1) with every scale-dependent output flagged unreliable.
   Absence is honest; an unsourced value never is. Any offered default is science-based, never
   tuned to a particular instrument or lab.
4. **Diagnostic flags come from general light-scattering criteria**, never system-specific
   thresholds; where a threshold is needed it is a function parameter with a sensible, documented
   default, not a magic number for one solvent. **What a reliability flag promises:** it answers "did this
   method's preconditions hold for this fit?", never "is this a good answer?".
   1. A flag is **False when a precondition of the method failed on this run, and its note names
      that precondition, never a proxy.** Preconditions include: the measurement contains what
      the method fits (for example a mode's decay completes inside the lag window, the `Γ·Δτ`
      criterion in `analysis/dls/_common.py`); required physical inputs are present (viscosity,
      calibration); and the reported value is one the method can meaningfully produce (finite,
      within the physics it describes), one precondition among several and not the definition.
      Independently failed preconditions are each stated; neither implies the other.
   2. A flag is **not a fit-quality score, and does not police the user's point selection.** A
      user who masks, windows or sub-selects owns that choice; the program discloses what it did
      and does not second-guess the intent. A flag turning green under such a selection is not a
      defect, and this clause is citable to decline a finding.
   **Flag-not-refuse:** a failed precondition flags the result, it does not withhold it; a computed
   value is always reported, carrying its flag, because the number is real output the user may
   need. NaN is reserved for the cases where no number exists: nothing was fitted, a required
   input is absent, the formula has no real, finite answer, or a physics function refuses its
   input (a radius from a diffusion coefficient that is not positive, where the coefficient is
   the value shown); the note says which. A number the formula does give is reported with its
   flag even when it is unphysical (a negative Mw from a non-positive intercept, a fitted radius
   below the size floor). Presentation (tier, glyph, colour) is the GUI style's business; this invariant
   governs meaning and where a threshold may come from.
5. **Controller sits between the GUI and the engine.** No analysis logic in the GUI. The
   controller is pure Python (no Qt imports) so the GUI framework can be swapped by rewriting only
   the widget shell.
6. **The data model supports associating DLS and SLS datasets by polymer, solvent and temperature**
   (concentration and angle are within-sample axes), across samples where their wavelengths differ, so
   DLS and SLS from different instruments pair to give ρ = Rg/Rh.
7. **Apparent vs thermodynamic** results are always distinguished and never conflated
   (single-angle or single-concentration = apparent; fully extrapolated = thermodynamic). Likewise
   DLS **cumulant** results and **distribution-weighted** (CONTIN/NNLS) results are never
   conflated: each is named by its method on screen and in exports, and the average each method
   reports is defined in the Theory-and-Equations Guide. The cumulant size is ISO 22412's
   intensity-weighted *harmonic* mean, so the product never labels it a "z-average" (the guide
   quotes ISO's name once).
8. **Uncertainty is part of the analysis: one standard error, its basis named, omitted only
   where none is honest.** A ± is one standard error with its count: the estimated standard
   deviation of the value over repeats of the measurement, under the basis named with it, and
   not a confidence interval (JCGM 100:2008 § 7.2.2). It claims no level; only a band that
   states a level has one. The basis is **measured**, from repeat measurements in the data
   being fitted, which the program treats as independent measurements of the same point, or
   **assumed**: the scatter of independent points about the fit, or the noise model the
   method's source states. A fit whose data carry repeats uses them by default. A ± is shown
   wherever an honest one exists: it is never withheld for the few points or repeats behind it,
   for its own small-sample behaviour, or for a bias in its value, which is a flag on the
   value. It is withheld only where its basis is false for every measurement of that kind (one
   correlogram's correlated lag channels, Schätzel 1990; an average fitted beside its own
   sources), where no number exists (a single unreplicated value; an ill-posed NNLS or CONTIN
   inversion), or for a value resting on a bound the program imposes, and the result says
   which. A ± is **statistical only**: it excludes every systematic, calibration, dn/dc, the
   solvent index and the wavelength among them. A ± must be right under its own basis, judged
   by the root mean square of the reported ± over the sampling SD; a band at a stated level is
   judged by its coverage, and a ± never is. Every SE that propagates through a **nonlinear**
   transform (reciprocals, ratios, roots, exponentials) is **Monte-Carlo-validated** by that
   ratio, on cells and a pass rule fixed before the first draw, before it ships; a linear
   pass-through of a validated covariance inherits the validation (say so; do not re-run it).
   Use the shared `analysis/uncertainty.py` toolkit (the HC3 heteroscedasticity-consistent
   covariance, the default estimator for a fit of single runs; delta-method propagation) and
   `core/formatting.py`'s `format_pm`.
   **Clause A:** the platform's **default** reporting must never read narrow under its own
   basis; another estimator may be offered only as an explicit, labelled, opt-in choice, and
   only if the estimator opted into is recorded on the result and named in exports.
   **When adding or modifying ANY analysis, state how it treats uncertainty and document the
   formula with the analysis itself;** the Theory-and-Equations-Guide (numbered LaTeX) is where the shipped formulas are documented, and its sources are maintained outside this distribution, so a contributor proposes the equation text alongside the change.
9. **No owner-machine specifics in the shipped product or user-facing docs.** The program (code,
   config, defaults) never hard-codes or assumes a particular computer setup (paths, usernames,
   drive layout, sync mechanism); anything machine-specific stays user-supplied or generalized. Nothing about the
   maintainer personally or their setup appears in user-facing documentation, the author's name and
   professional contact the sole exception. Generalize any such detail on sight.

## Physics that must be enforced in code

All firm.

- Scattering vector `q = (4π n / λ) sin(θ/2)`; n and λ always explicit.
- Stokes–Einstein `Rh = kT / (6π η D)`; T and η always required, never assumed.
- The refractive-index correction `(n_solvent / n_standard)^x` is **mandatory** on excess Rayleigh
  ratios whenever the solvent differs from the calibration standard. The exponent depends on the
  detection optics (1 ≤ x ≤ 2, Chu 1991 Eq. 8.4.19; x = 1 for slit detection). The program ships
  x = 2 (Coumou 1960); when x becomes settable it is user-owned under invariant 3 and recorded on
  the result.
- Toluene Rayleigh ratio is **always computed in `physics/constants.py` from measured
  literature values**, with an explicit **geometry** (VU / VV / VH); never a vendor- or
  instrument-stored Rayleigh value. Key facts: two measured anchors, `R_VV(532 nm, 25 °C) =
  2.34e-5 cm⁻¹` (Takahashi et al. 2019) and `R_VV(632.8 nm, 25 °C) = 1.0195e-5 cm⁻¹` (Pike et
  al. 1975, at the He–Ne line they print as 633 nm: 13.59e-6 in VU at 22 °C, the cm⁻¹ Kaye &
  Havlik's, carried to VV at 25 °C); between them a power law through both, beyond them the
  exponent 4.56 of Moreels et al. 1987's 514.5 and 647.1 nm values (they print none), extrapolated with a note that
  states its size; `R_VU = R_VV·(1 + ρv)`, `R_VH = R_VV·ρv`, with ρv(T) from Sivokhin &
  Kazantsev 2021 (0.346 at 25 °C); the temperature coefficient is **positive** (+0.421 %/°C,
  Sivokhin & Kazantsev Eq. 9).
- Cumulant PDI > 0.3 → flag as unreliable.
- **Mw and absolute A₂ require calibration.** An uncalibrated run flags those two as unreliable,
  but **Rg survives** (slope over intercept, the unknown scale cancels) and so does the
  **calibration-free 2·A₂·Mw product**; never flag Rg or the product for a missing calibration.

## Domain gotchas that drive code decisions

- **dn/dc is the central vulnerability** of low-contrast systems: a small value means
  weak scattering, and the error enters Mw squared, exactly as the solvent refractive index does.
  Its data is what differs: it belongs to the polymer and solvent pair at a wavelength and
  temperature, tabulated values for one pair scatter by several percent between sources, and a
  co-solvent system's measured value can differ from any table. So a value always carries its
  source, wavelength and temperature; it is never unsourced. A sample is measured at one
  wavelength, so its one dn/dc holds for every series in it.
- **Vendor calibration constants are display-only.** They go stale after a re-alignment and often
  carry outdated Rayleigh ratios. The program computes its own k_c from one calibrant point
  (intensity, angle, standard + geometry).
- Some systems have **Mw biased by preferential co-solvent adsorption**, so a trustworthy Mw may be characterized in a different solvent and **entered by hand**. `SampleResult` tracks Mw provenance in three
  tiers, 'computed' | 'picked' | 'user' (the rule's home is its docstring in `core/workspace.py`);
  a user Mw is never overwritten by a re-analysis, and scaling plots should prefer it.
- Dust in high-viscosity media sits still and causes persistent intensity offsets, not
  transient spikes; relevant if cleanliness diagnostics are ever added.

---
<!-- END GENERATED SECTIONS -->

## Package layout

Top-level packages with **top-level package imports** (`from core.data_models import …`,
`from analysis.dls import …`). The per-directory and per-file map is **`docs/4. Code-Map.md`**.

```
<repo root>/
├── CLAUDE.md                 # this file — agent/contributor orientation + invariants
├── README.md                 # front door (features, how to run, docs index, license)
├── PATCH_NOTES.md            # per-release changes + known issues
├── LICENSE                   # GPLv3
├── requirements.txt          # pinned deps (Python 3.13 venv)
├── Launch DLS Buddy (Windows).bat      # double-click launchers: create the venv on first
├── Launch DLS Buddy (MacOS).command    #   run, install requirements.txt, start the app
├── docs/                     # user-facing docs: 1. Quickstart-Guide.pdf, 2. User-Manual.pdf,
│                             #   3. Theory-and-Equations-Guide.pdf, 4. Code-Map.md,
│                             #   5. Citation-Index.md (generated citation index),
│                             #   6. Acknowledgements.md, 7. AI-Use-Statement.txt
├── test-data/                # datasets used by validation
│
└── (product code)            # top-level packages: core/ parsers/ physics/ analysis/
                              #   exporting/ plotting/ app/ gui/. Per-package purpose
                              #   and per-file detail: docs/4. Code-Map.md.
```

**Gotcha:** never name a package `io/`; a top-level `io` shadows the standard library. The export
package is `exporting/`.

## Environment / dependencies

- Python 3.10+ source (`from __future__ import annotations`), but the pinned dependencies need
  3.11 or later; the tested interpreter is **Python 3.13**, and 3.14 is untested.
- Runtime dependencies are pinned in `requirements.txt`: `numpy`, `scipy`, `statsmodels` (the ADF
  test in utilities), `matplotlib`, `PySide6`, and `openpyxl`, a hard import-time dependency (the
  Panta `.xlsx` loader).
- Recreate the venv as `README.md` says (it also names the double-click launchers, which
  bootstrap it on first run); point your interpreter at `.venv\Scripts\python.exe` (Windows) or
  `.venv/bin/python` (macOS). (`.venv/` is gitignored.)

## How to run / validate

- The GUI runs as `README.md` says.
- The program is developed against a pytest regression suite, kept outside this distribution;
  nothing in it is needed to run the app. Everything is checked against **ground truth**: the
  program's own forward model (a closed round trip) and the committed real datasets, whose
  known-good numbers are the **Validation anchors** under Current state; physics constants are
  asserted analytically. The GUI is validated headless (real widgets under Qt's offscreen
  platform) plus real-platform screenshot review.
- Plotting is validated by rendering to PNG and inspecting, never by a blocking `show()`.

---

## Current state

Everything below the GUI is complete and validated, and all six GUI tabs (Data, DLS, SLS,
Cross-Sample, Utilities, Settings) are built and validated headless; remaining GUI work is breadth
and polish, not new tabs. The feature roster lives in `docs/4. Code-Map.md`.

**Validation anchors** (known-good numbers to regress against): headless end-to-end reproduces
**Mw = 1.01e6 / Rg = 40.5 nm** on the real PS(900k)/toluene Zimm set; sessions round-trip to 1e-9;
a manually entered Mw survives re-analysis; DPLS is validated against
synthetic VV/VH ground truth and published tables, since there is no real depolarized data in the
corpus.

**Locked decisions that bind every change:**

- **PySide6** (Qt), behind a Qt-free controller (invariant 5); widgets only call controller methods.
- **Shell: sidebar navigator + module tabs.** A left sidebar lists measurements auto-grouped into
  samples; six tabs (Data, DLS, SLS, Cross-Sample, Utilities, Settings). Tabs have scopes and the
  sidebar adapts: on the sample-scoped tabs (Data, DLS, SLS, Utilities) it is the navigator; on
  Cross-Sample (aggregate) it sets the focused sample, and the samples included in the views are
  selected in the tab's own list; on Settings (global) it is disabled.
- **The Data tab owns parameter editing and its commit; the analysis modules read committed
  params.** One exception: the SLS tab's Calibration panel commits the calibration, and any
  pending edits with it, through its own **Update**. An explicit **Update** button with
  changed-since-commit highlighting, a pending-update indicator and **Discard** of the edits not
  yet applied.
- **Workspace grouping by identity:** a load groups only by what its files state. The files one
  press loads stay together, grouped by the identity (polymer, solvent, nominal temperature,
  wavelength) they state; a later load joins the sample whose identity matches, silently, only
  when its file states all four, and makes one otherwise; concentration and angle are
  within-sample axes. An edit that gives one sample another's full identity merges the two at
  **Update**, after asking; otherwise merging samples and moving runs between them are the user's
  gestures (the sidebar's **Merge into…**, **Move to new sample** and **Move to existing sample**).
- **Calibration is a visible panel in the SLS section.**
- **Loading is instrument-agnostic:** the load buttons carry no vendor name. `parsers/autodetect.py`
  tries each strict instrument parser it is handed (the roster is `parsers/roster.py`'s
  `DLS_PARSERS` / `SLS_PARSERS`, and `TRACE_PARSERS` for the Utilities tab's intensity traces)
  and takes the first that recognises the file; the GUI's loaders then fall back to the generic plain-text parsers, which stay out of auto-detect because they match
  anything (the generic DLS path prompts for the delay unit and data form; generic SLS loads
  directly), and only then report an unrecognised format.
- **Settings seed, never override.** A Settings default that affects a number seeds that module's
  per-run control, still overridable and recorded per result, never a hidden global multiplier;
  appearance settings may be purely global.
- **One worker thread** (`gui/worker.py`): every heavy `run_*` runs on it, one job in flight
  app-wide, no Cancel; each Run's staleness epoch drops a superseded result, and a press while the worker is
  busy is queued or refused, per Run; workspace mutations
  refused while a fit runs; fast ops (cumulant and exponential fits, the k_c preview, commits) stay
  synchronous. The rationale and the deliberate non-features are that module's docstring.
- **Flags are GUI-owned overlays**, never baked into matplotlib figures or export data; saved plot
  images must be clean, with three exceptions that state what a drawn thing is (a value dashed in
  the figure that prints it, a failed fit's legend note, the dropped-point and ceiling markers;
  `gui/dls/__init__.py`, and for the dashed value `plotting/plots.py`). In exports, an
  uncalibrated result writes "uncalibrated, arbitrary scale" into the **Comments** cell of the affected columns only, with no change to the row count,
  so the Origin import stays intact; "calibrated" is the silent default.
- **Sessions: self-contained JSON** (the data embedded, source paths stored for optional
  reload-from-source), never pickle. A schema change refuses an older session with a message
  rather than migrating it (only the current session version loads); a save never overwrites or
  deletes a file the program did not create; a load never silently misreads a file.

## Planned (recorded, not yet built)

- Reload-from-source; a visual peak picker in the DLS distribution view (the backend
  peak-averaging exists and is report-only; the click-to-pick UI is not built); packaging.
  (Session files are **versioned**: a schema the program no longer reads is refused with a clear
  message rather than migrated — re-analysis from source data is the recovery route.)
- Real-data validation of the depolarized (VH, analyzer) path, which awaits depolarized
  measurements.
