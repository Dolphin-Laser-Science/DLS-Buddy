"""
app/controller_generator.py
===========================

The controller's side of the synthetic dataset generator: building each artifact from
its ground-truth spec, saving it as loadable instrument files, and injecting it into
the workspace as analysable data.

`_SyntheticGenerator` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from core.naming import measurement_display_name
from core.sample import Tag, sample_condition
from core.data_models import KELVIN_AT_ZERO_CELSIUS, MG_PER_ML_TO_G_PER_ML, usable_rate
from analysis import synthetic_dataset as synth
from app.synthetic import library_draw_values
from exporting import instrument_files


#: The origin of every value the Synthetic Generator writes (`core.sample.ORIGINS`): its
#: planted truth, stated by the set itself.
_GENERATOR = 'generator'


def _in_axis_terms(build, kw):
    """Run a multi-angle synthetic build, translating ONE refusal into the lag-axis terms.

    `synthetic_dataset._tuple_multi_angle`'s pattern, one layer up: when the caller passed
    no `run_duration_s` on a multi-tau axis (the Utilities generator offers no run duration,
    so the set runs for the builder's default), a lag axis that outlasts the run is refused
    in the multi-tau settings the caller CAN change. The predicate stays in
    `build_multi_angle_dls`; only the vocabulary moves.
    """
    try:
        return build()
    except ValueError as exc:
        if ('run_duration_s' in kw or kw.get('grid') != 'multitau'
                or 'does not outlast' not in str(exc)):
            raise
        run_s = inspect.signature(synth.build_multi_angle_dls).parameters[
            'run_duration_s'].default
        raise ValueError(
            f"The delay axis runs past the synthetic set's {run_s:g} s run, and no delay can "
            f"outlast the run that measured it. Shorten the axis: fewer Blocks (octaves), "
            f"a smaller Δt₀, or fewer Channels/octave.") from exc


class _SyntheticGenerator:
    """`Controller`'s synthetic dataset generator: a mixin with no `__init__` and no state
    of its own."""

    def export_synthetic(self, result, file_path: str, delay_unit: str = 's') -> str:
        """Write a generated correlogram as a generic-parser CSV (no headers,
        two columns)."""
        return instrument_files.export_synthetic_correlogram_csv(
            result, file_path, delay_unit=delay_unit)

    # ----------------------------------------------------------------------
    # Utilities: unified synthetic dataset generator
    # ----------------------------------------------------------------------
    # The generator's entry points: build one artifact into a plain data object, save
    # it as a loadable instrument file, or inject it into the workspace as a sample.
    # The physics lives in analysis.synthetic_dataset and the file formats in
    # exporting.instrument_files. Which builder each artifact kind calls, with which
    # inputs, and the single-sample injection's order are app/synthetic.py's.

    @staticmethod
    def _pops(population_specs: List[Dict[str, float]]):
        return [synth.SyntheticPopulation(
                    rh_nm=float(p['rh_nm']), weight=float(p['weight']),
                    spread_cv=float(p.get('spread_cv', 0.0)))
                for p in population_specs]

    def synth_correlogram(self, population_specs: List[Dict[str, float]], **kw):
        """A single synthetic correlogram (g2-1) from size populations."""
        return synth.build_correlogram(self._pops(population_specs), **kw)

    def synth_trace(self, **kw) -> 'synth.SyntheticTrace':
        """A synthetic count-rate trace (shot noise + optional drift/spikes)."""
        return synth.build_count_rate_trace(**kw)

    def synth_multi_angle_dls(self, population_specs: List[Dict[str, float]], **kw):
        """Correlograms (+ count-rate trace) at every angle, one ALV-file's worth."""
        return _in_axis_terms(
            lambda: synth.build_multi_angle_dls(self._pops(population_specs), **kw), kw)

    def synth_two_mode_dls(self, **kw):
        """A fast+slow two-mode multi-angle set with per-angle ground truth
        (defaults to the 82° crossing configuration — see build_two_mode_dls)."""
        return _in_axis_terms(lambda: synth.build_two_mode_dls(**kw), kw)

    def synth_mode_resolved_tuple(self, **kw):
        """The linked mode-resolved set: two-mode correlograms + matched traces
        + per-angle static intensities from one partition ground truth (see
        build_mode_resolved_tuple)."""
        return synth.build_mode_resolved_tuple(**kw)

    def save_synth_mode_resolved(self, tup, out_dir: str, *,
                                 viscosity_Pa_s: Optional[float] = None) -> List[str]:
        """Write a mode-resolved tuple as a loadable folder (two .ASC with
        traces, calibrant trace CSV, parameters.txt; no pre-derived SLS)."""
        kw = {} if viscosity_Pa_s is None else {'viscosity_Pa_s': viscosity_Pa_s}
        return instrument_files.save_mode_resolved_dataset(tup, out_dir, **kw)

    def inject_mode_resolved_tuple(self, tup, *, polymer_name: str,
                                   solvent_name: str,
                                   sample_id: Optional[str] = None) -> List[str]:
        """Add a mode-resolved tuple to the workspace: one DLS run (with its
        trace) per angle and concentration, the c = 0 blank included, all in one sample
        (`sample_id`, else a new one, `_mint_generated_sample`), plus the calibrant
        trace as a standalone trace."""
        ids: List[str] = []
        concs = sorted(tup.dls)
        if sample_id is None and concs:
            first = tup.dls[concs[0]]
            sample_id = self._mint_generated_sample(
                polymer_name, solvent_name, first.temperature_K,
                wavelength_nm=first.wavelength_nm,
                viscosity_Pa_s=float(first.viscosity_Pa_s))
        for conc in concs:
            ids += self.inject_multi_angle_dls(
                tup.dls[conc], polymer_name=polymer_name,
                solvent_name=solvent_name, sample_id=sample_id)
        if tup.calibrant_trace is not None:
            self.inject_trace(tup.calibrant_trace)
        return ids

    def synth_composition_to_intensity_specs(
            self, population_specs: List[Dict[str, float]], weighting: str, *,
            angle_deg: float, wavelength_nm: float, n_solvent: float,
            model: str = 'rayleigh', m: Optional[float] = None) -> List[Dict[str, float]]:
        """Forward-model population specs whose ``weight`` is a NUMBER/VOLUME/SURFACE
        composition into intensity-weighted specs, so a generated DLS set round-trips
        through the intensity-to-number/volume/surface reweighting (`reweight_distribution`)
        from a known composition, exercising that path end to end. Rayleigh's R^6 law is
        angle-independent; RDG's and Mie's carry the angular form factor (reweight at the
        SAME angle). ``model='mie'`` needs the relative index ``m`` (= n_solute/n_solvent).
        Spread CV is carried through unchanged. Returns new spec dicts (the caller feeds
        them to ``synth_multi_angle_dls`` / ``synth_correlogram``)."""
        pops = synth.intensity_populations_from_composition(
            [(s['rh_nm'], s['weight']) for s in population_specs], weighting,
            angle_deg=angle_deg, wavelength_nm=wavelength_nm, n_solvent=n_solvent,
            model=model, m=m)
        return [{'rh_nm': p.rh_nm, 'weight': p.weight,
                 'spread_cv': float(s.get('spread_cv', 0.0))}
                for p, s in zip(pops, population_specs, strict=True)]

    def synth_sls_set(self, *, mw: float, rg_nm: float, a2_mol_mL_per_g2: float,
                      angles_deg, concentrations_g_per_mL, wavelength_nm: float,
                      temperature_K: float, n_solvent: float, dn_dc: float,
                      calibrated: bool, geometry: Optional[str] = None,
                      solvent_intensity_90: float = synth.DEFAULT_SOLVENT_INTENSITY_90,
                      noise_level: float = 0.0, seed=None, polymer_name: str = '',
                      solvent_name: str = '', label: str = '', kind: str = 'zimm',
                      form_factor_model: str = 'guinier',
                      ellipsoid_axial_ratio: float = 1.0, m: Optional[float] = None,
                      r_core_nm: Optional[float] = None, r_outer_nm: Optional[float] = None,
                      m1: Optional[float] = None, m2: Optional[float] = None,
                      dn_dc_in_files: bool = True, noise_profile: Optional[str] = None,
                      n_replicates: int = 1):
        """An SLS intensity set (full Zimm grid or single-angle/-concentration slice).

        `calibrated` only controls whether a SAVED Brookhaven file carries the
        calibration metadata (and whether a workspace injection prefills the session
        calibration); the intensities are generated the same way either way.
        `dn_dc_in_files` is its dn/dc twin: off, the saved file carries no dn/dc row
        and an injected measurement carries none, so the analysis takes the K = 1
        arbitrary-scale path (CLAUDE.md invariant 3: dn/dc may be left absent; no dn/dc
        library exists yet, so the program proposes and defaults none).
        `form_factor_model` picks the angular model: 'guinier' (small-qRg Zimm expansion)
        or the full form factor 'sphere' / 'debye' / 'ellipsoid' / 'mie' / 'core_shell'
        (large-qRg, or for Mie/core-shell large-x/high-contrast, curvature the Form factor P(q)
        fit recovers); `ellipsoid_axial_ratio` (eps = polar/equatorial) sets the ellipsoid shape,
        `m` (= n_solute/n_solvent) the Mie contrast, and the core/outer radii `r_core_nm`/
        `r_outer_nm` + contrasts `m1`/`m2` the core-shell geometry.
        `noise_profile` names how the scatter varies over angle (`synth_sls_noise_profiles`;
        None, flat), `noise_level` its median over the angles. With `n_replicates` of 2 or
        more the result is that many independent repeats of the set, sharing `seed`
        (`analysis.synthetic_dataset.build_replicate_sls_sets`), else the one set.
        """
        if geometry is None:
            geometry = self.settings.standard_geometry
        n = n_replicates
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f'The number of replicate series must be a whole number, 1 or '
                             f'more; got {n_replicates!r}.')
        cal = synth.CalibrationSpec(
            wavelength_nm=wavelength_nm, temperature_C=temperature_K - KELVIN_AT_ZERO_CELSIUS,
            geometry=geometry, include_in_files=bool(calibrated))
        kw = dict(
            mw=mw, rg_nm=rg_nm, a2_mol_mL_per_g2=a2_mol_mL_per_g2, angles_deg=angles_deg,
            concentrations_g_per_mL=concentrations_g_per_mL, wavelength_nm=wavelength_nm,
            temperature_K=temperature_K, n_solvent=n_solvent, dn_dc=dn_dc, cal=cal,
            solvent_intensity_90=solvent_intensity_90, noise_level=noise_level,
            polymer_name=polymer_name, solvent_name=solvent_name, label=label, kind=kind,
            form_factor_model=form_factor_model,
            ellipsoid_axial_ratio=ellipsoid_axial_ratio, m=m,
            r_core_nm=r_core_nm, r_outer_nm=r_outer_nm, m1=m1, m2=m2,
            dn_dc_in_files=dn_dc_in_files, noise_profile=noise_profile)
        if n == 1:
            return synth.build_sls_set(seed=seed, **kw)
        return synth.build_replicate_sls_sets(n_replicates=int(n), seed=seed, **kw)

    @staticmethod
    def synth_sls_noise_profiles() -> tuple:
        """The names of the noise profiles a generated SLS set may take
        (`analysis.synthetic_dataset.SLS_NOISE_PROFILES`), the builder's default
        (`sls_noise_profile(None)`) first."""
        default = synth.sls_noise_profile(None).name
        return (default,) + tuple(name for name in synth.SLS_NOISE_PROFILES if name != default)

    #: The SLS sets a generated SLS artifact holds, a replicate set's runs or the one set.
    synth_sls_runs = staticmethod(instrument_files.sls_runs)

    def synth_depolarized(self, *, rho_v: float, shape: str, dims_nm, angles_deg,
                          wavelength_nm: float, n_solvent: float, temperature_K: float,
                          viscosity_Pa_s: float, beta: float = 0.9,
                          vh_noise_level: float = 0.02, n_points: int = 200,
                          seed=None, label: str = 'DDLS',
                          concentration_g_per_mL: float = 0.0, baseline: float = 0.0):
        """The 'Depolarized (VV/VH)' artifact: a static intensity pair (drives the SLS
        Cabannes readout) + a dynamic VV/VH multi-angle set (drives DDLS D_r + shape).
        `baseline` is the generator's flat offset, planted on both channels.

        `shape` is 'rod' (dims = (L, d), Tirado), 'ellipsoid' (dims = (a, b), Perrin) or
        'sphere' (dims = (R, R), Stokes-Einstein-Debye -- the one-unknown model whose
        R from D_r and R from D_t must agree, which is what `ddls_shape(model='sphere')`
        checks). `rho_v` is the static depolarization ratio in [0, 3/4). Returns a
        DepolarizedArtifact (`.pair`, `.ddls`).
        """
        return synth.build_depolarized(
            rho_v=rho_v, shape=shape, dims_nm=dims_nm, angles_deg=angles_deg,
            wavelength_nm=wavelength_nm, n_solvent=n_solvent, temperature_K=temperature_K,
            viscosity_Pa_s=viscosity_Pa_s, beta=beta, vh_noise_level=vh_noise_level,
            n_points=n_points, seed=seed, label=label,
            concentration_g_per_mL=concentration_g_per_mL, baseline=baseline)

    def synth_architecture_series(self) -> Dict[str, dict]:
        """The branching-architecture ground-truth spec (linear ladder + stars + random
        tri/tetra fractions) shared with the developer generator -- one source of truth."""
        return synth.build_architecture_series()

    def synth_form_factor_series(self) -> Dict[str, dict]:
        """The form-factor SET ground-truth spec (shape-verdict panel + degenerate cases +
        sphere scaling ladder + apparent/uncalibrated variants), shared with the developer
        generator -- one source of truth."""
        return synth.build_form_factor_series()

    def synth_default_solvent_values(self) -> tuple:
        """The viscosity (Pa·s) and solvent refractive index a generated set takes when its
        solvent is not one the library carries and no values are given: the library's
        water at the generator's default temperature and wavelength
        (`analysis.synthetic_dataset.DEFAULT_VISCOSITY_PA_S`, `DEFAULT_N_SOLVENT`). The
        series injection falls back to these, and the Utilities tab's typed fields start
        at them, so the two paths plant the same default."""
        return synth.DEFAULT_VISCOSITY_PA_S, synth.DEFAULT_N_SOLVENT

    # ---- save a built artifact to its loadable instrument file ----
    def save_synth_trace(self, trace, path: str, count_rate_unit: str = 'kcps') -> str:
        return instrument_files.write_trace_csv(path, trace, count_rate_unit=count_rate_unit)

    def save_synth_multi_angle_dls(self, dls, path: str,
                                   viscosity_cp: Optional[float] = None) -> str:
        return instrument_files.write_alv_asc(path, dls, viscosity_cp=viscosity_cp)

    def save_synth_sls_set(self, sls, path: str) -> str:
        """Write a generated SLS artifact (`instrument_files.write_synthetic_sls`): the one
        file `path` names, or for replicate series or a noise profile over angle a folder
        beside it of one file per series and their parameters.txt. Returns what it wrote."""
        return instrument_files.write_synthetic_sls(path, sls)

    def save_synth_depolarized(self, artifact, out_dir: str,
                               viscosity_cp: Optional[float] = None) -> List[str]:
        """Write a DepolarizedArtifact's dynamic set as two loadable ALV files -- the VV
        and VH multi-angle correlograms. The static intensity pair has no instrument-file
        form (it is a readout the user types into the SLS anisotropy panel), so it is not
        written. Returns the paths written."""
        import os
        os.makedirs(out_dir, exist_ok=True)
        vv_path = os.path.join(out_dir, 'DDLS VV.ASC')
        vh_path = os.path.join(out_dir, 'DDLS VH.ASC')
        instrument_files.write_alv_asc(vv_path, artifact.ddls.vv, viscosity_cp=viscosity_cp)
        instrument_files.write_alv_asc(vh_path, artifact.ddls.vh, viscosity_cp=viscosity_cp)
        return [vv_path, vh_path]

    def generate_full_test_set(self, out_dir: str, profile_name: str) -> List[str]:
        """Regenerate a whole test-data/Synthetic * folder (data + parameters.txt)."""
        return instrument_files.generate_full_dataset(out_dir, profile_name)

    def save_synth_architecture(self, out_dir: str) -> List[str]:
        """Regenerate the branching-architecture test set (SLS + DLS per sample +
        parameters.txt) into `out_dir`. Returns the paths written."""
        return instrument_files.generate_architecture_dataset(out_dir)

    def save_synth_form_factor(self, out_dir: str) -> List[str]:
        """Regenerate the form-factor SET test data (SLS form-factor P(q) + paired DLS per
        sample + parameters.txt) into `out_dir`. Returns the paths written."""
        return instrument_files.generate_form_factor_dataset(out_dir)

    # ---- inject a built artifact into the workspace as analysable data ----
    # ONE GENERATED SET IS ONE SAMPLE: the outermost injector, given no `sample_id`, makes a
    # sample holding the set's identity and every sample-owned value it states, tagged
    # 'generator' (`_mint_generated_sample`); every run joins it by id, never another sample
    # by identity, so a second set of one identity is a second sample, and a run must agree
    # with its sample's values (`add_loaded`). Under a solvent the library carries, the runs
    # compose the library's viscosity and index, the stored ones kept unused, so such a set
    # recovers its truth only if drawn at them (`app.synthetic.library_draw_values`).
    def _mint_generated_sample(self, polymer_name: Optional[str],
                               solvent_name: Optional[str], temperature_K: float, *,
                               wavelength_nm: Optional[float],
                               **properties: Any) -> str:
        """Make the sample one generated set's runs go into, and return its id: the set's
        identity (polymer, solvent, nominal temperature and the wavelength it was built at)
        and each sample-owned value in `properties` the set states (a None is a value it
        does not state, left empty), in both tiers, each tagged as the generator's at the
        set's condition (`core.sample.sample_condition`). A new sample every time, never a
        join. The wavelength is required: a set's runs join by id and must state the
        sample's wavelength (`Controller.add_loaded`)."""
        fields: Dict[str, Any] = {'polymer_name': polymer_name,
                                  'solvent_name': solvent_name,
                                  'temperature_K': float(temperature_K),
                                  'wavelength_nm': (None if wavelength_nm is None
                                                    else float(wavelength_nm))}
        fields.update({k: v for k, v in properties.items() if v is not None})
        tag = Tag(_GENERATOR, sample_condition(solvent_name, temperature_K))
        return self.workspace.mint_sample(
            fields, {k: tag for k, v in fields.items() if v is not None})

    @staticmethod
    def _sls_sample_values(sls) -> Dict[str, Optional[float]]:
        """The sample-owned optical values an SLS set states, each None where it states
        none: its dn/dc unless the set leaves it out of its files (`dn_dc_in_files`: the
        K = 1 arbitrary-scale path, as its written file would load, never a guessed
        value), the solute index a Mie set carries, and the core-shell set's core
        (solute) and shell indices. A replicate set states its first run's, which every
        run shares."""
        def given(value):
            return None if value is None else float(value)
        sls = instrument_files.sls_runs(sls)[0]
        return {
            'dn_dc_mL_per_g': (float(sls.dn_dc) if getattr(sls, 'dn_dc_in_files', True)
                               else None),
            'solute_refractive_index': given(sls.solute_refractive_index),
            'shell_refractive_index': given(sls.shell_refractive_index),
        }

    def inject_correlogram(self, result, *, polymer_name: str, solvent_name: str,
                           concentration_g_per_mL: float, temperature_K: float,
                           viscosity_Pa_s: Optional[float] = None,
                           trace=None, trace_label: Optional[str] = None,
                           sample_id: Optional[str] = None) -> str:
        """Add a generated correlogram to the workspace as a DLS measurement, in
        `sample_id`, else in a new sample of its own (one generated set, one sample).

        Assumes the generated signal is g2-1 (the analysable form). Returns the
        new item_id; the GUI should refresh the navigator + Data tab afterwards.

        `trace` (a SyntheticTrace from build_count_rate_trace), when given, is
        stored alongside and LINKED to the new measurement -- the single-measurement
        mirror of inject_multi_angle_dls's add_traces, so an attached-trace workflow
        is reachable from synthetic ground truth end to end. Find it afterwards with
        traces_for_measurement(item_id).
        """
        raw = {'delay_times_s': [float(x) for x in result.delay_times_s],
               'correlogram': [float(x) for x in result.signal]}
        viscosity = float(viscosity_Pa_s if viscosity_Pa_s is not None
                          else result.viscosity_Pa_s)
        if sample_id is None:
            sample_id = self._mint_generated_sample(
                polymer_name, solvent_name, temperature_K,
                wavelength_nm=result.wavelength_nm, viscosity_Pa_s=viscosity)
        params = dict(
            polymer_name=polymer_name, solvent_name=solvent_name,
            concentration_g_per_mL=float(concentration_g_per_mL),
            temperature_K=float(temperature_K), angle_deg=float(result.angle_deg),
            wavelength_nm=float(result.wavelength_nm),
            solvent_refractive_index=float(result.solvent_refractive_index),
            viscosity_Pa_s=viscosity)
        self._seed_generator_inputs(raw, params, sample_times_s=result.sample_times_s,
                                    grid=result.grid, rate_cps=result.mean_count_rate_cps,
                                    duration_s=result.duration_s)
        # After the axes are in `params`: the label only needs a suffix where they
        # cannot tell this run from one already loaded.
        params['label'] = self._generated_label(
            result, polymer_name, solvent_name, params)
        item_id = self.add_loaded('dls', raw, params, sample_id=sample_id,
                                  origin=_GENERATOR)
        if trace is not None:
            self.add_trace(
                [float(x) for x in trace.times_s],
                [float(x) for x in trace.count_rates_cps],
                sample_label=(trace_label or trace.label or 'synthetic trace'),
                measurement_id=item_id)
        return item_id

    def _generated_label(self, artifact, polymer_name: str, solvent_name: str,
                         params: Dict[str, Any], *, replicate: Optional[tuple] = None) -> str:
        """The label a GENERATED measurement carries, in the generator's own idiom --
        made DISTINCT where the within-sample axes cannot do it.

        A generated measurement has no source file, so without a label it would be
        named by its internal id, which a saved figure or an exported file carries to
        a reader who has no workspace to look it up in. The producers already build a
        name (`'{poly} in {solv}'`, `'... DDLS VH'`) and the injectors dropped it; this
        hands it to the measurement, falling back to the same idiom when an artifact
        carries none.

        The suffix is decided on the prospective DISPLAY NAME rather than on the label,
        because the axes already tell most generated runs apart: a multi-angle set gets
        no suffix at all. Replicates at ONE angle and concentration are the case the
        sample-level idiom cannot distinguish -- and the case this naming exists for,
        where six runs otherwise read as one string and the engine's
        count-rate-disagreement note names three runs identically in an exported cell.
        At injection, a generated run never reads as one already in the workspace.
        `replicate`, `(r, N)`, names run r of a set of N replicate series
        (`instrument_files.sls_replicate_name`), as its saved file is named.
        """
        label = str(getattr(artifact, 'label', '') or '').strip()
        if not label:
            poly, solv = (polymer_name or '').strip(), (solvent_name or '').strip()
            label = f'{poly} in {solv}' if poly and solv else (poly or solv or 'generated')
        if replicate is not None:
            label = instrument_files.sls_replicate_name(label, *replicate)
        # The ONE builder decides the collision, on a stand-in carrying the parameters
        # this measurement is about to be created with -- never a second copy of the
        # display format (invariant: `core.naming` is the only place a name is built).
        taken = {measurement_display_name(lm)
                 for lm in self.workspace.measurements.values()}

        def probe(text: str):
            return SimpleNamespace(committed_params={**params, 'label': text}, item_id='',
                                   derived_kind=None, derived_from=None, source_path=None)
        base, k = label, 1
        while measurement_display_name(probe(label)) in taken:
            k += 1
            label = f'{base} #{k}'
        return label

    @staticmethod
    def _seed_generator_inputs(raw: Dict[str, Any], params: Dict[str, Any], *,
                               sample_times_s, grid, rate_cps, duration_s) -> None:
        """Hand a generated draw's own instrument inputs to the measurement being injected.

        The multi-tau builder's EXACT per-channel sample times go into `raw` beside the
        lags (the same place a parser's go), and the mean count rate the draw's
        shot-noise terms consumed (`rate_cps`) is seeded as the committed count rate,
        tagged 'generator' like every value the injection writes -- so the cumulant
        fit's sourced weight is evaluated on the
        very inputs the noise was drawn with, and synthetic ground truth exercises the
        instrument-input path end to end. Only the multi-tau grid's sample times are the
        layout's own: on a plain log or linear grid the generator's array is the same
        axis-derived stand-in the engine would produce, so seeding it would let the fit
        record 'instrument' for a sample time nothing stated. A draw on a plain grid, or
        one that consumed no rate, seeds nothing for that input. The run duration
        (`duration_s`) goes into `raw` too, an instrument fact like the sample times,
        when the producer states one. The inputs are named by the caller, never read off
        a producer by attribute: a producer missing one fails at the call site instead of
        silently seeding a default. Mutates `raw` and `params`.
        """
        if sample_times_s is not None and grid == 'multitau':
            raw['sample_times_s'] = [float(x) for x in sample_times_s]
        rate = usable_rate(rate_cps)
        if rate is not None:
            params['mean_count_rate_cps'] = rate
        if duration_s is not None:
            raw['duration_s'] = float(duration_s)

    def inject_multi_angle_dls(self, dls, *, polymer_name: str, solvent_name: str,
                               add_traces: bool = True,
                               analyzer_geometry: Optional[str] = None,
                               chain_type: Optional[str] = None,
                               mw_fraction: Optional[str] = None,
                               sample_id: Optional[str] = None) -> List[str]:
        """Add a multi-angle DLS set as one DLS measurement per angle (and, by
        default, each angle's count-rate trace, linked back to its measurement), all in
        `sample_id`, else in a new sample of their own (one generated set, one sample).

        `analyzer_geometry` ('VV'/'VH'/'VU'), when given, tags every injected
        correlogram's polarization -- exactly what the Data-tab dropdown sets -- so a
        VV set and a VH set injected at the same angles pair for DDLS out of the box.
        `chain_type` ('linear'/'branched'), when given, tags the sample's architecture
        (the Data-tab Chain-type dropdown), so the Cross-Sample Architecture tab reads it.
        `mw_fraction`, when given, tags every injected correlogram's fraction label. It
        lives here rather than on the generated set because it is a label, not physics --
        the same reason `analyzer_geometry` and `chain_type` do.

        Each angle is committed the count rate ITS OWN draw consumed (`noise_rate_cps`,
        the set's brightness model at that angle -- the number its trace is built
        around), never one set-wide scalar: the committed rate and the linked trace then
        describe one quantity, and a static series derived from the set carries the
        set's angular shape rather than a flat line against its own traces.
        """
        delay = [float(x) for x in dls.delay_times_s]
        rates = dls.noise_rate_cps or {}
        if sample_id is None:
            sample_id = self._mint_generated_sample(
                polymer_name, solvent_name, dls.temperature_K,
                wavelength_nm=dls.wavelength_nm,
                viscosity_Pa_s=float(dls.viscosity_Pa_s), chain_type=chain_type)
        ids: List[str] = []
        for a in dls.angles_deg:
            raw = {'delay_times_s': delay,
                   'correlogram': [float(x) for x in dls.signals[a]]}
            params = dict(
                polymer_name=polymer_name, solvent_name=solvent_name,
                concentration_g_per_mL=float(dls.concentration_g_per_mL),
                temperature_K=float(dls.temperature_K), angle_deg=float(a),
                wavelength_nm=float(dls.wavelength_nm),
                solvent_refractive_index=float(dls.n_solvent),
                viscosity_Pa_s=float(dls.viscosity_Pa_s))
            if analyzer_geometry is not None:
                params['analyzer_geometry'] = analyzer_geometry
            if chain_type is not None:
                params['chain_type'] = chain_type
            if mw_fraction is not None:
                params['mw_fraction'] = mw_fraction
            # The set's run duration goes to every angle whatever its noise model: it is
            # what the set's ALV file states and its parser reads, so the injected set and
            # the file written from it hand the engine one T.
            self._seed_generator_inputs(raw, params, sample_times_s=dls.sample_times_s,
                                        grid=dls.grid, rate_cps=rates.get(a),
                                        duration_s=dls.run_duration_s)
            params['label'] = self._generated_label(
                dls, polymer_name, solvent_name, params)
            iid = self.add_loaded('dls', raw, params, sample_id=sample_id,
                                  origin=_GENERATOR)
            ids.append(iid)
            if add_traces:
                self.add_trace(
                    [float(x) for x in dls.trace_times_s],
                    [float(x) for x in dls.trace_cps[a]],
                    sample_label=f'{dls.label} @ {a:g}°', measurement_id=iid)
        return ids

    def inject_sls_set(self, sls, *, polymer_name: str, solvent_name: str,
                       prefill_calibration: bool = False,
                       chain_type: Optional[str] = None,
                       sample_id: Optional[str] = None) -> List[str]:
        """Add an SLS set as one SLS measurement per concentration, all in `sample_id`,
        else in a new sample of their own (one generated set, one sample); the c = 0
        entry takes the sample's solvent-reference slot. The sample holds the set's dn/dc
        and its solute and shell indices (`_sls_sample_values`), so the injected
        artifact is fittable end to end. A replicate set (`synth_sls_runs`) adds every
        run, its blank included, to the one sample, each run's measurements labelled by
        its replicate as its saved file is named, so the runs fit together as their saved
        files do when loaded. With `prefill_calibration`, and if
        the set is calibrated, also set the session calibration to the generator's
        standard, so an immediate Zimm run gives an absolute Mw while every SLS sample the
        session calibration serves shares the set's wavelength (one serving two applies no
        k_c, `Controller._calibration_withheld`). `chain_type`
        ('linear'/'branched'), when given, tags the sample's architecture."""
        runs = self.synth_sls_runs(sls)
        first = runs[0]
        optics = {k: v for k, v in self._sls_sample_values(first).items() if v is not None}
        if sample_id is None:
            sample_id = self._mint_generated_sample(
                polymer_name, solvent_name, first.temperature_K,
                wavelength_nm=first.wavelength_nm, chain_type=chain_type, **optics)
        ids: List[str] = []
        for r, run in enumerate(runs, 1):
            angles = [float(a) for a in run.angles_deg]
            for c in run.concentrations_g_per_mL:
                raw = {'angles_deg': angles,
                       'intensities': [float(x) for x in run.intensities[c]]}
                params = dict(
                    polymer_name=polymer_name, solvent_name=solvent_name,
                    concentration_g_per_mL=float(c), temperature_K=float(run.temperature_K),
                    wavelength_nm=float(run.wavelength_nm),
                    solvent_refractive_index=float(run.n_solvent), **optics)
                if chain_type is not None:
                    params['chain_type'] = chain_type
                params['label'] = self._generated_label(
                    run, polymer_name, solvent_name, params, replicate=(r, len(runs)))
                ids.append(self.add_loaded('sls', raw, params, sample_id=sample_id,
                                           origin=_GENERATOR))
        if prefill_calibration and first.calibrated:
            self._prefill_calibration_from_spec(first.cal)
        return ids

    def inject_trace(self, trace, *, label: Optional[str] = None) -> str:
        """Add a generated count-rate trace to the workspace trace store."""
        return self.add_trace(
            [float(x) for x in trace.times_s],
            [float(x) for x in trace.count_rates_cps],
            sample_label=(label or trace.label or 'synthetic trace'))

    def inject_depolarized(self, artifact, *, polymer_name: str, solvent_name: str,
                           mw_fraction: Optional[str] = None,
                           sample_id: Optional[str] = None) -> List[str]:
        """Add a DepolarizedArtifact's dynamic set as VV + VH correlograms for one
        sample (`sample_id`, else a new one), each tagged with its polarization
        (`analyzer_geometry`), so the sample's
        DDLS sub-tab pairs them by angle out of the box. `mw_fraction`, when given, tags
        both channels. The static intensity pair is a readout only (no measurement type),
        so it is not injected. Returns the item_ids."""
        vv, vh = artifact.ddls.vv, artifact.ddls.vh
        if sample_id is None:
            sample_id = self._mint_generated_sample(
                polymer_name, solvent_name, vv.temperature_K,
                wavelength_nm=vv.wavelength_nm,
                viscosity_Pa_s=float(vv.viscosity_Pa_s))
        ids = self.inject_multi_angle_dls(
            vv, polymer_name=polymer_name, solvent_name=solvent_name,
            analyzer_geometry='VV', mw_fraction=mw_fraction, sample_id=sample_id)
        ids += self.inject_multi_angle_dls(
            vh, polymer_name=polymer_name, solvent_name=solvent_name,
            analyzer_geometry='VH', mw_fraction=mw_fraction, sample_id=sample_id)
        return ids

    def _inject_series_sample(self, name, p, rng, solvent_name, concs_mg, chain, prefilled,
                              *, sample_id: Optional[str] = None, **sls_extra):
        """Build and inject one series sample's SLS set and multi-angle DLS, drawing the SLS
        seed and then the DLS seed from ``rng``, in that order, both into `sample_id`,
        else into a new sample holding both sets' values; returns its item ids. A solvent
        the library carries draws both sets at the library's viscosity and index
        (`app.synthetic.library_draw_values`), the values its runs compose; any other
        solvent at the generator's defaults (`synth_default_solvent_values`)."""
        drawn = library_draw_values(solvent_name, synth.DEFAULT_TEMPERATURE_K,
                                    synth.DEFAULT_WAVELENGTH_NM)
        eta, n = drawn if drawn is not None else self.synth_default_solvent_values()
        sls = self.synth_sls_set(
            mw=p['mw'], rg_nm=p['rg'], a2_mol_mL_per_g2=p['a2'],
            angles_deg=synth.DEFAULT_SLS_ANGLES,
            concentrations_g_per_mL=[c * MG_PER_ML_TO_G_PER_ML for c in concs_mg],
            wavelength_nm=synth.DEFAULT_WAVELENGTH_NM,
            temperature_K=synth.DEFAULT_TEMPERATURE_K, n_solvent=n,
            dn_dc=synth.DEFAULT_DN_DC, calibrated=True,
            noise_level=0.005, seed=int(rng.integers(1 << 31)),
            polymer_name=name, solvent_name=solvent_name, label=f'{name} in {solvent_name}',
            **sls_extra)
        dls = self.synth_multi_angle_dls(
            [{'rh_nm': p['rh'], 'weight': 1.0}], angles_deg=synth.DEFAULT_DLS_ANGLES,
            wavelength_nm=synth.DEFAULT_WAVELENGTH_NM,
            solvent_refractive_index=n,
            temperature_K=synth.DEFAULT_TEMPERATURE_K,
            viscosity_Pa_s=eta, noise_level=0.005,
            label=f'{name} in {solvent_name}',
            concentration_g_per_mL=synth.DEFAULT_DLS_SINGLE_MG * MG_PER_ML_TO_G_PER_ML,
            seed=int(rng.integers(1 << 31)))   # per sample, like the SLS build above
        if sample_id is None:
            sample_id = self._mint_generated_sample(
                name, solvent_name, sls.temperature_K, wavelength_nm=sls.wavelength_nm,
                chain_type=chain, viscosity_Pa_s=float(dls.viscosity_Pa_s),
                **self._sls_sample_values(sls))
        ids = self.inject_sls_set(
            sls, polymer_name=name, solvent_name=solvent_name,
            prefill_calibration=not prefilled, chain_type=chain, sample_id=sample_id)
        ids += self.inject_multi_angle_dls(
            dls, polymer_name=name, solvent_name=solvent_name, chain_type=chain,
            sample_id=sample_id)
        return ids

    def inject_architecture_series(self, *, solvent_name: str = 'water',
                                   seed: Optional[int] = 17) -> Dict[str, List[str]]:
        """Add the whole branching-architecture series to the workspace: each sample's
        SLS Zimm set + multi-angle DLS, with its Chain-type tag (Linear/Branched) set so
        the Cross-Sample Architecture tab reads g / f_eff / n immediately. Also prefills
        the session calibration (the sets are calibrated), so an immediate Zimm run gives
        an absolute Mw. Returns {sample_name: [item_ids]}."""
        series = synth.build_architecture_series()
        rng = np.random.default_rng(seed)
        out: Dict[str, List[str]] = {}
        prefilled = False
        for name, p in series.items():
            chain = 'linear' if p['role'] == 'linear' else 'branched'
            out[name] = self._inject_series_sample(
                name, p, rng, solvent_name, synth.DEFAULT_SLS_CONCS_MG, chain, prefilled)
            prefilled = True
        return out

    def inject_form_factor_series(self, *, solvent_name: str = 'water',
                                  seed: Optional[int] = 23) -> Dict[str, List[str]]:
        """Add the form-factor SET panel to the workspace: each sample's SLS form-factor set +
        paired multi-angle DLS, with the hard-sphere scaling ladder tagged Linear. Prefills the
        session calibration from the first calibrated sample (so a form-factor/Zimm run gives an
        absolute Mw). The UNCALIBRATED sample is left OUT — calibration is session-global, so it
        can only show its uncalibrated behaviour loaded in its own session (the generated files +
        parameters.txt cover that). Returns {sample_name: [item_ids]}."""
        series = synth.build_form_factor_series()
        rng = np.random.default_rng(seed)
        out: Dict[str, List[str]] = {}
        prefilled = False
        for name, p in series.items():
            if not p['calibrated']:
                continue                          # uncalibrated variant: files only (see docstring)
            chain = 'linear' if p['role'] == 'linear' else None
            concs_mg = ([synth.DEFAULT_DLS_SINGLE_MG] if p['single_conc']
                        else [c for c in synth.DEFAULT_SLS_CONCS_MG if c > 0])
            out[name] = self._inject_series_sample(
                name, p, rng, solvent_name, concs_mg, chain, prefilled,
                kind=('single_concentration' if p['single_conc'] else 'zimm'),
                form_factor_model=p['model'], **p['params'])
            prefilled = True
        return out

    def _prefill_calibration_from_spec(self, cal) -> None:
        """Set the session calibration (working + committed) to a generator's
        calibrant point, so injected calibrated SLS data analyses on an absolute
        scale without the user re-entering the standard, while every SLS sample the
        session calibration serves shares the set's wavelength: one serving two applies no
        k_c (`Controller._calibration_withheld`). The spec's wavelength is the set's own by
        default, and the calibration takes the SLS data's, so k_c is the spec's at the
        set's wavelength without being written here."""
        for state in (self.calibration_working, self.calibration_committed):
            state.calibrant_intensity = cal.calibrant_intensity
            state.calibrant_angle_deg = 90.0
            state.standard_geometry = cal.geometry
            state.standard_temperature_C = cal.temperature_C
            # The spec says where its index came from: by default the library's at the
            # set's own condition (`CalibrationSpec`, the lookup the calibration
            # evaluates a library-tagged index with), so 'library', which stores no
            # number; a caller's own value stays 'user', stored as given.
            state.standard_refractive_index_source = cal.n_standard_source
            state.standard_refractive_index = (None if cal.n_standard_source == 'library'
                                               else cal.n_standard)
            # The generator's calibrant intensity is already net of dark count: the
            # case the panel's Dark count rate tooltip asks a 0 for (`gui/sls_module`).
            state.dark_count_rate = 0.0
