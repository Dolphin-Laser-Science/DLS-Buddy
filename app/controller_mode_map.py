"""
app/controller_mode_map.py
==========================

The controller's mode-resolved dynamics: the mode map, its mode families and their
picks, the per-family Γ-vs-q² fits and the amplitude report, manual mode bounds, the
recorded mode sets, and the partition of a recorded set's intensities with the static
analyses of one partitioned mode.

`_ModeMap` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

import math
from datetime import datetime
from dataclasses import replace
from typing import AbstractSet, Any, Dict, List, Optional, Tuple

from core.workspace import (SampleRhRow, set_result_key, result_key_matches,
                            mode_family_source_set, rate_line_clause)
from core.notes import Note, basis_pair, find_notes, has_note
from core.naming import measurement_name
from core.data_models import (polarization_state as _polarization_state, require_rate_line,
                              round_angle_for_identity,
                              round_concentration_for_identity)
from app.analysis_region import REGION_LABEL, REGION_NOTE_CODES, RegionState
from app.sample_state import (ModeFamilyPicks, ModeMapPicks, RecordedMode, RecordedModePoint,
                              RecordedModeSet, SeriesId, _close)
from app.cross_sample import _rh_value_promotable, _is_run_source, _sls_run_value_usable
from app.controller_dls import _recorded_fit_inputs
from app.result_notes import (_FALLBACK_WEIGHT_CODES, _PER_MODE_CODES, _left_out_note,
                              _lifted_notes, _passive_note_objects, _refusal_causes, _relayed_notes,
                              _rh_row_notes, _averages_beside_their_sources, _shared_run_notes,
                              _pooled_points_dependent, _average_overlap_notes,
                              _REGRESSION_SE_FIELDS, _withhold_regression_ses)
from analysis import dls as dls_engine
from analysis import sls as sls_engine
from analysis import mode_partition
from exporting import export as exporter


class _ModeMap:
    """`Controller`'s mode map, its families and the recorded mode sets: a mixin with no
    `__init__` and no state of its own."""

    # ----------------------------------------------------------------------
    # Mode-resolved dynamics (the mode map)
    # ----------------------------------------------------------------------
    def run_mode_map(self, sample_id: str, fraction: Optional[str] = None,
                     source: str = 'double', include_ids=None,
                     region: Optional[RegionState] = None, **kw):
        """Extract every mode of every eligible DLS run onto one (q², Γ) map.

        `region` is the DLS analysis region when the tab's "use the Correlogram tab's
        delay window and baseline" box is ticked: each run is then extracted on its own
        reading of it -- the double exponential takes the window and a subtracted
        baseline, CONTIN and NNLS the window and a normalizing baseline -- and the map's
        notes say so. None (unticked) extracts every run on its own defaults.

        Heavy (one double-exponential or CONTIN/NNLS fit per measurement) --
        the GUI dispatches it on the worker. Failure-tolerant per run: an
        unfittable measurement contributes no points and its reason rides the
        map's notes (the engine's extract_modes contract). Provenance
        (item_id, polarization state via the shared `_polarization_state`
        predicate) is read here, the layer that knows it, and attached to each
        point by `extract_mode_runs`.

        An empty map (no eligible runs, or none fittable) is a RESULT, not an
        error -- the tab shows its empty state and the notes say why.
        Re-running never touches the user's picks (value-keyed; a moved mode
        orphans its pick, disclosed by the family fit). The map is stored with the
        inputs each run whose points it holds had at this extraction (the values a fit
        reads and, for a CONTIN or NNLS extraction, the distribution Settings the program
        seeds it with, which the caller's own fields can outrank; a double-exponential
        map's record holds no Setting: `_run_input_digests`), the record its family rows
        carry (`run_mode_family_fits`). Ends by re-resolving
        the family fits so a fresh map immediately re-aims nothing silently.
        A sample Rh picked from a family row that re-resolution rewrote takes the
        row's new value and stays picked; a family pick whose row the Run's rows no
        longer hold (removed, or renamed since the pick) stays as it was, and the map's
        `orphaned_picks` names it, as (quantity, label) pairs, empty when none (the
        tier rule: `SampleResult`'s docstring).
        """
        # A refused Run withdraws the map it would have replaced, its fallback records,
        # the family fits read off it and their Table 2 rows, as a refused family fit
        # withdraws its own, the caller-bug refusal of a bad `source` included
        # (`_withdraw_on_refusal`).
        with self._withdraw_on_refusal(
                ('mode_map', sample_id, fraction),
                also=(('mode_map_fallbacks', sample_id, fraction),
                      ('mode_family', sample_id, fraction)),
                table2=(sample_id, 'mode_family', fraction)):
            # A bad `source` is a CALLER bug and raises loudly HERE, before the
            # failure-tolerant per-run extraction -- its except (`extract_mode_runs`)
            # would otherwise downgrade it to per-angle notes and return an empty
            # "successful" map a user reads as "no resolvable modes".
            if source not in dls_engine.MODE_SOURCES:
                raise ValueError(
                    f'source must be one of {dls_engine.MODE_SOURCES}, '
                    f'got {source!r}.')
            # Settings seeds. skip_initial_channels applies to every source; the Rh
            # grid and the alpha sweep are meaningless to the parametric 'double'
            # source, which is why they are gated here rather than passed and
            # ignored -- extract_modes would silently DROP them (its 'double' branch
            # never forwards **dist_kw), so an ungated seed would travel unnoticed
            # instead of failing. Shared home with run_distribution, so the map
            # cannot invert on library defaults while the Distribution tab honours
            # the user's settings for the same measurement.
            kw.setdefault('skip_initial_channels', self.settings.skip_initial_channels)
            if source != 'double':
                self._seed_distribution_kwargs(kw, source)
            points: list = []
            # Each run's extraction notes, relayed once per distinct note with every angle that
            # carried it in its `where` (the replicate report's "every kind, once"): an N-angle
            # map on runs with no committed count rate would otherwise state that one fact N
            # times on the panel and in the export's Angle cell, burying the per-angle caveats.
            relayed: List[tuple] = []           # (angle or None, the extraction's notes)
            left_out: List[Note] = []
            # Each run's fallback-weight record, which a ModePoint does not carry, for the
            # family fits read off this map (`run_mode_family_fits`).
            fallbacks: Dict[str, Tuple[Note, ...]] = {}
            # The eligible runs in workspace order, each (run, the build's failure or None), and
            # the engine's input for each run that built.
            eligible: List[tuple] = []
            runs: List[tuple] = []
            store = self.mode_picks.get((sample_id, fraction))
            for lm in self.workspace.sample_measurements(sample_id, 'dls'):
                p = lm.committed_params
                # Combination doctrine rule 1 (partition): fraction=None is the
                # literal untagged series, never a wildcard.
                if p.get('mw_fraction') != fraction:
                    continue
                if include_ids is not None and lm.item_id not in include_ids:
                    continue
                try:
                    m = self.workspace.build(lm.item_id)
                except Exception as exc:  # noqa: BLE001 — disclosed below, not silent
                    eligible.append((lm, exc))
                    continue
                eligible.append((lm, None))
                # Stored manual integration bounds are validated at set time
                # (set_mode_bounds), so a refusal of them means state from an older
                # session -- disclosed as a per-run note, never a dead map (the
                # extraction's one-weird-run contract).
                mb = store.manual_bounds.get(lm.item_id) if store is not None else None
                # The run's own reading of a checked region, laid over the shared kwargs; the
                # double exponential reads it as the parametric fit it is, the inversions as
                # an inversion (`analysis_region_kwargs` names the method).
                runs.append((m, self.analysis_region_kwargs(lm.item_id, source, region), mb,
                             lm.item_id, _polarization_state(p.get('analyzer_geometry'))))
            outcomes = iter(dls_engine.extract_mode_runs(runs, source, **kw))
            mapped: set = set()     # the runs whose extraction gave the map its points
            # One walk in workspace order, so a run that could not build and a run whose
            # extraction refused are named in the order the sample lists them.
            for lm, build_failure in eligible:
                if build_failure is not None:
                    # Disclosed, not silent: the map must not render complete while missing a loaded
                    # run. Ordinary GUI runs pass include_ids of buildable rows,
                    # so this note fires mainly for direct API calls.
                    left_out.append(_left_out_note(measurement_name(lm),
                                                   _refusal_causes(build_failure)))
                    continue
                outcome = next(outcomes)
                ext = outcome.extraction
                if ext is None:
                    left_out.append(_left_out_note(measurement_name(lm), outcome.refusal))
                    continue
                points.extend(ext.modes)
                if ext.modes:
                    mapped.add(lm.item_id)
                fallbacks[lm.item_id] = tuple(n for n in _passive_note_objects(ext)
                                              if n.code in _FALLBACK_WEIGHT_CODES)
                # What the extraction relays (`_PASSIVE_RELAY`: its notes and the no-count-rate
                # weighting), about the map's points.
                angle = lm.committed_params.get('angle_deg')
                relayed.append((None if angle is None else float(angle),
                                _lifted_notes(_passive_note_objects(ext), ('points',))))
            notes: List[Note] = []
            if source == 'contin' and kw.get('alpha') is None:
                # Each point records its own alpha, selector, gamma and grid; the sweep's bounds
                # and the F-test level are not on the point, so the map's notes -- the export's
                # Angle comments and the tab's notes line -- name them, at the values that ran.
                # A caller's fixed `alpha` runs no sweep (its points record the selector
                # 'user'), so no sweep is named then.
                notes.append(Note('alpha_sweep', (), {'lo': float(kw['alpha_min']),
                                                      'hi': float(kw['alpha_max'])}))
                if kw.get('alpha_method') == 'ftest':
                    notes.append(Note('ftest_level', (),
                                      {'p': float(kw['ftest_prob_reject'])}))
            notes.extend(_relayed_notes(relayed, 'deg'))
            notes.extend(left_out)
            notes.extend(self.region_notes(region, [run[1] for run in runs if run[3] in mapped]))
            res = dls_engine.ModeMapRun(points=tuple(points), source_method=source,
                                        notes=tuple(notes),
                                        skip_initial_channels=kw['skip_initial_channels'])
            self.results[('mode_map_fallbacks', sample_id, fraction)] = fallbacks
            # Stamped with the inputs each run whose points it holds had at this extraction,
            # one digest per run, the Settings a CONTIN or NNLS extraction is seeded with among
            # them (`_run_input_digests`), which every family row read off this map records
            # (`run_mode_family_fits`): per run, so a removal that prunes one run's points
            # leaves the rows resting on the runs that remain. A Settings value the seed home
            # refuses, outranked here by the caller's own, leaves no record, so the rows
            # read as stale.
            key = ('mode_map', sample_id, fraction)
            try:
                record = tuple(sorted(self._run_input_digests(mapped, source).items()))
            except ValueError:
                record = ()
            self._store.put(key, res, stamps={'dls_run_sig': record})
            # Record the source the map (and any picks made on it) was built from.
            self.mode_picks_for(sample_id, fraction).source_method = source

            def family_rows():
                return {row.source_set: row for row in self.workspace.sample_rh_rows.values()
                        if (row.sample_id, row.source_kind, row.fraction)
                        == (sample_id, 'mode_family', fraction)}

            self.run_mode_family_fits(sample_id, fraction)
            rows = family_rows()
            after = rows.keys()
            # The family arm of the tier rule's Run arm (`SampleResult`'s docstring): a
            # picked Rh whose row this call rewrote is refreshed and stays picked, a row
            # with no finite Rh as the no-value bundle. The Run writes no Rh of its own and
            # clears no pick, so a family pick whose row the Run's rows no longer hold, its
            # family removed since the pick or fitted in the map's other line since, stays,
            # named on the result for the user to re-pick (`orphaned_picks`); a rename
            # carries the pick with it (`rename_mode_family`). The fits just wrote a row of
            # each family fitted, in the line in force, and removed a held family's others.
            in_force = self.mode_map_line(sample_id, fraction)
            rewritten = after & {key for key, line in self._mode_family_rows(
                sample_id, fraction).items() if line == in_force}
            # Read, never created: a fraction with no result holds no pick.
            r = self.workspace.samples[sample_id].fraction_results.get(fraction)
            picked = r is not None and r.rh_source == 'picked' and r.rh_nm is not None
            named = next((s for s in sorted(rewritten)
                          if picked and _is_run_source(r, 'rh', 'dls_mode_family', s)), None)
            if named is not None:
                # The candidate the Rh builder lists for the row, read off the row alone.
                cand = self._mode_family_rh_candidate(rows[named], no_value=True)
                self._write_run_value(
                    sample_id, fraction, 'rh', ('dls_mode_family', named),
                    lambda _r, tier: self.set_sample_rh(sample_id, cand, fraction,
                                                       explicit=tier == 'picked'),
                    usable=_rh_value_promotable(cand.value), refresh_only=True)
            res.orphaned_picks = (
                [('rh', r.rh_label or 'rh')]
                if picked and r.rh_kind == 'dls_mode_family'
                and not any(_is_run_source(r, 'rh', 'dls_mode_family', s) for s in after)
                else [])
            return res

    def _matched_mode_points(self, fam: ModeFamilyPicks, map_res):
        """The map points a family's value-keyed picks select, state-filtered.

        A family is BOUND to its polarization state (set at first pick), so a
        point of another state can never match -- the structural half of the
        partition rule; the refusal in run_mode_family_fits is the backstop.
        Equality alone does the filtering (None == None is the unpolarized
        class matching itself); an unbound family matches nothing, which is
        also what its empty pick set implies.
        """
        if not fam.bound:
            return []
        return [p for p in map_res.points
                if p.polarization_state == fam.polarization_state
                and fam.has_pick(p.angle_deg, p.gamma_s_inv)]

    def mode_family_weightings(self, sample_id: str, fraction: Optional[str],
                               label: str) -> Tuple[str, ...]:
        """The residual-weighting form recorded by the inversion behind each map point a
        mode family's picks match (`ModePoint.weighting`), one per point, '' left out (the
        parametric source runs no inversion). A family's own fit records no weighting, so
        its Results labels read it here, off the points it pooled, and count the points
        under each form. Reads only."""
        map_res = self.results.get(('mode_map', sample_id, fraction))
        store = self.mode_picks.get((sample_id, fraction))
        fam = store.family(label) if store is not None else None
        if map_res is None or fam is None:
            return ()
        return tuple(p.weighting for p in self._matched_mode_points(fam, map_res)
                     if p.weighting)

    def run_mode_family_fits(self, sample_id: str, fraction: Optional[str] = None,
                             line: Optional[str] = None):
        """Fit Γ vs q² for every picked mode family against the cached map.

        `line` is the map's one line of rates (`ModeMapPicks.line`,
        `core.data_models.RATE_LINES`): an explicit one, the tab's switch, is set on
        the map and fitted; None fits the line in force (`mode_map_line`), the map's own
        once the user has set it, else the Settings seed as it is at this fit. So a re-fit
        that only follows an edit passes nothing: a set map keeps its line, an unset one
        follows the seed. A Settings change itself re-fits nothing.
        A family's row and its Rh key name the line (`mode_family_source_set`), its From
        text a free intercept (`rate_line_clause`), and a re-fit against a map removes
        the row of the family's other line, which no fit stands behind.

        Synchronous by design (linear algebra on at most dozens of points --
        the fast-ops rule). Returns {label: ModeFamilyFitResult | None}; a
        family with fewer than two matched distinct-angle points gets None
        (its pick/match counts are the GUI's to show via
        `mode_family_status`). Unmatched picks are disclosed, never silently
        dropped: PARTIAL orphaning is noted on the family's fit, and TOTAL
        orphaning -- where no fit exists to carry a note -- is the families
        panel's to show ("matches nothing", from the same status counts).

        Durable rows: one SampleRhRow per FITTED family (apparent,
        mode-resolved), except VH-bound families -- Γ_VH = q²D_t + 6D_r
        yields no hydrodynamic radius on its own, so a durable Table-2 "Rh"
        from it would be the conflation invariant 7 forbids (the same physics
        behind dls_rh_candidates' VH exclusion). The tab still shows the
        VH family's fit, labeled. A family that stops producing a fit has its
        row removed, so Table 2 never shows a value no run stands behind. The row
        carries the fit's Rh verdict as notes (`SampleRhRow.notes`), and the fit
        relays its inputs' fallback-weight records, which `run_mode_map` kept per run
        since a map point carries none; no verdict reads them. Each row records the runs
        whose points the map holds and the inputs they had at the map's Run
        (`SampleRhRow.stamp_runs`, from the map's stamp), while those runs' inputs now are
        the same; a re-fit after one of them moved writes the row with no stamp, which
        Cross-Sample does not offer until the map is Run again, while a re-fit after a
        removal pruned the map rests on the runs left.

        It never touches a sample pick. Called on an edit of the map's families or of the
        runs it holds, it rewrites the row a pick names and leaves the pick at its value,
        since the re-fit is the live view of the user's edit and an edit moves no pick, as
        a tick on the pooled tabs moves none. The next Mode Map Run refreshes the pick, or
        names it when its row is gone (`run_mode_map`; the tier rule: `SampleResult`'s
        docstring).
        """
        # A refusal withdraws the fits and every family's row (`_withdraw_on_refusal`).
        with self._withdraw_on_refusal(('mode_family', sample_id, fraction),
                                       table2=(sample_id, 'mode_family', fraction)):
            map_res = self.results.get(('mode_map', sample_id, fraction))
            # What every family row read off the map rests on: the runs whose points it
            # holds now, at the inputs they had when the map was Run (its stamp), never
            # their inputs now, since the points were extracted under those. A map with no
            # stamp gives rows with none, which Cross-Sample reads as stale.
            map_digests = dict(self._dls_run_sig.get(('mode_map', sample_id, fraction), ()))
            row_stamp: Tuple[Tuple[str, ...], str] = ((), '')
            if map_res is not None and map_digests:
                held = {p.item_id for p in map_res.points}
                row_stamp = self._rh_row_stamp(held, map_digests)
                try:
                    now = self._rh_row_stamp(
                        held, source=self._family_map_source(sample_id, fraction))[1]
                except ValueError:
                    now = None
                if now != row_stamp[1]:
                    # The runs' inputs moved since the map's Run, and a family's fit reads
                    # their temperature and viscosity as they are now, so its number rests
                    # on both states at once, which no state of the runs gives: the row is
                    # written with no stamp and is not offered, an edit undone or a save
                    # and reopen included, until a re-fit with the runs at the map's
                    # inputs, or a Mode Map Run, writes it again.
                    row_stamp = ((), '')
            if line is not None:
                # A caller bug, refused before the map keeps a line no fit can read.
                require_rate_line(line)
                self.mode_picks_for(sample_id, fraction).line = line
            store = self.mode_picks.get((sample_id, fraction))
            line = self.mode_map_line(sample_id, fraction)
            fits: Dict[str, Any] = {}
            for fam in (store.families if store is not None else []):
                fit = None
                fitted_states: set = set()
                if map_res is not None and not fam.is_empty():
                    matched = self._matched_mode_points(fam, map_res)
                    # Backstop refusal behind the GUI facet + the state binding
                    # (defense in depth; reachable only through hand-built state).
                    states = {p.polarization_state for p in matched}
                    if len(states) > 1:
                        named = ', '.join(sorted(s if s else 'untagged'
                                                 for s in states))
                        raise ValueError(
                            f'The picks of mode family {fam.label!r} match modes '
                            f'of mixed polarization ({named}), which are never '
                            f'pooled into one fit: Γ_VH = Γ_VV + 6·D_r is a '
                            f'physical difference, not scatter.')
                    unmatched = sum(
                        1 for (pa, pg) in fam.picks
                        if not any(_close(pa, p.angle_deg)
                                   and _close(pg, p.gamma_s_inv) for p in matched))
                    # Two or more angles, counted as levels of the one angle identity.
                    if sls_engine.angle_levels([p.angle_deg for p in matched]).size >= 2:
                        # Stokes-Einstein's inputs from the family's runs in sample order,
                        # each handed the line's one viscosity (`_line_stokes_einstein`),
                        # read as composed, so a run whose points stand in the fit but which
                        # no longer composes a measurement still carries its temperature, or
                        # its lack of one, and the sample's viscosity.
                        order = {lm.item_id: i for i, lm in enumerate(
                            self.workspace.sample_measurements(sample_id, 'dls'))}
                        family_runs = [self.workspace.measurements[i] for i in sorted(
                            dict.fromkeys(p.item_id for p in matched
                                          if p.item_id in self.workspace.measurements),
                            key=lambda i: order.get(i, len(order)))]
                        stokes_einstein = self._line_stokes_einstein(sample_id, family_runs)
                        fit = dls_engine.fit_mode_family(
                            matched, stokes_einstein=stokes_einstein,
                            estimator=self.settings.se_estimator, line=line)
                        fitted_states = states
                        if unmatched:
                            fit.notes = fit.notes + (
                                Note('picks_unmatched', (), {'n': int(unmatched)}),)
                        # Picks are value-keyed, so a family can hold an average's mode and
                        # its sources' at one angle: named, and its ± withheld, as on the
                        # pooled lines; or the modes of two averages that share a run, its
                        # ± withheld too.
                        pooled = [self.workspace.measurements[i]
                                  for i in dict.fromkeys(p.item_id for p in matched)
                                  if i in self.workspace.measurements]
                        beside = _averages_beside_their_sources(pooled)
                        values = ('d_m2_s', 'rh_nm', 'a_m2_s', 'b_m4_s',
                                  *dls_engine.FREE_LINE_VALUES)
                        fit.notes = (fit.notes + _average_overlap_notes(
                            beside, {lm.item_id: lm for lm in pooled}, values)
                            + _shared_run_notes(pooled, values, self.current_run_name))
                        if _pooled_points_dependent(pooled):
                            _withhold_regression_ses(fit, _REGRESSION_SE_FIELDS[type(fit)], pooled)
                        # The family's inputs' fallback-weight record, relayed as the pooled
                        # lines relay their points' (the angles in its `where`): a record,
                        # which the family's `rh_reliable` never reads.
                        fallbacks = self.results.get(('mode_map_fallbacks', sample_id,
                                                      fraction), {})
                        fit.notes = fit.notes + _lifted_notes(_relayed_notes(
                            [(float(p.angle_deg), fallbacks.get(p.item_id, ()))
                             for p in matched], 'deg'), ('gamma_s_inv',))
                fits[fam.label] = fit
                row_set = mode_family_source_set(fam.label, fraction, line)
                # The VH exclusion keys on the states of the points ACTUALLY
                # fitted, never on the binding snapshot from pick time -- a
                # re-tagged run moves the data under the snapshot. One computation: the same
                # `states` set the mixed-state refusal above examined.
                if fit is not None and 'VH' not in fitted_states:
                    # A map run with the region box ticked says so in its row too, read off
                    # the map's own `region` note (record_mode_set's predicate).
                    region = f', {REGION_LABEL}' if has_note(map_res, 'region') else ''
                    rh_basis, rh_n = basis_pair(fit, 'rh_se')
                    self.workspace.upsert_sample_rh_row(SampleRhRow(
                        sample_id=sample_id, source_kind='mode_family',
                        source_set=row_set,
                        rh_nm=fit.rh_nm, rh_se=fit.rh_se,
                        is_apparent=True, rh_type_label='apparent, mode-resolved',
                        from_label=(f'Mode map: {fam.label} '
                                    f'({fit.angles_deg.size} modes'
                                    f'{rate_line_clause(fit.line)}{region})'),
                        fraction=fraction,
                        se_estimator=(fit.se_estimator if fit.rh_se is not None
                                      else None),
                        rh_se_basis=rh_basis, rh_se_n=rh_n,
                        notes=_rh_row_notes(fit), line=fit.line,
                        # What its points' extraction used: the map's skipped channels
                        # and the weighting each matched point's inversion recorded.
                        fit_inputs=_recorded_fit_inputs(
                            n_skipped=map_res.skip_initial_channels,
                            weightings=self.mode_family_weightings(sample_id, fraction,
                                                                   fam.label)),
                        stamp_runs=row_stamp[0], stamp_digest=row_stamp[1]))
                elif map_res is not None:
                    # Retract ONLY when a map exists and the family genuinely
                    # failed to re-resolve against it. With NO cached map (a
                    # freshly loaded session), the persisted rows stand -- their
                    # provenance is the session, and "not re-derived yet" is not
                    # "stopped producing" (the rename follow-up must not eat them).
                    self.workspace.remove_sample_rh_row(
                        sample_id, 'mode_family', row_set)
                if map_res is not None:
                    # The family's row in the map's other line has no fit behind it now.
                    for other in dls_engine.RATE_LINES:
                        if other != line:
                            self.workspace.remove_sample_rh_row(
                                sample_id, 'mode_family',
                                mode_family_source_set(fam.label, fraction, other))
            self.results[('mode_family', sample_id, fraction)] = fits
            return fits

    def mode_map_states(self, sample_id: str,
                        fraction: Optional[str] = None) -> list:
        """The polarization states the (sample, fraction) map facets over,
        ordered VV, VH, unpolarized -- from the cached map when present, else
        the committed params through the one shared predicate. The GUI's facet
        combo reads THIS, never re-deriving the classification itself
        (invariant 5)."""
        res = self.results.get(('mode_map', sample_id, fraction))
        if res is not None:
            states = {p.polarization_state for p in res.points}
        else:
            states = set()
            for lm in self.workspace.sample_measurements(sample_id, 'dls'):
                if lm.committed_params.get('mw_fraction') != fraction:
                    continue
                states.add(_polarization_state(
                    lm.committed_params.get('analyzer_geometry')))
        return [s for s in ('VV', 'VH', None) if s in states]

    def mode_family_status(self, sample_id: str, fraction: Optional[str] = None):
        """{label: (n_picks, n_matched)} for the families panel -- how many of
        each family's picks currently land on a map point (metadata only, no
        fitting)."""
        map_res = self.results.get(('mode_map', sample_id, fraction))
        store = self.mode_picks.get((sample_id, fraction))
        out: Dict[str, tuple] = {}
        for fam in (store.families if store is not None else []):
            n_matched = (len(self._matched_mode_points(fam, map_res))
                         if map_res is not None else 0)
            out[fam.label] = (len(fam.picks), n_matched)
        return out

    def mode_amplitude_report(self, sample_id: str,
                              fraction: Optional[str] = None, **kw):
        """The fast/slow amplitude-vs-q report for the role-designated families.

        Needs exactly one family with role 'fast' and one with role 'slow'
        (set in the families panel); raises a clear message otherwise -- the
        report is DEFINED on that pair (Sedlák & Amis 1992a Fig. 4), so there
        is no default the program could honestly pick.
        """
        key = ('mode_amplitude', sample_id, fraction)
        with self._withdraw_on_refusal(key):
            map_res = self.results.get(('mode_map', sample_id, fraction))
            store = self.mode_picks.get((sample_id, fraction))
            if map_res is None or store is None:
                raise ValueError('Run the mode map first, then pick and '
                                 'role-designate a fast and a slow family.')
            fast = [f for f in store.families if f.role == 'fast']
            slow = [f for f in store.families if f.role == 'slow']
            if len(fast) != 1 or len(slow) != 1:
                raise ValueError(
                    'The amplitude report needs exactly one family designated '
                    '"fast" and one designated "slow" (set the roles in the '
                    'Families panel).')
            res = dls_engine.amplitude_vs_q(
                self._matched_mode_points(fast[0], map_res),
                self._matched_mode_points(slow[0], map_res), **kw)
            self.results[key] = res
            return res

    # ---- recorded mode sets + the Sedlak partition (mode-resolved SLS) ----
    # The DLS side OWNS mode definition; the SLS side consumes the recorded
    # snapshots read-only, never a live view (normative home:
    # RecordedModeSet's docstring). Per-mode static results
    # run LIVE on partitioned Rayleigh clones, never materialized as
    # workspace measurements (normative home: run_mode_static's docstring): a
    # per-mode "raw" measurement would be fabricated pseudo-raw and contaminate the
    # parent sample's fits.

    def set_mode_bounds(self, sample_id: str, fraction: Optional[str],
                        item_id: str, bounds_nm) -> None:
        """Store manual integration bounds for one run's distribution modes.

        Validated HERE, at user-input time, through the engine's own validator
        (one predicate home, so the check and the run cannot disagree), so
        `run_mode_map` can trust the store and a bad interval raises where the user
        can fix it.
        """
        pairs = dls_engine.validate_integration_bounds(bounds_nm)
        if not pairs:
            # An empty interval list means "no manual bounds": store nothing
            # rather than an empty list, which would otherwise steer the
            # extraction onto the manual path with zero intervals — no modes,
            # plus a manual-bounds caveat for a run that produced none.
            self.clear_mode_bounds(sample_id, fraction, item_id)
            return
        self.mode_picks_for(sample_id, fraction).manual_bounds[item_id] = pairs

    def clear_mode_bounds(self, sample_id: str, fraction: Optional[str],
                          item_id: str) -> None:
        store = self.mode_picks.get((sample_id, fraction))
        if store is not None:
            store.manual_bounds.pop(item_id, None)

    @staticmethod
    def validate_mode_bounds(bounds_nm) -> list:
        """Validate one row's intervals WITHOUT storing anything — the bounds
        dialog's phase-1 check, so a later row's error cannot leave earlier
        rows silently committed.
        Same single predicate home as `set_mode_bounds`."""
        return dls_engine.validate_integration_bounds(bounds_nm)

    def mode_bounds_for(self, sample_id: str,
                        fraction: Optional[str] = None) -> Dict[str, list]:
        """The stored manual bounds, item_id -> [(lo, hi), ...] (a copy)."""
        store = self.mode_picks.get((sample_id, fraction))
        if store is None:
            return {}
        return {iid: [tuple(b) for b in bs]
                for iid, bs in store.manual_bounds.items()}

    def mode_set_readiness(self, sample_id: str,
                           fraction: Optional[str] = None) -> Dict[str, Any]:
        """Whether 'Record mode set' can act, with the reason CODE when not
        ('no_map' | 'no_families' | 'no_matches'); prose is the GUI's."""
        map_res = self.results.get(('mode_map', sample_id, fraction))
        if map_res is None:
            return {'ok': False, 'reason_code': 'no_map'}
        store = self.mode_picks.get((sample_id, fraction))
        fams = [f for f in (store.families if store is not None else [])
                if not f.is_empty()]
        if not fams:
            return {'ok': False, 'reason_code': 'no_families'}
        if not any(self._matched_mode_points(f, map_res) for f in fams):
            return {'ok': False, 'reason_code': 'no_matches'}
        return {'ok': True, 'reason_code': None}

    def mode_set_bounds_defaults(self, sample_id: str,
                                 fraction: Optional[str] = None) -> Dict[str, list]:
        """item_id -> the cached map's automatic lobe bounds for that run
        (fast->slow order), the record dialog's numeric-bounds pre-fill.
        Runs whose points carry no bounds (parametric source) are omitted."""
        map_res = self.results.get(('mode_map', sample_id, fraction))
        out: Dict[str, list] = {}
        for p in (map_res.points if map_res is not None else ()):
            # 'auto' EXACTLY, never truthiness: a run mapped with manual
            # bounds would otherwise echo the user's own choice back
            # mislabeled as the automatic split.
            if p.bounds_source == 'auto' and math.isfinite(p.bounds_lo_rh_nm):
                out.setdefault(p.item_id, []).append(
                    (p.bounds_lo_rh_nm, p.bounds_hi_rh_nm))
        return out

    def record_mode_set(self, sample_id: str, fraction: Optional[str] = None,
                        *, include_labels=None,
                        label: Optional[str] = None) -> RecordedModeSet:
        """Snapshot the current picked mode families into a RecordedModeSet.

        Copies VALUES off the cached map (amplitudes, decay rates, alpha,
        the residual weighting and what it read, bounds, the leading lag channels the
        map's runs were extracted without) plus each source run's
        committed concentration -- so the set is
        self-contained and a later re-fit cannot re-aim it. Refusals (rule-1
        backstop, mirroring the family-fit ones): no cached map; no non-empty
        picked family with matched points; included families bound to
        DIFFERENT polarization states (one decomposition = one scattering
        channel). Always appends a NEW entry -- re-recording never replaces
        (the snapshot ruling); duplicate labels get a ' (2)' suffix.
        """
        map_res = self.results.get(('mode_map', sample_id, fraction))
        if map_res is None:
            raise ValueError('Run the mode map first — a mode set records '
                             'what the map currently shows.')
        store = self.mode_picks.get((sample_id, fraction))
        fams = list(store.families) if store is not None else []
        if include_labels is not None:
            unknown = [x for x in include_labels
                       if not any(f.label == x for f in fams)]
            if unknown:
                raise ValueError(f'No mode family named {unknown[0]!r}.')
            fams = [f for f in fams if f.label in include_labels]
        notes: List[Note] = []
        modes: List[RecordedMode] = []
        states: set = set()
        n_no_conc = 0
        for fam in fams:
            matched = self._matched_mode_points(fam, map_res)
            if not matched:
                if not fam.is_empty():
                    notes.append(Note('family_not_recorded', (), {'label': fam.label}))
                continue
            states |= {p.polarization_state for p in matched}
            pts = []
            for p in sorted(matched, key=lambda p: (p.angle_deg, -p.gamma_s_inv)):
                lm = self.workspace.measurements.get(p.item_id)
                conc = (lm.committed_params.get('concentration_g_per_mL')
                        if lm is not None else None)
                if conc is None:
                    n_no_conc += 1
                pts.append(RecordedModePoint(
                    angle_deg=p.angle_deg, gamma_s_inv=p.gamma_s_inv,
                    amplitude_fraction=p.amplitude_fraction,
                    concentration_g_per_mL=conc, item_id=p.item_id,
                    low_amplitude=p.low_amplitude,
                    amplitude_floor=p.amplitude_floor,
                    decay_incomplete=p.decay_incomplete,
                    decay_completeness=p.decay_completeness,
                    min_decay_completeness=p.min_decay_completeness,
                    grid_end=p.grid_end,
                    alpha=p.alpha,
                    alpha_selection_method=p.alpha_selection_method,
                    gcv_gamma=p.gcv_gamma,
                    rh_min_nm=p.rh_min_nm, rh_max_nm=p.rh_max_nm,
                    n_grid=p.n_grid,
                    weighting=p.weighting,
                    sample_time_provenance=p.sample_time_provenance,
                    run_duration_form=p.run_duration_form,
                    bounds_lo_rh_nm=p.bounds_lo_rh_nm,
                    bounds_hi_rh_nm=p.bounds_hi_rh_nm,
                    bounds_source=p.bounds_source,
                    mean_gamma_s_inv=p.mean_gamma_s_inv,
                    mean_rh_nm=p.mean_rh_nm,
                    # The map's own record, never Settings now: Settings can have
                    # moved since the map ran, with no re-run.
                    skip_initial_channels=map_res.skip_initial_channels))
            modes.append(RecordedMode(label=fam.label, role=fam.role,
                                      points=tuple(pts)))
        if not modes:
            raise ValueError('No picked family currently matches a map point; '
                             'there is nothing to record.')
        if len(states) > 1:
            named = ', '.join(sorted(s if s else 'untagged' for s in states))
            raise ValueError(
                f'The picked families span mixed polarization states '
                f'({named}); one mode set records ONE decomposition, and a '
                f'decomposition belongs to one scattering channel.')
        if n_no_conc:
            # Such points cannot join a per-concentration partition until a
            # concentration is set and the set re-recorded.
            notes.append(Note('points_without_concentration', (), {'n': n_no_conc}))
        # A map extracted on the Correlogram tab's region says so in its notes; the set
        # records those notes too, so a partition built from it can still tell which
        # window and baseline its amplitudes came from. Found by their codes.
        notes.extend(n for code in REGION_NOTE_CODES for n in find_notes(map_res, code))
        existing = self.mode_sets.setdefault((sample_id, fraction), [])
        base = label or f'Mode set {len(existing) + 1}'
        final = base
        n = 2
        while any(s.label == final for s in existing):
            final = f'{base} ({n})'
            n += 1
        rset = RecordedModeSet(
            set_id=self.workspace.new_item_id('ms'), label=final,
            source_method=map_res.source_method,
            polarization_state=next(iter(states)),
            # Stamped HERE, the side-effect layer -- analysis code stays
            # clock-free (tests construct RecordedModeSet with a fixed string).
            recorded=datetime.now().astimezone().isoformat(timespec='seconds'),
            modes=tuple(modes), notes=tuple(notes))
        existing.append(rset)
        return rset

    def mode_sets_for(self, sample_id: str,
                      fraction: Optional[str] = None) -> List[RecordedModeSet]:
        """The recorded mode sets, read-only (a copy of the list; the entries
        are frozen)."""
        return list(self.mode_sets.get((sample_id, fraction), []))

    def _mode_set(self, sample_id: str, fraction: Optional[str],
                  set_id: str) -> RecordedModeSet:
        for s in self.mode_sets.get((sample_id, fraction), []):
            if s.set_id == set_id:
                return s
        raise ValueError(f'No recorded mode set {set_id!r} on this sample.')

    def remove_mode_set(self, sample_id: str, fraction: Optional[str],
                        set_id: str) -> None:
        """Remove one recorded set (an explicit user act, confirmed by the
        GUI) and its cached partition/static results."""
        sets = self.mode_sets.get((sample_id, fraction), [])
        self.mode_sets[(sample_id, fraction)] = [
            s for s in sets if s.set_id != set_id]
        if not self.mode_sets[(sample_id, fraction)]:
            del self.mode_sets[(sample_id, fraction)]
        self._store.drop_where(lambda k: isinstance(k, tuple) and set_id in k)

    def rename_mode_set(self, sample_id: str, fraction: Optional[str],
                        set_id: str, new_label: str) -> None:
        """Relabel a recorded set (frozen -> replace the entry). Cached
        partition results are dropped: their provenance strings carry the
        label, and a stale label inside a Comments cell is a wrong record."""
        sets = self.mode_sets.get((sample_id, fraction), [])
        for i, s in enumerate(sets):
            if s.set_id == set_id:
                sets[i] = replace(s, label=new_label)
                self._store.drop_where(lambda k: isinstance(k, tuple) and set_id in k)
                return
        raise ValueError(f'No recorded mode set {set_id!r} on this sample.')

    def mode_set_alpha_summary(self, sample_id: str, fraction: Optional[str],
                               set_id: str) -> str:
        """The one-line alpha summary of a recorded set ('' for non-CONTIN
        sources) -- THE one computation behind both the sets-table Method cell
        and the exported provenance, so the two surfaces cannot drift (the
        GUI's own copy already omitted the selection method).

        'gcv' names a family, so a GCV point's gamma is named beside the token
        (`alpha = 0.17, gcv, gamma=1 (classical)`), in the distribution
        export's one spelling (`exporter.gcv_gamma_tag`); a record written
        before gamma existed says `gcv` alone -- it names no gamma."""
        s = self._mode_set(sample_id, fraction, set_id)
        alphas = {(p.alpha, p.alpha_selection_method, p.gcv_gamma)
                  for m in s.modes for p in m.points if p.alpha is not None}
        if not alphas:
            return ''

        def selector(meth: str, gamma) -> str:
            if meth == 'gcv' and gamma is not None:
                return f'{meth}, {exporter.gcv_gamma_tag(gamma)}'
            return meth

        if len(alphas) == 1:
            a, meth, gamma = next(iter(alphas))
            return (f'alpha = {a:g}, {selector(meth, gamma)}' if meth
                    else f'alpha = {a:g}')
        meths = {selector(meth, gamma) for _a, meth, gamma in alphas if meth}
        return (f'alpha per run, {"/".join(sorted(meths))}'
                if meths else 'alpha per run')

    def mode_set_grid_summary(self, sample_id: str, fraction: Optional[str],
                              set_id: str) -> str:
        """The one-line size-grid summary of a recorded set ('' when no point
        carries one, i.e. the parametric source).

        The grid is a user setting, so two recordings of one sample can rest on
        different inversions; this names which. A COMPONENT of
        `mode_set_inversion_summary`, not a surface's own source -- consumers
        take the joined text from there, so a new component reaches every
        surface at once.
        """
        s = self._mode_set(sample_id, fraction, set_id)
        grids = {(p.rh_min_nm, p.rh_max_nm, p.n_grid)
                 for m in s.modes for p in m.points if p.n_grid}
        if not grids:
            return ''
        if len(grids) == 1:
            lo, hi, n = next(iter(grids))
            return f'Rh grid {lo:g}-{hi:g} nm, {n} pts'
        return 'Rh grid per run'

    def mode_set_weighting_summary(self, sample_id: str, fraction: Optional[str],
                                   set_id: str) -> str:
        """The one-line residual-weighting summary of a recorded set ('' when no
        point carries one, i.e. the parametric source).

        The weight is a user choice that moves the recovered distribution, the
        selected alpha and therefore every amplitude in the set -- the
        `se_estimator` obligation of invariant 8 clause A in another material --
        so the durable record says which form produced it. A COMPONENT of
        `mode_set_inversion_summary`, like the alpha and grid summaries: a
        consumer takes the joined text from there.

        The AXIS-DERIVED sample time is named here too, because the partition file takes
        a recorded set's provenance from this composed line: an amplitude weighted on an
        inferred quantity never travels unlabelled, the obligation
        `export._sample_time_comment` discharges for a
        per-fit file. Silent for the instrument's own sample times and for a form that
        read none.
        """
        s = self._mode_set(sample_id, fraction, set_id)
        points = [p for m in s.modes for p in m.points]
        forms = {p.weighting for p in points if p.weighting}
        if not forms:
            return ''
        text = (f'residual weighting: {next(iter(forms))}' if len(forms) == 1
                else f'residual weighting per run: {"/".join(sorted(forms))}')
        if any(p.sample_time_provenance == 'axis' for p in points):
            text += ' (sample time derived from the delay axis)'
        return text

    def mode_set_inversion_summary(self, sample_id: str,
                                   fraction: Optional[str], set_id: str) -> str:
        """How the recorded set's amplitudes were obtained, in one line --
        regularization, size grid, residual weighting and the leading lag channels
        its map skipped, '' where none applies (the parametric source with none
        skipped).

        THE one computation behind every surface that shows it: the sets-table
        Method cell and the exported provenance both read this rather than
        joining the components themselves. Joining at each surface is what let
        the grid reach the export and not the table, which is the drift the
        components' single home was supposed to prevent in the first place.
        """
        parts = (self.mode_set_alpha_summary(sample_id, fraction, set_id),
                 self.mode_set_grid_summary(sample_id, fraction, set_id),
                 self.mode_set_weighting_summary(sample_id, fraction, set_id),
                 self._mode_set_skip_summary(self._mode_set(sample_id, fraction, set_id)))
        return '; '.join(t for t in parts if t)

    @classmethod
    def _mode_set_skip_summary(cls, rset: RecordedModeSet) -> str:
        """The leading lag channels a recorded set's map skipped, as words, when they
        are a positive count; '' for 0 and for a record that names none. A COMPONENT
        of `mode_set_inversion_summary`, like the alpha, grid and weighting summaries:
        it moves every amplitude in the set whatever the source, the parametric one
        included."""
        n = cls._mode_set_skip_initial_channels(rset)
        return (f'{n} initial lag channel(s) skipped'
                if isinstance(n, int) and n > 0 else '')

    def _mode_set_state(self, sample_id: str, fraction: Optional[str]) -> tuple:
        """The recorded-set component of the SLS candidate memo key: identity +
        label per set (contents are frozen, so nothing else can move)."""
        return tuple((s.set_id, s.label)
                     for s in self.mode_sets.get((sample_id, fraction), []))

    @staticmethod
    def _mode_set_skip_initial_channels(rset: RecordedModeSet) -> Optional[int]:
        """The leading lag channels a recorded set's map was extracted without: the one
        value every point carries, None where the points disagree or name none, as a
        point saved before the field existed does. One rule for the inversion summary's
        words (`_mode_set_skip_summary`) and the value the partition carries to its
        file."""
        values = {p.skip_initial_channels for m in rset.modes for p in m.points}
        return next(iter(values)) if len(values) == 1 else None

    def mode_set_provenance(self, sample_id: str, fraction: Optional[str],
                            set_id: str) -> str:
        """The one-line provenance for a recorded set -- ONE computation behind the
        partition's provenance and its export Comments (the
        `derived_intensity_provenance` pattern); the sets table's Method cell reads
        its inner part, `mode_set_inversion_summary`. Dangling sources are counted
        live against the current workspace, so a deletion shows up without
        mutating the snapshot."""
        s = self._mode_set(sample_id, fraction, set_id)
        ids = {p.item_id for m in s.modes for p in m.points if p.item_id}
        n_removed = sum(1 for i in ids
                        if i not in self.workspace.measurements)
        inner = self.mode_set_inversion_summary(sample_id, fraction, set_id)
        alpha_txt = f' ({inner})' if inner else ''
        srcs = {p.bounds_source for m in s.modes for p in m.points
                if p.bounds_source}
        bounds_txt = ('' if not srcs else
                      f'; bounds: {"+".join(sorted(srcs))}')
        parts = [
            f"mode set '{s.label}': {s.source_method}{alpha_txt}{bounds_txt}",
            f'{len(ids)} source run(s)'
            + (f', {n_removed} removed' if n_removed else ''),
            f'recorded {s.recorded[:10]}' if s.recorded else '',
        ]
        return '; '.join(p for p in parts if p)

    def _partition_inputs(self, rset: RecordedModeSet, ckey) -> list:
        """A recorded set's modes at ONE concentration, as engine primitives."""
        modes = []
        for m in rset.modes:
            pts = [p for p in m.points
                   if p.concentration_g_per_mL is not None
                   and round_concentration_for_identity(
                       p.concentration_g_per_mL) == ckey]
            if not pts:
                continue
            modes.append(mode_partition.PartitionModeInput(
                label=m.label, role=m.role,
                angles_deg=tuple(p.angle_deg for p in pts),
                amplitude_fractions=tuple(p.amplitude_fraction for p in pts),
                # Each point's position (a distribution lobe's geometric mean, the node
                # on a record that predates it): the mode-separation ratio reads the same
                # Gamma as every other derived quantity of the point.
                gamma_s_inv=tuple(dls_engine.plotted_gamma_s_inv(p) for p in pts),
                item_ids=tuple(p.item_id for p in pts),
                low_amplitude=tuple(p.low_amplitude for p in pts),
                decay_incomplete=tuple(p.decay_incomplete for p in pts),
                grid_end=tuple(p.grid_end for p in pts),
                bounds_sources=tuple(p.bounds_source for p in pts)))
        return modes

    def _mode_point_ids(self, rset: RecordedModeSet, mode_label: str, ckey,
                        angles_deg) -> list:
        """Per-angle source run ids aligned with an SLS series' angles (''
        where no single recorded point matches) -- what licenses or withholds
        the amplitude-Guinier regression SE."""
        buckets: Dict[Any, list] = {}
        for m in rset.modes:
            if m.label != mode_label:
                continue
            for p in m.points:
                if (p.concentration_g_per_mL is not None
                        and round_concentration_for_identity(
                            p.concentration_g_per_mL) == ckey):
                    buckets.setdefault(
                        round_angle_for_identity(p.angle_deg),
                        []).append(p.item_id)
        return [(buckets[k][0]
                 if len(buckets.get(k, [])) == 1 else '')
                for k in (round_angle_for_identity(float(a))
                          for a in angles_deg)]

    def run_mode_partition(self, sample_id: str, set_id: str,
                           fraction: Optional[str] = None) -> Dict[float, Any]:
        """Partition, at each concentration the recorded set shares, the first masked
        Rayleigh series the fits read there (`_series_by_concentration`): {concentration:
        ModePartitionResult}.

        Synchronous by design (arithmetic over at most dozens of points -- the
        fast-ops rule) and recomputed on every call: the inputs are the live
        masked Rayleigh pipeline plus a frozen snapshot, so recomputing is
        cheaper than policing staleness. The latest result is stored for the
        GUI to fetch and plot, exactly like every other results entry.
        """
        key = ('mode_partition', sample_id, fraction, set_id)
        with self._withdraw_on_refusal(key):
            rset = self._mode_set(sample_id, fraction, set_id)
            by_c = self._series_by_concentration(sample_id, fraction)
            prov = self.mode_set_provenance(sample_id, fraction, set_id)
            skip = self._mode_set_skip_initial_channels(rset)
            out: Dict[float, Any] = {}
            # ONE partition per concentration identity, on the series
            # `_series_by_concentration` picks, the one `_rayleigh_at_concentration`
            # hands Debye, Guinier and single-angle, so the surfaces compute from one
            # series by construction; an unused repeat is recorded.
            for ckey, (r, repeats) in by_c.items():
                # A recorded mode point carries a concentration, so a series with none
                # pairs with no mode (`_partition_inputs`) and is never partitioned.
                if isinstance(ckey, SeriesId) or r.concentration_g_per_mL == 0:
                    continue
                modes = self._partition_inputs(rset, ckey)
                if not modes:
                    continue
                res = mode_partition.partition_rayleigh(
                    r, modes, provenance=prov,
                    closure_tol=mode_partition.DEFAULT_CLOSURE_TOL,
                    separation_ratio_min=mode_partition.DEFAULT_SEPARATION_RATIO_MIN,
                    skip_initial_channels=skip)
                if repeats:
                    res.notes = res.notes + (Note('repeat_series_unused'),)
                out[float(r.concentration_g_per_mL)] = res
            if not out:
                raise ValueError(
                    "No SLS series shares a concentration with the recorded mode "
                    "set — the partition needs an intensity series (loaded or "
                    "trace-derived) at a concentration the set's runs carry.")
            self.results[key] = out
            return out

    def run_mode_static(self, sample_id: str, set_id: str, mode_label: str,
                        method: str, fraction: Optional[str] = None,
                        concentration_g_per_mL: Optional[float] = None):
        """A static analysis of ONE mode's partitioned series.

        `method` is 'amplitude_guinier' (Sedlak Eq. 7 -- the sourced per-mode
        size), 'guinier' / 'debye' (single concentration), or 'zimm' / 'berry'
        (across >= 2 concentrations). Ordinary machinery on any user-selected
        mode, no opt-in gate (a per-mode fit computes and discloses; the doctrine's
        fenced rule-1 counter-example) -- the honesty load is the per-mode result's
        `mode_resolved` qualifier (`core.notes.qualifiers`, read off the typed field
        the partition's clones set), the partition's own notes copied onto it, the
        partition provenance in `derived_provenance`, and the fitters' own flags.

        Per-mode series are NEVER materialized as workspace measurements: the
        partition happens after solvent subtraction, so a per-mode "raw" measurement
        would store fabricated
        pseudo-raw intensities that re-subtract the blank and rescale wrongly
        on recalibration -- and a same-identity member would contaminate the
        parent sample's fits. Writes no value of its own into SampleResult either:
        a mode's Mw is not the sample's. An amplitude-Guinier Run refreshes a pick of
        that mode's Rg candidate (`_mode_guinier_rg_candidate`) and nothing else. The
        computation is `_mode_static_result`, which the partition export calls instead,
        so an export writes nothing onto the sample.
        """
        key = ('mode_static', sample_id, fraction, set_id, mode_label, method)
        with self._withdraw_on_refusal(key):
            res, one_c = self._mode_static_result(sample_id, set_id, mode_label, method,
                                                  fraction, concentration_g_per_mL)
            self.results[key] = res
            # A pick of this mode's amplitude Guinier at this concentration takes the
            # candidate the Rg builder lists for it and stays picked, the tier rule's Run
            # arm (`SampleResult`'s docstring); one the SLS value test refuses
            # (`_sls_run_value_usable`) refreshes the pick alone. Its key names the series
            # the partition read there, the one the fits read (`sls_series_read_at`).
            # A blankless fit is offered nowhere, so it refreshes nothing, as `run_zimm`.
            if (method == 'amplitude_guinier' and self._offers_cross_sample_candidates(
                    self.masked_rayleigh(sample_id, fraction))):
                cand = self._mode_guinier_rg_candidate(
                    self._mode_set(sample_id, fraction, set_id), mode_label,
                    round_concentration_for_identity(one_c),
                    self.sls_series_read_at(sample_id, fraction, one_c), one_c, res)
                self._write_run_value(
                    sample_id, fraction, 'rg', (cand.kind, cand.source_id),
                    lambda _r, tier: self.set_sample_rg(sample_id, cand, fraction,
                                                        explicit=tier == 'picked'),
                    usable=_sls_run_value_usable('rg', cand.value, cand, 'value'),
                    refresh_only=True)
            return res

    def _mode_static_result(self, sample_id: str, set_id: str, mode_label: str,
                            method: str, fraction: Optional[str] = None,
                            concentration_g_per_mL: Optional[float] = None
                            ) -> Tuple[Any, Optional[float]]:
        """THE computation of `run_mode_static`, which stores it and refreshes a pick,
        shared by the partition export (`export_mode_partition_csv`), which stores no fit
        and writes nothing onto the sample: (the per-mode result, the concentration a
        one-concentration fit read, None for one across concentrations). The partition it
        reads is `run_mode_partition`'s. A refusal raises, as the Run's does."""
        rset = self._mode_set(sample_id, fraction, set_id)
        parts = self.run_mode_partition(sample_id, set_id, fraction=fraction)
        per_c: Dict[float, Any] = {}
        for c, part in parts.items():
            for pm in part.per_mode:
                if pm.label == mode_label:
                    per_c[c] = pm.rayleigh
        if not per_c:
            raise ValueError(
                f'The recorded set has no mode named {mode_label!r} with a '
                f'matching SLS series.')
        est = self.settings.se_estimator

        def _one_concentration():
            if concentration_g_per_mL is not None:
                ckey = round_concentration_for_identity(concentration_g_per_mL)
                for c, clone in per_c.items():
                    if round_concentration_for_identity(c) == ckey:
                        return c, clone
                raise ValueError(
                    f'No partitioned series at '
                    f'{concentration_g_per_mL:g} g/mL for this mode.')
            if len(per_c) == 1:
                return next(iter(per_c.items()))
            cs = ', '.join(f'{c:g}' for c in sorted(per_c))
            raise ValueError(
                f'This mode has partitioned series at several concentrations '
                f'({cs} g/mL); pass concentration_g_per_mL to pick one.')

        def _partition_caveats(concs) -> tuple:
            """The partition-level validity notes of the concentration(s) this
            fit consumed — separation, closure, manual bounds, exclusions.
            They qualify the per-mode result itself, so they travel ON it
            (screen + the affected export columns), never only on the
            partition view. A copied Note is re-targeted to the whole fit: the
            partition attributes it was about are not the per-mode result's.
            The per-mode preconditions are not copied: the fit names its own
            mode's from the clone's counts and folds them into its verdicts, so
            no other mode's count rides a fit whose flags it does not fail."""
            seen: List[Note] = []
            for cc in concs:
                for n in parts[cc].notes:
                    if n.code in _PER_MODE_CODES:
                        continue
                    n = replace(n, about=())
                    if n not in seen:
                        seen.append(n)
            return tuple(seen)

        one_c: Optional[float] = None
        if method == 'amplitude_guinier':
            c, clone = _one_concentration()
            one_c = c
            ids = self._mode_point_ids(
                rset, mode_label, round_concentration_for_identity(c),
                clone.angles_deg)
            res = mode_partition.amplitude_guinier(
                clone.q2_nm2, clone.excess_rayleigh_cm_inv, angles_deg=clone.angles_deg,
                source_item_ids=ids, estimator=est,
                qrg_max_valid=self.settings.guinier_qrg_max,
                derived_provenance=clone.derived_provenance,
                # `amplitude_guinier` takes bare arrays, so the blank fact cannot ride
                # in with the data -- both callers fill it from the Rayleigh result the
                # amplitudes were partitioned out of. The default is True, so a MISSED
                # caller reports a typed-blank Rg as reliable and nothing goes red.
                blank_measured=bool(getattr(clone, 'blank_measured', True)),
                # The mode's per-mode counts, filled the same way for the same reason.
                mode_counts=getattr(clone, 'mode_counts', None))
            res.notes = res.notes + _partition_caveats([c])
        elif method in ('guinier', 'debye'):
            c, clone = _one_concentration()
            one_c = c
            if method == 'guinier':
                res = sls_engine.guinier_analysis(
                    clone, qrg_max_valid=self.settings.guinier_qrg_max,
                    estimator=est)
            else:
                res = sls_engine.debye_analysis(
                    clone, estimator=est,
                    qrg_max_valid=self.settings.guinier_qrg_max)
            res.notes = res.notes + _partition_caveats([c])
        elif method in ('zimm', 'berry'):
            clones = [per_c[c] for c in sorted(per_c)]
            n_conc = len({round_concentration_for_identity(c)
                          for c in per_c})
            if n_conc < 2:
                raise ValueError(
                    f'A per-mode {method.capitalize()} extrapolation needs '
                    f'partitioned series at >= 2 concentrations; this mode '
                    f'has {n_conc}. Use the amplitude Guinier or Debye/'
                    f'Guinier at one concentration.')
            res = sls_engine.zimm_analysis(
                clones, method=method, estimator=est,
                qrg_max_valid=self.settings.guinier_qrg_max)
            res.notes = res.notes + _partition_caveats(sorted(per_c))
        else:
            raise ValueError(
                f"method must be 'amplitude_guinier', 'guinier', 'debye', "
                f"'zimm' or 'berry', got {method!r}.")
        return res, one_c

    def mode_sets_index(self, sample_id: str) -> List[tuple]:
        """(fraction, RecordedModeSet) for every recorded set of this sample,
        across fractions -- what the SLS-side list shows (read-only; the GUI
        never walks the store itself, invariant 5)."""
        out: List[tuple] = []
        for (sid, frac), sets in self.mode_sets.items():
            if sid == sample_id:
                out.extend((frac, s) for s in sets)
        return out

    def mode_set_dangling_sources(self, sample_id: str,
                                  fraction: Optional[str],
                                  set_id: str) -> List[str]:
        """The recorded source runs that no longer exist (the set survives
        them -- the snapshot ruling; the list view shows the warning)."""
        s = self._mode_set(sample_id, fraction, set_id)
        ids = {p.item_id for m in s.modes for p in m.points if p.item_id}
        return sorted(i for i in ids if i not in self.workspace.measurements)

    @staticmethod
    def mode_point_gamma(point) -> float:
        """A mode-map point's plotted Gamma, its position (a distribution lobe's geometric
        mean), where the pick key is the node (`analysis.dls.modes.plotted_gamma_s_inv`).
        A thin wrapper so the Mode Map tab draws without importing the engine
        (invariant 5)."""
        return dls_engine.plotted_gamma_s_inv(point)

    # ---- mode-map family picks (the SLSMask pattern, value-keyed) ----
    def mode_picks_for(self, sample_id: str,
                       fraction: Optional[str] = None) -> ModeMapPicks:
        """The (sample, fraction) mode-map picks, created empty on first access, their
        `line` not set (None) until the user sets the map's switch (`mode_map_line`)."""
        store = self.mode_picks.get((sample_id, fraction))
        if store is None:
            store = self.mode_picks[(sample_id, fraction)] = ModeMapPicks()
        return store

    def mode_map_line(self, sample_id: str, fraction: Optional[str] = None) -> str:
        """The line of rates the (sample, fraction) map's families are fitted in now
        (`core.data_models.RATE_LINES`): the map's own (`ModeMapPicks.line`) once the user
        has set its switch, else the Settings seed as it is now
        (`SettingsState.dls_rate_line`), so a Settings change reaches a map the user has
        not set and never one they have. The one reading behind every family fit and the
        switch the Mode Map tab shows. Reads only: it creates no picks."""
        store = self.mode_picks.get((sample_id, fraction))
        if store is not None and store.line is not None:
            return store.line
        return self.settings.dls_rate_line

    def _mode_family_rows(self, sample_id: str,
                          fraction: Optional[str] = None) -> Dict[str, str]:
        """{row key: its line} for every row a fit of the (sample, fraction) map's families
        can write (`mode_family_source_set`): one per family the map holds in each line of
        rates (`core.data_models.RATE_LINES`). A family fit writes the rows of the line in
        force (`mode_map_line`), so a Mode Map Run rewrites those alone (`run_mode_map`),
        and a family pick's mark names the Run in its key's line while its key is one
        (`_CrossSample._pick_run_fields`). Reads only: it creates no picks."""
        store = self.mode_picks.get((sample_id, fraction))
        return {mode_family_source_set(fam.label, fraction, line): line
                for fam in (store.families if store is not None else [])
                for line in dls_engine.RATE_LINES}

    def add_mode_family(self, sample_id: str, fraction: Optional[str] = None,
                        label: Optional[str] = None) -> ModeFamilyPicks:
        """Create a new (empty) mode family; auto-labels 'family N' when unnamed.
        Labels must be unique per map -- they key the durable Table-2 rows, which a
        merge of samples matches by key (`Workspace.merge_samples`) -- and a label the
        fraction's Rh pick still names is not reused (`_label_a_pick_holds`)."""
        store = self.mode_picks_for(sample_id, fraction)
        if label is None:
            n = 1
            while (store.family(f'family {n}') is not None
                   or self._label_a_pick_holds(sample_id, fraction, f'family {n}')):
                n += 1
            label = f'family {n}'
        if store.family(label) is not None:
            raise ValueError(f'A mode family named {label!r} already exists '
                             f'on this map.')
        self._refuse_a_label_a_pick_holds(sample_id, fraction, label)
        fam = ModeFamilyPicks(label=label)
        store.families.append(fam)
        return fam

    def remove_mode_family(self, sample_id: str, fraction: Optional[str],
                           label: str) -> None:
        """Delete a family, its cached fit, and its durable Table-2 row."""
        store = self.mode_picks_for(sample_id, fraction)
        store.families = [f for f in store.families if f.label != label]
        fits = self.results.get(('mode_family', sample_id, fraction))
        if isinstance(fits, dict):
            fits.pop(label, None)
        self._store.drop(('mode_amplitude', sample_id, fraction))
        for line in dls_engine.RATE_LINES:          # its row in either line of the map
            self.workspace.remove_sample_rh_row(
                sample_id, 'mode_family', mode_family_source_set(label, fraction, line))

    def _label_a_pick_holds(self, sample_id: str, fraction: Optional[str],
                            label: str) -> bool:
        """Whether the fraction's Rh pick names the family `label`, in either line of the
        map (`mode_family_source_set`), while no family holds that label (a family removed
        since the pick). A family given the label would capture the pick: the next Mode
        Map Run in that line would refresh it to that family's Rh."""
        sample = self.workspace.samples.get(sample_id)
        r = sample.fraction_results.get(fraction) if sample is not None else None
        store = self.mode_picks.get((sample_id, fraction))     # read, never created
        return (r is not None
                and (store is None or store.family(label) is None)
                and any(result_key_matches(r, 'rh', 'dls_mode_family',
                                           mode_family_source_set(label, fraction, line))
                        for line in dls_engine.RATE_LINES))

    def _free_family_label(self, sample_id: str, fraction: Optional[str], label: str,
                           taken: AbstractSet[str]) -> str:
        """The first of `'{label} (2)'`, `'{label} (3)'`, ... that is not in `taken` and
        that the (sample, fraction) Rh pick does not hold as a removed family's name
        (`_label_a_pick_holds`), as Add's automatic label skips one: a label a family, or
        a pick's key, can take in place of `label` without landing on another family or
        on the pick."""
        n = 2
        while (f'{label} ({n})' in taken
               or self._label_a_pick_holds(sample_id, fraction, f'{label} ({n})')):
            n += 1
        return f'{label} ({n})'

    def _refuse_a_label_a_pick_holds(self, sample_id: str, fraction: Optional[str],
                                     label: str) -> None:
        """Refuse naming a family `label` while the Rh pick names a removed family of that
        label (`_label_a_pick_holds`)."""
        if self._label_a_pick_holds(sample_id, fraction, label):
            raise ValueError(
                f'The sample\'s picked Rh came from a removed mode family named {label!r}, '
                f'so a new family cannot take that name: pick the Rh again in '
                f'Cross-Sample, or give the family another name.')

    def rename_mode_family(self, sample_id: str, fraction: Optional[str],
                           old: str, new: str) -> None:
        """Rename a family; its durable rows are re-keyed now, and a sample Rh picked from
        it follows the rename, key and label (`_rekey_mode_family`)."""
        store = self.mode_picks_for(sample_id, fraction)
        fam = store.family(old)
        if fam is None:
            raise ValueError(f'No mode family named {old!r}.')
        if new == old:
            return
        if store.family(new) is not None:
            raise ValueError(f'A mode family named {new!r} already exists '
                             f'on this map.')
        self._refuse_a_label_a_pick_holds(sample_id, fraction, new)
        fam.label = new
        fits = self.results.get(('mode_family', sample_id, fraction))
        if isinstance(fits, dict) and old in fits:
            fits[new] = fits.pop(old)
        self._store.drop(('mode_amplitude', sample_id, fraction))
        self._rekey_mode_family(sample_id, fraction, old, new)

    def _rekey_mode_family(self, sample_id: str, fraction: Optional[str], old: str,
                           new: str, rows: Optional[Dict[str, SampleRhRow]] = None, *,
                           pick: bool = True) -> None:
        """File the records of the (sample, fraction) family labelled `old` under `new`, in
        either line of the map: each of its durable Table-2 rows, From text included, and,
        with `pick`, a sample Rh that names the family, key and label.

        `rows` holds the rows to file, by the source set they hold under `old`; None reads
        them off the sample. A merge passes the source sample's, read before the workspace
        merge moved each onto the kept sample under the old label or dropped it beside the
        kept sample's own row of that key: a moved row leaves its old key, and a dropped
        one is filed anew, while the kept sample's own row stays where it is."""
        # RE-KEY the durable row, never just remove it: after a session load
        # the rows exist while the map cache does not, so "the next fit run
        # re-writes it" is false and the persisted Rh (and its candidate)
        # would silently vanish. In either line of the map, each keeping its own.
        sample = self.workspace.samples.get(sample_id)
        r = (sample.fraction_results.get(fraction)
             if pick and sample is not None else None)
        for line in dls_engine.RATE_LINES:
            old_set = mode_family_source_set(old, fraction, line)
            new_set = mode_family_source_set(new, fraction, line)
            if rows is None:
                row = self.workspace.remove_sample_rh_row(sample_id, 'mode_family', old_set)
            else:
                row = rows.get(old_set)
                if row is not None and row.sample_id == sample_id:
                    self.workspace.remove_sample_rh_row(sample_id, 'mode_family', old_set)
            if row is not None:
                row.sample_id = sample_id
                row.source_set = new_set
                row.from_label = row.from_label.replace(
                    f'Mode map: {old} ', f'Mode map: {new} ', 1)
                self.workspace.upsert_sample_rh_row(row)
            # A sample Rh picked from the family follows it, as its row does: left on the
            # old name it matches no row, so Cross-Sample loses its mark and the next Run
            # cannot refresh it.
            if r is not None and result_key_matches(r, 'rh', 'dls_mode_family', old_set):
                set_result_key(r, 'rh', 'dls_mode_family', new_set)
                if r.rh_label:
                    r.rh_label = r.rh_label.replace(f'Mode map: {old} ',
                                                    f'Mode map: {new} ', 1)

    def set_mode_family_role(self, sample_id: str, fraction: Optional[str],
                             label: str, role: str) -> None:
        """Designate a family 'fast' or 'slow' for the amplitude report ('' clears).
        At most one family holds each role: assigning it clears the previous
        holder (a display designation, not data -- deterministic, visible in
        the panel)."""
        if role not in ('', 'fast', 'slow'):
            raise ValueError(f"role must be '', 'fast' or 'slow', got {role!r}.")
        store = self.mode_picks_for(sample_id, fraction)
        fam = store.family(label)
        if fam is None:
            raise ValueError(f'No mode family named {label!r}.')
        if role:
            for other in store.families:
                if other is not fam and other.role == role:
                    other.role = ''
        fam.role = role
        self._store.drop(('mode_amplitude', sample_id, fraction))

    def toggle_mode_pick(self, sample_id: str, fraction: Optional[str],
                         label: str, angle_deg: float,
                         gamma_s_inv: float,
                         polarization_state: Optional[str] = None) -> str:
        """Toggle a map point's membership in the named family, by VALUE.

        Returns what happened ('added' | 'removed' | 'moved') so the GUI can
        disclose a cross-family move in its status line. A family is bound to
        one polarization state at its first pick (the map facets by state, so
        a cross-state pick is unreachable from the GUI; this is the structural
        backstop -- a clear refusal, the partition rule).
        """
        store = self.mode_picks_for(sample_id, fraction)
        fam = store.family(label)
        if fam is None:
            raise ValueError(f'No mode family named {label!r}.')
        key = (float(angle_deg), float(gamma_s_inv))
        if fam.has_pick(*key):
            fam.picks = {p for p in fam.picks
                         if not (_close(key[0], p[0]) and _close(key[1], p[1]))}
            if fam.is_empty():
                fam.polarization_state = None      # unbound once empty
                fam.bound = False
            return 'removed'
        # Armed on the explicit `bound` flag, not on `is not None`: None is a
        # real member (the unpolarized class), and the None-bound family must
        # refuse a VV/VH pick exactly as a VV-bound one refuses VH.
        if fam.bound and polarization_state != fam.polarization_state:
            held = fam.polarization_state or 'unpolarized'
            offered = polarization_state or 'unpolarized'
            raise ValueError(
                f'Mode family {fam.label!r} holds {held} modes; a '
                f'{offered} mode cannot '
                f'join it — polarizations are never pooled into one fit.')
        moved = False
        for other in store.families:
            if other is not fam and other.has_pick(*key):
                other.picks = {p for p in other.picks
                               if not (_close(key[0], p[0])
                                       and _close(key[1], p[1]))}
                if other.is_empty():
                    other.polarization_state = None
                    other.bound = False
                moved = True
        fam.picks.add(key)
        if not fam.bound:
            fam.polarization_state = polarization_state
            fam.bound = True
        # A pick mutation stales any cached amplitude report; the export
        # recomputes, this keeps the cache honest too.
        self._store.drop(('mode_amplitude', sample_id, fraction))
        return 'moved' if moved else 'added'
