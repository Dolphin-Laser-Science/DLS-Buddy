"""
app/controller_exports.py
=========================

The controller's result exports: each method passes a result, with the source record
and provenance its file carries, to a writer of `exporting.export` (Origin-compatible
CSV); the result is the one a tab displays, or, where a cached copy could disagree with
the file, one recomputed from the controller's stores at export.

`_Exports` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from core.notes import Note, find_notes, pm_basis_text, render
from core.naming import measurement_name, replicate_record_text, source_file_name
from core.data_models import round_concentration_for_identity
from core.workspace import (POOLED_LINE_KINDS, RESULT_VALUE_FIELDS, pooled_rh_key,
                            replicate_rh_key, replicate_source_method, replicate_source_set,
                            result_key_matches)
from app.analysis_region import INVERSION_METHODS, PARAMETRIC_METHODS
from app.cross_sample import ScalingData
from app.result_notes import _row_flag_text
from analysis import form_factor as ff
from analysis import trace_analysis as trace_engine
from exporting import export as exporter
from app.controller_traces import _TRACE_OUTLIER_K, _TRACE_BLOCKVAR_THRESHOLD
from app.controller_dls import _FIT_INPUT_FIELDS
from app.controller_cross_sample import _SIBLING_MARK


# THE single source for which trace diagnostics can export their own data, and
# what each is called. The Traces tab seeds its Diagnostic combo from this rather
# than restating the names, so a view can never appear on the tab with no export
# behind it -- the same one-source discipline `_TRACE_OUTLIER_K`, imported above, follows.
# Insertion order is the order the combo offers them; 'running_average' is
# exported but is an overlay rather than a combo entry, so it comes last.
TRACE_DIAGNOSTIC_VIEWS = {
    'histogram': 'Count-rate histogram',
    'block_variance': 'Block variance',
    'allan': 'Allan deviation',
    'psd': 'Power spectral density',
    'periodogram': 'Periodogram + false alarm',
    'running_average': 'Running average',
}

# The subset the Diagnostic combo offers as sub-plots (running average is drawn
# as an overlay on the main trace axes instead).
TRACE_DIAGNOSTIC_PLOT_VIEWS = tuple(
    k for k in TRACE_DIAGNOSTIC_VIEWS if k != 'running_average')

#: The DLS Summary's `Rh kind` of an Rh, by the fit method behind it: the class invariant 7
#: keeps apart, in the export's words (`exporting.export.RH_KIND_WORDS`). Built from the
#: method rosters, the cumulant apart from the other parametric fits, so a method added to
#: either roster takes its class here without a second list.
_RH_KIND_OF_METHOD: Dict[str, str] = {
    **{m: exporter.RH_KIND_EXPONENTIAL for m in PARAMETRIC_METHODS},
    'cumulant': exporter.RH_KIND_CUMULANT,
    **{m: exporter.RH_KIND_DISTRIBUTION for m in INVERSION_METHODS}}

#: The source of the decay rates a pooled line (Γ vs q², D vs c) reads where its run is not
#: held to say (a reopened session holds the row and not the run): the cumulant, the one
#: source a pooled Run from the window fits, since the window offers no other.
_POOLED_GAMMA_SOURCE = 'cumulant'


class _Exports:
    """`Controller`'s result exports: a mixin with no `__init__` and no state of its own."""

    def export_mode_partition_csv(self, sample_id: str,
                                  fraction: Optional[str], set_id: str,
                                  file_path: str, *,
                                  concentration_g_per_mL: Optional[float] = None,
                                  ) -> str:
        """Export one concentration's partition, with an amplitude-Guinier fit
        for every mode that yields one -- RECOMPUTED at export time so nothing
        cached can disagree with the file (the export_mode_map discipline). Each fit is
        the Run's computation (`_mode_static_result`), never the Run, so the export
        stores no fit and writes nothing onto the sample."""
        parts = self.run_mode_partition(sample_id, set_id, fraction=fraction)
        if concentration_g_per_mL is not None:
            ckey = round_concentration_for_identity(concentration_g_per_mL)
            match = [c for c in parts
                     if round_concentration_for_identity(c) == ckey]
            if not match:
                raise ValueError(
                    f'No partitioned series at '
                    f'{concentration_g_per_mL:g} g/mL.')
            c = match[0]
        elif len(parts) == 1:
            c = next(iter(parts))
        else:
            cs = ', '.join(f'{x:g}' for x in sorted(parts))
            raise ValueError(
                f'Several concentrations are partitioned ({cs} g/mL); pass '
                f'concentration_g_per_mL to pick one for the file.')
        part = parts[c]
        fits: Dict[str, Any] = {}
        for pm in part.per_mode:
            try:
                fits[pm.label], _c = self._mode_static_result(
                    sample_id, set_id, pm.label, 'amplitude_guinier',
                    fraction=fraction, concentration_g_per_mL=c)
            except ValueError:
                pass                       # no usable fit for this mode
        return exporter.export_mode_partition(part, fits, file_path)

    # ----------------------------------------------------------------------
    # Result export (Origin-compatible CSV). The GUI passes the result object it
    # is displaying; the controller is the only caller of the export writers. These
    # are thin wrappers so the widgets never call a writer directly; the GUI's own
    # imports from `exporting/` are pure helpers that write no file.
    # ----------------------------------------------------------------------
    def _export_source_record(self, item_id: Optional[str]) -> Tuple[str, str]:
        """`(Source file cell, Comments note)` for a one-measurement export.

        The workspace is the only place a measurement's provenance lives -- the
        engine object the exporters receive is built from the committed parameters
        alone -- so this is where it is read, once, for every such export.

        A loaded measurement gives its bare file name and no note. A measurement
        with no file of its own gives an empty cell: a REPLICATE AVERAGE then names
        its contributors in the note (it is a many-source export by the column's
        rule, and the note is the export's only record of what went into it, so the
        list is complete rather than capped), and anything else says so plainly. An
        id the workspace no longer holds yields no cell rather than an error: an
        export already in flight must not fail over a name.
        """
        lm = self.workspace.measurements.get(item_id) if item_id else None
        if lm is None:
            return '', ''
        name = source_file_name(lm)
        if name:
            return name, ''
        sources = list(getattr(lm, 'derived_from', None) or [])
        if getattr(lm, 'derived_kind', None) == 'replicate_average' and sources:
            note = Note('averaged_from', (), {
                'n': len(sources),
                'sources': tuple(measurement_name(self.workspace.measurements[s])
                                 if s in self.workspace.measurements else s
                                 for s in sources)})
            record = replicate_record_text(lm, self.current_run_name)
            return '', (render(note, surface='export')
                        + (f' · {record}' if record else ''))
        return '', ''

    def export_correlogram_fit(self, item_id: str, result, file_path: str) -> str:
        """Export a parametric DLS fit (cumulant / single / double / KWW), a depolarized
        run's sizes labelled as on its tab (`dls_measurement_polarization`)."""
        m = self.workspace.build(item_id)
        source_file, source_note = self._export_source_record(item_id)
        return exporter.export_correlogram_fit(
            m, result, file_path, source_file=source_file, source_note=source_note,
            polarization_state=self.dls_measurement_polarization(item_id))

    def export_distribution(self, result, file_path: str, axis: str = 'rh', *,
                            item_id: Optional[str] = None) -> str:
        """Export an NNLS / CONTIN / lognormal distribution. Accepts a ContinResult
        (the exporter reads how α was chosen and the sweep-edge note off it) or a
        bare DistributionResult; the result is passed through unflattened. A depolarized
        run's sizes are labelled as on its tab (`dls_measurement_polarization`)."""
        source_file, source_note = self._export_source_record(item_id)
        return exporter.export_distribution(
            result, file_path, axis=axis,
            source_file=source_file, source_note=source_note,
            polarization_state=(self.dls_measurement_polarization(item_id)
                                if item_id is not None else None))

    def export_lcurve(self, result, file_path: str, *,
                      item_id: Optional[str] = None) -> str:
        """Export a CONTIN alpha-selection sweep. Accepts a ContinResult or a bare
        LCurveResult and hands the RESULT through: the exporter unwraps the sweep itself
        and reads the gamma off the ContinResult, which the bare sweep does not carry."""
        source_file, source_note = self._export_source_record(item_id)
        return exporter.export_lcurve(result, file_path, source_file=source_file,
                                      source_note=source_note)

    def export_gamma_q2(self, result, file_path: str, *,
                        polarization_state: Optional[str] = None) -> str:
        """`polarization_state` is the line's runs' (`dls_run_polarization`), so a line
        through depolarized rates says so in the file as on its tab."""
        return exporter.export_gamma_q2(result, file_path, run_name=self.current_run_name,
                                        polarization_state=polarization_state)

    def export_mode_map(self, sample_id: str, fraction: Optional[str],
                        file_path: str) -> str:
        """Export the cached mode map + per-family fits + amplitude report.

        Assembled from the controller's own stores (the exporter is pure):
        per-point family labels come from the picks by the same value match
        the fits use, so the Family column can never disagree with the fit."""
        map_res = self.results.get(('mode_map', sample_id, fraction))
        if map_res is None:
            raise ValueError('Run the mode map before exporting it.')
        fits = self.results.get(('mode_family', sample_id, fraction)) or {}
        fits = {label: f for label, f in fits.items() if f is not None}
        # The amplitude block is RECOMPUTED from the current picks/roles at
        # export time, never read from the view's cache -- no mutation
        # invalidated that cache, so it could disagree with the other blocks
        # in the same file. No
        # role pair -> no block, exactly as the view behaves.
        try:
            amplitude = self.mode_amplitude_report(sample_id, fraction)
        except ValueError:
            amplitude = None
        store = self.mode_picks.get((sample_id, fraction))
        fams = []
        for p in map_res.points:
            label = ''
            for fam in (store.families if store is not None else []):
                # The same state-EQUALITY match the fits use, never an `is None`
                # wildcard: None is a real state (the unpolarized class), not "any".
                if (fam.bound
                        and p.polarization_state == fam.polarization_state
                        and fam.has_pick(p.angle_deg, p.gamma_s_inv)):
                    label = fam.label
                    break
            fams.append(label)
        family_states = {f.label: f.polarization_state
                         for f in (store.families if store is not None else [])}
        return exporter.export_mode_map(map_res, fits, amplitude, file_path,
                                        point_families=fams,
                                        family_states=family_states,
                                        run_name=self.current_run_name)

    def _trace_provenance(self, lt) -> Tuple[str, str]:
        """Where a stored trace came from, and what was committed alongside it.

        Shared by every trace exporter so the two cannot describe the same trace
        differently -- the raw (t, cps) export and the windowed-Hampel
        decomposition carry identical provenance because they read it here.
        """
        bits = []
        if lt.sample_label:
            bits.append(str(lt.sample_label))
        if lt.source_path:
            bits.append(f'from {os.path.basename(lt.source_path)}')
        if lt.measurement_id and lt.measurement_id in self.workspace.measurements:
            label = self.workspace.measurements[lt.measurement_id].committed_params.get(
                'label') or lt.measurement_id
            bits.append(f'linked to {label}')
        else:
            bits.append('standalone')
        disclosure = ''
        if lt.measurement_id:
            status = self.mean_count_rate_status(lt.measurement_id)
            if status['value'] is not None:
                origin = status['source'] or 'unrecorded'
                # A 'trace:*' tag on a measurement with no trace linked NOW is
                # history, not a live provenance -- say which, or the comment reads
                # as a claim about a link the session no longer has.
                if status['trace_id'] is None and origin.startswith('trace'):
                    origin = f'{origin}, from a trace no longer linked'
                disclosure = (f"committed mean count rate "
                              f"{status['value']:.6g} cps (source: {origin})")
                if status['note']:
                    disclosure = f'{disclosure}; {status["note"]}'
        return '; '.join(bits), disclosure

    def export_trace(self, trace_id: str, file_path: str) -> str:
        """Export one stored count-rate trace as Origin-style (t, cps) columns."""
        lt = self.workspace.traces[trace_id]
        provenance, disclosure = self._trace_provenance(lt)
        return exporter.export_intensity_trace(
            lt.build(), file_path,
            provenance=provenance, disclosure=disclosure)

    def export_trace_windowed_hampel(self, trace_id: str, file_path: str, *,
                                     k: Optional[float] = None,
                                     window_pts: Optional[int] = None,
                                     max_window_pts: Optional[int] = None) -> str:
        """Export the windowed-Hampel decomposition of one stored trace.

        Both envelopes are computed so the file records what each said: the
        local decomposition as columns, the global band's parameters beside
        them. They share k, so a reader comparing the two is comparing windows
        and not settings. `max_window_pts=None` leaves the engine's default cap.
        """
        lt = self.workspace.traces[trace_id]
        provenance, disclosure = self._trace_provenance(lt)
        trace = lt.build()
        if k is None:
            k = _TRACE_OUTLIER_K
        cap = {} if max_window_pts is None else {'max_window_pts': max_window_pts}
        result = trace_engine.flag_outliers_windowed(trace, k=k,
                                                     window_pts=window_pts, **cap)
        return exporter.export_windowed_hampel(
            result, trace, file_path, provenance=provenance,
            disclosure=disclosure,
            global_flags=trace_engine.flag_outliers(trace, k=k))

    def export_trace_diagnostic(self, trace_id: str, view: str, file_path: str,
                                **kw) -> str:
        """Export one trace diagnostic's own data, Origin-style.

        Dispatched by view name so the GUI's "export what is on screen" button
        has exactly one call site, and so a view added to the tab without an
        export raises here instead of silently writing the wrong file. Recomputes
        from the stored trace rather than taking the GUI's memoized result,
        matching `export_trace_windowed_hampel`.
        """
        lt = self.workspace.traces[trace_id]
        provenance, disclosure = self._trace_provenance(lt)
        trace = lt.build()
        if view == 'histogram':
            result = trace_engine.fit_count_rate_histogram(trace, **kw)
            writer = exporter.export_count_rate_histogram
        elif view == 'block_variance':
            kw.setdefault('correlation_threshold', _TRACE_BLOCKVAR_THRESHOLD)
            result = trace_engine.block_variance(trace, **kw)
            writer = exporter.export_block_variance
        elif view == 'allan':
            kw.setdefault('correlation_threshold', _TRACE_BLOCKVAR_THRESHOLD)
            result = trace_engine.block_variance(trace, **kw)
            writer = exporter.export_allan_deviation
        elif view == 'psd':
            result = trace_engine.welch_psd(trace, **kw)
            writer = exporter.export_welch_psd
        elif view == 'periodogram':
            # A verdict of None (no SE ratio, so the check did not run) passes through:
            # the engine reads it as False and leaves the white-noise null unmarked.
            kw.setdefault(
                'correlations_detected',
                trace_engine.block_variance(
                    trace,
                    correlation_threshold=_TRACE_BLOCKVAR_THRESHOLD,
                ).correlations_detected)
            result = trace_engine.periodogram_false_alarm(trace, **kw)
            writer = exporter.export_periodogram
        elif view == 'running_average':
            # `running_average` demands an explicit width, so "auto" is resolved
            # here -- through the engine's rule, not a second copy of it.
            if kw.get('window_s') is None and kw.get('window_points') is None:
                kw['window_points'] = trace_engine.resolve_running_average_window(
                    len(trace.count_rates_cps))
            result = trace_engine.running_average(trace, **kw)
            writer = exporter.export_running_average
        else:
            raise ValueError(
                f"Unknown trace diagnostic {view!r}; expected one of "
                f"{sorted(TRACE_DIAGNOSTIC_VIEWS)}."
            )
        return writer(result, file_path, provenance=provenance,
                      disclosure=disclosure)

    def export_dls_summary(self, file_path: str,
                           ticked_only_ids: Optional[List[str]] = None) -> str:
        """Export the DLS Summary store as ONE long/tidy CSV: one row per result
        or distribution peak (NOT the wide on-screen shape), with separate numeric
        columns so Origin/pandas can plot them. The per-measurement rows honor the
        ticked filter; sample-level rows are always included.

        Three sources, in order: Table 1 (one row per fit or peak of a run), Table 2 (the
        sample-level rows), and the Rh each sample holds (`SampleResult.rh_nm`), one row
        for each one no Table-2 row of its sample and fraction stands for. Whether one
        does is the stored Rh's provenance key against the key a pick of that row carries
        (`_summary_row_key`), never a comparison of values; a stored Rh taken from a
        per-run fit, a re-derived line or another sample, or entered by hand, always has
        its own row. Each row's `Rh kind` is the class of the method behind its Rh
        (`_RH_KIND_OF_METHOD`), never read off its Method cell."""
        allow = set(ticked_only_ids) if ticked_only_ids is not None else None
        records: List[Dict[str, Any]] = []

        def fit_input_cells(fit_inputs) -> Dict[str, Any]:
            """A row's recorded fit inputs as its record's cells, one per
            `_FIT_INPUT_FIELDS` key: None where the row names none, which the file writes
            as the empty cell."""
            return {name: fit_inputs.get(name) for name in _FIT_INPUT_FIELDS}

        # Table 1 -- per-measurement results (one record per peak/parametric row).
        meas_rows = sorted(
            self.workspace.dls_result_rows.values(),
            key=lambda r: (r.item_id, r.method, r.peak_index))
        for row in meas_rows:
            if allow is not None and row.item_id not in allow:
                continue
            sid = self._sample_id_of(row.item_id)
            lm = self.workspace.measurements.get(row.item_id)
            records.append({
                'sample': self._sample_label(sid) if sid else '',
                'measurement': self._measurement_label(row.item_id),
                # Which file this row was loaded from -- empty for a measurement
                # with no file of its own (a replicate average), whose contributors
                # the `From` column already names.
                'source_file': source_file_name(lm) if lm is not None else '',
                'method': row.method,
                'rh': row.rh_nm, 'rh_se': row.rh_se, 'pdi': row.pdi,
                'int_pct': None if row.int_fraction is None
                else row.int_fraction * 100.0,
                'rh_fast': row.rh_fast_nm, 'rh_slow': row.rh_slow_nm,
                'rh_type': 'apparent', 'is_average': False,
                'from': row.label, 'se_estimator': None,   # per-measurement fits
                # What its ± rests on, or why it has none, for the basis column.
                'rh_se_basis': pm_basis_text(row, 'rh_se'),
                # The size flag travels WITH the value on the way out. Kept key-identical
                # with the Table-2 dict below so the two record shapes cannot drift.
                'rh_note': _row_flag_text(row, self.current_run_name),
                # What the fit used, as values (`MeasurementResultRow.fit_inputs`), None
                # where the method has none.
                **fit_input_cells(row.fit_inputs),
                # The run's state when the file is written, a VH run's sizes labelled.
                'polarization_state': self.dls_measurement_polarization(row.item_id),
                'rh_kind': _RH_KIND_OF_METHOD.get(row.method),
            })                                             # carry no regression SE
        # Table 2 -- sample-level Rh (averages, Gamma-q^2, D-c).
        sample_rows = sorted(
            self.workspace.sample_rh_rows.values(),
            key=lambda r: (r.sample_id, r.source_kind, r.source_set))
        for row in sample_rows:
            records.append({
                'sample': self._sample_label(row.sample_id, row.fraction)
                if row.sample_id in self.workspace.samples else row.sample_id,
                'measurement': '', 'method': row.source_kind,
                # A sample-level row is built from several measurements: no single
                # source file, and `From` carries its contributors.
                'source_file': '',
                'rh': row.rh_nm, 'rh_se': row.rh_se, 'pdi': None,
                'int_pct': None, 'rh_fast': None, 'rh_slow': None,
                'rh_type': row.rh_type_label,
                'is_average': row.source_kind == 'replicate_avg',
                'from': row.from_label, 'se_estimator': row.se_estimator,
                'rh_se_basis': pm_basis_text(row, 'rh_se'),
                # The row's verdict, read off its notes (`SampleRhRow.notes`) by the one
                # renderer the Table-1 records use.
                'rh_note': _row_flag_text(row, self.current_run_name),
                # What its fits used, as the Table-1 records read theirs
                # (`SampleRhRow.fit_inputs`, a key's distinct values as one text where the
                # fits differ).
                **fit_input_cells(row.fit_inputs),
                'polarization_state': None,     # no Rh of VH rates is a sample-level row
                'rh_kind': self._summary_row_rh_kind(row),
            })
        # Table 3 -- the Rh each sample holds where no Table-2 row stands for it: a pick
        # whose source row was cleared, a per-run or re-derived source, a hand entry.
        standing: Dict[Tuple[str, Optional[str]], List[tuple]] = {}
        for row in sample_rows:
            key = self._summary_row_key(row)
            if key is not None:
                standing.setdefault((row.sample_id, row.fraction), []).append(key)
        for sid in sorted(self.workspace.samples):
            held = self.workspace.samples[sid].fraction_results
            for frac in sorted(held, key=lambda f: (f is not None, str(f))):
                r = held[frac]
                if r.rh_nm is None or any(result_key_matches(r, 'rh', *key)
                                          for key in standing.get((sid, frac), ())):
                    continue
                kind, averaged = self._stored_rh_kind(r, frac)
                # The stored value's verdict, read off its notes about the value
                # (`core.workspace.set_value_notes`) by the renderer the rows above use.
                about_rh = SimpleNamespace(notes=find_notes(r, about=RESULT_VALUE_FIELDS['rh']))
                records.append({
                    'sample': self._sample_label(sid, frac), 'measurement': '',
                    'method': exporter.STORED_RH_METHOD, 'source_file': '',
                    'rh': r.rh_nm, 'rh_se': r.rh_se, 'pdi': None,
                    'int_pct': None, 'rh_fast': None, 'rh_slow': None,
                    'rh_type': {True: 'apparent', False: 'thermodynamic'}.get(
                        r.rh_apparent, ''),
                    'is_average': averaged,
                    'from': r.rh_label, 'se_estimator': r.rh_se_estimator,
                    'rh_se_basis': pm_basis_text(r, 'rh_se'),
                    'rh_note': _row_flag_text(about_rh, self.current_run_name),
                    **fit_input_cells(r.rh_fit_inputs),
                    'polarization_state': None,     # no VH run gives a sample its Rh
                    'rh_kind': kind,
                })
        return exporter.export_dls_summary(records, file_path)

    def _summary_row_key(self, row) -> Optional[tuple]:
        """The provenance key (kind, source_id) a sample's stored Rh carries when it was
        taken from the Summary Table-2 row `row` of its sample and fraction, from each
        kind's one home: a replicate average's (`replicate_rh_key`), the stored Run of a
        pooled line in the line its row records (`pooled_rh_key`; D vs c has no switch)
        and a mode family's candidate (`_mode_family_rh_candidate`). None for a kind no
        stored Rh is taken from."""
        if row.source_kind == 'replicate_avg':
            return replicate_rh_key(row.source_set)
        if row.source_kind in POOLED_LINE_KINDS:
            line = row.line if row.source_kind == 'gamma_q2' else 'origin'
            return pooled_rh_key(row.source_kind, line)
        if row.source_kind == 'mode_family':
            cand = self._mode_family_rh_candidate(row, no_value=True)
            return cand.kind, cand.source_id
        return None

    def _summary_row_rh_kind(self, row) -> Optional[str]:
        """The `Rh kind` of a Summary Table-2 row: a replicate average's by the method it
        averaged (`replicate_source_method`), a pooled line's by the source of the rates
        its stored run records (`gamma_source`), the cumulant where the run is not held
        (`_POOLED_GAMMA_SOURCE`), and a mode family's mode-resolved. None for any other
        kind."""
        if row.source_kind == 'replicate_avg':
            return _RH_KIND_OF_METHOD.get(replicate_source_method(row.source_set))
        if row.source_kind in POOLED_LINE_KINDS:
            run = self.results.get((row.source_kind, row.sample_id, row.fraction))
            return _RH_KIND_OF_METHOD.get(getattr(run, 'gamma_source', None)
                                          or _POOLED_GAMMA_SOURCE)
        if row.source_kind == 'mode_family':
            return exporter.RH_KIND_MODE_RESOLVED
        return None

    @staticmethod
    def _stored_rh_kind(r, fraction: Optional[str]) -> Tuple[Optional[str], bool]:
        """(`Rh kind`, whether it is a replicate average) of the Rh the stored result `r`
        holds at `fraction`, read off the candidate kind its provenance key names: a run's
        cumulant, a distribution peak, a mode family, a pooled line (whose key names no
        source of its rates, so `_POOLED_GAMMA_SOURCE`'s), or a replicate average of the
        method whose key (`replicate_rh_key`) it holds, its own or, picked from another
        sample, the part after `_SIBLING_MARK`. (None, False) for a hand-entered Rh and
        one stored with no key, which name no fit."""
        kind, source_id = r.rh_kind, r.rh_source_id or ''
        if kind == 'dls_cumulant':
            return _RH_KIND_OF_METHOD['cumulant'], False
        if kind == 'dls_distribution_peak':
            return exporter.RH_KIND_DISTRIBUTION, False
        if kind == 'dls_mode_family':
            return exporter.RH_KIND_MODE_RESOLVED, False
        if kind in {pooled_rh_key(k)[0] for k in POOLED_LINE_KINDS}:
            return _RH_KIND_OF_METHOD[_POOLED_GAMMA_SOURCE], False
        for method, word in _RH_KIND_OF_METHOD.items():
            rep_kind, rep_id = replicate_rh_key(replicate_source_set(method, fraction))
            if kind == rep_kind and rep_id in (source_id,
                                               source_id.partition(_SIBLING_MARK)[2]):
                return word, True
        return None, False

    def export_ddls(self, result, file_path: str, shapes=None) -> str:
        return exporter.export_ddls(result, file_path, shapes=shapes)

    def export_concentration_extrapolation(self, result, file_path: str, *,
                                           polarization_state: Optional[str] = None) -> str:
        """`polarization_state` as `export_gamma_q2` takes it."""
        return exporter.export_concentration_extrapolation(
            result, file_path, run_name=self.current_run_name,
            polarization_state=polarization_state)

    def export_zimm(self, rayleigh_results, zimm_result, file_path: str) -> str:
        return exporter.export_zimm(rayleigh_results, zimm_result, file_path)

    def export_debye(self, result, file_path: str) -> str:
        return exporter.export_debye(result, file_path)

    def export_guinier(self, result, file_path: str) -> str:
        return exporter.export_guinier(result, file_path)

    def export_form_factor(self, result, file_path: str) -> str:
        """Export a form-factor P(q) fit. Dispatches on the result shape/model: the sphere /
        Gaussian-coil / Mie fit is one FormFactorResult; the ellipsoid and core-shell fits are
        LISTs of solutions (multi-valued), routed by model to their own multi-block CSV."""
        if isinstance(result, (list, tuple)):
            results = list(result)
            if results and results[0].model == ff.CORE_SHELL:
                return exporter.export_core_shell_form_factor(results, file_path)
            return exporter.export_ellipsoid_form_factor(results, file_path)
        return exporter.export_form_factor(result, file_path)

    def export_weighted_distribution(self, result, file_path: str, *,
                                     item_id: Optional[str] = None) -> str:
        source_file, source_note = self._export_source_record(item_id)
        return exporter.export_weighted_distribution(
            result, file_path, source_file=source_file, source_note=source_note,
            polarization_state=(self.dls_measurement_polarization(item_id)
                                if item_id is not None else None))

    def export_single_angle(self, result, file_path: str) -> str:
        return exporter.export_single_angle(result, file_path)

    def export_calibration_free_a2(self, result, file_path: str) -> str:
        return exporter.export_calibration_free_a2(result, file_path)

    def export_single_angle_ladder(self, result, file_path: str) -> str:
        return exporter.export_single_angle_ladder(result, file_path)

    def export_rayleigh_series(self, results, file_path: str) -> str:
        return exporter.export_rayleigh_series(results, file_path)

    def export_scaling(self, scaling_data: 'ScalingData', file_path: str) -> str:
        """Export a cross-sample scaling plot (Rg/Rh/A2 vs Mw) + its power-law fit."""
        sd = scaling_data
        # Every plotted point travels: the branched (hollow, unfitted) points and the
        # excluded count the tab prints, not just the fitted subset.
        return exporter.export_scaling(sd.quantity, sd.labels, sd.mw, sd.y,
                                       sd.fit, file_path,
                                       model_dependent=sd.any_model_dependent,
                                       arbitrary_scale=sd.any_arbitrary_scale,
                                       degenerate=sd.any_degenerate,
                                       apparent=sd.any_apparent,
                                       branched_labels=sd.branched_labels,
                                       branched_mw=sd.branched_mw,
                                       branched_y=sd.branched_y,
                                       n_excluded=sd.n_excluded,
                                       sources=sd.sources,
                                       branched_sources=sd.branched_sources,
                                       left_out=sd.notes)

    def export_architecture(self, included_sample_ids: List[str],
                            file_path: str, *,
                            branching_model: str = 'regular_star') -> str:
        """Export the Architecture tab (the ρ / Chain-type table + the branching g/h
        results) as one Origin-format CSV. Chain-type tags come from the samples
        (committed shared param). `branching_model` matches the selected g reading, so a
        random model also exports the branching density n (Eqs. 47a/47b). Pure Python
        (no Qt)."""
        role_disp = {'linear': 'Linear', 'branched': 'Branched'}
        rho_rows, rho_results = [], []
        for sid in included_sample_ids:
            s = self.workspace.samples.get(sid)
            if s is None or not s.can_pair_rho:
                continue
            chain = role_disp.get(self.sample_chain_type(sid), '')
            for frac in self.sample_fractions_any(sid):      # the table's unit list
                try:
                    r = self.compute_sample_rho(sid, frac)
                except Exception:  # noqa: BLE001 — row isolation
                    continue
                # The ± and its estimator travel with rho, as the g/h block's SEs do
                # (invariant 8 clause A): the screen shows them, so the file carries them.
                rho_rows.append((self._sample_label(sid, frac), r.rg_nm, r.rh_nm,
                                 r.rho, r.shape, chain, r.rg_label, r.rh_label,
                                 r.rho_se, r.se_estimator))
                rho_results.append(r)
        data = self.compute_architecture(included_sample_ids,
                                         branching_model=branching_model)

        def _rng(res) -> str:
            return ('in range' if res.mw_in_range
                    else 'out of range (extrapolated)' if res.mw_in_range is False else '')

        gh_rows = []
        for row in data.rows:
            g, h = row.g_result, row.h_result
            rng = _rng(g) if g is not None else (_rng(h) if h is not None else '')
            gh_rows.append((
                row.label, row.mw,
                g.g if g is not None else float('nan'), g.g_se if g is not None else None,
                g.effective_arms if g is not None else None,
                h.h if h is not None else float('nan'), h.h_se if h is not None else None,
                h.effective_arms if h is not None else None,
                rng,
                g.branching_index if g is not None else None))

        def _law_tuple(law, rng):
            if not (law.fit_valid and rng is not None):
                return None
            return (law.exponent, law.prefactor, law.r_squared, law.n_points, rng[0], rng[1])

        return exporter.export_architecture(
            rho_rows, gh_rows,
            _law_tuple(data.rg_law, data.rg_mw_range),
            _law_tuple(data.rh_law, data.rh_mw_range),
            file_path, uncalibrated_mw=data.any_uncalibrated_mw,
            model_dependent=data.any_model_dependent,
            degenerate=data.any_degenerate,
            apparent=data.any_apparent,
            branching_model=branching_model,
            gh_results=[(row.g_result, row.h_result) for row in data.rows],
            rho_results=rho_results,
            law_fits=(data.rg_law, data.rh_law), left_out=data.notes)
