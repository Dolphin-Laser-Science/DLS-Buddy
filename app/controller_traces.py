"""
app/controller_traces.py
========================

The controller's intensity-trace store and its diagnostics: storing, attaching and
detaching count-rate traces, the mean count rate a trace offers its measurement, the
static points derived from traces, and thin wrappers over the trace-analysis engine.

`_TraceStore` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.workspace import LoadedMeasurement, LoadedTrace, blank_labels
from core.sample import (COUNT_RATE_FIELD, COUNT_RATE_SOURCE_WORDS, Tag, check_tag,
                         run_condition)
from core.notes import find_notes, render
from core.naming import measurement_display_name, measurement_name, stored_display_name
from core.data_models import (round_angle_for_identity,
                              round_concentration_for_identity, usable_rate)
from app.sample_state import BlankSwitch, _carry_solvent_provenance
from app.result_notes import _refuse_an_average_as_a_repeat
from analysis import trace_analysis as trace_engine
from analysis.trace_analysis import HAMPEL_WINDOW_MAX_PTS
from analysis import derived_sls


# Trace-analysis defaults, never persisted settings: the user-facing one (outlier k)
# is a session field on the Traces tab, and the rest are fixed engine fallbacks the
# trace methods use (they are not per-run controls).
_TRACE_BASELINE_METHOD = 'percentile'
_TRACE_BASELINE_PARAMETER = 25.0
_TRACE_OUTLIER_K = trace_engine.OUTLIER_K_DEFAULT   # seeded, never restated
_TRACE_BLOCKVAR_THRESHOLD = trace_engine.BLOCKVAR_THRESHOLD_DEFAULT  # seeded, never restated
_TRACE_ADF_SIGNIFICANCE = 0.05
# The windowed layer's cap on a resolved window, the engine's default the Traces tab
# seeds its window-cap control from; the user owns it (`resolve_hampel_window`).
TRACE_HAMPEL_CAP_DEFAULT = HAMPEL_WINDOW_MAX_PTS   # seeded, never restated


class _TraceStore:
    """`Controller`'s intensity-trace store and trace diagnostics: a mixin with no
    `__init__` and no state of its own."""

    # ----------------------------------------------------------------------
    # Utilities: intensity-trace store + diagnostics
    # ----------------------------------------------------------------------
    def add_trace(self, times_s, count_rates_cps, sample_label=None,
                  measurement_id=None, source_path=None) -> str:
        """Register an intensity trace (already in canonical units: s, cps).

        Stored in the workspace's separate trace collection, not among the DLS/SLS
        measurements. `measurement_id` optionally links it to a DLS item. Returns
        the new trace id."""
        tid = self.workspace.new_item_id('t')
        lt = LoadedTrace(
            trace_id=tid,
            times_s=[float(x) for x in times_s],
            count_rates_cps=[float(x) for x in count_rates_cps],
            sample_label=sample_label, measurement_id=measurement_id,
            source_path=source_path)
        self.workspace.add_trace(lt)
        return tid

    def add_trace_from_preview(self, preview, source_path=None, *,
                               measurement_id: Optional[str] = None) -> str:
        """Build an IntensityTrace from a parser TraceFilePreview and store it.

        The preview must be ready (its units confirmed, for the generic parser);
        instrument parsers like the ALV one return ready previews.

        `measurement_id`, when given, overrides the preview's own back-reference.
        This is the confirmation step the trace parsers defer to: a loader mints
        the DLS item id first, then links that file's own trace to it.
        """
        trace = preview.build()
        return self.add_trace(
            trace.times_s, trace.count_rates_cps,
            sample_label=trace.sample_label,
            measurement_id=measurement_id or trace.measurement_id,
            source_path=source_path or getattr(preview, 'source_file', None))

    def traces(self) -> List[LoadedTrace]:
        return list(self.workspace.traces.values())

    def traces_for_measurement(self, item_id: str) -> List[LoadedTrace]:
        """Every stored trace linked to one DLS measurement."""
        return self.workspace.traces_for_measurement(item_id)

    def remove_trace(self, trace_id: str) -> None:
        """Delete a stored trace, invalidating anything derived from it first.

        Deleting a trace and detaching one are the same event seen from two
        directions, so removal routes through the detach cleanup rather than
        repeating it -- otherwise a mean count rate keeps a 'trace:*' tag naming a
        trace that no longer exists.
        """
        self.detach_trace(trace_id)
        self.workspace.remove_trace(trace_id)

    def attach_trace(self, trace_id: str, item_id: str, *,
                     autofill_mean: bool = True) -> Dict[str, Any]:
        """Link a stored trace to a DLS measurement.

        Attachment is bookkeeping the user can override, in the same spirit as
        sample grouping: it never changes a COMMITTED analysis result. The optional
        mean-count-rate autofill writes the WORKING tier only, and only into a cell
        that is empty or whose tag is a trace's ('trace:*') -- so a value the user
        typed, or one the instrument file supplied, is left alone.

        A measurement carries AT MOST ONE trace: attaching
        a second detaches the incumbent, which keeps "the trace of this run" single-
        valued at the source instead of leaving every consumer to pick one and risk
        picking differently. The incumbent is detached, never deleted -- it is
        separately-loaded data that becomes standalone.

        Returns {'filled', 'value', 'source'}: whether the autofill wrote, and what.
        """
        if trace_id not in self.workspace.traces:
            raise KeyError(f'No such trace: {trace_id!r}')
        lm = self.workspace.measurements.get(item_id)
        # An unresolvable id IS the subject of its own refusal; a measurement of the
        # wrong kind is nameable, and is named (the `_require_dls_items` shape).
        if lm is None:
            raise ValueError(
                f'{item_id!r} is not a DLS run; a count-rate trace can '
                f'only be attached to one.')
        if lm.kind != 'dls':
            raise ValueError(
                f'{measurement_display_name(lm)!r} is not a DLS run; a '
                f'count-rate trace can only be attached to one.')
        # Detach through the same path a user-driven detach takes, so a value the
        # displaced trace produced is invalidated rather than left behind -- both
        # for this measurement's incumbent and for wherever this trace came from.
        self.detach_trace(trace_id)
        for other in self.workspace.traces_for_measurement(item_id):
            if other.trace_id != trace_id:
                self.detach_trace(other.trace_id)
        self.workspace.set_trace_link(trace_id, item_id)
        if not autofill_mean:
            return {'filled': False, 'value': None, 'source': None}
        value = self._trace_mean_cps(trace_id, 'trace:mean')
        filled = self._write_mean_count_rate(
            item_id, value, 'trace:mean', only_if_derived=True)
        return {'filled': filled,
                'value': value if filled else None,
                'source': 'trace:mean' if filled else None}

    def detach_trace(self, trace_id: str) -> None:
        """Clear a trace's link to its DLS measurement.

        A mean count rate DERIVED from that link is dropped from the WORKING tier, its
        tag with it, so the cell stops offering a number whose basis has gone; a
        'vendor' or 'user' value is untouched.

        The COMMITTED value deliberately stays, tag and all: it changes only through
        the user's commit. Nothing in this program edits one committed field behind the
        user's back, and the tag is accurate history: that number WAS derived from a
        trace at the moment it was committed. The cleared working cell shows as a
        pending change, and the user's next Update carries the clearing through --
        the same path a cleared solvent cell takes.
        """
        trace = self.workspace.traces.get(trace_id)
        if trace is None:
            return
        item_id = trace.measurement_id
        self.workspace.set_trace_link(trace_id, None)
        if item_id is not None and not self.workspace.traces_for_measurement(item_id):
            self._write_mean_count_rate(item_id, None, None, only_if_derived=True)

    # -- mean count rate: offers, writer, divergence ------------------------
    # Precedence is user > trace > vendor: a value the
    # user typed is never overwritten; a linked trace's own mean is preferred to
    # the instrument file's scalar, which stays available as a labelled offer. Where a
    # value came from is its tag's origin (`core.sample.COUNT_RATE_ORIGINS`).
    _MEAN_CR_KEY = COUNT_RATE_FIELD

    @staticmethod
    def _mean_cr_family(origin: Optional[str]) -> str:
        """The source family of a mean-count-rate origin ('trace', 'vendor', 'generator',
        'replicate', 'user'). 'replicate' is a replicate average's 'replicate:mean', the
        mean of its runs' committed rates (`average_dls_correlograms`); like 'vendor' and
        'user' it is never overwritten by a trace re-derivation."""
        return (origin or '').split(':')[0]

    @staticmethod
    def _count_rate_origin(tags: Dict[str, Tag]) -> Optional[str]:
        """The origin of the mean count rate in one tier's tags, None when it has none."""
        tag = tags.get(COUNT_RATE_FIELD)
        return None if tag is None else tag.origin

    def _working_run_condition(self, item_id: str) -> tuple:
        """The condition a value the program writes into a run's working tier is computed
        at (`core.sample.run_condition`): its sample's working solvent and wavelength and
        the run's own working temperature, as `add_loaded` tags a run's values at load."""
        lm = self.workspace.measurements[item_id]
        sample = self.workspace.samples.get(lm.sample_id)
        held = sample.working if sample is not None else {}
        return run_condition(held.get('solvent_name'), lm.working_params.get('temperature_K'),
                             held.get('wavelength_nm'))

    def _trace_mean_cps(self, trace_id: str,
                        source: str = 'trace:mean') -> Optional[float]:
        """The linked trace's mean count rate by the method the tag names.

        'trace:mean' is the plain arithmetic mean of the recorded count rates;
        'trace:sigma_clipped' is the 3-sigma-clipped mean. Both come off one
        TraceStatistics object, so the two can never be computed differently.
        """
        trace = self.workspace.traces.get(trace_id)
        if trace is None or not trace.count_rates_cps:
            return None
        stats = trace_engine.compute_trace_statistics(trace.build())
        value = (stats.sigma_clipped_mean_cps
                 if source == 'trace:sigma_clipped' else stats.mean_cps)
        return float(value) if np.isfinite(value) else None

    def _write_mean_count_rate(self, item_id: str, value: Optional[float],
                               source: Optional[str], *,
                               only_if_derived: bool = False) -> bool:
        """Write a measurement's WORKING mean count rate, tagged with `source` as its
        origin and, unless typed ('user'), the run's working condition
        (`_working_run_condition`).

        `source=None` drops the value and its tag: nobody filled the cell, which is not
        the user's typed blank. `only_if_derived` restricts the write to a cell that is
        empty or whose tag is a trace's ('trace:*') -- the guard that makes a
        re-derivation incapable of overwriting a 'user' or 'vendor' value.

        A value that is not a usable rate -- non-finite, zero or negative
        (`core.data_models.usable_rate`, the one predicate every reader shares) -- is
        refused: a photon count rate can be none of these, and an all-zero trace's mean
        must not commit a placeholder the fit would then read as "no rate". Returns
        True if it wrote.
        """
        lm = self.workspace.measurements.get(item_id)
        if lm is None or lm.kind != 'dls':
            return False
        if only_if_derived:
            current = lm.working_params.get(self._MEAN_CR_KEY)
            origin = self._count_rate_origin(lm.working_tags)
            if current is not None and self._mean_cr_family(origin) != 'trace':
                return False
        if source is None:
            lm.working_params.pop(self._MEAN_CR_KEY, None)
            lm.working_tags.pop(self._MEAN_CR_KEY, None)
            return True
        value = usable_rate(value)
        if value is None:
            return False
        condition = None if source == 'user' else self._working_run_condition(item_id)
        self.workspace.set_run_field(item_id, self._MEAN_CR_KEY, value,
                                     Tag(source, condition))
        return True

    def mean_count_rate_offers(self, item_id: str) -> List[Dict[str, Any]]:
        """Every mean count rate the program can OFFER for this measurement.

        Each carries its origin. Nothing is written by this call: the value reaches
        an analysis only through the user's explicit commit (invariant 3). Ordered
        by precedence -- a linked trace's own mean first, then its outlier-clipped
        mean, then whatever the instrument file recorded.
        """
        lm = self.workspace.measurements.get(item_id)
        if lm is None or lm.kind != 'dls':
            return []
        offers: List[Dict[str, Any]] = []
        linked = self.workspace.traces_for_measurement(item_id)
        if linked:
            tid = linked[0].trace_id
            for source in ('trace:mean', 'trace:sigma_clipped'):
                value = self._trace_mean_cps(tid, source)
                if value is not None:
                    offers.append({'source': source, 'value': value,
                                   'label': COUNT_RATE_SOURCE_WORDS[source]})
        vendor = lm.records.get('vendor_mean_count_rate_cps')
        if vendor is not None:
            offers.append({'source': 'vendor', 'value': float(vendor),
                           'label': COUNT_RATE_SOURCE_WORDS['vendor']})
        return offers

    def seed_mean_count_rate_at_load(self, item_id: str) -> bool:
        """Seed a freshly-loaded measurement's mean count rate from its own file.

        A load-time SEED, not a later edit: it writes the value and its tag into the
        working AND committed tiers, exactly as `add_loaded` already does for every
        other run value the parser reads (angle, temperature, refractive index), so a
        file that ships its own count-rate trace does not arrive looking like the user
        has unsaved changes. It refuses once anything is committed for the field, which
        is what keeps it a seed -- nothing else in this program edits one committed
        parameter behind the user's back.

        Safe in the invariant-3 sense, on the same footing as the other values a
        parser reads: `add_loaded` already seeds the working AND committed tiers
        for angle, temperature and refractive index, every one of which
        DOES reach the engine. What makes that safe is not inertness -- it is that
        the value is transparent, labelled with its origin, freely overridable, and
        never overwritten once the user types over it.

        The mean count rate is now the same kind of value, and its safety rests on
        the same footing -- the Data tab's row, where it is shown with its origin,
        is editable, and once typed over is never overwritten -- not on any
        gesture between the commit and the analysis. It has two consumers: the
        Derived Intensity sub-tab (`preview_derived_static_series`, which reads the
        committed tier and computes nothing until Derive is pressed) and every
        cumulant fit of the run, which reads the committed rate off the measurement
        `Workspace.build` composes and records on the result whether
        it entered. Two earlier versions of this paragraph rested the argument on
        the field having no consumer, then on the Derive gesture; each was true only
        until the next consumer arrived, which is why it now rests on the row.

        Where nothing has written the working cell yet, the highest-precedence OFFER
        is adopted first, so a format that records its own mean count rate but ships
        no trace (Brookhaven .dat) arrives seeded exactly as one that ships a trace
        (ALV .ASC) does. `mean_count_rate_offers` is already ordered trace-then-
        vendor, so reading its head is the precedence rule rather than a second copy
        of it -- and an attached trace has written the cell by the time this runs, so
        that branch is untouched.
        """
        lm = self.workspace.measurements.get(item_id)
        if lm is None or lm.kind != 'dls':
            return False
        if lm.committed_params.get(self._MEAN_CR_KEY) is not None:
            return False
        if lm.working_params.get(self._MEAN_CR_KEY) is None:
            offers = self.mean_count_rate_offers(item_id)
            if offers:
                self._write_mean_count_rate(
                    item_id, offers[0]['value'], offers[0]['source'])
        value = lm.working_params.get(self._MEAN_CR_KEY)
        tag = lm.working_tags.get(self._MEAN_CR_KEY)
        if value is None or tag is None:
            return False
        check_tag(self._MEAN_CR_KEY, tag)
        lm.committed_params[self._MEAN_CR_KEY] = value
        lm.committed_tags[self._MEAN_CR_KEY] = tag
        return True

    def apply_mean_count_rate_offer(self, item_id: str, source: str) -> bool:
        """Adopt one offered mean count rate into the WORKING tier, tagged with its
        origin.

        A deliberate user action, so it MAY replace a value the user typed -- they
        asked for it. Returns False for an unknown or unavailable source.
        """
        for offer in self.mean_count_rate_offers(item_id):
            if offer['source'] == source:
                return self._write_mean_count_rate(
                    item_id, offer['value'], source)
        return False

    def mean_count_rate_status(self, item_id: str, *, rel_tol: float = 0.05,
                               use_working: bool = False) -> Dict[str, Any]:
        """What mean count rate this measurement carries, where it came from, and
        whether it disagrees with the linked trace.

        Reports on the COMMITTED value by default (what an analysis would use);
        `use_working=True` gives the live reading while the Data table is being
        edited. One computation serves the cell tooltip, the Data-tab note and the
        export comment, so the three can never disagree.

        Divergence is a DISCLOSURE, never a refusal and never a silent
        re-derivation. `rel_tol` is a documented parameter rather than a magic
        number: a vendor scalar and its own trace's mean agree to about 0.5 % on
        real ALV files (measured 2026-08-14 across three instrument families),
        while the failures worth catching are gross -- a kHz/cps unit slip is a
        factor of 1000, and a trace attached to the wrong angle is 30 % or more on
        a multi-angle set.

        The committed value is compared against the mean ITS OWN TAG NAMES, so a
        user who chose the outlier-clipped mean does not earn a permanent note for
        having chosen it.
        """
        out: Dict[str, Any] = {
            'value': None, 'source': None, 'trace_id': None,
            'trace_mean_cps': None, 'rel_diff': None,
            'diverges': False, 'note': None, 'usable': None,
        }
        lm = self.workspace.measurements.get(item_id)
        if lm is None or lm.kind != 'dls':
            return out
        params = lm.working_params if use_working else lm.committed_params
        value = params.get(self._MEAN_CR_KEY)
        source = self._count_rate_origin(lm.working_tags if use_working
                                         else lm.committed_tags)
        out['value'] = value
        out['source'] = source
        # The same predicate `LoadedMeasurement.build` applies: a committed value it maps
        # to None (a legacy 0.0, a typed 0) is one the fit never sees, so the status says
        # so instead of comparing it against a trace as if the fit used it.
        out['usable'] = (usable_rate(value) is not None) if value is not None else None
        if out['usable'] is False:
            out['note'] = (
                'The committed mean count rate is not a usable rate (a positive, finite '
                'number is needed), so the nonlinear cumulant runs in the classical '
                'limit, as if none were committed. Enter a rate or clear the cell.')
            return out

        linked = self.workspace.traces_for_measurement(item_id)
        if not linked:
            return out
        tid = linked[0].trace_id
        out['trace_id'] = tid
        method = (source if self._mean_cr_family(source) == 'trace'
                  else 'trace:mean')
        trace_mean = self._trace_mean_cps(tid, method)
        out['trace_mean_cps'] = trace_mean
        if (value is None or trace_mean is None
                or not np.isfinite(value) or not np.isfinite(trace_mean)):
            return out
        # Guard the RESULT, not the operands: a zero trace mean makes the relative
        # difference meaningless, so fall back to "any positive value disagrees".
        if trace_mean == 0.0:
            out['diverges'] = value > 0.0
        else:
            rel = (value - trace_mean) / trace_mean
            out['rel_diff'] = float(rel)
            out['diverges'] = abs(rel) > rel_tol
        if out['diverges']:
            out['note'] = (
                'The committed mean count rate differs from the linked '
                'count-rate trace. The value is used exactly as entered.')
        return out

    # -- derived static points: a DLS run's mean count rate as an SLS intensity --
    # The engine half is analysis/derived_sls.py; this half reads the workspace,
    # groups by concentration, and materializes the result. Nothing here recomputes a mean
    # count rate: it reads the value the user committed, so the Data tab stays the
    # one place a source is chosen (invariant 3).
    DERIVED_SLS_KIND = 'trace_derived_sls'

    def derived_intensity_candidates(
            self, sample_id: str,
            trace_params: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Every DLS run in this sample, and every UNATTACHED count-rate trace, with
        whether each can supply a static point.

        Reports rather than filters: an ineligible run is listed with the reason,
        so the surface can show the user what to fix instead of silently offering
        a shorter list (doctrine rule 2 -- disclosure, at the display surface).
        Nothing is written.

        Each row carries `kind`: 'dls' for a run of the sample, 'trace' for a
        standalone trace (`measurement_id` None). A solvent blank is often measured
        WITHOUT a correlogram -- there is nothing to fit, the run exists to measure
        the solvent's intensity -- so such a blank reaches the derived route only
        through the trace it left behind. A trace carries no identity or angle of
        its own, so a trace row takes the sample's identity from the first ticked
        DLS run at derive time (`preview_derived_static_series`), its concentration
        defaults to 0 (a blank), and its angle is SEEDED when the sample's DLS runs
        share one angle -- otherwise it must be entered. `trace_params` maps a
        trace id to the user's own `angle_deg` / `concentration_g_per_mL` for that
        row; it overrides the seeds and is what the surface hands back.
        """
        sample = self.workspace.samples.get(sample_id)
        if sample is None:
            return []
        rows: List[Dict[str, Any]] = []
        dls_angles = set()
        n_template = 0
        for item_id in sample.dls_item_ids:
            lm = self.workspace.measurements.get(item_id)
            if lm is None:
                continue
            n_template += 1
            p = lm.committed_params
            rate = p.get(self._MEAN_CR_KEY)
            conc = p.get('concentration_g_per_mL')
            if p.get('angle_deg') is not None:
                dls_angles.add(round_angle_for_identity(p['angle_deg']))
            # A CODE, not a sentence: the wording is the display surface's, so the
            # controller stays free of user-facing prose and the tooltip text can be
            # resolved statically.
            reason = None
            if lm.derived_kind == 'replicate_average':
                # First: an average whose runs all have a rate carries their mean, so it would
                # otherwise pass as eligible (combination doctrine rule 1,
                # core/data_models.py).
                reason = 'replicate_average'
            elif rate is None:
                reason = 'no_count_rate'
            elif usable_rate(rate) is None:
                reason = 'bad_count_rate'
            elif conc is None:
                reason = 'no_concentration'
            rows.append({
                'item_id': item_id,
                'kind': 'dls',
                # The BARE name, not the display format: this row's own Angle and
                # c columns already carry the axes (item 1f), and the hover card
                # carries the rest.
                'label': measurement_name(lm),
                'angle_deg': p.get('angle_deg'),
                'concentration_g_per_mL': conc,
                'mean_count_rate_cps': rate,
                'source': self._count_rate_origin(lm.committed_tags),
                'analyzer_geometry': p.get('analyzer_geometry'),
                'eligible': reason is None,
                'reason_code': reason,
            })
        seed_angle = next(iter(dls_angles)) if len(dls_angles) == 1 else None
        overrides = trace_params or {}
        for trace in self.workspace.traces.values():
            if trace.measurement_id is not None:
                continue                      # attached: its run is listed above
            given = overrides.get(trace.trace_id, {})
            angle = given.get('angle_deg', seed_angle)
            conc = given.get('concentration_g_per_mL', 0.0)
            rate = self._trace_mean_cps(trace.trace_id, 'trace:mean')
            reason = None
            if n_template == 0:
                reason = 'no_template_run'
            elif usable_rate(rate) is None:
                reason = 'bad_count_rate'
            elif angle is None:
                reason = 'no_angle'
            # The data model's own range predicates (a scattering angle lies strictly
            # inside (0, 180); a concentration is finite and non-negative), applied on
            # the row so a typed value is refused where it was typed, not at Derive.
            elif not (np.isfinite(angle) and 0.0 < angle < 180.0):
                reason = 'bad_angle'
            elif conc is None:
                reason = 'no_concentration'
            elif not (np.isfinite(conc) and conc >= 0.0):
                reason = 'bad_concentration'
            rows.append({
                'item_id': trace.trace_id,
                'kind': 'trace',
                'label': trace.sample_label or trace.trace_id,
                'angle_deg': angle,
                'concentration_g_per_mL': conc,
                'mean_count_rate_cps': rate,
                'source': 'trace:mean',
                'analyzer_geometry': None,
                'eligible': reason is None,
                'reason_code': reason,
            })
        rows.sort(key=lambda r: (r['concentration_g_per_mL'] is None,
                                 r['concentration_g_per_mL'] or 0.0,
                                 r['angle_deg'] is None, r['angle_deg'] or 0.0))
        return rows

    def preview_derived_static_series(
            self, item_ids: Sequence[str], *,
            trace_params: Optional[Dict[str, Dict[str, Any]]] = None,
            template_sample_id: Optional[str] = None) -> List[Any]:
        """The static series these runs WOULD produce, one per concentration.

        Pure with respect to the workspace -- it creates nothing. The surface uses
        it to show the points and any disclosure before the user commits them.
        Raises ValueError through the engine on a category error (mixed
        polarization, mixed concentration within a group, an unusable rate).

        An id may name an UNATTACHED trace (see `derived_intensity_candidates`).
        Such an entry has no measurement of its own, so it is built as a snapshot
        of a TEMPLATE run's identity -- polymer, solvent, temperature, wavelength,
        refractive index, geometry and fraction -- with the concentration and angle
        the user gave for it (`trace_params`; concentration 0 and the sample's
        one shared angle when not given). The template is the first DLS run in the
        selection, else the first DLS run of `template_sample_id`: the user's tick
        picks the fraction the blank belongs to, exactly as it picks the ladder.
        The engine's own disclosure then compares the trace entry against the runs
        it is collated with like any other member.
        """
        by_conc: Dict[Any, List[derived_sls.DerivedIntensityInput]] = {}
        built: List[Any] = []
        overrides = trace_params or {}
        template = self._derived_template_run(item_ids, template_sample_id)
        for item_id in item_ids:
            trace = self.workspace.traces.get(item_id)
            if trace is not None and trace.measurement_id is None:
                entry = self._trace_derived_entry(
                    trace, template, overrides.get(item_id, {}))
                built.append(entry.measurement)
                by_conc.setdefault(
                    round_concentration_for_identity(
                        entry.measurement.concentration_g_per_mL), []).append(entry)
                continue
            lm = self.workspace.measurements.get(item_id)
            if lm is None:
                # An unresolvable id IS the subject of this answer: a lookup failed on
                # an id the user never chose, so there is nothing to name it by.
                raise ValueError(
                    '{0!r} is not a DLS run, so it has no count rate to '
                    'derive a static point from.'.format(item_id))
            name = measurement_display_name(lm)
            if lm.kind != 'dls':
                raise ValueError(
                    '{0!r} is not a DLS run, so it has no count rate to '
                    'derive a static point from.'.format(name))
            _refuse_an_average_as_a_repeat([lm])
            p = lm.committed_params
            rate = p.get(self._MEAN_CR_KEY)
            if rate is None:
                raise ValueError(
                    'The run {0!r} has no committed mean count rate. Set one on '
                    'the Data tab, or leave it out.'.format(name))
            conc = p.get('concentration_g_per_mL')
            if conc is None:
                raise ValueError(
                    'The run {0!r} has no committed concentration. A derived run '
                    'needs one; set it on the Data tab.'.format(name))
            key = round_concentration_for_identity(conc)
            measurement = self.workspace.build(lm.item_id)
            built.append(measurement)
            by_conc.setdefault(key, []).append(
                derived_sls.DerivedIntensityInput(
                    item_id=item_id,
                    measurement=measurement,
                    # The committed value as-is: the engine applies the one usable-rate
                    # predicate and refuses what is not a rate, naming the run.
                    mean_count_rate_cps=rate,
                    source=self._count_rate_origin(lm.committed_tags) or 'user',
                    # The engine prints names it is GIVEN (invariant 1): its
                    # count-rate-disagreement note reaches the exported Comments cell,
                    # where an internal id resolves to nothing, and the derived point
                    # stores that text, so each run carries its own number for good.
                    display_name=stored_display_name(lm),
                ))
        # The partition is checked across the WHOLE selection, before grouping.
        # Grouping by concentration makes every group internally uniform, so the
        # per-series check inside the engine can never see a selection mixing VV at
        # one concentration with VH at another -- which would derive into two
        # measurements that then pool into one Zimm. Rule 1's structural half.
        derived_sls.require_one_polarization_state(built)
        return [derived_sls.derive_static_series(by_conc[k])
                for k in sorted(by_conc)]

    def _derived_template_run(self, item_ids: Sequence[str],
                              template_sample_id: Optional[str]):
        """The DLS run an unattached trace takes its identity from, or None.

        The first DLS measurement in the selection wins -- the ticked ladder names
        the fraction and the optics a trace-only blank belongs to. With no DLS run
        ticked, the sample's first DLS run stands in, so a blank can be derived on
        its own for a ladder that already exists as loaded SLS data.
        """
        for item_id in item_ids:
            lm = self.workspace.measurements.get(item_id)
            if lm is not None and lm.kind == 'dls':
                return lm
        sample = (self.workspace.samples.get(template_sample_id)
                  if template_sample_id else None)
        if sample is not None:
            for item_id in sample.dls_item_ids:
                lm = self.workspace.measurements.get(item_id)
                if lm is not None:
                    return lm
        return None

    def _trace_derived_entry(self, trace, template, given: Dict[str, Any]):
        """One `DerivedIntensityInput` for an unattached trace.

        The measurement is a snapshot of the template run's identity with the
        trace's own concentration and angle substituted; its correlogram arrays
        are the template's and are never read by the derived route, which
        collates count rates. Everything the point will carry -- polymer, solvent,
        temperature, optics, geometry, fraction -- is therefore the user's own
        committed parameters on a run they chose (invariant 3), and the source
        tag says the number is the trace's plain mean.
        """
        if template is None:
            raise ValueError(
                'Trace {0!r} cannot supply a static point on its own: an unattached '
                'trace takes its sample identity (polymer, solvent, temperature, '
                'optics) from a DLS run, and this sample has none.'.format(
                    trace.sample_label or trace.trace_id))
        seed = self._trace_seed_angle(template)
        angle = given.get('angle_deg', seed)
        if angle is None:
            raise ValueError(
                'Trace {0!r} has no scattering angle: the sample\'s runs span '
                'several angles, so enter the angle this trace was recorded at.'
                .format(trace.sample_label or trace.trace_id))
        conc = given.get('concentration_g_per_mL', 0.0)
        if conc is None:
            raise ValueError(
                'Trace {0!r} has no concentration; a derived run needs one '
                '(0 for a solvent blank).'.format(
                    trace.sample_label or trace.trace_id))
        rate = self._trace_mean_cps(trace.trace_id, 'trace:mean')
        if rate is None:
            raise ValueError(
                'Trace {0!r} has no usable mean count rate.'.format(
                    trace.sample_label or trace.trace_id))
        measurement = replace(
            self.workspace.build(template.item_id), concentration_g_per_mL=float(conc),
            angle_deg=float(angle))
        return derived_sls.DerivedIntensityInput(
            item_id=trace.trace_id, measurement=measurement,
            mean_count_rate_cps=float(rate), source='trace:mean',
            # A trace is not a measurement, so it keeps the trace name every other
            # trace surface shows -- the engine's note just stops printing a raw id.
            display_name=trace.sample_label or trace.trace_id)

    def _trace_seed_angle(self, template) -> Optional[float]:
        """The one angle the template's sample shares, else None (must be entered)."""
        sid = self._sample_id_of(template.item_id)
        sample = self.workspace.samples.get(sid) if sid else None
        angles = set()
        for item_id in (sample.dls_item_ids if sample else ()):
            lm = self.workspace.measurements.get(item_id)
            if lm is not None and lm.committed_params.get('angle_deg') is not None:
                angles.add(round_angle_for_identity(lm.committed_params['angle_deg']))
        return next(iter(angles)) if len(angles) == 1 else None

    def derive_static_points(self, item_ids: Sequence[str], *,
                             trace_params: Optional[Dict[str, Dict[str, Any]]] = None,
                             template_sample_id: Optional[str] = None,
                             ) -> Dict[str, Any]:
        """Materialize one SLS measurement per concentration from these DLS runs.

        Returns {'item_ids', 'series', 'notes', 'superseded', 'notice'}: the new points'
        ids; their series; each series' rendered notes in turn, then the press's own
        sentence when it has one; the ids of the earlier derived points it replaced; and
        that sentence alone (`notice`), naming the points replaced with any solvent-blank
        switches the press made joined to it, the switches alone, or None when it did
        neither.

        The derived point is a SNAPSHOT with provenance, never a live view,
        the replicate-average precedent: it records the runs and the mean-count-rate
        sources it was built from and then stops tracking them. Re-running a fit,
        editing a mask or re-committing a source run does NOT touch it, and
        re-deriving is a deliberate user action. A source run that is later deleted
        leaves a dangling id, never a cascade delete. The snapshot is the data the
        derivation computed, not the sample's optical constants.

        Each point is a run of the template run's sample (`_derived_template_run`: the
        first DLS run selected, else the first of `template_sample_id`), its values
        tagged 'derived': like every run of the sample it composes the sample's dn/dc
        and its other sample-owned values at build, so a dn/dc entered on the sample,
        or absent there (the disclosed arbitrary optical scale), reaches the point and
        its runs alike. `trace_params` and `template_sample_id` are
        `preview_derived_static_series`'s, for the unattached-trace entries.
        """
        series_list = self.preview_derived_static_series(
            item_ids, trace_params=trace_params,
            template_sample_id=template_sample_id)
        # Never None while `series_list` holds a series: a DLS run selected is itself the
        # template, and a trace with no template is refused by the preview. An empty
        # selection may have none, and derives nothing.
        template = self._derived_template_run(item_ids, template_sample_id)
        sample_id = None if template is None else template.sample_id
        # Deriving again REPLACES the previous derived point at each concentration
        # rather than adding a second one: the tab's help promises a refresh, and two
        # points at one concentration would sit in the same Zimm with no way for the
        # (concentration, angle) mask to tell them apart -- the stale intensities
        # included. Only DERIVED points are superseded; a loaded measurement at the
        # same concentration is the user's data and is never touched.
        superseded = self._superseded_derived_points(series_list, sample_id)
        # Which new point re-derives each superseded one (by its position in
        # `series_list`), and every series' blank before the act, so the blank switches
        # the act makes can be named after it.
        rederived_by = {old: k for k, sr in enumerate(series_list)
                        for old in self._superseded_derived_points([sr], sample_id)}
        blanks_before = self._series_blanks_now()
        # The blank each superseded point was paired with by hand, and its tag, read
        # before it goes.
        picked_blanks = {}
        for old in superseded:
            lm = self.workspace.measurements[old]
            picked_blanks[old] = (lm.committed_params.get('solvent_blank_item_id'),
                                  lm.committed_tags.get('solvent_blank_item_id'))
        new_ids: List[str] = []
        notes: List[str] = []
        for series in series_list:
            source_ids = list(series.source_item_ids)
            # The derivation's notes, rendered, records and preconditions alike: this stored
            # record is the one copy the provenance, the export Comments and a reloaded
            # session read, and a precondition note goes to the export's Comments cell as
            # well as to the screen (the count-rate spread is the one).
            shown = [render(n) for n in find_notes(series)]
            # Sources named by KIND, the sibling of `derived_intensity_provenance`'s
            # sentence: a trace-only blank has no DLS run behind it.
            n_tr = sum(1 for i in source_ids if i in self.workspace.traces)
            n_run = len(source_ids) - n_tr
            what = ('{0} DLS run(s)'.format(n_run) if n_tr == 0
                    else '{0} count-rate trace(s)'.format(n_tr) if n_run == 0
                    else '{0} DLS run(s) and {1} count-rate trace(s)'.format(n_run, n_tr))
            sample = self.workspace.samples[template.sample_id]
            params: Dict[str, Any] = {
                'label': 'Derived from {0}'.format(what),
                # The sample's own identity, which the point joins and composes, its
                # wavelength included: the condition its values are tagged at.
                'polymer_name': sample.polymer_name,
                'solvent_name': sample.solvent_name,
                'wavelength_nm': sample.wavelength_nm,
                'concentration_g_per_mL': series.concentration_g_per_mL,
                'temperature_K': series.temperature_K,
                'mw_fraction': series.mw_fraction,
                # A refusal to MIX implies an obligation to record which side won:
                # the engine raises on a mixed polarization state, so the object it
                # produces has to say which state that was.
                'analyzer_geometry': series.analyzer_geometry,
                'derived_intensity_source': ', '.join(series.source_tags),
                'derived_intensity_notes': '; '.join(shown),
            }
            # The point stores the solvent index its first source run stores (the first
            # selected at this concentration, the run whose value the derivation's
            # disclosure says is used; an unattached trace's is its template run's), with
            # the tag and record of the runs holding it, as a replicate average stores its
            # first replicate's: never the series' composed index, which for a solvent the
            # library carries is the library's value. So the point composes the library's
            # index like any run, and the stored one only under a solvent name the
            # library does not carry, as its runs' do.
            sources = [self.workspace.measurements[i]
                       for i in source_ids if i in self.workspace.measurements]
            if any(i in self.workspace.traces for i in source_ids):
                sources.append(template)
            first_id = next(i for i in item_ids if i in source_ids)
            first = self.workspace.measurements.get(first_id, template)
            params['solvent_refractive_index'] = first.committed_params.get(
                'solvent_refractive_index')
            carried, records = _carry_solvent_provenance(
                params, sources, ('solvent_refractive_index',))
            params.update(records)
            raw = {
                'angles_deg': [float(a) for a in series.angles_deg],
                'intensities': [float(i) for i in series.intensities],
                # Each point's replicate record, aligned with the two lists above: the
                # standard error of its mean count rate, None where it has none (a single
                # run, or runs that agree exactly), and the number of runs it averages.
                # `LoadedMeasurement.build` composes both onto the SLS measurement.
                'intensity_se': [None if p.intensity_se_cps is None
                                 else float(p.intensity_se_cps) for p in series.points],
                'replicate_counts': [len(p.source_item_ids) for p in series.points],
            }
            new_id = self.add_loaded('sls', raw, params, sample_id=template.sample_id,
                                     origin='derived')
            lm = self.workspace.measurements[new_id]
            lm.derived_from = source_ids
            lm.derived_kind = self.DERIVED_SLS_KIND
            for field_name, tag in carried.items():
                check_tag(field_name, tag)
                lm.working_tags[field_name] = tag
                lm.committed_tags[field_name] = tag
            new_ids.append(new_id)
            notes.extend(shown)
        if superseded:
            # After the new points exist, so the sample never momentarily loses its
            # only member and gets purged out from under its stored results.
            self.remove_measurements(superseded)
        # The blank switches the act made, read after the new points joined their
        # sample, so they are on its roster: a notice in the notes, never stored. A
        # series moved from a superseded blank to that blank's own re-derivation is not
        # one: its input changed in form, not in substance.
        rederived = {old: new_ids[k] for old, k in rederived_by.items()}
        self._carry_blank_picks(picked_blanks, rederived)
        switches = self._series_blank_switches(blanks_before, rederived)
        switch_text = self.blank_switch_message(switches, past=True)
        # The press's own sentence, apart from the series' notes before it: the points it
        # replaced with the blank switches joined, the switches alone, or None.
        notice: Optional[str] = None
        if superseded:
            replaced = ('{0} earlier derived point(s) at the same concentration were '
                        'replaced.'.format(len(superseded)))
            notice = replaced + ('\n' + switch_text if switch_text else '')
        elif switch_text:
            notice = switch_text
        if notice is not None:
            notes.append(notice)
        return {'item_ids': new_ids, 'series': series_list,
                'notes': notes, 'superseded': superseded, 'notice': notice}

    def _carry_blank_picks(self, picked_blanks: Dict[str, Tuple[Optional[str], Any]],
                           rederived: Dict[str, str]) -> None:
        """Keep the solvent blanks the user paired by hand across a re-derivation: each
        re-derived point takes the pick of the point it supersedes, with its tag
        (`picked_blanks`: old point -> (pick, tag)), and a pick that named a superseded
        point (a derived blank) names that point's re-derivation, its tag unchanged, since
        a deliberate choice is not overwritten by what the user did not do. A carried pick
        is kept only while it still names a blank of the series' sample
        (`Workspace.solvent_reference_for` rule 1, the resolver's own test), else it is
        dropped with its tag and the automatic rule applies, as for any pick whose blank
        is gone. Both tiers, as the pick was committed."""
        ws = self.workspace
        key = 'solvent_blank_item_id'
        carried = []
        for old, new in rederived.items():
            pick, tag = picked_blanks.get(old, (None, None))
            if pick:
                pick = rederived.get(pick, pick)
                tag = tag if tag is not None else Tag('user')
                check_tag(key, tag)
                lm = ws.measurements[new]
                for params, tags in ((lm.working_params, lm.working_tags),
                                     (lm.committed_params, lm.committed_tags)):
                    params[key] = pick
                    tags[key] = tag
                carried.append(new)
        for lm in ws.measurements.values():
            if lm.kind != 'sls':
                continue
            for params in (lm.working_params, lm.committed_params):
                if params.get(key) in rederived:
                    params[key] = rederived[params[key]]
        for new in carried:
            if ws.solvent_reference_for(new)[1] != 'user':
                lm = ws.measurements[new]
                for params, tags in ((lm.working_params, lm.working_tags),
                                     (lm.committed_params, lm.committed_tags)):
                    params.pop(key, None)
                    tags.pop(key, None)

    def _series_blanks_now(self) -> Dict[str, Tuple[str, Optional[str], Optional[str]]]:
        """Every SLS series with a blank, and every c > 0 series without one -> (its
        sample, its blank's item id, that blank's `blank_labels` label on its sample's
        roster; both None without a blank): the state a re-derivation compares its act
        against (`_series_blank_switches`), so a series it gives a blank is named too."""
        ws = self.workspace
        out: Dict[str, Tuple[str, Optional[str], Optional[str]]] = {}
        for sid, sample in ws.samples.items():
            labels = blank_labels(ws.blank_candidates(sid))
            for lm in ws.sample_measurements(sid, 'sls'):
                blank, _how = ws.solvent_reference_for(lm.item_id)
                if blank is not None:
                    out[lm.item_id] = (sid, blank.item_id, labels[blank.item_id])
                elif lm.item_id in sample.sls_item_ids:
                    out[lm.item_id] = (sid, None, None)
        return out

    def _series_blank_switches(self, before, rederived) -> List[BlankSwitch]:
        """The series of `before` (`_series_blanks_now`) still a c > 0 series whose blank
        differs now, as `BlankSwitch`: the old blank labelled on its roster before, the
        new one on its roster now. A re-derived series is compared with the point it
        supersedes (`rederived`, old item id -> new), and a move from an old blank to its
        own re-derivation is not a switch."""
        ws = self.workspace
        replaced = {new: old for old, new in rederived.items()}
        planned: List[Tuple[str, LoadedMeasurement, BlankSwitch]] = []
        for sid in ws.samples:
            labels = blank_labels(ws.blank_candidates(sid))
            for lm in ws.sample_measurements(sid, 'sls'):
                was = lm.item_id if lm.item_id in before else replaced.get(lm.item_id)
                if was not in before:
                    continue
                _sid, old, old_label = before[was]
                now, how = ws.solvent_reference_for(lm.item_id)
                new = now.item_id if now is not None else None
                if new == old or (new is not None and old is not None
                                  and rederived.get(old) == new):
                    continue
                planned.append((sid, lm, BlankSwitch(
                    item_id=lm.item_id, series_name='', from_item_id=old,
                    from_label=old_label, to_item_id=new,
                    to_label=labels[new] if new is not None else None, to_source=how)))
        return self._named_switches(planned)

    @staticmethod
    def _join_derived_provenance_parts(sample_note: Optional[str],
                                       blank_note: Optional[str]) -> str:
        """One provenance string for a series and the blank subtracted from it.

        Either side may be derived independently, so both are stated and neither
        ranks the other -- the same join the export's Comments cells use for two
        facts that can hold at once.
        """
        parts = []
        if sample_note:
            parts.append(str(sample_note))
        if blank_note:
            parts.append('solvent blank: {0}'.format(blank_note))
        return '; '.join(parts)

    def _superseded_derived_points(self, series_list, sample_id: Optional[str]) -> List[str]:
        """Existing DERIVED points of sample `sample_id` these series would duplicate: the
        derived points of that one sample at a series' molecular-weight fraction and
        concentration, so re-deriving a ladder replaces it entry for entry, and a derived
        point of another fraction, concentration or sample is left alone. The sample is
        the one the new points join (`derive_static_points`' template run's), and a point
        of any other sample is never touched, a sample split from it that shares its
        identity included. The fraction is compared EXACTLY (None and a label differ), the
        same comparison `_rayleigh_for_sample` selects a series by and
        `check_replicate_identity` averages by; without it every fraction's blank collides
        at c = 0. Loaded measurements are never returned: the user's own data is not ours
        to supersede.
        """
        wanted = {(sr.mw_fraction, round_concentration_for_identity(sr.concentration_g_per_mL))
                  for sr in series_list
                  if sr.concentration_g_per_mL is not None}
        out: List[str] = []
        for item_id, lm in self.workspace.measurements.items():
            if (lm.kind != 'sls' or lm.derived_kind != self.DERIVED_SLS_KIND
                    or lm.sample_id != sample_id):
                continue
            p = lm.committed_params
            conc = p.get('concentration_g_per_mL')
            if conc is None:
                continue
            if (p.get('mw_fraction'), round_concentration_for_identity(conc)) in wanted:
                out.append(item_id)
        return out

    def derived_intensity_provenance(self, item_id: str) -> Optional[str]:
        """The one-line provenance for a derived static point, or None.

        One computation serves the tab's display and the export Comments cell, so
        the two can never disagree -- the `mean_count_rate_status` pattern.
        """
        lm = self.workspace.measurements.get(item_id)
        if lm is None or lm.derived_kind != self.DERIVED_SLS_KIND:
            return None
        sources = list(lm.derived_from or ())
        n_traces = sum(1 for i in sources if i in self.workspace.traces)
        n_runs = len(sources) - n_traces
        source = lm.records.get('derived_intensity_source') or 'unknown'
        # Sources named by KIND: a trace-only blank has no DLS run behind it, and
        # saying it did misstates what was measured. The run-only wording is
        # unchanged -- the exports pin it.
        if n_traces == 0:
            what = '{0} DLS run(s)'.format(n_runs)
        elif n_runs == 0:
            what = '{0} count-rate trace(s)'.format(n_traces)
        else:
            what = '{0} DLS run(s) and {1} count-rate trace(s)'.format(n_runs, n_traces)
        parts = ['derived from {0}; mean count rate source: {1}'.format(what, source)]
        # A source may be a run OR an unattached trace (a trace-only blank), so
        # both stores are consulted before a source is called removed.
        missing = [i for i in (lm.derived_from or ())
                   if i not in self.workspace.measurements
                   and i not in self.workspace.traces]
        if missing:
            parts.append('{0} source run(s) removed'.format(len(missing)))
        # The engine's rule-2 disclosures ride the SAME path as the provenance, so a
        # first-wins resolution of a disagreeing wavelength or refractive index --
        # both of which enter q, and so move Rg -- cannot be a fact the export omits.
        notes = lm.records.get('derived_intensity_notes') or ''
        if notes.strip():
            parts.append(notes.strip())
        return '; '.join(parts)

    def run_trace_statistics(self, trace_id: str,
                             baseline_method: Optional[str] = None,
                             baseline_parameter: Optional[float] = None):
        """Summary statistics (mean, CV, baseline, ...) for a stored trace.
        Baseline method/parameter seed from settings when not given."""
        trace = self.workspace.traces[trace_id].build()
        return trace_engine.compute_trace_statistics(
            trace,
            baseline_method=(baseline_method if baseline_method is not None
                             else _TRACE_BASELINE_METHOD),
            baseline_parameter=(baseline_parameter if baseline_parameter is not None
                                else _TRACE_BASELINE_PARAMETER))

    def build_trace(self, trace_id: str):
        """The IntensityTrace for a stored trace id (for plotting)."""
        return self.workspace.traces[trace_id].build()

    def trace_point_count(self, trace_id: str) -> int:
        """Number of samples in a stored trace (O(1); no array build). The GUI uses
        it to decide whether a trace is long enough to compute diagnostics off the
        UI thread."""
        return len(self.workspace.traces[trace_id].count_rates_cps)

    # --- richer trace diagnostics (thin engine wrappers; seed from settings) ---
    def flag_trace_outliers(self, trace_id: str, k: Optional[float] = None):
        """Points outside median ± k·(robust σ), the robust outlier band."""
        if k is None:
            k = _TRACE_OUTLIER_K
        return trace_engine.flag_outliers(self.build_trace(trace_id), k=k)

    def flag_trace_outliers_windowed(self, trace_id: str, k: Optional[float] = None,
                                     window_pts: Optional[int] = None,
                                     max_window_pts: Optional[int] = None):
        """The moving-window companion: rolling baseline, impulse flags, abstentions.

        Shares k with `flag_trace_outliers` -- one control drives both bands.
        `window_pts=None` lets the engine resolve the window from the trace
        length, under `max_window_pts`, the user's cap; None leaves the
        engine's default cap.
        """
        if k is None:
            k = _TRACE_OUTLIER_K
        cap = {} if max_window_pts is None else {'max_window_pts': max_window_pts}
        return trace_engine.flag_outliers_windowed(
            self.build_trace(trace_id), k=k, window_pts=window_pts, **cap)

    def trace_running_average(self, trace_id: str, window_s=None,
                              window_points=None):
        return trace_engine.running_average(self.build_trace(trace_id),
                                            window_s=window_s,
                                            window_points=window_points)

    def running_average_window(self, n_points: int) -> int:
        """The default running-average width, in points, for a trace of `n_points`."""
        return trace_engine.resolve_running_average_window(n_points)

    def preload_trace_backend(self) -> bool:
        """True if the stationarity test's statsmodels backend imported on the calling thread."""
        return trace_engine.preload_stationarity_backend()

    def trace_block_variance(self, trace_id: str, **kw):
        kw.setdefault('correlation_threshold', _TRACE_BLOCKVAR_THRESHOLD)
        return trace_engine.block_variance(self.build_trace(trace_id), **kw)

    def trace_histogram(self, trace_id: str, distribution: str = 'both', **kw):
        return trace_engine.fit_count_rate_histogram(
            self.build_trace(trace_id), distribution=distribution, **kw)

    def trace_welch_psd(self, trace_id: str, **kw):
        return trace_engine.welch_psd(self.build_trace(trace_id), **kw)

    def trace_periodogram(self, trace_id: str, **kw):
        """Periodogram + false-alarm test for one stored trace.

        The blocking analysis's correlation verdict is supplied here rather than
        inside the engine, which keeps `periodogram_false_alarm` pure. It is what
        marks the verdict unreliable: Scargle's null is white noise, and a
        correlated trace breaks it in the direction that manufactures
        significant-looking low-frequency peaks.
        """
        trace = self.build_trace(trace_id)
        # A verdict of None (no SE ratio, so the check did not run) passes through:
        # the engine reads it as False and leaves the white-noise null unmarked.
        kw.setdefault(
            'correlations_detected',
            trace_engine.block_variance(
                trace,
                correlation_threshold=_TRACE_BLOCKVAR_THRESHOLD,
            ).correlations_detected)
        return trace_engine.periodogram_false_alarm(trace, **kw)

    def trace_stationarity(self, trace_id: str, significance: Optional[float] = None):
        """ADF stationarity test (needs statsmodels; raises if unavailable)."""
        if significance is None:
            significance = _TRACE_ADF_SIGNIFICANCE
        return trace_engine.test_stationarity_adf(
            self.build_trace(trace_id), significance=significance)
