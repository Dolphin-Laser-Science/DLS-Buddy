"""
app/controller_replicates.py
============================

The controller's replicate averaging, always user-initiated: averaging replicate
correlograms into a new measurement, fitting each replicate and reporting the mean
± SD/√N, averaging a distribution's peaks by position, and writing an averaged Rh
onto its sample; averaging repeat SLS series angle by angle into new series; with the
write of a Run's value onto its sample and the picks an explicit Run would replace or
leave unlisted.

`_ReplicateAveraging` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.workspace import (LoadedMeasurement, SampleRhRow, blank_labels, set_result_key,
                            set_value_notes, replicate_rh_key, replicate_source_set,
                            DELIBERATE_TIERS, RESULT_VALUE_FIELDS, reset_result_quantity)
from core.sample import Tag, check_tag, run_condition
from core.notes import (SCALE_CODES, WHERE_COUNT, Note, find_notes, no_pm_notes,
                        render)
from core.naming import (SEP, bare_measurement_name, is_replicate_average,
                         measurement_axes, measurement_display_name, measurement_name,
                         replicate_intensity_spread_text, replicate_temperature_span_text,
                         sample_display_name)
from core.data_models import round_concentration_for_identity, usable_rate
from app.analysis_region import INVERSION_METHODS, REGION_LABEL, RegionState
from app.sample_state import SeriesId, _carry_solvent_provenance
from app.cross_sample import (_rh_value_promotable, _is_run_source,
                              _peak_below_amplitude_floor)
from app.controller_dls import _fit_inputs, _merged_fit_inputs
from app.result_store import _form_factor_kinds
from app.result_notes import (_left_out_note, _passive_note_objects,
                              _refusal_causes, _relayed_notes, _replicate_rh_notes,
                              _replicate_verdict_notes, _rh_row_notes, _row_suffix,
                              _with_where,
                              _refuse_an_average_as_a_repeat)
from analysis import dls as dls_engine
from analysis import derived_sls
from analysis import sls_replicate
from analysis import uncertainty as unc


# Which fitted parameters the replicate derived-results averaging reports per method, and
# which one (if any) is the single Rh written back to the sample. Each spec is (list of
# (display name, getter, note-target key), primary_rh_name); primary_rh_name is None for
# multi-mode methods (double-exp), which are reported only. The note-target key is the
# result attribute a note's `about` names for the row's value, so a fit's note reaches the
# row it explains; None where the value is nested in a mode, the `DLS_DETAIL_SPECS`
# convention (`_collect_fit_details`).
_DLS_PARAM_SPECS = {
    'cumulant': ([
        ('Rh', lambda r: r.rh_nm, 'rh_nm'),
        ('Γ', lambda r: r.gamma_s_inv, 'gamma_s_inv'),
        ('PDI', lambda r: r.pdi, 'pdi'),
    ], 'Rh'),
    'single': ([
        ('Rh', lambda r: r.mode.rh_nm, None),
        ('Γ', lambda r: r.mode.gamma_s_inv, None),
        ('β', lambda r: r.beta, 'beta'),
    ], 'Rh'),
    'double': ([
        ('Rh (fast)', lambda r: r.mode1.rh_nm, None),
        ('Rh (slow)', lambda r: r.mode2.rh_nm, None),
        ('Γ (fast)', lambda r: r.mode1.gamma_s_inv, None),
        ('Γ (slow)', lambda r: r.mode2.gamma_s_inv, None),
    ], None),
    'kww': ([
        ('Rh (τc)', lambda r: r.rh_from_tau_c_nm, 'rh_from_tau_c_nm'),
        ('Rh (⟨τ⟩)', lambda r: r.rh_from_mean_tau_nm, 'rh_from_mean_tau_nm'),
        ('τc', lambda r: r.tau_c_s, 'tau_c_s'),
        ('stretch', lambda r: r.stretch, 'stretch'),
    ], 'Rh (τc)'),
}

# The note codes that say the value shown is the bound the fit imposed, not a measurement.
# A replicate row reports its mean without a ± when any contributing fit carries one of
# these about the row's note target, since a spread over bounds measures no
# reproducibility. The linear cumulant's µ₂ is Koppel's estimate, never a bound, so the
# withhold reads these codes only.
_BOUND_NOTE_CODES = ('moment_on_bound', 'parameter_on_bound', 'baseline_on_bound')

_DLS_PARAM_UNITS = {
    'Rh': 'nm', 'Rh (fast)': 'nm', 'Rh (slow)': 'nm',
    'Rh (τc)': 'nm', 'Rh (⟨τ⟩)': 'nm',
    'Γ': 's⁻¹', 'Γ (fast)': 's⁻¹', 'Γ (slow)': 's⁻¹',
    'PDI': '', 'β': '', 'τc': 's', 'stretch': '',
}


def _written_rh_se(rh_stats, decline: Optional[str] = None) -> Optional[float]:
    """The ± a replicate average writes beside its Rh: the statistic's SD/√N where it holds
    one, None where it holds none or the set is declined (no value written). The one home of
    the written ±: the row `_write_replicate_rh` stores and the summary's closing line
    (`rh_written_pm`) both read it."""
    return unc.se_or_none(rh_stats.sem) if decline is None else None


class _ReplicateAveraging:
    """`Controller`'s replicate averaging and the write of a Run's value onto its sample: a
    mixin with no `__init__` and no state of its own."""

    # ----------------------------------------------------------------------
    # DLS replicate averaging (user-initiated; never automatic)
    # ----------------------------------------------------------------------
    def _the_one_sample(self, lms: List[LoadedMeasurement]) -> Optional[str]:
        """The sample every run of a replicate selection belongs to; ValueError when the
        runs span two or more samples, naming each run with its sample and the remedy.

        Repeats of one condition are runs of one sample, and averaging is no way to pool
        two samples: they may hold different properties (a viscosity, a solute index),
        so their runs' mean describes neither. The rule for every averaging path; the
        replicate identity check (`check_replicate_identity`) stays behind it."""
        by_sample: Dict[Optional[str], List[LoadedMeasurement]] = {}
        for lm in lms:
            by_sample.setdefault(lm.sample_id, []).append(lm)
        if len(by_sample) == 1:
            return next(iter(by_sample))
        names = []
        for sid, members in by_sample.items():
            sample = self.workspace.samples.get(sid)
            where = sample_display_name(sample) if sample is not None else None
            names += [repr(measurement_display_name(lm, sample=where)) for lm in members]
        raise ValueError(
            f"Averaging needs replicates from one sample, and the selection spans "
            f"{len(by_sample)} samples: {', '.join(names)}. Move the runs into one sample "
            f"first, or select within one sample.")

    def average_dls_correlograms(self, item_ids: List[str]) -> str:
        """Average true replicate correlograms into a new, tagged DLS measurement.

        Channel-by-channel mean of g2 - 1 over the selected replicates, which must be
        runs of one sample (`_the_one_sample`) sharing an identical lag grid and
        matching identity and optics -- including concentration and Mw fraction, see
        `check_replicate_identity`; their temperatures are recorded, never compared, as
        the average's records `replicate_temperatures_K` and
        `replicate_temperature_span_K`, and their amplitudes as
        `replicate_amplitude_spread` and `replicate_amplitude_worst`. The result is a
        run of their sample, made like any other (`add_loaded`) -- it flows through the
        sidebar, the DLS tab and session JSON like any other -- tagged
        `derived_kind='replicate_average'` with `derived_from` listing its sources, its
        values tagged 'replicate'. It composes its sample's viscosity and other
        sample-owned values at build, as its runs do. Its own fields are the first
        replicate's, so it is analysable at once -- except the label, the mean count
        rate and the vendor records: the rate is the replicates' mean whenever every one
        has a rate (tagged 'replicate:mean'), and those records describe a file the
        average does not have; its solvent index keeps its runs' tag and record only
        where the runs holding its value agree (`_carry_solvent_provenance`). Returns the
        new item_id.

        Note this produces the cleaner POINT-ESTIMATE curve; the defensible Rh ±
        comes from `average_dls_results` (the spread across per-replicate fits).
        """
        lms = self._require_dls_items(item_ids)
        _refuse_an_average_as_a_repeat(lms)
        sample_id = self._the_one_sample(lms)
        meas = [self.workspace.build(lm.item_id) for lm in lms]
        avg = dls_engine.average_replicate_correlograms(meas)   # raises on mismatch

        # The averaging above enforced agreement on the identity fields
        # `check_replicate_identity` compares. Every other run field is inherited from the
        # FIRST replicate: the temperature, which the check records rather than compares
        # (the span is recorded below), and the solvent index, not compared (the check's
        # docstring; the parameters are the user's, invariant 3). The LABEL is not
        # inherited: it names ONE replicate, so the average is 'avg of N' until the user
        # labels it. The count rate follows its own rule, below. The sample's identity (its
        # wavelength too) names only the sample the average joins and its values' condition.
        sample = self.workspace.samples[sample_id]
        params = {k: v for k, v in lms[0].committed_params.items()
                  if k not in ('label', self._MEAN_CR_KEY)}
        params.update(polymer_name=sample.polymer_name, solvent_name=sample.solvent_name,
                      wavelength_nm=sample.wavelength_nm)
        # The pooled temperatures and their span, a record on every average (a zero span
        # included): combination doctrine rule 2 records temperature, never refuses it.
        params['replicate_temperatures_K'] = list(avg.identity.temperatures_K)
        params['replicate_temperature_span_K'] = avg.identity.temperature_span_K
        # The per-run amplitudes, recorded as two numbers on every average: their spread
        # (the sample SD of a_i, whose mean is 1) and the run furthest from 1, by name and
        # signed deviation. A datum, never a flag or a note.
        amps = np.asarray(avg.run_amplitudes, dtype=float)
        if np.all(np.isfinite(amps)):
            worst = int(np.argmax(np.abs(amps - 1.0)))
            params['replicate_amplitude_spread'] = float(np.std(amps, ddof=1))
            # The run by its bare name and its item id, so the record keeps naming that
            # run after another takes the name (`core.naming.replicate_amplitude_text`).
            params['replicate_amplitude_worst'] = [bare_measurement_name(lms[worst]),
                                                   float(amps[worst] - 1.0),
                                                   lms[worst].item_id]
        raw = {
            'delay_times_s': [float(x) for x in avg.delay_times_s],
            'correlogram': [float(x) for x in avg.mean_g2m1],
            # per-channel SD across replicates, kept for reference (ignored by build())
            'g2m1_sd': [float(x) for x in avg.sd_g2m1],
        }
        # The replicates share one lag grid (`check_replicate_identity`), so a per-channel
        # sample time they ALL carry, identically, is the average's too. Any replicate
        # without one, or a disagreement, leaves the average without: the fit then
        # derives a stand-in and says so, rather than inheriting one run's layout.
        stated = [lm.raw.get('sample_times_s') for lm in lms]
        if all(s is not None for s in stated) and all(
                np.allclose(s, stated[0], rtol=1e-9, atol=0.0) for s in stated[1:]):
            raw['sample_times_s'] = [float(x) for x in stated[0]]
        # The run duration follows the same rule: each replicate is one run of that length
        # and averaging divides the variance by their number, leaving Eq. (9)'s relative
        # shape and its T as they were -- so a duration every replicate states, identically,
        # is the average's; any other case leaves it off and the fit says so.
        durations = [lm.raw.get('duration_s') for lm in lms]
        if all(d is not None for d in durations) and len(set(durations)) == 1:
            raw['duration_s'] = float(durations[0])
        # No vendor record is carried: the average has no file of its own, so nothing may
        # offer one run's scalar as "the file's own mean count rate". The solvent index
        # carries its runs' tag and record, as a derived point's index does.
        carried, records = _carry_solvent_provenance(params, lms,
                                                     ('solvent_refractive_index',))
        params.update(records)
        # The mean count rate: the mean of the replicates' committed rates, tagged
        # 'replicate:mean', whenever every one has a usable rate, however far apart they
        # lie. It sets the fits' noise weighting, for which the runs' mean is nearer each
        # run's rate than the classical limit no rate would run; an average never enters
        # a derived static point (`_refuse_an_average_as_a_repeat`), so no intensity scale
        # rests on it. The rates are recorded whenever any run has one, their spread
        # whenever all do.
        rates = [usable_rate(lm.committed_params.get(self._MEAN_CR_KEY)) for lm in lms]
        mean_rate = None
        if any(r is not None for r in rates):
            params['replicate_count_rates_cps'] = [None if r is None else float(r)
                                                   for r in rates]
            if all(r is not None for r in rates):
                params['replicate_count_rate_spread'] = float(
                    derived_sls.pairwise_rate_spread(rates))
                mean_rate = float(np.mean(rates))
        new_id = self.add_loaded('dls', raw, params, sample_id=sample_id,
                                 origin='replicate')
        new = self.workspace.measurements[new_id]
        new.derived_from = list(item_ids)
        new.derived_kind = 'replicate_average'
        if mean_rate is not None:
            # At the condition `add_loaded` tagged the average's other values with.
            carried[self._MEAN_CR_KEY] = Tag('replicate:mean', run_condition(
                params['solvent_name'], params.get('temperature_K'),
                params.get('wavelength_nm')))
            new.working_params[self._MEAN_CR_KEY] = mean_rate
            new.committed_params[self._MEAN_CR_KEY] = mean_rate
        for field_name, tag in carried.items():
            check_tag(field_name, tag)
            new.working_tags[field_name] = tag
            new.committed_tags[field_name] = tag
        # Its name is 'avg of N', which reads its sources, set after it joined.
        self.workspace.refresh_name_discriminators()
        return new_id

    def average_sls_series(self, item_ids: List[str]) -> Dict[str, Any]:
        """Average repeat SLS series angle by angle, each group of repeats into a new
        series of their sample; returns the summary the GUI shows.

        The selection must be two or more SLS series of one sample (`_the_one_sample`),
        none of them an average (`_refuse_an_average_as_a_repeat`) or a static series
        derived from DLS runs, whose every point is already its runs' mean at that angle.
        It is grouped by Mw fraction and concentration identity
        (`round_concentration_for_identity`), the series with no concentration entered one
        group and the solvent blanks (c = 0) another: the user's selection is what says
        such series are repeats. Each group lists its series in load order, the sample's
        series and then its blanks as `Workspace.blank_candidates` lists them, never the
        selection's order. Each group of two or more is checked as a repeat set
        (`analysis.sls_replicate.check_series_replicate_identity`) before any average is
        made, so a refusal of any kind, each naming the series and the remedy, leaves the
        workspace and every mask as they were; a group of one is left as it is and named.

        Each average (`analysis.sls_replicate.average_replicate_series`: at each angle the
        mean intensity, the standard error of that mean and the count of series) is a run
        of the sample made like any other (`add_loaded`, its values tagged 'replicate'),
        with `derived_kind` 'replicate_average' and `derived_from` its sources in load
        order. Its run fields are its first source's, less the label, which names one
        series (until the user labels it, it is named as an average of its N series,
        `core.naming.measurement_name`), and any blank pick, since a
        pick names one source's blank: the average is referenced against the blank its
        sources resolve to (`core.workspace.resolve_series_blank`). Its solvent index keeps
        its sources' tag and record only where they agree (`_carry_solvent_provenance`).
        Its records: the sources' temperatures and their span, recorded and never refused,
        and the largest relative difference between them at one angle with that angle,
        absent where an intensity is not positive.

        An average with a concentration entered, or none, is ticked in the SLS tab's
        Concentrations list on making (`show_series`), which unticks its sources and every
        other average built from one of them: the SLS fits read it in their place. An
        average of blanks gets no tick: it joins the sample's blanks as an extra, the slot
        unchanged, and a series an automatic rule paired with one of its sources is
        referenced against it from then on, a pick never moved.

        Returns ``{'item_ids', 'groups', 'switches', 'text'}``: the new ids in load order;
        one dict per group (`item_id`, None for a group of one; `source_ids`;
        `concentration_g_per_mL` and `mw_fraction`, its first series'; `blanks`; `spread`,
        `spread_angle_deg` and `temperature_span_K`, None for a group of one; and
        `source_blank_ids`, the blanks its sources use where they differ, else empty);
        the series whose blank the act switched (`BlankSwitch`); and the summary's text,
        composed here so the GUI composes nothing.
        """
        ws = self.workspace
        ids = list(dict.fromkeys(item_ids))
        if len(ids) < 2:
            raise ValueError(
                f"SLS series averaging needs at least two series, got {len(ids)}.")
        lms: List[LoadedMeasurement] = []
        for iid in ids:
            lm = ws.measurements.get(iid)
            if lm is None:
                raise ValueError(f"No run {iid!r}.")
            if lm.kind != 'sls':
                raise ValueError(
                    f"SLS series averaging takes SLS series; "
                    f"{measurement_display_name(lm)!r} is a DLS run. Average DLS runs "
                    f"with 'Average correlation functions'.")
            lms.append(lm)
        _refuse_an_average_as_a_repeat(lms)
        for lm in lms:
            if lm.derived_kind == self.DERIVED_SLS_KIND:
                raise ValueError(
                    f"{measurement_display_name(lm)!r} is a static series derived from DLS "
                    f"runs: each of its points is already the mean of its runs at that "
                    f"angle, so it cannot enter an average. Derive one series from all "
                    f"the runs instead.")
        sid = self._the_one_sample(lms)
        sample = ws.samples[sid]
        chosen = set(ids)
        groups: Dict[Tuple[Any, Any], List[LoadedMeasurement]] = {}
        for lm in [*ws.sample_measurements(sid, 'sls'), *ws.blank_candidates(sid)]:
            if lm.item_id in chosen:
                p = lm.committed_params
                groups.setdefault((p.get('mw_fraction'), round_concentration_for_identity(
                    p.get('concentration_g_per_mL'))), []).append(lm)
        if not any(len(group) >= 2 for group in groups.values()):
            raise ValueError(
                f"No two of the selected series are repeats of one concentration: each is "
                f"alone at its concentration and Mw fraction ("
                f"{', '.join(repr(measurement_display_name(lm)) for lm in lms)}). Select "
                f"two or more series at one concentration, or two or more with none "
                f"entered.")
        planned = []
        for group in groups.values():
            if len(group) < 2:
                planned.append((group, None, None))
                continue
            meas = [ws.build(lm.item_id) for lm in group]
            names = [measurement_display_name(lm) for lm in group]
            sls_replicate.check_series_replicate_identity(meas, names=names)
            planned.append((group, meas, names))

        blanks_before = self._series_blanks_now()
        made = []
        for group, meas, names in planned:
            if meas is None:
                made.append((group, None, None))
                continue
            avg = sls_replicate.average_replicate_series(meas, names=names)
            params = {k: v for k, v in group[0].committed_params.items()
                      if k not in ('label', 'solvent_blank_item_id')}
            params.update(polymer_name=sample.polymer_name, solvent_name=sample.solvent_name,
                          wavelength_nm=sample.wavelength_nm)
            carried, records = _carry_solvent_provenance(params, group,
                                                         ('solvent_refractive_index',))
            params.update(records)
            rec = avg.record
            params['replicate_temperatures_K'] = list(rec.temperatures_K)
            params['replicate_temperature_span_K'] = rec.temperature_span_K
            if rec.spread is not None:
                params['replicate_intensity_spread'] = rec.spread
                params['replicate_intensity_spread_angle_deg'] = rec.spread_angle_deg
            m = avg.measurement
            raw = {
                'angles_deg': [float(a) for a in m.angles_deg],
                'intensities': [float(x) for x in m.intensities],
                # Each point's replicate record, as a derived static series stores it: the
                # standard error of its mean (None where the series agree exactly there)
                # and the number of series it averages.
                'intensity_se': [float(v) if math.isfinite(v) else None
                                 for v in m.intensity_se],
                'replicate_counts': [int(n) for n in m.replicate_counts],
            }
            new_id = self.add_loaded('sls', raw, params, sample_id=sid, origin='replicate')
            new = ws.measurements[new_id]
            new.derived_from = [lm.item_id for lm in group]
            new.derived_kind = 'replicate_average'
            for field_name, tag in carried.items():
                check_tag(field_name, tag)
                new.working_tags[field_name] = tag
                new.committed_tags[field_name] = tag
            made.append((group, new, rec))
        # Its name is 'avg of N', which reads its sources, set after it joined.
        ws.refresh_name_discriminators()
        for group, new, _rec in made:
            if new is not None and new.item_id in sample.sls_item_ids:
                fraction = new.committed_params.get('mw_fraction')
                # A point hidden on one of its series stays hidden on the average. A point
                # of a series with a concentration is hidden by its concentration and angle,
                # so on every series there, the average included; one of a series the mask
                # keys by its item id (no concentration entered, or one the data model
                # refuses) is hidden on that series alone, so it is carried to the average's
                # id at the same angle (`mask_point`), the one treatment for both. The
                # average's mean still holds every series' value there: the program keeps no
                # point mask per series, and the angle is hidden, not averaged without it.
                mask = self.sls_masks.get((sid, fraction))
                sources = {lm.item_id for lm in group}
                for iid, angle in sorted(mask.masked_series_points if mask else ()):
                    if iid in sources:
                        self.mask_point(sid, SeriesId(new.item_id), angle, fraction)
                # The program's tick, which keeps the clicks just carried (`_show_series`).
                self._show_series(sid, SeriesId(new.item_id), True, fraction)
        switches = self._series_blank_switches(blanks_before, {})
        return self._sls_average_summary(sid, made, switches)

    def _sls_average_summary(self, sid: str, made, switches) -> Dict[str, Any]:
        """`average_sls_series`'s return, from what it `made` (each group, its average or
        None, and the average's `SLSReplicateRecord`) and the blank `switches` it caused:
        the structured groups and the summary's sentences."""
        ws = self.workspace
        labels = blank_labels(ws.blank_candidates(sid))
        out_groups: List[Dict[str, Any]] = []
        lines: List[str] = []
        unaveraged: List[str] = []
        any_series = False
        for group, new, rec in made:
            first = group[0].committed_params
            entry = {'item_id': None,
                     'source_ids': [lm.item_id for lm in group],
                     'concentration_g_per_mL': first.get('concentration_g_per_mL'),
                     'mw_fraction': first.get('mw_fraction'),
                     'blanks': group[0].item_id not in ws.samples[sid].sls_item_ids,
                     'spread': None, 'spread_angle_deg': None, 'temperature_span_K': None,
                     'source_blank_ids': []}
            out_groups.append(entry)
            if new is None:
                unaveraged.append(measurement_display_name(group[0]))
                continue
            entry.update(item_id=new.item_id, spread=rec.spread,
                         spread_angle_deg=rec.spread_angle_deg,
                         temperature_span_K=rec.temperature_span_K)
            what = ('solvent blanks' if entry['blanks'] else
                    'series with no concentration'
                    if entry['concentration_g_per_mL'] is None else 'series')
            sources = ', '.join(measurement_name(lm) for lm in group)
            spread = replicate_intensity_spread_text(new)
            spread = (spread[:1].upper() + spread[1:] if spread else
                      'No spread figure: an intensity is not positive')
            # The new measurement is named by its axes alone here: its display name already
            # says "avg of N", which beside the count read "avg of 3 averages 3 series".
            axes = SEP.join(measurement_axes(new))
            lines.append(f"{axes + ': ' if axes else ''}{len(group)} {what} averaged into "
                         f"one run ({sources}). {spread}; "
                         f"{replicate_temperature_span_text(rec.temperature_span_K)}.")
            if entry['blanks']:
                continue
            any_series = True
            used: Dict[str, int] = {}
            for lm in group:
                blank, _how = ws.solvent_reference_for(lm.item_id)
                if blank is not None:
                    used[blank.item_id] = used.get(blank.item_id, 0) + 1
            if len(used) > 1:
                entry['source_blank_ids'] = list(used)
                blank, how = ws.solvent_reference_for(new.item_id)
                lines.append(self._sls_average_blank_sentence(
                    new, blank, how, used, labels,
                    an_average_among_them=any(is_replicate_average(ws.measurements[b])
                                              for b in used)))
        if unaveraged:
            lines.append(f"Left unaveraged, with no repeat among the selected series: "
                         f"{', '.join(unaveraged)}.")
        if any_series:
            lines.append("The SLS fits now read each average in place of its series; tick "
                         "one of those series in the SLS tab's Concentrations list to read "
                         "it again instead.")
        switch_text = self.blank_switch_message(switches, past=True)
        if switch_text:
            lines.append(switch_text)
        return {'item_ids': [new.item_id for _g, new, _r in made if new is not None],
                'groups': out_groups, 'switches': switches, 'text': '\n'.join(lines)}

    @staticmethod
    def _sls_average_blank_sentence(new: LoadedMeasurement, blank, how: str,
                                    used: Dict[str, int], labels: Dict[str, str],
                                    an_average_among_them: bool = False) -> str:
        """The summary's sentence for an average whose sources use different blanks
        (`used`: blank item id -> how many of its sources use it): the blank it is
        referenced against instead, the blanks its sources use with how many use each, and
        the way to one blank for all of them. Where one of those blanks is itself an
        average (`an_average_among_them`), they cannot be averaged again
        (`_refuse_an_average_as_a_repeat`), so the way named is the series' Solvent blank
        row. Otherwise: averaging those blanks pairs every series an
        automatic rule paired with one of them with that average (`resolve_series_blank`'s
        last step), a pick staying as the user made it; once all of the average's sources
        use one blank, the average is referenced against it too ('auto:sources') and its
        excess is the mean of its sources' excesses, whatever the counts. The sentence
        promises no more than that: where a source keeps a pick, the average's blank is
        whatever the rules then give it."""
        name = measurement_display_name(new)
        where = ('no measured blank' if blank is None else
                 f"{labels[blank.item_id]}, the average of the sample's reference blank"
                 if how == 'auto:average' else
                 f"{labels[blank.item_id]}, the sample's reference blank")
        named = ' and '.join(f"{labels[b]} ({n} of them)" for b, n in used.items())
        head = (f"{name} is referenced against {where}: its series use different blanks, "
                f"{named}. ")
        if an_average_among_them:
            return head + ("One of those blanks is itself an average, so they cannot be "
                           "averaged again; the average follows its series once they all "
                           "use one blank, which their Solvent blank row on the Data tab "
                           "sets.")
        return head + ("Averaging those blanks pairs each series not paired by hand with "
                       "the averaged blank, and the average follows its series once they "
                       "all use one blank.")

    def dls_average_writes_rh(self, method: str) -> bool:
        """Does 'Average derived results' with this method write a sample Rh?

        Exactly the parametric methods with one unambiguous Rh mode; double-exp
        and the distribution methods are report-only (`_DLS_PARAM_SPECS` /
        `_average_distribution_results`). The GUI's ask-first confirm keys on
        this, so it can never fire for a run that writes nothing."""
        spec = _DLS_PARAM_SPECS.get(method)
        return bool(spec and spec[1])

    def average_inputs_text(self, method: str, *, cumulant_order: Optional[int] = None,
                            distribution_kwargs: Optional[dict] = None) -> str:
        """The fit settings a replicate average of `method` runs on, in one sentence, and
        for an inversion a second naming its amplitude floor: the Settings values when
        nothing was copied (None), else the copy the averaging prompt took from the
        Correlogram tab (the order) or the Distribution tab (the inversion's fields and
        its floor). '' for a method with no such settings (single, double, KWW).

        ONE computation behind the prompt's "the Settings values" line, the summary's
        note and -- through `_average_detail` -- the written row's label, so what the
        prompt showed, what ran and what was recorded cannot disagree."""
        if method == 'cumulant':
            if cumulant_order is None:
                return f'Fitted at the Settings cumulant order ({self.settings.cumulant_order}).'
            return f"Fitted at the Correlogram tab's cumulant order ({int(cumulant_order)})."
        if method not in INVERSION_METHODS:
            return ''
        # Through the one seed home either way, as the replicate fits are
        # (`_fit_distribution_replicate`), so a key the copy lacks reads as the fit runs it.
        if distribution_kwargs is None:
            kw, whose = self._seed_distribution_kwargs({}, method), 'the Settings values'
        else:
            kw = self._seed_distribution_kwargs(dict(distribution_kwargs), method)
            whose = "the Distribution tab's values"
        weighting = kw.get('weighting')
        parts = [f"Rh grid {kw['rh_min_nm']:g}–{kw['rh_max_nm']:g} nm "
                 f"({int(kw['n_grid'])} points)",
                 f"residual weighting {weighting or 'sourced (default)'}"]
        if method == 'contin':
            selector = {'gcv': f"GCV (γ = {kw.get('gcv_gamma'):g})",
                        'lcurve': 'L-curve corner',
                        'ftest': f"F-test (probability to reject "
                                 f"{kw.get('ftest_prob_reject'):g})"}.get(
                kw.get('alpha_method'), str(kw.get('alpha_method')))
            parts.append(f"α swept from {kw['alpha_min']:g} to {kw['alpha_max']:g}, "
                         f"selected by {selector}")
        # The floor is a sentence of its own: it has no Settings entry, so it is not one
        # of "the Settings values", and the replicate fits ran with it either way.
        return (f"Inverted on {whose}: {'; '.join(parts)}. "
                f"Amplitude floor {float(kw['amplitude_floor']) * 100:g} %.")

    def _average_detail(self, n_runs: int, method: str, cumulant_order: Optional[int],
                        region: Optional[RegionState], temperature_span_K: float) -> str:
        """The parenthetical a written replicate-average Rh carries -- its run count and
        method, the cumulant ORDER it ran at (named whether it came from Settings or the
        Correlogram tab, since an order-1 average has no PDI to caveat it), the region
        when the box was ticked, and the averaged fits' temperature span when it is nonzero.
        The span is a record, never a reliability clause: temperature is recorded across
        replicates, not refused (combination doctrine rule 2, core/data_models.py)."""
        parts = [f'{n_runs} runs', method]
        if method == 'cumulant':
            order = (self.settings.cumulant_order if cumulant_order is None
                     else int(cumulant_order))
            parts.append(f'order {order}')
        if region is not None:
            parts.append(REGION_LABEL)
        if temperature_span_K > 0.0:
            parts.append(replicate_temperature_span_text(temperature_span_K))
        return ', '.join(parts)

    def average_dls_results(self, item_ids: List[str], method: str,
                            tau_min_s: Optional[float] = None,
                            tau_max_s: Optional[float] = None,
                            write_to_sample: bool = True, *,
                            region: Optional[RegionState] = None,
                            cumulant_order: Optional[int] = None,
                            distribution_kwargs: Optional[dict] = None) -> Dict[str, Any]:
        """Fit each replicate independently and report the mean +/- SD/sqrt(N), the
        statistic `analysis.dls.average_fit_parameters` computes (and
        `average_distribution_peaks` for a distribution method's peaks).

        This is the repeat-measurement path (its sources are cited at
        `average_fit_parameters`) and the only DLS dynamic +/- the platform reports at
        a single angle and concentration (the Gamma vs q^2, D vs c and mode-family
        lines report their own, from points at several angles or concentrations): the
        uncertainty is the spread across
        genuine repeats, never a covariance from one correlogram (whose lag
        channels are correlated, Schaetzel 1990). Each replicate is fit on its OWN
        grid with the shared tau window, so -- unlike correlogram averaging -- the
        grids need not be identical. The IDENTITY fields must still match, and are
        checked by the same `check_replicate_identity` the correlogram path uses
        (polymer, solvent, angle, wavelength, concentration, Mw fraction, analyzer
        geometry): "repeats of one condition" is what makes the spread an uncertainty
        rather than a systematic difference. Temperature is recorded, not compared: a
        nonzero span joins the summary's notes and the written row's label. The runs
        must be runs of one sample (`_the_one_sample`), whose refusal names the remedy:
        a run loaded into another sample, by a separate load of a partial identity, a
        0.1 C bucket edge or a deliberate split, is moved into the sample first.

        `method` is one of 'cumulant', 'single', 'double', 'kww' (parametric) or
        'nnls', 'contin', 'lognormal' (distribution). For the parametric methods
        with a single unambiguous Rh (cumulant, single, kww) the averaged Rh +/- SE
        is written into the sample's SampleResult (provenance-labeled, never
        overwriting a hand-entered Rh). Double-exponential (two modes) and the
        distribution methods (variable peak count) are reported in the returned
        summary only. The distribution methods average their peaks positionally
        (Rh-ascending) and warn when replicates disagree on the peak count (see
        `_average_distribution_results`). Returns a summary dict the GUI renders
        (and the validation asserts on). Each parameter row carries `se_withheld`: None,
        or the note saying why its +/- is withheld though its spread exists -- a row whose
        value is the bound the fit imposed in any contributing fit (a note of
        `_BOUND_NOTE_CODES` about the row's note target: the cumulant PDI on mu2's bound,
        the KWW stretch on a wall), that fit having measured none. The note is the first
        such fit's, the fits on the bound counted under its `where`.

        The summary's `polarization_state` is the state the runs are tagged with
        (`_runs_polarization`), for the dialog to label. An average of VH-tagged runs is
        computed and reported as any average is, and writes no Summary row (clearing the
        one an earlier average of this key wrote), offers no candidate and stores no Rh on
        the sample: the rule the pooled lines and the Mode Map's VH families follow.

        THE AVERAGING PROMPT'S TWO CHOICES arrive here. `region` is the DLS analysis
        region when its "use the Correlogram tab's delay window and baseline" box was
        ticked (None when not): each replicate is then fitted on its own reading of it.
        `cumulant_order` / `distribution_kwargs` are the one-time copy of the Correlogram
        tab's order or the Distribution tab's fields, taken when the prompt's copy box was
        ticked; None runs on the Settings values. Either way the summary's `notes` say
        which settings and which region the fits read, and a written Summary row names
        the order it ran at.
        """
        lms = self._require_dls_items(item_ids)
        # The runs a written row rests on: the whole selection (`_write_replicate_rh`).
        selection = [lm.item_id for lm in lms]
        sids = {self._sample_id_of(iid) for iid in item_ids}
        fractions = {lm.committed_params.get('mw_fraction') for lm in lms}
        sample_id = next(iter(sids)) if len(sids) == 1 else None
        fraction = lms[0].committed_params.get('mw_fraction')
        # A call that could write the sample's row withdraws it on a refusal
        # (`_withdraw_on_refusal`), the selection's own refusals included, when the
        # selection names the one average it would replace: one sample, one Mw fraction.
        # One spanning samples or fractions names none, and a report-only or multi-mode
        # call writes nothing.
        writes = (write_to_sample and self.dls_average_writes_rh(method)
                  and sample_id is not None and len(fractions) == 1)
        with (self._withdraw_on_refusal(replicate=(sample_id, fraction, method))
              if writes else contextlib.nullcontext()):
            _refuse_an_average_as_a_repeat(lms)
            # All replicates must belong to one sample (we write one Rh to one sample).
            self._the_one_sample(lms)
            # THE identity check, shared with the correlogram path. It is needed here because
            # `sample_group_key` deliberately drops concentration (a Zimm ladder is ONE
            # sample), so the single-sample test above cannot see a ladder -- and pooling
            # per-replicate fits across concentrations is not an ISO 22412 replicate statistic.
            # Built once and reused by the fit loop below; the distribution branch is the
            # exception, rebuilding inside `_average_distribution_results` rather than taking a
            # changed signature for one cheap dataclass.
            meas = [self.workspace.build(lm.item_id) for lm in lms]
            identity = dls_engine.check_replicate_identity(meas)   # raises on mismatch
            span_K = identity.temperature_span_K
            polarization = self._runs_polarization(lms)
            region_kw = self._region_inputs(lms, method, region)
            # The dialog's lines: which settings the fits read (an operational sentence, not a
            # note about a result), then the notes -- the region, the temperatures, the runs
            # left out and each contributing fit's relayed notes. The region's notes are
            # placed at `at` once the fits are done, read off the runs averaged alone.
            notes: List[Any] = [n for n in (self.average_inputs_text(
                method, cumulant_order=cumulant_order,
                distribution_kwargs=distribution_kwargs),) if n]
            at = len(notes)
            if span_K > 0.0:
                # A record, never a flag: temperature is recorded across replicates, not
                # refused (combination doctrine rule 2, core/data_models.py).
                temps = identity.temperatures_K
                lo, hi = float(min(temps)), float(max(temps))
                notes.append(Note('temperature_span', (), {'lo': lo, 'hi': hi, 'span': hi - lo}))

            # Distribution methods yield a VARIABLE number of size-distribution peaks (not a
            # fixed parameter set), so replicate averaging aligns their peaks positionally
            # (Rh-ascending) instead of by name. They are report-only (no single Rh written).
            if method in INVERSION_METHODS:
                summary = self._average_distribution_results(
                    lms, method, sample_id, fraction,
                    replicate_kwargs={lm.item_id: {**(distribution_kwargs or {}),
                                                   **region_kw.get(lm.item_id, {})}
                                      for lm in lms})
                notes[at:at] = self.region_notes(
                    region, [region_kw.get(iid, {}) for iid in summary.pop('averaged_ids')])
                summary['notes'] = [*notes, *summary['notes']]   # the fits' relayed notes last
                summary['polarization_state'] = polarization
                return summary

            # Per-method extraction: name -> (unit, value), plus which name is the Rh
            # to write back. `primary_rh` is None for multi-mode methods.
            specs, primary_rh = _DLS_PARAM_SPECS[method]
            order_run = (self.settings.cumulant_order if cumulant_order is None
                         else int(cumulant_order))
            if method == 'cumulant' and order_run < 2:
                # Order 1 fits a single decay rate and reports no PDI (NaN by construction).
                # The all-or-nothing drop below would discard every replicate for a quantity
                # the order does not produce, so at order 1 the PDI row is not averaged --
                # the rule the Gamma-vs-q^2 table applies to an order-1 point's PDI tag.
                specs = [spec for spec in specs if spec[0] != 'PDI']
            window = {'tau_min_s': tau_min_s, 'tau_max_s': tau_max_s}
            if method == 'cumulant' and cumulant_order is not None:
                window['order'] = int(cumulant_order)

            per_param: Dict[str, List[float]] = {name: [] for name, _getter, _t in specs}
            averaged_T: List[float] = []   # temperatures of the fits that reach the mean
            relayed: List[tuple] = []   # (run name, its passive notes) of each contributing fit
            entered: List[Dict[str, Any]] = []   # what each contributing fit used
            sent: List[Dict[str, Any]] = []   # the region's kwargs of each contributing fit
            n_ok = 0
            n_on_bound: Dict[str, int] = {}   # per row: contributing fits whose value is a bound
            bound_notes: Dict[str, Note] = {}   # per row: the first such fit's bound note
            n_flagged = 0            # contributing fits whose Rh is UNUSABLE (outside the
                                     # technique's size range -- `_dls_rh_promotable`); a
                                     # merely flagged Rh (PDI, lag window) is written WITH its
                                     # flag (CLAUDE.md invariant 4: flag, not refuse)
            flag_notes: List[tuple] = []   # every flagged contributing fit's precondition
                                           # notes, usable or not: the dialog's verdict and the
                                           # Table-2 row's
            flagged_note = ''        # the first UNUSABLE fit's own clauses, whatever its cause. Only
                                     # finite-Rh fits reach this count (a NaN Rh drops the fit
                                     # in the vals loop below), which USED to mean only the
                                     # size_range_check wording could appear -- the
                                     # missing-viscosity note always rode a NaN. The
                                     # undecayed-mode criterion is a third
                                     # producer and leaves the Rh FINITE, so the cause is no
                                     # longer knowable here and the message below must not
                                     # name one.
            for lm, m in zip(lms, meas, strict=True):
                try:
                    # The shared window, with this replicate's own reading of a checked
                    # region laid over it (its window and its baseline).
                    res = self._fit_one_replicate(
                        m, method, {**window, **region_kw.get(lm.item_id, {})})
                except Exception as exc:  # noqa: BLE001 — replicate isolation
                    if region is not None:
                        # A replicate the checked region left unfittable is named, as the
                        # pooled fits and DDLS name theirs; unchecked, the count says it.
                        notes.append(_left_out_note(measurement_display_name(lm),
                                                    _refusal_causes(exc)))
                    continue                       # a single failed fit just drops out
                # Skip a converged-but-flagged-failed fit (single/double/kww carry it).
                if getattr(res, 'success', True) is False:
                    continue
                vals = {}
                ok = True
                for name, getter, _target in specs:
                    val = getter(res)
                    if val is None or not math.isfinite(float(val)):
                        ok = False
                        break
                    vals[name] = float(val)
                if not ok:
                    continue
                for name, val in vals.items():
                    per_param[name].append(val)
                n_ok += 1
                entered.append(_fit_inputs(res))
                sent.append(region_kw.get(lm.item_id, {}))
                # A fit whose value for a row IS the bound it imposed measured none there (the
                # cumulant PDI on mu2's bound, the KWW stretch on a wall). Read by the note's
                # code and the row's note target, never by a boolean beside it; counted after
                # the all-or-nothing drop, so only a contributing fit counts.
                for name, _getter, target in specs:
                    bound = next((n for code in _BOUND_NOTE_CODES
                                  for n in find_notes(res, code, about=target)),
                                 None) if target is not None else None
                    if bound is not None:
                        n_on_bound[name] = n_on_bound.get(name, 0) + 1
                        bound_notes.setdefault(name, bound)
                averaged_T.append(m.temperature_K)   # the label's span: these fits' only
                relayed.append((measurement_display_name(lm), _passive_note_objects(res)))
                # Counted AFTER the all-or-nothing drop, so a fit that never reached the mean
                # is never counted against it. Per member, where a pooled line judges its own
                # value, because the methods differ: a repeat average's premise is that every
                # member measures one quantity, so a member outside the size range fails it
                # for the set (four fits at 30 nm and one at 2e4 nm average to 4152 nm,
                # inside the range), while a line's points are decay rates. The promotability
                # test reads the value the ladder averages, each method's primary-Rh field.
                if primary_rh is not None and not _rh_value_promotable(vals.get(primary_rh)):
                    n_flagged += 1
                    flagged_note = flagged_note or '; '.join(dict.fromkeys(
                        render(n) for n in find_notes(res, kind='precondition',
                                                      fails='rh_reliable')
                        if n.code not in SCALE_CODES))
                # The notes behind the Rh's flag only, never one about another value (a
                # negative PDI's), so the average names no cause its Rh does not rest on.
                if not getattr(res, 'rh_reliable', True):
                    flag_notes.append(find_notes(res, kind='precondition', fails='rh_reliable'))
            notes[at:at] = self.region_notes(region, sent)
            # The average is the only surface showing its number, so each contributing fit's
            # passive notes reach it, the runs that carried each named in its `where` -- notes,
            # not verdicts: no value or flag moves.
            notes.extend(_relayed_notes(relayed))
            # And its VERDICT: every flagged contributing fit, counted, each cause once with its
            # count and value range, on every arm, written or report-only -- the dialog may be
            # the only surface (a double exponential is never written). The notes a written
            # row carries, so the dialog and the row state one verdict. The value and its
            # +/- are unchanged.
            verdict = _replicate_verdict_notes(flag_notes, n_ok)

            parameters = []
            rh_stats = None
            rh_withheld = None       # the written Rh's bound note, when one withholds its ±
            # A spread over bound residue (runs differ there at ~1e-12) is not a
            # reproducibility spread, so a row's +/- is withheld whenever any fit measured
            # none for it; the mean stays, a computed value with its disclosure
            # (flag-not-refuse, CLAUDE.md invariant 4). The reason is the first such fit's
            # own bound note, the fits on the bound counted under its `where`.
            averaged = dls_engine.average_fit_parameters(
                {name: per_param[name] for name, _getter, _target in specs},
                on_bound=n_on_bound)
            for p in averaged:
                row = {
                    'name': p.name, 'unit': _DLS_PARAM_UNITS.get(p.name, ''),
                    'mean': p.mean, 'sd': p.sd, 'sem': p.sem, 'n': p.n,
                    'se_withheld': (_with_where(bound_notes[p.name], WHERE_COUNT.format(
                        n=p.n_on_bound, total=p.n, what='fits')) if p.n_on_bound else None),
                    # Why the row's ± is absent beside its mean, the reason its replicate
                    # statistic gave (`AveragedParameter.sem_absent`).
                    'pm_absent': no_pm_notes(('sem', p.mean, p.sem, p.sem_absent)),
                }
                parameters.append(row)
                if p.name == primary_rh:
                    # The withheld view, so a bound note about the Rh row withholds the
                    # written ± as it withholds the dialog's, and names why on the label
                    # and in the reason the written Rh's absent ± carries.
                    rh_withheld = row['se_withheld']
                    rh_stats = replace(p.stats, sd=p.sd, sem=p.sem, sem_absent=p.sem_absent)

            # The flag is DERIVED from the reason, never tracked beside it. Tracked
            # independently, a chain covering only some causes lets the pair travel as
            # (False, None), which the dialog renders as SILENCE about the sample Rh. One
            # computation, one representation, so a future arm cannot set one without the
            # other. The chain is exhaustive by construction; `n` is tested BEFORE finiteness
            # because `replicate_mean_se([])` returns mean=nan with n=0, and "no usable fits"
            # is a different message from a saturated mean.

            # WHICH ARMS CLEAR A PREVIOUS WRITE: carried by WHICH CALL BUILDS THE REASON, never
            # a second flag beside it (the two-representation drift the paragraph above names).
            #   * `_decline_and_clear` -- A REFUSAL ANALOGUE, NO AVERAGE FORMED (n == 0 save for
            #     a missing viscosity, n < 2, `n_flagged`): the previous average goes, a pick stays.
            #   * `_write_replicate_rh(decline=...)` -- NO VALUE (every run lacks a viscosity, or
            #     the mean is not finite): a NaN row, the promotion the tier rule's unusable arm.
            #   * a plain assignment -- NOTHING THIS CALL COULD WRITE: report-only, multi-mode,
            #     the defensive arm.

            # The refusal analogues sit in the first group because a refused run withdraws
            # what it would have replaced (`_withdraw_on_refusal`'s docstring is the rule's
            # home): a tau window that suits no replicate is the same mistake on which a
            # refused Correlogram re-run withdraws its fit, and one re-run restores the
            # average. The missing-viscosity arm is the pooled lines' NaN with `no_viscosity`,
            # matched by cause: a family of analyses answers "a run lacks X" one way.

            # Clearing at all is the consistent behaviour rather than the destructive one
            # because `upsert_sample_rh_row` keys on `replicate_source_set(method, fraction)`,
            # NOT on which runs were averaged -- so a SUCCESSFUL re-average already replaces
            # its predecessor in silence, and without this a failed attempt would protect
            # state a successful one destroys. Keying the row by the run selection, so two
            # averages coexist as pickable candidates, is a roadmap feature.
            rh_skip_reason: Optional[str]
            rh_replaced_pick: Optional[str] = None   # label of a pick the write replaced
            if not write_to_sample:
                rh_skip_reason = ("averaging was run in report-only mode; the sample Rh "
                                  "was not touched.")
            elif primary_rh is None:
                rh_skip_reason = (f"{method} has more than one Rh mode; not written to "
                                  f"the sample (shown above only).")
            elif polarization == 'VH':
                # Depolarized runs give no Rh to the sample (the docstring): the average is
                # reported above, and one an earlier call wrote for this key goes.
                rh_skip_reason = self._decline_and_clear(
                    sample_id, fraction, method,
                    "the runs are depolarized (VH), so their average is not written to "
                    "the sample.")
            elif rh_stats is None:                      # pragma: no cover - defensive
                # Unreachable today: `primary_rh` is one of the method's own spec names
                # for all four parametric methods, so the loop above always sets this.
                # Kept so a future _DLS_PARAM_SPECS entry that names a field it does not
                # emit degrades to a disclosure rather than an AttributeError below.
                rh_skip_reason = (f"{method} reported no {primary_rh} statistics; not "
                                  f"written to the sample.")
            # Neither count message may name `primary_rh` as the thing that failed. The
            # drop loop above is ALL-OR-NOTHING across the whole spec list -- one non-finite
            # sibling (cumulant's PDI, any of kww's three) drops a replicate whose primary
            # Rh was perfectly good -- so "produced a usable {primary_rh}" would be a false
            # statement inside the very disclosure this method exists to make.
            elif rh_stats.n == 0:
                # No count here: `rh_stats.n` and `n_ok` are equal by construction, so a
                # parenthetical would always read "0 of N" -- which the summary's second
                # line already prints. A viscosity-less sample is named as the cause when
                # it is one, in the `no_viscosity` note's own words: every fit then converges
                # yet NaNs its Rh, and the generic sentence would misread as a fitting failure.
                if all(m.viscosity_Pa_s is None for m in meas):
                    no_viscosity = Note('no_viscosity', ('rh_nm',))
                    rh_skip_reason = self._write_replicate_rh(
                        sample_id, fraction, rh_stats, method,
                        detail=self._average_detail(len(lms), method, cumulant_order,
                                                    region, temperature_span_K=0.0),
                        row_notes=(no_viscosity,), decline=render(no_viscosity),
                        fit_inputs=_merged_fit_inputs(entered), runs=selection)
                else:
                    rh_skip_reason = self._decline_and_clear(
                        sample_id, fraction, method,
                        "no replicate produced a complete parameter set; every fit "
                        "either failed or returned a non-finite value.")
            elif rh_stats.n < 2:
                rh_skip_reason = self._decline_and_clear(
                    sample_id, fraction, method,
                    f"only {rh_stats.n} replicate produced a complete "
                    f"parameter set (at least two are needed for a ±); "
                    f"check the excluded fits.")
            elif not math.isfinite(rh_stats.mean):
                cause = (f"the averaged {primary_rh} is not a finite number "
                         f"(the replicate values overflowed)")
                rh_skip_reason = self._write_replicate_rh(
                    sample_id, fraction, rh_stats, method,
                    detail=self._average_detail(
                        rh_stats.n, method, cumulant_order, region,
                        temperature_span_K=max(averaged_T) - min(averaged_T)),
                    row_notes=_rh_row_notes(verdict),
                    decline=f"{cause}.", clause=cause,
                    fit_inputs=_merged_fit_inputs(entered), runs=selection)
            # Last, because it presumes a finite mean over at least two fits. An out-of-range
            # size reaching SampleResult.rh_nm travels on into rho = Rg/Rh, the Cross-Sample
            # tables and the scaling plots CARRYING A ±, dressing a number outside what DLS can
            # establish as a precise one (invariant 8). Declining the write stops that at one
            # point rather than teaching every downstream consumer the same flag.

            # Nothing is lost but the durable promotion: the mean ± SEM and n are printed in the
            # averaging summary above, every per-replicate Rh stays in the Correlogram table,
            # Summary Table 1 and the per-fit export, and the user can enter the mean by hand
            # -- which is the escape, since raising the threshold is not something a user of
            # the shipped app can do. Precedence: `_write_replicate_rh`'s
            # own "already hand-entered or picked" guard lives inside the `else` below, so a
            # sample with BOTH reports the size reason. Both end in "not written".
            elif n_flagged:
                rh_skip_reason = self._decline_and_clear(
                    sample_id, fraction, method,
                    f"{n_flagged} of {rh_stats.n} averaged fits returned an Rh flagged as "
                    f"unreliable, so the mean is reported above but not written to the sample; "
                    f"set the sample Rh yourself if you mean to use it. One of them: "
                    f"{flagged_note}")
            else:
                # The picks of another source, read BEFORE the write, and of those the
                # ones the write moved, read AFTER it: the promotion replaces a pick of
                # another source and refreshes a pick of this same average, and the
                # summary names only a replacement -- the disclosure is unconditional,
                # per the tier rule's confirm/disclose split (SampleResult docstring).
                before = self.picks_a_run_would_replace(
                    sample_id, fraction, ('rh',),
                    source=replicate_rh_key(replicate_source_set(method, fraction)))
                rh_skip_reason = self._write_replicate_rh(
                    sample_id, fraction, rh_stats, method,
                    detail=self._average_detail(
                        rh_stats.n, method, cumulant_order, region,
                        temperature_span_K=max(averaged_T) - min(averaged_T)),
                    row_notes=_rh_row_notes(verdict),
                    clause=(render(rh_withheld, surface='export') if rh_withheld is not None
                            else ''),
                    fit_inputs=_merged_fit_inputs(entered), runs=selection)
                replaced = self.picks_a_run_replaced(sample_id, fraction, before)
                if rh_skip_reason is None and replaced:
                    rh_replaced_pick = replaced[0][1]
            rh_written = rh_skip_reason is None

            return {
                'method': method,
                'sample_id': sample_id,
                'fraction': fraction,
                'n_replicates': len(lms),
                'n_fit_ok': n_ok,
                'n_averaged': n_ok,            # the fits counted as fitted are those averaged
                'parameters': parameters,
                'peaks': None,                 # parametric methods have no peak list
                'verdict': verdict,
                'rh_written': rh_written,
                # Whether the Rh written carries a ±: the summary's closing line names one
                # only beside one.
                'rh_written_pm': rh_written and _written_rh_se(rh_stats) is not None,
                'rh_skip_reason': rh_skip_reason,
                'rh_replaced_pick': rh_replaced_pick,
                'notes': notes,
                'polarization_state': polarization,
            }

    def _average_distribution_results(self, lms, method: str, sample_id: str,
                                      fraction: Optional[str], *,
                                      replicate_kwargs: Optional[Dict[str, dict]] = None
                                      ) -> Dict[str, Any]:
        """Average a distribution method's PEAKS across replicates, positionally.

        Each replicate is fitted (NNLS / CONTIN / lognormal) and its peaks resolved
        (`find_distribution_peaks`, already Rh-ascending). Only the peaks at or above the
        amplitude floor the fits ran with are lined up: a peak carrying `low_amplitude`
        is left out, so a small lobe present in some runs and not others cannot shift
        the size order, and one record (`low_amplitude_left_out`) counts the peaks left
        out over every replicate. A replicate whose every peak is below the floor lines up
        nothing and is left out of the average, yet its fit succeeded: it counts among the
        fits that did (`n_fit_ok`), apart from the runs averaged (`n_averaged`, every count
        of runs below the summary's header), and a record (`replicates_below_floor`)
        counts it. A fit whose scan returns no peak at all (a seed-shaped fit, which the
        scanner refuses) counts in neither. The lined-up peaks are aligned by
        **order of appearance** (`analysis.dls.average_distribution_peaks`): position k averages the k-th-smallest-Rh peak over
        every replicate that lined up at least k peaks, and the peak counts compared
        for `peak_count_varies` are the lined-up ones. Per position we report
        Rh = mean ± SD/√N (Theory-and-Equations-Guide §6.4, replicate mean/SEM) of each
        peak's POSITION, its lobe's geometric mean (`DistributionPeak.mean_rh_nm`), never
        the node with the most weight, which is quantized to the Rh grid. Where every
        averaged peak carries its weight on one interior node, the position IS a node and
        the ± carries the grid's resolution in quadrature (`replicate_mean_se`'s
        `resolution`, `one_node_resolution_log_step`), and a record about the ±
        (`grid_resolution_in_pm`) in the position's `notes` says so; a one-node peak on the
        grid's first or last node gets no term, and carries the `grid_end` precondition
        instead. Also reported: the mean intensity weight, and how many runs resolved it.
        Each position also carries the verdict of the peaks it averages: `rh_reliable`
        False and their causes in `notes`, each with the runs that hold it, when any input
        peak's own verdict is down (the grid's end, the size range, the decay); no value
        moves. The summary's `verdict` holds the notes the dialog states after the peaks:
        `peak_count_varies` when the runs disagree on the peak count (positional alignment
        can misalign where a run misses a peak, so the user inspects the distribution
        overlay), then CONTIN's flagged fits counted (`_replicate_verdict_notes`). A
        replicate set fitted under different residual weights says so as a record. The
        summary's `weighting` holds the residual-weighting forms the averaged fits
        recorded, each once in the order met, a fit recording none left out (`()` when
        none did): a value, beside the record, never a verdict.

        Distribution peaks are **report-only**: nothing is written to the sample
        (the peak positions of an ill-posed inversion are regularization-dependent;
        the cross-run SD is an honest spread but should not silently feed ρ). To get
        an averaged Rh that feeds ρ, average the correlograms and fit that one curve.
        """
        per_replicate_peaks = []           # list of (Rh-ascending) peak lists
        per_replicate_dists = []           # the DistributionResult each list came from
        per_replicate_names = []           # the run each list came from
        averaged_ids = []                  # and its item id
        n_fitted = 0                       # fits that resolved a peak, lined up or not
        n_averaged = 0                     # of those, the fits that lined up a peak
        edge_notes: List[tuple] = []       # each flagged contributing fit's preconditions
        weight_forms: List[str] = []       # the recorded form of each contributing fit
        relayed: List[tuple] = []          # (run name, its passive notes), the same fits
        n_left_out = 0                     # sub-floor peaks left out, over every replicate
        floors: List[float] = []           # the floor each fit that resolved a peak ran with
        for lm in lms:
            m = self.workspace.build(lm.item_id)
            try:
                # `replicate_kwargs` are the prompt's copied fields and this replicate's
                # reading of a checked region; the seed home fills the rest from Settings.
                res = self._fit_distribution_replicate(
                    m, method, **(replicate_kwargs or {}).get(lm.item_id, {}))
                dist = getattr(res, 'distribution', res)   # ContinResult wraps it
                found = dls_engine.find_distribution_peaks(dist)
            except Exception:  # noqa: BLE001 — replicate isolation
                continue                   # a single failed fit just drops out
            peaks = [pk for pk in found if not _peak_below_amplitude_floor(pk)]
            n_left_out += len(found) - len(peaks)
            if found:
                floors.append(float(dist.amplitude_floor))
                n_fitted += 1
            if not peaks:
                continue                   # incl. seed-shaped fits: the scanner refuses them
            per_replicate_peaks.append(peaks)
            per_replicate_dists.append(dist)
            per_replicate_names.append(measurement_display_name(lm))
            averaged_ids.append(lm.item_id)
            n_averaged += 1
            # Counted AFTER the peak guard, so the caveat's numerator counts only fits
            # that contribute to the average (its denominator). The flag is CONTIN's alpha
            # verdict; an NNLS or lognormal fit carries no such precondition.
            edge_notes.append(find_notes(res, kind='precondition', fails='alpha_reliable'))
            weight_forms.append(getattr(dist, 'weighting', '') or '')
            # The passive notes off the result as the engine returned it -- the object
            # `_snapshot_distribution` records a single run's notes from.
            relayed.append((measurement_display_name(lm), _passive_note_objects(res)))

        counts = [len(p) for p in per_replicate_peaks]
        peaks_out = []
        for pos in dls_engine.average_distribution_peaks(per_replicate_peaks,
                                                         per_replicate_dists):
            k = pos.position - 1
            # The input peaks' own size verdicts (`DistributionPeak.rh_reliable`: the grid's
            # end, the size range, the decay), the position's verdict; the value and its ±
            # are unchanged.
            flagged_k = [(per_replicate_names[i],
                          find_notes(per_replicate_peaks[i][k], kind='precondition'))
                         for i in pos.replicates if not per_replicate_peaks[i][k].rh_reliable]
            stats = pos.stats
            # What the ± holds, read off the term that entered it, never tracked beside it.
            resolution = ((Note('grid_resolution_in_pm', ('rh_sem',)),)
                          if stats.resolution_u is not None else ())
            peaks_out.append({
                'position': pos.position,
                'rh_mean': stats.mean, 'rh_sd': stats.sd, 'rh_sem': stats.sem,
                'rh_n': stats.n,
                # Why the position's ± is absent beside its mean, as the parameter rows say
                # it (`ReplicateStats.sem_absent`).
                'pm_absent': no_pm_notes(('rh_sem', stats.mean, stats.sem, stats.sem_absent)),
                # The parameter rows' key (`average_dls_results`): None, or why the ± is
                # withheld though its spread exists. No rule withholds a peak's ± today.
                'se_withheld': None,
                'weight_mean': pos.weight_mean,
                'n_resolved': pos.n_resolved, 'n_total': n_averaged,
                # The position's verdict and the causes behind it, each flagged input
                # peak's preconditions with its run named (`_relayed_notes`), then the
                # record of what its ± holds.
                'rh_reliable': not flagged_k,
                'notes': (*_relayed_notes(flagged_k), *resolution),
            })

        # The verdict the dialog states after the peaks, as notes: the peak counts
        # disagreeing (positional alignment can misalign when a run misses a peak), then
        # the flagged fits counted out of those averaged, each cause once. The count names
        # no cause: not every flagged fit's note is an edge (an L-curve "no corner", an
        # F-test note on an interior pick); the causes after it do. The single-run surfaces
        # carry the CONTIN sweep-edge caveat, so the average does not read as a clean
        # statistic. Each position's flagged peaks are stated on the position's own lines.
        verdict = ((Note('peak_count_varies', (), {'lo': min(counts), 'hi': max(counts)}),)
                   if counts and len(set(counts)) > 1 else ())
        verdict += _replicate_verdict_notes(edge_notes, n_averaged)
        notes = list(_relayed_notes(relayed))
        forms = tuple(dict.fromkeys(weight_forms))     # each fit's form once, in order met
        if len(forms) > 1:
            # A record, beside the relayed ones and off the ⚠ line: the inversion result is
            # dropped above, and a fit whose sourced weight could not be formed ran under the
            # older weight before entering the mean. A fallback weight fails no verdict.
            notes.append(Note('mixed_weightings', (), {
                'forms': forms, 'counts': tuple(weight_forms.count(f) for f in forms)}))
        if n_left_out:
            # Every replicate is refitted above with the one floor the prompt copied (or
            # the seed home's), so its fits share one floor by construction; no run can
            # differ from another in it.
            notes.append(Note('low_amplitude_left_out', (),
                              {'n': n_left_out, 'floor': floors[0]}))
        if n_fitted > n_averaged:
            # Fits that succeeded with every peak below that one floor.
            notes.append(Note('replicates_below_floor', (),
                              {'n': n_fitted - n_averaged, 'floor': floors[0]}))

        return {
            'method': method,
            'sample_id': sample_id,
            'fraction': fraction,
            'n_replicates': len(lms),
            'n_fit_ok': n_fitted,
            'n_averaged': n_averaged,
            # The runs averaged, by item id, in the order met: the runs the region's notes
            # count (`average_dls_results`, which takes the key off the summary).
            'averaged_ids': tuple(averaged_ids),
            'parameters': [],
            'peaks': peaks_out,
            'verdict': verdict,
            'rh_written': False,
            'rh_skip_reason': (
                f"{method.upper()} peaks are reported only, not written to the "
                f"sample. For an averaged Rh that feeds ρ, use 'Average correlation "
                f"functions' and fit that curve."),
            'rh_replaced_pick': None,      # report-only: nothing written or replaced
            'notes': notes,
            # What the averaged fits ran under, as values; a fit recording no form adds none.
            'weighting': tuple(f for f in forms if f),
        }

    def _fit_distribution_replicate(self, m, method: str, **kw):
        """Fit one replicate with a distribution method and return the engine's
        result as-is (CONTIN's ContinResult keeps its sweep-edge flags; the caller
        unwraps `.distribution`). Takes `run_distribution`'s Settings seeds from their
        one home -- a replicate is fitted the way a single run is -- but does not
        touch the results cache. An explicit kwarg (a copied field, a region's window or
        baseline) wins over its seed."""
        kw = self._seed_distribution_kwargs(kw, method)
        if method == 'nnls':
            return dls_engine.fit_nnls(m, **kw)
        if method == 'lognormal':
            return dls_engine.fit_lognormal(m, **kw)
        if method == 'contin':
            return dls_engine.fit_contin(m, **kw)
        raise ValueError(f"Unknown distribution method {method!r}.")

    def _require_dls_items(self, item_ids: List[str]) -> List[LoadedMeasurement]:
        """Fetch the loaded measurements for averaging, or raise a clear error."""
        if len(item_ids) < 2:
            raise ValueError(
                f"Replicate averaging needs at least two runs, got "
                f"{len(item_ids)}.")
        lms = []
        for iid in item_ids:
            lm = self.workspace.measurements.get(iid)
            if lm is None:
                raise ValueError(f"No run {iid!r}.")
            if lm.kind != 'dls':
                # Named, not id'd: unlike the branch above, this measurement exists.
                raise ValueError(
                    f"Replicate averaging is DLS-only; "
                    f"{measurement_display_name(lm)!r} is {lm.kind!r}.")
            lms.append(lm)
        return lms

    def _fit_one_replicate(self, m, method: str, window: Dict[str, Any]):
        """Fit one replicate with the chosen dynamic method and the shared window.

        The replicate's committed count rate and sample times ride on `m` itself
        (`LoadedMeasurement.build(sample)`), so every cumulant fit in the program is the same
        fit, with one set of instrument inputs (`analysis/dls/angular.py::fit_point`)."""
        window = {**window}   # don't mutate the caller's dict
        if method == 'cumulant':
            # From the one seed home, the order among them -- unless the averaging
            # prompt's copy of the Correlogram tab's order rides in `window`.
            return dls_engine.fit_cumulants(m, **self._seed_cumulant_kwargs(window))
        window.pop('order', None)
        window.setdefault('skip_initial_channels', self.settings.skip_initial_channels)
        if method == 'single':
            return dls_engine.fit_single_exponential(m, **window)
        if method == 'double':
            return dls_engine.fit_double_exponential(m, **window)
        if method == 'kww':
            return dls_engine.fit_kww(m, **window)
        raise ValueError(f"Unknown averaging method {method!r}.")

    def _decline_and_clear(self, sample_id: str, fraction: Optional[str],
                           method: str, reason: str) -> str:
        """Build a skip reason for an arm that ALSO clears a previous write.

        One call produces both halves, so "did this arm clear?" and "what does the
        user get told?" cannot drift apart -- the same discipline `_write_replicate_rh`
        follows by returning its reason rather than setting a flag beside it. The
        group split, and why only these arms clear, is documented at the ladder.
        """
        cleared = self._clear_replicate_rh(sample_id, fraction, method)
        return reason if cleared is None else f'{reason} {cleared}'

    def _clear_replicate_rh(self, sample_id: str, fraction: Optional[str],
                            method: str) -> Optional[str]:
        """Remove a previous replicate average for this (method, fraction).

        Returns a sentence naming what was cleared, or None when there was nothing
        to clear -- so the caller can disclose it instead of dropping a value in
        silence.

        The inverse of `_write_replicate_rh`, half for half: BOTH functions touch the
        Table-2 row unconditionally, and BOTH gate the `SampleResult` half. The two
        gates are not the same predicate, deliberately -- the write declines a
        promotion over a 'user'/'picked' Rh, while the clear additionally requires the
        stored value to BE the row it is deleting, because that field is shared with the
        gamma-q2 and concentration-extrapolation writers and the row is not.

        WHAT IT IS ALLOWED TO TOUCH. The durable Table-2 row is keyed, so deleting it
        is unambiguous. The `SampleResult` slot is NOT keyed -- it is one field that
        several paths write -- so the `SampleResult` half is cleared only when the
        stored value IS the row being deleted: `rh_source == 'computed'` AND
        `rh_nm == row.rh_nm`. Both were assigned from the same `float(rh_stats.mean)`,
        so exact equality holds by construction. That ties the clear to the artifact
        instead of sniffing `rh_label` for a prefix, and it protects a 'computed' Rh
        written by the gamma-q2 or concentration-extrapolation paths, which share the
        field but not the row. A 'user' Rh is never touched -- the same value
        `_write_replicate_rh` declines to overwrite -- and a 'picked' Rh is spared
        HERE too: this clear also runs on the run-decline path, a failure, and
        destroying a pick is reserved for the deliberate acts that invalidate it
        (a successful Run of another source the user presses replaces it and one of
        its own source refreshes it, `SampleResult`'s tier rule; a cumulant switch clears it,
        key-matched, after a confirm). Note the write guard protects only the PROMOTION: its
        row write, like the deletion here, is unconditional.

        THE SENTENCE IS BUILT FROM WHICH HALVES ACTUALLY RAN. The
        two deletions sit under different predicates, so one unconditional "has been
        cleared" is a FALSE statement in exactly the arm the guard exists to protect:
        a user who picked this same average in Cross-Sample would be told it was
        cleared while it stayed on the sample and kept feeding rho with its +/-. Each
        return below describes the state it is returning from, so the disclosure and
        the stored state cannot disagree -- the same discipline the skip-reason ladder
        follows for `rh_written`.
        """
        row = self.workspace.remove_sample_rh_row(
            sample_id, 'replicate_avg', replicate_source_set(method, fraction))
        if row is None:
            return None
        r = self.workspace.samples[sample_id].result_for(fraction)
        gone = f'The previous replicate average for this method ({row.rh_nm:.4g} nm)'
        if r.rh_source == 'computed' and r.rh_nm == row.rh_nm:
            # Back to SampleResult's own defaults, field for field -- NOT to a
            # hand-picked "empty" state. One definition of "clear a stored
            # quantity": `reset_result_quantity` (which also nulls the key).
            reset_result_quantity(r, 'rh')
            return f'{gone} has been cleared.'
        if r.rh_nm is None:
            return f'{gone} has been removed from Summary Table 2.'
        # Reached when the sample Rh came from somewhere else: an explicit pick, a
        # hand-entered value, or another 'computed' writer (gamma-q2, concentration
        # extrapolation) that shares the field but not the row. Naming the value and its
        # provenance keeps this from reading as "nothing happened". It deliberately does
        # NOT claim the retained value came from a DIFFERENT source: that is false where the
        # sample holds an earlier run of this same average (pick it in Cross-Sample,
        # re-average, decline), and deciding it here would mean sniffing `rh_label` against
        # a spelling it has two of. Printing `rh_label` says more and is always true.
        return (f'{gone} has been removed from Summary Table 2. The sample Rh is '
                f'unchanged: it still holds {r.rh_nm:.4g} nm'
                f'{f" ({r.rh_label})" if r.rh_label else ""}.')

    def picks_a_run_would_replace(self, sample_id: str, fraction: Optional[str],
                                  quantities, *, source: tuple) -> List[tuple]:
        """(quantity, label) for each explicitly picked value an explicit Run that
        writes (sample, fraction) would replace (the Runs the tier rule lists).

        `source` is the Run's own key (kind, source_id) (`_is_run_source`), and has no
        default, so no caller can ask without naming it: such a Run of the source a pick
        names refreshes that pick and keeps it picked, and only a pick of another
        source is replaced (the tier rule:
        `SampleResult`'s docstring; the write: `_write_run_value`). ONE computation
        behind the ask-first confirm AND the disclose-after line. The confirm asks before
        the Run, so it cannot know a Run whose own value proves unusable, which then
        replaces nothing the confirm named; the disclose-after line reads the stored state
        (`picks_a_run_replaced`), so the disclosure never disagrees with the write. Read on
        the GUI main thread before
        the worker dispatch; the passive `auto_select_*` refreshers still spare every
        deliberate tier and never consult this."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        out = []
        for q in quantities:
            if (getattr(r, f'{q}_source') == 'picked'
                    and getattr(r, RESULT_VALUE_FIELDS[q]) is not None
                    and not _is_run_source(r, q, *source)):
                out.append((q, getattr(r, f'{q}_label') or q))
        return out

    def picks_a_run_replaced(self, sample_id: str, fraction: Optional[str],
                             before) -> List[tuple]:
        """The entries of `before`, the run's `picks_a_run_would_replace` list, whose
        pick the run actually replaced: those no longer 'picked' now.

        Read from state, not intent: a run that failed before its write leaves every pick
        in place and names none, and one that failed after a successful write still
        names what it replaced. The disclose-after line reads this."""
        r = self.workspace.samples[sample_id].result_for(fraction)
        return [(q, lbl) for q, lbl in before
                if getattr(r, f'{q}_source') != 'picked']

    def picks_a_run_may_unlist(self, run_key: tuple) -> List[tuple]:
        """The picks a Run may leave unlisted, read before it, `run_key` the key the Run
        stores its result under: a distribution fit's ('distribution', item_id, method),
        whose peaks are keyed on their lobe's maximum grid point, so a Run refreshes a
        pick whose key it still lists and lists none on a grid that no longer holds the
        peak's highest grid point, or a form-factor fit's ('form_factor', sample_id,
        model, fraction), whose explicit picks among an ambiguous fit's solutions are
        keyed on their parameters (its across-shape value and its best solution are
        refreshed by key). One
        (sample_id, fraction, quantity, kind, source_id, value, label) per picked value of
        those sources; a pick the Run refreshes, a peak's or a resolved form-factor
        solution's, is among them, named only when the Run left it as it was. Read, never
        created: a fraction with no result holds no pick."""
        if run_key[0] == 'distribution':
            _kind, item_id, method = run_key
            lm = self.workspace.measurements.get(item_id)
            sid = self._sample_id_of(item_id) if lm is not None else None
            if sid is None:
                return []
            fraction = lm.committed_params.get('mw_fraction')
            quantities, kinds, prefix = ('rh',), ('dls_distribution_peak',), f'{method}@{item_id}#'
        elif run_key[0] == 'form_factor':
            _kind, sid, model, fraction = run_key
            # Every key a form-factor candidate of the sample's own fit mints starts 'ff_'
            # (`_ff_source_id`, the consensus key); a value picked from another sample of
            # the material is keyed under that sample's id, and no Run here is its source.
            quantities, prefix = ('mw', 'rg'), 'ff_'
            kinds = _form_factor_kinds(model)
        else:
            raise ValueError(f'No unlisted-pick scope for a {run_key[0]!r} run.')
        sample = self.workspace.samples.get(sid)
        r = sample.fraction_results.get(fraction) if sample is not None else None
        if r is None:
            return []
        out = []
        for q in quantities:
            kind, source_id = getattr(r, f'{q}_kind'), getattr(r, f'{q}_source_id')
            value = getattr(r, RESULT_VALUE_FIELDS[q])
            if (getattr(r, f'{q}_source') == 'picked' and kind in kinds and value is not None
                    and isinstance(source_id, str) and source_id.startswith(prefix)):
                out.append((sid, fraction, q, kind, source_id, value,
                            getattr(r, f'{q}_label') or q))
        return out

    def picks_a_run_unlisted(self, before) -> List[tuple]:
        """(sample_id, fraction, quantity, label) for each entry of `before`, the Run's
        `picks_a_run_may_unlist` list, that the Run left as it was and whose candidate,
        its key and its value, the builders no longer list: named on the Run's tab and
        never re-aimed at a key the pick does not hold (the tier rule, `SampleResult`'s
        docstring). A pick the Run refreshed
        holds the listed candidate's value, so it is not named. Read on the GUI main
        thread after the Run, through the memoized builders."""
        out = []
        for sid, fraction, q, kind, source_id, value, label in before:
            sample = self.workspace.samples.get(sid)
            r = sample.fraction_results.get(fraction) if sample is not None else None
            if r is None or (getattr(r, f'{q}_source'), getattr(r, f'{q}_kind'),
                             getattr(r, f'{q}_source_id'),
                             getattr(r, RESULT_VALUE_FIELDS[q])) != (
                                 'picked', kind, source_id, value):
                continue
            if not any((c.kind, c.source_id, c.value) == (kind, source_id, value)
                       for c in self.candidates_for(q, sid, fraction)):
                out.append((sid, fraction, q, label))
        return out

    def _write_run_value(self, sample_id: str, fraction: Optional[str], quantity: str,
                         source: tuple, write: Callable[[Any, str], None], *,
                         usable: bool, refresh_only: bool = False,
                         pressed: bool = True) -> Optional[str]:
        """Write one quantity an explicit Run produced onto (sample, fraction), at the
        tier the tier rule gives it (`SampleResult`'s docstring), and return that tier,
        or None when nothing was written.

        A 'user' value is spared. A 'picked' value whose key names the Run's own
        `source` ((kind, source_id), `_is_run_source`) stays 'picked' and takes the
        Run's value; any other value, a pick of another source included, is written
        'computed'. `pressed` False marks a Run the program makes, not one the user
        pressed (the SLS tab's re-run after a mask edit): it leaves a pick of another
        source as it is, writing nothing, and writes every other value as a pressed Run
        does. `refresh_only` writes the first case alone, for a Run that refreshes
        a pick and writes no value of its own. `usable` is the caller's test of the
        Run's own value, read from that value's own home (`_rh_value_promotable` for a
        DLS Rh, `_sls_run_value_usable` for an SLS value, `_ff_mw_offered` for a
        form-factor solution), which may refuse a value its builder lists: an unusable
        value refreshes a pick of the Run's own source alone, never another source's pick
        or a 'computed' value,
        and is never written 'computed'; a 'computed' value of the Run's own source is
        withdrawn instead, recorded as a cleared value (`_clear_program_value`).
        `write(result, tier)` writes the whole bundle at `tier`: value, tier, label, ±
        and estimator, flags, key and notes. The quantity's cleared-value record goes
        with every write. A fraction with no result holds nothing a refresh or a
        withdrawal could touch, so neither creates one."""
        sample = self.workspace.samples[sample_id]
        if fraction not in sample.fraction_results and (refresh_only or not usable):
            return None
        r = sample.result_for(fraction)
        held = getattr(r, RESULT_VALUE_FIELDS[quantity]) is not None
        stored = getattr(r, f'{quantity}_source')
        if held and stored == 'user':
            return None
        own = held and _is_run_source(r, quantity, *source)
        keep = own and stored == 'picked'
        if not pressed and held and stored == 'picked' and not own:
            return None
        if not usable and not keep:
            if own and stored not in DELIBERATE_TIERS:
                self._clear_program_value(sample_id, fraction, quantity)
            return None
        if refresh_only and not keep:
            return None
        tier = 'picked' if keep else 'computed'
        write(r, tier)
        self._forget_cleared_value(sample_id, fraction, quantity)
        return tier

    def _write_replicate_rh(self, sample_id: str, fraction: Optional[str],
                            rh_stats, method: str,
                            detail: Optional[str] = None,
                            row_notes: Tuple[Note, ...] = (), *,
                            runs: Sequence[str],
                            decline: Optional[str] = None,
                            clause: str = '',
                            fit_inputs: Optional[Mapping[str, Any]] = None) -> Optional[str]:
        """Write the replicate-averaged Rh +/- SE into the sample, respecting a
        user override. `row_notes` are the contributing fits' verdict when any was flagged
        but usable (a PDI past the validity limit, an undecayed window), as the Summary
        row's notes (`SampleRhRow.notes`, `_replicate_verdict_notes`): the value promotes
        and the verdict rides its label, rendered from the row's notes by the shared
        `_row_suffix` as a pooled line's row is -- a flag warns, it does not withhold
        (CLAUDE.md invariant 4). The row's From text names where the value came from and
        nothing else, as its neighbours' do: the rows of one table treat their From text
        alike. `detail` is the label's parenthetical (`_average_detail`: runs, method,
        the cumulant order,
        the region), written into both the promotion and the Summary row; None is the
        bare run count and method.

        Returns the skip reason, or None when the write happened -- reason-only, so
        "was it written" has exactly one representation and cannot drift from its
        explanation.

        TWO WRITES, ONE OF THEM CONDITIONAL. The Table-2 row is a RECORD of what this
        method's replicate average currently is; the `SampleResult` slot is a PROMOTION
        of that value to "the sample's Rh". The override guard was written to protect
        the promotion, and protecting the record with it was collateral: a sample with a
        picked Rh kept a `replicate_avg` row frozen at whatever it held before the pick,
        so Summary Table 2 showed a stale average indefinitely, while a run that FAILED
        deleted that same row. Success and failure disagreed about the record in
        opposite directions; they must agree.

        So the row is written either way and only the promotion is declined. The
        promotion goes through `_write_run_value`, the tier rule's Run arm
        (`SampleResult`'s docstring): a 'user' Rh declines it; a pick of this same
        average (`replicate_rh_key`) is refreshed and stays picked; any other pick is
        replaced, and the run's summary discloses the replacement. The passive path
        stays inert: `auto_select_rh` returns early on 'user'/'picked' before it looks
        at any candidate, so a fresher row cannot climb back into the sample behind a
        pick between runs.

        `decline` marks a set that formed no finite mean (the ladder's two NaN arms in
        `average_dls_results`): the row records NaN with no ±, its cause in `row_notes`
        or, where no note names it, in `clause` on the label; the promotion is the tier
        rule's unusable arm (`SampleResult`'s docstring, which also states the line
        between it and a refusal), so a pick of this average holds the NaN and its
        cause, a 'computed' one is withdrawn and any other value stands; and `decline`
        is the reason returned, whatever was written, with the withdrawal named.
        Without `decline`, a `clause` names why a written value carries no ± (a bound
        note withholding the Rh row's, `average_dls_results`) in place of exact agreement.

        `fit_inputs` is what the fits that entered the mean used, merged
        (`SampleRhRow.fit_inputs`); the row records it and the promotion copies the row's,
        and None records none.

        `runs` is the selection the average was asked for, every run of it whether or not
        its fit entered the mean: the row is stamped with them and their committed values
        as they are at this write (`_rh_row_stamp`; `SampleRhRow.stamp_runs`), the values
        the fits read, so Cross-Sample offers it only while those runs still compose them.
        """
        # The "± = SD/√N" clause is only appended when there IS a ±: a zero spread
        # withholds the SEM, and a label naming the method beside an empty ± cell would
        # describe an uncertainty the row does not carry.
        detail = detail or f'{rh_stats.n} runs, {method}'
        mean = float(rh_stats.mean)
        value = mean if math.isfinite(mean) else float('nan')
        se = _written_rh_se(rh_stats, decline)
        # A written value with no ± says why, in the reason its replicate statistic gave
        # (`rh_stats.sem_absent`, the bound's where one withholds it); a declined set has
        # no value, its cause the word.
        pm_absent = (no_pm_notes(('rh_se', value, se, rh_stats.sem_absent))
                     if decline is None else ())
        # The ±'s basis is the repeats, counted off the statistic itself: no result here
        # records it for `core.notes.basis_pair` to read.
        stamp_runs, stamp_digest = self._rh_row_stamp(runs)
        row = SampleRhRow(
            sample_id=sample_id, source_kind='replicate_avg',
            source_set=replicate_source_set(method, fraction), rh_nm=value,
            rh_se=se, is_apparent=True,
            rh_type_label='apparent', from_label=f'replicate avg ({detail})',
            fraction=fraction, notes=tuple(row_notes) + pm_absent,
            rh_se_basis='repeats' if se is not None else '',
            rh_se_n=int(rh_stats.n) if se is not None else None,
            fit_inputs=dict(fit_inputs or {}),
            stamp_runs=stamp_runs, stamp_digest=stamp_digest)
        if decline is None:
            label = f"DLS replicate average ({detail}); "
            if se is not None:
                label += "± = SD/√N across runs (Theory Guide §6.4)"
            else:
                # Why it has none, in its note's words, and a bound's own note after it
                # where one withholds it, naming the fits on the bound.
                label += '; '.join([render(n, surface='export') for n in pm_absent]
                                   + ([clause] if clause else [])) or 'no ±'
        else:
            label = f"DLS replicate average ({detail})" + (f" — {clause}" if clause else '')
        label += _row_suffix(row)
        # The one promotion with no candidate behind it, so the key comes from the
        # shared spelling the candidate builder also uses -- see replicate_rh_key.
        key = replicate_rh_key(replicate_source_set(method, fraction))

        def promote(r, tier):
            r.rh_nm = value
            r.rh_source = tier
            # A single-angle dynamic Rh is apparent (not extrapolated to q->0, c->0).
            r.rh_apparent = True
            r.rh_label = label
            r.rh_se = se
            r.rh_se_estimator = None      # a replicate SEM is not a regression SE -> estimator-independent
            r.rh_se_basis, r.rh_se_n = row.rh_se_basis, row.rh_se_n   # ... the row's basis
            r.rh_fit_inputs = dict(row.fit_inputs)                     # ... and its fits' inputs
            set_result_key(r, 'rh', *key)
            set_value_notes(r, 'rh', _replicate_rh_notes(row))

        # Read, never created: the unusable arm writes no result where none is held.
        held = self.workspace.samples[sample_id].fraction_results.get(fraction)
        before = held.rh_nm if held is not None else None
        withdrawn = (decline is not None and before is not None
                     and held.rh_source not in DELIBERATE_TIERS
                     and _is_run_source(held, 'rh', *key))
        tier = self._write_run_value(sample_id, fraction, 'rh', key, promote,
                                     usable=_rh_value_promotable(value))
        declined = tier is None
        # The durable Summary Table-2 row, written whether or not the promotion was --
        # see the docstring. It is what `_clear_replicate_rh` is the inverse of. Its notes
        # carry the promotion's verdict: the replicate Rh candidate is built from this row,
        # so a passive re-select would otherwise drop the flag.
        self.workspace.upsert_sample_rh_row(row)
        if decline is not None:
            # The reason says what the unusable arm did to the sample, so it never reads
            # as a pick kept when the pick now holds the blank.
            if withdrawn:
                return (f'{decline} The previous replicate average for this method '
                        f'({before:.4g} nm) has been cleared.')
            if tier == 'picked':
                return (f'{decline} Your picked Rh of this average now holds no value; '
                        f'its cause is on its label.')
            return decline
        if declined:
            return ("the sample already has a hand-entered Rh, which is never "
                    "overwritten; the averaged value is recorded in Summary Table 2 "
                    "and offered in the Cross-Sample picker.")
        return None
