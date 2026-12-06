"""
app/controller_sls.py
=====================

The controller's SLS orchestration: the excess Rayleigh ratios and the solvent blank
each series is referenced against (measured or typed), the Zimm/Berry, Debye,
Guinier, single-angle, ladder, calibration-free A₂ and form-factor fits, a hand-entered
Mw, static depolarization, what each SLS fit needs before it can run, the per-sample
data mask, and the I·sin θ instrument check.

`_SLSOrchestration` is a mixin of `Controller` (`app/controller.py`): it has no `__init__`
and holds no state of its own, and its methods read the instance attributes
`Controller.__init__` sets. Qt-free (invariant 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from core.workspace import (RESULT_QUANTITY_TITLES, LoadedMeasurement, blank_labels,
                            set_result_key, set_value_notes, extrapolation_result_key)
from core.notes import Note, basis_n_max, basis_pair, copied_estimator, no_pm
from core.naming import (is_replicate_average, measurement_display_name, measurement_name,
                         sample_display_name)
from core.shape_statement import best_solution
from core.data_models import round_angle_for_identity, round_concentration_for_identity
from app.sample_state import (BlankSwitch, SeriesId, SeriesKey, SLSAngleEntry, SLSMask,
                              SLSMaskEntry, SLSSeriesRow, _same_angle, _same_concentration,
                              mask_entry_state)
from app.fit_requirements import (SLS_FIT_REQUIREMENTS, _TYPED_BLANK_FIELD,
                                  FitAvailability,
                                  _SLSFitState, _SLSSeries, _availability,
                                  _composed_values, _member_key, _series_identity,
                                  _series_key,
                                  _shown_concentration_count)
from app.cross_sample import (_fmt_r2, _series_choices, _scale_provenance, _ff_rg_offered,
                              _ff_mw_offered, _sls_run_value_usable)
from app.result_notes import (_flag_suffix, _formed_inputs_note, _input_flagged,
                              _non_scale_notes, _pm_notes, _pooled_points_dependent,
                              _scale_clauses)
from app.result_store import _LADDER_KIND, _form_factor_kinds
from app.controller_cross_sample import _ladder_source_id
from analysis import sls as sls_engine
from analysis import form_factor as ff
from analysis import depolarization as depol_engine
from analysis import utilities as util
from analysis import uncertainty as unc


# "no argument given", distinct from an explicit None (which is a legal typed-blank
# value meaning "no solvent subtraction"). Module-level so the default is one object.
_UNSET = object()

# The ellipsoid and core-shell fits' noise choices, the tokens the GUI's Noise model box and
# its Settings seed name (`analysis.sls.SHAPE_NOISE_CHOICES`).
SHAPE_NOISE_COMBINED = sls_engine.SHAPE_NOISE_COMBINED
SHAPE_NOISE_REPLICATES = sls_engine.SHAPE_NOISE_REPLICATES
SHAPE_NOISE_EQUAL_RELATIVE = sls_engine.SHAPE_NOISE_EQUAL_RELATIVE


@dataclass
class CabannesCorrectedMw:
    """The isotropic-corrected Mw = f·Mw of a sample's stored Mw
    (`Controller.cabannes_corrected_mw`), for display alone: it is never written back.
    `mw_corrected_g_per_mol` is None where no computation may read the stored Mw.
    `is_apparent` is the stored Mw's `mw_apparent`: a value formed from an apparent one is
    apparent.
    `mw_corrected_reliable` is False where the stored Mw f·Mw was formed from carries a
    failed check of its own (a scale cause aside), and `notes` then holds the count."""
    mw_g_per_mol: float                      # the stored Mw, apparent of the anisotropy
    mw_corrected_g_per_mol: Optional[float]  # f·Mw
    mw_source: str                           # the stored Mw's provenance tier
    is_apparent: bool                        # the stored Mw's `mw_apparent`
    mw_corrected_reliable: bool = True
    notes: Tuple[Note, ...] = ()


def _typed_blank_problem(i90: Optional[float], dark_count_rate: float) -> str:
    """Why a typed 90 deg solvent intensity cannot be used, or '' when it can.

    ONE predicate, shared by the commit-time courtesy check (`validate_typed_blank`)
    and by `_typed_blank_for`, where the blank is actually constructed -- so the two
    boundaries cannot be sized differently. It judges the RAW inputs; the
    finiteness of the constructed array is checked separately, on the array itself,
    because saturation is a property of the result and only the cross-product of I90
    with every angle in the series can reach it.

    Legal: empty (None) and exactly zero, both meaning "no solvent subtraction"; and
    any value at or above the dark count. Refused: anything non-finite, and anything
    strictly between zero and the dark count -- there the net solvent term
    `(I90 - d)/sin(theta)` is negative, i.e. a solvent that scatters less than the
    detector's own dark floor, which no measurement produces.
    """
    if i90 is None:
        return ''
    try:
        v = float(i90)
    except (TypeError, ValueError):
        return ('The solvent blank intensity at 90 degrees must be a number, or blank '
                'for no solvent subtraction.')
    if not math.isfinite(v):
        return ('The solvent blank intensity at 90 degrees must be finite, or blank '
                'for no solvent subtraction.')
    if v == 0.0:
        return ''
    d = float(dark_count_rate)
    if v < 0.0:
        return (f'The solvent blank intensity at 90 degrees cannot be negative '
                f'(got {v:g}). Leave it blank, or enter zero, to run with no solvent '
                f'subtraction.')
    if v < d:
        return (f'The solvent blank intensity at 90 degrees ({v:g}) is below the '
                f'committed dark count rate ({d:g}), so the net solvent intensity '
                f'would be negative. Raise the blank intensity, lower the dark count '
                f'rate on the SLS tab, or clear the blank intensity to run with no '
                f'solvent subtraction.')
    return ''


def _typed_blank_subtracts(i90: Optional[float]) -> bool:
    """Whether a typed 90 deg solvent intensity is subtracted at all: empty (None) and zero
    both mean no solvent subtraction, the rule `_typed_blank_for` builds the blank by."""
    return i90 is not None and i90 != 0.0


def _share_data(a: LoadedMeasurement, b: LoadedMeasurement) -> bool:
    """Whether two SLS series hold the same measured data, so no fit may read both: one is
    a replicate average and the other one of its recorded sources, or both are averages
    built from one or more of the same series (`app.result_notes._pooled_points_dependent`,
    the one test of that relation, over the pair). Symmetric, and False for a series and
    itself. The one predicate behind the read (`_each_average_in_place_of_its_sources`)
    and the ticks (`Controller.show_series`)."""
    return a.item_id != b.item_id and _pooled_points_dependent([a, b])


def _each_average_in_place_of_its_sources(shown: List[LoadedMeasurement]
                                          ) -> List[LoadedMeasurement]:
    """The series the SLS fits read of `shown`, the series of a (sample, fraction) the mask
    shows, in load order: every SLS fit reads an average in place of its sources, and never
    two averages built from one series. Walking `shown` in order, a replicate
    average is kept unless it shares data (`_share_data`) with an earlier kept average;
    then every series that shares data with a kept average is left out, its sources and
    each average not kept among them. A series that is no source of a kept average is
    kept beside it, being an independent measurement. So whatever the mask holds, no fit
    reads an average beside one of its own sources, or two averages that share one; no
    note is minted for it and no ± is withheld, since no fit ever reads the pair. The
    ticks keep the mask in step (`Controller.show_series`), so this rule only acts on a
    mask that shows both, as a hand-set or older one can, or one Clear mask emptied."""
    kept: List[LoadedMeasurement] = []
    for lm in shown:
        if is_replicate_average(lm) and not any(_share_data(lm, k) for k in kept):
            kept.append(lm)
    kept_ids = {k.item_id for k in kept}
    return [lm for lm in shown if lm.item_id in kept_ids
            or not (is_replicate_average(lm) or any(_share_data(lm, k) for k in kept))]


class _SLSOrchestration:
    """`Controller`'s SLS analyses, the solvent blank and the data mask: a mixin with no
    `__init__` and no state of its own."""

    # ----------------------------------------------------------------------
    # SLS analysis orchestration (uses committed calibration)
    # ----------------------------------------------------------------------
    def _blank_ids_for(self, series) -> List[str]:
        """The item_id of the blank each series resolves to, in series order
        (a series with no blank contributes nothing)."""
        out: List[str] = []
        for lm in series:
            b, _ = self.workspace.solvent_reference_for(lm.item_id)
            if b is not None:
                out.append(b.item_id)
        return out

    def solvent_blank_status(self, item_id: str, *,
                             use_working: bool = False) -> Dict[str, Any]:
        """Which solvent blank an SLS series is referenced against, and why.

        One computation behind the Data tab's dropdown tooltip and the per-series
        `blank_provenance` record the exporters print (the `mean_count_rate_status`
        pattern); the dropdown's entry labels come from `blank_labels`, the same
        helper this reads. `use_working=True` resolves the series' WORKING choice
        (an uncommitted pick), so a tooltip can describe what is selected rather
        than what the last fit used. Keys: `item_id` (the blank, or None), `source`
        ('user' / 'auto:sources' / 'auto:same-file' / 'auto:sample' / 'auto:average',
        `core.workspace.resolve_series_blank`'s -- the family:method shape of the mean
        count rate's tag, computed there and never stored), `label`
        (the blank's `blank_labels` entry within the sample's roster: 'folder/file.csv',
        extended upward where two of the sample's blanks would print alike), `differs`
        (the blank is not the sample's reference slot), `n_blanks` (how many blanks
        the sample holds -- the export names the blank whenever this exceeds one, so
        a one-file-per-sample format keeps its export strings byte-identical while a
        pooled sample discloses every series' blank), and `note` (a
        chosen `solvent_blank_item_id` that no longer resolves, else '').
        """
        blank, source = self.workspace.solvent_reference_for(
            item_id, use_working=use_working)
        lm = self.workspace.measurements.get(item_id)
        sid = self.workspace.sample_id_of(item_id)
        slot = self.workspace.solvent_reference(sid) if sid else None
        roster = self.workspace.blank_candidates(sid) if sid else []
        n_blanks = len(roster)
        params = (lm.working_params if use_working else lm.committed_params) if lm else {}
        wanted = params.get('solvent_blank_item_id')
        note = ''
        if wanted and source != 'user':
            note = ('the chosen solvent blank is no longer in this sample; '
                    'paired automatically instead')
        return {'item_id': blank.item_id if blank else None, 'source': source,
                'label': blank_labels(roster)[blank.item_id] if blank is not None else '',
                'differs': blank is not None and blank is not slot,
                'n_blanks': n_blanks, 'note': note}

    def blank_switches_on_removal(self, item_ids) -> List[BlankSwitch]:
        """Every surviving SLS series whose solvent blank changes if `item_ids` are removed.

        The one computation behind the removal confirm, computed without mutating
        anything and equal to what `remove_measurements` then does (the
        `Workspace.plan_merge` precedent): each c > 0 series of a sample losing a blank,
        or losing a source of one of its replicate averages (an average is referenced
        against the blank its sources resolve to, `core.workspace.resolve_series_blank`),
        is resolved now and through `Workspace.solvent_reference_for(..., without=item_ids)`,
        which applies the same rules to the blanks and sources that remain, and a
        difference is a `BlankSwitch`.
        Removing neither plans nothing, and so does removing a whole sample, whose series
        go with its blanks. The series carry the sample's display name only when the
        switches span more than one sample.
        A notice before the act, never a stored record of the switch: the pairing stays
        recomputed on demand by `solvent_reference_for`.
        Both blanks are named against the roster before the removal, the one the Data
        tab shows while the confirm is read.
        """
        ws = self.workspace
        ids = {iid for iid in item_ids if iid in ws.measurements}
        planned: List[Tuple[str, LoadedMeasurement, BlankSwitch]] = []
        for sid in ws.samples:
            before = ws.blank_candidates(sid)
            series = ws.sample_measurements(sid, 'sls')
            if not (any(b.item_id in ids for b in before)
                    or any(is_replicate_average(lm) and ids.intersection(lm.derived_from or ())
                           for lm in series)):
                continue
            labels = blank_labels(before)
            for lm in series:
                if lm.item_id in ids:
                    continue
                now, _ = ws.solvent_reference_for(lm.item_id)
                then, how = ws.solvent_reference_for(lm.item_id, without=ids)
                if now is None or (then is not None and then.item_id == now.item_id):
                    continue
                planned.append((sid, lm, BlankSwitch(
                    item_id=lm.item_id, series_name='',
                    from_item_id=now.item_id, from_label=labels[now.item_id],
                    to_item_id=then.item_id if then is not None else None,
                    to_label=labels[then.item_id] if then is not None else None,
                    to_source=how)))
        return self._named_switches(planned)

    def _named_switches(self, planned) -> List[BlankSwitch]:
        """`planned` [(sample id, series, BlankSwitch)] with each series named: its
        display name, prefixed by its sample's only when the switches span samples. The
        one naming of every blank-switch notice (a removal's, a merge's or a move's, a
        re-derivation's)."""
        spans = len({sid for sid, _, _ in planned}) > 1
        for sid, lm, switch in planned:
            switch.series_name = measurement_display_name(
                lm, sample=sample_display_name(self.workspace.samples[sid]) if spans
                else None)
        return [switch for _, _, switch in planned]

    def blank_switches_on_merge(self, source: str, target: str) -> List[BlankSwitch]:
        """Every SLS series whose solvent blank merging `source` into `target` would change
        (`_blank_switches_planned` over the merge planned on a copy), computed without
        mutating anything and equal to what `merge_samples` then does."""
        planned, _losses = self._planned_workspace(merges=[(source, target)])
        return self._blank_switches_planned(planned)

    def blank_switches_on_move(self, item_ids, sample_id: str) -> List[BlankSwitch]:
        """Every SLS series whose solvent blank moving `item_ids` into `sample_id` would
        change (`_blank_switches_planned` over the move planned on a copy), computed without
        mutating anything and equal to what `move_runs` then does: a series moved away from
        its blank, and one left behind or met by a blank that moves."""
        planned, _losses = self._planned_workspace(moves=(list(item_ids), sample_id))
        return self._blank_switches_planned(planned)

    def _blank_switches_planned(self, planned, *, use_working: bool = False
                                ) -> List[BlankSwitch]:
        """Every SLS series whose solvent blank differs in `planned`, a copy of the
        workspace with a gesture applied (`Controller._planned_workspace`): the blank half
        of a merge's, a move's and a commit's ask (`Controller._sample_ask`).

        Each series that is a c > 0 series now and in `planned` is resolved by
        `Workspace.solvent_reference_for` (`resolve_series_blank`, the rules' one home)
        over its sample's blanks now and over its sample's blanks in `planned`; a
        difference is a `BlankSwitch`. `use_working` resolves the series' working blank
        pick now, the one a commit will commit, so a commit's ask names what the commit
        moves and never the user's own pick in the Data tab's Solvent blank row, which the
        tab shows while the confirm is read. A series with no blank now is named when the
        gesture gives it one, which a removal never can. The series, its sample and both
        blanks are named as the Data tab shows them while the confirm is read: the series
        by its current sample, each blank against the roster it sits on now, or the planned
        one for a run that is a blank only after the gesture. A notice before the act,
        never a stored record.
        """
        ws = self.workspace
        current_labels = {}
        for sid in ws.samples:
            current_labels.update(blank_labels(ws.blank_candidates(sid)))
        planned_labels = {}
        for sid in planned.samples:
            planned_labels.update(blank_labels(planned.blank_candidates(sid)))
        switches: List[Tuple[str, LoadedMeasurement, BlankSwitch]] = []
        for sid in ws.samples:
            for lm in ws.sample_measurements(sid, 'sls'):
                new_sid = planned.sample_id_of(lm.item_id)
                if new_sid is None or lm.item_id not in planned.samples[new_sid].sls_item_ids:
                    continue                # a blank after the gesture: it subtracts nothing
                now, _ = ws.solvent_reference_for(lm.item_id, use_working=use_working)
                then, how = planned.solvent_reference_for(lm.item_id)
                if (now.item_id if now is not None else None) == (
                        then.item_id if then is not None else None):
                    continue
                switches.append((sid, lm, BlankSwitch(
                    item_id=lm.item_id, series_name='',
                    from_item_id=now.item_id if now is not None else None,
                    from_label=current_labels[now.item_id] if now is not None else None,
                    to_item_id=then.item_id if then is not None else None,
                    to_label=(current_labels.get(then.item_id,
                                                 planned_labels.get(then.item_id))
                              if then is not None else None),
                    to_source=how)))
        return self._named_switches(switches)

    @staticmethod
    def blank_switch_message(switches, *, past: bool = False) -> str:
        """The sentences naming each switching series of `switches`, '' when it is
        empty: one per series, then, when a blank remains to choose, the Data tab's
        Solvent blank row named as the way to pair it differently (the
        `sample_ask_message` precedent: the GUI composes nothing). The no-blank
        sentence names the typed 90° intensity's hand-off without reading whether one is
        set, true either way.

        Future tense for a confirm before the act (a removal's, a merge's, a move's or a
        commit's); `past` for a notice of an act done (`derive_static_points`): one
        wording home."""
        if not switches:
            return ''
        lines = []
        for s in switches:
            if s.to_item_id is None:
                lines.append(
                    f'  • {s.series_name} ' + ('lost its' if past else 'will have no')
                    + ' measured solvent blank, so the SLS tab asks before fitting it, '
                    'using the typed 90° intensity if one is set.')
            elif s.from_item_id is None:
                lines.append(f'  • {s.series_name} ' + ('now uses' if past else 'will use')
                             + f' the solvent blank {s.to_label}; it had none, so its '
                             'typed 90° intensity, if one is set, is no longer used.')
            elif past:
                lines.append(f'  • {s.series_name} switched to the solvent blank '
                             f'{s.to_label} from {s.from_label}.')
            else:
                lines.append(f'  • {s.series_name} will use the solvent blank '
                             f'{s.to_label} instead of {s.from_label}.')
        text = '\n'.join(lines)
        if any(s.to_item_id is not None for s in switches):
            text += (f"\n\nTo {'use' if past else 'keep'} a different pairing, choose the "
                     "blank in the series' Solvent blank row on the Data tab.")
        return text

    def _sls_members(self, sample_id: str,
                     fraction: Optional[str] = None) -> List[LoadedMeasurement]:
        """The fraction's SLS series in load order, every one whatever the mask hides: THE
        walk the Rayleigh ratios (`_paired_rayleigh_for_sample`), the fit roster
        (`_sls_series`) and the series reads (`sls_series_rows`,
        `sample_series_without_concentration`) make, so their lists align position for
        position. The series the fits read are `_sls_read_series`'s."""
        return [lm for lm in self.workspace.sample_measurements(sample_id, 'sls')
                if lm.committed_params.get('mw_fraction') == fraction]

    def _sls_read_series(self, sample_id: str,
                         fraction: Optional[str] = None) -> List[LoadedMeasurement]:
        """The fraction's series the SLS fits read, in load order: THE rule every fit path
        reads its series through. A series is left out when the (sample, fraction) mask
        hides it whole (`SLSMask.hides_series`): by its own tick, its item id in the
        mask's per-series set, or by its key, its concentration hidden whole. The key is
        the series' committed concentration, or its `SeriesId` when none is entered
        (`_series_key`), and None for an entered concentration the data model refuses,
        whose item id alone is then tested. Of the series the mask shows, a replicate
        average is then read in place of its sources, and of two averages that share a
        source the earlier-made only (`_each_average_in_place_of_its_sources`, the rule's
        home). Every fit reads these through the Rayleigh
        ratios (`_masked_rayleigh_pairs`) or the roster (`_sls_series`); a walk that
        shows series the fits do not read, to grey them or to read a property of the
        sample as loaded, reads `_sls_members` instead."""
        mask = self.sls_masks.get((sample_id, fraction))
        shown = []
        for lm in self._sls_members(sample_id, fraction):
            key = _member_key(lm.committed_params.get('concentration_g_per_mL'), lm.item_id)
            if mask is None or not mask.hides_series(key, lm.item_id):
                shown.append(lm)
        return _each_average_in_place_of_its_sources(shown)

    def _rayleigh_for_sample(self, sample_id: str, fraction: Optional[str] = None):
        """Excess Rayleigh ratios for one molecular-weight fraction of a sample, one per
        series in load order: `_paired_rayleigh_for_sample` without the item ids."""
        return [r for _iid, r in self._paired_rayleigh_for_sample(sample_id, fraction)]

    def _paired_rayleigh_for_sample(self, sample_id: str, fraction: Optional[str] = None
                                    ) -> List[Tuple[str, Any]]:
        """Excess Rayleigh ratios for one molecular-weight fraction of a sample, each
        paired with the item id of the series it was built from, `[(item_id, result)]` in
        load order (`_sls_members`). The pairing is the controller's: the engine result
        carries no workspace id (invariant 1), and a series with no concentration is keyed
        by its item id (`SeriesId`).

        `fraction` selects the concentration series whose `mw_fraction` label equals
        it. For an unfractioned sample every measurement carries None, so the default
        (None) returns the whole series (backward-compatible). Each series is
        subtracted against ITS OWN c = 0 blank, resolved by
        `Workspace.solvent_reference_for` (the user's per-series choice first, then the
        automatic rules: for a replicate average the blank its sources agree on, else the
        blank from the same source file, else the sample's reference slot, an automatic
        pairing redirected to an averaged blank built from the blank it finds); the
        resolver's docstring is the normative home of that order. A pure READ of the workspace,
        like every fit path the worker thread runs: how a blank was chosen is
        recomputed on demand by `solvent_blank_status`, never stored. When the blank is
        not the sample reference -- or the sample holds more than one blank -- it is
        named in the result's own `blank_provenance` record.

        NO MEASURED BLANK -- refuse by default, compute on an explicit acknowledgement.
        A sample whose resolver finds no blank at all still raises, exactly as it always
        has, so a headless caller and every existing test are unchanged. Only after
        `acknowledge_unmeasured_blank(sample_id)` -- transient, never written to a
        session -- does the series compute, against a blank BUILT from the committed
        `solvent_blank_intensity_90deg` (`_typed_blank_for`). Every result then carries
        `blank_measured = False`, which gates every reliability verdict downstream.
        """
        typed_blank_needed = self.workspace.solvent_reference(sample_id) is None
        if typed_blank_needed and sample_id not in self._unmeasured_blank_ack:
            raise ValueError(
                f"Sample {sample_id!r} has no solvent reference (c = 0); SLS "
                f"calibration needs one.")
        cal = self._calibration_for_sample(sample_id)   # per-sample override or session
        # The calibration at THIS sample's wavelength, the one every series of it is
        # composed with: k_c through `committed_k_c`, the one rule (computed there, a
        # raise reading as none, and none for a calibration serving SLS samples at two
        # wavelengths), and the standard's index the library gives there unless typed.
        k_c = self.committed_k_c(sample_id)
        n_std = cal.standard_index(self._sample_sls_wavelength_nm(sample_id))
        dark = cal.dark_count_rate
        built: Dict[str, Any] = {}      # blank item_id -> (SLSMeasurement, provenance)
        rr = []
        for lm in self._sls_members(sample_id, fraction):
            sample = self.workspace.build(lm.item_id)
            status = self.solvent_blank_status(lm.item_id)
            if status['item_id'] is None:
                # No measured blank anywhere in this sample. Build one at THIS series'
                # own angles from the typed 90 deg value. Deliberately not cached in
                # `built`: a typed blank has no item_id to key on, and the angle grid
                # differs per series, so it is built per series.
                solvent, which = self._typed_blank_for(sample_id, sample, dark)
                blank_provenance = ''
                blank_measured = False
            else:
                ref_lm = self.workspace.measurements[status['item_id']]
                if ref_lm.item_id not in built:
                    # The BLANK can be trace-derived too -- a c = 0 derived point lands
                    # in a blank slot by the slot rule every membership change applies
                    # (`Workspace.attach_run`) -- so its origin belongs on the same
                    # disclosure as the series'. Built once per distinct blank.
                    built[ref_lm.item_id] = (
                        self.workspace.build(ref_lm.item_id), self.derived_intensity_provenance(ref_lm.item_id))
                solvent, blank_provenance = built[ref_lm.item_id]
                blank_measured = True
                which = ''
                if status['differs'] or status['n_blanks'] > 1:
                    which = 'solvent blank: {0}'.format(status['label'])
                    if status['source'] == 'user':
                        which += ' (user-selected)'
            rr.append((lm.item_id, sls_engine.compute_excess_rayleigh_ratio(
                sample, solvent, calibration_constant=k_c,
                standard_refractive_index=n_std, dark_count_rate=dark,
                # Carried so a derived point's export says where its intensities
                # came from; '' for an ordinary loaded measurement.
                derived_provenance=self._join_derived_provenance_parts(
                    self.derived_intensity_provenance(lm.item_id),
                    blank_provenance),
                # WHICH blank, in its own record: the derivation reducers must never
                # read it.
                blank_provenance=which,
                blank_measured=blank_measured)))
        return rr

    # ---- the typed 90 deg solvent blank ----

    def committed_typed_blank(self, sample_id: Optional[str]) -> Optional[float]:
        """The sample's COMMITTED `solvent_blank_intensity_90deg`, or None: a property of
        the sample, stored once on it. Reads the committed tier like every analysis path:
        an un-applied edit never reaches a fit. A stored value that is not a number reads
        as None."""
        s = None if sample_id is None else self.workspace.samples.get(sample_id)
        v = None if s is None else s.committed.get(_TYPED_BLANK_FIELD)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def validate_typed_blank(self, sample_id: str,
                             i90: Optional[float] = _UNSET) -> str:
        """'' if this sample's typed blank is usable, else why not -- the commit-time
        courtesy check. The SAME predicate runs again in `_typed_blank_for`, which is
        where the blank is built and therefore where the guard has to bind: the dark
        count is a calibration field the user can edit after committing this value.

        Pass `i90` to judge a value the user has typed but not yet committed; omit it
        to judge what is committed now.
        """
        value = self.committed_typed_blank(sample_id) if i90 is _UNSET else i90
        dark = self._calibration_for_sample(sample_id).dark_count_rate
        return _typed_blank_problem(value, dark)

    def sample_has_measured_blank(self, sample_id: Optional[str]) -> bool:
        """Does this sample hold ANY measured c = 0 blank? The question the Data tab's
        greying and the SLS tab's confirmation both ask -- one predicate, so the field
        cannot be editable while the run is asking, or the reverse.

        A sample the workspace does not hold answers False: it holds nothing, which is
        `committed_typed_blank`'s shape one screen up. `Workspace.solvent_reference`
        subscripts `samples` and so RAISES on an unknown id; a tab caches its
        `sample_id` across workspace edits, so the guard binds here rather than at each
        of the four call sites.
        """
        if sample_id is None or sample_id not in self.workspace.samples:
            return False
        return self.workspace.solvent_reference(sample_id) is not None

    def acknowledge_unmeasured_blank(self, sample_id: str) -> None:
        """Record that the user confirmed running this sample without a measured blank.

        TRANSIENT and never persisted: it lives only on this controller instance, so a
        reloaded session asks again (`load_session` clears it). The controller stays
        Qt-free -- the asking is the GUI's job; this is only where the answer lands.
        """
        self._unmeasured_blank_ack.add(sample_id)

    def clear_unmeasured_blank_acknowledgement(
            self, sample_id: Optional[str] = None) -> None:
        """Forget one sample's acknowledgement, or all of them (`sample_id=None`)."""
        if sample_id is None:
            self._unmeasured_blank_ack.clear()
        else:
            self._unmeasured_blank_ack.discard(sample_id)

    def has_unmeasured_blank_acknowledgement(self, sample_id: str) -> bool:
        """Has this sample's blankless run already been confirmed in this session?"""
        return sample_id in self._unmeasured_blank_ack

    # The sentences a computed or absent blank writes into `blank_provenance`, and from
    # there into the affected export columns' Comments cells. Each NAMES THE FAILED
    # PRECONDITION rather than a proxy (invariant 4): what was not measured, and what
    # stood in for it.
    _TYPED_BLANK_NOTE = (
        'solvent blank not measured: computed from a typed 90° intensity under an '
        'angle-independent-solvent assumption')
    _NO_BLANK_NOTE = 'solvent blank not measured: no solvent subtraction applied'

    def _typed_blank_for(self, sample_id: str, sample, dark_count_rate: float):
        """The stand-in solvent blank for a series with no measured c = 0 point.

        Returns `(SLSMeasurement, provenance_sentence)`. The blank is an ORDINARY
        measurement at the series' own angles, so `compute_excess_rayleigh_ratio`
        gains no branch (invariant 1) and every later step -- volume correction,
        refractive-index correction, calibration -- is byte-identical to the
        measured-blank path.

        The model. With `d` the committed dark count rate and `I90` the typed 90 deg
        intensity, the constructed blank is

            I_solvent(theta) = d + (I90 - d) / sin(theta)

        so that after the pipeline's own dark subtraction the NET solvent term is
        `(I90 - d) / sin(theta)`. The dark count is additive and is not volume-scaled,
        which is why `d` sits outside the 1/sin(theta): a measured blank reads
        `d + I_true/sin(theta)`.

        Empty or zero `I90` both mean NO SOLVENT SUBTRACTION, and they are the same
        case -- zero is not a special code. The blank is then `d` at every angle, so
        the engine still removes the dark count from the sample and subtracts nothing
        else. Neither of the tempting alternatives is right: an array of zeros would
        CANCEL the sample's own dark subtraction, and `d - d/sin(theta)` has net solvent
        term `-d/sin(theta)`, which ADDS intensity at every angle -- including 90 deg,
        where it adds exactly `d`. The three forms coincide only when `d = 0`.

        The guard lives HERE, where the blank is constructed, not at commit alone.
        The dark count is a calibration field the user may edit on the SLS tab
        after committing the typed value, so a commit-time check is invalidated by an
        ordinary edit; `validate_typed_blank` runs the same predicate at commit as a
        courtesy. The finiteness check is on the CONSTRUCTED ARRAY, so guard and operation
        are one computation and no gap sits between `I90 / sin(theta)` and
        `d + (I90 - d)/sin(theta)`.

        WHICH TAIL EACH HALF CLOSES, stated rather than implied. The array check closes
        the OVERFLOW tail only: `I90 - d >= 0` is already guaranteed by the scalar
        predicate, and `sin(theta)` is confined to (0, 1] because the data model refuses
        0 and 180 deg, so dividing by it only increases magnitude -- the result can
        saturate upward but can never underflow below `d`. The lower bound is therefore
        closed by `_typed_blank_problem`, not here. The `blank < d` term is kept as a
        cheap structural assertion of that reasoning, not because an input can reach it;
        if the angle bounds or the scalar predicate ever change, it is what fires.
        """
        angles = np.asarray(sample.angles_deg, dtype=float)
        d = float(dark_count_rate)
        i90 = self.committed_typed_blank(sample_id)
        if not _typed_blank_subtracts(i90):
            blank = np.full(angles.shape, d, dtype=float)
            note = self._NO_BLANK_NOTE
        else:
            problem = _typed_blank_problem(i90, d)
            if problem:
                raise ValueError(problem)
            blank = d + (i90 - d) / np.sin(np.radians(angles))
            note = self._TYPED_BLANK_NOTE
        # Two-sided finiteness on the RESULT, not on the inputs: a huge I90 overflows
        # at the smallest angle, a tiny one underflows, and only the constructed array
        # sees the cross-product of both with every angle in the series.
        if not np.all(np.isfinite(blank)) or np.any(blank < d):
            smallest = float(np.min(angles)) if angles.size else float('nan')
            raise ValueError(
                f"The typed solvent blank intensity at 90 deg ({i90!r}) is too large to "
                f"use with the committed dark count rate ({d!r}): scaled by 1/sin(theta) "
                f"it overflows at this series' smallest angle ({smallest:g} deg). Enter a "
                f"smaller value, or clear it to run with no solvent subtraction.")
        # The blank is constructed, not averaged from runs: it carries no replicate record,
        # whatever the sample's points carry.
        return replace(sample, intensities=blank, concentration_g_per_mL=0.0,
                       intensity_se=None, replicate_counts=None), note

    # ---- what each SLS fit needs before it can run (SLS_FIT_REQUIREMENTS) ----

    def _sls_series(self, sample_id: str, fraction: Optional[str] = None
                    ) -> Tuple[_SLSSeries, ...]:
        """The fraction's series as the fit requirements read them, in the order
        `_rayleigh_for_sample` builds them (`_sls_members`), every series: the values each
        is composed with (`_composed_values`), the loaded angles, whether the fits read it
        (`_sls_read_series`), what the (sample, fraction) mask hides at the series' key
        (`_SLSSeries.key`, a `SeriesId` for a series with no concentration), every angle
        of a series the fits do not read, and the measured blank each resolves to, with
        its composed values. So the counts the requirements take over the shown points
        count the series the fits read and no other. A pure read; no measurement is
        built."""
        mask = self.sls_masks.get((sample_id, fraction))
        sample = self.workspace.samples.get(sample_id)
        read = {lm.item_id for lm in self._sls_read_series(sample_id, fraction)}
        out = []
        for lm in self._sls_members(sample_id, fraction):
            raw = np.asarray(lm.raw.get('angles_deg', []), dtype=float)
            angles = np.sort(raw)
            blank_id = self.solvent_blank_status(lm.item_id)['item_id']
            blank = self.workspace.measurements[blank_id] if blank_id else None
            s = _SLSSeries(
                params=_composed_values(lm, sample), angles=angles, raw_angles=raw,
                hidden=None, blank=blank, item_id=lm.item_id, read=lm.item_id in read,
                blank_params=None if blank is None else _composed_values(
                    blank, self.workspace.samples.get(blank.sample_id)))
            if s.key is not None:
                hidden = (np.array([mask is not None and mask.is_masked(s.key, float(a))
                                    for a in angles], dtype=bool)
                          if s.read else np.ones(angles.shape, dtype=bool))
                s = replace(s, hidden=hidden)
            out.append(s)
        return tuple(out)

    def sls_series_rows(self, sample_id: str,
                        fraction: Optional[str] = None) -> List[SLSSeriesRow]:
        """Every SLS series of the fraction, whatever the mask hides, in the order
        `run_rayleigh` and `_rayleigh_for_sample` return their results, as (its key, its
        item id, whether the fits read it): the key is `_series_key`'s, its concentration
        or its `SeriesId` when none is entered, and the read flag the body's
        (`_sls_read_series`). So a surface zips them with `run_rayleigh` to show every
        series and grey the unread ones, and keeps the read ones, which align with
        `masked_rayleigh`. A read of committed parameters and the mask; no measurement is
        built."""
        read = {lm.item_id for lm in self._sls_read_series(sample_id, fraction)}
        return [SLSSeriesRow(_series_key(lm.committed_params.get('concentration_g_per_mL'),
                                         lm.item_id), lm.item_id, lm.item_id in read)
                for lm in self._sls_members(sample_id, fraction)]

    def sls_series_keys(self, sample_id: str,
                        fraction: Optional[str] = None) -> List[SeriesKey]:
        """Each SLS series' key, in the order `run_rayleigh` returns its results: the keys
        of `sls_series_rows`."""
        return [row.key for row in self.sls_series_rows(sample_id, fraction)]

    def sls_mask_entries(self, sample_id: str,
                         fraction: Optional[str] = None) -> List[SLSMaskEntry]:
        """The SLS tab's Concentrations list, entry by entry, every series listed whatever
        the mask hides. First each concentration identity of the fraction's series
        (`_series_identity`), in order of value as `sample_concentrations` sorts them:
        where it holds two or more series, one entry per series in load order, keyed by
        its `SeriesId`, with its own concentration and its name; where it holds one, one
        entry keyed by that concentration, with no name, or by the series' `SeriesId` when
        the data model refuses the concentration, which the mask cannot hide a series by
        (`_member_key`). Then each series with no concentration, in load order, by its
        `SeriesId` and name. An entry is 'hidden' while the fits do not read its series
        (`sls_series_rows`); otherwise its state reads the series' points at the angles the
        mask does not hide whole, so an angle unticked in the Angles list counts on that
        list alone, as a series the fits do not read counts on this one alone
        (`sls_angle_entries`): 'shown' while no click on the plot hides one, 'partly' while
        clicks hide some, 'hidden' when they hide all (`mask_entry_state`). A series whose
        entered concentration the data model refuses takes no click, so its entry is
        'shown' or 'hidden'. Its tick is `show_series`."""
        groups: Dict[Any, List[SLSSeriesRow]] = {}
        without: List[SLSSeriesRow] = []
        for row in self.sls_series_rows(sample_id, fraction):
            if isinstance(row.key, SeriesId):
                without.append(row)
            else:
                groups.setdefault(_series_identity(row.key), []).append(row)
        mask = self.sls_masks.get((sample_id, fraction))
        series = {s.item_id: s for s in self._sls_series(sample_id, fraction)}

        def state(row: SLSSeriesRow) -> str:
            if not row.read:
                return 'hidden'
            s = series.get(row.item_id)
            if mask is None or s is None or s.key is None:
                return 'shown'
            return mask_entry_state([mask.is_point_masked(s.key, float(a)) for a in s.angles
                                     if not mask.is_angle_masked(float(a))])

        def by_name(row: SLSSeriesRow, concentration: Optional[float]) -> SLSMaskEntry:
            return SLSMaskEntry(SeriesId(row.item_id), concentration,
                                measurement_name(self.workspace.measurements[row.item_id]),
                                state(row))

        out: List[SLSMaskEntry] = []
        # The identity rounds monotonically, so its order is the order of the values.
        for _identity, rows in sorted(groups.items(), key=lambda kv: kv[0]):
            if len(rows) == 1:
                (row,) = rows
                key = (row.key if _member_key(row.key, row.item_id) is not None
                       else SeriesId(row.item_id))
                out.append(SLSMaskEntry(key, row.key, None, state(row)))
            else:
                out.extend(by_name(row, row.key) for row in rows)
        out.extend(by_name(row, None) for row in without)
        return out

    def show_series(self, sample_id: str, key: SeriesKey, shown: bool,
                    fraction: Optional[str] = None) -> None:
        """THE tick writer of the SLS tab's Concentrations list (`sls_mask_entries`): show
        or hide, in the (sample, fraction) mask, what the entry `key` names.

        A concentration, the entry of an accepted concentration holding one series, is
        hidden whole by the concentration; showing it shows the concentration and clears the own tick
        of every series of the fraction at its identity. A `SeriesId` is hidden alone, by
        its item id in the mask's per-series set; showing it clears that, and where the
        series has a usable concentration the mask hides whole (a mask an older build
        saved by concentration), it shows that concentration and hides every other series
        of the fraction there by its own tick, so the series ticked is the only one that
        becomes visible.

        Showing then keeps a replicate average and its sources exclusive, on either kind of
        entry: it hides, by their own ticks, every other series of the fraction that shares
        data with a series it showed (`_share_data`), so ticking an average unticks its
        sources and every other average built from one of them, and ticking a source
        unticks every average built from it, a source alone at a concentration of its own
        since an edit included, whose entry is its concentration's. Hiding changes nothing
        else.

        A tick then shows every point of each series it showed that a click on the plot hid,
        as `show_angle` does for an angle: it removes each click at such a series'
        concentration (a click there hid that angle in every series at it, so the tick
        shows it in each) and each click kept by the series' item id. It is the user's tick;
        a tick the program makes itself goes through `_show_series`, which keeps the
        clicks."""
        shown_ids = self._show_series(sample_id, key, shown, fraction)
        if not shown_ids:
            return
        concentrations = []
        for item_id in shown_ids:
            lm = self.workspace.measurements.get(item_id)
            own = (None if lm is None else
                   _member_key(lm.committed_params.get('concentration_g_per_mL'), item_id))
            if own is not None and not isinstance(own, SeriesId):
                concentrations.append(own)
        mask = self.sls_mask(sample_id, fraction)
        mask.masked_points = {p for p in mask.masked_points
                              if not any(_same_concentration(p[0], c)
                                         for c in concentrations)}
        mask.masked_series_points = {p for p in mask.masked_series_points
                                     if p[0] not in shown_ids}

    def _show_series(self, sample_id: str, key: SeriesKey, shown: bool,
                     fraction: Optional[str] = None) -> List[str]:
        """`show_series` without the clicks: the series ticks it writes, for a tick the
        program makes itself, which keeps every click on the plot. Returns the item ids of
        the series it showed, empty when it hid."""
        if not shown:
            self.mask_concentration(sample_id, key, fraction)
            return []
        self.unmask_concentration(sample_id, key, fraction)
        mask = self.sls_mask(sample_id, fraction)

        def series_at(concentration: float) -> List[str]:
            identity = _series_identity(concentration)
            return [row.item_id for row in self.sls_series_rows(sample_id, fraction)
                    if not isinstance(row.key, SeriesId)
                    and _series_identity(row.key) == identity]

        if not isinstance(key, SeriesId):
            shown_ids = series_at(key)
            mask.masked_series.difference_update(shown_ids)
        else:
            shown_ids = [key.item_id]
            lm = self.workspace.measurements.get(key.item_id)
            own = (None if lm is None else
                   _member_key(lm.committed_params.get('concentration_g_per_mL'), lm.item_id))
            if (own is not None and not isinstance(own, SeriesId)
                    and mask.is_concentration_masked(own)):
                self.unmask_concentration(sample_id, own, fraction)
                mask.masked_series.update(i for i in series_at(own) if i != key.item_id)
        members = self._sls_members(sample_id, fraction)
        for item_id in shown_ids:
            shown_lm = self.workspace.measurements.get(item_id)
            if shown_lm is not None:
                mask.masked_series.update(
                    other.item_id for other in members
                    if other.item_id not in shown_ids and _share_data(shown_lm, other))
        return shown_ids

    def sls_angle_entries(self, sample_id: str,
                          fraction: Optional[str] = None) -> List[SLSAngleEntry]:
        """The SLS tab's Angles list, one entry per angle `sample_angles` offers, in its
        order. An angle the mask hides whole (`SLSMask.is_angle_masked`) is 'hidden'.
        Otherwise its points are those, at an angle of its identity (`_same_angle`), of
        the series the fits read (`_sls_series`: the read series with a key the mask
        matches): 'shown' when there is none or no click on the plot hides one
        (`SLSMask.is_point_masked`), 'hidden' when clicks hide every one, and 'partly'
        when they hide some. No solvent blank is among the points: a blank is never one of
        the sample's SLS series (`core.workspace`'s slot rule). An entry's tick is
        `show_angle`. A pure read of committed parameters and the mask, as `_sls_series`
        is."""
        mask = self.sls_masks.get((sample_id, fraction))
        series = [s for s in self._sls_series(sample_id, fraction)
                  if s.read and s.key is not None]
        out: List[SLSAngleEntry] = []
        for angle in self.sample_angles(sample_id, fraction):
            if mask is not None and mask.is_angle_masked(angle):
                out.append(SLSAngleEntry(angle, 'hidden'))
                continue
            out.append(SLSAngleEntry(angle, mask_entry_state(
                [mask is not None and mask.is_point_masked(s.key, float(a))
                 for s in series for a in s.angles if _same_angle(angle, float(a))])))
        return out

    def show_angle(self, sample_id: str, angle: float, shown: bool,
                   fraction: Optional[str] = None) -> None:
        """THE tick writer of the SLS tab's Angles list (`sls_angle_entries`): show or
        hide, in the (sample, fraction) mask, the points at the angle's identity
        (`_same_angle`). Hiding writes the angle mask (`mask_angle`), which hides the
        angle at every concentration. Showing removes the angle mask and every click on
        the plot at that identity, of every series of the fraction, with a concentration
        or without one, so a tick shows every point at the angle that no whole-series
        mask hides."""
        if not shown:
            self.mask_angle(sample_id, angle, fraction)
            return
        self.unmask_angle(sample_id, angle, fraction)
        mask = self.sls_mask(sample_id, fraction)
        mask.masked_points = {p for p in mask.masked_points
                              if not _same_angle(p[1], angle)}
        mask.masked_series_points = {p for p in mask.masked_series_points
                                     if not _same_angle(p[1], angle)}

    def sample_series_without_concentration(self, sample_id: str,
                                            fraction: Optional[str] = None
                                            ) -> List[Tuple[SeriesId, str]]:
        """Each SLS series of the fraction with no concentration entered, in load order, as
        (its `SeriesId`, its live name), whether or not the mask hides it, as
        `sample_concentrations` lists the concentrations: the entries the Concentration box
        lists after the concentrations."""
        return [(SeriesId(lm.item_id), measurement_name(lm))
                for lm in self._sls_members(sample_id, fraction)
                if lm.committed_params.get('concentration_g_per_mL') is None]

    def _sls_series_at(self, sample_id: str, fraction: Optional[str],
                       key: Optional[SeriesKey]) -> Optional[_SLSSeries]:
        """THE choice of the series a single-concentration fit reads at `key`, as the roster
        reads it: the first series the fits read (`_sls_read_series`) whose key has the
        identity of `key` (`_series_identity`), the one `_rayleigh_at_concentration` takes.
        `key` is a concentration, or a `SeriesId` for a series with no concentration; None
        selects nothing, and a key at which the fits read no series selects none."""
        if key is None:
            return None
        identity = _series_identity(key)
        return next((s for s in self._sls_series(sample_id, fraction)
                     if s.read and s.hidden is not None and _series_identity(s.key) == identity),
                    None)

    def sls_series_read_at(self, sample_id: str, fraction: Optional[str],
                           key: Optional[SeriesKey]) -> Optional[str]:
        """The item id of the series Debye, Guinier and the single-angle fit read at `key`
        (`_sls_series_at`), None where they read none."""
        s = self._sls_series_at(sample_id, fraction, key)
        if s is None:
            return None
        return s.item_id

    def sample_angles_at(self, sample_id: str, fraction: Optional[str] = None,
                         concentration: Optional[SeriesKey] = None) -> List[float]:
        """The angles of one series after the mask, sorted: the points `run_debye` and
        `run_guinier` fit there. `concentration` is the series' key: a concentration, or a
        `SeriesId` for a series with no concentration; None selects nothing, and never a
        series with no concentration. The series is `_sls_series_at`'s, so a key at which
        the fits read no series has none. Unlike `sample_angles`, which lists one series'
        loaded angles for the Angle box, this follows the mask."""
        s = self._sls_series_at(sample_id, fraction, concentration)
        if s is None:
            return []
        return [float(a) for a, h in zip(s.angles, s.hidden, strict=True) if not h]

    def sls_fit_availability(self, sample_id: str, fraction: Optional[str] = None, *,
                             concentration: Optional[SeriesKey] = None,
                             angle: Optional[float] = None
                             ) -> Dict[Union[str, Tuple[str, str]], FitAvailability]:
        """Which SLS fits the committed sample can run, and for each one it cannot, every
        input it lacks: one `FitAvailability` per `SLS_FIT_REQUIREMENTS` key.

        Judged at the tab's selection, because Debye and Guinier fit the chosen
        `concentration`'s angles (a `SeriesId` selects a series with no concentration) and
        the single-angle ladder and calibration-free A₂ the concentrations measured at the
        chosen `angle`; None selects nothing, so those fits count no points. A pure read
        of the committed values the series are composed with and of the mask: no
        measurement is built, no data value is
        read and no fit is run, so a fit offered here can still refuse at Run when its
        measured values cannot support it. The
        blank's confirmation is not a requirement: a sample with no measured blank is
        asked about at Run, never grayed for it."""
        has_blank = self.sample_has_measured_blank(sample_id)
        try:
            typed_problem = '' if has_blank else self.validate_typed_blank(sample_id)
        except (TypeError, ValueError) as exc:
            typed_problem = str(exc) or 'unusable'
        try:
            mie = self._sls_mie_contrast(sample_id, fraction)
        except (TypeError, ValueError, ZeroDivisionError):
            mie = None
        try:
            core_shell = self._sls_core_shell_contrasts(sample_id, fraction)
        except (TypeError, ValueError, ZeroDivisionError):
            core_shell = (None, None)
        state = _SLSFitState(
            series=self._sls_series(sample_id, fraction),
            has_measured_blank=has_blank,
            typed_blank_problem=typed_problem,
            chosen_angles=tuple(self.sample_angles_at(sample_id, fraction, concentration)),
            angle=angle, mie_contrast=mie, core_shell_contrasts=core_shell)
        return {key: _availability(requirements, state)
                for key, requirements in SLS_FIT_REQUIREMENTS.items()}

    def run_zimm(self, sample_id: str, method: str = 'zimm',
                 fraction: Optional[str] = None,
                 qrg_max_valid: Optional[float] = None, *, pressed: bool = True):
        """Zimm or Berry double extrapolation over the sample's masked series. The qRg
        validity limit seeds from settings when not given, as `run_guinier`'s does (the
        one Setting every qRg verdict reads; `analysis.sls.zimm_analysis` documents the
        flag). The concentration pre-check counts as the fit requirements do, a
        concentration counting while one of its points is shown, and the labels state
        the count the fit used. `pressed` False marks a Run the program makes, not one
        the user pressed (the SLS tab's re-run after a mask edit): it refreshes a pick of
        this fit and replaces no pick of another source (`_write_run_value`)."""
        key = ('zimm', sample_id, method, fraction)
        # A refused Run withdraws its stored fit and the 'computed' Mw, Rg and A2 it
        # wrote, the concentration pre-check's refusal included (`_withdraw_on_refusal`).
        with self._withdraw_on_refusal(key, sls_sample=(sample_id, fraction)):
            if qrg_max_valid is None:
                qrg_max_valid = self.settings.guinier_qrg_max
            rr = self.masked_rayleigh(sample_id, fraction)
            n_conc = _shown_concentration_count(self._sls_series(sample_id, fraction))
            if n_conc < 2:
                raise ValueError(
                    f"Only {n_conc} concentration(s) remain after masking; a "
                    f"{method.capitalize()} extrapolation needs at least two. Use "
                    f"Debye or Guinier for single-concentration analysis.")
            res = sls_engine.zimm_analysis(rr, method=method,
                                           estimator=self.settings.se_estimator,
                                           qrg_max_valid=qrg_max_valid)
            self.results[key] = res
            if not self._offers_cross_sample_candidates(rr):
                # A blankless fit, a convenience with no literature behind it, is not
                # offered to Cross-Sample: the sample result and a saved session stay
                # byte-identical to a run that never made it. Withholding this write is
                # the only way to deliver that: `compute_scaling` reads these stored
                # values, never the candidate rosters, and filtering later would need a
                # field on `SampleResult` the same rule leaves untouched. The fit is
                # unaffected (returned, cached, shown with its flags, exported), and the
                # pre-run confirmation and the status line after disclose the non-write.
                return res
            # Mw, Rg and A2 onto this fraction's sample result by the tier rule's Run arm
            # (`SampleResult`'s docstring, `_write_run_value`): a 'user' value is spared, a
            # pick of this fit refreshed, any other value replaced as 'computed' (a pick of
            # another source only by a pressed Run), and the GUI reports what it replaced.
            # A value `_sls_run_value_usable` refuses (a non-finite one; an Mw no
            # computation may read, a negative 1/a or a Berry 1/a² off a non-positive
            # intercept) is the unusable arm: it refreshes a pick of this fit alone, to the
            # number with its cause on the label, or NaN.
            source = extrapolation_result_key(method)

            def write_mw(s, tier):
                s.mw_g_per_mol = res.mw_g_per_mol
                s.mw_source = tier
                s.calibrated = res.calibrated
                s.standard_index_known = res.standard_index_known   # the cause beside it
                s.dn_dc_supplied = res.dn_dc_supplied   # second scale flag
                # The third, read as the candidate reads it: a fit that regresses on c
                # leaves a series with no concentration out, so its Mw has one.
                s.concentration_supplied = _scale_provenance(res)['concentration_supplied']
                # ... and the wavelength they stand at, this sample's, which ran the fit.
                s.mw_wavelength_nm = self._recorded_wavelength_nm(sample_id)
                s.mw_apparent = res.is_apparent      # False: thermodynamic
                # The whole bundle, mirroring the a2 arm below: an SE and its estimator
                # tag must never be left stale beside a new value (invariant 8) -- the
                # replaced value's ± could be another fit's entirely.
                s.mw_se = unc.se_or_none(getattr(res, 'mw_se', None))
                s.mw_se_basis, s.mw_se_n = (basis_pair(res, 'mw_se') if s.mw_se is not None
                                            else ('', None))
                s.mw_se_n_max = basis_n_max(res, 'mw_se')
                # No estimator beside a ± from repeats (`copied_estimator`).
                s.mw_se_estimator = (copied_estimator(s.mw_se_basis,
                                                       getattr(res, 'se_estimator', None))
                                      if s.mw_se is not None else None)
                s.mw_range_lower = s.mw_range_upper = None   # a Zimm ± is never a range
                s.mw_noise_choice = None             # ... nor a shape fit's noise choice
                s.mw_model_dependent = False         # Zimm is model-AGNOSTIC -> clear any stale
                s.mw_model = ''                      # form-factor flag from a prior pick
                s.mw_degenerate = False              # ... and any degenerate flag
                s.mw_label = (
                    f"{method.capitalize()} extrapolation, {res.n_concentrations} "
                    f"concentrations (thermodynamic{_scale_clauses(res)})"
                    f"{_flag_suffix(res, 'mw_reliable')}")
                set_result_key(s, 'mw', *source)
                set_value_notes(s, 'mw', _non_scale_notes(res, 'mw_reliable')
                                + _pm_notes(res, 'mw_se'))

            def write_rg(s, tier):
                s.rg_nm = res.rg_nm
                s.rg_source = tier
                s.rg_apparent = res.is_apparent      # False: Zimm/Berry are thermodynamic
                s.rg_se = unc.se_or_none(getattr(res, 'rg_se', None))   # full bundle, as mw
                s.rg_se_basis, s.rg_se_n = (basis_pair(res, 'rg_se') if s.rg_se is not None
                                            else ('', None))
                s.rg_se_n_max = basis_n_max(res, 'rg_se')
                # No estimator beside a ± from repeats (`copied_estimator`).
                s.rg_se_estimator = (copied_estimator(s.rg_se_basis,
                                                       getattr(res, 'se_estimator', None))
                                      if s.rg_se is not None else None)
                s.rg_range_lower = s.rg_range_upper = None
                s.rg_noise_choice = None
                s.rg_model_dependent = False         # Zimm Rg is a slope (model-agnostic) -> clear
                s.rg_model = ''                      # any stale form-factor flag
                s.rg_degenerate = False              # ... and any degenerate flag
                # An explicit Run writes the value even when its flag is down (flag, never
                # withhold); the label carries the reason, as the DLS tiers' `rh_label` does.
                s.rg_label = (
                    f"{method.capitalize()} extrapolation, {res.n_concentrations} "
                    f"concentrations (thermodynamic, R² = {_fmt_r2(float(res.r_squared))})"
                    f"{_flag_suffix(res, 'rg_reliable')}")
                set_result_key(s, 'rg', *source)
                set_value_notes(s, 'rg', _non_scale_notes(res, 'rg_reliable')
                                + _pm_notes(res, 'rg_se'))

            def write_a2(s, tier):
                # Write the whole A2 bundle atomically, mirroring set_sample_a2 — an SE,
                # calibration flag and label must never be left stale beside a new value
                # (invariant 8: a uncertainty never travels with the wrong estimate).
                s.a2_mol_mL_per_g2 = res.a2_mol_mL_per_g2
                s.a2_source = tier
                s.a2_apparent = res.is_apparent      # False: Zimm/Berry are thermodynamic
                s.a2_se = unc.se_or_none(getattr(res, 'a2_se', None))
                # Copy the estimator only alongside a real SE -- a source fit sets
                # se_estimator unconditionally, so guard the orphan case (Clause A; see
                # ResultCandidate.__post_init__).
                s.a2_se_basis, s.a2_se_n = (basis_pair(res, 'a2_se') if s.a2_se is not None
                                            else ('', None))
                s.a2_se_n_max = basis_n_max(res, 'a2_se')
                # No estimator beside a ± from repeats (`copied_estimator`).
                s.a2_se_estimator = (copied_estimator(s.a2_se_basis,
                                                       getattr(res, 'se_estimator', None))
                                      if s.a2_se is not None else None)
                s.a2_calibrated = res.calibrated
                s.a2_standard_index_known = res.standard_index_known
                s.a2_dn_dc_supplied = res.dn_dc_supplied
                s.a2_wavelength_nm = self._recorded_wavelength_nm(sample_id)   # ... as Mw's
                # The verdict on the label, as the candidates state it, and written even
                # when it withholds the candidate from the passive default (the withhold
                # rule: `_sls_rg_candidates_uncached`'s docstring); Mw above likewise.
                s.a2_label = (
                    f"{method.capitalize()} extrapolation, {res.n_concentrations} "
                    f"concentrations (thermodynamic{_scale_clauses(res)}, "
                    f"R² = {_fmt_r2(float(res.r_squared))})"
                    f"{_flag_suffix(res, 'a2_reliable')}")
                set_result_key(s, 'a2', *source)
                set_value_notes(s, 'a2', _non_scale_notes(res, 'a2_reliable')
                                + _pm_notes(res, 'a2_se'))

            for quantity, write, about in (('mw', write_mw, 'mw_g_per_mol'),
                                           ('rg', write_rg, 'rg_nm'),
                                           ('a2', write_a2, 'a2_mol_mL_per_g2')):
                self._write_run_value(
                    sample_id, fraction, quantity, source, write,
                    usable=_sls_run_value_usable(quantity, getattr(res, about), res, about),
                    pressed=pressed)
            return res

    def _sample_index(self, sample_id: str, fraction: Optional[str],
                      field_name: str) -> Optional[float]:
        """The sample's committed `field_name` (its solute or its shell refractive index),
        or None when it holds none or the fraction has no SLS series to read it."""
        if not self._sls_members(sample_id, fraction):
            return None
        n = self.workspace.samples[sample_id].committed.get(field_name)
        return None if n is None else float(n)

    def _first_solvent_index(self, sample_id: str, fraction: Optional[str]):
        """The committed solvent refractive index of the fraction's first SLS series that
        carries one, the n_solvent a form-factor contrast divides by; None when none does
        (a blank or zero index forms no contrast)."""
        sample = self.workspace.samples[sample_id]
        for lm in self._sls_members(sample_id, fraction):
            n_med = _composed_values(lm, sample).get('solvent_refractive_index')
            if n_med:
                return n_med
        return None

    def sls_solute_refractive_index(self, sample_id: str,
                                    fraction: Optional[str] = None) -> Optional[float]:
        """The hand-entered solute refractive index of a sample, as its SLS series read it
        (None when it holds none, or the fraction has no series): a property of the
        sample, stored once on it. It feeds the full-Mie form-factor fit's contrast
        m = n_solute/n_solvent. Blank for every non-Mie fit."""
        return self._sample_index(sample_id, fraction, 'solute_refractive_index')

    def _sls_mie_contrast(self, sample_id: str,
                          fraction: Optional[str] = None) -> Optional[float]:
        """The Mie contrast m = n_solute/n_solvent for a sample's SLS series: the sample's
        solute index over the solvent index of the fraction's first series carrying one
        (`_first_solvent_index`). None when the sample holds no solute RI -> the engine
        raises the clear 'solute RI unset' error."""
        n_sol = self.sls_solute_refractive_index(sample_id, fraction)
        n_med = self._first_solvent_index(sample_id, fraction)
        if n_sol is None or not n_med:
            return None
        return float(n_sol) / float(n_med)

    def sls_shell_refractive_index(self, sample_id: str,
                                   fraction: Optional[str] = None) -> Optional[float]:
        """The hand-entered SHELL refractive index of a sample, as its SLS series read it
        (None when it holds none, or the fraction has no series): a property of the
        sample, stored once on it, like the core solute RI. It feeds the core-shell
        form-factor fit's shell contrast m2 = n_shell/n_solvent. Blank for every
        non-core-shell fit."""
        return self._sample_index(sample_id, fraction, 'shell_refractive_index')

    def _sls_core_shell_contrasts(self, sample_id: str, fraction: Optional[str] = None):
        """The core-shell contrasts (m1, m2) = (n_core/n_solvent, n_shell/n_solvent) for a
        sample's SLS series: the sample's core (solute_refractive_index, reused) and shell
        indices over one solvent index, that of the fraction's first series carrying one
        (`_first_solvent_index`). m1 and m2 are formed INDEPENDENTLY, so a missing core RI
        yields (None, m2) and a missing shell RI yields (m1, None) -- the engine then raises for
        the ACTUALLY-missing index (not always the core), so the Run-error names the right one.
        (None, None) when the sample holds neither or no series carries a solvent index."""
        n_core = self.sls_solute_refractive_index(sample_id, fraction)
        n_shell = self.sls_shell_refractive_index(sample_id, fraction)
        n_med = self._first_solvent_index(sample_id, fraction)
        if not n_med or (n_core is None and n_shell is None):
            return None, None
        m1 = float(n_core) / float(n_med) if n_core is not None else None
        m2 = float(n_shell) / float(n_med) if n_shell is not None else None
        return m1, m2

    def run_form_factor(self, sample_id: str, model: str = 'sphere',
                        fraction: Optional[str] = None, *,
                        noise_choice: Optional[str] = None):
        """Full-angular form-factor P(q) fit (sphere / Gaussian coil / ellipsoid / Mie).

        Fits the whole masked SLS set: one non-zero concentration -> apparent (1/Mw_app,
        Rg); two or more -> thermodynamic (1/Mw, Rg, A2). Extends the Zimm/Guinier
        expansion to larger qRg using the full form factor (analysis/form_factor.py).
        Like the other SLS fits it honours the (sample, fraction) mask and reads the
        settings-seeded SE estimator; the analysis stays pure (controller-mediated).

        Returns a single ``FormFactorResult`` for the sphere / Gaussian-coil / Mie models,
        but a LIST of ``EllipsoidFormFactorResult`` for the ellipsoid and a LIST of
        ``CoreShellFormFactorResult`` for the core-shell sphere -- both are multi-valued fits
        (prolate/oblate ellipsoids, or several radius pairs, reproduce the same P(q)), so every
        fitting solution is returned and flagged ``degenerate``. Callers branch on the model.

        The Mie model needs the contrast m = n_solute/n_solvent, formed from the hand-entered
        solute refractive index (Data tab); the core-shell model needs BOTH the core
        (solute_refractive_index) and shell (shell_refractive_index) indices -> (m1, m2). If a
        required index is unset the pure engine raises a clear ValueError, which the GUI worker
        surfaces as a flag ("enter the refractive index"). The contrasts are fixed user inputs,
        never fitted (invariant 3).

        `noise_choice` is the ellipsoid and core-shell fits' per-fit choice of what a set with
        usable replicates reports (`analysis.sls.SHAPE_NOISE_CHOICES`); None takes the
        Settings seed `shape_fit_noise_choice`. Every result records the choice it ran under.
        """
        key = ('form_factor', sample_id, model, fraction)
        with self._withdraw_on_refusal(key):
            # This model's fit runs again, stored or refused (`_end_reload_doubt`): every key
            # of its two kinds names it, a solution's or the across-shape value's; another
            # model is another fit.
            slot = _form_factor_kinds(model)
            self._end_reload_doubt(sample_id, fraction, lambda kind, _own: kind in slot)
            res = self._form_factor_result(sample_id, model, fraction,
                                           noise_choice=noise_choice)
            # STAMP-BEFORE-PUBLISH INVARIANT: `put` writes the freshness stamp into
            # `_form_factor_run_sig` BEFORE it publishes the result into self.results. This runs
            # on the worker thread while a Cross-Sample candidate read runs on the main thread;
            # the two dict writes are not atomic together, so the ordering is what guarantees
            # 'result visible ⟹ stamp visible' under the GIL. Reversed, a reader could see the
            # result present but UNSTAMPED and `_form_factor_solutions` would exclude a
            # fully-published fit as stale. Publish only through `put`.

            # KNOWN RESIDUAL, the opposite direction and only on a RE-RUN over a stored fit:
            # `put` writes the NEW stamp and then the result as two adjacent dict stores, and a
            # main-thread reader landing between them reads the PREVIOUS result under the new
            # stamp. `_sls_cached` can then keep that stale form-factor Rg as fresh until an
            # input changes (the DLS memo misses on its next read: the run's Table-2 row moves
            # `dls_run_signature`). That memo case is the residual; the airtight fix is one
            # atomic (result, stamp) value per key. Kept as parallel dicts by decision unless
            # the race is shown to bite.
            self._store.put(key, res, stamps={
                'form_factor_run_sig': self._form_factor_run_signature(sample_id, fraction)})
            # A pick of the fit's ordinary candidate takes the candidate the builders list
            # for it and stays picked (the tier rule's Run arm, `SampleResult`'s docstring):
            # a determined fit's best solution (`ff_<model>`), an ambiguous fit's
            # across-shape value (`ff_<model>_consensus`); one the builders do not list
            # refreshes the pick alone. Any other solution's key is its value, so its pick is
            # never refreshed by key (`picks_a_run_unlisted`); a blankless sample's fits are
            # offered nowhere (`_offers_cross_sample_candidates`), so it refreshes nothing.
            sols = res if isinstance(res, list) else [res]
            best = best_solution(sols)
            if best is not None and self._offers_cross_sample_candidates(
                    self.masked_rayleigh(sample_id, fraction)):
                for quantity, offered, build, store in (
                        ('mw', _ff_mw_offered, self._form_factor_mw_candidate,
                         self.set_sample_mw),
                        ('rg', _ff_rg_offered, self._form_factor_rg_candidate,
                         self.set_sample_rg)):
                    if not getattr(best, 'degenerate', False):
                        cand, usable = build(model, best), offered(best)
                    elif getattr(best, f'{quantity}_across_shapes', None) is not None:
                        cand = self._form_factor_across_candidate(model, best, quantity)
                        usable = offered(best) and bool(np.isfinite(cand.value))
                    else:
                        continue
                    self._write_run_value(
                        sample_id, fraction, quantity, (cand.kind, cand.source_id),
                        lambda _r, tier, cand=cand, store=store: store(
                            sample_id, cand, fraction, explicit=tier == 'picked'),
                        usable=usable, refresh_only=True)
            return res

    def sls_noise_choice_applies(self, sample_id: str, fraction: Optional[str] = None) -> bool:
        """True when an ellipsoid or core-shell fit of the sample's masked series would take
        the replicate arm, so its `noise_choice` decides what it reports
        (`analysis.sls.shape_fit_noise_choice_applies`, the fits' own rule); False where the
        points carry no usable replicates or the series cannot be formed yet (no measured
        blank before its acknowledgement, a missing input)."""
        try:
            rr = [r for r in self.masked_rayleigh(sample_id, fraction)
                  if r.concentration_g_per_mL != 0]
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False
        return bool(rr) and sls_engine.shape_fit_noise_choice_applies(rr)

    def _form_factor_result(self, sample_id: str, model: str,
                            fraction: Optional[str] = None, *,
                            noise_choice: Optional[str] = None):
        """Run one form-factor P(q) fit against the CURRENT masked data and return it,
        WITHOUT storing (the pure dispatch shared by `run_form_factor`, which stores, and
        by the Cross-Sample candidate builders, which re-run it fresh so a pooled Rg/Mw
        always saw the same masked data as the Zimm candidates beside it).

        Returns a single ``FormFactorResult`` (sphere / coil / Mie) or a LIST of solutions
        (ellipsoid / core-shell). Reads the settings-seeded SE estimator and, for Mie /
        core-shell, the committed contrast RI(s) -- an unset RI raises a clear ValueError,
        exactly as `run_form_factor` documents, and the ellipsoid and core-shell fits'
        `noise_choice`, None taking the Settings seed, and Combined where the seed is not a
        choice the fits offer (a hand-edited settings.json, or one a newer build wrote), as
        the Noise model box seeds its first choice. The contrasts are fixed user inputs,
        never fitted (invariant 3); the analysis stays pure (controller-mediated)."""
        rr = [r for r in self.masked_rayleigh(sample_id, fraction)
              if r.concentration_g_per_mL != 0]
        if noise_choice is None:
            noise_choice = self.settings.shape_fit_noise_choice
            if noise_choice not in sls_engine.SHAPE_NOISE_CHOICES:
                noise_choice = SHAPE_NOISE_COMBINED
        if model == ff.ELLIPSOID:
            res = sls_engine.ellipsoid_form_factor_analysis(
                rr, estimator=self.settings.se_estimator, noise_choice=noise_choice)
        elif model == ff.CORE_SHELL:
            # m1 (core), m2 (shell) = n_core/n_solvent, n_shell/n_solvent: the sample's two
            # indices over one series' solvent index. (None, None) -> the engine raises a
            # clear "core-shell RI unset" ValueError.
            m1, m2 = self._sls_core_shell_contrasts(sample_id, fraction)
            res = sls_engine.core_shell_form_factor_analysis(
                rr, m1, m2, estimator=self.settings.se_estimator, noise_choice=noise_choice)
        elif model == ff.MIE:
            # m = n_solute/n_solvent: the sample's index over one series' solvent index.
            # None -> the engine raises a clear "solute RI unset" ValueError.
            m = self._sls_mie_contrast(sample_id, fraction)
            res = sls_engine.form_factor_analysis(
                rr, model=model, estimator=self.settings.se_estimator, m=m)
        else:
            res = sls_engine.form_factor_analysis(
                rr, model=model, estimator=self.settings.se_estimator)
        return res

    def set_manual_mw(self, sample_id: str, mw_g_per_mol: float,
                      fraction: Optional[str] = None) -> None:
        """Record a hand-entered Mw for a sample (e.g. characterized in water).

        Marks the provenance 'user' so later runs do not overwrite it and scaling
        plots can prefer it -- the correct path for PVP in a deep eutectic solvent,
        where the in-situ Mw is biased by co-solvent adsorption. A hand-entered Mw is
        treated as a trusted (thermodynamic, calibrated) value.
        """
        # Guarded like its set_manual_rh/set_manual_rg siblings: a hand-typed Mw is the
        # value the scaling plots PREFER over a computed one, so a non-finite entry would
        # travel furthest of the three.
        if not (math.isfinite(mw_g_per_mol) and mw_g_per_mol > 0):
            raise ValueError(
                f"mw_g_per_mol must be a positive finite number, got {mw_g_per_mol!r}.")
        r = self.workspace.samples[sample_id].result_for(fraction)
        r.set_mw(mw_g_per_mol, source='user')
        r.mw_apparent = False
        r.calibrated = True               # trusted value; also clears any stale flag from a prior run
        r.standard_index_known = True     # ... and its cause, as a calibrated fit records it
        r.dn_dc_supplied = True           # ... and the optical-scale flag beside it:
        #                                   a hand-entered Mw needs no dn/dc to be on a real scale
        r.concentration_supplied = True   # ... nor a concentration
        r.mw_wavelength_nm = None         # ... so no wavelength for a gate to stand at
        r.mw_label = 'user-entered'
        r.mw_se = None                    # a hand-entered value carries no statistical SE
        r.mw_se_estimator = None          # ... and no estimator provenance; clear any stale tag
        r.mw_se_basis, r.mw_se_n, r.mw_se_n_max = '', None, None   # ... and no basis
        r.mw_range_lower = r.mw_range_upper = None   # ... and no range
        r.mw_noise_choice = None          # ... and no shape fit's noise choice
        r.mw_model_dependent = False      # a hand-entered Mw assumes no shape; clear any stale flag
        r.mw_model = ''
        r.mw_degenerate = False           # ... and any degenerate flag
        set_result_key(r, 'mw', 'user', None)
        # A typed value names no failed check, and says why it has no ±.
        set_value_notes(r, 'mw', (no_pm('mw_se', 'entered_by_hand'),))
        self._forget_cleared_value(sample_id, fraction, 'mw')

    # --- depolarized light scattering (static) ---
    def compute_depolarization(self, *, i_vv: Optional[float] = None,
                               i_vh: Optional[float] = None,
                               rho_v: Optional[float] = None,
                               dark_count: float = 0.0,
                               i_vv_se: Optional[float] = None,
                               i_vh_se: Optional[float] = None):
        """Static depolarization analysis (assumes vertically polarized incident light).

        Provide EITHER the VV and VH intensities (in the SLS file's own units; only
        their ratio matters), OR a depolarization ratio rho_v directly. Returns a
        DepolarizationResult (rho_v, rho_u, delta^2, Cabannes factor, validity).
        Pure pass-through to analysis.depolarization -- no state is changed. A typed ratio
        has no ± because it was entered by hand, and its `no_pm` note says so.
        """
        if rho_v is not None:
            # A direct ratio: analyze with unit VV so I_VH / I_VV = rho_v exactly. The ratio
            # was typed, so its absent ± is named for that, never for the unit intensities.
            res = depol_engine.analyze_depolarization(1.0, float(rho_v))
            return replace(res, notes=tuple(
                no_pm('rho_v_se', 'entered_by_hand')
                if n.code == 'no_pm' and 'rho_v_se' in n.about else n for n in res.notes))
        if i_vv is None or i_vh is None:
            raise ValueError(
                "Provide both VV and VH intensities, or a depolarization ratio rho_v.")
        return depol_engine.analyze_depolarization(
            float(i_vv), float(i_vh), dark_count=float(dark_count),
            i_vv_se=i_vv_se, i_vh_se=i_vh_se)

    def cabannes_corrected_mw(self, sample_id: str, fraction: Optional[str],
                              cabannes_factor: float) -> Optional[CabannesCorrectedMw]:
        """Isotropic-corrected Mw = f * Mw for this sample's current Mw (display only).

        Returns a `CabannesCorrectedMw`, or None if the sample has no Mw yet. Display
        only: the correction is NOT written back to the SampleResult, where it would need
        a provenance of its own. The factor f comes from a DepolarizationResult
        (= 1 - 4/3 rho_v). The corrected value is None where no computation may read the
        stored Mw (`SampleResult.computable_mw`: one read off an intercept at or below
        zero, a Berry 1/a² included), which stays shown as stored; where it is formed from
        a stored Mw that carries a failed check of its own (`_input_flagged`), its verdict
        is False and its note says so.
        """
        s = self.workspace.samples[sample_id].result_for(fraction)
        mw = s.mw_g_per_mol
        if mw is None or not math.isfinite(mw):
            return None
        usable = s.computable_mw()
        corrected = None if usable is None else usable * float(cabannes_factor)
        flagged = ((RESULT_QUANTITY_TITLES['mw'],)
                   if corrected is not None and _input_flagged(s, 'mw') else ())
        return CabannesCorrectedMw(
            mw_g_per_mol=mw, mw_corrected_g_per_mol=corrected, mw_source=s.mw_source,
            is_apparent=bool(s.mw_apparent), mw_corrected_reliable=not flagged,
            notes=_formed_inputs_note('mw_corrected_g_per_mol', 'values', flagged, 1))

    # --- additional SLS analyses (all use the committed calibration) ---
    def run_rayleigh(self, sample_id: str, fraction: Optional[str] = None):
        """Excess Rayleigh ratio per concentration (one RayleighRatioResult each)."""
        key = ('rayleigh', sample_id, fraction)
        with self._withdraw_on_refusal(key):
            rr = self._rayleigh_for_sample(sample_id, fraction)
            self.results[key] = rr
            return rr

    def run_debye(self, sample_id: str, concentration_g_per_mL: SeriesKey,
                  *, fraction: Optional[str] = None,
                  qrg_max_valid: Optional[float] = None):
        """Single-concentration apparent Debye analysis (Kc/dR vs q^2) of the series
        `concentration_g_per_mL` keys: a concentration, or a `SeriesId` for a series with
        no concentration, whose Mw is then on an arbitrary concentration scale. The result
        is stored under `('debye', sample_id, that key, fraction)`. The qRg validity limit
        seeds from settings when not given. A pick of the Mw or Rg the Cross-Sample
        builders list for this series' Debye fit takes this Run's value and stays picked
        (`_refresh_per_series_pick`)."""
        key = ('debye', sample_id, concentration_g_per_mL, fraction)
        with self._withdraw_on_refusal(key):
            if qrg_max_valid is None:
                qrg_max_valid = self.settings.guinier_qrg_max
            r, repeats = self._rayleigh_at_concentration(sample_id, concentration_g_per_mL,
                                                         fraction)
            res = sls_engine.debye_analysis(r, estimator=self.settings.se_estimator,
                                            qrg_max_valid=qrg_max_valid)
            if repeats:
                res = replace(res, notes=res.notes + (Note('repeat_series_unused'),))
            self.results[key] = res
            self._refresh_per_series_pick(sample_id, fraction, 'debye',
                                          concentration_g_per_mL, res)
            return res

    def run_guinier(self, sample_id: str, concentration_g_per_mL: SeriesKey,
                    *, qrg_max_valid: Optional[float] = None,
                    fraction: Optional[str] = None):
        """Single-concentration apparent Guinier analysis (ln dR vs q^2) of the series
        `concentration_g_per_mL` keys, as `run_debye` reads it, stored under
        `('guinier', sample_id, that key, fraction)`. The qRg validity limit seeds from
        settings when not given. A pick of this series' Guinier fit is refreshed as
        `run_debye` refreshes one of its own."""
        key = ('guinier', sample_id, concentration_g_per_mL, fraction)
        with self._withdraw_on_refusal(key):
            r, repeats = self._rayleigh_at_concentration(sample_id, concentration_g_per_mL,
                                                         fraction)
            if qrg_max_valid is None:
                qrg_max_valid = self.settings.guinier_qrg_max
            res = sls_engine.guinier_analysis(r, qrg_max_valid=qrg_max_valid,
                                              estimator=self.settings.se_estimator)
            if repeats:
                res = replace(res, notes=res.notes + (Note('repeat_series_unused'),))
            self.results[key] = res
            self._refresh_per_series_pick(sample_id, fraction, 'guinier',
                                          concentration_g_per_mL, res)
            return res

    def _refresh_per_series_pick(self, sample_id: str, fraction: Optional[str],
                                 method: str, series: SeriesKey, res) -> None:
        """The refresh arm of `run_debye` and `run_guinier`: a pick of the Mw or Rg the
        builders list for this fit (`_per_series_mw_candidate`, `_per_series_rg_candidate`)
        takes the Run's value and stays picked, the tier rule's Run arm (`SampleResult`'s
        docstring); a value `_sls_run_value_usable` refuses (a non-finite one, an Mw no
        computation may read) refreshes the pick alone and withdraws a 'computed' value of
        this fit. The series is found by its
        key's identity among the masked non-zero list, as the builders find it, and the
        key names that series and its concentration, never its place in that list
        (`_per_series_source_id`), so a mask that hides another series leaves the pick
        matched and the Run refreshes its value and its label. A pick of a series the
        fits no longer read at this concentration (unticked or removed, or behind one a
        merge or a move brought that sorts first) names another series, so the Run leaves
        it as it was. A pick an older session stored, keyed by position or by the
        concentration alone, names no candidate and is not refreshed. A blankless
        sample's fits are offered nowhere (`_offers_cross_sample_candidates`), so they
        refresh nothing, as `run_zimm`."""
        pairs = self._masked_rayleigh_pairs(sample_id, fraction)
        if not self._offers_cross_sample_candidates([r for _iid, r in pairs]):
            return
        choice = _series_choices(
            [(iid, r) for iid, r in pairs if r.concentration_g_per_mL != 0]
        ).get(_series_identity(series))
        if choice is None:
            return
        for quantity, cand, store in (
                ('mw', self._per_series_mw_candidate(method, res, choice), self.set_sample_mw),
                ('rg', self._per_series_rg_candidate(method, res, choice), self.set_sample_rg)):
            self._write_run_value(
                sample_id, fraction, quantity, (cand.kind, cand.source_id),
                lambda _r, tier, cand=cand, store=store: store(
                    sample_id, cand, fraction, explicit=tier == 'picked'),
                usable=_sls_run_value_usable(quantity, cand.value, cand, 'value'),
                refresh_only=True)

    def run_single_angle(self, sample_id: str, concentration_g_per_mL: SeriesKey,
                         angle_deg: float, fraction: Optional[str] = None):
        """Apparent Mw from one angle of the series `concentration_g_per_mL` keys, as
        `run_debye` reads it, stored under `('single_angle', sample_id, that key, angle,
        fraction)`."""
        key = ('single_angle', sample_id, concentration_g_per_mL, angle_deg, fraction)
        with self._withdraw_on_refusal(key):
            r, repeats = self._rayleigh_at_concentration(sample_id, concentration_g_per_mL,
                                                         fraction)
            res = sls_engine.single_angle_mw(r, angle_deg)
            if repeats:
                res = replace(res, notes=res.notes + (Note('repeat_series_unused'),))
            self.results[key] = res
            return res

    def run_single_angle_ladder(self, sample_id: str, angle_deg: float,
                                fraction: Optional[str] = None):
        """Apparent Mw and A2 from the concentration series at ONE angle -- the
        fixed-angle Debye plot, the analysis a single-angle ladder (a derived
        90-degree series, a single-angle instrument) can reach where Zimm/Berry
        refuse for want of a second angle. Everything it returns is apparent
        (invariant 7); the masked Rayleigh results feed it like every sibling."""
        key = ('single_angle_ladder', sample_id, angle_deg, fraction)
        with self._withdraw_on_refusal(key):
            # This angle's ladder runs again, stored or refused (`_end_reload_doubt`); a
            # ladder of another angle is another fit. Its slot is the key the Run writes
            # below (`res.angle_deg` is `angle_deg`), compared whole (`result_key_matches`).
            slot = (_LADDER_KIND, _ladder_source_id(angle_deg))
            self._end_reload_doubt(sample_id, fraction, lambda kind, own: (kind, own) == slot)
            masked = self.masked_rayleigh(sample_id, fraction)
            rr = [r for r in masked if r.concentration_g_per_mL != 0]
            res = sls_engine.single_angle_ladder(rr, angle_deg,
                                                 estimator=self.settings.se_estimator)
            self.results[key] = res
            # A pick of this angle's ladder (`ladder@<angle>`) takes the Mw and A2 the
            # builders list for it, re-derived from the same masked series
            # (`_ladder_mw_candidate`, `_ladder_a2_candidate`), and stays picked, the tier
            # rule's Run arm (`SampleResult`'s docstring); one `_sls_run_value_usable`
            # refuses refreshes the pick alone. A blankless sample's fits are offered
            # nowhere (`_offers_cross_sample_candidates`), so it refreshes nothing.
            if self._offers_cross_sample_candidates(masked):
                for quantity, cand, store in (
                        ('mw', self._ladder_mw_candidate(res), self.set_sample_mw),
                        ('a2', self._ladder_a2_candidate(res), self.set_sample_a2)):
                    self._write_run_value(
                        sample_id, fraction, quantity, (cand.kind, cand.source_id),
                        lambda _r, tier, cand=cand, store=store: store(
                            sample_id, cand, fraction, explicit=tier == 'picked'),
                        usable=_sls_run_value_usable(quantity, cand.value, cand, 'value'),
                        refresh_only=True)
            return res

    def run_calibration_free_a2(self, sample_id: str, angle_deg: float,
                               mw_g_per_mol: Optional[float] = None,
                               fraction: Optional[str] = None):
        """2 A2 Mw (and A2 if a TRUSTWORTHY Mw is known) from intensity ratios.

        The PRODUCT 2*A2*Mw is genuinely calibration-free: it is slope/intercept of a
        ratio of excess intensities, so the unknown scale cancels. The ABSOLUTE
        A2 = (2*A2*Mw)/(2*Mw) is NOT -- it inherits the scale of whatever Mw divides it.

        So the sample's STORED Mw is passed through only when a computation may read it
        (`SampleResult.computable_mw`: finite, above zero, not read off a non-positive
        intercept) and it is on a real absolute scale: hand-entered, or from a calibrated
        run (`mw_is_arbitrary_scale`, the one predicate). Otherwise None goes to the
        engine, which returns a2 = a2_se = None --
        the honest withhold: an absolute A2 built on an arbitrary-scale Mw is not an A2,
        and a SE on it is a SE on a quantity that has no scale (invariant 8). An explicitly
        supplied `mw_g_per_mol` is the caller's own value and is trusted as given.

        A stored Mw that is passed through and carries a failed check of its own
        (`_input_flagged`) fails the absolute A2's verdict (`a2_reliable`), its note on
        the result; the product's `two_a2_mw_reliable` is never failed by it, since the
        product does not read the Mw.
        """
        key = ('cal_free_a2', sample_id, angle_deg, fraction)
        with self._withdraw_on_refusal(key):
            rr = [r for r in self.masked_rayleigh(sample_id, fraction)
                  if r.concentration_g_per_mL != 0]
            mw = mw_g_per_mol
            flagged: Tuple[str, ...] = ()
            if mw is None:
                r = self.workspace.samples[sample_id].result_for(fraction)
                # TWO questions, both about the value actually being passed, so the guard is
                # sized to the division it protects. `computable_mw` asks whether a
                # computation may read the value at all: finite at both tails (a stored inf
                # would print A2 = 0.0 +/- 0.0, a clean theta-solvent reading, and a nan
                # nan +/- nan), above zero, and not read off a non-positive intercept (a
                # Berry 1/a² is positive at either sign). `is_arbitrary_scale` answers only
                # "is the SCALE unknown?", False for a non-finite value, so neither suffices.
                stored = r.computable_mw()
                if stored is not None and not r.mw_is_arbitrary_scale():
                    mw = stored
                    flagged = ((RESULT_QUANTITY_TITLES['mw'],)
                               if _input_flagged(r, 'mw') else ())
            res = sls_engine.calibration_free_a2(rr, angle_deg, mw_g_per_mol=mw,
                                                 estimator=self.settings.se_estimator)
            if flagged:
                res = replace(res, a2_reliable=False, notes=res.notes + _formed_inputs_note(
                    'a2_mol_mL_per_g2', 'values', flagged, 1))
            self.results[key] = res
            return res

    def _series_by_concentration(self, sample_id: str, fraction: Optional[str] = None
                                 ) -> Dict[Any, Tuple[Any, Tuple[Any, ...]]]:
        """THE rule for which series a single-concentration path reads, keyed by the
        series' key in its comparison form (`_series_identity`):
          * an entered concentration is keyed by its identity
            (`round_concentration_for_identity`): the first series the fits read at it
            (`_sls_read_series`), in `masked_rayleigh` order, which is load order, with the
            other series read at that identity, the repeats that are not used;
          * a series with no concentration is keyed by its `SeriesId`, its own entry and
            never a repeat of another, since two unknown concentrations may differ.
        The partition, `_rayleigh_at_concentration` and the Cross-Sample Debye and Guinier
        candidates all read it, so the partition, the Debye, Guinier and single-angle fits
        and their candidates compute from one series. Masked as `masked_rayleigh` masks: a
        series the fits do not read is no entry and no repeat, so unticking the first
        series at a concentration moves these fits to the next one read there.
        `_series_choices` is its one body."""
        return {k: (s.rayleigh, s.repeats) for k, s in
                _series_choices(self._masked_rayleigh_pairs(sample_id, fraction)).items()}

    def _rayleigh_at_concentration(self, sample_id: str,
                                  concentration_g_per_mL: Optional[SeriesKey],
                                  fraction: Optional[str] = None):
        """(the series `concentration_g_per_mL` keys, its unused repeats), chosen by
        `_series_by_concentration` at the key's identity (`_series_identity`), never by
        `==`: a concentration, or a `SeriesId` for a series with no concentration; None
        selects nothing. Masked, so Debye and Guinier read the first series the fits read
        at that identity, honour hidden angles and points, and refuse a key at which the
        fits read no series."""
        hit = (None if concentration_g_per_mL is None else
               self._series_by_concentration(sample_id, fraction).get(
                   _series_identity(concentration_g_per_mL)))
        if hit is not None:
            return hit
        if isinstance(concentration_g_per_mL, SeriesId):
            lm = self.workspace.measurements.get(concentration_g_per_mL.item_id)
            where = ('in that series, which is no longer loaded' if lm is None else
                     f'in the series {measurement_display_name(lm)}, which has no '
                     f'concentration')
            raise ValueError(f"No analysable data {where} (is it hidden by the mask?).")
        raise ValueError(
            f"No analysable data at concentration {concentration_g_per_mL} g/mL "
            f"(is it hidden by the mask?).")

    # ----------------------------------------------------------------------
    # SLS data mask (per sample; a live analysis filter, persisted in sessions)
    # ----------------------------------------------------------------------
    def _sources_to_retick(self, item_ids) -> List[Tuple[str, Optional[str], str]]:
        """Before an act takes `item_ids` out of their samples (a removal or a move), the
        sources to tick again after it, as (sample, fraction, source): those of each SLS
        replicate average among them that the fits read (`_sls_read_series`), the act not
        taking the source too. An average the fits read stands in for its sources, which
        its making unticked, so once it is gone they are read again, one the user had
        unticked before averaging included, since they chose it for the average; an
        average the fits do not read changes no tick, and nothing records which ticks an
        average moved. Read before the act, while the average still sits in its sample."""
        ws = self.workspace
        ids = set(item_ids)
        owners = {(ws.sample_id_of(iid), ws.measurements[iid].committed_params.get('mw_fraction'))
                  for iid in ids if iid in ws.measurements
                  and ws.measurements[iid].kind == 'sls'}
        out: List[Tuple[str, Optional[str], str]] = []
        for sid, frac in owners:
            if sid is None:
                continue
            for avg in self._sls_read_series(sid, frac):
                if avg.item_id in ids and is_replicate_average(avg):
                    out += [(sid, frac, src) for src in avg.derived_from or () if src not in ids]
        return out

    def _retick_sources(self, retick) -> None:
        """After the act, tick each source `_sources_to_retick` named that its sample and
        fraction still hold, by the program's tick (`_show_series`), which keeps the clicks
        on the plot."""
        for sid, frac, src in retick:
            lm = self.workspace.measurements.get(src)
            if (lm is not None and self.workspace.sample_id_of(src) == sid
                    and lm.committed_params.get('mw_fraction') == frac):
                self._show_series(sid, SeriesId(src), True, frac)

    def sls_mask(self, sample_id: str, fraction: Optional[str] = None) -> SLSMask:
        """The (sample, fraction) mask (created empty on first access). Masks are
        per-fraction so masking a point in one Mw fraction does not hide an
        overlapping concentration in another."""
        return self.sls_masks.setdefault((sample_id, fraction), SLSMask())

    def mask_angle(self, sample_id: str, angle_deg: float,
                   fraction: Optional[str] = None) -> None:
        self.sls_mask(sample_id, fraction).masked_angles.add(float(angle_deg))

    def unmask_angle(self, sample_id: str, angle_deg: float,
                     fraction: Optional[str] = None) -> None:
        m = self.sls_mask(sample_id, fraction)
        m.masked_angles = {a for a in m.masked_angles if not _same_angle(a, angle_deg)}

    # The series writers below take a `SeriesKey`: a concentration writes the concentration
    # sets, a `SeriesId` its item id into the series sets, never the object, since the mask
    # is written to a session as JSON (`SLSMask.to_dict`).
    def mask_concentration(self, sample_id: str, c_g_per_mL: SeriesKey,
                           fraction: Optional[str] = None) -> None:
        m = self.sls_mask(sample_id, fraction)
        if isinstance(c_g_per_mL, SeriesId):
            m.masked_series.add(c_g_per_mL.item_id)
        else:
            m.masked_concentrations.add(float(c_g_per_mL))

    def unmask_concentration(self, sample_id: str, c_g_per_mL: SeriesKey,
                             fraction: Optional[str] = None) -> None:
        m = self.sls_mask(sample_id, fraction)
        if isinstance(c_g_per_mL, SeriesId):
            m.masked_series.discard(c_g_per_mL.item_id)
            return
        m.masked_concentrations = {x for x in m.masked_concentrations
                                   if not _same_concentration(x, c_g_per_mL)}

    def mask_point(self, sample_id: str, c_g_per_mL: SeriesKey, angle_deg: float,
                   fraction: Optional[str] = None) -> None:
        m = self.sls_mask(sample_id, fraction)
        if isinstance(c_g_per_mL, SeriesId):
            m.masked_series_points.add((c_g_per_mL.item_id, float(angle_deg)))
        else:
            m.masked_points.add((float(c_g_per_mL), float(angle_deg)))

    def unmask_point(self, sample_id: str, c_g_per_mL: SeriesKey, angle_deg: float,
                     fraction: Optional[str] = None) -> None:
        m = self.sls_mask(sample_id, fraction)
        if isinstance(c_g_per_mL, SeriesId):
            m.masked_series_points = {
                p for p in m.masked_series_points
                if not (p[0] == c_g_per_mL.item_id and _same_angle(p[1], angle_deg))}
            return
        m.masked_points = {p for p in m.masked_points
                           if not (_same_concentration(p[0], c_g_per_mL)
                                   and _same_angle(p[1], angle_deg))}

    def clear_sls_mask(self, sample_id: str, fraction: Optional[str] = None) -> None:
        self.sls_masks.pop((sample_id, fraction), None)

    def masked_rayleigh(self, sample_id: str, fraction: Optional[str] = None):
        """Per-series RayleighRatioResults with the (sample, fraction) mask applied:
        masked points -> NaN (dropped by the engine's finite filters); a series the mask
        hides whole, by its concentration or its own tick, is omitted
        (`_sls_read_series`). Used for analysis and the Zimm grid. The unmasked results (for
        graying hidden points on a plot) come from run_rayleigh. `_masked_rayleigh_pairs`
        without the item ids."""
        return [r for _iid, r in self._masked_rayleigh_pairs(sample_id, fraction)]

    def _masked_rayleigh_pairs(self, sample_id: str, fraction: Optional[str] = None
                               ) -> List[Tuple[str, Any]]:
        """`masked_rayleigh`, each result paired with its series' item id
        (`_paired_rayleigh_for_sample`): the series the fits read (`_sls_read_series`), in
        load order, every other series left out whatever the mask holds. On those, the
        mask's hidden angles and points are NaN, read at each series' key (`_series_key`):
        its concentration, or its `SeriesId` when it has none, so a series with no
        concentration is masked by its item id alone, and a hidden point of a series with
        a concentration is hidden in every series at that concentration."""
        read = {lm.item_id for lm in self._sls_read_series(sample_id, fraction)}
        pairs = [(item_id, r) for item_id, r in
                 self._paired_rayleigh_for_sample(sample_id, fraction) if item_id in read]
        mask = self.sls_masks.get((sample_id, fraction))
        if mask is None or mask.is_empty():
            return pairs
        out = []
        for item_id, r in pairs:
            key = _series_key(r.concentration_g_per_mL, item_id)
            kc = np.asarray(r.kc_over_dR_mol_per_g, dtype=float).copy()
            dR = np.asarray(r.excess_rayleigh_cm_inv, dtype=float).copy()
            for i, ang in enumerate(r.angles_deg):
                if mask.is_masked(key, float(ang)):
                    kc[i] = np.nan
                    dR[i] = np.nan
            out.append((item_id, replace(r, kc_over_dR_mol_per_g=kc,
                                         excess_rayleigh_cm_inv=dR)))
        return out

    def solvent_blank_disagreement(self, sample_id: str) -> Optional[float]:
        """How far the sample's later c = 0 blanks sit from its first, as a factor.

        Returns the largest ``max(a/b, b/a)`` between the sample's solvent reference (the
        first-loaded blank) and each extra blank parked on it, symmetric, so it says how
        far apart two blanks are and never which is the higher -- ``1.0`` when they agree, ``None`` when
        no comparison was possible (no extras, or no extra with usable intensities).
        ``None`` means "no figure", never "they agree": a caller must not narrate an
        agreement this did not measure.

        **Why this exists.** A sample holds ONE solvent reference, but Brookhaven's
        angular-scan layout can carry a blank per FILE, so N such files pooled into one
        sample leave N - 1 blanks parked and every series referenced against the
        first-loaded one. `compute_excess_rayleigh_ratio` subtracts that blank from all of
        them, so if the blanks genuinely differ the excess ratio depends on which one was
        subtracted -- and with it Mw, A2, and the angular shape feeding Rg. The ratio
        compares the blanks, not the results: on the case below, blanks 2.2x apart moved
        the excess ratio 1.6x.

        Measured on real data: two acquisitions of one sample
        differed 2.2x at the first angle, which is a 1.6x error in the excess ratio. That
        is why this returns a NUMBER and not merely the fact that extras exist: "kept but
        unused" reads as bookkeeping, a figure does not. It is a value, never a verdict:
        the program applies no criterion for two blanks to agree.

        Since then each series is paired with its own blank (`Workspace.solvent_reference_for`,
        whose rules start from the user's per-series choice in the Data tab and the
        blank of the same source file), so this
        figure is informational: it says the pooled blanks differ, and therefore that
        the pairing matters -- a series that fell back to the sample slot because its
        file carried no blank is the one to check.

        Compared per angle wherever the two blanks share an angle grid, since per angle is
        what the subtraction actually does; falls back to mean intensity when they do not
        overlap at all, which still catches a level shift.
        """
        s = self.workspace.samples.get(sample_id)
        ref = self.workspace.solvent_reference(sample_id)
        if s is None or ref is None or not s.extra_solvent_reference_item_ids:
            return None

        def series(lm):
            """Finite, strictly-positive (angle, intensity) pairs, or (None, None).

            Positive because the comparison is a RATIO: a zero or negative intensity --
            a dark-count-subtracted blank can be either -- would divide by zero or flip
            the sign, and neither is a meaningful disagreement figure.
            """
            try:
                a = np.asarray(lm.raw['angles_deg'], dtype=float)
                i = np.asarray(lm.raw['intensities'], dtype=float)
            except (KeyError, TypeError, ValueError):
                return None, None
            if a.shape != i.shape:
                return None, None
            ok = np.isfinite(a) & np.isfinite(i) & (i > 0.0)
            return (a[ok], i[ok]) if ok.any() else (None, None)

        ref_a, ref_i = series(ref)
        if ref_i is None:
            return None

        # `worst` starts unset, NOT at 1.0. If no extra blank turns out to be comparable,
        # the honest answer is "no figure" -- returning 1.0 would report agreement we did
        # not measure, and the caller would tell the user the blanks match when the truth
        # is that one of them has no usable intensities.
        worst: Optional[float] = None
        for item_id in s.extra_solvent_reference_item_ids:
            lm = self.workspace.measurements.get(item_id)
            if lm is None:
                continue
            ex_a, ex_i = series(lm)
            if ex_i is None:
                continue
            # Match on the angle grid where possible, by the one angle identity
            # (`round_angle_for_identity`): two acquisitions of the same scan write the same
            # NOMINAL angles, and an exact float compare would drop every pair over a
            # formatting difference.
            ref_r = np.array([round_angle_for_identity(float(v)) for v in ref_a])
            ex_r = np.array([round_angle_for_identity(float(v)) for v in ex_a])
            shared = np.intersect1d(ref_r, ex_r)
            if shared.size:
                r = np.array([ref_i[ref_r == v][0] for v in shared])
                e = np.array([ex_i[ex_r == v][0] for v in shared])
            else:
                r, e = np.array([ref_i.mean()]), np.array([ex_i.mean()])
            ratio = float(np.nanmax(np.maximum(r / e, e / r)))
            worst = ratio if worst is None else max(worst, ratio)
        return worst

    # --- accessors for the SLS GUI (axes available in a sample) ---
    def sample_fractions(self, sample_id: str,
                         kind: str = 'sls') -> List[Optional[str]]:
        """Distinct molecular-weight fraction labels among a sample's measurements
        (of the given kind). Returns [None] when nothing is labeled (the common
        single-fraction case). Sorted with None (unlabeled) first."""
        fracs = {lm.committed_params.get('mw_fraction')
                 for lm in self.workspace.sample_measurements(sample_id, kind)}
        if not fracs:
            return [None]
        return sorted(fracs, key=lambda f: (f is not None, f or ''))

    def sample_concentrations(self, sample_id: str,
                             include_zero: bool = False,
                             fraction: Optional[str] = None) -> List[float]:
        """The fraction's concentrations, sorted, one per concentration identity, whatever
        the mask hides: the first-loaded value of each. The value names the identity and
        stays put when a tick moves which series the fits read there: every fit finds its
        series by the identity (`_series_by_concentration`), and the SLS tab reselects a
        drawn fit by this value, so a value that moved with a tick (two entries of one
        concentration differing in their last bit) would leave the drawn fit unselected.
        With `include_zero`, the sample reference's concentration joins them."""
        first: Dict[Optional[float], float] = {}
        for lm in self._sls_members(sample_id, fraction):
            c = lm.committed_params.get('concentration_g_per_mL')
            if c is not None:
                first.setdefault(round_concentration_for_identity(c), c)
        if include_zero:
            ref = self.workspace.solvent_reference(sample_id)
            c = None if ref is None else ref.committed_params.get('concentration_g_per_mL')
            if c is not None:
                first.setdefault(round_concentration_for_identity(c), c)
        return sorted(first.values())

    def sample_angles(self, sample_id: str,
                      fraction: Optional[str] = None) -> List[float]:
        """The measured angles the Angles list and the Angle box offer, sorted: the angle
        set of the first series the fits read (`_sls_read_series`), else of the first
        loaded, else of the sample's reference blank (a Zimm set shares one angle set).
        Each angle of a series takes the first-loaded value of its angle identity
        (`round_angle_for_identity`) over the fraction's series, as
        `sample_concentrations` gives each concentration: the SLS tab reselects a drawn
        fit's angle by this value, so it stays put when a tick or an average moves which
        series the fits read to one whose angles differ in their last bits."""
        members = self._sls_members(sample_id, fraction)
        series = self._sls_read_series(sample_id, fraction) or members
        if series:
            first: Dict[float, float] = {}
            for lm in members:
                for a in lm.raw.get('angles_deg', []):
                    first.setdefault(round_angle_for_identity(float(a)), float(a))
            return sorted(first.get(round_angle_for_identity(float(a)), float(a))
                          for a in series[0].raw.get('angles_deg', []))
        ref = self.workspace.solvent_reference(sample_id)
        if ref is not None:
            return sorted(float(a) for a in ref.raw.get('angles_deg', []))
        return []

    # ----------------------------------------------------------------------
    # Utilities: the I*sin(theta) instrument check (the generator export: controller_generator)
    # ----------------------------------------------------------------------
    def run_i_sin_theta(self, sample_id: str, mode: str = 'absolute',
                        include_reference: bool = True):
        """I*sin(theta) vs angle, SOLVENT-ONLY (c = 0) measurements for a sample.

        I*sin(theta) is an optical-quality / alignment check: for an ideal
        isotropic, dust-free scattering volume it is flat across angle. That
        interpretation only holds for the solvent reference (c = 0); a polymer
        solution at finite c carries the chain form factor P(q), which is itself
        angle-dependent, so including finite-c curves muddies the diagnostic.
        We therefore plot ONLY the c = 0 measurements (the solvent reference and
        any other c = 0 SLS series). `mode` is 'absolute' or 'normalized'.

        `include_reference` is retained for API compatibility; the c = 0 filter
        already selects the solvent reference, so it no longer changes the set.
        """
        key = ('i_sin_theta', sample_id, mode)
        with self._withdraw_on_refusal(key):
            candidates = list(self.workspace.sample_measurements(sample_id, 'sls'))
            # EVERY blank in the sample, not the reference slot alone: an extra blank is
            # the subtrahend for the series from its own file, so it is exactly the c = 0
            # curve to vet here.
            candidates += self.workspace.blank_candidates(sample_id)
            blanks = [lm for lm in candidates
                      if lm.committed_params.get('concentration_g_per_mL') == 0]
            if not blanks:
                raise ValueError(
                    "I·sin θ shows only solvent-reference (c = 0) curves, and this "
                    "sample has none. Load or assign a c = 0 SLS run.")
            meas = [self.workspace.build(lm.item_id) for lm in blanks]
            # The engine formats a name it is GIVEN (invariant 1). Every curve here is a
            # c = 0 blank of ONE sample, so the sample is the plot's subject and the name
            # carries only what tells the blanks apart.
            res = util.i_sin_theta(
                meas, mode=mode,
                display_names=[measurement_display_name(lm) for lm in blanks])
            self.results[key] = res
            return res
