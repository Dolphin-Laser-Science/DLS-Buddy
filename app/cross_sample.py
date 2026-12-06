"""
app/cross_sample.py
===================

The data shapes the controller hands the Cross-Sample tab: one sample's
rho = Rg/Rh with its provenance (`SampleRho`), a scaling plot's points and power-law fit
(`ScalingData`), and the branching readout's rows and table (`ArchitectureRow`,
`ArchitectureData`). Also the rules behind what it offers: which stored values a source
list holds and a Run may write (finite, in range, from a fit that converged), how an SLS
series is chosen per concentration, and how a candidate's scale provenance and
asymmetric range are read off its result. The controller imports and builds them. Qt-free
(invariant 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any, Dict, NamedTuple, Sequence

import numpy as np

from core.notes import Note, has_note
from analysis import utilities as util, dls as dls_engine
from analysis.utilities import ScalingResult
import math
from core.workspace import mw_computable, result_key_matches
from app.fit_requirements import _series_identity, _series_key
from analysis.dls.cumulants import size_range_check as _dls_size_range_check


@dataclass
class SampleRho:
    """The shape parameter rho = Rg/Rh for one sample, with full provenance.

    Bundles the underlying RhoResult value with the plain-language source labels
    and the apparent/thermodynamic status of each input. `is_apparent` is True if
    EITHER Rg or Rh is apparent, as the sample records each -- rho is only a
    thermodynamic shape parameter when both inputs are thermodynamic values (an Rg
    from a Zimm/Berry extrapolation, for instance). `rho_reliable` is False when either
    radius is a flagged input, a stored value carrying a failed check of its own (a
    scale cause aside); `notes` then holds the count, naming which. The value and its
    shape reading are still given, flagged.
    """
    sample_id: str
    rho: float
    rg_nm: float
    rh_nm: float
    rg_label: str
    rh_label: str
    rg_source: str               # 'computed' | 'picked' | 'user'
    rh_source: str               # 'computed' | 'picked' | 'user'
    is_apparent: bool
    interpretation: str
    shape: str = ''              # concise architecture label (e.g. 'random coil')
    rho_se: Optional[float] = None  # statistical SE (only when both Rg and Rh have one)
    se_estimator: Optional[str] = None  # covariance estimator behind rho_se (Rg/Rh
    #                                     regression SEs); None when rho_se is None
    rg_se: Optional[float] = None   # regression SE of Rg (None if Rg has no honest ±),
    rh_se: Optional[float] = None   # and of Rh — carried so the display can round each
    #                                 value to the place its own σ supports (invariant 8)
    # The basis each radius's ± is formed on and its count, copied from the stored values
    # (`SampleResult.rg_se_basis`, `rh_se_basis`): '' and None beside no ±. rho's own ±
    # records none; its inputs' name it (`core.notes.inputs_basis_words`).
    rg_se_basis: str = ''
    rg_se_n: Optional[int] = None
    rg_se_n_max: Optional[int] = None  # the largest count beside rg_se_n, `basis_n_max`'s
    rh_se_basis: str = ''
    rh_se_n: Optional[int] = None
    rh_se_n_max: Optional[int] = None
    rg_model_dependent: bool = False  # True = Rg came from a form-factor P(q) fit (assumes a
    #                                   shape) -> the display flags it (neutral ⓘ); orthogonal to
    #                                   is_apparent. Rh is always model-agnostic (DLS).
    rg_model: str = ''              # the assumed shape when rg_model_dependent (e.g. 'sphere')
    rg_degenerate: bool = False     # True = Rg rests on a user-selected DEGENERATE form-factor
    #                                 solution (the data can't distinguish the shape); always implies
    #                                 rg_model_dependent, disclosed one tier stronger
    rho_reliable: bool = True       # False where Rg or Rh is a flagged input (class docstring)
    # The underlying RhoResult's notes (`core.notes.Note`; e.g. the Rg and Rh sample keys
    # disagree, which the cross-sample path never meets: Rg and Rh come from ONE
    # SampleResult, so no keys are compared; the same fact is also emitted via
    # warnings.warn, keep-both). Beside them, the `no_pm` record of each absent ±: rho's,
    # and the record the stored Rg or Rh carries about its own; a ranged Rg's ± and rho's
    # are named by `range_not_pm` (`Controller.compute_sample_rho`).
    notes: Tuple[Note, ...] = ()


@dataclass
class ScalingData:
    """Points + power-law fit for a cross-sample scaling plot (Rg-Mw or A2-Mw).

    One point per included sample: its effective Mw (a user Mw wins) against Rg or
    A2. The fit is a log-log regression -> the exponent (Rg ~ Mw^nu, A2 ~ Mw^-a).
    Parallel lists (sample_ids/labels/mw/y) are the plotted points, in order.
    """
    quantity: str                    # 'rg' or 'a2'
    fit: ScalingResult
    sample_ids: List[str]
    labels: List[str]
    mw: List[float]
    y: List[float]
    # A plotted VALUE is on an arbitrary scale: the Mw (every plot's X axis) or, on the a2
    # axis, the A2 itself -- the one definition lives in `_result_arbitrary_scale`. Named for
    # the CONDITION, not for Mw: unlike its ArchitectureData namesake below, this flag has two
    # possible sources, so the two dataclasses deliberately STOP mirroring here.
    any_arbitrary_scale: bool
    # samples dropped: no Mw a computation may read (`SampleResult.computable_mw`), or a y
    # that is not finite and positive
    n_excluded: int
    # Branched-tagged points: plotted (so the contraction is visible) but held OUT of
    # the linear power-law fit (a branched chain would bias the linear scaling law).
    # Parallel lists, same shape as the fitted points above.
    branched_mw: List[float] = field(default_factory=list)
    branched_y: List[float] = field(default_factory=list)
    branched_labels: List[str] = field(default_factory=list)
    # A plotted point drew a MODEL-DEPENDENT source: a form-factor Mw (any quantity) or, for
    # the rg axis, a form-factor Rg. The exponent then rests on a shape assumption -> flagged
    # (neutral) in the scaling note + export, mirroring any_arbitrary_scale (honesty axis).
    any_model_dependent: bool = False
    # A plotted point drew a DEGENERATE form-factor source (a user-selected solution the data can't
    # distinguish) -> the exponent rests on an ambiguity the user resolved, flagged one tier stronger
    # than any_model_dependent alone.
    any_degenerate: bool = False
    # A plotted point's Mw, or its value on this axis, is apparent -> the exponent derived from
    # it is apparent too, read by `core.notes.qualifiers`.
    any_apparent: bool = False
    # Per-point provenance, parallel to the lists above: the plain-language label of the Mw
    # and of the plotted y value, as `_scaling_point_source` composes them. Carried so the
    # scaling EXPORT can name where each point came from, the `export_architecture` Rg
    # source / Rh source pattern applied to the axes this file actually plots -- which is
    # what makes an apparent single-angle-ladder Mw or A2 name its angle in the file rather
    # than only on screen.
    sources: List[str] = field(default_factory=list)
    branched_sources: List[str] = field(default_factory=list)
    # The scale gates of every plotted point whose value `any_arbitrary_scale` judges
    # arbitrary, relayed from its stored sample result (`SampleResult.scale_notes`) with the
    # points named: about `mw` for an Mw, about `y` for an A2 on the a2 axis. Then one
    # `mw_left_out` record naming each point left out for an Mw read off a non-positive
    # intercept. The exponent's own verdict and its precondition are the fit's
    # (`fit.exponent_reliable`, `fit.notes`).
    notes: Tuple[Note, ...] = ()


@dataclass
class ArchitectureRow:
    """One branched (sample, Mw) architecture readout: the scattering factor g (from
    Rg, if the sample carries one) and/or the hydrodynamic factor h (from Rh). Either
    may be None when that radius is absent -- g needs Rg, h needs Rh."""
    sample_id: str
    label: str
    mw: float
    g_result: Optional['util.ArchitectureResult'] = None
    h_result: Optional['util.HydrodynamicResult'] = None
    # The g-vs-h reading (util.compare_g_h): an interpretation of the two factors, not a note.
    g_h_comparison: str = ''


@dataclass
class ArchitectureData:
    """Branching contraction factors g (Rg) and h (Rh) over the tagged samples + the
    linear reference laws.

    `rg_law` / `rh_law` are the linear-only Rg-Mw and Rh-Mw power laws fit to the
    samples tagged Linear (chain_type; route 2), each independent (a sample can feed
    one and not the other). `rows` is one ArchitectureRow per branched (sample, Mw).
    `message` is a non-empty guidance string when nothing is computable yet (too few
    linear points, or no branched sample tagged).
    """
    rg_law: 'ScalingResult'
    rh_law: 'ScalingResult'
    rg_mw_range: Optional[tuple]     # (min, max) Mw of the linear Rg series; None if no fit
    rh_mw_range: Optional[tuple]     # (min, max) Mw of the linear Rh series; None if no fit
    n_linear_rg: int                 # linear Rg points fitted
    n_linear_rh: int                 # linear Rh points fitted
    rows: List['ArchitectureRow']    # per branched (sample, Mw)
    # Mw-specific by nature, and deliberately NOT renamed alongside ScalingData's
    # `any_arbitrary_scale`: the g/h factors and the reference laws have no A2 axis, so Mw is
    # the only scale-bearing input here and naming it is the more precise caveat.
    any_uncalibrated_mw: bool = False  # a contributing Mw came from an uncalibrated run
    # A contributing Mw (or, for the Rg law/g factor, an Rg) came from a form-factor P(q) fit,
    # so a g/h factor or reference law rests on a particle-shape assumption -> flagged (neutral)
    # in the architecture export, mirroring any_uncalibrated_mw (model-dependence axis).
    any_model_dependent: bool = False
    # A contributing Rg/Mw rests on a user-selected DEGENERATE form-factor solution -> the g/h factor
    # or reference law rests on an ambiguity the user resolved, flagged one tier stronger than
    # any_model_dependent alone.
    any_degenerate: bool = False
    # A contributing Mw, Rg or Rh is apparent -> the laws and every g/h derived from it are
    # apparent too, read by `core.notes.qualifiers`.
    any_apparent: bool = False
    message: str = ''
    # The scale gates of every contributing Mw `any_uncalibrated_mw` judges arbitrary,
    # relayed from its stored sample result (`SampleResult.scale_notes`) with the points
    # named, about the whole readout (the laws and every g/h rest on those Mw); then one
    # `mw_left_out` record naming each point left out for an Mw read off a non-positive
    # intercept.
    notes: Tuple[Note, ...] = ()

    def row_for(self, sample_id: str, mw: Optional[float]) -> Optional['ArchitectureRow']:
        """The ArchitectureRow matching (sample_id, Mw), or None -- lets the GUI join
        g/h onto its per-(sample, fraction) ρ rows. O(1) via a lazily-built index (the
        GUI calls this once per table row, so a linear scan would be quadratic)."""
        if mw is None or not np.isfinite(mw):
            return None
        idx = self.__dict__.get('_row_index')
        if idx is None:
            idx = {(r.sample_id, round(r.mw, 6)): r for r in self.rows}
            self.__dict__['_row_index'] = idx
        return idx.get((sample_id, round(float(mw), 6)))


def _fmt_r2(r2: float) -> str:
    """R^2 for a provenance label; 'n/a' for a degenerate (non-finite) fit."""
    return f"{r2:.3f}" if np.isfinite(r2) else 'n/a'


class _SeriesChoice(NamedTuple):
    """The series the series rule chose at one key (`_series_choices`): its item id, its
    Rayleigh result and the later series at the same key, which no single-concentration
    path reads."""
    item_id: str
    rayleigh: Any
    repeats: Tuple[Any, ...]


def _series_choices(pairs: Sequence[Tuple[str, Any]]) -> Dict[Any, _SeriesChoice]:
    """THE body of `Controller._series_by_concentration`'s rule over `pairs`, (item_id,
    RayleighRatioResult) in load order: for each series key in its comparison form
    (`_series_identity` of `_series_key`), in order of first appearance, the first series
    at it and the repeats after it. A series with no concentration is keyed by its
    `SeriesId`, so it is never a repeat. The Cross-Sample builders apply it to the masked
    non-zero list they enumerate; a candidate's key names the series chosen, by its item
    id and its key (`_per_series_source_id`), never its place in that list."""
    out: Dict[Any, list] = {}
    for item_id, r in pairs:
        key = _series_identity(_series_key(r.concentration_g_per_mL, item_id))
        if key in out:
            out[key][2].append(r)
        else:
            out[key] = [item_id, r, []]
    return {k: _SeriesChoice(iid, r, tuple(rest)) for k, (iid, r, rest) in out.items()}


def _scale_provenance(res) -> dict:
    """The four scale-provenance keywords a candidate carries, read off the result. A fit
    whose result carries no `concentration_supplied` (Zimm, Berry, the ladder) leaves a
    series with no concentration out, so its Mw reads True."""
    return {'calibrated': bool(res.calibrated),
            'standard_index_known': bool(getattr(res, 'standard_index_known', True)),
            'dn_dc_supplied': bool(res.dn_dc_supplied),
            'concentration_supplied': bool(getattr(res, 'concentration_supplied', True))}


def _stored_range(half_widths) -> Tuple[Optional[float], Optional[float]]:
    """The (lower, upper) a `SampleResult` stores for a candidate's `value_range`: (None,
    None) where it has none, else each half-width, an open side stored as `inf`, so a
    stored None means "no range" and never "open"."""
    if half_widths is None:
        return None, None
    lower, upper = (math.inf if h is None else float(h) for h in half_widths)
    return lower, upper


def _ff_solution_ok(solution) -> bool:
    """Shared Rg/Mw precondition for one form-factor solution: it converged. Reads only the
    attributes every form-factor result class has, so it holds for each of them.

    Which solutions of an ellipsoid or core-shell fit are offered, and how, is the
    candidate builders' (`Controller._form_factor_candidates`): this test is only the
    first gate. A FormFactorResult (sphere/coil/Mie) is a single solution, always the
    fit's best."""
    return bool(getattr(solution, 'converged', False))


def _ff_rg_offered(solution) -> bool:
    """Whether a form-factor solution offers a model-dependent Rg candidate:
    `_ff_solution_ok` plus a finite Rg, the value there is to list (a contrast-matched or
    hollow coated sphere's Rg is nan, so it has none). Its verdict does not keep it out,
    the withhold rule every SLS Rg follows (`Controller._sls_rg_candidates_uncached`'s
    docstring): a size collapsed below `analysis.sls.FORM_FACTOR_MIN_SIZE_NM` fails
    `rg_reliable`, and the candidate carries that clause and is never the passive
    default (`Controller._form_factor_rg_candidate`). The verdict is `rg_reliable`, not
    `form_factor_valid`, which is ALSO False past a form-factor minimum, where the size is
    sound."""
    if not _ff_solution_ok(solution):
        return False
    rg = getattr(solution, 'rg_nm', float('nan'))
    return rg is not None and bool(np.isfinite(rg))


def _ff_mw_offered(solution) -> bool:
    """Whether a form-factor solution offers a model-dependent Mw candidate: `_ff_solution_ok`
    plus a finite Mw, the value there is to list. Neither its scale nor its verdict keeps it
    out, the withhold rule every SLS Mw follows (`Controller._sls_rg_candidates_uncached`'s
    docstring): the candidate states its scale on its label and a non-scale failure as its
    clause, never the passive default (`Controller._form_factor_mw_candidate`). Independent
    of Rg-definedness (a core-shell with an undefined Rg can still have a valid Mw)."""
    if not _ff_solution_ok(solution):
        return False
    mw = getattr(solution, 'mw_g_per_mol', float('nan'))
    return mw is not None and bool(np.isfinite(mw))


#: Per-point `quality` tags (from `_dls_run_points`) that are still handed to a
#: sample-level fit. ONE definition, used at every eligibility site: sites that disagree
#: remove a point BEFORE the engine sees it, making the engine's drop disclosure (the
#: dotted plot marker, the result note, the export Comments cell) unreachable from the GUI.
#: `'nonpositive_gamma'`, `'high_pdi'` and `'flagged'` are FLAGGED-BUT-PASSED (allow-but-
#: warn; a flag never refuses): the ENGINE decides, dropping a non-positive Γ with a note
#: and carrying a flagged point's verdict on `rh_reliable`. `'fit_failed'` /
#: `'nonpositive_q'` stop here, because there is no Γ to hand on at all.
FIT_ELIGIBLE_QUALITIES = ('ok', 'high_pdi', 'nonpositive_gamma', 'flagged')


def _rh_value_promotable(rh) -> bool:
    """The value half of `_dls_rh_promotable`: a finite Rh inside the technique's size
    range, read with the engine's one size check so the two never drift."""
    if rh is None or not math.isfinite(rh):
        return False
    return bool(_dls_size_range_check(float(rh), dls_engine.CUMULANT_MAX_RH_NM,
                                      dls_engine.CUMULANT_MIN_RH_NM)[0])


def _peak_below_amplitude_floor(peak) -> bool:
    """Whether a distribution peak carries the `low_amplitude` note its fit minted against
    the amplitude floor it ran with. A mode below that floor fails the requirement for
    evaluating a mode's contribution, so such a peak is offered and never the passive
    default, and the replicate peak average lines up only the peaks at or above the floor.
    The note fails no flag; this predicate is how a reader that chooses among a fit's
    peaks reads it, off the peak."""
    return has_note(peak, 'low_amplitude')


def _sls_run_value_usable(quantity: str, value, source, about: str) -> bool:
    """The SLS Run gate's value test, `_rh_value_promotable`'s counterpart: whether an SLS
    Run's own `quantity` ('mw', 'rg' or 'a2') is a value the tier rule's Run arm may write
    (`SampleResult`'s docstring), else its unusable arm. `source` holds the value's notes
    (the fit's result, or the candidate the Run refreshes) and `about` the field they are
    about there. An Mw is usable when a computation may read it (`mw_computable`: finite,
    above zero, not read off a non-positive intercept, a Berry 1/a² included). An Rg or A2
    is usable when finite: A2 is signed, and the intercept's note fails the Zimm A2 = d/2
    too, a flagged number a Run still writes."""
    if quantity == 'mw':
        return mw_computable(value, source, about)
    return value is not None and bool(np.isfinite(value))


# The tier-3 Zimm/Berry order as each candidate's `quality` (the constant-quality idiom
# the replicate-average Rh uses): `select_default_candidate` ranks it within the tier, so
# Zimm wins unless it is filtered out as not auto-selectable. The rule's home is
# `Controller._sls_rg_candidates_uncached`'s docstring.
_TIER3_METHOD_ORDER = {'zimm': 1.0, 'berry': 0.0}


def _is_run_source(result, quantity, kind, source_id) -> bool:
    """Does the key `result` stores for `quantity` name the source (kind, source_id) an
    explicit Run computes? A Run names its own exact key, so a pick of another id of the
    same kind, a re-derived Γ-vs-q² or D-vs-c line beside a stored run, is another
    source. Fails closed as `result_key_matches` does: a keyless value, or a source with
    no id, names no Run's source. The tier rule's Run arm reads it (`SampleResult`'s
    docstring)."""
    return result_key_matches(result, quantity, kind, source_id)
