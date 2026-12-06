"""
The SLS result table's rows: the value, diagnostic and shape-zone rows and the qualifier
words on their labels.
"""
from __future__ import annotations

import dataclasses
import html
import math
from typing import Any, List, Optional, Sequence, Tuple

from PySide6 import QtWidgets

from core.notes import (BASIS_CODES, NOISE_MODEL_CODES, RANGE_ENDINGS, has_note,
                        pm_from_repeats, qualifiers, render, vocabulary)
from core.shape_statement import (ACROSS_SHAPES, best_solution, confidence_percent, in_play,
                                  is_ellipsoid, out_of_play_line, shape_determined,
                                  shape_statement, sphere_clause, zone_row_text)
from gui.field_labels import has_honest_se
from gui.notes_block import absent_pm_words, pm_shown, qualifier_tooltip, shown_qualifiers
from core.formatting import (format_fixed_sig, format_pm_display, format_range_display,
                             format_se_or_range_display)

from gui.sls.common import _scaled_value


def _has_pm(value, se) -> bool:
    """True when `format_pm_display` renders a ± for ``value`` and ``se`` (its own test),
    so a label names the ± words only beside a ± on screen."""
    return value is not None and math.isfinite(value) and has_honest_se(se)


def _shown_attrs(res, attr: str, se_attr: Optional[str], *,
                 dashed: bool = False) -> Tuple[str, ...]:
    """The attributes a row showing ``res``'s value ``attr`` speaks for: the value, and its
    ± field ``se_attr`` wherever the value is a number on screen, so the label takes the ±
    words beside a ± (`gui.notes_block.shown_qualifiers` asks `pm_shown`) and, beside none,
    the cell why it is absent (`gui.notes_block.with_absent_pm`). A ``dashed`` value carries
    no ± and no reason: the dash names its cause."""
    value = getattr(res, attr, None)
    if se_attr and not dashed and value is not None and math.isfinite(value):
        return (attr, se_attr)
    return (attr,)


# The ± qualifiers said once, on the caption above the Results table, rather than on every
# ± row, where long words pushed the values out of a column at the shipped window size: the
# ±'s basis and count, which every ± row of one fit shares, the words whose clause is the
# word, and a shape fit's noise model. The short words stay on the rows.
_CAPTION_CODES: Tuple[str, ...] = (('se_regression',)
                                   + BASIS_CODES
                                   + ('se_excludes_inversion', 'profile_range')
                                   + NOISE_MODEL_CODES)


def _qualified(base: str, unit: str, res, attrs: Sequence[str], *,
               exclude: Sequence[str] = (),
               through_fit: bool = True) -> Tuple[str, str, Tuple[Tuple[str, str], ...]]:
    """A row label with ``res``'s qualifier words for the attributes it shows,
    ``base (unit, word, word)``, the clauses behind the words (its passive tooltip, which on
    a fit's row, ``through_fit``, says a ± from repeats was carried through the fit), and
    the caption words (``_CAPTION_CODES``) the row's ± takes instead of its label, each
    with its clause, for the caption's tooltip."""
    shown = shown_qualifiers(res, attrs, exclude=exclude)
    caption = tuple(dict.fromkeys((vocabulary(q), render(q, counted=True))
                                  for q in shown if q.code in _CAPTION_CODES))
    words = list(dict.fromkeys(vocabulary(q) for q in shown if q.code not in _CAPTION_CODES))
    if '<' in base:        # a rich-text label: the words are text, never markup
        words = [html.escape(w, quote=False) for w in words]
    inner = ', '.join(([unit] if unit else []) + words)
    label = f'{base} ({inner})' if inner else base
    tip = qualifier_tooltip(res, attrs, exclude=exclude, through_fit=through_fit)
    return label, tip, caption


@dataclasses.dataclass
class _Row:
    """One Results-table row: its label and value, and what marks the value.

    ``source`` is the result (or tuple of notes) whose notes mark the value cell, None
    for a cell no note is about (an input, a dashed value); ``attrs`` are the attributes
    the cell shows. ``flag`` names the cell's own verdict: down with no note to mark it
    (a silent condition), the cell keeps its bare ⚠. A ``wrap`` row's value wraps at the
    pane's width, its row as tall as its lines; every other row keeps one line.
    ``caption`` holds the caption's words this row's ± takes, each with its clause, the
    caption's passive tooltip. ``caption_tip`` is calculation nuance about what the
    caption's words name, said once in that tooltip after the clauses, from the rows that
    take a caption word.
    ``reason`` is why the value's ± is absent, "no ±: <reason>"
    (`gui.notes_block.absent_pm_words`), which the cell prints after the value and its
    marker, and ``after`` the words the cell ends with after that reason (a range across
    shapes never formed: `ACROSS_SHAPES`)."""
    label: str
    value: str
    source: Any = None
    attrs: Tuple[str, ...] = ()
    whole: bool = True
    flag: Optional[str] = None
    label_tip: str = ''
    caption: Tuple[Tuple[str, str], ...] = ()
    wrap: bool = False
    caption_tip: str = ''
    reason: str = ''
    after: str = ''
    # True where the ± on screen is from repeats (`core.notes.pm_from_repeats`), whose
    # tooltip already says what lies outside it, the shared blank among it.
    from_repeats: bool = False


def _value_row(base: str, unit: str, text: str, res, attr: str,
               se_attr: Optional[str] = None, *, dashed: bool = False,
               flag: Optional[str] = None, mark: Sequence[str] = (),
               exclude: Sequence[str] = (), through_fit: bool = True) -> _Row:
    """The row of one fitted value: its label qualified for what the cell shows (the ±
    words only beside a ± on screen), the value marked by the notes about ``attr`` (or
    ``mark``) and followed, beside no ±, by why (`_Row.reason`). A ``dashed`` value carries
    no ±, no reason and no marker: the dash names its cause. ``through_fit`` is False on the
    row of a value no fit formed (the single-angle Mw)."""
    shown = _shown_attrs(res, attr, se_attr, dashed=dashed)
    label, tip, caption = _qualified(base, unit, res, shown, exclude=exclude,
                                     through_fit=through_fit)
    repeats = se_attr in shown and pm_from_repeats(res, se_attr) if se_attr else False
    return _Row(label, text, None if dashed else res, tuple(mark) or (attr,),
                flag=flag, label_tip=tip, caption=caption,
                reason=absent_pm_words(res, shown), from_repeats=repeats)


def _append_label_tip(table: QtWidgets.QTableWidget, rows: Sequence[int], text: str) -> None:
    """Append calculation nuance (what a passive tooltip carries; how-to-use is the `?`
    badge's) to the passive tooltip of the label cells of `rows`, after the clauses their
    qualifier words already carry."""
    for r in rows:
        item = table.item(r, 0)
        if item is not None:
            tip = item.toolTip()
            item.setToolTip(f'{tip}\n\n{text}' if tip else text)


def _diagnostic_row(label: str, text: str, res, attr: str) -> _Row:
    """A fit diagnostic (qRg(max)): no qualifier words, marked only by a note about it."""
    return _Row(label, text, res, (attr,), whole=False)


# Calculation nuance on a shape fit's rows, passive tooltips: what a range is, what the
# across-zone value covers, what a zone is.
_RANGE_TIP = ('Profile range at one standard error of the weighted fit, under the noise '
              'model the caption above the table names. See the Theory Guide '
              '§6.7.')
_ZONE_TIP = ('A zone: a stretch of shapes the data do not exclude against the best fit, each '
             'side of a sphere its own{range}. See the Theory Guide §4.9.')
# The clause `_ZONE_TIP` takes beside a zone whose range is on screen.
_ZONE_RANGE_CLAUSE = '; its range is one standard error about its own best point'


def _across_tip(best, *, ranged: bool = True) -> str:
    """The across-zone value rows' tooltip, the drop level read off the fit; with no range
    formed across the zones (`ranged` False), what the value is alone."""
    if not ranged:
        return ("The best fit's value, with no range across the zones the data do not "
                'exclude. See the Theory Guide §4.9.')
    level = confidence_percent(getattr(best, 'zone_drop_confidence', None))
    return (f'The best fit\'s value, ranged across every zone the data do not exclude at '
            f'{level or "the drop level"}. See the Theory Guide §4.9.')


# Why a shape fit's shape is not determined, on the Shape row: what the data cannot see, the
# measurement that can, and, on an ellipsoid, the second cause measured at larger qRg.
_NOT_DETERMINED_TIP = (
    'Several shapes fit these data: a small particle hides its shape, where Rg/Rh with Rh '
    'from DLS measures shape better.')
_SHAPE_FAMILY_TIP = 'At larger qRg a family of elongated or flattened shapes can fit.'
_SHAPE_GUIDE_TIP = 'See the Theory Guide §4.9.3.'

# How the sphere's exclusion confidence reads near a sphere, on an ellipsoid's Shape row: a
# constant property of the nested F test there, measured on planted spheres, never a flag.
_SPHERE_READING_TIP = (
    'At a sphere this confidence is conservative: on planted spheres it read 90 % or more in '
    'about 4 % of fits, against the nominal 10 %, since the test there does not follow the '
    'law it is read against. See the Theory Guide §6.7.')

# How loosely a determined core-shell fit bounds its inner radius, on its Shape row after the
# range's tooltip: the profile rises slowly toward small cores, so the range's lower side is
# many times wider than the spread of the inner radius over repeat fits (measured on planted
# core-shell fits), a property of the fit and never a flag.
_INNER_CORE_TIP = ('The fit barely constrains how small the inner core could be; the lower '
                   'end of its range shows how far.')

# What few repeat runs leave of a shape fit's shape, said once, in the passive tooltip of the
# caption that names the noise model, on a fit whose noise comes from replicates: on planted fits
# read from two repeat series whose noise rose toward the low angles (a step that copies no real
# set), a prolate ellipsoid's axial ratio and a core-shell's inner radius sat well away from the
# planted ones and their shape's range stayed open on most draws, while every range the root-mean-
# square ratio could read read wide. No size is stated, here or in the guides: a figure from one
# sample on one instrument says nothing about another's. Under equal relative noise it never
# shows, the effect measured on repeats alone; a single series shows `_ONE_SERIES_TIP`.
_FEW_REPEATS_TIP = ('When the noise is judged from only a few repeat runs, the fitted shape of '
                    'a particle comparable to the wavelength can sit well away from the true '
                    'one, and the range of its shape often stays open on one side.')

# What a shape fit read from one series assumes, said once, in the passive tooltip of the
# caption that names the noise model, on a fit under equal relative noise with no repeat runs
# carried: on planted single-series fits whose noise rose toward the low angles, the ranges held
# the planted value far less often than an honest range does (where it rose toward the high
# angles they mostly ran wide). Like `_FEW_REPEATS_TIP` it states no size, for the same reason.
# A fit whose data carry repeat runs never shows it, whatever noise model it reports under.
_ONE_SERIES_TIP = ('From one series the program assumes equal relative noise at every angle; '
                   'its ranges can be much too narrow when the noise varies with angle. '
                   'Repeat runs let the program measure the noise and give checked ranges.')

# Beside `_ONE_SERIES_TIP`'s last sentence, which names repeat runs as the route to a measured
# noise: what that route leaves out. The solvent blank every repeat is referenced against moves
# them together, so an error in it is not in their scatter and no range counts it (the
# Theory-and-Equations-Guide's eq:blank-excess-se, §6.7).
_REPEATS_SHARE_BLANK_TIP = "Their shared blank's error stays outside."

def _with_tip(row: _Row, text: str) -> _Row:
    """`row` with `text` after the clauses its label tooltip already carries."""
    if text:
        row.label_tip = f'{row.label_tip}\n\n{text}' if row.label_tip else text
    return row


def _uncertainty_shown(r, attr: str, q: str) -> Tuple[str, ...]:
    """The attributes a cell shows for `r`'s quantity `q` (value field `attr`): the value,
    and its range where it has one on screen, else its ± where `format_pm_display` prints
    one, else every ± field the quantity has, so the cell says why its ± is absent."""
    if pm_shown(r, f'{q}_range'):
        return (attr, f'{q}_range')
    if _has_pm(getattr(r, attr), getattr(r, f'{q}_se', None)):
        return (attr, f'{q}_se')
    return (attr,) + tuple(f for f in (f'{q}_range', f'{q}_se') if hasattr(r, f))


def _uncertain_text(r, attr: str, q: str, sig: int) -> str:
    """`r`'s quantity `q` with its range or its ± (`format_se_or_range_display`); a range
    never formed (`pm_shown`) is no range."""
    rng = f'{q}_range'
    return format_se_or_range_display(getattr(r, attr), getattr(r, f'{q}_se', None),
                                      getattr(r, rng) if pm_shown(r, rng) else None, sig)


def _uncertain_row(base: str, unit: str, r, attr: str, q: str, sig: int, *,
                   dashed: bool = False, flag: Optional[str] = None,
                   across: Optional[tuple] = None) -> _Row:
    """The row of one value of a shape fit's best zone `r`: with its range (`<q>_range`), no
    ± below the size floor, or, given `across`, the across-zone value and
    range `(value, lower, upper)`, then `ACROSS_SHAPES`. The label names the range's words
    beside a range and the ± words beside a ±, the passive tooltip which it is; where
    neither is on screen the cell says why after the value and its marker (`_Row.reason`),
    a range across shapes never formed in the range's place, before `ACROSS_SHAPES`. A
    `dashed` value (an unknown scale, Mw and A₂) carries no ±, no reason and no marker."""
    reason = after = ''
    if across is not None:
        value, lower, upper = across
        field = f'{q}_across_shapes'
        formed = pm_shown(r, field)
        if formed:
            # A side the profile ran and left open prints as ∞ (`format_range_display`).
            text = f'{format_range_display(value, lower, upper, sig)} {ACROSS_SHAPES}'
            shown = (attr, field)
        else:
            # A range never formed: the value, its marker, why, then ACROSS_SHAPES; the
            # label and its tooltip name no range.
            text, reason, after = (format_pm_display(value, None, sig),
                                   absent_pm_words(r, (field,)), ACROSS_SHAPES)
            shown = (attr,)
        tip = _across_tip(r, ranged=formed)
    else:
        text, shown = _uncertain_text(r, attr, q, sig), _uncertainty_shown(r, attr, q)
        tip = _RANGE_TIP if pm_shown(r, f'{q}_range') else ''
        reason = absent_pm_words(r, shown)
    if q in ('mw', 'a2'):
        text = _scaled_value(r, text)
    if dashed:
        shown, tip, reason, after = (attr,), '', '', ''
    label, label_tip, caption = _qualified(base, unit, r, shown)
    row = _Row(label, text, None if dashed else r, (attr,), flag=flag, label_tip=label_tip,
               caption=caption, reason=reason, after=after)
    return _with_tip(row, tip)


def _zone_shown(z) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """`(marked, shown)` of a zone's row: the fields whose notes mark it, and those its text
    shows, the shape parameter's and its size's ranges where they are set. A range never
    formed names no reason here: its words were never the row's (the caption carries a
    range's), and where no zone in play is ranged the across rows above say why. A zone
    unranged beside ranged ones opens the across range instead (`analysis.sls._hull_range`),
    and no surface names that zone's reason yet."""
    if is_ellipsoid(z):
        pairs = (('axial_ratio', 'axial_ratio_range'),
                 ('long_dimension_nm', 'long_dimension_range'))
    else:
        pairs = (('core_fraction', 'core_fraction_range'), ('r_outer_nm', 'r_outer_range'))
    marked = tuple(value for value, _rng in pairs)
    shown = marked + tuple(rng for _value, rng in pairs if pm_shown(z, rng))
    return marked, shown


def _shape_fit_rows(results: Sequence[Any], sig: int, *, model_title: str,
                   dashed: bool) -> Tuple[List[_Row], List[Tuple[str, Any]]]:
    """The Results-table rows of an ellipsoid or a core-shell fit, the answers first: the
    model and its regime, the shape (`core.shape_statement`), Rg, Mw and A₂ (thermodynamic
    only), then one row for each zone in play, one line for the zones out of play, and the
    best zone's qRg(max) and R².

    Rg, Mw and A₂ are their values across the zones in play where the fit is not determined
    (`degenerate`), else the best zone's own. `dashed` dashes Mw and A₂ (an unknown scale).
    On a fit whose noise comes from replicates the rows carry `_FEW_REPEATS_TIP` for the
    caption's tooltip, and on one read from a single series, whose caption names equal
    relative noise with no repeat runs carried (`noise_equal_relative`), `_ONE_SERIES_TIP`.
    Returns the rows and the notes block's named sources, the zones in play."""
    best = best_solution(results)
    played = in_play(results) or [best]
    ambiguous = bool(best.degenerate)
    regime = 'apparent' if best.is_apparent else 'thermodynamic'
    rows = [_Row(f'{model_title} — {regime}', '')]
    determined = shape_determined(best)
    if is_ellipsoid(best):
        marked = ('axial_ratio',)
        shown = _uncertainty_shown(best, 'axial_ratio', 'axial_ratio') if determined else ()
        flag = 'axial_ratio_reliable'
    else:
        marked = ('r_core_nm', 'r_outer_nm')
        shown = (tuple(a for q in ('r_core', 'r_outer')
                       for a in _uncertainty_shown(best, f'{q}_nm', q)) if determined
                 else ())
        flag = None
    label, label_tip, caption = _qualified('Shape', '', best, shown or marked[:1])
    shape = _Row(label, shape_statement(results, sig), best, marked, flag=flag,
                 label_tip=label_tip, caption=caption, wrap=True)
    if determined:
        # What a range is, beside a range on screen only.
        why = _RANGE_TIP if any(pm_shown(best, a) for a in shown
                                if a.endswith(RANGE_ENDINGS)) else ''
    else:
        why = ' '.join((_NOT_DETERMINED_TIP, _SHAPE_FAMILY_TIP, _SHAPE_GUIDE_TIP)
                       if is_ellipsoid(best) else (_NOT_DETERMINED_TIP, _SHAPE_GUIDE_TIP))
    if is_ellipsoid(best):
        nuance = _SPHERE_READING_TIP if sphere_clause(best) else ''
    else:
        nuance = _INNER_CORE_TIP if determined else ''
    rows.append(_with_tip(_with_tip(shape, why), nuance))
    rg_unit = 'nm' if is_ellipsoid(best) else 'nm, contrast-weighted'
    rows.append(_uncertain_row('R<sub>g</sub>', rg_unit, best, 'rg_nm', 'rg', sig,
                               flag='rg_reliable',
                               across=best.rg_across_shapes if ambiguous else None))
    rows.append(_uncertain_row('M<sub>w</sub>', 'g/mol', best, 'mw_g_per_mol', 'mw', sig,
                               dashed=dashed,
                               across=best.mw_across_shapes if ambiguous else None))
    if not best.is_apparent:
        rows.append(_uncertain_row('A₂', 'mol·mL/g²', best, 'a2_mol_mL_per_g2', 'a2', sig,
                                   dashed=dashed,
                                   across=best.a2_across_shapes if ambiguous else None))
    sources: List[Tuple[str, Any]] = []
    for k, z in enumerate(played, 1):
        name = 'Zone' if len(played) == 1 else f'Zone {k}'
        marked_z, shown_z = _zone_shown(z)
        label, label_tip, caption = _qualified(name, '', z, shown_z)
        rows.append(_with_tip(_Row(label, zone_row_text(z, sig), z, marked_z,
                                   flag='axial_ratio_reliable' if is_ellipsoid(z) else None,
                                   label_tip=label_tip, caption=caption, wrap=True),
                              _ZONE_TIP.format(range=_ZONE_RANGE_CLAUSE
                                               if shown_z != marked_z else '')))
        sources.append((name, z))
    if getattr(best, 'noise_model', None) == 'replicates':
        for row in rows:
            row.caption_tip = _FEW_REPEATS_TIP
    elif has_note(qualifiers(best), 'noise_equal_relative'):
        for row in rows:
            row.caption_tip = f'{_ONE_SERIES_TIP} {_REPEATS_SHARE_BLANK_TIP}'
    fold = out_of_play_line(results)
    if fold:
        rows.append(_Row('', fold, wrap=True))
    rows.append(_diagnostic_row('qR<sub>g</sub>(max)', format_fixed_sig(best.qrg_max, sig),
                                best, 'qrg_max'))
    rows.append(_Row('R²', format_fixed_sig(best.r_squared, sig)))
    return rows, sources
