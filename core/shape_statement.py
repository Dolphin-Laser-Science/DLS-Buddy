"""
core/shape_statement.py
=======================

The one place a form-factor fit's shape is put into words: the ellipsoid's side of a sphere
(prolate or oblate), whether the data determine the shape, and each zone's own short
description, for every surface that shows an ellipsoid or a core-shell fit (the SLS tab, the
export, the P(q) legend and the Cross-Sample labels).

A fit returns a list of zones, one per interval of the shape parameter the data allow (the
ellipsoid's axial ratio, the core-shell's core fraction), each carrying the fit-wide facts the
same on every member (`degenerate`, the ellipsoid's `sphere_exclusion_confidence`, the
profile's axis) and its own (its value, its interval as the shape parameter's range, its
interval field, in play its stretch of the drop set, its exclusion confidence, whether it is
out of play, whether it is the fit's best). The rules, read off those fields:

- **The best zone.** The one the fit marks `is_best`, whose values the across-shape readings
  carry. Another zone may read an exclusion confidence of 0 too, one the data cannot tell
  from the best; it reads no exclusion, and is not the best.
- **Determined or not.** The fit is determined when its `degenerate` is False: one zone in
  play, closed on both sides, and on the ellipsoid the sphere outside the set the zones in play
  are read from.
- **A zone's side.** An ellipsoid zone whose range lies wholly above an axial ratio of 1 is
  prolate, wholly below it oblate, where the sphere lies outside the set the zones in play
  are read from, its exclusion confidence above the fit's `zone_drop_confidence`; a zone whose
  range reaches 1 or that has no range, and any zone beside a sphere inside that set or with
  no sphere confidence, has no side. A range that clears 1 tests the sphere only at the
  range's own level, one standard error, so a side is named at the drop level alone, the
  level the fit's side word reads.
- **The fit's side word.** "prolate" or "oblate" when every zone in play has that side and the
  sphere lies outside the set the zones in play are read from, its exclusion confidence above
  the fit's `zone_drop_confidence`; "prolate or oblate" when zones in play lie on both sides or
  the sphere is in that set, and a determined fit names no side then. Within that set the side
  of 1 is not one the data exclude.
- **The whole axis.** The zones in play cover the whole search extent when their stretches of
  the drop set, the shapes the data do not exclude at the fit's `zone_drop_confidence` (the
  ellipsoid's `axial_ratio_interval`, the core-shell's `core_fraction_interval`), in order,
  run from one open end to the other, each meeting the next: one zone open on both sides, or
  the ellipsoid's two zones split at the sphere. It reads that set, as the side word does,
  never the zones' one-standard-error ranges.
- **The confidences** print as whole percentages: a confidence N = round(100 × c), and the
  floor of a set "excluded at ≥ X %", X the lowest rounded down. The data never make a
  confidence certain, so one that would print 100 prints "> 99 %"; and one above 0 that
  would print 0 prints "< 1 %", since "excluded at 0 %" reads as not excluded at all.

Pure functions of a result's fields: no Qt, no I/O, and nothing imported from `analysis`.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple, TypeGuard

from core.formatting import (format_fixed_sig, format_range_display,
                             format_se_or_range_display, format_value_display)

#: The significant figures a zone's words print at where no display setting reaches: the
#: export's text cells (every number they name has a full-precision column of its own), the
#: P(q) legend and the Cross-Sample labels.
SHAPE_TEXT_SIG = 3

#: The side words of a sphere's two sides, and of a fit the data leave on either.
PROLATE, OBLATE = 'prolate', 'oblate'
EITHER_SIDE = 'prolate or oblate'

#: The words that name a value ranged across every zone in play (a fit's
#: `<quantity>_across_shapes`), on the SLS tab's row and on its Cross-Sample candidate.
ACROSS_SHAPES = 'across every shape the data allow'


def is_ellipsoid(zone: Any) -> bool:
    """An ellipsoid zone: one that carries an axial ratio."""
    return hasattr(zone, 'axial_ratio')


def _finite(x: Any) -> TypeGuard[float]:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _marked_best(zone: Any) -> Optional[bool]:
    """Whether the fit marks this zone its best (`is_best`); None for a result that carries
    no such mark."""
    mark = getattr(zone, 'is_best', None)
    return None if mark is None else bool(mark)


def best_solution(zones: Sequence[Any]) -> Optional[Any]:
    """The best zone of a fit, the one it marks best (`is_best`), whose values the fit's
    across-shape readings carry: another zone may read an exclusion confidence of 0 too.
    Where no zone is marked (the sphere, coil and Mie fits' one result, the no-fit sentinel),
    the first whose exclusion confidence is 0, else the first listed. None for an empty
    list."""
    zones = list(zones)
    for zone in zones:
        if _marked_best(zone):
            return zone
    for zone in zones:
        if getattr(zone, 'exclusion_confidence', None) == 0:
            return zone
    return zones[0] if zones else None


def in_play(zones: Sequence[Any]) -> list:
    """The zones of a fit still in play: every listed zone but those the data exclude at the
    fit's drop level (`excluded`)."""
    return [z for z in zones if not getattr(z, 'excluded', False)]


def shape_determined(zone: Any) -> bool:
    """Whether the data determine the fit's shape (the module docstring's rule)."""
    return bool(getattr(zone, 'converged', False)) and not getattr(zone, 'degenerate', False)


def _shown_percent(n: int, confidence: float, *, at_least: bool = False) -> str:
    """The whole percentage `n` read off `confidence`, as printed: '> 99 %' for 100 or more;
    then '≥ n %' for a floor (`at_least`); '< 1 %' for 0 from a confidence above 0; else
    'n %'."""
    if n >= 100:
        return '> 99 %'
    if at_least:
        return f'≥ {n} %'
    if n <= 0 < confidence:
        return '< 1 %'
    return f'{n} %'


def confidence_percent(confidence: Optional[float]) -> Optional[str]:
    """A confidence as printed, from the whole percentage round(100 c) (the module
    docstring's rule): '34 %', '> 99 %', '< 1 %', and '0 %' for exactly 0. None where there
    is none."""
    if not _finite(confidence):
        return None
    return _shown_percent(int(round(100.0 * confidence)), confidence)


def _shape_parameter(zone: Any) -> Tuple[str, Any, Any]:
    """`(name, value, half-widths)` of a zone's shape parameter: the ellipsoid's axial ratio,
    the core-shell's core fraction; the half-widths are the zone's interval about the value."""
    if is_ellipsoid(zone):
        return 'axial ratio', getattr(zone, 'axial_ratio', None), getattr(
            zone, 'axial_ratio_range', None)
    return 'core fraction', getattr(zone, 'core_fraction', None), getattr(
        zone, 'core_fraction_range', None)


def zone_interval(zone: Any) -> Optional[Tuple[Optional[float], Optional[float]]]:
    """A zone's range of its shape parameter as the interval `(lower end, upper end)`, an end
    None on a side the zone leaves open within the search extent; None where the zone carries
    no range (out of play, below the size floor). Its stretch of the drop set is
    `_drop_set_interval`'s."""
    _name, value, half_widths = _shape_parameter(zone)
    if half_widths is None or not _finite(value):
        return None
    lo_hw, hi_hw = half_widths
    return (None if lo_hw is None else value - lo_hw, None if hi_hw is None else value + hi_hw)


def _drop_set_interval(zone: Any) -> Optional[Tuple[Optional[float], Optional[float]]]:
    """A zone in play's stretch of the fit's drop set, the shapes the data do not exclude at
    its `zone_drop_confidence`, as `(lower end, upper end)` of its shape parameter (the
    ellipsoid's `axial_ratio_interval`, the core-shell's `core_fraction_interval`), an end
    None on a side open within the search extent; None where the zone carries none. On a
    zone out of play the same field holds its own interval outside that set, so a caller
    passes zones in play alone."""
    return getattr(zone, 'axial_ratio_interval' if is_ellipsoid(zone)
                   else 'core_fraction_interval', None)


def zone_side(zone: Any) -> str:
    """'prolate' or 'oblate' for an ellipsoid zone whose range lies wholly on that side of an
    axial ratio of 1, where the sphere lies outside the set the zones in play are read from
    (`_sphere_excluded`); '' for one whose range reaches 1 or that carries no range, beside a
    sphere inside that set or with no sphere confidence, and on a zone that is no
    ellipsoid."""
    interval = zone_interval(zone) if is_ellipsoid(zone) else None
    if interval is None or not _sphere_excluded(zone):
        return ''
    lo, hi = interval
    if hi is not None and hi < 1.0:
        return OBLATE
    if lo is not None and lo > 1.0:
        return PROLATE
    return ''


def _sphere_excluded(zone: Any) -> bool:
    """The sphere lies outside the set the zones in play are read from: its exclusion
    confidence above the fit's `zone_drop_confidence`, a shape at that confidence lying on the
    set's level."""
    sphere = getattr(zone, 'sphere_exclusion_confidence', None)
    level = getattr(zone, 'zone_drop_confidence', None)
    return _finite(sphere) and _finite(level) and sphere > level


def side_word(zones: Sequence[Any]) -> str:
    """'prolate' or 'oblate' when every ellipsoid zone in play has that side and the sphere
    lies outside the set the zones in play are read from (`_sphere_excluded`); '' otherwise."""
    played = in_play(zones)
    if not played or not is_ellipsoid(played[0]):
        return ''
    sides = {zone_side(z) for z in played}
    if len(sides) != 1 or '' in sides or not _sphere_excluded(played[0]):
        return ''
    return sides.pop()


def sphere_clause(zone: Any) -> str:
    """'sphere excluded at N %' on an ellipsoid that carries the sphere's confidence."""
    shown = confidence_percent(getattr(zone, 'sphere_exclusion_confidence', None))
    return '' if shown is None or not is_ellipsoid(zone) else f'sphere excluded at {shown}'


def exclusion_clause(zone: Any) -> str:
    """'excluded at N %': how strongly the data exclude this zone against the best; '' at a
    confidence of 0 (the best, and a zone the data cannot tell from it) and where no
    confidence exists."""
    shown = confidence_percent(getattr(zone, 'exclusion_confidence', None))
    return '' if shown is None or getattr(zone, 'exclusion_confidence', None) == 0 else (
        f'excluded at {shown}')


def found_under_clause(zone: Any) -> str:
    """'found under equal relative noise' for a zone of a fit with replicates that only the
    fit under equal relative noise found; '' otherwise."""
    if (getattr(zone, 'noise_model', '') == 'replicates'
            and getattr(zone, 'zone_noise_model', '') == 'equal_relative'):
        return 'found under equal relative noise'
    return ''


def _honest_half_width(h: Any) -> bool:
    """A closed side's half-width that is a finite number, zero or more: zero is an end at
    the value, as a zone split at the sphere whose point sits on it has."""
    return _finite(h) and h >= 0


def _interval_words(name: str, value: Any, half_widths: Any, sig: int, unit: str = '') -> str:
    """A quantity's interval in words: '<name> 1.6 to 6.3 <unit>', '<name> below 0.83',
    '<name> above 1.6', 'any <name>' where both sides are open; a side of zero ends at the
    value ('<name> 0.81 to 1.00', '<name> below 1'). The value alone where it has no
    interval, where both sides are zero (an interval of no width), or where a closed side is
    no honest half-width (negative, not finite). Each end prints at the place the narrower
    positive half-width supports, as a value whose ± is printed elsewhere
    (`format_value_display`), so an interval narrower than `sig` figures never reads as one
    number twice; at `sig` figures where no side is positive."""
    tail = f' {unit}' if unit else ''
    if not _finite(value):
        return f'{name} n/a'
    closed = [] if half_widths is None else [h for h in half_widths if h is not None]
    positive = [h for h in closed if _finite(h) and h > 0]
    if (half_widths is None or not all(_honest_half_width(h) for h in closed)
            or (len(closed) == 2 and not positive)):
        return f'{name} {format_fixed_sig(value, sig)}{tail}'
    lo_hw, hi_hw = half_widths
    step = min(positive) if positive else None

    def end(x: float) -> str:
        return format_value_display(x, step, sig)
    lo = None if lo_hw is None else end(value - lo_hw)
    hi = None if hi_hw is None else end(value + hi_hw)
    if lo is None and hi is None:
        return f'any {name}'
    if lo is None:
        return f'{name} below {hi}{tail}'
    if hi is None:
        return f'{name} above {lo}{tail}'
    return f'{name} {lo} to {hi}{tail}'


def _long_dimension_name(zone: Any) -> str:
    """The long dimension's name on an ellipsoid zone: a prolate's length, an oblate's
    diameter, the long dimension where the zone has no side."""
    return {PROLATE: 'length', OBLATE: 'diameter'}.get(zone_side(zone), 'long dimension')


def zone_phrase(zone: Any, sig: int) -> str:
    """A zone's shape interval and the size it fixes, without a side word: 'axial ratio 1.6 to
    6.3 · length 128 to 182 nm' on an ellipsoid, 'core fraction above 0.3 · outer radius 35 to
    40 nm' on a core-shell; the size left out where it has no finite value, or where the zone
    has an interval and the size no range; a zone with no interval names its values."""
    if not getattr(zone, 'converged', False):
        return ''
    name, value, half_widths = _shape_parameter(zone)
    shape = _interval_words(name, value, half_widths, sig)
    if is_ellipsoid(zone):
        size_name, size, size_range = (_long_dimension_name(zone),
                                       getattr(zone, 'long_dimension_nm', None),
                                       getattr(zone, 'long_dimension_range', None))
    else:
        size_name, size, size_range = ('outer radius', getattr(zone, 'r_outer_nm', None),
                                       getattr(zone, 'r_outer_range', None))
    # A zone with an interval states its size by its range, never by its point alone.
    if not _finite(size) or (half_widths is not None and size_range is None):
        return shape
    return f'{shape} · {_interval_words(size_name, size, size_range, sig, "nm")}'


def zone_row_text(zone: Any, sig: int) -> str:
    """A zone in play as one result row says it: its side, its phrase, and how strongly the
    data exclude it, or 'best fit' for the zone the fit marks best (`is_best`; on a result
    that carries no such mark, the zone whose exclusion confidence is 0); 'found under equal
    relative noise' where only that fit found it."""
    if not getattr(zone, 'converged', False):
        return ''
    marked = _marked_best(zone)
    best = (getattr(zone, 'exclusion_confidence', None) == 0 if marked is None else marked)
    parts = [zone_side(zone), zone_phrase(zone, sig),
             'best fit' if best else exclusion_clause(zone), found_under_clause(zone)]
    return ' · '.join(p for p in parts if p)


def zone_label(zone: Any, sig: int, *, size: bool = True) -> str:
    """A zone's short name among the listed ones: its side, its phrase, its Rg and how
    strongly the data exclude it ('prolate · axial ratio 2.7 to 3.3 · length 235 to 251 nm ·
    Rg 60.2 nm' for the best of a determined fit); without the size its phrase names
    (`size` False), for a figure's legend, which has no room for it."""
    if not getattr(zone, 'converged', False):
        return ''
    phrase = (zone_phrase(zone, sig) if size
              else _interval_words(*_shape_parameter(zone), sig))
    parts = [zone_side(zone), phrase,
             f'Rg {format_fixed_sig(getattr(zone, "rg_nm", float("nan")), sig)} nm',
             exclusion_clause(zone), found_under_clause(zone)]
    return ' · '.join(p for p in parts if p)


def _radii(zone: Any, sig: int) -> str:
    """The core-shell's three radii, each with its range where it has one."""
    def radius(attr: str, rng: str) -> str:
        return format_se_or_range_display(getattr(zone, attr), None, getattr(zone, rng, None),
                                          sig)
    return ' · '.join((f'core {radius("r_core_nm", "r_core_range")} nm',
                       f'shell {radius("shell_thickness_nm", "shell_thickness_range")} nm',
                       f'outer {radius("r_outer_nm", "r_outer_range")} nm'))


#: The relative gap within which two zones' stretch ends meet (`_whole_axis`), an allowance
#: for rounding: the ellipsoid's two zones split at the sphere each end at its axial ratio
#: of 1.
_ENDS_MEET_REL = 1e-9


def _whole_axis(played: Sequence[Any]) -> bool:
    """The zones in play cover the whole search extent: their stretches of the drop set
    (`_drop_set_interval`, the 95 % set at the default `zone_drop_confidence`, which the side
    word's test reads too), in ascending order, run from an open lower end to an open upper
    end, each closed end meeting the next zone's, as one zone open on both sides does and as
    the ellipsoid's two zones split at the sphere do over a profile that stays in play
    everywhere. Never their one-standard-error ranges."""
    found = [_drop_set_interval(z) for z in played]
    intervals = [iv for iv in found if iv is not None]
    if not intervals or len(intervals) != len(found):
        return False
    intervals.sort(key=lambda iv: -math.inf if iv[0] is None else iv[0])
    if intervals[0][0] is not None or intervals[-1][1] is not None:
        return False
    for (_lo_a, hi_a), (lo_b, _hi_b) in zip(intervals, intervals[1:], strict=False):
        if hi_a is None or lo_b is None or not math.isclose(hi_a, lo_b, rel_tol=_ENDS_MEET_REL):
            return False
    return True


def _search_extent(zone: Any, sig: int) -> str:
    """' from <low> to <high>', the ends of the shape profile's axis; '' without a profile."""
    axis = tuple(getattr(zone, 'profile_axis_values', ()) or ())
    if len(axis) < 2 or not (_finite(axis[0]) and _finite(axis[-1])):
        return ''
    return f' from {format_fixed_sig(axis[0], sig)} to {format_fixed_sig(axis[-1], sig)}'


def shape_statement(zones: Sequence[Any], sig: int) -> str:
    """The fit's shape from its zones (the list the fit returns): '' with no fit.

    Determined: the ellipsoid's side word where it is due, its axial ratio with its range,
    and the sphere's exclusion ('prolate · axial ratio 2.9 (+0.4 / −0.3) · sphere excluded at
    99 %'); the core-shell's three radii, each with its range. With no zone in play carrying
    a range (below the size floor), 'not determined by these data', though its stretch of the
    drop set may run over the whole axis. The zones in play over the whole search extent
    (`_whole_axis`): 'any axial ratio from 0.05 to 20 fits', 'any core fraction fits'.
    Otherwise the ellipsoid's side word, or 'prolate or oblate', and the core-shell's 'core
    fraction not determined by these data'. The ellipsoid's sphere clause closes each.
    `sig` is the no-uncertainty precision."""
    best = best_solution(zones)
    if best is None or not getattr(best, 'converged', False):
        return ''
    ellipsoid = is_ellipsoid(best)
    played = in_play(zones) or [best]
    if shape_determined(best):
        if ellipsoid:
            rng = best.axial_ratio_range
            ratio = (format_range_display(best.axial_ratio, rng[0], rng[1], sig) if rng
                     else format_fixed_sig(best.axial_ratio, sig))
            parts = [side_word(played), f'axial ratio {ratio}', sphere_clause(best)]
        else:
            parts = [_radii(best, sig)]
    elif all(zone_interval(z) is None for z in played):
        parts = ['not determined by these data', sphere_clause(best)]
    elif _whole_axis(played):
        lead = (f'any axial ratio{_search_extent(best, sig)} fits' if ellipsoid
                else 'any core fraction fits')
        parts = [lead, sphere_clause(best)]
    elif ellipsoid:
        parts = [side_word(played) or EITHER_SIDE, sphere_clause(best)]
    else:
        parts = ['core fraction not determined by these data']
    return ' · '.join(p for p in parts if p)


def out_of_play_line(zones: Sequence[Any]) -> str:
    """The one line the zones out of play fold into: '1 other zone, excluded at N %
    (in the export)', its confidence as `confidence_percent` prints it, as its export cell
    does; 'N other zones, each excluded at ≥ X % (in the export)', X the lowest of their
    exclusion confidences rounded down, or '> 99 %' where X is 100; '' when every zone is in
    play."""
    out = [z for z in zones if getattr(z, 'excluded', False)]
    if not out:
        return ''
    confidences = [c for c in (getattr(z, 'exclusion_confidence', None) for z in out)
                   if _finite(c)]
    n = len(out)
    what = '1 other zone' if n == 1 else f'{n} other zones'
    if not confidences:
        return f'{what} (in the export)'
    lowest = min(confidences)
    floor = int(math.floor(100.0 * lowest))
    excluded = (f'excluded at {confidence_percent(lowest)}' if n == 1
                else f'each excluded at {_shown_percent(floor, lowest, at_least=True)}')
    return f'{what}, {excluded} (in the export)'
