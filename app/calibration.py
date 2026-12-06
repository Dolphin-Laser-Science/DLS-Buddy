"""
app/calibration.py
==================

The session-level SLS calibration, `CalibrationState`: the one calibrant point, its
standard and geometry, and the calibration constant k_c computed from them at the
wavelength the SLS data carry, with the solvent-library lookup behind the standard's
library-tagged refractive index. The controller imports it and holds a committed and a
working copy for the session, like a measurement's parameters, and one pair per sample
that overrides the session's. Qt-free (invariant 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional

from core.notes import Note, render
from physics import solvents as solvents_lib
from analysis import sls as sls_engine
from physics import constants as phys


# ===========================================================================
# Calibration state (committed / working, like a measurement's parameters)
# ===========================================================================

def _library_standard_form(wavelength_nm, temperature_C) -> Optional[solvents_lib.FormValue]:
    """The library's proposal for the standard's refractive index at (wavelength,
    temperature), `physics.solvents.toluene_standard_index`: the value rounded to five
    decimals, its band, and outside toluene's validity box the extrapolation note. None
    where the form gives no number, or a field that is not a number yet (no wavelength
    in scope)."""
    try:
        form = solvents_lib.toluene_standard_index(float(wavelength_nm),
                                                   float(temperature_C))
    except (TypeError, ValueError):
        return None
    return form if form.value is not None else None


def _library_standard_index(wavelength_nm, temperature_C) -> Optional[float]:
    """The proposal's value alone (`_library_standard_form`), or None."""
    form = _library_standard_form(wavelength_nm, temperature_C)
    return None if form is None else form.value


# The shipped standard temperature: 25 C, the temperature both of the toluene Rayleigh
# ratio's measured anchors are stated at (`physics.constants.rayleigh_ratio_toluene`). The
# user edits it to the standard's own; a standard at 25 C beside a sample at 40 C is
# ordinary, so it is the calibration's field, never the sample's.
_DEFAULT_STANDARD_TEMPERATURE_C: float = 25.0

# The provenance tags of the standard's refractive index, and the value each stores: a
# library-tagged index stores no number (None), since it is the library's at the
# wavelength and temperature it is used at; a typed one stores the number as typed.
_INDEX_SOURCES = ('library', 'user')


@dataclass
class CalibrationState:
    """The session-level SLS calibration.

    The user supplies one calibrant point (intensity, angle, standard liquid +
    geometry); the controller computes k_c from it at the wavelength of the SLS data the
    calibration serves (`compute_k_c`): one calibrant reading belongs to the laser it was
    read on, R_std is the standard's Rayleigh ratio at that laser's wavelength, so the
    calibration stores no wavelength and no k_c of its own. A None k_c means
    uncalibrated -- the analysis still runs, flagged. Mirrors the unified model in sls.py.

    The standard's refractive index is either the solvent library's or the user's, which
    the `standard_refractive_index_source` sidecar records -- 'library' (shown with the
    provenance dot) or 'user' (typed, never overwritten). A library-tagged index stores
    no number: it is the library's toluene value evaluated where it is used, at the SLS
    data's wavelength and the standard's temperature (`standard_index`), extrapolated
    outside toluene's validity box with the note `standard_index_note` gives, the way a
    library viscosity is evaluated at each run's own temperature. A typed index is
    stored and used as typed. Where the library gives no number (a condition far past
    toluene's box), a library-tagged index is blank: the (n_solvent/n_standard)^2 step is
    left unapplied and the run's `calibrated` down, its note `no_standard_index` once a
    k_c is applied (`analysis.sls.compute_excess_rayleigh_ratio`). The standard's index
    is the calibration's own, apart from a measurement's solvent index, which the solvent
    itself decides (`core.sample.library_supplies`).
    Provenance is a stored tag, never an inference from the value: inferring "still
    the library's" from value equality re-proposed away a value the user had typed
    because it happened to equal the library's. Clearing the field returns it to the
    library (the only way back).
    Every note a calibration owes the user -- the toluene Rayleigh ratio extrapolated
    in temperature or in wavelength, a blank, off-library or extrapolated standard
    index -- is composed by `Controller.preview_calibration_note` from the `*_note`
    methods here, beside the controller's own check of the wavelengths the calibration
    serves.
    """
    calibrant_intensity: Optional[float] = None
    calibrant_angle_deg: float = 90.0
    standard_name: str = 'toluene'
    standard_geometry: str = 'VU'
    standard_temperature_C: float = _DEFAULT_STANDARD_TEMPERATURE_C
    standard_refractive_index: Optional[float] = None    # None while library-tagged
    standard_refractive_index_source: str = 'library'    # 'library' | 'user'
    dark_count_rate: float = 0.0
    depolarization_ratio_v: Optional[float] = None

    def library_standard_index(self, wavelength_nm) -> Optional[float]:
        """The library's toluene n at `wavelength_nm` and this standard's temperature,
        extrapolated outside the validity box, or None where the form gives no number or
        no wavelength is given."""
        return _library_standard_index(wavelength_nm, self.standard_temperature_C)

    def standard_index(self, wavelength_nm) -> Optional[float]:
        """The standard's refractive index the (n_solvent/n_standard)^2 correction uses
        at `wavelength_nm`, the SLS data's: a typed index as typed, a library-tagged one
        the library's there (`library_standard_index`), None where it gives no number."""
        if self.standard_refractive_index_source == 'library':
            return self.library_standard_index(wavelength_nm)
        return self.standard_refractive_index

    def compute_k_c(self, wavelength_nm) -> Optional[float]:
        """k_c from the calibrant point at `wavelength_nm`, the SLS data's, or None
        without a calibrant intensity. Raises ValueError (or TypeError for a wavelength
        that is not a number) where the standard's Rayleigh ratio or the constant cannot
        be computed: no wavelength, an unspecified geometry, a calibrant angle or a
        reading the constant refuses."""
        if self.calibrant_intensity is None:
            return None
        r_std = phys.rayleigh_ratio_toluene(
            wavelength_nm, self.standard_temperature_C,
            geometry=self.standard_geometry,
            depolarization_ratio_v=self.depolarization_ratio_v)
        return sls_engine.compute_calibration_constant(
            self.calibrant_intensity, self.calibrant_angle_deg, r_std,
            dark_count_rate=self.dark_count_rate)

    def temperature_extrapolation_note(self) -> Optional[str]:
        """The toluene Rayleigh-ratio extrapolation note for this standard temperature,
        or None if it is inside the S&K 10-50 C table. Keys purely off the standard
        temperature (the standard is toluene throughout, and compute_k_c always calls
        rayleigh_ratio_toluene), so it surfaces even before a calibrant intensity is
        entered. The GUI renders it next to k_c."""
        return phys.toluene_temperature_extrapolation_reason(self.standard_temperature_C)

    def wavelength_extrapolation_note(self, wavelength_nm) -> Optional[str]:
        """The wavelength counterpart of `temperature_extrapolation_note`, at
        `wavelength_nm`, the SLS data's: the toluene Rayleigh ratio is extrapolated
        outside the span of its two measured anchors (532-632.8 nm, widened by the 2 nm
        tolerance). None inside it, and None for a wavelength that is not a positive
        number or no wavelength at all (there is no k_c to extrapolate)."""
        try:
            return phys.toluene_wavelength_extrapolation_reason(float(wavelength_nm))
        except (TypeError, ValueError):
            return None

    def standard_index_note(self, wavelength_nm) -> Optional[str]:
        """The disclosure the standard's refractive index owes at `wavelength_nm`, the
        SLS data's, or None.

        Three cases, all invariant-3 shaped (the library PROPOSES, the user commits, and
        the program says what it will do with what was committed):
          * BLANK -- a library-tagged index where the library gives no number: the
            mandatory (n_solvent/n_standard)^2 step cannot run; the note says so before
            the run, beside k_c, because the k_c line alone would show a healthy
            constant. It names the cause the fit will (`analysis.sls.scale_notes`), in
            the registry's words: `no_standard_index` when this calibration yields a
            k_c, `uncalibrated` when it yields none, since the index corrects a k_c.
          * OFF-LIBRARY -- the committed value sits outside the library's own
            uncertainty band for toluene at this wavelength / temperature (the band at
            the box's nearest edge outside it); a user's measured value is theirs to
            keep, and this only names the difference and what it does to Mw and absolute
            A2 against the library's value: the correction scales the excess Rayleigh
            ratio by f = (lib / n)^2 (`physics.constants.refractive_index_correction`,
            which carries the exponent), so Mw by f and absolute A2 by 1 / f.
          * EXTRAPOLATED -- the index is the library's and the condition lies outside
            toluene's validity box, so it is the form extrapolated; the note names the
            box in the library's words, as the Data tab marks an extrapolated library
            value. It keys on the stored 'library' tag, so a user's own typed index is
            never called extrapolated.
        None with no wavelength in scope (nothing is evaluated yet), and when the value
        agrees with the library's inside the box.
        """
        lam, t_c = wavelength_nm, self.standard_temperature_C
        if lam is None:
            return None
        form = _library_standard_form(lam, t_c)
        lib = None if form is None else form.value
        n_std = self.standard_index(lam)
        if n_std is None:
            # Blank only where the library gives no number (a typed index is never
            # blank), so the note has no library value to offer beside it.
            # Whether the run will receive a k_c is the controller's rule
            # (`Controller.committed_k_c`): `compute_k_c` at the data's wavelength, a
            # raise reading as none.
            try:
                k_c = self.compute_k_c(lam)
            except (TypeError, ValueError):
                k_c = None
            if k_c is None:
                lead = ("Standard refractive index is blank, and there is no k_c for it to "
                        "correct, so")
                cause = Note('uncalibrated')
            else:
                lead = ("Standard refractive index is blank: the (n_solvent/n_standard)^2 "
                        "correction cannot be applied, so")
                cause = Note('no_standard_index')
            return (
                f"{lead} the results will be flagged "
                f"({render(cause, surface='export')}) — Mw and absolute A2 "
                f"unreliable; Rg and the calibration-free 2 A2 Mw unaffected. Enter the "
                f"standard's index at {lam:g} nm / {t_c:g} C.")
        if form is None or form.sigma is None:
            return None
        try:
            n_std = float(n_std)
        except (TypeError, ValueError):
            return None
        sigma = float(form.sigma)
        if not (math.isfinite(n_std) and math.isfinite(sigma) and n_std > 0):
            return None
        if abs(n_std - lib) > sigma:
            # Outside the box the band is the one at its nearest edge, said in the Data
            # tab's words for an extrapolated library value (`gui.data_module`). Both
            # sizes come from the correction's one home, each as its own ratio rather
            # than one the reciprocal of the other, so neither divides by a square that
            # underflowed at an extreme typed index.
            extrapolated = ' (extrapolated)' if form.extrapolation else ''
            edge = " at the range's nearest edge" if form.extrapolation else ''
            mw_factor = phys.refractive_index_correction(lib, n_std)
            a2_factor = phys.refractive_index_correction(n_std, lib)
            return (
                f"Standard refractive index {n_std:g} differs from the solvent library's "
                f"toluene value {lib:.4f}{extrapolated} at {lam:g} nm / {t_c:g} C (library "
                f"band +/- {sigma:.1e}{edge}); through the (n_solvent/n_standard)^2 "
                f"correction, Mw moves by {100.0 * (mw_factor - 1.0):+.1f} % and absolute "
                f"A2 by {100.0 * (a2_factor - 1.0):+.1f} % against the library's value.")
        if self.standard_refractive_index_source == 'library' and form.extrapolation:
            return (
                f"Standard refractive index {n_std:g} is the solvent library's toluene "
                f"value at {lam:g} nm / {t_c:g} C, {form.extrapolation}.")
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'CalibrationState':
        """The calibration a session stored, read exactly: a stored record is never filled,
        migrated or reinterpreted on load, so a field it lacks is refused rather than given
        a default. Raises ValueError, which refuses the
        session whole, for a key it lacks or one it does not know (a file another build
        wrote), and for a standard index whose stored value is not its tag's: a
        library-tagged index stores none, a typed one stores the value typed."""
        if not isinstance(d, dict):
            raise ValueError(f"A stored calibration must be a record, got {d!r}.")
        known = [f.name for f in fields(cls)]
        missing = [k for k in known if k not in d]
        unknown = sorted(set(d) - set(known))
        if missing or unknown:
            raise ValueError(
                f"A stored calibration does not hold this build's fields (missing "
                f"{missing or 'none'}, unknown {unknown or 'none'}).")
        source = d['standard_refractive_index_source']
        index = d['standard_refractive_index']
        if source not in _INDEX_SOURCES or ((source == 'library') != (index is None)):
            raise ValueError(
                f"A stored calibration's standard refractive index {index!r} does not "
                f"match its source {source!r}: a library-tagged index stores no value, a "
                f"typed one stores the value typed.")
        return cls(**{k: d[k] for k in known})
