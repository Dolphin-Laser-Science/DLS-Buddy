"""The remedy table: what to do about each note, shown when the user clicks its marker or line.

One row per registry code (``core/note_registry.py``): one imperative of at most
``core.notes.REMEDY_MAX`` characters, or ``None`` where there is nothing the user can do. The
clause states the fact; this table holds the advice, which never travels into an export.
Plain data, no Qt, so the registry gate reads it headless.
"""
from __future__ import annotations

from typing import Dict, Optional

# The one remedy of the four notes that relay the decay-completeness check (the run's note and
# its Mode Map and per-mode roll-ups): how to use the baseline region, nothing about causes.
_DECAY_REMEDY = 'Place the baseline region on a flat portion of the tail.'
# The one remedy of the two notes that mark a picked value whose source has moved.
_PICK_REMEDY = 'Run the fit the line names, if any, or pick the value again.'
# The one remedy of the two notes that name the samples whose Mw was formed with no
# concentration entered (a scaling or reference-law exponent, a branching factor).
_CONCENTRATION_REMEDY = "Enter the named samples' concentrations on the Data tab."
# The one remedy of the two notes on a slope or branching factor fitted over Mw values that
# do not all carry the same scale gates, or carry them at different wavelengths; the
# arbitrary-scale lines beside them name the samples and each one's gate.
_MIXED_SCALE_REMEDY = 'Calibrate the samples the arbitrary-scale lines name, or enter their dn/dc.'
# The one remedy of the two notes on a non-positive SLS line intercept: the global fit's and
# one Zimm/Berry route's.
_INTERCEPT_REMEDY = 'Check the solvent blank subtraction.'
# The one remedy of the two notes that say the runs differ in a field and which value was
# used: the derived SLS series' and the pooled DLS lines'.
_RUNS_DIFFER_REMEDY = 'Correct the run parameters if the value used is not the one intended.'

REMEDIES: Dict[str, Optional[str]] = {
    # -- the scale gates
    'uncalibrated': "Calibrate against a standard and enter the standard's refractive index.",
    'no_dn_dc': 'Enter a sourced dn/dc for this polymer, solvent and wavelength.',
    'blank_unmeasured': 'Measure the solvent blank at the same angles and load it with the run.',
    'no_standard_index': "Enter the calibration standard's refractive index.",
    'no_concentration': 'Enter the concentration on the Data tab.',
    # -- qualifiers
    'apparent': None,
    'se_regression': None,
    'se_basis_fit': None,
    'se_basis_repeats': None,
    'se_basis_repeats_range': None,
    'se_points': None,
    'se_basis_combined': None,
    'se_ols': None,
    'profile_range': None,
    'noise_equal_relative': None,
    'noise_replicates': None,
    'noise_replicates_unused': None,
    'noise_replicates_only': None,
    'noise_equal_relative_only': None,
    'cumulant_average': None,
    'distribution_weighted': None,
    'se_excludes_inversion': None,
    'mode_resolved': None,
    'mode_family': None,
    'berry_past_zimm_limit': None,
    'rg_below_resolution': None,
    'degenerate': None,
    'model_dependent': None,
    'degenerate_pick': None,
    'includes_model_dependent': None,
    'includes_degenerate_pick': None,
    'branching_model_dependent': None,
    'model_weighted_view': None,
    'vh_family': None,
    'weighting.biganzoli-full': None,
    'weighting.biganzoli-classical': None,
    'weighting.instrument': None,
    'weighting.iso-a18': None,
    'weighting.uniform': None,
    'weighting.g1-squared': None,
    # -- DLS: the size and its viscosity
    'no_viscosity': 'Set the viscosity on the run to get Rh.',
    'no_temperature': 'Set the temperature on the run to get Rh.',
    'rh_above_ceiling': 'Measure to longer delay times before reading this as a particle size.',
    'rh_below_floor': 'Skip the leading channels and refit.',
    'decay_incomplete': _DECAY_REMEDY,
    'dead_channels': 'Use a shorter delay range or a longer run.',
    'window_too_few_channels': 'Widen the delay window or skip fewer leading channels.',
    # -- DLS: the cumulant fits
    'pdi_above_limit': 'Use a distribution method (NNLS or CONTIN) for a sample this polydisperse.',
    'pdi_negative': 'Fit with the Nonlinear cumulant, which holds µ₂ at or above zero.',
    'gamma_nonpositive': 'Check the correlogram and the delay window.',
    'retained_range_too_short': 'Lower the order or the amplitude cutoff, or check the sample and '
                                'delay window.',
    'too_few_live_channels': 'Widen the delay window past the dead channels, or use a longer run.',
    'fit_not_converged': 'Check the correlogram, the delay window and the baseline region.',
    'solution_below_floor': 'Skip the leading channels and refit.',
    'solution_nonphysical': 'Inspect the data, or try another model or method.',
    'baseline_bound_unformable': 'Check the correlogram and the delay window.',
    'first_pass_failed': 'Check the correlogram and the delay window, or use the linear method.',
    'coefficients_not_finite': 'Check the correlogram and the delay window.',
    'weight_inputs_refused': 'Supply one finite positive SD per delay channel, or choose another '
                             'weighting.',
    'weight_fallback_uniform': 'Use the linear method for a weighted fit of these inputs.',
    'moment_on_bound': None,
    'parameter_on_bound': None,
    'baseline_on_bound': 'Check the baseline region and measure a longer delay range.',
    'sample_time_from_axis': None,
    # -- DLS: the distribution fits and the CONTIN alpha selection
    'weight_fallback_g1': None,
    'alpha_at_floor': 'Extend the α sweep below its floor.',
    'alpha_at_ceiling': 'Extend the α sweep above its ceiling.',
    'alpha_no_corner': 'Widen the α sweep, or select α by GCV or the F-test.',
    'alpha_one_point': 'Widen the α sweep to more than one point.',
    'ftest_reference': 'Lower the α sweep floor until the reference penalty is negligible.',
    'ftest_band': 'Widen the α sweep so it brackets the F-test transition.',
    'alpha_selector': None,
    'alpha_sweep': None,
    'ftest_level': None,
    'grid_malformed': None,
    'grid_end': 'Widen the Rh grid past this peak and refit.',
    'low_amplitude': None,
    'summary_withheld': 'Check the correlogram and the baseline region.',
    'baseline_above_data': "Move the baseline region onto the correlogram's tail.",
    # -- DLS: the pooled lines and their inputs
    'inputs_flagged': "Read each flagged input's own fit for its reason.",
    'mixed_sample_identity': 'Pool runs of one sample only.',
    'unusable_rate_dropped': 'Check those correlograms.',
    'pooled_runs_differ': _RUNS_DIFFER_REMEDY,
    'too_few_points': 'Add runs with a usable decay rate.',
    'd0_not_finite': None,
    'd0_nonpositive': 'Add lower concentrations closer to c = 0.',
    'd_nonpositive': "Check the fitted angle range and each angle's decay rate.",
    'd_not_finite': "Check each angle's decay rate and q.",
    'free_line_not_fitted': None,
    'kd_not_finite': None,
    'inputs_flagged_decay': "Read each flagged point's own fit for its reason.",
    'run_left_out': "Check that run's correlogram and the Correlogram-tab region.",
    'region': None,
    'baseline_unread': 'Widen the baseline span to hold more lag channels inside the window.',
    'average_beside_sources': 'Untick the average or its sources to fit independent points and '
                              'get a regression SE.',
    'average_replaces_sources': None,
    'not_diffusive': None,
    # -- DLS: the mode map, mode families and the amplitude report
    'q_unusable': 'Check the solvent refractive index and the wavelength.',
    'fit_refused_inputs': "Check this run's fit settings and correlogram.",
    'no_modes': None,
    'empty_manual_interval': 'Move the empty interval onto a peak or remove it.',
    'manual_bounds': 'Use the double-exponential route for genuinely overlapping modes.',
    'mixed_extraction_methods': "Pick a mode family from one method's map.",
    'no_pm': None,
    'low_amplitude_points': None,
    'undecayed_points': _DECAY_REMEDY,
    'grid_end_points': 'Widen the Rh grid and rerun the Mode Map.',
    'q4_not_fitted': 'Measure at least three distinct angles.',
    'picks_unmatched': 'Re-pick, or re-run with the original source.',
    'family_not_recorded': None,
    'removed_run_modes_dropped': None,
    'multiple_points_at_angle': 'Keep one pick per angle in each family.',
    'angles_in_one_family': None,
    'mixed_runs_at_angle': None,
    'too_few_shared_angles': 'Pick fast and slow modes from the same runs at two or more angles.',
    'ratio_withheld': None,
    'fast_amplitude_not_flat': None,
    # -- DLS: replicate averaging
    'temperature_span': None,
    'averaged_from': None,
    'peak_count_varies': 'Inspect the distribution overlay before reading per-peak averages.',
    'low_amplitude_left_out': None,
    'replicates_below_floor': None,
    'grid_resolution_in_pm': None,
    'replicates_flagged': "Read each flagged run's own fit for its reason.",
    'mixed_weightings': None,
    # -- DDLS and the shape models
    'dr_nonpositive': 'Check the VV/VH pairing and the signal-to-noise.',
    'dr_not_finite': "Check each VH run's decay rate and q.",
    'dr_reads_failed_d_t': "Read D_t's own line for its reason.",
    'vh_rate_missing': "Refit the VH correlograms or check the VH channel's signal.",
    'dr_inputs_flagged_decay': "Read each flagged replicate's own fit for its reason.",
    'ql_above_limit': None,
    'no_shape_solution': 'Try the other shape models.',
    'aspect_ratio_out_of_range': None,
    'mc_census': None,
    'averages_share_runs': None,
    # -- depolarization ratio
    'rho_v_out_of_range': 'Check for stray depolarized light (leakage, reflections) or an '
                          'over-subtracted dark count.',
    # -- weighted size distributions
    'bins_outside_model': None,
    'model_range_edge': "Read this population's size off the Intensity view.",
    'mie_low_contrast': 'Use the RDG sphere model at this contrast.',
    # -- SLS: the line fits
    'ill_conditioned': 'Add concentrations or angles, or widen their spread.',
    'subnormal_divisor': None,
    'mw_not_finite': None,
    'a2_not_finite': None,
    'two_a2_mw_not_finite': None,
    'kc_dr_nonpositive': 'Check the solvent blank subtraction at this angle.',
    'intercept_nonpositive': _INTERCEPT_REMEDY,
    'route_intercept_nonpositive': _INTERCEPT_REMEDY,
    'no_rg': None,
    'qrg_above_limit': 'Use a Berry extrapolation or a form-factor fit.',
    'qrg_above_guinier_limit': 'Use a Berry extrapolation or a form-factor fit.',
    'berry_cross_term_dropped': None,
    'grid_level_single_angle': None,
    'grid_level_single_concentration': None,
    'series_without_concentration': 'Enter a concentration on the Data tab for each series left '
                                    'out.',
    'nonpositive_points_dropped': 'Check the solvent blank.',
    'runs_averaged': None,
    'averaged_point_sem': None,
    'derived_cps_unit': 'Enter the calibrant intensity and every SLS file in cps.',
    'runs_differ': _RUNS_DIFFER_REMEDY,
    # -- SLS: the Sedlák partition and the per-mode analyses
    'modes_not_separated': None,
    'closure_deficit': None,
    'closure_excess': None,
    'mode_amplitude_missing': None,
    'points_low_amplitude_used': None,
    'points_undecayed_used': _DECAY_REMEDY,
    'partition_angle_spoiled': _DECAY_REMEDY,
    'points_grid_end_used': 'Widen the Rh grid, rerun the Mode Map and record the mode set '
                            'again.',
    'partition_angle_grid_end': 'Widen the Rh grid, rerun the Mode Map and record the mode '
                                'set again.',
    'points_without_concentration': 'Set the concentration and re-record the mode set.',
    'repeat_series_not_partitioned': 'Mask or remove the repeat to partition it instead.',
    'repeat_series_unused': None,
    # -- SLS: the form-factor fits
    'ff_not_converged': 'Inspect the data or try another form-factor model.',
    'jacobian_ill_conditioned': 'Add angles or widen their spread.',
    'sub_molecular_size': 'Check the angular range and the excess intensities.',
    'past_first_minimum': 'Drop the highest angles, or use a Mie fit for a high-contrast sphere.',
    'deep_minimum': 'Drop the highest angles.',
    'no_ff_solution': 'Try the sphere, Mie or Gaussian-coil model.',
    'rg_undefined': None,
    # -- cross-sample
    'rho_sample_mismatch': 'Pair an Rg and an Rh of the same sample.',
    'linear_reference_law': None,
    'too_few_samples': ('Include two or more samples or Mw fractions at different Mw with the '
                        'plotted quantity.'),
    'mw_left_out': 'Pick or enter another Mw for the named samples.',
    'exponent_no_concentration': _CONCENTRATION_REMEDY,
    'contraction_no_concentration': _CONCENTRATION_REMEDY,
    'contraction_above_one': 'Check the linear reference series and the branched Mw.',
    'exponent_mixed_scale': _MIXED_SCALE_REMEDY,
    'contraction_mixed_scale': _MIXED_SCALE_REMEDY,
    'pick_out_of_date': _PICK_REMEDY,
    'pick_unlisted': _PICK_REMEDY,
    # -- count-rate trace diagnostics
    'null_not_white': None,
    # -- parser load-time notices
    'parser.rows_skipped': 'Re-export the file if it was not edited by hand.',
    'parser.block_truncated': 'Re-export the file if it was not edited by hand.',
    'parser.empty_columns': 'Re-copy the correlation data if those records were meant to load.',
    'parser.negative_intensity': 'Verify the intensities before analysis.',
    'parser.duration_withheld': None,
    'parser.sample_times_unread': None,
    'parser.section_item_invalid': None,
    'parser.sections_unsummed': None,
    'parser.hs_delay_unknown': None,
    'parser.delay_not_multiple': None,
    'parser.repeated_lags_dropped': None,
    'parser.no_metadata': "Enter every run's parameters before analysis.",
    'parser.dead_channels': None,
    # -- a sentence from a session file older than the codes
    'legacy': None,
}
