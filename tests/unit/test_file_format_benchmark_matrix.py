import numpy as np

from pyacoustics.benchmarks.file_formats import (
    FILE_FORMAT_EVIDENCE_KINDS,
    at_file_format_smoke_thresholds,
    classify_file_format_evidence,
    run_at_file_format_benchmark_matrix,
    summarize_file_format_evidence,
)


def test_classify_file_format_evidence_distinguishes_coverage_types():
    assert classify_file_format_evidence({"kind": "at_fortran_source_inventory_parse"}) == "inventory"
    assert classify_file_format_evidence({"kind": "at_ssp2d_read"}) == "real_file_parse"
    assert classify_file_format_evidence({"kind": "at_mod_roundtrip", "case": "mod-roundtrip-real-tests-Munk"}) == "at_interoperability"
    assert classify_file_format_evidence({"kind": "at_arr_roundtrip", "case": "arr-roundtrip-2d"}) == "synthetic_roundtrip"


def test_summarize_file_format_evidence_has_stable_categories():
    counts = summarize_file_format_evidence(
        (
            {"kind": "at_fortran_source_inventory_parse"},
            {"kind": "at_ssp2d_read"},
            {"kind": "at_mod_roundtrip", "case": "mod-roundtrip-real-tests-Munk"},
            {"kind": "at_arr_roundtrip", "case": "arr-roundtrip-2d"},
        )
    )

    assert tuple(counts) == FILE_FORMAT_EVIDENCE_KINDS
    assert counts == {
        "at_interoperability": 1,
        "real_file_parse": 1,
        "synthetic_roundtrip": 1,
        "inventory": 1,
    }


def test_run_at_file_format_benchmark_matrix_roundtrips_canonical_samples():
    matrix = run_at_file_format_benchmark_matrix(thresholds=at_file_format_smoke_thresholds())

    assert {row["kind"] for row in matrix.rows} == {
        "at_field_flp_roundtrip",
        "at_mod_roundtrip",
        "at_shd_roundtrip",
        "at_boundary_profile_roundtrip",
        "at_bathymetry_3d_roundtrip",
        "at_bathymetry_3d_province_roundtrip",
        "at_ssp2d_read",
        "at_ssp3d_read",
        "at_env_summary_parse",
        "at_ram_in_summary_parse",
        "at_matlab_script_inventory_parse",
        "at_fortran_source_inventory_parse",
        "at_reflection_table_roundtrip",
        "at_source_beam_pattern_roundtrip",
        "at_ray_roundtrip",
        "at_arr_roundtrip",
        "at_prt_parse",
    }
    assert all(row["passed"] for row in matrix.rows)
    assert all(row["file_format_roundtrip_ok"] for row in matrix.rows)
    assert {row["file_format_evidence_kind"] for row in matrix.rows} == set(FILE_FORMAT_EVIDENCE_KINDS)
    assert sum(matrix.evidence_counts.values()) == len(matrix.rows)

    flp_rows = [row for row in matrix.rows if row["kind"] == "at_field_flp_roundtrip"]
    env_rows = [row for row in matrix.rows if row["kind"] == "at_env_summary_parse"]
    ram_rows = [row for row in matrix.rows if row["kind"] == "at_ram_in_summary_parse"]
    matlab_script_rows = [row for row in matrix.rows if row["kind"] == "at_matlab_script_inventory_parse"]
    fortran_source_rows = [row for row in matrix.rows if row["kind"] == "at_fortran_source_inventory_parse"]
    mod_rows = [row for row in matrix.rows if row["kind"] == "at_mod_roundtrip"]
    shd_rows = [row for row in matrix.rows if row["kind"] == "at_shd_roundtrip"]
    has_calib_mod = any("tests-calib-calibK" in row["case"] for row in mod_rows)
    optional_mod_rows = [
        row
        for row in mod_rows
        if row["case"].startswith("mod-roundtrip-real-")
        and row["case"] not in {"mod-roundtrip-real-tests-Munk-munk_at"}
    ]
    has_calib_shd = any("tests-calib-calibK" in row["case"] for row in shd_rows)
    canonical_shd_cases = {
        "shd-roundtrip-real-tests-Munk-munk_at",
        "shd-roundtrip-real-tests-Munk-munkk_at",
    }
    optional_shd_rows = [
        row
        for row in shd_rows
        if row["case"].startswith("shd-roundtrip-real-") and row["case"] not in canonical_shd_cases
    ]
    boundary_rows = [row for row in matrix.rows if row["kind"] == "at_boundary_profile_roundtrip"]
    bathymetry_3d_rows = [row for row in matrix.rows if row["kind"] == "at_bathymetry_3d_roundtrip"]
    bathymetry_3d_province_rows = [
        row for row in matrix.rows if row["kind"] == "at_bathymetry_3d_province_roundtrip"
    ]
    ssp2d_rows = [row for row in matrix.rows if row["kind"] == "at_ssp2d_read"]
    ssp3d_rows = [row for row in matrix.rows if row["kind"] == "at_ssp3d_read"]
    reflection_rows = [row for row in matrix.rows if row["kind"] == "at_reflection_table_roundtrip"]
    source_beam_pattern_rows = [row for row in matrix.rows if row["kind"] == "at_source_beam_pattern_roundtrip"]
    optional_boundary_rows = [row for row in boundary_rows if row["case"].startswith("boundary-roundtrip-real-")]
    optional_reflection_rows = [row for row in reflection_rows if row["case"].startswith("reflection-roundtrip-real-")]
    optional_source_beam_pattern_rows = [
        row for row in source_beam_pattern_rows if row["case"].startswith("source-beam-pattern-roundtrip-real-")
    ]
    canonical_flp_cases = {
        "field-flp-roundtrip-tests-Munk-munk_at",
        "field-flp-roundtrip-tests-Munk-munkk_at",
        "field-flp-roundtrip-tests-3DAtlantic-lant",
        "field-flp-roundtrip-tests-3DAtlantic-lant_90degrees",
        "field-flp-roundtrip-tests-3DAtlantic-lantgbt",
        "field-flp-roundtrip-tests-3DAtlantic-lant_gbt",
        "field-flp-roundtrip-tests-3DAtlantic-lantvol",
        "field-flp-roundtrip-tests-3DAtlantic-pacific",
        "field-flp-roundtrip-tests-Bellhop3DTests-KoreanSeas-KoreanSea_3D",
    }
    optional_flp_rows = [
        row
        for row in flp_rows
        if row["case"] not in canonical_flp_cases
    ]
    optional_env_rows = [row for row in env_rows if row["case"].startswith("env-summary-real-")]
    optional_bathymetry_3d_rows = [
        row
        for row in bathymetry_3d_rows
        if row["case"].startswith("bathymetry-3d-roundtrip-real-tests-Bellhop3DTests-")
        and "scratch-temp_plot" not in row["case"]
    ]
    expected_optional_count = (
            len(optional_flp_rows)
            + len(optional_bathymetry_3d_rows)
            + len(bathymetry_3d_province_rows)
            + len(optional_mod_rows)
            + len(optional_shd_rows)
            + len(optional_boundary_rows)
            + len(optional_reflection_rows)
        + len(optional_source_beam_pattern_rows)
        + len(optional_env_rows)
    )
    ray_rows = [row for row in matrix.rows if row["kind"] == "at_ray_roundtrip"]
    optional_ray_rows = [row for row in ray_rows if row["case"].startswith("ray-roundtrip-real-")]
    arr_rows = [row for row in matrix.rows if row["kind"] == "at_arr_roundtrip"]
    prt_rows = [row for row in matrix.rows if row["kind"] == "at_prt_parse"]
    canonical_prt_cases = {
        "prt-parse-real-tests-Munk-munk_at",
        "prt-parse-real-tests-Munk-field",
        "prt-parse-real-tests-Munk-munkk_at",
        "prt-parse-real-tests-Bellhop3DTests-scratch-temp_plot",
        "prt-parse-real-tests-pekeris-pekeris_at",
    }
    optional_prt_rows = [
        row
        for row in prt_rows
        if row["case"].startswith("prt-parse-real-") and row["case"] not in canonical_prt_cases
    ]
    expected_optional_count += len(optional_prt_rows)
    expected_optional_count += len(optional_ray_rows)
    assert len(matrix.rows) == (
        38
        + expected_optional_count
        + len(ssp2d_rows)
        + len(ssp3d_rows)
        + len(ram_rows)
        + len(matlab_script_rows)
        + len(fortran_source_rows)
    )
    assert len(env_rows) == 3 + len(optional_env_rows)
    assert len(flp_rows) == 9 + len(optional_flp_rows)
    assert len(flp_rows) >= 108
    assert len(mod_rows) == 3 + len(optional_mod_rows)
    assert len(shd_rows) == 4 + len(optional_shd_rows)
    assert len(boundary_rows) == 2 + len(optional_boundary_rows)
    assert len(bathymetry_3d_rows) == 1 + len(optional_bathymetry_3d_rows)
    assert len(bathymetry_3d_province_rows) == 4
    assert len(ssp2d_rows) >= 6
    assert len(ssp3d_rows) >= 2
    assert len(reflection_rows) == 3 + len(optional_reflection_rows)
    assert len(source_beam_pattern_rows) == 1 + len(optional_source_beam_pattern_rows)
    assert len(ray_rows) == 2 + len(optional_ray_rows)
    assert len(arr_rows) == 2
    assert len(prt_rows) == 8 + len(optional_prt_rows)
    assert {row["env_model_family"] for row in env_rows}.issuperset({"bellhop", "kraken", "bellhop3d"})
    assert any(
        row["case"] == "env-summary-bellhop"
        and row["env_run_type"] == "C"
        and row["env_beam_count"] == 1789
        and row["env_receiver_range_count"] == 501
        for row in env_rows
    )
    assert any(
        row["case"] == "env-summary-kraken"
        and row["env_run_type"] is None
        and row["env_receiver_depth_count"] == 101
        and row["env_box_range_km"] == 1000.0
        for row in env_rows
    )
    assert any(
        row["case"] == "env-summary-bellhop3d"
        and row["env_run_type"] == "CG   3"
        and row["env_receiver_bearing_count"] == 37
        and row["env_beam_bearing_count"] == 144
        for row in env_rows
    )
    if optional_env_rows:
        assert len(optional_env_rows) >= 423
        assert {row["env_model_family"] for row in optional_env_rows}.issuperset({"bellhop", "kraken", "bellhop3d"})
        assert any(row["case"] == "env-summary-real-tests-iso" for row in optional_env_rows)
        assert any(row["case"] == "env-summary-real-tests-calib-calibB" for row in optional_env_rows)
        assert any(row["case"] == "env-summary-real-tests-calib-calibK" for row in optional_env_rows)
        assert any(row["case"] == "env-summary-real-Krakel-elsed" for row in optional_env_rows)
        assert any(row["case"] == "env-summary-real-Matlab-Krakel-MunkK" for row in optional_env_rows)
        assert any(
            row["case"] == "env-summary-real-Matlab-Sparc-iso"
            and row["env_run_type"] == "PN+B"
            for row in optional_env_rows
        )
        assert any(row["case"] == "env-summary-real-tests-Noise-ATOC-aetB" for row in optional_env_rows)
        assert any(row["case"] == "env-summary-real-tests-TabRefCoef-neggradC_brc" for row in optional_env_rows)
        assert any(row["case"] == "env-summary-real-tests-3DAtlantic-lante52withsed" for row in optional_env_rows)
        assert any(row["case"] == "env-summary-real-tests-Bellhop3DTests-Munk-munk3d" for row in optional_env_rows)
        assert any(
            row["case"] == "env-summary-real-tests-Bellhop3DTests-TruncatedWedge-wedge3d"
            for row in optional_env_rows
        )
        assert any(
            row["case"] == "env-summary-real-tests-Bellhop3DTests-Munk-munknx2d"
            and row["env_model_family"] == "bellhop3d"
            and row["env_run_type"] == "NX2D"
            for row in optional_env_rows
        )
        assert any(
            row["case"] == "env-summary-real-tests-Bellhop3DTests-Munk-munkr10"
            and row["env_model_family"] == "kraken"
            and row["env_bottom_option"] is None
            for row in optional_env_rows
        )
    assert all(row["file_format_scalar_match_count"] == 21 for row in flp_rows)
    assert all(row["file_format_array_match_count"] == 11 for row in flp_rows)
    assert {row["field_flp_option"] for row in flp_rows}.issuperset({"RA", "STDFM", "STDRM", "GBTFM"})
    if optional_flp_rows:
        optional_flp_options = {row["field_flp_option"] for row in optional_flp_rows}
        assert {"RA", "RB", "RC", "RP", "RBO", "RPO", "STDFRM", "XB", "HB", "HBO"}.issubset(optional_flp_options)
        assert len(flp_rows) >= 100
        assert any(
            row["case"] == "field-flp-roundtrip-tests-Noise-KupermanIngenito-HS_S"
            and row["field_flp_option"] == "HBO"
            and row["field_flp_receiver_range_count"] == 1000
            for row in optional_flp_rows
        )
        assert any(
            row["case"] == "field-flp-roundtrip-Matlab-Krakel-Ahmad test case-fields"
            and row["field_flp_option"] == "RP"
            and row["field_flp_receiver_range_count"] == 1001
            for row in optional_flp_rows
        )
        assert any(
            row["case"] == "field-flp-roundtrip-Matlab-Sparc-fields"
            and row["field_flp_option"] == "RPO"
            and row["field_flp_receiver_range_count"] == 2000
            for row in optional_flp_rows
        )
    assert any(row["field_flp_is_3d"] for row in flp_rows)
    assert any(row["field_flp_receiver_theta_count"] == 37 for row in flp_rows)
    assert {row["file_format_path"] for row in ram_rows} == {
        "tests/Dickins/ram.in",
        "tests/wedge/ram.in",
    }
    assert all(row["file_format_read_ok"] for row in ram_rows)
    assert all(row["ram_profile_count"] >= 1 for row in ram_rows)
    assert any(
        row["case"] == "ram-in-summary-real-tests-Dickins-ram"
        and row["ram_frequency_hz"] == 230.0
        and row["ram_bathymetry_point_count"] == 5
        and row["ram_profile_count"] == 5
        for row in ram_rows
    )
    assert any(
        row["case"] == "ram-in-summary-real-tests-wedge-ram"
        and row["ram_frequency_hz"] == 25.0
        and row["ram_bathymetry_point_count"] == 2
        and row["ram_profile_count"] == 2
        for row in ram_rows
    )
    assert len(matlab_script_rows) >= 395
    assert all(row["file_format_read_ok"] for row in matlab_script_rows)
    assert any(
        row["case"] == "matlab-script-inventory-real-tests-Munk-runtests"
        and row["matlab_script_at_command_count"] >= 1
        and "bellhop" in row["matlab_script_at_commands"]
        for row in matlab_script_rows
    )
    assert any(
        row["case"] == "matlab-script-inventory-real-tests-MunkTS-runtests"
        and "scooter" in row["matlab_script_at_commands"]
        and "stack" in row["matlab_script_at_commands"]
        for row in matlab_script_rows
    )
    assert any(
        row["case"] == "matlab-script-inventory-real-tests-Gulf-runtests"
        and row["matlab_script_external_command_count"] >= 4
        and "kraken" in row["matlab_script_external_commands"]
        and "field" in row["matlab_script_external_commands"]
        for row in matlab_script_rows
    )
    assert any(
        row["case"] == "matlab-script-inventory-real-Matlab-Bellhop-bellhopM"
        and "bellhop" in row["matlab_script_at_commands"]
        for row in matlab_script_rows
    )
    assert any(
        row["case"] == "matlab-script-inventory-real-Matlab-Kraken-krakenM"
        and "kraken" in row["matlab_script_at_commands"]
        for row in matlab_script_rows
    )
    assert any(
        row["case"] == "matlab-script-inventory-real-Matlab-Plot-plotshd"
        and row["matlab_script_code_line_count"] > 0
        for row in matlab_script_rows
    )
    assert len(fortran_source_rows) >= 85
    assert all(row["file_format_read_ok"] for row in fortran_source_rows)
    assert any(
        row["case"] == "fortran-source-inventory-real-Bellhop-bellhop"
        and row["fortran_source_program_names"] == "BELLHOP"
        and row["fortran_source_subroutine_count"] >= 1
        for row in fortran_source_rows
    )
    assert any(
        row["case"] == "fortran-source-inventory-real-Kraken-kraken"
        and row["fortran_source_program_names"] == "KRAKEN"
        and row["fortran_source_subroutine_count"] >= 1
        for row in fortran_source_rows
    )
    assert any(
        row["case"] == "fortran-source-inventory-real-KrakenField-field3d"
        and row["fortran_source_program_names"] == "FIELD3D"
        and row["fortran_source_function_count"] >= 1
        for row in fortran_source_rows
    )
    assert {row["mod_media_count"] for row in mod_rows} == {1, 2}
    assert {row["mod_frequency_count"] for row in mod_rows} == {1, 2}
    assert {row["mod_bottom_bc"] for row in mod_rows} == {"A"}
    assert any(row["mod_mode_count"] == 102 for row in mod_rows)
    assert any(
        row["case"] == "mod-roundtrip-real-tests-Munk-munk_at"
        and row["mod_shape_mode_count"] == 102
        and row["mod_shape_depth_count"] == 101
        and row["mod_depth_sample_count"] == 101
        and row["mod_wavenumber_count"] == 102
        and row["mod_value_finite_count"] == 10302
        for row in mod_rows
    )
    complex_mod_row = next(row for row in mod_rows if row["case"] == "mod-roundtrip-complex-halfspace-elastic")
    assert complex_mod_row["mod_frequency_count"] == 2
    assert complex_mod_row["mod_mode_set_count"] == 2
    assert complex_mod_row["mod_shape_mode_count"] == 3
    assert complex_mod_row["mod_wavenumber_count"] == 3
    assert complex_mod_row["mod_top_bc"] == "A"
    assert np.isclose(complex_mod_row["mod_top_rho"], 1.0)
    assert np.isclose(complex_mod_row["mod_top_depth"], 0.0)
    assert np.isclose(complex_mod_row["mod_bottom_rho"], 2.2)
    assert np.isclose(complex_mod_row["mod_bottom_depth"], 60.0)
    assert complex_mod_row["mod_media_materials"] == "ACOUSTIC,ELASTIC"
    assert np.isclose(complex_mod_row["mod_media_depth_min"], 0.0)
    assert np.isclose(complex_mod_row["mod_media_depth_max"], 40.0)
    assert np.isclose(complex_mod_row["mod_media_rho_min"], 1.0)
    assert np.isclose(complex_mod_row["mod_media_rho_max"], 2.1)
    assert complex_mod_row["mod_wavenumber_max_abs"] > complex_mod_row["mod_wavenumber_min_abs"]

    multi_medium_mod_row = next(row for row in mod_rows if row["case"] == "mod-roundtrip-multi-medium-acoustic")
    assert multi_medium_mod_row["mod_media_materials"] == "ACOUSTIC,ACOUSTIC"
    assert multi_medium_mod_row["mod_media_point_count_min"] == 1
    assert multi_medium_mod_row["mod_media_point_count_max"] == 2
    assert np.isclose(multi_medium_mod_row["mod_media_depth_min"], 0.0)
    assert np.isclose(multi_medium_mod_row["mod_media_depth_max"], 20.0)
    assert np.isclose(multi_medium_mod_row["mod_media_rho_min"], 1.0)
    assert np.isclose(multi_medium_mod_row["mod_media_rho_max"], 1.5)
    if has_calib_mod:
        assert any(
            row["mod_mode_count"] == 33
            and row["mod_shape_depth_count"] == 101
            and row["mod_wavenumber_count"] == 33
            for row in mod_rows
        )
    assert any(
        row["case"] == "mod-roundtrip-real-tests-Munk-munkk_at"
        and row["mod_mode_count"] == 102
        and row["mod_shape_depth_count"] == 101
        and row["mod_wavenumber_count"] == 102
        for row in mod_rows
    )
    assert any(
        row["case"] == "mod-roundtrip-real-tests-pekeris-pekeris_at"
        and row["mod_mode_count"] == 11
        and row["mod_shape_depth_count"] == 101
        and row["mod_wavenumber_count"] == 11
        for row in mod_rows
    )
    assert {row["shd_plot_type"] for row in shd_rows} == {None, "rectilin", "TL"}
    assert {row["shd_frequency_count"] for row in shd_rows} == {1, 2}
    assert any(row["shd_source_x_count"] == 3 for row in shd_rows)
    assert any(
        row["case"] == "shd-roundtrip-broadband-source-grid"
        and row["shd_source_depth_count"] == 1
        and row["shd_pressure_sample_count"] == 32
        and row["shd_pressure_finite_count"] == 32
        for row in shd_rows
    )
    assert any(
        row["case"] == "shd-roundtrip-tl-compressed-source-xy"
        and row["shd_source_depth_count"] == 1
        and row["shd_pressure_sample_count"] == 36
        and row["shd_pressure_finite_count"] == 36
        for row in shd_rows
    )
    if optional_shd_rows:
        assert len(optional_shd_rows) >= 20
        assert any(
            row["shd_receiver_depth_count"] == 501 and row["shd_receiver_range_count"] == 1001
            for row in optional_shd_rows
        )
        assert any(
            row["shd_pressure_sample_count"] == 501501
            and row["shd_pressure_finite_count"] == 501501
            and row["shd_pressure_max_abs"] > 0.0
            for row in optional_shd_rows
        )
        assert any("Bellhop3DTests-scratch-temp_plot" in row["case"] for row in optional_shd_rows)
    if has_calib_shd:
        assert any(row["shd_receiver_depth_count"] == 101 and row["shd_receiver_range_count"] == 1001 for row in shd_rows)
    assert {row["boundary_profile_suffix"] for row in boundary_rows} == {".ati", ".bty"}
    assert {row["boundary_point_count"] for row in boundary_rows}.issuperset({4})
    if optional_boundary_rows:
        assert any(row["boundary_point_count"] >= 1000 for row in optional_boundary_rows)
        assert any(row["boundary_point_count"] == 6 for row in optional_boundary_rows)
        assert any(
            row["case"] == "boundary-roundtrip-real-tests-ParaBot-ParaBot39"
            and row["boundary_interpolation"] == "C"
            and row["boundary_point_count"] == 39
            for row in optional_boundary_rows
        )
        assert any(
            row["case"] == "boundary-roundtrip-real-tests-Bellhop3DTests-Seamount-Seamount_slice"
            and row["boundary_interpolation"] == "C"
            and row["boundary_point_count"] == 500
            for row in optional_boundary_rows
        )
    assert any(row["boundary_has_geoacoustics"] for row in boundary_rows)
    assert all(row["sample_count"] == 4 for row in bathymetry_3d_rows)
    assert all(row["file_format_scalar_match_count"] == 1 for row in bathymetry_3d_rows)
    assert all(row["file_format_array_match_count"] == 3 for row in bathymetry_3d_rows)
    assert {"R", "RS"}.issubset({row["bathymetry_3d_interpolation"] for row in bathymetry_3d_rows})
    assert any(row["bathymetry_3d_x_count"] == 2 and row["bathymetry_3d_y_count"] == 2 for row in bathymetry_3d_rows)
    if optional_bathymetry_3d_rows:
        assert any(row["bathymetry_3d_x_count"] >= 200 for row in optional_bathymetry_3d_rows)
        assert any(row["bathymetry_3d_x_count"] >= 700 for row in optional_bathymetry_3d_rows)
        assert any(row["bathymetry_3d_y_count"] >= 500 for row in optional_bathymetry_3d_rows)
        assert any(row["bathymetry_3d_interpolation"] == "RS" for row in optional_bathymetry_3d_rows)
        assert any(
            row["case"] == "bathymetry-3d-roundtrip-real-tests-Bellhop3DTests-PenetrableWedge-pwedge2d"
            and row["bathymetry_3d_x_count"] == 21
            and row["bathymetry_3d_y_count"] == 21
            for row in optional_bathymetry_3d_rows
        )
        assert {"R", "RS", "C", "CS"}.issubset(
            {row["bathymetry_3d_interpolation"] for row in bathymetry_3d_rows}
        )
    assert {row["bathymetry_3d_province_property_kind"] for row in bathymetry_3d_province_rows} == {
        "geoacoustic",
        "grain_size",
    }
    assert {row["bathymetry_3d_province_property_column_count"] for row in bathymetry_3d_province_rows} == {1, 5}
    assert all(row["bathymetry_3d_province_count"] == 4 for row in bathymetry_3d_province_rows)
    assert all(row["bathymetry_3d_province_index_sample_count"] == 231 for row in bathymetry_3d_province_rows)
    assert any(
        row["case"] == "bathymetry-3d-province-roundtrip-real-tests-Bellhop3DTests-Provinces-provinces_grain"
        and row["bathymetry_3d_province_property_kind"] == "grain_size"
        for row in bathymetry_3d_province_rows
    )
    assert all(row["file_format_read_ok"] for row in ssp2d_rows)
    assert all(row["ssp2d_sample_count"] == row["ssp2d_finite_count"] for row in ssp2d_rows)
    assert any(
        row["case"] == "ssp2d-read-real-tests-Gulf-GulfB_rd_gb"
        and row["ssp2d_range_count"] == 9
        and row["ssp2d_depth_row_count"] == 10
        and row["ssp2d_sample_count"] == 90
        for row in ssp2d_rows
    )
    assert any(
        row["case"] == "ssp2d-read-real-tests-MunkRot-MunkRot"
        and row["ssp2d_range_count"] == 27
        and row["ssp2d_depth_row_count"] >= 3
        for row in ssp2d_rows
    )
    assert all(row["file_format_read_ok"] for row in ssp3d_rows)
    assert all(row["ssp3d_sample_count"] == row["ssp3d_finite_count"] for row in ssp3d_rows)
    assert any(
        row["case"] == "ssp3d-read-real-tests-Bellhop3DTests-Taiwan-Taiwan"
        and row["ssp3d_x_count"] == 63
        and row["ssp3d_y_count"] == 68
        and row["ssp3d_z_count"] == 33
        and row["ssp3d_sample_count"] == 141372
        and row["ssp3d_c_min_mps"] > 1400.0
        and row["ssp3d_c_max_mps"] < 1600.0
        for row in ssp3d_rows
    )
    assert any(row["case"] == "ssp3d-read-real-tests-Bellhop3DTests-KoreanSeas-KoreanSea" for row in ssp3d_rows)
    assert {row["reflection_table_suffix"] for row in reflection_rows} == {".irc", ".trc", ".brc"}
    assert {row["reflection_angle_count"] for row in reflection_rows}.issuperset({5})
    if optional_reflection_rows:
        assert any(row["reflection_angle_count"] == 5357 for row in optional_reflection_rows)
    canonical_source_beam_row = next(
        row for row in source_beam_pattern_rows if row["case"] == "source-beam-pattern-roundtrip-canonical"
    )
    assert canonical_source_beam_row["source_beam_pattern_sample_count"] == 5
    assert canonical_source_beam_row["source_beam_pattern_angle_min_deg"] == -30.0
    assert canonical_source_beam_row["source_beam_pattern_angle_max_deg"] == 30.0
    assert canonical_source_beam_row["source_beam_pattern_level_min_db"] == -12.0
    assert canonical_source_beam_row["source_beam_pattern_level_max_db"] == 0.0
    if optional_source_beam_pattern_rows:
        assert len(optional_source_beam_pattern_rows) == 4
        assert all(row["source_beam_pattern_sample_count"] == 37 for row in optional_source_beam_pattern_rows)
        assert all(row["source_beam_pattern_angle_min_deg"] == -180.0 for row in optional_source_beam_pattern_rows)
        assert all(row["source_beam_pattern_angle_max_deg"] == 180.0 for row in optional_source_beam_pattern_rows)
        assert any(row["source_beam_pattern_level_min_db"] == -50.0 for row in optional_source_beam_pattern_rows)
        assert any(row["source_beam_pattern_level_max_db"] == 10.0 for row in optional_source_beam_pattern_rows)
    assert {"rz", "xyz"}.issubset({row["ray_coordinate_system"] for row in ray_rows})
    assert {1, 2}.issubset({row["ray_record_count"] for row in ray_rows})
    assert 1 in {row["ray_max_top_bounces"] for row in ray_rows}
    assert {0, 1}.issubset({row["ray_max_bottom_bounces"] for row in ray_rows})
    assert any(
        row["case"] == "ray-roundtrip-2d-rz-bounce-metadata"
        and row["ray_launch_angle_min_deg"] == -3.5
        and row["ray_launch_angle_max_deg"] == 4.0
        and row["ray_range_max_m"] == 250.0
        and row["ray_depth_min_m"] == 10.0
        and row["ray_depth_max_m"] == 50.0
        for row in ray_rows
    )
    assert any(
        row["case"] == "ray-roundtrip-3d-xyz-azimuth"
        and row["ray_launch_azimuth_min_deg"] == 25.0
        and row["ray_launch_azimuth_max_deg"] == 25.0
        and row["ray_y_min_m"] == 0.0
        and row["ray_y_max_m"] == 15.0
        for row in ray_rows
    )
    if optional_ray_rows:
        assert any(
            row["ray_coordinate_system"] == "xyz"
            and row["ray_record_count"] == 147
            and row["ray_point_count"] == 62715
            and row["ray_max_top_bounces"] == 74
            and row["ray_max_bottom_bounces"] == 75
            and row["ray_launch_angle_min_deg"] == -30.0
            and row["ray_launch_angle_max_deg"] == 30.0
            and row["ray_launch_azimuth_min_deg"] == -70.0
            and row["ray_launch_azimuth_max_deg"] == 40.0
            and row["ray_range_max_m"] > 10000.0
            and row["ray_y_min_m"] < -49000.0
            for row in optional_ray_rows
        )
    assert {row["arr_is_3d"] for row in arr_rows} == {False, True}
    assert {row["arr_arrival_count"] for row in arr_rows} == {3}
    assert {row["arr_max_top_bounces"] for row in arr_rows} == {1}
    assert {row["arr_max_bottom_bounces"] for row in arr_rows} == {2}
    assert any(row["arr_source_x_count"] == 2 for row in arr_rows)
    assert any(row["arr_receiver_bearing_count"] == 2 for row in arr_rows)
    assert {
        "BELLHOP/BELLHOP3D",
        "Running FIELD3D",
        "KRAKENC-canonical prt parse",
    }.issubset({row["prt_program"] for row in prt_rows})
    assert "Running FIELD" in {row["prt_program"] for row in prt_rows}
    assert "KRAKEN- MunkK Reference" in {row["prt_program"] for row in prt_rows}
    assert all(row["prt_error_count"] == 0 for row in prt_rows)
    assert all(row["prt_issue_count"] == 0 for row in prt_rows)
    assert any(row["prt_completed_without_errors"] for row in prt_rows)
    assert any(row["prt_completed_successfully"] for row in prt_rows)
    assert any(row["prt_title"] == row["prt_program"] for row in prt_rows)
    assert any(row["prt_case_title"] and "Munk" in row["prt_case_title"] for row in prt_rows)
    assert any(row["prt_parameter_count"] and row["prt_parameter_count"] >= 4 for row in prt_rows)
    assert any(row["prt_max_arrivals"] == 10 for row in prt_rows)
    assert any(row["prt_beam_shift_description"] == "No beam shift in effect" for row in prt_rows)
    assert any(
        row["prt_nmedia"] == 1
        and row["prt_bottom_depth_m"] == 5000.0
        and row["prt_frequency_hz"] == 50.0
        and row["prt_run_type_description"] == "Coherent TL calculation"
        and row["prt_beam_description"] == "Geometric hat beams in Cartesian coordinates"
        and row["prt_source_description"] == "Point source (cylindrical coordinates)"
        and row["prt_receiver_grid_description"] == "Rectilinear receiver grid: Receivers at Rr( : ) x Rz( : )"
        for row in prt_rows
    )
    assert any(row["prt_mode_count"] == 60 for row in prt_rows)
    assert any(row["prt_mode_count"] == 102 for row in prt_rows)
    assert any(
        row["prt_c_low_mps"] == 1450.0
        and row["prt_c_high_mps"] == 1650.0
        and row["prt_rmax_km"] == 0.0
        and row["prt_attenuation_units"] == "dB/wavelength"
        and row["prt_mode_phase_speed_min_mps"] == 1500.631428
        and row["prt_mode_group_speed_max_mps"] == 1499.41
        for row in prt_rows
    )
    assert any(
        row["prt_field_option"] == "STDFM"
        and row["prt_field_alpha_count"] == 720
        and row["prt_field_step_count"] == 1100
        and row["prt_node_count"] == 397
        and row["prt_element_count"] == 727
        for row in prt_rows
    )
    assert any(
        row["prt_source_x_count"] == 2
        and row["prt_source_x_min_km"] == 0.0
        and row["prt_source_x_max_km"] == 1.0
        and row["prt_source_y_count"] == 1
        and row["prt_source_y_min_km"] == 0.5
        and row["prt_source_y_max_km"] == 0.5
        and row["prt_receiver_theta_min_deg"] == 0.0
        and row["prt_receiver_theta_max_deg"] == 360.0
        for row in prt_rows
    )
    assert any(row["prt_mesh_multiplier_cpu_count"] == 1 for row in prt_rows)
    assert any(row["prt_max_root_finder_restarts"] == 1 for row in prt_rows)
    if optional_prt_rows:
        assert len(optional_prt_rows) >= 20
        assert any(row["prt_mode_count"] == 33 for row in optional_prt_rows)
        assert any(
            row["case"] == "prt-parse-real-tests-arctic-arctic_at"
            and row["prt_frequency_hz"] == 200.0
            and row["prt_beam_count"] == 2000
            for row in optional_prt_rows
        )
        assert any(
            row["case"] == "prt-parse-real-tests-thorp-thorp_at"
            and row["prt_frequency_hz"] == 5000.0
            and row["prt_receiver_depth_count"] == 501
            for row in optional_prt_rows
        )
        assert any(
            row["prt_receiver_range_count"] == 1001
            and row["prt_receiver_range_min_km"] == 0.0
            and row["prt_receiver_range_max_km"] in {5.0, 100.0}
            for row in optional_prt_rows
        )
        assert any(
            row["prt_profile_range_count"] == 1
            and row["prt_profile_range_min_km"] == 0.0
            and row["prt_profile_range_max_km"] == 0.0
            and row["prt_receiver_range_offset_count"] in {100, 101}
            and row["prt_receiver_range_offset_min_m"] == 0.0
            and row["prt_receiver_range_offset_max_m"] == 0.0
            and row["prt_source_beam_description"] == "Omnidirectional source"
            and row["prt_mode_addition_description"] == "Coherent mode addition"
            and row["prt_calculation_description"] == "Range-independent calculation"
            for row in optional_prt_rows
        )
        assert any(
            row["prt_calculation_description"] == "3D calculation"
            and row["prt_source_coordinate_x_m"] == 0.0
            and row["prt_source_coordinate_y_m"] in {0.0, -19100.0}
            and row["prt_source_coordinate_z_m"] in {8.0, 1000.0}
            for row in optional_prt_rows
        )
        assert any(row["prt_beam_count"] == 21 and row["prt_beam_bearing_count"] == 7 for row in optional_prt_rows)
        assert any(
            row["prt_bathymetry_x_count"] == 21
            and row["prt_bathymetry_y_count"] == 21
            and row["prt_box_depth_m"] == 20500.0
            for row in optional_prt_rows
        )
    assert any(row["prt_beam_count"] == 1000 for row in prt_rows)
    assert any(row["prt_beam_count"] == 20 and row["prt_beam_bearing_count"] == 24 for row in prt_rows)
    assert any(row["prt_beam_halfwidth1"] == 0.0 and row["prt_eps_multiplier"] == 1.0 for row in prt_rows)
    assert any(row["prt_receiver_range_count"] == 200 for row in prt_rows)


def test_run_at_file_format_benchmark_matrix_resolves_relative_sample_root():
    default_matrix = run_at_file_format_benchmark_matrix(thresholds=at_file_format_smoke_thresholds())
    relative_matrix = run_at_file_format_benchmark_matrix(sample_root=".", thresholds=at_file_format_smoke_thresholds())

    assert len(relative_matrix.rows) == len(default_matrix.rows)
    assert {row["case"] for row in relative_matrix.rows} == {row["case"] for row in default_matrix.rows}
