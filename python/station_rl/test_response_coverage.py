from pathlib import Path

import pytest

from station_rl.response_coverage import audit_response_coverage

REPO = Path(__file__).resolve().parents[2]


def test_real_event_coverage_uses_actual_frames_and_long_horizons():
    result = audit_response_coverage(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(2.0, 6.0, 12.0),
        offsets=(0.0, 2.0, 10.0), seeds=[0], families=["time10_single19"],
        person_cap=10)
    assert result["records"]
    assert len(result["records"]) == 9
    assert {row["sign_id"] for row in result["records"]} == {"sign_19"}
    assert {row["seed"] for row in result["records"]} == {0}
    assert {row["requested_offset"] for row in result["records"]} == {0.0, 2.0, 10.0}
    for row in result["records"]:
        assert row["actual_horizon"] == pytest.approx(row["requested_horizon"])
        assert row["event_elapsed"] == pytest.approx(row["requested_offset"])
        assert row["unknown_direct"] == row["sampled_people"] - row["direct_known"]
        assert 0 <= row["direct"] <= row["direct_known"]
        assert 0 <= row["no_contact"] <= row["sampled_people"]
    by_horizon = {row["requested_horizon"]: row for row in result["by_horizon"]}
    assert by_horizon[12.0]["direct"] >= by_horizon[2.0]["direct"]
    assert by_horizon[12.0]["direct"] > 0
    assert by_horizon[2.0]["known_coverage"] <= 1.0
    assert result["audited_files"]
    assert all(len(row["sha256"]) == 64 for row in result["audited_files"])


def test_multi_event_audit_preserves_older_response_source():
    result = audit_response_coverage(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(2.0,),
        offsets=(0.0, 1.0, 2.0), seeds=[0], families=["multi_seq"],
        person_cap=0)
    assert any(row["event_index"] == 2 and row["response_event_index_counts"].get("1", 0) > 0
               for row in result["records"])
    assert all(0 <= row["no_contact"] <= row["sampled_people"] for row in result["records"])
