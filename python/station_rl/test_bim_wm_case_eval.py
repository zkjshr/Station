from __future__ import annotations
from pathlib import Path
import pytest

from station_rl.bim_wm_case_eval import DEFAULT_CANDIDATES, whatif_rank

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "python/runs/bim_wm_smoke/wm_smoke/cell_wm.pt"
HUB_NPZ = ROOT / "python/runs/bim_case_hub/data/baseline/data_train.npz"


def test_default_whatif_candidates_are_distinct():
    assert len(DEFAULT_CANDIDATES) >= 10
    ids = [cid for cid, _ in DEFAULT_CANDIDATES]
    actions = [tuple(a) for _, a in DEFAULT_CANDIDATES]
    assert len(ids) == len(set(ids))
    assert len(actions) == len(set(actions))


@pytest.mark.skipif(not CKPT.exists() or not HUB_NPZ.exists(),
                    reason="G7 BIM smoke artifacts are absent")
def test_whatif_rank_writes_ten_unique_ranks():
    out = whatif_rank(str(CKPT), str(HUB_NPZ), DEFAULT_CANDIDATES,
                      k=5, rows=2, t0=0, seed=0, reward_scale=5.153889179229736)
    assert out["candidate_count"] == 10
    assert len({r["wm_rank_by_value"] for r in out["candidates"]}) == 10
    assert all(len(r["actions"]) == 6 for r in out["candidates"])
