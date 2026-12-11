"""纯 stdlib 的布局 JSON 读取与观测维度元数据(无 torch / 世界模型依赖)。"""
from __future__ import annotations

import json


def load_layout(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def layout_meta(layout: dict) -> dict:
    """Layout counts + obs geometry (must match scripts/rl/macro_observer.gd).

    dynamic_len = global dynamic block length; static_len = per-sign static
    structure row; expected_obs = full macro obs emitted by VecEnv."""
    ns = len(layout.get("spaces", []))
    ne = len(layout.get("exits", []))
    n_signs = len(layout.get("signs", []))
    density_lo = ns + ne + n_signs * ne
    dynamic_len = (ns + ne + n_signs * ne + n_signs + ne + 2
                   + ne + ns * ne + ns + 2)
    static_len = 2 + ne + ns + n_signs + 1
    return {"n_spaces": ns, "n_exits": ne, "n_signs": n_signs,
            "density_lo": density_lo, "dynamic_len": dynamic_len,
            "static_len": static_len,
            "expected_obs": dynamic_len + n_signs * static_len}
