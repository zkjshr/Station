import json
import math
from pathlib import Path

import numpy as np

from station_rl.cell_state import EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL


def convert_share_npz_to_absolute(src: str, dst: str, tier: str) -> dict:
    src_path, dst_path = Path(src), Path(dst)
    meta_path = Path(str(src_path).replace(".npz", ".meta.json"))
    meta = json.loads(meta_path.read_text())
    max_ped = float(meta["config"]["max_pedestrians"])
    if max_ped <= 0:
        raise ValueError("max_pedestrians 必须为正数")
    with np.load(src_path, allow_pickle=True) as data:
        if "scale_per_ep" in data.files:
            raise ValueError("源文件已含 scale_per_ep，拒绝重复单位转换")
        arrays = {key: data[key] for key in data.files}
    if "cells_exits" not in arrays:
        raise ValueError("源文件缺少 cells_exits")

    arrays["cells_exits"] = np.asarray(arrays["cells_exits"], np.float32).copy()
    arrays["cells_exits"][..., [EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL]] *= np.float32(max_ped)
    n_episodes = len(arrays["length"])
    arrays["scale_per_ep"] = np.full(
        n_episodes, math.log(max_ped / 1000.0), dtype=np.float32)
    arrays["src_tier"] = np.full(n_episodes, tier, dtype=object)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst_path, **arrays)
    out_meta = dict(meta)
    out_meta["config"] = dict(meta.get("config", {}))
    out_meta["config"].update({
        "max_pedestrians": 1,
        "_source_max_pedestrians": max_ped,
        "_units": "exits channel in ABSOLUTE people; rewards per-capita",
        "_scale_per_ep": "log(source_max_pedestrians/1000)",
        "_source_npz": str(src_path),
    })
    Path(str(dst_path).replace(".npz", ".meta.json")).write_text(
        json.dumps(out_meta, ensure_ascii=False, indent=1))
    return {"episodes": n_episodes, "source_max_pedestrians": max_ped,
            "scale_log": math.log(max_ped / 1000.0)}
