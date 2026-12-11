import copy
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from station_rl.scale_npz import convert_share_npz_to_absolute
from station_rl.train_cell_wm import load_cells_data

DEFAULT_TIERS = ("p500", "p1000", "p2000", "p3000", "p4000")
DEFAULT_BIRTH_SEEDS = ("0", "5", "17", "42", "888")
STATIC_KEYS = ("cells_static_grid", "cells_static_connect",
               "cells_static_exit_mask", "cells_static_sign_mask")


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _static_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build_augmented_zs4(root: Path, tiers=DEFAULT_TIERS,
                        birth_seeds=DEFAULT_BIRTH_SEEDS, loader_k: int = 10):
    root = Path(root)
    tiers = tuple(tiers)
    birth_seeds = tuple(birth_seeds)
    for tier in tiers:
        if tier not in DEFAULT_TIERS:
            raise ValueError(f"非法或禁用档位 {tier}；p5000及P格禁止进入训练")
    output_dir = root / "runs" / "collection_v2" / "merged_zs4_aug"
    output = output_dir / "data_train.npz"
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有训练集: {output}")
    base_meta = json.loads(
        (root / "runs" / "collection_v2" / "merged_zs4.meta.json").read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    records, parts, static_hashes = [], {}, {}
    fields = None
    scalar_obs_size = None
    with tempfile.TemporaryDirectory(prefix="convert_", dir=output_dir) as tmp_name:
        tmp = Path(tmp_name)
        for tier in tiers:
            ped = int(tier[1:])
            for seed in birth_seeds:
                source = (root / "runs" / "collection_multiseed" /
                          f"{tier}_s{seed}" / "train" / "data_train.npz")
                if not source.is_file():
                    raise FileNotFoundError(source)
                link = tmp / f"{tier}_s{seed}.npz"
                link.symlink_to(source.resolve())
                source_meta = source.with_suffix(".meta.json")
                if source_meta.is_file():
                    link.with_suffix(".meta.json").symlink_to(
                        source_meta.resolve())
                else:
                    meta = copy.deepcopy(base_meta)
                    meta["config"] = dict(base_meta.get("config", {}))
                    meta["config"]["max_pedestrians"] = ped
                    meta["config"]["seed"] = int(seed)
                    link.with_suffix(".meta.json").write_text(
                        json.dumps(meta, ensure_ascii=False, indent=1))
                converted = tmp / f"{tier}_s{seed}_abs.npz"
                convert_share_npz_to_absolute(str(link), str(converted), tier)
                with np.load(converted, allow_pickle=True) as data:
                    arrays = {key: data[key] for key in data.files}
                if fields is None:
                    fields = set(arrays)
                elif set(arrays) != fields:
                    raise ValueError(f"字段集不一致: {source}")
                if not np.all(arrays["cell_per_episode"] == "train"):
                    raise ValueError(f"混入非train格: {source}")
                if not np.all(arrays["src_tier"] == tier):
                    raise ValueError(f"src_tier错位: {source}")
                expected_scale = math.log(ped / 1000.0)
                if not np.allclose(arrays["scale_per_ep"], expected_scale,
                                   atol=1e-6):
                    raise ValueError(f"scale错位: {source}")
                if scalar_obs_size is None:
                    scalar_obs_size = np.asarray(arrays["obs_size"])
                elif not np.array_equal(arrays["obs_size"], scalar_obs_size):
                    raise ValueError(f"obs_size不一致: {source}")
                for key in STATIC_KEYS:
                    if key not in static_hashes:
                        static_hashes[key] = _static_sha256(arrays[key])
                    elif not np.array_equal(
                            arrays[key], parts[key][0]):
                        raise ValueError(f"静态布局数组不一致: {source} {key}")
                episodes = len(arrays["length"])
                records.append({
                    "path": str(source.relative_to(root)),
                    "tier": tier, "birth_seed": seed, "episodes": episodes,
                })
                for key, value in arrays.items():
                    parts.setdefault(key, []).append(value)
        if not records:
            raise ValueError("没有可合并的合法episode")
        merged = {}
        for key, values in parts.items():
            if key in STATIC_KEYS or key == "obs_size":
                merged[key] = values[0]
            else:
                merged[key] = np.concatenate(values, axis=0)
        episodes = sum(record["episodes"] for record in records)
        if len(merged["length"]) != episodes:
            raise ValueError("合并后episode数不一致")
        expected_tiers = Counter(record["tier"] for record in records
                                 for _ in range(record["episodes"]))
        tier_counts = dict(Counter(str(x) for x in merged["src_tier"]))
        if tier_counts != dict(expected_tiers):
            raise ValueError("合并后tier计数不一致")
        cell_counts = dict(Counter(str(x) for x in merged["cell_per_episode"]))
        if set(cell_counts) != {"train"}:
            raise ValueError("合并后混入非train格")
        scale_counts = {str(float(x)): int(n) for x, n in Counter(
            np.round(merged["scale_per_ep"], 6).tolist()).items()}
        output_meta = copy.deepcopy(base_meta)
        output_meta["config"] = dict(base_meta.get("config", {}))
        output_meta["config"].update({
            "max_pedestrians": 1,
            "_merged_tiers": list(tiers),
            "_augmentation_birth_seeds": list(birth_seeds),
            "_units": "exits channel in ABSOLUTE people; rewards per-capita",
            "_scale_per_ep": "log(source_max_pedestrians/1000)",
        })
        output_meta["cell"] = "train"
        tmp_npz = output_dir / "data_train.tmp.npz"
        tmp_meta = output_dir / "data_train.tmp.meta.json"
        if tmp_npz.exists() or tmp_meta.exists():
            raise FileExistsError("存在未清理的临时构建文件")
        try:
            np.savez(tmp_npz, **merged)
            tmp_meta.write_text(json.dumps(output_meta, ensure_ascii=False,
                                          indent=1))
            loaded = load_cells_data(str(tmp_npz), k=loader_k)
            if len(loaded["sel"]) != episodes or loaded["cell"] != "train":
                raise ValueError("真实加载器episode/cell验证失败")
            if not np.allclose(loaded["scale_per_ep"],
                               merged["scale_per_ep"][loaded["sel"]]):
                raise ValueError("真实加载器scale验证失败")
            os.replace(tmp_npz, output)
            os.replace(tmp_meta, output.with_suffix(".meta.json"))
        finally:
            tmp_npz.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
    manifest = {
        "episodes": episodes,
        "source_files": records,
        "tier_counts": tier_counts,
        "scale_counts": scale_counts,
        "cell_counts": cell_counts,
        "excluded": {"p5000_train": True, "P_grids": True},
        "static_hashes": static_hashes,
        "loader": {"episodes": len(loaded["sel"]),
                   "cell": loaded["cell"], "k": loader_k},
        "output": str(output.relative_to(root)),
        "sha256": _file_sha256(output),
    }
    (output_dir / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1))
    return manifest
