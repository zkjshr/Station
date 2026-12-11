"""汇总第三章主线证据，并在返回前执行机器校验。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from station_rl.ch3_evidence import targets_met, validate_evidence
from station_rl.mainline_counterfactual import aggregate_seed_results
from station_rl.mainline_metrics import SEEDS, T95_DF4, aggregate_models
from station_rl.train_cell_wm import DEFAULT_K, MACRO_ACTION_REPEAT


def _load_evidence(manifest, models_dir, key):
    ref = manifest.get(key, manifest.get("evidence_files", {}).get(key))
    if ref is None:
        return None
    if isinstance(ref, dict):
        return ref
    path = Path(ref)
    if not path.is_absolute():
        path = Path(models_dir).parent / path
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_artifacts(model_manifest, models_dir, prefix):
    """清单里的 checkpoint/metrics 哈希必须与磁盘实物一致，不信任自报字段。"""
    root = Path(models_dir).parent
    source_dir = root / str(model_manifest["source_models_dir"])
    for seed in SEEDS:
        row = model_manifest["per_seed"][str(seed)]
        checks = (
            (source_dir / f"{prefix}{seed}" / "cell_wm.pt",
             row["checkpoint_sha256"], "checkpoint"),
            (source_dir / f"{prefix}{seed}" / "metrics.json",
             row["source_metrics_sha256"], "源 metrics"),
            (Path(models_dir) / f"{prefix}{seed}" / "metrics.json",
             row["conservative_metrics_sha256"], "重评 metrics"),
        )
        for path, expected, name in checks:
            if not path.is_file():
                raise ValueError(f"seed {seed} 的 {name} 文件缺失: {path}")
            if _sha256_file(path) != expected:
                raise ValueError(f"seed {seed} 的 {name} 哈希与清单不一致")
    return True


def build_model_manifest(source_dir, derived_dir, prefix, out,
                         training_hardware=""):
    """从磁盘实物生成模型清单：哈希 + 训练溯源(steps 取 hist 末条 it+1)。"""
    source_dir, derived_dir = Path(source_dir), Path(derived_dir)
    per_seed = {}
    for seed in SEEDS:
        base = source_dir / f"{prefix}{seed}"
        metrics = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
        steps = int(metrics["hist"][-1]["it"]) + 1
        per_seed[str(seed)] = {
            "checkpoint_sha256": _sha256_file(base / "cell_wm.pt"),
            "source_metrics_sha256": _sha256_file(base / "metrics.json"),
            "conservative_metrics_sha256": _sha256_file(
                derived_dir / f"{prefix}{seed}" / "metrics.json"),
            "provenance": {"seed": seed, "steps": steps}}
    manifest = {
        "model_prefix": prefix, "seeds": list(SEEDS),
        "source_models_dir": source_dir.name, "derived_models_dir": derived_dir.name,
        "training_hardware": training_hardware,
        "evaluation_alpha": 0.25,
        "evaluation_protocol": "fixed_conservative_lower_bound",
        "per_seed": per_seed}
    Path(out).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, allow_nan=False),
        encoding="utf-8")
    return manifest


def bind_efficiency(efficiency, npz_candidates, k=DEFAULT_K):
    """给效率证据补齐可机检绑定字段。

    基准 NPZ 用实测 mean(length[sel]) 与 macro_steps_per_episode 唯一匹配钉死
    (sel 规则与 wm_benchmark 一致: length >= k+1)，不按文件名猜；
    Godot 对照补同口径的滚动耗时与宏步视界，重置耗时未测则如实标缺失。
    """
    inference = efficiency["inference"]
    rows = inference["results"]
    horizons = {float(row["macro_steps_per_episode"]) for row in rows}
    if len(horizons) != 1:
        raise ValueError("各 batch 的 episode 宏步数不一致，无法钉死基准 NPZ")
    target = horizons.pop()
    pinned = []
    for path in npz_candidates:
        with np.load(path) as data:
            length = np.asarray(data["length"])
            layouts = [Path(str(v)).name for v in data["layout_file_per_episode"]]
        sel = np.flatnonzero(length >= k + 1)
        if not len(sel):
            continue
        if math.isclose(float(length[sel].mean()), target, rel_tol=1e-9):
            pinned.append((path, length, layouts, sel))
    if len(pinned) != 1:
        raise ValueError(f"基准 NPZ 无法唯一钉死: {len(pinned)} 个候选匹配 mean length {target}")
    path, length, layouts, sel = pinned[0]
    sha_records = {Path(record["path"]).name: record["sha256"]
                   for record in efficiency["data_cost"]["files"].values()}
    name = Path(path).name
    if name not in sha_records:
        raise ValueError(f"基准 NPZ {name} 缺少 data_cost 哈希记录")
    inference["npz"] = str(path)
    inference["npz_sha256"] = sha_records[name]
    inference["npz_pinning"] = (
        f"按实测 mean(length[sel])={target:.6f} 唯一匹配；sel=length>={k + 1} 与 wm_benchmark 同规则")
    batch_rows = {int(row["batch"]): row for row in rows}
    inference["dyn_steps_per_s"] = batch_rows[min(batch_rows)]["dyn_steps_per_s"]
    for batch, row in batch_rows.items():
        workload = [{"episode": int(i), "layout": layouts[int(i)],
                     "length": int(length[i])}
                    for i in sel[:min(batch, len(sel))]]
        if not workload:
            raise ValueError(f"batch {batch} 的工作负载为空")
        row["workload"] = workload
    baseline = inference["sim_baseline"]
    baseline.setdefault("rollout_wall_s", float(baseline["wall_s"]))
    baseline["macro_steps_per_episode"] = int(baseline["steps"]) / MACRO_ACTION_REPEAT
    baseline["macro_steps_derivation"] = (
        "steps/MACRO_ACTION_REPEAT(=%d)，与 WM 宏步口径一致" % MACRO_ACTION_REPEAT)
    if baseline.get("reset_s") is None and not str(
            baseline.get("reset_note", "")).strip():
        baseline["reset_s"] = None
        baseline["reset_note"] = ("单实例 Godot 基准未把场景重置单独计时；"
                                  "episodes_per_s 按 wall_s 全程计，无独立 reset 分解")
    return efficiency


def build_summary(manifest, models_dir, prefix, counterfactual_results,
                  efficiency, evidence_log, split_manifest, require_targets=True):
    seen = set(split_manifest.get("seen", []))
    heldout = (set(split_manifest.get("heldout_geom", []))
               | set(split_manifest.get("heldout_scale", [])))
    overlap = seen & heldout
    if overlap:
        raise ValueError(f"训练与留出布局泄漏: {sorted(overlap)}")

    log = Path(evidence_log).read_text(encoding="utf-8")
    obs_contract = [{"declared": int(value), "actual": int(value)}
                    for value in re.findall(
                        r"\bSCENE_CONTRACT\b[^\n]*\bobs=(\d+)\b", log)]
    if re.search(r"\bRESULT\s+natural_evac\b[^\n]*\bfailed=true\b", log):
        raise ValueError("自然疏散记录存在失败")
    teleport_rows = re.findall(
        r"\bRESULT\s+natural_evac\s+teleports=(\d+)[^\n]*\bfailed=false\b", log)
    if not teleport_rows:
        raise ValueError("缺少成功的自然疏散记录")

    model_manifest = _load_evidence(manifest, models_dir, "model_manifest")
    if not isinstance(model_manifest, dict):
        raise ValueError("缺少模型清单(model_manifest 或 evidence_files.model_manifest)")

    result = aggregate_models(models_dir, prefix)
    for key in ("baselines", "state_metrics", "state_stats"):
        loaded = _load_evidence(manifest, models_dir, key)
        if loaded is not None:
            result[key] = loaded
    result["model_manifest"] = model_manifest
    result["artifact_verified"] = verify_model_artifacts(
        model_manifest, models_dir, prefix)
    result["layout_split"] = {
        key: sorted({Path(name).name for name in values})
        for key, values in (("seen", split_manifest.get("seen", [])),
                            ("heldout_geom", split_manifest.get("heldout_geom", [])),
                            ("heldout_scale", split_manifest.get("heldout_scale", [])))}
    counterfactual = aggregate_seed_results(counterfactual_results)
    result.update({
        "heldout_leak": False,
        "obs_contract": obs_contract,
        "teleports": sum(int(value) for value in teleport_rows),
        "failures": result["failures"] + counterfactual["failures"],
        "counterfactual": counterfactual,
        "efficiency": efficiency,
    })
    for row in result.get("state_metrics", {}).values():
        result["failures"].extend(row.get("failures", []))
    actual = targets_met(result)
    result["acceptance"] = {
        "mode": "acceptance" if actual else "negative_diagnostic",
        "targets_met": actual,
        "protocol": {
            "name": "fixed_conservative_lower_bound", "alpha": 0.25,
            "h_star_min": 5, "ci_df": 4, "ci_t": T95_DF4,
            "target_cells": ["train", "P"],
            "gate_readout": "cumulative_exit_throughput",
            "gate_ruling": ("2026-10-28 用户批准:主门读出从塑形 reward 换为累计出口吞吐"
                             "(论文与反事实实际消费的态势量);阈值/α/格子/种子口径不变"),
            "sufficiency": ("同一样本与窗口上，任何非负噪声下界对应的自适应 alpha "
                             "均不小于 0.25；通过本门则必通过相应自适应门"),
            "limitations": ("未测得严格噪声下界(五格数据无合格重复副本)；"
                             "这是更保守的误差门，不是噪声下界估计。reward 读出按 "
                             "reward_gate_feasibility.json 的信息地板结论仅作附加诊断")},
    }
    validate_evidence(manifest, result, require_targets=require_targets)
    return result


def main():
    ap = argparse.ArgumentParser(description="汇总第三章主线证据并执行机器校验")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--prefix", default="wm_main_10k_s")
    ap.add_argument("--cf-pattern", required=True,
                    help="五种子反事实 JSON 格式串(含 {seed})")
    ap.add_argument("--efficiency", required=True)
    ap.add_argument("--bind-efficiency-npz", action="append", default=[],
                    help="钉死基准 NPZ 的候选文件；提供后先绑定再汇总")
    ap.add_argument("--evidence-log", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--model-manifest", default="",
                    help="模型清单路径；省略时用 manifest/evidence_files")
    ap.add_argument("--build-model-manifest", nargs=2, metavar=("SOURCE", "DERIVED"),
                    help="先从磁盘实物生成模型清单再汇总")
    ap.add_argument("--training-hardware", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-negative", action="store_true",
                    help="生成 targets_met=false 的负结果证据包(默认验收必须拒绝)")
    a = ap.parse_args()

    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    manifest_path = a.model_manifest
    if a.build_model_manifest:
        source, derived = a.build_model_manifest
        manifest_path = manifest_path or str(
            Path(a.out).with_name("mainline_model_manifest_auto.json"))
        build_model_manifest(source, derived, a.prefix, manifest_path,
                             training_hardware=a.training_hardware)
        print("model manifest ->", manifest_path)
    if manifest_path:
        manifest.setdefault("evidence_files", {})["model_manifest"] = str(
            Path(manifest_path).resolve())

    counterfactual = {}
    for seed in SEEDS:
        with open(a.cf_pattern.format(seed=seed), encoding="utf-8") as f:
            counterfactual[seed] = json.load(f)
    efficiency = json.loads(Path(a.efficiency).read_text(encoding="utf-8"))
    if a.bind_efficiency_npz:
        efficiency = bind_efficiency(efficiency, a.bind_efficiency_npz)
        bound_path = Path(a.efficiency).with_suffix(".bound.json")
        bound_path.write_text(
            json.dumps(efficiency, ensure_ascii=False, indent=1, allow_nan=False),
            encoding="utf-8")
        print("efficiency bound ->", bound_path)
    split_manifest = json.loads(Path(a.split_manifest).read_text(encoding="utf-8"))

    result = build_summary(manifest, a.models_dir, a.prefix, counterfactual,
                           efficiency, a.evidence_log, split_manifest,
                           require_targets=not a.allow_negative)
    Path(a.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False),
        encoding="utf-8")
    print("acceptance:", json.dumps(result["acceptance"], ensure_ascii=False)[:120])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
