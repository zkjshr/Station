import hashlib
import json
from pathlib import Path

import numpy as np

from station_rl.intent_response_data import seed_split

SPLIT_NAMES = ("train", "val", "test")
METADATA_ARRAYS = ("feature_names", "family_names", "arm_names", "source_files",
                   "reason_names", "direction_names")


def _recode(values, names, merged_names):
    mapping = {name: index for index, name in enumerate(merged_names)}
    return np.asarray([mapping[names[int(value)]] for value in values], dtype=np.int32)


def validate_event_split(data):
    if "split" not in data:
        return
    for field in ("source", "group"):
        if field not in data:
            continue
        if len(data[field]) != len(data["split"]):
            raise ValueError("split length does not match event identifiers")
        order = np.argsort(data[field], kind="stable")
        values = np.asarray(data[field])[order]
        split = np.asarray(data["split"])[order]
        boundaries = np.flatnonzero(values[1:] != values[:-1]) + 1
        if any(len(np.unique(part)) > 1 for part in np.split(split, boundaries)):
            raise ValueError(f"{field} crosses split")


def _seed_roles(seed_roles):
    roles = {name: sorted({int(value) for value in seed_roles.get(name, [])})
             for name in SPLIT_NAMES} if seed_roles else {}
    for name, seeds in roles.items():
        for seed in seeds:
            original = seed_split(seed)
            if 0 <= seed <= 7 and name != original:
                raise ValueError(f"seed {seed} cannot change original split {original}")
    for index, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[index + 1:]:
            if set(roles.get(first, [])) & set(roles.get(second, [])):
                raise ValueError("seed roles must be disjoint")
    return roles


def _fingerprint_files(caches):
    files = {}
    verified = True
    for _, metadata in caches:
        fingerprint = metadata["source_fingerprint"]
        entries = fingerprint.get("files", [])
        if entries:
            digest = hashlib.sha256(json.dumps(
                entries, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            if digest != fingerprint["sha256"]:
                raise ValueError("source fingerprint does not match its file list")
        else:
            verified = False
        for entry in entries:
            previous = files.get(entry["path"])
            if previous is not None and previous != entry:
                raise ValueError("same raw source has conflicting hashes")
            files[entry["path"]] = entry
    entries = [files[path] for path in sorted(files)]
    digest = hashlib.sha256(json.dumps(
        entries, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return {"sha256": digest, "files": entries}, verified


def merge_transition_caches(caches, seed_roles=None):
    if len(caches) < 2:
        raise ValueError("at least two caches are required")
    schemas = {metadata.get("schema_version") for _, metadata in caches}
    if len(schemas) != 1 or not next(iter(schemas)) in (3, 4):
        raise ValueError("all caches must share schema 3 or event-conditioned schema 4")
    schema = next(iter(schemas))
    for field in ("horizons", "event_offsets", "allow_current_event"):
        if len({json.dumps(metadata.get(field), sort_keys=True) for _, metadata in caches}) != 1:
            raise ValueError(f"cache protocols differ: {field}")
    output = {}
    metadata_names = set(METADATA_ARRAYS)
    total_rows = sum(len(data["base"]) for data, _ in caches)
    total_groups = 0
    source_files = []
    max_exits = max(data["exits"].shape[1] for data, _ in caches)
    for data, _ in caches:
        sources = [str(value) for value in data["source_files"]]
        if set(source_files) & set(sources):
            raise ValueError("duplicate raw trajectories across caches")
        source_files.extend(sources)
    for key in ("family", "arm", "direction", "response_direction", "reason"):
        name_key = ("direction_names" if key in ("direction", "response_direction")
                    else "reason_names" if key == "reason" else key + "_names")
        names = sorted({str(name) for data, _ in caches for name in data.get(name_key, [])})
        output[name_key] = names
        pieces = []
        for data, _ in caches:
            if key in data:
                values = data[key]
                if key == "response_direction":
                    recoded = _recode(np.where(values >= 0, values, 0),
                                      [str(value) for value in data[name_key]], names)
                    recoded[values < 0] = -1
                    pieces.append(recoded)
                else:
                    pieces.append(_recode(values, [str(value) for value in data[name_key]], names))
        if pieces:
            output[key] = np.concatenate(pieces)
    for data, _ in caches:
        count = len(data["base"])
        for key, values in data.items():
            if key in metadata_names or key in {"split", "group", "source", "destination",
                                                   "family", "arm", "direction", "response_direction", "reason"}:
                continue
            if key.startswith(("group_", "grid_")):
                continue
            if isinstance(values, np.ndarray) and values.ndim > 0 and len(values) == count:
                output.setdefault(key, []).append(values)
    for key, pieces in list(output.items()):
        if isinstance(pieces, list) and pieces and all(isinstance(piece, np.ndarray) for piece in pieces):
            output[key] = np.concatenate(pieces)
    for key in ("signs", "exits"):
        width = max(data[key].shape[1] for data, _ in caches)
        dim = data[key].shape[-1]
        values = np.zeros((total_rows, width, dim), dtype=np.float32)
        masks = np.zeros((total_rows, width), dtype=bool)
        start = 0
        for data, _ in caches:
            count = len(data["base"])
            actual_width = data[key].shape[1]
            values[start:start + count, :actual_width] = data[key]
            mask_key = "sign_mask" if key == "signs" else "exit_mask"
            masks[start:start + count, :actual_width] = data[mask_key]
            start += count
        output[key] = values
        output[key + "_mask"] = masks
    source_offset = 0
    for data, _ in caches:
        count = len(data["base"])
        for key in ("grid_nx", "grid_nz", "grid_cell", "grid_ox", "grid_oz"):
            output.setdefault(key, []).append(data[key])
        if "source" in data:
            output.setdefault("source", []).append(data["source"] + source_offset)
        output.setdefault("group", []).append(data["group"] + total_groups)
        if "destination" in data:
            destination = data["destination"].copy()
            old_max = data["exits"].shape[1]
            if old_max != max_exits:
                destination[destination == old_max] = max_exits
                destination[destination == old_max + 1] = max_exits + 1
            output.setdefault("destination", []).append(destination)
        group_count = len(data["grid_nx"])
        for group in range(group_count):
            for key, value in data.items():
                if not key.endswith(f"_{group}"):
                    continue
                if key.startswith(("group_current_", "group_future_", "group_area_",
                                   "group_exits_", "group_eval_", "group_observed_")):
                    name = key[:-len(str(group)) - 1]
                    output[f"{name}_{group + total_groups}"] = value
        total_groups += group_count
        source_offset += len(data["source_files"])
    for key in ("grid_nx", "grid_nz", "grid_cell", "grid_ox", "grid_oz", "group", "source", "destination"):
        output[key] = np.concatenate(output[key])
    roles = _seed_roles(seed_roles)
    split = np.concatenate([
        data["split"] if "split" in data else np.asarray([
            SPLIT_NAMES.index(seed_split(int(seed))) for seed in data["seed"]], dtype=np.int32)
        for data, _ in caches])
    for name, seeds in roles.items():
        split[np.isin(output["seed"], seeds)] = SPLIT_NAMES.index(name)
    output["split"] = split
    validate_event_split(output)
    output["feature_names"] = caches[0][0]["feature_names"]
    output["source_files"] = source_files
    fingerprint, verified = _fingerprint_files(caches)
    metadata = dict(caches[0][1])
    metadata.update({"schema_version": schema, "sources": list(dict.fromkeys(
        source for _, meta in caches for source in meta["sources"])),
        "rows": total_rows, "groups": total_groups, "source_fingerprint": fingerprint,
        "source_fingerprint_verified": verified, "seed_roles": roles,
        "split_names": list(SPLIT_NAMES)})
    return output, metadata


def transition_cache_content_digests(path):
    path = Path(path)
    arrays = hashlib.sha256()
    with np.load(path, allow_pickle=False) as raw:
        for key in sorted(raw.files):
            value = raw[key]
            arrays.update(json.dumps([key, value.dtype.str, list(value.shape)]).encode())
            arrays.update(value.tobytes())
    metadata = json.loads(path.with_suffix(".meta.json").read_text())
    if "input_caches" in metadata:
        metadata["input_caches"] = [{"sha256": row["sha256"]} for row in metadata["input_caches"]]
    if "input_cache" in metadata:
        metadata["input_cache"] = {"content_sha256": metadata["input_cache"].get("content_sha256")}
    for key in ("file_sha256", "content_sha256", "array_sha256", "metadata_sha256", "code_sha256"):
        metadata.pop(key, None)
    metadata_digest = hashlib.sha256(json.dumps(
        metadata, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    arrays_digest = arrays.hexdigest()
    return {"arrays": arrays_digest, "metadata": metadata_digest,
            "content": hashlib.sha256((arrays_digest + metadata_digest).encode()).hexdigest()}


def transition_cache_content_sha256(path):
    return transition_cache_content_digests(path)["content"]


def revise_event_evaluation_cache(data, metadata):
    if metadata.get("schema_version") != 4:
        raise ValueError("event evaluation revision requires schema 4")
    result = dict(data)
    eligible = np.zeros(len(data["base"]), dtype=bool)
    source_metadata = []
    for source_index, source in enumerate(data["source_files"]):
        path = Path(str(source))
        with path.open(encoding="utf-8") as handle:
            first = json.loads(handle.readline())
        cells = first["cells"]
        event_path = path.with_suffix(".event.json")
        events = json.loads(event_path.read_text())["events"]
        source_metadata.append((list(cells["sign_ids"]), list(cells["exit_ids"]), events))
    for group in np.unique(data["group"]):
        indices = np.flatnonzero(data["group"] == group)
        source_index = int(data["source"][indices[0]])
        sign_ids, exit_ids, events = source_metadata[source_index]
        if len(sign_ids) != data["signs"].shape[1]:
            raise ValueError("cached sign order does not match the raw source")
        current_t = float(data["current_t"][indices[0]])
        conditioned = bool(data["action_conditioned"][indices[0]])
        observed = data[f"group_observed_sign_targets_{group}"]
        for index in indices:
            current_target = int(data["current_target"][index])
            for event in events:
                event_time = float(event["effective_t"] if "effective_t" in event else event["t"])
                if event_time > current_t + 1e-6 or event["old_target"] not in exit_ids:
                    continue
                if current_target != exit_ids.index(event["old_target"]):
                    continue
                sign_index = sign_ids.index(event["sign_id"])
                if conditioned and abs(event_time - current_t) <= 1e-6:
                    if event["new_target"] not in exit_ids:
                        raise ValueError("conditioned response target is not an observed exit")
                    candidate = exit_ids.index(event["new_target"])
                else:
                    candidate = int(observed[sign_index])
                if not 0 <= candidate < len(exit_ids):
                    continue
                readable = bool(data["sign_mask"][index, sign_index]) and data["signs"][index, sign_index, 7] > 0.5
                capable = data["signs"][index, sign_index, 8] > 0.5
                if readable and capable and candidate != current_target:
                    eligible[index] = True
                    break
    result["eligible"] = eligible
    revised = dict(metadata)
    revised["evaluation_revision"] = 2
    revised["rows"] = len(data["base"])
    revised["source_sign_ids"] = [row[0] for row in source_metadata]
    revised["source_action_events"] = [row[2] for row in source_metadata]
    return result, revised
