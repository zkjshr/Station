import math
import statistics


def sign_perception(persons, sign_id, sign_pos, candidate_exit=None,
                    coverage_radius=10.0, approach_radius=25.0) -> dict:
    sx, sz = float(sign_pos[0]), float(sign_pos[1])
    by_target = {}
    result = {
        "total": 0, "eligible_count": 0, "cooldown_blocked": 0,
        "guidance_blocked": 0, "noncompliant": 0, "same_target": 0, "queued": 0,
        "toward_count": 0, "away_count": 0, "lateral_count": 0, "stationary_count": 0,
        "approaching_5": 0, "approaching_10": 0, "approaching_15": 0,
    }
    speeds, vxs, vzs, path_xs, path_zs, etas = [], [], [], [], [], []
    histogram = {}
    for person in persons:
        dx, dz = sx - float(person["x"]), sz - float(person["z"])
        distance = math.hypot(dx, dz)
        vx, vz = float(person["vx"]), float(person["vz"])
        if distance > approach_radius:
            continue
        speed = math.hypot(vx, vz)
        speeds.append(speed)
        vxs.append(vx)
        vzs.append(vz)
        path_xs.append(float(person.get("path_dir_x", 0.0)))
        path_zs.append(float(person.get("path_dir_z", 0.0)))
        if distance > 1e-9:
            radial_speed = (dx * vx + dz * vz) / distance
            if radial_speed > 0.1:
                result["toward_count"] += 1
            elif radial_speed < -0.1:
                result["away_count"] += 1
            else:
                result["lateral_count"] += 1
        else:
            result["lateral_count"] += 1
        if speed <= 0.1:
            result["stationary_count"] += 1
        else:
            labels = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]
            index = int(math.floor((math.degrees(math.atan2(vz, vx)) + 22.5) / 45.0)) % 8
            label = labels[index]
            histogram[label] = histogram.get(label, 0) + 1
        readable = sign_id in person.get("readable_sign_ids", [])
        if readable and distance <= coverage_radius + 1e-6:
            target = person["target_exit"]
            by_target[target] = by_target.get(target, 0) + 1
            result["total"] += 1
            result["queued"] += int(bool(person.get("is_queued", False)))
            if target == candidate_exit:
                result["same_target"] += 1
            if person.get("cooldown_remaining", 0.0) > 0.0:
                result["cooldown_blocked"] += 1
            if person.get("guidance_count", 0) >= 3:
                result["guidance_blocked"] += 1
            if not person.get("sign_compliant", True):
                result["noncompliant"] += 1
            eligible = (
                person.get("cooldown_remaining", 0.0) <= 0.0
                and person.get("guidance_count", 0) < 3
                and person.get("sign_compliant", True)
                and not person.get("is_queued", False)
                and target != candidate_exit
            )
            result["eligible_count"] += int(eligible)
        elif coverage_radius < distance <= approach_radius:
            path_radial = (dx * float(person.get("path_dir_x", 0.0)) + dz * float(person.get("path_dir_z", 0.0))) / distance
            if radial_speed > 0.0 and path_radial > 0.0:
                eta = (distance - coverage_radius) / radial_speed
                etas.append(eta)
                for horizon in (5, 10, 15):
                    if eta <= horizon:
                        result[f"approaching_{horizon}"] += 1
    result["by_target"] = by_target
    result["by_target_exit_count"] = by_target
    result["mean_speed"] = sum(speeds) / len(speeds) if speeds else 0.0
    result["mean_vx"] = sum(vxs) / len(vxs) if vxs else 0.0
    result["mean_vz"] = sum(vzs) / len(vzs) if vzs else 0.0
    result["mean_path_dir_x"] = sum(path_xs) / len(path_xs) if path_xs else 0.0
    result["mean_path_dir_z"] = sum(path_zs) / len(path_zs) if path_zs else 0.0
    result["direction_histogram"] = histogram
    result["eta_mean_s"] = statistics.mean(etas) if etas else None
    result["eta_median_s"] = statistics.median(etas) if etas else None
    result["eta_min_s"] = min(etas) if etas else None
    result["eta_max_s"] = max(etas) if etas else None
    return result
