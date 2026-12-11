"""出生密度合规校验(2026-11-07):采集数据峰值密度必须 ≤5 人/m²(物理极限)。

背景: kimicode 5000 人采集出生堆叠实测 37.8 人/m²(违规 8 倍),其上的迁移
实验结论作废。本模块在采集完成后自动校验,违规数据拒绝入库。
"""
import numpy as np

DENSITY_NORM = 5.0          # cells_raster CH_DENS × 5.0 = 人/m²
PHYSICS_LIMIT = 5.0         # 人/m²,人体压缩极限(设计目标 ≤4)
CELL = {"wm": (160.0, 60.0, 15, 39)}   # 场地与网格(宽m,高m,rows,cols)


def peak_density(raster_ep0: np.ndarray, floor_w: float, floor_h: float) -> float:
    """t0 帧的峰值行人密度(人/m²)。raster_ep0: [C, NZ, NX]。"""
    dens = raster_ep0[0].astype(np.float64) * DENSITY_NORM
    return float(dens.max())


def check_compliance(npz_path: str, max_ped_expected: int,
                     floor: tuple = None, limit: float = PHYSICS_LIMIT) -> dict:
    """校验一份采集 NPZ 的出生密度合规性。

    返回 {"peak": float, "limit": float, "ok": bool, "estimated_pop": int}。
    违规(ok=False)时调用方应拒绝该数据。
    """
    d = np.load(npz_path, allow_pickle=True)
    r = d["cells_raster"]
    sg = d["cells_static_grid"]
    fw, fh = float(sg[0][5]), float(sg[0][6])
    nz, nx = r.shape[-2], r.shape[-1]
    cell_area = fw * fh / (nz * nx)
    walk = r[0, 0, 4] > 0.5
    peak = 0.0
    pop = 0
    n = min(3, r.shape[0])
    for i in range(n):
        frame = r[i, 0] if r.ndim == 5 else r[i]
        dens = frame[0].astype(np.float64) * DENSITY_NORM
        peak = max(peak, float(dens.max()))
        pop = max(pop, int((dens * walk).sum() * cell_area))
    ok = peak <= limit
    return {"peak": round(peak, 2), "limit": limit, "ok": ok,
            "estimated_pop": pop, "expected_pop": max_ped_expected,
            "pop_ratio": round(pop / max(max_ped_expected, 1), 2)}
