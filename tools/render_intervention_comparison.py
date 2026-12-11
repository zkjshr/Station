"""并排视频：左 = sign_19 单牌，右 = sign_13+16+19 三牌。
使用多时间尺度真实采样（5 fps），不插值；点颜色 = 目标出口，黑边 = 排队，红圈 = 卡死判据。
用法：render_intervention_comparison.py <单牌目录> <三牌目录> <布局.json> <scene_geom.json> <种子> <右侧名称> <输出目录>"""
import json, os, subprocess, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
RD, HD, LAYOUT, DIAG, SEEDS, RNAME, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], [int(s) for s in sys.argv[5].split(",") if s.strip()], sys.argv[6], sys.argv[7]
os.makedirs(OUTDIR, exist_ok=True)
L = json.load(open(LAYOUT)); sys.path.insert(0, "/Volumes/MacSSD/Library/VibeCoding/WorldModel/Godot_LearningAgents/runs/collection_sight/geom")
from geom_util import load_geom
G = load_geom(DIAG); POLYS, ZONE, DOOR, ELAB, EIDS, GREEN = G["polys"], G["ZONE"], G["DOOR"], G["ELAB"], G["EIDS"], G["GREEN"]
FLOOR = G["floor"] or [84.0, 135.0]
ECOL = {"exit_e1": (214, 39, 40), "exit_n3": (31, 119, 180), "exit_s0": (44, 160, 44), "exit_w2": (148, 103, 189)}
ZH = {"exit_e1": "右 e1", "exit_n3": "下 n3", "exit_s0": "上 s0", "exit_w2": "左 w2"}
GRAY = (150, 150, 150); BLACK = (20, 20, 20); ORANGE = (232, 74, 17); RED = (220, 0, 0)
LCOL = {"Seat": (239, 227, 160), "WALL": (77, 77, 77), "FacilityRoom": (143, 179, 224), "Check": (224, 108, 108)}
HB = L["hot_block"]; X0, Z0, X1, Z1 = HB["rect"]; ROWS, COLS, BROW, BCOL = HB["rows"], HB["cols"], HB["block_rows"], HB["block_cols"]
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
def F(sz): return ImageFont.truetype(FONT, sz)
f18, f20, f24, f28 = F(18), F(20), F(24), F(28)
XMIN, XMAX, ZMIN, ZMAX = -45.0, 45.0, -70.0, 70.0
S = 6.0; PW, PH = int((XMAX - XMIN) * S), int((ZMAX - ZMIN) * S)
M, GAP, TOP, BOT = 16, 12, 150, 150
W = M * 2 + PW * 2 + GAP; H = TOP + PH + BOT
W += W % 2; H += H % 2
def px(x, panel): return M + panel * (PW + GAP) + (x - XMIN) * S
def py(z): return TOP + (z - ZMIN) * S
def hot_block_rect(seed):
    n_pos = (ROWS - BROW + 1) * (COLS - BCOL + 1); idx = min(int(((seed * 0.61803398875) % 1.0) * n_pos), n_pos - 1)
    r0, c0 = idx // (COLS - BCOL + 1), idx % (COLS - BCOL + 1); w, h = (X1 - X0) / COLS, (Z1 - Z0) / ROWS
    return [X0 + c0 * w, Z0 + r0 * h, X0 + (c0 + BCOL) * w, Z0 + (r0 + BROW) * h], (r0, c0)
def load(d, tag):
    T, EV, P, RAW = [], [], [], []
    for line in open(f"{d}/{tag}.jsonl"):
        try: j = json.loads(line)
        except Exception: continue
        RAW.append(j)
        T.append(j["t"]); EV.append(round(float(j["cells"]["evacuated_ratio"]) * 500))
        P.append({p["id"]: (p["x"], p["z"], bool(p["is_queued"]), p["target_exit"]) for p in j["persons"]})
    T = np.array(T); EV = np.array(EV)
    last = {}
    for k, fr in enumerate(P):
        for pid in fr: last[pid] = k
    ST = []
    for k, fr in enumerate(P):
        k6 = max(0, int(np.searchsorted(T, T[k] - 6.0, side="left"))); s = set()
        if T[k] - T[k6] >= 5.9:
            for pid, v in fr.items():
                if v[2] or pid not in P[k6] or last[pid] - k <= 5: continue
                o = P[k6][pid]
                if np.hypot(v[0] - o[0], v[1] - o[1]) < 0.5: s.add(pid)
        ST.append(s)
    return dict(T=T, EV=EV, P=P, ST=ST, sn=np.array([len(s) for s in ST]), RAW=RAW)
def base_image(seed):
    img = Image.new("RGB", (W, H), (250, 249, 246)); d = ImageDraw.Draw(img)
    blk, (r0, c0) = hot_block_rect(seed)
    for panel in range(2):
        fx, fz = FLOOR[0] / 2, FLOOR[1] / 2
        d.rectangle([px(-fx, panel), py(-fz), px(fx, panel), py(fz)], fill=(245, 243, 238), outline=(60, 60, 60))
        for layer, col in LCOL.items():
            for p in POLYS:
                if p["layer"] == layer: d.polygon([(px(q[0], panel), py(q[1])) for q in p["pts"]], fill=col)
        for k in range(1, COLS): d.line([(px(X0 + k * (X1 - X0) / COLS, panel), py(Z0)), (px(X0 + k * (X1 - X0) / COLS, panel), py(Z1))], fill=(244, 160, 130))
        for k in range(1, ROWS): d.line([(px(X0, panel), py(Z0 + k * (Z1 - Z0) / ROWS)), (px(X1, panel), py(Z0 + k * (Z1 - Z0) / ROWS))], fill=(244, 160, 130))
        d.rectangle([px(X0, panel), py(Z0), px(X1, panel), py(Z1)], outline=(216, 67, 21), width=2)
        d.rectangle([px(blk[0], panel), py(blk[1]), px(blk[2], panel), py(blk[3])], outline=ORANGE, width=4)
        for z in GREEN:
            d.rectangle([px(z[0], panel), py(z[1]), px(z[2], panel), py(z[3])], fill=(150, 215, 160))
        for e in EIDS:
            m = DOOR[e]; d.rectangle([px(m[0], panel), py(m[2]), px(m[1], panel), py(m[3])], fill=(11, 93, 30))
            lx, lz = ELAB[e]; d.text((px(lx, panel), py(lz)), ZH[e], fill=(11, 60, 25), font=f18, anchor="mm")
        for s in L["signs"]:
            x, z = s["pos"]; r = 6; d.rectangle([px(x, panel) - r, py(z) - r, px(x, panel) + r, py(z) + r], fill=ECOL[s["target_exit"]], outline=BLACK)
    return img
def render(seed):
    runs = [load(RD, f"seed{seed}_rep0_t120"), load(HD, f"seed{seed}_rep0_t120")]
    sys.path.insert(0, "/Volumes/MacSSD/Library/VibeCoding/WorldModel/Godot_LearningAgents/python")
    from station_rl.intervention_events import response_strata
    changed = [["sign_19"], ["sign_13", "sign_16", "sign_19"]]
    responders = [len(response_strata(runs[r]["RAW"], 20.0, changed[r], "exit_s0", "exit_e1")["responded"]) for r in range(2)]
    names = ["单牌 sign_19（冷却0）", RNAME]
    n = max(len(r["T"]) for r in runs) + 15; tmax = max(r["T"][-1] for r in runs)
    t90s = [float(r["T"][np.flatnonzero(r["EV"] >= 450)[0]]) if (r["EV"] >= 450).any() else None for r in runs]
    base = base_image(seed); out = f"{OUTDIR}/seed{seed}_single_vs_multi.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "5", "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], stdin=subprocess.PIPE)
    blk, (r0, c0) = hot_block_rect(seed)
    saved_t30 = False
    for i in range(n):
        img = base.copy(); d = ImageDraw.Draw(img)
        cur = []
        for r in range(2):
            k = min(i, len(runs[r]["T"]) - 1); cur.append((k, runs[r]["T"][k], runs[r]["EV"][k], runs[r]["P"][k], runs[r]["ST"][k]))
        t = max(c[1] for c in cur)
        d.text((M, 8), f"种子 {seed}：同一种子、同一批 500 人，20秒同时改向；单牌响应 {responders[0]} 人，三牌响应 {responders[1]} 人    热点块：行 {r0}–{r0+BROW-1} × 列 {c0}–{c0+BCOL-1}", fill=BLACK, font=f24)
        d.text((M, 42), f"t = {t:5.1f} s     5 fps（真实采样 0.2/0.5/1秒，不插值）     配置：网格热点 60% + 圆形读牌区 10 m + 每人最多听 3 次牌 + 冷却0秒", fill=(70, 70, 70), font=f18)
        d.text((M, 72), "点颜色 = 目标出口；黑边 = 已在排队；红圈 = 卡死判据（6 s 内位移不到 0.5 m）；黄 = 座椅  蓝 = 设备用房  灰 = 墙  浅绿 = 吸收区（场景体块进深）  深绿 = 实际门洞", fill=(70, 70, 70), font=f18)
        for r in range(2):
            k, tr, ev, P, st = cur[r]
            for pid, (x, z, q, tg) in P.items():
                cx, cy = px(x, r), py(z); col = ECOL.get(tg, GRAY) if tg else GRAY
                if pid in st: d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=RED, width=2)
                if q: d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline=BLACK, width=2)
                d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=col)
            cells = runs[r]["RAW"][k]["cells"]
            for s in L["signs"]:
                sid = s["id"]; sx, sz = s["pos"]; rr = 6
                si = cells["sign_ids"].index(sid)
                target = cells["exit_ids"][cells["sign_targets"][si]]
                d.rectangle([px(sx, r) - rr, py(sz) - rr, px(sx, r) + rr, py(sz) + rr], fill=ECOL[target], outline=BLACK)
            x0 = M + r * (PW + GAP)
            d.text((x0 + 8, 86), names[r], fill=BLACK, font=f24)
            d.text((x0 + 8, 114), f"已撤出 {ev} · 在场 {500-ev} · 排队中 {sum(1 for v in P.values() if v[2])} · 卡死判据 {len(st)} 人", fill=BLACK, font=f18)
            if k >= len(runs[r]["T"]) - 1 and ev >= 500:
                d.rectangle([x0 + 6, TOP + PH - 34, x0 + PW - 6, TOP + PH - 6], fill=(255, 255, 255)); d.text((x0 + 12, TOP + PH - 30), f"已全部撤出  t = {tr:.1f} s", fill=BLACK, font=f20)
        yb = TOP + PH
        d.text((M, yb + 14), "t90（撤出 90% 的时刻）：" + "   ".join(f"{names[r]} " + ("—" if t90s[r] is None or t90s[r] > t else f"{t90s[r]:.1f} s") for r in range(2)), fill=BLACK, font=f20)
        d.text((M, yb + 50), "右下小图 = 两种避让各自的“卡死判据人数”随时间（看谁停住了、停多久）", fill=(90, 90, 90), font=f18)
        gx0, gy0, gw, gh = W - M - 420, yb + 10, 420, BOT - 22
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=(255, 255, 255), outline=(120, 120, 120))
        qmax_axis = max(30, int(max(r["sn"].max() for r in runs)) + 5)
        def pt(r_, kk): return (gx0 + 6 + (runs[r_]["T"][kk] / max(tmax, 1)) * (gw - 12), gy0 + gh - 5 - (runs[r_]["sn"][kk] / qmax_axis) * (gh - 24))
        cols = [(31, 119, 180), (214, 39, 40)]
        for r in range(2):
            k = cur[r][0]; idxs = list(range(0, k + 1, 3)) + [k]; pts = [pt(r, j) for j in idxs]
            if len(pts) > 1: d.line(pts, fill=cols[r], width=2)
        d.text((gx0 + 6, gy0 + 2), f"卡死判据人数: 蓝=单牌 红=三牌（纵轴到 {qmax_axis}）", fill=(60, 60, 60), font=f18)
        ff.stdin.write(img.tobytes())
        if not saved_t30 and t >= 30.0:
            img.save(f"{OUTDIR}/seed{seed}_single_vs_multi_t30.png")
            saved_t30 = True
    ff.stdin.close(); ff.wait(); return out
if __name__ == "__main__":
    for s in SEEDS:
        print("saved", render(s), flush=True)
