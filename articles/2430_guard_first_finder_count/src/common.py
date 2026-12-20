"""共通：フォント・保存先・企画136の共通の場（場の種2421）"""
from pathlib import Path
import logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)




# ---------------- 企画136 共通の場（場の種2421） ----------------
# 架空の見張りのゲーム。床は 40×40（長さの単位は架空の「マス」、x は左→右、y は下→上）。
# 通る人は左の壁の入口から右の壁の出口へ歩く。見張りは記号 G1〜G6。時間の単位は秒。
FIELD_SEED = 2421
W = H = 40.0
FLOOR_AREA = W * H             # 床の広さ 1,600（柱・壁の分も含める）
# 柱と内の壁（見えない所を作り、通れない長方形）：(x0, x1, y0, y1)
RECTS = np.array([
    [9, 11, 9, 11],            # P1 柱
    [9, 11, 29, 31],           # P2 柱
    [19, 21, 19, 21],          # P3 柱（床の真ん中）
    [29, 31, 9, 11],           # P4 柱
    [29, 31, 29, 31],          # P5 柱
    [15, 16, 0, 8],            # W1 下の壁から立つ内の壁
    [24, 25, 32, 40],          # W2 上の壁から立つ内の壁
], dtype=float)
RECT_NAMES = ["P1", "P2", "P3", "P4", "P5", "W1", "W2"]
# 見張り：位置と最初の向き（度。0＝右、90＝上、反時計回り）
GUARDS = {
    "G1": (12.0, 20.0, 0.0),
    "G2": (20.0, 12.0, 90.0),
    "G3": (28.0, 26.0, 180.0),
    "G4": (5.0, 26.0, 270.0),
    "G5": (35.0, 14.0, 90.0),
    "G6": (20.0, 30.0, 270.0),
}
ANGLE, RANGE = 90.0, 5.0       # 既定の見える角度（度）と距離（場面1〜4・9 は距離10 を使う）
TURN_EVERY, TURN_STEP = 5.0, 90.0   # 既定：5秒ごとに90度ずつ反時計回りに向きを変える（時刻0から一斉）
DEFAULT_GUARDS = ("G1", "G2", "G3")  # 既定の見張りは3人
# 見回りの道（場面9）：(14,14)→(26,14)→(26,26)→(14,26)→(14,14) を速さ1で回る（1周48、周期48秒）。向きは進む向き
PATROL_LOOP = np.array([[14, 14], [26, 14], [26, 26], [14, 26], [14, 14]], dtype=float)
PATROL_SPEED = 1.0
# 通る人
N_WALKERS = 10000
N_CAND = 60                    # 1人あたりの道の候補（柱・壁に近い道を除き、最初に通れる候補を使う）
CLEAR = 0.5                    # 柱・壁から離れる幅
SPEED_LO, SPEED_HI = 1.0, 2.0  # 速さ（マス/秒、一様）
T_START_MAX = 600.0            # 入口を出る時刻（0〜600秒の一様）
DT = 0.1                       # 位置を確かめる刻み（秒）
WAY_X = (0.0, 10.0, 20.0, 30.0, 40.0)
DRIFT = 6.0                    # 通り点ごとに y を ±6 の一様でずらす
CONT_N = 10                    # 「続けて1秒」＝同じ見張りの見える所に、続けて10点（0.1秒×10）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_136.md の「共通の場の確かめの値」）
    "w1_ys": [10.826, 12.967, 10.252, 14.787, 19.506],
    "w1_speed": 1.4633,
    "w1_t0": 319.733,
    "w2_ys": [12.187, 15.349, 17.149, 16.386, 15.743],
    "cand_used_mean": 2.0219,
    "cand_used_max": 22,
    "mean_len": 42.224,
    "mean_speed": 1.4983,
    "mean_time": 29.299,
    "n_points": 2944917,
    "found_rate": 0.7645,
    "by_rate": [0.3744, 0.2895, 0.3002],
    "found_rate_cont": 0.5938,
    "g1_static_rate": 0.7215,
    "g1_static_area": 71.35,
    "w1_found": True,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def seg_hits_rects(ax, ay, bx, by, rects=RECTS, pad=0.0):
    """線分 a→b が長方形（pad だけ広げる）の内側を通るか。配列でまとめて返す（端に触れるだけは通らない扱い）"""
    ax, ay, bx, by = (np.asarray(v, dtype=float) for v in (ax, ay, bx, by))
    dx, dy = bx - ax, by - ay
    hit = np.zeros(np.broadcast(ax, ay, bx, by).shape, dtype=bool)
    eps = 1e-12
    for x0, x1, y0, y1 in rects:
        x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
        with np.errstate(divide="ignore", invalid="ignore"):
            tx1 = np.where(np.abs(dx) > eps, (x0 - ax) / dx, np.where((ax > x0) & (ax < x1), -np.inf, np.inf))
            tx2 = np.where(np.abs(dx) > eps, (x1 - ax) / dx, np.where((ax > x0) & (ax < x1), np.inf, -np.inf))
            ty1 = np.where(np.abs(dy) > eps, (y0 - ay) / dy, np.where((ay > y0) & (ay < y1), -np.inf, np.inf))
            ty2 = np.where(np.abs(dy) > eps, (y1 - ay) / dy, np.where((ay > y0) & (ay < y1), np.inf, -np.inf))
        tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        lo, hi = np.maximum(tmin, 0.0), np.minimum(tmax, 1.0)
        hit |= hi - lo > 1e-9
    return hit


def make_walkers(seed=FIELD_SEED, n=N_WALKERS, n_cand=N_CAND):
    """通る人を作る。乱数を引く順番（np.random.default_rng(seed)）：
    ① 道の候補：一様乱数 n×n_cand×5 個（人1〜n の順、候補1〜60 の順、5つの通り点の順）。
       通り点は x＝0・10・20・30・40。入口の y0＝5＋30u0。次の点は前の点から ±6 の一様にずらす：
       y_k＝y_{k−1}＋6(2u_k−1) を 2〜38 に収める（k＝1〜3）。出口 y4＝y3＋6(2u4−1) を 5〜35 に収める
    ② 速さ：一様乱数 n 個 → 1＋u（マス/秒）
    ③ 入口を出る時刻：一様乱数 n 個 → 600u（秒）
    候補のうち、4本の線分がどれも柱・壁から0.5より離れている最初の候補を道にする。
    返り値 dict：ys (n,5)、speed (n,)、t0 (n,)、cand_used (n,)（使った候補の番号、0始まり）"""
    rng = np.random.default_rng(seed)
    u = rng.random((n, n_cand, 5))
    speed = SPEED_LO + (SPEED_HI - SPEED_LO) * rng.random(n)
    t0 = T_START_MAX * rng.random(n)
    ys = np.empty_like(u)
    ys[..., 0] = 5.0 + 30.0 * u[..., 0]
    for k in range(1, 5):
        lo, hi = (2.0, 38.0) if k < 4 else (5.0, 35.0)
        ys[..., k] = np.clip(ys[..., k - 1] + DRIFT * (2.0 * u[..., k] - 1.0), lo, hi)
    ok = np.ones((n, n_cand), dtype=bool)
    for k in range(4):
        ok &= ~seg_hits_rects(WAY_X[k], ys[..., k], WAY_X[k + 1], ys[..., k + 1], pad=CLEAR)
    if not ok.any(axis=1).all():
        raise RuntimeError("通れる道の候補がない人がいる")
    first = ok.argmax(axis=1)
    return {"ys": ys[np.arange(n), first], "speed": speed, "t0": t0, "cand_used": first}


def route_length(ys):
    seg = np.sqrt(np.diff(np.asarray(WAY_X))[None, :] ** 2 + np.diff(ys, axis=1) ** 2)
    return seg.sum(axis=1), seg


def walker_points(wk, speed_mult=1.0, dt=DT, t0=None):
    """通る人の位置を dt ごとに並べる（全員をつないだ1列）。
    k 番目の点は入口を出てから k×dt 秒後（道に沿って speed×k×dt 進んだ所）。最後の点は出口（着いた時刻）。
    返り値 dict：x, y, t（時刻＝t0＋経過）, w（人の番号）, start（人ごとの最初の点の位置）, n（人ごとの点の数）"""
    ys = wk["ys"]; n = len(ys)
    v = wk["speed"] * speed_mult
    t0 = wk["t0"] if t0 is None else np.broadcast_to(np.asarray(t0, dtype=float), (n,))
    L, seg = route_length(ys)
    npt = np.floor(L / (v * dt) + 1e-9).astype(np.int64) + 1   # 0, dt, ..., 着く前の最後の刻み
    tot = npt + 1                                            # 出口の点を足す
    start = np.concatenate([[0], np.cumsum(tot)[:-1]])
    w = np.repeat(np.arange(n), tot)
    k = np.arange(tot.sum()) - start[w]
    last = k == tot[w] - 1
    s = np.where(last, L[w], v[w] * k * dt)
    el = np.where(last, L[w] / v[w], k * dt)
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(seg, axis=1)], axis=1)
    # 何本目の線分か（人ごとの累積の長さで探す）
    j = (s[:, None] >= cum[w][:, 1:4]).sum(axis=1)
    frac = (s - cum[w, j]) / seg[w, j]
    xa = np.asarray(WAY_X)
    x = xa[j] + frac * (xa[j + 1] - xa[j])
    y = ys[w, j] + frac * (ys[w, j + 1] - ys[w, j])
    return {"x": x, "y": y, "t": t0[w] + el, "el": el, "w": w, "start": start, "n": tot, "N": n}


def guard(name, angle=ANGLE, rng_=RANGE, turn=TURN_EVERY, switch_times=None, face=None):
    """見張りの決まり。turn=None なら止まった向きのまま。switch_times を渡すとその時刻ごとに90度ずつ回る"""
    x, y, f0 = GUARDS[name]
    return {"name": name, "x": x, "y": y, "face0": f0 if face is None else face, "angle": angle,
            "range": rng_, "turn": turn, "switch": switch_times, "patrol": False}


def patrol_guard(angle=ANGLE, rng_=RANGE, offset=0.0):
    """見回りの道を回る見張り（時刻0に (14,14) を出て右へ）。offset 秒だけ先に進めた位置から始める"""
    return {"name": "PT", "angle": angle, "range": rng_, "patrol": True, "offset": offset}


def patrol_pos(t, offset=0.0):
    per = 4 * 12.0 / PATROL_SPEED
    s = ((np.asarray(t) + offset) % per) * PATROL_SPEED
    j = np.minimum((s // 12.0).astype(np.int64), 3)
    frac = (s - 12.0 * j) / 12.0
    p0, p1 = PATROL_LOOP[j], PATROL_LOOP[j + 1]
    gx = p0[..., 0] + frac * (p1[..., 0] - p0[..., 0])
    gy = p0[..., 1] + frac * (p1[..., 1] - p0[..., 1])
    face = np.array([0.0, 90.0, 180.0, 270.0])[j]
    return gx, gy, face


def guard_state(g, t):
    """時刻 t の見張りの位置と向き（度）"""
    t = np.asarray(t, dtype=float)
    if g["patrol"]:
        return patrol_pos(t, g.get("offset", 0.0))
    gx = np.full(t.shape, g["x"]); gy = np.full(t.shape, g["y"])
    if g["switch"] is not None:
        nsw = np.searchsorted(g["switch"], t, side="right")
        face = g["face0"] + TURN_STEP * nsw
    elif g["turn"] is None:
        face = np.full(t.shape, g["face0"])
    else:
        face = g["face0"] + TURN_STEP * np.floor(t / g["turn"] + 1e-12)
    return gx, gy, face


def in_view(px, py, gx, gy, face, angle, rng_, rects=RECTS):
    """点が見える所にあるか：距離 ≤ rng_、向きとの角度の差 ≤ angle/2、見張りとの間の線分が柱・壁を通らない"""
    dx, dy = px - gx, py - gy
    d2 = dx * dx + dy * dy
    cand = d2 <= rng_ * rng_ + 1e-12
    idx = np.nonzero(cand)[0]
    out = np.zeros(len(px), dtype=bool)
    if len(idx) == 0:
        return out
    ang = np.degrees(np.arctan2(dy[idx], dx[idx]))
    fc = face[idx] if np.ndim(face) else face
    diff = np.abs((ang - fc + 180.0) % 360.0 - 180.0)
    ok = (diff <= angle / 2 + 1e-9) | (d2[idx] < 1e-18)
    idx = idx[ok]
    if len(idx) == 0:
        return out
    gxi = gx[idx] if np.ndim(gx) else gx
    gyi = gy[idx] if np.ndim(gy) else gy
    out[idx] = ~seg_hits_rects(gxi, gyi, px[idx], py[idx], rects)
    return out


def seen_points(pts, g):
    """通る人の各点が見張り g の見える所にあるか（点ごとの真偽）"""
    gx, gy, face = guard_state(g, pts["t"])
    return in_view(pts["x"], pts["y"], gx, gy, face, g["angle"], g["range"])


def any_by_walker(flag, pts):
    return np.logical_or.reduceat(flag, pts["start"])


def first_index_by_walker(flag, pts):
    """人ごとに最初に見える所に入った点の番号（入口から何点目。入らなければ −1）"""
    k = np.arange(len(flag)) - pts["start"][pts["w"]]
    kk = np.where(flag, k, np.iinfo(np.int64).max)
    m = np.minimum.reduceat(kk, pts["start"])
    return np.where(m == np.iinfo(np.int64).max, -1, m)


def longest_run_by_walker(flag, pts):
    """人ごとに、続けて見える所にいた点の数のいちばん長いもの"""
    f = flag.astype(np.int64)
    c = np.cumsum(f)
    reset = np.where(f == 0, c, 0)
    reset[pts["start"]] = np.maximum(reset[pts["start"]], c[pts["start"]] - f[pts["start"]])
    run = c - np.maximum.accumulate(reset)
    return np.maximum.reduceat(run, pts["start"])


def detect(pts, guards, rule="instant"):
    """見つかったか（人ごと）。rule＝"instant"（見える所に1点でも入る）／"cont"（同じ見張りの見える所に続けて10点）
    返り値 dict：found (N,), by (len(guards), N) 見張りごとの「その見張りの決まりで見つかる」, first (len(guards), N) 最初に入った点の番号"""
    by = []; first = []
    for g in guards:
        f = seen_points(pts, g)
        if rule == "instant":
            by.append(any_by_walker(f, pts))
            first.append(first_index_by_walker(f, pts))
        else:
            run = longest_run_by_walker(f, pts)
            by.append(run >= CONT_N)
            first.append(np.full(pts["N"], -1))
    by = np.array(by)
    return {"found": by.any(axis=0), "by": by, "first": np.array(first)}


def time_in_view(pts, guards):
    """人ごとの、どれかの見張りの見える所にいた点の数×DT（秒）"""
    f = np.zeros(len(pts["x"]), dtype=bool)
    for g in guards:
        f |= seen_points(pts, g)
    return np.add.reduceat(f.astype(np.int64), pts["start"]) * DT


def ray_dist(gx, gy, theta_deg, rng_, rects=RECTS):
    """見張りから theta 度の向きに、柱・壁か床の外周に当たるまでの距離（rng_ で頭打ち）"""
    th = np.radians(np.asarray(theta_deg, dtype=float))
    ux, uy = np.cos(th), np.sin(th)
    d = np.full(th.shape, float(rng_))
    with np.errstate(divide="ignore", invalid="ignore"):
        for lim, u, p in ((W, ux, gx), (H, uy, gy)):
            tw = np.where(u > 1e-15, (lim - p) / u, np.where(u < -1e-15, (0.0 - p) / u, np.inf))
            d = np.minimum(d, tw)
        for x0, x1, y0, y1 in rects:
            tx1 = np.where(np.abs(ux) > 1e-15, (x0 - gx) / ux, np.where((gx > x0) & (gx < x1), -np.inf, np.inf))
            tx2 = np.where(np.abs(ux) > 1e-15, (x1 - gx) / ux, np.where((gx > x0) & (gx < x1), np.inf, -np.inf))
            ty1 = np.where(np.abs(uy) > 1e-15, (y0 - gy) / uy, np.where((gy > y0) & (gy < y1), -np.inf, np.inf))
            ty2 = np.where(np.abs(uy) > 1e-15, (y1 - gy) / uy, np.where((gy > y0) & (gy < y1), np.inf, -np.inf))
            tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            hit = (tmax > tmin) & (tmax > 0)
            d = np.where(hit, np.minimum(d, np.maximum(tmin, 0.0)), d)
    return d


def visible_area_one(g, t=0.0, use_rects=True, n_ray=36000):
    """見張り1人の見える広さ（光の筋を n_ray 本、角度を等分して ½r²Δθ を足す）。
    use_rects=False は柱・壁の陰も柱・壁の中も考えない（床の外周だけで切った扇）"""
    gx, gy, face = (float(v[0]) for v in guard_state(g, np.array([t])))
    dth = g["angle"] / n_ray
    th = face - g["angle"] / 2 + dth * (np.arange(n_ray) + 0.5)
    r = ray_dist(gx, gy, th, g["range"], RECTS if use_rects else np.zeros((0, 4)))
    return float(0.5 * np.sum(r * r) * np.radians(dth))


def grid_centers(cell=0.02, off=0.0071):
    c = np.arange(cell / 2 + off, W, cell)
    X, Y = np.meshgrid(c, c)
    X, Y = X.ravel(), Y.ravel()
    inside = np.zeros(len(X), dtype=bool)
    for x0, x1, y0, y1 in RECTS:
        inside |= (X > x0) & (X < x1) & (Y > y0) & (Y < y1)
    return X[~inside], Y[~inside], cell * cell


def visible_area(g_list, t=0.0, union=True, cell=0.02):
    """見える広さ。見張り1人なら visible_area_one（光の筋で足す）。
    2人以上は床の格子（cell 0.02、0.0071 ずらす。柱・壁の中は除く）の真ん中で数え、union=True は重なりを1回だけ数える"""
    if len(g_list) == 1:
        return visible_area_one(g_list[0], t)
    X, Y, a = grid_centers(cell)
    tot = np.zeros(len(X), dtype=bool); s = 0.0
    for g in g_list:
        gx, gy, face = guard_state(g, np.array([t]))
        f = in_view(X, Y, gx[0], gy[0], face[0], g["angle"], g["range"])
        tot |= f; s += f.sum() * a
    return tot.sum() * a if union else s


def sector_area(angle=ANGLE, rng_=RANGE):
    """扇の面積の式：angle/360 × π × rng_²"""
    return angle / 360.0 * np.pi * rng_ ** 2


def random_switch_times(rng, lo=2.0, hi=10.0, t_end=T_START_MAX + 200.0):
    """向きを変える時刻の並び（間隔が lo〜hi の一様）。最初の切りかえは時刻0から1つ目の間隔のあと"""
    iv = lo + (hi - lo) * rng.random(int(t_end / lo) + 2)
    return np.cumsum(iv)


def field_check():
    """共通の場の確かめの値（既定：G1〜G3、90度・距離5、5秒ごとに90度、一瞬入れば見つかる。G1 止まり 90度・距離10 も）"""
    wk = make_walkers()
    pts = walker_points(wk)
    L, _ = route_length(wk["ys"])
    gs = [guard(n) for n in DEFAULT_GUARDS]
    det = detect(pts, gs)
    det_c = detect(pts, gs, rule="cont")
    g1s = guard("G1", turn=None, rng_=10.0)
    d1 = detect(pts, [g1s])
    r = lambda v, nd=3: round_half_up(v, nd)
    raw = {
        "w1_ys": wk["ys"][0].tolist(), "w1_speed": float(wk["speed"][0]), "w1_t0": float(wk["t0"][0]),
        "w2_ys": wk["ys"][1].tolist(),
        "cand_used_mean": float(wk["cand_used"].mean()), "cand_used_max": int(wk["cand_used"].max()),
        "mean_len": float(L.mean()), "mean_speed": float(wk["speed"].mean()),
        "mean_time": float((L / wk["speed"]).mean()), "n_points": int(len(pts["x"])),
        "found_rate": float(det["found"].mean()), "by_rate": det["by"].mean(axis=1).tolist(),
        "found_rate_cont": float(det_c["found"].mean()),
        "g1_static_rate": float(d1["found"].mean()),
        "g1_static_area": float(visible_area([g1s])),
        "w1_found": bool(det["found"][0]),
    }
    got = {
        "w1_ys": [r(v) for v in raw["w1_ys"]], "w1_speed": r(raw["w1_speed"], 4), "w1_t0": r(raw["w1_t0"]),
        "w2_ys": [r(v) for v in raw["w2_ys"]],
        "cand_used_mean": r(raw["cand_used_mean"], 4), "cand_used_max": raw["cand_used_max"],
        "mean_len": r(raw["mean_len"]), "mean_speed": r(raw["mean_speed"], 4), "mean_time": r(raw["mean_time"]),
        "n_points": raw["n_points"], "found_rate": r(raw["found_rate"], 4),
        "by_rate": [r(v, 4) for v in raw["by_rate"]], "found_rate_cont": r(raw["found_rate_cont"], 4),
        "g1_static_rate": r(raw["g1_static_rate"], 4), "g1_static_area": r(raw["g1_static_area"], 2),
        "w1_found": raw["w1_found"],
    }
    return got, raw


if __name__ == "__main__":
    import json, time
    t = time.time()
    got, raw = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print(json.dumps(raw, ensure_ascii=False))
    if FIELD_EXPECTED:
        print("all_equal", all(got[k] == FIELD_EXPECTED[k] for k in FIELD_EXPECTED) and set(got) == set(FIELD_EXPECTED))
    print("sec", round(time.time() - t, 2))
