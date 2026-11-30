"""共通：フォント・保存先・企画81の共通の場（架空の事務所の床・棚・机の島・自動で床を掃く機械の動き方）"""
from pathlib import Path
import logging, warnings, math
import numpy as np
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


# ---- 3企画に共通の決まり ----
def quantile(x, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def r(x, k):
    """四捨五入（ちょうど半分はいつも上へ）：floor(x×10^k＋0.5)÷10^k"""
    return math.floor(x * 10 ** k + 0.5) / 10 ** k


# ---- 企画81の共通の場 ----
FIELD_SEED = 1761                 # 共通の場を作る乱数（企画の最初の記事番号）
W, H = 200, 100                   # 床 20m×10m を10cm角のマスに（x＝0〜199、y＝0〜99）
SHELF_W, SHELF_Y0, SHELF_Y1 = 20, 95, 99
ISLANDS = [(40, 20), (90, 20), (140, 20), (40, 60), (90, 60), (140, 60)]   # 島1〜6の左下のマス
DOCK = (5, 5)                     # 充電台の中心のマス
START = (5.0, 5.0)
TICKS_PER_MIN = 180               # 1刻み＝3分の1秒
FIELD_EXPECTED = {"shelf_x": [1, 114, 158], "blocked": 348, "shelf_cells": 300, "leg_cells": 48,
                  "free": 19652, "reach_centers": 18719, "sweepable": 19638, "unreachable": 14, "max_hops": 193}
# 場面1の種（1761、生成器は作り直す）の200回（1回を480分まで回し、途中の分で読む）の値（作成者の手元）
FIELD_EXPECTED_RUNS = {"m15": 29.83, "m30": 50.14, "m60": 74.50, "m120": 92.92, "m240": 99.05, "m480": 99.91,
                       "t90_mean_min": 103.5, "t99_mean_min": 236.6}


def legs_of(islands):
    """1島に8本：x が左端と左端＋15、y が下端・下端＋7・下端＋8・下端＋15"""
    out = []
    for lx, ly in islands:
        for dx in (0, 15):
            for dy in (0, 7, 8, 15):
                out.append((lx + dx, ly + dy))
    return out


def draw_shelves(rng):
    """棚の左端の x を3つまとめて integers(0,181,3) で引き、小さい順に。すき間が30未満なら3つまとめて引き直す"""
    while True:
        xs = np.sort(rng.integers(0, 181, 3))
        if xs[1] >= xs[0] + 30 and xs[2] >= xs[1] + 30:
            return [int(v) for v in xs]


def make_floor(shelf_x, islands=ISLANDS, shelf_y=(SHELF_Y0, SHELF_Y1), with_shelves=True, with_desks=True):
    """入れないマス（棚・脚）の配列 block[x, y] と脚の配列 leg[x, y]"""
    block = np.zeros((W, H), dtype=bool)
    shelf = np.zeros((W, H), dtype=bool)
    leg = np.zeros((W, H), dtype=bool)
    if with_shelves:
        for x0 in shelf_x:
            shelf[x0:x0 + SHELF_W, shelf_y[0]:shelf_y[1] + 1] = True
    if with_desks:
        for x, y in legs_of(islands):
            leg[x, y] = True
    block = shelf | leg
    return block, shelf, leg


def placeable_of(block):
    """中心のマスのまわり3×3が床の中で、入れないマスを含まないとき True"""
    P = np.zeros((W, H), dtype=bool)
    b = block
    ok = ~(b[:-2, :-2] | b[1:-1, :-2] | b[2:, :-2] | b[:-2, 1:-1] | b[1:-1, 1:-1] | b[2:, 1:-1]
           | b[:-2, 2:] | b[1:-1, 2:] | b[2:, 2:])
    P[1:-1, 1:-1] = ok
    return P


def reach_from_dock(P, dock=DOCK):
    """中心を置けるマスを8方向にたどって、充電台から届く中心と、その手数（届かなければ −1）"""
    hops = -np.ones((W, H), dtype=np.int64)
    if not P[dock]:
        return hops
    hops[dock] = 0
    front = [dock]
    d = 0
    while front:
        d += 1
        nxt = []
        for x, y in front:
            for dx, dy in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)):
                a, b = x + dx, y + dy
                if 0 <= a < W and 0 <= b < H and P[a, b] and hops[a, b] < 0:
                    hops[a, b] = d
                    nxt.append((a, b))
        front = nxt
    return hops


def cross_of(centers):
    """中心の配列（W×H の真偽）から、十字の5マスを合わせた配列"""
    c = centers
    out = c.copy()
    out[1:, :] |= c[:-1, :]
    out[:-1, :] |= c[1:, :]
    out[:, 1:] |= c[:, :-1]
    out[:, :-1] |= c[:, 1:]
    return out


def make_field():
    """種1761で棚の位置を引き、床・中心を置けるマス・掃けるマスを作る"""
    rng = np.random.default_rng(FIELD_SEED)
    shelf_x = draw_shelves(rng)
    block, shelf, leg = make_floor(shelf_x)
    P = placeable_of(block)
    hops = reach_from_dock(P)
    reach = hops >= 0
    sweepable = cross_of(reach) & ~block
    return {"shelf_x": shelf_x, "block": block, "shelf": shelf, "leg": leg, "P": P, "hops": hops,
            "reach": reach, "sweepable": sweepable}


def field_stats(f):
    block, sweep = f["block"], f["sweepable"]
    return {"shelf_x": f["shelf_x"], "blocked": int(block.sum()), "shelf_cells": int(f["shelf"].sum()),
            "leg_cells": int(f["leg"].sum()), "free": int((~block).sum()), "reach_centers": int(f["reach"].sum()),
            "sweepable": int(sweep.sum()), "unreachable": int((~block).sum() - sweep.sum()),
            "max_hops": int(f["hops"].max())}


# ---- 動き方 ----
NB = [1, -1, H, -H]   # 平らな添字 c＝x×100＋y の上下左右


def walk_random(rng, P, ticks, start=START, minute_counts=True, snaps=()):
    """既定の動き方（でたらめ・連続の角度）。初めの向き θ＝uniform(0,2π)。
    置けないときは θ に π＋uniform(−π/2, π/2) を足し（直前に試した θ に足す）、20回まで引き直す。
    返り値：掃いたマス（平らな bytearray、W×H）、分ごとの掃いたマスの数（時刻0は含めない。1分目〜）、中心を通ったマス。
    snaps に刻みを渡すと、その刻みのあとの掃いたマスの写しを walk_random.snap（辞書）に残す"""
    snapset = set(snaps)
    walk_random.snap = {}
    Pf = P.ravel().tolist()
    cov = bytearray(W * H)
    vis = bytearray(W * H)
    floor_ = math.floor
    cos, sin, pi = math.cos, math.sin, math.pi
    unif = rng.uniform
    px, py = start
    cx, cy = floor_(px + 0.5), floor_(py + 0.5)
    c = cx * H + cy
    n = 0
    vis[c] = 1
    for cc in (c, c + 1, c - 1, c + H, c - H):
        if not cov[cc]:
            cov[cc] = 1; n += 1
    th = unif(0, 2 * pi)
    dx, dy = cos(th), sin(th)
    counts = []
    for t in range(1, ticks + 1):
        nx, ny = px + dx, py + dy
        cx, cy = floor_(nx + 0.5), floor_(ny + 0.5)
        if not (0 <= cx < W and 0 <= cy < H and Pf[cx * H + cy]):
            moved = False
            for _ in range(20):
                th = th + (pi + unif(-pi / 2, pi / 2))
                dx, dy = cos(th), sin(th)
                nx, ny = px + dx, py + dy
                cx, cy = floor_(nx + 0.5), floor_(ny + 0.5)
                if 0 <= cx < W and 0 <= cy < H and Pf[cx * H + cy]:
                    moved = True
                    break
            if not moved:
                if minute_counts and t % TICKS_PER_MIN == 0:
                    counts.append(n)
                if t in snapset:
                    walk_random.snap[t] = bytes(cov)
                continue
        px, py = nx, ny
        c = cx * H + cy
        if not vis[c]:
            vis[c] = 1
            for cc in (c, c + 1, c - 1, c + H, c - H):
                if not cov[cc]:
                    cov[cc] = 1; n += 1
        if minute_counts and t % TICKS_PER_MIN == 0:
            counts.append(n)
        if snapset and t in snapset:
            walk_random.snap[t] = bytes(cov)
    return cov, counts, vis


def walk_fixed_turn(P, ticks, theta0, first=3 * math.pi / 4, step=math.pi / 4, start=START):
    """決まった曲がり方：置けないときは θ に first（既定135度・反時計回り）を足し、それでも置けなければ step ずつ足す（20回まで）。乱数なし"""
    Pf = P.ravel().tolist()
    cov = bytearray(W * H)
    vis = bytearray(W * H)
    floor_ = math.floor
    cos, sin = math.cos, math.sin
    px, py = start
    c = floor_(px + 0.5) * H + floor_(py + 0.5)
    n = 0
    vis[c] = 1
    for cc in (c, c + 1, c - 1, c + H, c - H):
        if not cov[cc]:
            cov[cc] = 1; n += 1
    th = theta0
    dx, dy = cos(th), sin(th)
    counts = []
    last_new = 0
    for t in range(1, ticks + 1):
        nx, ny = px + dx, py + dy
        cx, cy = floor_(nx + 0.5), floor_(ny + 0.5)
        if not (0 <= cx < W and 0 <= cy < H and Pf[cx * H + cy]):
            moved = False
            for k in range(20):
                th = th + (first if k == 0 else step)
                dx, dy = cos(th), sin(th)
                nx, ny = px + dx, py + dy
                cx, cy = floor_(nx + 0.5), floor_(ny + 0.5)
                if 0 <= cx < W and 0 <= cy < H and Pf[cx * H + cy]:
                    moved = True
                    break
            if not moved:
                if t % TICKS_PER_MIN == 0:
                    counts.append(n)
                continue
        px, py = nx, ny
        c = cx * H + cy
        if not vis[c]:
            vis[c] = 1
            for cc in (c, c + 1, c - 1, c + H, c - H):
                if not cov[cc]:
                    cov[cc] = 1; n += 1; last_new = t
        if t % TICKS_PER_MIN == 0:
            counts.append(n)
    return cov, counts, last_new


def walk_rows(P, ticks, start=DOCK, up=3):
    """往復の動き方（乱数なし、マス目の上を1刻み1マス）。充電台から下へ4マス・左へ4マス進み、右へ進む。
    進む向きに中心を置けなくなったら上へ1マスずつ up マス進み（途中で置けなくなったらそこまで）、向きを逆にする。
    上へ1マスも進めないときに終わり、残りの時間は止まる。
    返り値：掃いたマス、分ごとの掃いたマスの数、終わった刻み（時間内に終わらなければ None）、中心の道"""
    cov = bytearray(W * H)
    n = [0]

    def sweep(x, y):
        c = x * H + y
        for cc in (c, c + 1, c - 1, c + H, c - H):
            if not cov[cc]:
                cov[cc] = 1; n[0] += 1

    x, y = start
    sweep(x, y)
    path = [(x, y)]
    t = 0
    counts = []
    end_tick = None

    def tick(nx, ny):
        nonlocal x, y, t
        x, y = nx, ny
        t += 1
        sweep(x, y)
        path.append((x, y))
        if t % TICKS_PER_MIN == 0:
            counts.append(n[0])

    for _ in range(4):
        if t < ticks and P[x, y - 1]:
            tick(x, y - 1)
    for _ in range(4):
        if t < ticks and P[x - 1, y]:
            tick(x - 1, y)
    d = 1
    while t < ticks:
        if P[x + d, y]:
            tick(x + d, y)
            continue
        k = 0
        while k < up and t < ticks and P[x, y + 1]:
            tick(x, y + 1)
            k += 1
        if k == 0:
            end_tick = t
            break
        d = -d
    while len(counts) < ticks // TICKS_PER_MIN:
        counts.append(n[0])
    return cov, counts, end_tick, path


def run_field_check(f):
    """場の確かめ：場の値と、場面1の種（1761、生成器は作り直す）の200回（1回480分）の平均"""
    stats = field_stats(f)
    S = int(f["sweepable"].sum())
    rng = np.random.default_rng(FIELD_SEED)
    m = []
    for _ in range(200):
        _, counts, _ = walk_random(rng, f["P"], 480 * TICKS_PER_MIN)
        m.append(counts)
    m = np.array(m) / S * 100
    runs = {f"m{k}": float(m[:, k - 1].mean()) for k in (15, 30, 60, 120, 240, 480)}
    runs["t90_mean_min"] = float(np.mean([np.argmax(row >= 90) + 1 for row in m]))
    runs["t99_mean_min"] = float(np.mean([np.argmax(row >= 99) + 1 for row in m]))
    ok_static = all(stats[k] == v for k, v in FIELD_EXPECTED.items())
    ok_runs = all(r(runs[k], 1 if k.startswith("t") else 2) == v for k, v in FIELD_EXPECTED_RUNS.items())
    return {"stats": stats, "expected": FIELD_EXPECTED, "runs_seed1761_200x480min": runs,
            "expected_runs": FIELD_EXPECTED_RUNS, "match": bool(ok_static and ok_runs)}


def check_field(f, stats):
    bad = {k: (stats[k], v) for k, v in FIELD_EXPECTED.items() if stats[k] != v}
    return bad
