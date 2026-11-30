"""共通：フォント・保存先・企画81の共通の場（架空の事務所の床と、自動で床を掃く機械の動き方）"""
from pathlib import Path
from collections import deque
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
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def rnd(x, k):
    """四捨五入（ちょうど半分はいつも上へ）"""
    return math.floor(x * 10 ** k + 0.5) / 10 ** k


# ---- 企画81の共通の場 ----
FIELD_SEED = 1761
W, H = 200, 100
SHELF_W = 20
ISLANDS = [(40, 20), (90, 20), (140, 20), (40, 60), (90, 60), (140, 60)]
DOCK = (5, 5)
TPM = 180                      # 1分＝180刻み（1刻み＝3分の1秒）
DIRS8 = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]  # 右・右上・上・左上・左・左下・下・右下
CROSS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]

FIELD_EXPECTED = {"shelf_x": [1, 114, 158], "shelf_cells": 300, "leg_cells": 48, "free": 19652,
                  "reach_centers": 18719, "sweepable": 19638, "unreachable": 14, "max_hops": 193}


def draw_shelf_x(rng):
    """棚の左端の x：integers(0,181,3) を小さい順に。x[i+1] ≥ x[i]＋30 でなければ3つまとめて引き直す"""
    while True:
        xs = np.sort(rng.integers(0, 181, 3))
        if xs[1] >= xs[0] + 30 and xs[2] >= xs[1] + 30:
            return [int(v) for v in xs]


def legs(islands):
    out = []
    for lx, ly in islands:
        for dx in (0, 15):
            for dy in (0, 7, 8, 15):
                out.append((lx + dx, ly + dy))
    return out


def make_floor(shelf_x=None, shelf_y=(95, 99), islands=ISLANDS, walls=()):
    """block[x,y]：入れないマス（棚・脚・仕切りの壁）。shelf_x=None なら棚なし、islands=() なら机なし"""
    block = np.zeros((W, H), dtype=bool)
    kind = np.zeros((W, H), dtype=np.int8)        # 1 棚、2 脚、3 仕切りの壁
    if shelf_x:
        for x0 in shelf_x:
            block[x0:x0 + SHELF_W, shelf_y[0]:shelf_y[1] + 1] = True
            kind[x0:x0 + SHELF_W, shelf_y[0]:shelf_y[1] + 1] = 1
    for x, y in legs(islands):
        block[x, y] = True; kind[x, y] = 2
    for x, y in walls:
        block[x, y] = True; kind[x, y] = 3
    return block, kind


def placeable_of(block):
    """中心を置けるマス：3×3 が床の中で、入れないマスを含まない"""
    pl = np.zeros((W, H), dtype=bool)
    b = block
    acc = np.zeros((W - 2, H - 2), dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            acc |= b[1 + dx:W - 1 + dx, 1 + dy:H - 1 + dy]
    pl[1:W - 1, 1:H - 1] = ~acc
    return pl


def hops_from_dock(pl):
    """充電台から、中心を置けるマスだけを8方向に1マスずつたどる最短の手数（届かないマスは −1）"""
    d = -np.ones((W, H), dtype=np.int32)
    d[DOCK] = 0
    q = deque([DOCK])
    while q:
        x, y = q.popleft()
        for dx, dy in DIRS8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and pl[nx, ny] and d[nx, ny] < 0:
                d[nx, ny] = d[x, y] + 1
                q.append((nx, ny))
    return d


def cross_cover(centers_mask):
    """中心のマスの集まり（W×H の真偽）から、十字の5マスの和"""
    c = centers_mask.copy()
    c[1:, :] |= centers_mask[:-1, :]
    c[:-1, :] |= centers_mask[1:, :]
    c[:, 1:] |= centers_mask[:, :-1]
    c[:, :-1] |= centers_mask[:, 1:]
    return c


def build(shelf_x=None, shelf_y=(95, 99), islands=ISLANDS, walls=()):
    """床をまとめて作る：入れないマス・置けるマス・手数・掃けるマス"""
    block, kind = make_floor(shelf_x, shelf_y, islands, walls)
    pl = placeable_of(block)
    d = hops_from_dock(pl)
    reach = d >= 0
    sweep = cross_cover(reach) & ~block
    return {"block": block, "kind": kind, "pl": pl, "hops": d, "reach": reach, "sweep": sweep}


def field():
    """共通の場（種1761）"""
    rng = np.random.default_rng(FIELD_SEED)
    sx = draw_shelf_x(rng)
    f = build(sx)
    f["shelf_x"] = sx
    return f


def field_check(f):
    kind = f["kind"]
    got = {"shelf_x": f["shelf_x"], "shelf_cells": int((kind == 1).sum()), "leg_cells": int((kind == 2).sum()),
           "free": int((~f["block"]).sum()), "reach_centers": int(f["reach"].sum()),
           "sweepable": int(f["sweep"].sum()), "unreachable": int(((~f["block"]) & ~f["sweep"]).sum()),
           "max_hops": int(f["hops"].max())}
    return {"expected": FIELD_EXPECTED, "got": got, "match": got == FIELD_EXPECTED}


def walk_random(rng, pl, ticks, start=(5.0, 5.0)):
    """でたらめに跳ね返る動き方（既定）。中心のマスの列（長さ ticks＋1、x*H+y）を返す。
    初めの向き uniform(0,2π)。置けないときは直前に試した θ に π＋uniform(−π/2,π/2) を足す（20回まで）"""
    flat = pl.ravel().tolist()               # index x*H+y
    two_pi, pi, half = 2 * math.pi, math.pi, math.pi / 2
    unif = rng.uniform
    cos, sin, floor = math.cos, math.sin, math.floor
    px, py = start
    th = unif(0, two_pi)
    out = [0] * (ticks + 1)
    out[0] = floor(px + 0.5) * H + floor(py + 0.5)
    for t in range(1, ticks + 1):
        nx = px + cos(th); ny = py + sin(th)
        cx = floor(nx + 0.5); cy = floor(ny + 0.5)
        ok = 0 <= cx < W and 0 <= cy < H and flat[cx * H + cy]
        if not ok:
            for _ in range(20):
                th = th + pi + unif(-half, half)
                nx = px + cos(th); ny = py + sin(th)
                cx = floor(nx + 0.5); cy = floor(ny + 0.5)
                if 0 <= cx < W and 0 <= cy < H and flat[cx * H + cy]:
                    ok = True
                    break
        if ok:
            px, py = nx, ny
            out[t] = cx * H + cy
        else:
            out[t] = out[t - 1]
    return np.array(out, dtype=np.int64)


def covered_by_centers(centers):
    """中心のマスの列（x*H+y）から、掃いたマス（W×H の真偽）"""
    m = np.zeros(W * H, dtype=bool)
    m[np.unique(centers)] = True
    return cross_cover(m.reshape(W, H))


def first_cover_tick(centers):
    """マスごとに初めて掃いた刻み（掃いていないマスは大きな値）"""
    big = np.iinfo(np.int64).max
    fc = np.full(W * H, big, dtype=np.int64)
    np.minimum.at(fc, centers, np.arange(len(centers), dtype=np.int64))
    fc = fc.reshape(W, H)
    out = fc.copy()
    out[1:, :] = np.minimum(out[1:, :], fc[:-1, :])
    out[:-1, :] = np.minimum(out[:-1, :], fc[1:, :])
    out[:, 1:] = np.minimum(out[:, 1:], fc[:, :-1])
    out[:, :-1] = np.minimum(out[:, :-1], fc[:, 1:])
    return out


FIELD_EXPECTED_RUNS = {"m15": 29.83, "m30": 50.14, "m60": 74.50, "m120": 92.92, "m240": 99.05, "m480": 99.91,
                       "t90_mean_min": 103.5, "t99_mean_min": 236.6}


def field_run_check(f):
    """場面1の種（1761、生成器は作り直す）で200回、1回を480分回し、途中の分で読む（共通の場の確かめの値）"""
    sw = f["sweep"]; S = int(sw.sum())
    rng = np.random.default_rng(FIELD_SEED)
    marks = (15, 30, 60, 120, 240, 480)
    v = {m: [] for m in marks}; t90 = []; t99 = []
    mins = np.arange(1, 481) * TPM
    for _ in range(200):
        c = walk_random(rng, f["pl"], 480 * TPM)
        fc = np.sort(first_cover_tick(c)[sw])
        cnt = np.searchsorted(fc, mins, side="right") / S
        for m in marks:
            v[m].append(cnt[m - 1])
        t90.append(int(np.argmax(cnt >= 0.9)) + 1); t99.append(int(np.argmax(cnt >= 0.99)) + 1)
    raw = {**{f"m{m}": 100 * float(np.mean(v[m])) for m in marks},
           "t90_mean_min": float(np.mean(t90)), "t99_mean_min": float(np.mean(t99))}
    got = {k: rnd(x, 1 if k.startswith("t9") else 2) for k, x in raw.items()}
    return {"expected": FIELD_EXPECTED_RUNS, "got": got, "raw": raw, "match": got == FIELD_EXPECTED_RUNS}


def walk_battery(rng, pl, hops, ticks, batt=3600, margin=30, draw_on_final=False):
    """電池の決まり（場面12）。毎刻みの初めに、電池の残りが d＋margin 以下か、60分の残りが d 以下なら戻り始める。
    戻りは d が1小さい隣のマスへ（右・右上・上・左上・左・左下・下・右下の順）1刻み1マス。
    電池で戻ったときは、着いたら電池を満たし、新しい初めの向きを引いてすぐ出直す。
    60分の残りで戻ったときは、着いても新しい向きを引かず、残りの刻みは止まる（共通の場に書かれていない所。
    残りが d と等しくなった刻みに戻り始めるので、着くのは60分ちょうど。作成者の目安の値と合う読み方）。
    draw_on_final=True は、60分の残りで戻って着いたときも電池のときと同じに向きを引く読み方（照らし合わせ用）。
    返り値：中心のマスの列、戻っていた刻みの印（1 電池で戻る、2 60分の残りで戻る。長さ ticks＋1）、電池で戻った回数"""
    flat = pl.ravel().tolist(); hp = hops.ravel().tolist()
    two_pi, pi, half = 2 * math.pi, math.pi, math.pi / 2
    unif = rng.uniform
    cos, sin, floor = math.cos, math.sin, math.floor
    px, py = 5.0, 5.0
    th = unif(0, two_pi)
    cur = DOCK[0] * H + DOCK[1]
    out = [0] * (ticks + 1); out[0] = cur
    rflag = [0] * (ticks + 1)
    ret = False; final = False; stopped = False; left = batt; n_batt = 0
    for t in range(1, ticks + 1):
        if stopped:
            out[t] = cur
            continue
        d = hp[cur]
        if not ret:
            by_batt = left <= d + margin
            by_time = ticks - (t - 1) <= d
            if by_batt or by_time:
                ret = True; final = by_time
                if not by_time:
                    n_batt += 1
        if ret:
            x, y = divmod(cur, H)
            for dx, dy in DIRS8:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and hp[nx * H + ny] == d - 1:
                    break
            cur = nx * H + ny; px, py = float(nx), float(ny); left -= 1
            rflag[t] = 2 if final else 1
            if d - 1 == 0:
                if final and not draw_on_final:
                    stopped = True
                else:
                    ret = False; left = batt; th = unif(0, two_pi); px, py = 5.0, 5.0
        else:
            nx = px + cos(th); ny = py + sin(th)
            cx = floor(nx + 0.5); cy = floor(ny + 0.5)
            ok = 0 <= cx < W and 0 <= cy < H and flat[cx * H + cy]
            if not ok:
                for _ in range(20):
                    th = th + pi + unif(-half, half)
                    nx = px + cos(th); ny = py + sin(th)
                    cx = floor(nx + 0.5); cy = floor(ny + 0.5)
                    if 0 <= cx < W and 0 <= cy < H and flat[cx * H + cy]:
                        ok = True
                        break
            if ok:
                px, py = nx, ny; cur = cx * H + cy
            left -= 1
        out[t] = cur
    return np.array(out, dtype=np.int64), np.array(rflag, dtype=np.int8), n_batt


def floor_map(fig_ax, f, values=None, cmap="Blues", vmin=0, vmax=1, title=""):
    """床の図：values（W×H）を色で、入れないマスを黒で"""
    ax = fig_ax
    img = np.full((H, W), np.nan)
    if values is not None:
        img = values.T.astype(float).copy()
    im = ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=(-0.5, W - 0.5, -0.5, H - 0.5),
                   interpolation="nearest")
    blk = np.ma.masked_where(~f["block"].T, np.ones((H, W)))
    ax.imshow(blk, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=(-0.5, W - 0.5, -0.5, H - 0.5),
              interpolation="nearest")
    ax.plot(DOCK[0], DOCK[1], marker="s", color=ORANGE, ms=5)
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(-0.5, H - 0.5)
    ax.set_xticks([0, 50, 100, 150, 199]); ax.set_yticks([0, 50, 99])
    ax.set_title(title, fontsize=11)
    return im


SOURCE = "架空の事務所の床と自動で床を掃く機械（作成者が置いた決まりで乱数から作成。場の種1761、場面の種{seed}）"
