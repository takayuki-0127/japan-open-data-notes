"""共通：フォント・保存先・枝模様の共通の場（場の種3441）"""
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
PURPLE, BROWN = "#7b5ea7", "#8a5a3b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3441） ----------------
# マス目の真ん中に粒を1つ置き、外の円から出した粒を上下左右に1マスずつでたらめに歩かせる。
# すでにある粒の上下左右の隣に着いたらくっつき、次の粒を出す。これを決めた数までくり返す。
FIELD_SEED = 3441
SHEETS = 200                  # 模様の枚数
GRAINS = 500                  # 1枚の粒の数（始めの1個を入れる）
OUT_ADD = 5                   # 粒を出す円の半径＝いちばん遠い粒までの半径＋5
BACK_MUL, BACK_ADD = 2, 20    # やり直す円の半径＝いちばん遠い粒までの半径×2＋20
FAR = 32                      # 一度にまとめて進める歩数の上限
BLOCK = 512                   # 乱数を一度に引く回数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "sheet1_grain2_to_6_x": [0, 1, 0, 0, -1],
    "sheet1_grain2_to_6_y": [-1, 0, 1, 2, 1],
    "sheet1_last_xy": [-9, -9],
    "sheet1_steps_2_to_6": [365, 1180, 396, 64, 460],
    "sheet1_radius_500": 37.6431,
    "sheet1_tips_500": 84,
    "mean_radius_125": 16.0987,
    "mean_radius_250": 24.3216,
    "mean_radius_300": 27.0644,
    "mean_radius_500": 35.8854,
    "mean_away_500": 16.9198,
    "mean_tips_250": 43.925,
    "mean_tips_500": 85.055,
    "mean_steps_500": 1854.2983,
    "again_total": 63678,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """値の列 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b, paired=True):
    """平均どうしの割り算 a÷b と幅。同じ模様から出した2つの値は paired=True、別々に育てた模様なら False"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    if paired:
        s = (a - r * b).std(ddof=1) / np.sqrt(len(a))
    else:
        s = np.sqrt(a.var(ddof=1) / len(a) + r * r * b.var(ddof=1) / len(b))
    h = 1.96 * s / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 模様を育てる ----
def steps_left(a, b, slant=False):
    """粒から縦 a・横 b 離れたマスから、その粒の隣に着くまでの、いちばん少ない歩数（粒のマスは −1）"""
    a, b = np.abs(a), np.abs(b)
    d = np.maximum(a - 1, 0) + np.maximum(b - 1, 0) if slant else np.maximum(a + b - 1, 0)
    return np.where(a + b == 0, -1, d)


def _pick_table(p):
    """n 回のうち当たる回数を、0〜1の数1つから決めるための表（1回に当たる割合 p）"""
    from math import comb
    t = np.ones((FAR + 1, FAR + 1))
    for n in range(FAR + 1):
        t[n, :n + 1] = np.cumsum([comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]); t[n, n:] = 1.0
    return t


def grow(seed=FIELD_SEED, sheets=SHEETS, grains=GRAINS, stick=1.0, slant=False, start="dot", right=0.25, size=None,
         out_add=OUT_ADD, back=(BACK_MUL, BACK_ADD), out_fixed=None, redo=False):
    """模様を sheets 枚、同時に育てる。
    start："dot"＝真ん中の1個、"line"＝長さ size（100）の横線（左右の端はつながる）、"open"＝端のある長さ size の横線、
           "ring"＝半径 size（30）の円の内側
    stick：隣に着いたときくっつく割合。くっつかなければ、そこから歩き続ける（redo=True なら出し直す）
    slant：斜めの隣でもくっつくか／right：右へ歩く割合（左は0.5−right、上下は0.25ずつ）
    out_fixed：粒を出す円の半径を変えずに固定するときの半径
    返り値：x・y［枚×粒］（くっついた順）、steps（くっつくまでの歩数。出し直しの前も足す）、again（出し直した回数）、
            top（いちばん遠い粒までの半径。線なら高さ）"""
    size = size or {"dot": 0, "line": 100, "open": 100, "ring": 30}[start]
    words = np.random.default_rng([seed, 0]); luck = np.random.default_rng([seed, 1])
    side = np.random.default_rng([seed, 2]); drift = right != 0.25
    first = 1 if start == "dot" else 0
    X = np.zeros((sheets, grains), np.int32); Y = np.zeros_like(X)
    S = np.zeros((sheets, grains), np.int64); A = np.zeros((sheets, grains), np.int32); T = np.zeros((sheets, grains))
    got = np.full(sheets, first); wrap = size if start == "line" else 0
    if start == "ring":
        half = size + 2
    else:
        guess = 1.6 * grains ** 0.6 + 14 if start == "dot" else grains * 0.15 + 40 if start == "line" else size + 60 + grains * 0.1
        if drift:
            guess *= 1.4
        half = int(back[0] * max(guess, out_fixed or 0) + back[1])
    h, w = (half + 1, size) if wrap else (2 * half + 1, 2 * half + 1)
    oy, ox = (0, 0) if wrap else (half, half)
    left = np.full((h, w), FAR, np.int8)
    # 始めの形
    gy, gx = np.mgrid[0:h, 0:w]; gy = gy - oy; gx = gx - ox
    r0 = 0.0
    if start == "dot":
        left = np.minimum(steps_left(gy, gx, slant), FAR).astype(np.int8)
    elif start == "line":
        left = np.minimum(np.where(gy == 0, -1, gy - 1), FAR).astype(np.int8)
    elif start == "open":
        for c in range(-(size // 2), size - size // 2):
            left = np.minimum(left, np.minimum(steps_left(gy, gx - c, slant), FAR).astype(np.int8))
        r0 = float(size // 2)
    else:
        for a, b in zip(*np.nonzero(gy * gy + gx * gx >= size * size)):
            left = np.minimum(left, np.minimum(steps_left(gy - (a - oy), gx - (b - ox), slant), FAR).astype(np.int8))
    maps = np.repeat(left[None], sheets, 0); flat = maps.reshape(-1); base = np.arange(sheets) * h * w
    m = FAR + 1
    sy, sx = np.mgrid[-m:m + 1, -m:m + 1]; stamp = np.minimum(steps_left(sy, sx, slant), FAR).astype(np.int8)
    top = np.full(sheets, r0)
    x = np.zeros(sheets, np.int64); y = np.zeros(sheets, np.int64)
    walked = np.zeros(sheets, np.int64); again = np.zeros(sheets, np.int64); new = np.ones(sheets, bool)
    alive = np.arange(sheets)
    masks = np.array([(1 << k) - 1 for k in range(FAR + 1)], np.uint64); low32 = np.uint64(32)
    if drift:
        t_side, t_ud = _pick_table(2 * right), _pick_table(0.5)
    blocked = np.zeros(sheets, bool)
    while len(alive):
        W = words.integers(0, 2 ** 64, (BLOCK, sheets), np.uint64)
        V = luck.random((BLOCK, sheets)) if stick < 1 else None
        D = side.random((2, BLOCK, sheets)) if drift else None
        for t in range(BLOCK):
            j = alive; word = W[t, j]
            fresh = new[j]
            xj, yj = x[j], y[j]
            k = flat[base[j] + (yj + oy) * w + xj + ox].astype(np.int64)
            lim = back[0] * np.maximum(top[j], out_fixed or 0) + back[1]        # やり直す円の半径（線なら高さ）
            if start != "ring":                        # 円を越えうる所では、まとめずに1歩ずつにする
                k = np.minimum(k, (lim - (yj if wrap else np.sqrt(xj * xj + yj * yj))).astype(np.int64))
            k = np.maximum(k, 1)
            a = np.bitwise_count(word & masks[k]).astype(np.int64)
            if drift:                                  # a＝k 歩のうち左右へ歩く歩数
                r = (D[0, t, j][:, None] >= t_side[a]).sum(1); u = (D[1, t, j][:, None] >= t_ud[k - a]).sum(1)
                nx, ny = xj + 2 * r - a, yj + 2 * u - (k - a)
            else:                                      # 斜め45度の2つの向きに分けると、別々の±1の和になる
                b = np.bitwise_count((word >> low32) & masks[k]).astype(np.int64)
                nx, ny = xj + a + b - k, yj + a - b
            walked[j] += np.where(fresh, 0, k)
            if fresh.any():                            # 粒を出す。この回は歩かない
                i = np.flatnonzero(fresh); part = word[i].astype(float) / 2.0 ** 64
                if start == "ring":
                    nx[i] = 0; ny[i] = 0
                elif wrap:
                    nx[i] = np.floor(part * size).astype(np.int64); ny[i] = (top[j[i]] + out_add).astype(np.int64)
                else:
                    ro = np.full(len(i), float(out_fixed)) if out_fixed else top[j[i]] + out_add
                    nx[i] = np.floor(ro * np.cos(2 * np.pi * part) + 0.5).astype(np.int64)
                    ny[i] = np.floor(ro * np.sin(2 * np.pi * part) + 0.5).astype(np.int64)
                new[j[i]] = False
            if wrap:
                nx %= size; gone = ny > lim
            elif start == "ring":
                gone = np.zeros(len(j), bool)
            else:
                gone = nx * nx + ny * ny > lim * lim
            if gone.any():
                g = j[gone]; new[g] = True; again[g] += 1; nx[gone] = 0; ny[gone] = 0
                if wrap or start == "open":
                    ny[gone] = 1
            near = flat[base[j] + (ny + oy) * w + nx + ox]
            if stick < 1:                              # 粒のあるマスへは入れず、その1歩はもとのマスに残る
                hit = (near < 0) & ~gone
                nx = np.where(hit, xj, nx); ny = np.where(hit, yj, ny)
                touch = ((near == 0) | hit) & ~gone; ok = touch & (V[t, j] < stick)
                if redo:
                    miss = j[touch & ~ok]; new[miss] = True; again[miss] += 1
            else:
                ok = (near == 0) & ~gone
            x[j] = nx; y[j] = ny
            if ok.any():
                for i in np.flatnonzero(ok):
                    s = j[i]; n = got[s]; px, py = int(nx[i]), int(ny[i])
                    X[s, n] = px; Y[s, n] = py; S[s, n] = walked[s]; A[s, n] = again[s]
                    walked[s] = 0; again[s] = 0; new[s] = True; got[s] = n + 1
                    if wrap:
                        top[s] = max(top[s], py)
                    elif start != "ring":
                        top[s] = max(top[s], np.hypot(px, py))
                    T[s, n] = top[s]
                    if wrap:
                        rows = slice(max(py - m, 0), min(py + m + 1, h)); cut = stamp[rows.start - (py - m):rows.stop - (py - m)]
                        cols = np.arange(px - m, px + m + 1) % size
                        block = maps[s, rows]; block[:, cols] = np.minimum(block[:, cols], cut)
                    else:
                        cy, cx = py + oy, px + ox
                        y0, y1, x0, x1 = max(cy - m, 0), min(cy + m + 1, h), max(cx - m, 0), min(cx + m + 1, w)
                        block = maps[s, y0:y1, x0:x1]
                        np.minimum(block, stamp[y0 - cy + m:y1 - cy + m, x0 - cx + m:x1 - cx + m], out=block)
                    if start != "ring" and back[0] * top[s] + back[1] > half:
                        raise RuntimeError("マス目が足りない")
                    if start == "ring" and px == 0 and py == 0:
                        blocked[s] = True
                alive = alive[(got[alive] < grains) & ~blocked[alive]]
                if not len(alive):
                    break
    return {"x": X, "y": Y, "steps": S, "again": A, "top": T, "got": got}


# ---- 数える ----
def far(f, n):
    """始めの n 個の、いちばん遠い粒までの半径（粒の真ん中から真ん中まで）"""
    return np.hypot(f["x"][:, :n], f["y"][:, :n]).max(1)


def mean_away(f, n):
    """始めの n 個の、真ん中からの距離の平均"""
    return np.hypot(f["x"][:, :n], f["y"][:, :n]).mean(1)


def neighbors(x, y, slant=False, wrap=0):
    """1枚の粒ごとの、隣にある粒の数"""
    x = np.asarray(x, np.int64); y = np.asarray(y, np.int64); big = 1 << 20
    code = lambda a, b: ((a % wrap if wrap else a + 4000) * big + b + 4000)
    have = np.sort(code(x, y)); out = np.zeros(len(x), int)
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) + (((1, 1), (1, -1), (-1, 1), (-1, -1)) if slant else ()):
        c = code(x + a, y + b); i = np.minimum(np.searchsorted(have, c), len(have) - 1); out += have[i] == c
    return out


def tips(f, n, slant=False):
    """枝の先の数：始めの n 個でできた模様の、隣に粒が1つしかない粒の数"""
    return np.array([(neighbors(a[:n], b[:n], slant) == 1).sum() for a, b in zip(f["x"], f["y"])])


def full_radius(n):
    """n 個がすき間なく円く詰まるときの半径（式：√（n÷円周率））"""
    return float(np.sqrt(n / np.pi))


def field_check(f=None):
    """共通の場の確かめの値（丸める前）"""
    f = f or grow()
    out = {"sheet1_grain2_to_6_x": f["x"][0, 1:6].tolist(), "sheet1_grain2_to_6_y": f["y"][0, 1:6].tolist(),
           "sheet1_last_xy": [int(f["x"][0, -1]), int(f["y"][0, -1])], "sheet1_steps_2_to_6": f["steps"][0, 1:6].tolist(),
           "sheet1_radius_500": float(far(f, 500)[0]), "sheet1_tips_500": int(tips(f, 500)[0])}
    for n in (125, 250, 300, 500):
        out[f"mean_radius_{n}"] = float(far(f, n).mean())
    out["mean_away_500"] = float(mean_away(f, 500).mean())
    out["mean_tips_250"], out["mean_tips_500"] = float(tips(f, 250).mean()), float(tips(f, 500).mean())
    out["mean_steps_500"] = float(f["steps"][:, 1:].mean()); out["again_total"] = int(f["again"].sum())
    return out


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}
