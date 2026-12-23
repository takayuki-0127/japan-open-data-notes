"""共通：フォント・保存先・色数を減らす絵の共通の場（場の種3213）"""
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
PURPLE = "#7b5ea7"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3213） ----------------
# 架空の絵30枚。128×128マスで、上の77行はなだらかな所、下の51行は細かい所。
# 1マスの色は赤・緑・青の3つの値（0〜1）。色のずれ＝元の色と塗った色の、3つの値の差の2乗の合計の平方根。
FIELD_SEED = 3213
IMAGES = 30                    # 絵の枚数
SIDE = 128                     # 縦横のマスの数
FLAT = 77                      # なだらかな所の行の数（上から）
PATCHES = 150                  # 細かい所の区切りの数
PATCHES_MAX = 400              # 引いておく区切りの数
NOISE = 0.10                   # 細かい所の1マスごとのざらつき（標準偏差）
COLORS = 16                    # 主な色の数
ROUNDS = 30                    # 絵の色から選ぶときの、組み直しの回数
HAND, HAND_MAX = 50, 200       # 手持ちの色の数（50色は200色の頭）
SPREAD = ((0, 1, 7), (1, -1, 3), (1, 0, 5), (1, 1, 1))   # ずれを渡す先（下へ何行・右へ何マス・16分のいくつ）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "img1_top_left": [0.7074, 0.9402, 0.6548],
    "img1_bottom_right": [0.2677, 0.7284, 0.7151],
    "hand1_first": [0.0797, 0.2411, 0.4489],
    "mean_color": [0.4861, 0.463, 0.4905],
    "mean_flat": 0.4673,
    "mean_fine": 0.4989,
    "start1_first5": [1283, 5016, 283, 967, 16228],
    "img1_picked16_first": [0.4061, 0.758, 0.6951],
    "picked16_gap": 0.1035,
    "picked16_spread_gap": 0.1308,
    "equal8_gap": 0.2398,
    "equal64_gap": 0.1237,
    "hand50_img1_first5": [32, 40, 39, 45, 2],
    "hand50_gap": 0.1694,
    "hand200_img1_first5": [32, 166, 196, 189, 61],
    "hand200_gap": 0.1313,
    "picked16_lone_pct": 5.9389,
    "picked16_spread_lone_pct": 23.1075,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def t_of(n):
    """幅を出すときに標準誤差に掛ける数（30枚なら2.045。枚数が多いと1.96に近づく）"""
    z = 1.959964; d = n - 1
    return z + (z ** 3 + z) / (4 * d) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * d * d)


def mean_band(v):
    """絵ごとの値 v の平均と幅（平均±t_of(枚数)×標準偏差÷√枚数）"""
    v = np.asarray(v, float); m = v.mean(); h = t_of(len(v)) * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=2000):
    """絵ごとの値の列 cols の平均から fn で出す値と、絵を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 絵を作る ----
def make_field(seed=FIELD_SEED, images=IMAGES, flat=FLAT, patches=PATCHES, noise=NOISE, span=1.0):
    """絵［枚×行×列×3色］。span は色の幅（0.5 なら真ん中の灰色へ半分寄せる。ざらつきは寄せない）"""
    out = np.empty((images, SIDE, SIDE, 3)); y, x = np.mgrid[0:SIDE, 0:SIDE].astype(float)
    for i in range(images):
        g = np.random.default_rng([seed, 0, i])
        corner = g.random((4, 3)); wave = g.random(3); base = g.random((8, 3))
        spot = g.random((PATCHES_MAX, 2)); kind = g.integers(0, 8, PATCHES_MAX)
        lift = 0.2 * g.random(PATCHES_MAX) - 0.1; z = g.standard_normal((SIDE, SIDE, 3))
        # なだらかな所：四隅の4色を縦横の近さで混ぜ、ゆるい明るさの波（高さ0.05）を足す
        v, u = y[:flat] / max(flat - 1, 1), x[:flat] / (SIDE - 1)
        w = np.stack([(1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u], -1)
        top = w @ corner + 0.05 * np.sin(2 * np.pi * ((1 + wave[0]) * u + (1 + wave[1]) * v + wave[2]))[..., None]
        # 細かい所：いちばん近い点で区切り、区切りごとに8色の1つと明るさの上げ下げを当て、ざらつきを足す
        py, px = flat + spot[:patches, 0] * (SIDE - flat), spot[:patches, 1] * SIDE
        yy, xx = y[flat:] + 0.5, x[flat:] + 0.5
        near = ((yy[..., None] - py) ** 2 + (xx[..., None] - px) ** 2).argmin(-1) if flat < SIDE else np.zeros(yy.shape, int)
        low = base[kind[near]] + lift[near][..., None]
        both = 0.5 + span * (np.concatenate([top, low]) - 0.5); both[flat:] += noise * z[flat:]
        out[i] = np.clip(both, 0, 1)
    return out


def make_hand(seed=FIELD_SEED, images=IMAGES):
    """手持ちの色［枚×200×3色］。絵ごとに別の一覧で、どの色も同じ出やすさ"""
    return np.stack([np.random.default_rng([seed, 1, i]).random((HAND_MAX, 3)) for i in range(images)])


# ---- 色を選ぶ ----
def dist2(px, pal):
    """マス［n×3］と色［k×3］の、色のずれの2乗［n×k］"""
    return np.maximum((px ** 2).sum(1)[:, None] - 2 * px @ pal.T + (pal ** 2).sum(1), 0)


def equal_colors(m):
    """等しく区切る：赤・緑・青をそれぞれ m 段に分け、区切りの真ん中の色（m×m×m 色）"""
    c = (np.arange(m) + 0.5) / m
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)


def start_order(n, i, seed=FIELD_SEED, turn=0):
    """始めの色に使うマスの順（絵 i の n マスのでたらめな順。初めの k 個を使う）"""
    return np.random.default_rng([seed, 2, i, turn]).permutation(n)


def regroup(px, pal, rounds=ROUNDS):
    """マスをいちばん近い色の組に分け、組の平均を新しい色にすることをくり返す（空の組の色はそのまま）"""
    pal = pal.copy(); k = len(pal)
    for _ in range(rounds):
        a = dist2(px, pal).argmin(1); n = np.bincount(a, minlength=k)
        s = np.stack([np.bincount(a, px[:, c], minlength=k) for c in range(3)], 1)
        new = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], pal)
        if np.array_equal(new, pal):
            break
        pal = new
    return pal


def picked_colors(px, k=COLORS, i=0, seed=FIELD_SEED, turn=0, rounds=ROUNDS):
    """絵の色から選ぶ：でたらめに取った k マスの色から始めて regroup"""
    return regroup(px, px[start_order(len(px), i, seed, turn)[:k]], rounds)


def hand_colors(px, hand, k=COLORS):
    """手持ちから選ぶ：ずれの2乗の合計がいちばん小さくなる色を、1色ずつ k 色まで足す。選んだ番号を返す"""
    d = dist2(px, hand); best = np.full(len(px), np.inf); got = []
    for _ in range(k):
        s = np.minimum(d, best[:, None]).sum(0); s[got] = np.inf
        j = int(s.argmin()); got.append(j); best = np.minimum(best, d[:, j])
    return np.array(got)


# ---- 塗る ----
def paint_near(img, pal):
    """近い色で塗る：マスごとにいちばん近い色の番号［行×列］"""
    return dist2(img.reshape(-1, 3), pal).argmin(1).reshape(img.shape[:2])


def paint_spread(imgs, pals, spread=SPREAD, clip=True):
    """ずれを隣へ分ける：左上から右へ順に塗り、残ったずれを右・左下・下・右下へ 7・3・5・1（16分の）ずつ渡す。
    絵の外へ出る分は捨てる。受け取った後の値は0〜1に切ってから、いちばん近い色を選ぶ。
    絵の束［枚×行×列×3］と色の束［枚×k×3］を受け取り、番号［枚×行×列］を返す"""
    v = np.array(imgs, float); N, H, W, _ = v.shape; r = np.arange(N); out = np.zeros((N, H, W), np.int64)
    for y in range(H):
        for x in range(W):
            c = np.clip(v[:, y, x], 0, 1) if clip else v[:, y, x]
            a = ((c[:, None] - pals) ** 2).sum(-1).argmin(1); out[:, y, x] = a; e = c - pals[r, a]
            for dy, dx, s in spread:
                if y + dy < H and 0 <= x + dx < W:
                    v[:, y + dy, x + dx] += e * s / 16
    return out


# ---- 数える ----
def gap(a, b):
    """色のずれ（色の距離）。最後の軸が3色"""
    return np.sqrt(((a - b) ** 2).sum(-1))


def block_mean(img, b):
    """b×b マスごとの色の平均［行÷b×列÷b×3］"""
    h, w = img.shape[0] // b, img.shape[1] // b
    return img[:h * b, :w * b].reshape(h, b, w, b, 3).mean((1, 3))


def same_near(a):
    """上下左右に同じ色が何マスあるか［行×列］"""
    s = np.zeros(a.shape, int); v = a[1:] == a[:-1]; h = a[:, 1:] == a[:, :-1]
    s[1:] += v; s[:-1] += v; s[:, 1:] += h; s[:, :-1] += h
    return s


def lone(a):
    """1マスだけの色か［行×列］（上下左右のどこにも同じ色がない。絵の端は、ある隣だけで見る）"""
    return same_near(a) == 0


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F, H = make_field(), make_hand(); f = lambda v: [float(z) for z in np.ravel(v)]
    g = {"img1_top_left": f(F[0, 0, 0]), "img1_bottom_right": f(F[0, -1, -1]), "hand1_first": f(H[0, 0]),
         "mean_color": f(F.mean((0, 1, 2))), "mean_flat": float(F[:, :FLAT].mean()), "mean_fine": float(F[:, FLAT:].mean())}
    P = np.stack([picked_colors(F[i].reshape(-1, 3), COLORS, i) for i in range(IMAGES)])
    g["start1_first5"] = [int(z) for z in start_order(SIDE * SIDE, 0)[:5]]
    g["img1_picked16_first"] = f(P[0, 0])
    A = np.stack([paint_near(F[i], P[i]) for i in range(IMAGES)]); r = np.arange(IMAGES)[:, None, None]
    D = paint_spread(F, P)
    g["picked16_gap"] = float(gap(F, P[r, A]).mean()); g["picked16_spread_gap"] = float(gap(F, P[r, D]).mean())
    for m in (2, 4):
        e = equal_colors(m); g["equal%d_gap" % m ** 3] = float(np.mean([gap(F[i], e[paint_near(F[i], e)]).mean() for i in range(IMAGES)]))
    for n in (HAND, HAND_MAX):
        v = []
        for i in range(IMAGES):
            j = hand_colors(F[i].reshape(-1, 3), H[i, :n]); p = H[i, j]; v.append(gap(F[i], p[paint_near(F[i], p)]).mean())
            if i == 0:
                g["hand%d_img1_first5" % n] = [int(z) for z in j[:5]]
        g["hand%d_gap" % n] = float(np.mean(v))
    g["picked16_lone_pct"] = float(100 * np.mean([lone(a) for a in A]))
    g["picked16_spread_lone_pct"] = float(100 * np.mean([lone(a) for a in D]))
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
