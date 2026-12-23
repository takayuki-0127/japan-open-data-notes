"""共通：フォント・保存先・群れの動きの共通の場（場の種3369）"""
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


# ---------------- 共通の場（場の種3369） ----------------
# 端がつながった架空の広場に点を置き、1刻みごとに、近くの仲間（自分も入れる）の向きの平均へ向きを合わせ、
# 向きのぶれを足してから、その向きへ進ませる。全部の点を同時に動かす。
FIELD_SEED = 3369
RUNS = 100                               # くり返し（始めの置き場所と向き・ぶれを変えた回）の数
POINTS_MAX = 200                         # 1回に引いておく点の数（100個の場は、200個の場の頭の100個）
POINTS = 100                             # 主な点の数
SIDE = 7.0                               # 広場の1辺
SIGHT = 1.0                              # 見る範囲（この距離以下の仲間を見る）
STEP = 0.1                               # 1刻みに進む距離
STEPS = 600                              # 刻みの数
TAIL = 300                               # そろい具合を平均する、後ろの刻みの数
FINE = 4096.0                            # 向きの縦横の成分を丸める細かさ（足す順で答えが動かないようにするため）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first3_x": [2.3807, 2.0452, 5.4047],
    "run1_first3_heading_deg": [179.6131, 236.7769, 321.6904],
    "run1_first3_noise_base": [-0.2593, -0.4074, 0.369],
    "p100_noise4_run1_step1": 0.0601,
    "p100_noise4_run1_order": 0.6474,
    "p100_noise4_order": 0.622,
    "p100_noise5_run1_step1": 0.0669,
    "p100_noise5_run1_order": 0.3791,
    "p100_noise5_order": 0.4241,
    "p50_noise5_run1_step1": 0.076,
    "p50_noise5_run1_order": 0.2924,
    "p50_noise5_order": 0.3222,
    "random_order_50": 0.1255,
    "random_order_100": 0.0887,
    "random_order_200": 0.0627,
    "ceiling_noise4": 0.7568,
    "ceiling_noise5": 0.6366,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols の平均から fn で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_start(run, seed=FIELD_SEED, steps=STEPS):
    """run 回目の、始めの場所（1辺に対する割合）2列・始めの向き（ラジアン）・ぶれのもと［刻み×点］（−0.5〜0.5）"""
    g = np.random.default_rng([seed, run])
    p = g.random((3, POINTS_MAX), dtype=np.float32)
    u = g.random((steps, POINTS_MAX), dtype=np.float32) - np.float32(0.5)
    return p[0], p[1], p[2] * np.float32(2 * np.pi), u


def peaked(u):
    """確かめ用：−0.5〜0.5の均したぶれを、真ん中が多い三角の山の形のぶれに直す（標準偏差は同じ）"""
    return np.sign(u) * (1 - np.sqrt(1 - np.abs(2 * u))) * np.float32(np.sqrt(0.5))


def flock(noise, n=POINTS, side=SIDE, sight=SIGHT, step=STEP, steps=STEPS, runs=RUNS, seed=FIELD_SEED,
          nearest=0, blind=0, apart=0.0, leaders=0, shape="even", same_start=False, mates=False, close=0.0, keep=False):
    """noise＝向きのぶれの幅（端から端が1回りの何割か。1.0ならでたらめ）
    nearest＝k なら、範囲でなく近い順に k 個（と自分）を見る   blind＝後ろの見えない角度（度）
    apart＝この距離より近い仲間がいる点は、向きを合わせずに、その仲間からはなれる向きへ向く
    leaders＝先頭の点の数（はじめの m 個。向き0のまま、ぶれずに進む）
    same_start＝始めの向きを全員0にそろえておく   shape＝"peak" なら真ん中が多い山の形のぶれ
    返す表［回×刻み］：order＝先頭を除く点のそろい具合、lead＝先頭を除く点の向きの平均の、先頭の向き（0）の成分、
    mates＝1個が見ている相手の数の平均（自分は入れない）、close＝その距離より近い組の数。keep なら最後の場所と向きも"""
    f = np.float32; L = f(side); out = {k: np.zeros((runs, steps)) for k in ("order", "lead", "mates", "close")}; end = []
    signed = blind > 0 or apart > 0; self_ = np.arange(n); r2 = f(sight * sight)
    chunk = max(1, min(40, 80000 // n ** 2))         # まとめて計算する回の数（速さだけの話で、答えは変わらない）
    for a in range(0, runs, chunk):
        got = [make_start(r, seed, steps) for r in range(a, min(runs, a + chunk))]; B = len(got); at = slice(a, a + B)
        x, y, h = (np.stack([q[i][:n] for q in got]) for i in range(3)); x = x * L; y = y * L
        u = np.stack([q[3][:, :n] for q in got], 1); u = (peaked(u) if shape == "peak" else u) * f(2 * np.pi * noise)
        h = h * 0 if same_start else h; h[:, :leaders] = 0; dx, dy, w = (np.empty((B, n, n), f) for _ in range(3))
        for t in range(steps):
            c = np.rint(np.cos(h) * f(FINE)); s = np.rint(np.sin(h) * f(FINE))
            np.subtract(x[:, None, :], x[:, :, None], out=dx); np.subtract(y[:, None, :], y[:, :, None], out=dy)
            for d in (dx, dy):                       # 端がつながっているので、近い方の道で測る
                if signed:
                    np.divide(d, L, out=w); np.rint(w, out=w); w *= L; d -= w
                else:
                    np.abs(d, out=d); np.subtract(L, d, out=w); np.minimum(d, w, out=d)
            if signed:
                d2 = dx * dx + dy * dy
            else:
                dx *= dx; dy *= dy; d2 = np.add(dx, dy, out=dx)
            if close > 0:
                out["close"][at, t] = ((d2 < f(close * close)).sum((1, 2)) - n) / 2
            if nearest:
                see = d2 <= np.partition(d2, nearest, axis=2)[:, :, nearest:nearest + 1]
            else:
                see = d2 <= r2
            if blind:
                front = dx * (c / f(FINE))[:, :, None] + dy * (s / f(FINE))[:, :, None]
                see &= front >= f(np.cos(np.pi - np.radians(blind / 2))) * np.sqrt(d2); see[:, self_, self_] = True
            if mates:
                out["mates"][at, t] = see.sum((1, 2)) / n - 1
            m = np.matmul(see.astype(f), np.stack([c, s], 2)); mc, ms = m[..., 0], m[..., 1]
            if apart > 0:
                near = d2 < f(apart * apart); near[:, self_, self_] = False; any_ = near.any(2)
                g = np.where(near, 1 / np.sqrt(np.maximum(d2, f(1e-12))), f(0))
                mc = np.where(any_, -np.rint(dx * g * f(FINE)).sum(2), mc); ms = np.where(any_, -np.rint(dy * g * f(FINE)).sum(2), ms)
            h = np.where((mc == 0) & (ms == 0), h, np.arctan2(ms, mc)) + u[t]
            h[:, :leaders] = 0
            c = np.cos(h); s = np.sin(h); x = np.mod(x + f(step) * c, L); y = np.mod(y + f(step) * s, L)
            c, s = c[:, leaders:].mean(1, dtype=float), s[:, leaders:].mean(1, dtype=float)
            out["order"][at, t] = np.hypot(c, s); out["lead"][at, t] = c
        end += list(zip(x, y, h))
    if keep:
        out["end"] = end
    return out


def tail(v, k=TAIL):
    """回ごとの、後ろの k 刻みの平均"""
    return v[:, -k:].mean(1)


def random_order(n):
    """向きがでたらめな n 個の、そろい具合の平均（式の値）：1÷n×∫(1−J(t)^n)÷t²dt。J は向きを均した波の平均"""
    k = np.cos((np.arange(2000) + 0.5) * np.pi / 2000)
    t = (np.arange(20000) + 0.5) * 0.01; J = np.array([np.cos(z * k).mean() for z in t])
    return float((((1 - J ** n) / t ** 2).sum() * 0.01 + 1 / 200) / n)


def ceiling(noise):
    """全員が同じ1つの向きへ合わせたときの、そろい具合の式の値（点がとても多いとき）：sin(πq)÷(πq)、q はぶれの幅"""
    return float(np.sinc(noise))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    x, y, h, u = make_start(0)
    g = {"run1_first3_x": [float(v) for v in x[:3] * SIDE], "run1_first3_heading_deg": [float(v) for v in np.degrees(h[:3])],
         "run1_first3_noise_base": [float(v) for v in u[0, :3]]}
    for name, q, n in (("p100_noise4_", 0.4, 100), ("p100_noise5_", 0.5, 100), ("p50_noise5_", 0.5, 50)):
        o = flock(q, n)["order"]; v = tail(o)
        g[name + "run1_step1"] = float(o[0, 0]); g[name + "run1_order"] = float(v[0]); g[name + "order"] = float(v.mean())
    for n in (50, 100, 200):
        g["random_order_%d" % n] = random_order(n)
    g["ceiling_noise4"] = ceiling(0.4); g["ceiling_noise5"] = ceiling(0.5)
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
