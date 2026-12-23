"""共通：フォント・保存先・地図の文字の置き方の共通の場（場の種3117）"""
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


# ---------------- 共通の場（場の種3117） ----------------
# 100×100の架空の図に点を置き、点のまわりの決まった位置に、名前の四角を1本ずつ重ならないように入れる。
# 長さの単位は図の1辺の100分の1。名前どうしの辺がちょうど触れるのは重なりに数えない。
FIELD_SEED = 3117
RUNS = 500                               # 図の枚数
SIZE = 100.0                             # 図の1辺
N_MAX = 300                              # 1枚に用意する点の数（100個の図は初めの100個、200個の図は初めの200個を使う）
W, H = 8.0, 2.0                          # 名前の四角の幅と高さ
GAP = 0.5                                # 点と名前のすき間（縦・横とも）
CLUSTERS, SPREAD = 8, 7.0                # かたまりの数、かたまりの中の散らばり（標準偏差）
MARGIN = 15.0                            # かたまりの真ん中は、図の端からこの幅より内側に置く
# 置ける位置の順：右上・左上・右下・左下・右・左・上・下。向き1か所は初めの1つ、4か所は初めの4つ、8か所は全部
DIRS = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]])

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "even_map1_first3_x": [10.5706, 72.3854, 42.4639],
    "even_map1_first3_y": [37.3014, 51.797, 51.4875],
    "even_mean_xy": [49.9473, 50.0175],
    "cluster_map1_first3_x": [31.6688, 52.9693, 37.6773],
    "cluster_map1_first3_y": [38.5747, 51.5518, 57.6947],
    "cluster_mean_xy": [49.9823, 50.1534],
    "map1_first3_rank": [0.8027, 0.269, 0.7142],
    "even100_map1_first10_pos": [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    "even100_map1_in": 94,
    "even100_all_in": 45592,
    "even100_share_in": 91.184,
    "even200_map1_first10_pos": [2, 0, 0, 0, 0, 0, 1, 0, 0, -1],
    "even200_map1_in": 158,
    "even200_all_in": 78399,
    "even200_share_in": 78.399,
    "even300_map1_first10_pos": [-1, 0, 0, 1, -1, 0, 1, 0, 0, -1],
    "even300_map1_in": 198,
    "even300_all_in": 98634,
    "even300_share_in": 65.756,
    "cluster200_map1_first10_pos": [1, 0, -1, -1, -1, -1, 1, -1, 2, 1],
    "cluster200_map1_in": 86,
    "cluster200_all_in": 52633,
    "cluster200_share_in": 52.633,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=2000):
    """回ごとの値の列 cols の平均から fn で出す値と、回を束にした引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_even(seed=FIELD_SEED, runs=RUNS, n=N_MAX):
    """でたらめに散らばる点 x, y［図×点］"""
    p = np.random.default_rng([seed, 0]).random((runs, n, 2)) * SIZE
    return p[:, :, 0], p[:, :, 1]


def make_cluster(seed=FIELD_SEED, runs=RUNS, n=N_MAX, clusters=CLUSTERS, spread=SPREAD):
    """かたまって散らばる点 x, y。かたまりはどれも同じ割合で選ばれ、真ん中から左右対称の山の形で散る。図の外へ出た点は端で折り返す"""
    c = MARGIN + (SIZE - 2 * MARGIN) * np.random.default_rng([seed, 2]).random((runs, clusters, 2))
    g = np.random.default_rng([seed, 3])
    k = g.integers(0, clusters, (runs, n)); z = g.standard_normal((runs, n, 2))
    p = np.take_along_axis(c, k[:, :, None], 1) + spread * z
    p = np.abs(p); p = SIZE - np.abs(SIZE - p)
    return p[:, :, 0], p[:, :, 1]


def make_rank(seed=FIELD_SEED, runs=RUNS, n=N_MAX):
    """名前を入れる順を決める0〜1の値（小さい順に入れる）"""
    return np.random.default_rng([seed, 1]).random((runs, n))


# ---- 名前を置く ----
def candidates(x, y, w=W, dirs=4, gap=GAP, h=H):
    """置ける位置の四角の左下の角 cx, cy［図×点×位置］"""
    d = DIRS[:dirs]; w = np.broadcast_to(np.asarray(w, float), x.shape)[:, :, None]
    cx = x[:, :, None] + d[:, 0] * (gap + w / 2) - w / 2
    cy = y[:, :, None] + d[:, 1] * (gap + h / 2) - h / 2
    return cx, cy


def inside(cx, cy, w, size=SIZE, h=H):
    """名前の四角が図の中に収まるか"""
    w = np.broadcast_to(np.asarray(w, float), cx.shape[:2])[:, :, None]
    return (cx >= 0) & (cy >= 0) & (cx + w <= size) & (cy + h <= size)


def clear_of_marks(cx, cy, w, x, y, mark, h=H):
    """ほかの点の印（1辺 mark の正方形、真ん中が点）にかからないか。自分の印は見ない"""
    w = np.broadcast_to(np.asarray(w, float), x.shape)[:, :, None]; ok = np.ones(cx.shape, bool); m = mark / 2
    for j in range(x.shape[1]):
        a, b = x[:, j, None, None], y[:, j, None, None]
        hit = (cx < a + m) & (a - m < cx + w) & (cy < b + m) & (b - m < cy + h); hit[:, j] = False
        ok &= ~hit
    return ok


def place(x, y, rank, w=W, dirs=4, how="rank", size=SIZE, gap=GAP, mark=0.0, keep_in=True):
    """名前を1本ずつ入れる。how は rank（rank の小さい順）か fewest（そのとき置ける位置の残りがいちばん少ない点から。同じなら rank の小さい順）。
    選んだ点の置ける位置を順に試し、初めて空いていた位置に置く。一度置いた名前は動かさない。
    返り値 pos［図×点］：置いた位置の番号（0＝右上）。入らなければ −1"""
    R, N = x.shape; r = np.arange(R); w = np.broadcast_to(np.asarray(w, float), (R, N))
    cx, cy = candidates(x, y, w, dirs, gap); w3 = w[:, :, None]
    free = inside(cx, cy, w, size) if keep_in else np.ones(cx.shape, bool)
    if mark:
        free &= clear_of_marks(cx, cy, w, x, y, mark)
    pos = np.full((R, N), -1); order = np.argsort(rank, 1); done = np.zeros((R, N), bool)
    for s in range(N):
        if how == "rank":
            i = order[:, s]
        else:
            c = free.sum(2); i = np.where(done | (c == 0), 99.0, c + rank).argmin(1)
        f = free[r, i] & ~done[r, i][:, None]; has = f.any(1); d = f.argmax(1)
        if how != "rank" and not has.any():
            break
        done[r, i] = True; pos[r[has], i[has]] = d[has]
        bx, by, bw = cx[r, i, d][:, None, None], cy[r, i, d][:, None, None], w[r, i][:, None, None]
        free &= ~((cx < bx + bw) & (bx < cx + w3) & (cy < by + H) & (by < cy + H) & has[:, None, None])
    return pos


def boxes(x, y, pos, w=W, dirs=4, gap=GAP):
    """置いた名前の左下の角 bx, by［図×点］。入らなかった名前は値なし（nan）"""
    cx, cy = candidates(x, y, w, dirs, gap); k = np.maximum(pos, 0)[:, :, None]
    f = lambda c: np.where(pos >= 0, np.take_along_axis(c, k, 2)[:, :, 0], np.nan)
    return f(cx), f(cy)


def share_in(pos, who=None):
    """図ごとの、入った名前の割合（%）。who［図×点］を渡すと、その点の中の割合"""
    a = pos >= 0
    return 100 * a.mean(1) if who is None else 100 * (a & who).sum(1) / who.sum(1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    g = {}; k = make_rank(); E, C = make_even(), make_cluster()
    for t, (x, y) in (("even", E), ("cluster", C)):
        g[t + "_map1_first3_x"] = [float(v) for v in x[0, :3]]; g[t + "_map1_first3_y"] = [float(v) for v in y[0, :3]]
        g[t + "_mean_xy"] = [float(x.mean()), float(y.mean())]
    g["map1_first3_rank"] = [float(v) for v in k[0, :3]]
    for t, (x, y), n in (("even", E, 100), ("even", E, 200), ("even", E, 300), ("cluster", C, 200)):
        p = place(x[:, :n], y[:, :n], k[:, :n]); t = "%s%d_" % (t, n)
        g[t + "map1_first10_pos"] = [int(v) for v in p[0, :10]]; g[t + "map1_in"] = int((p[0] >= 0).sum())
        g[t + "all_in"] = int((p >= 0).sum()); g[t + "share_in"] = float(share_in(p).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
