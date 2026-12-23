"""共通：フォント・保存先・行の折り返しの共通の場（場の種3105）"""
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


# ---------------- 共通の場（場の種3105） ----------------
# 架空の段落20,000本。1本は80語で、語の長さは1〜12字（どの長さも同じ割合）、語と語の間は1字。
# 語の並ぶ順は変えず、行の幅に収まるように行を分ける。余り＝幅−（その行の語の字数の合計＋語の間の数）。
FIELD_SEED = 3105
PARAS = 20000                            # 段落の本数（どの幅・どの決め方でも同じ段落を使う）
WORDS = 80                               # 1本の語の数
WORDS_MAX = 160                          # 引いておく語の数（80語の段落は、160語の段落の頭）
EVEN = (1,) * 12                         # 長さ1〜12字の割合（どれも同じ）
SHORT = (3, 17, 21, 16, 11, 9, 8, 6, 4, 3, 1, 1)   # 確かめ用：短い語が多い割合（%）。平均4.66字
WIDTH = 30                               # 主な行の幅（字）
WIDTHS = (20, 30, 40, 60)
MIDDLE = 40                              # 1語足す場所（40語目の後ろ）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first8_len": [7, 5, 12, 4, 5, 3, 7, 8],
    "first5_added": [9, 1, 6, 2, 2],
    "para1_chars": 514,
    "mean_len": 6.5069,
    "mean_added": 6.4808,
    "w20_front_lines": 36.1427,
    "w20_front_room": 4.2804,
    "w20_front_loose_pct": 34.6308,
    "w20_whole_lines": 36.1428,
    "w20_whole_room": 4.2806,
    "w20_whole_loose_pct": 33.2347,
    "w30_front_para1_room": [4, 8, 5, 6, 1, 2, 0, 2, 0, 6, 1, 0, 9, 8, 2, 2, 6, 2, 9, 10, 10, 8, 18],
    "w30_front_lines": 22.6629,
    "w30_front_room": 4.1106,
    "w30_front_loose_pct": 17.3896,
    "w30_whole_para1_room": [4, 8, 5, 6, 1, 2, 0, 2, 5, 1, 1, 5, 4, 8, 2, 7, 9, 5, 6, 2, 10, 8, 18],
    "w30_whole_lines": 22.6638,
    "w30_whole_room": 4.1124,
    "w30_whole_loose_pct": 11.8793,
    "w40_front_lines": 16.6427,
    "w40_front_room": 4.0777,
    "w40_front_loose_pct": 3.321,
    "w40_whole_lines": 16.6432,
    "w40_whole_room": 4.0802,
    "w40_whole_loose_pct": 1.1462,
    "w60_front_lines": 10.9643,
    "w60_front_room": 4.0619,
    "w60_front_loose_pct": 0.0,
    "w60_whole_lines": 10.9644,
    "w60_whole_room": 4.0636,
    "w60_whole_loose_pct": 0.0,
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


def ratio_band(a, b):
    """段落ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。段落を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ段落での2つの割合の差 a÷b − c÷d と幅。段落ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """段落ごとの値の列 cols の平均から fn で出す値と、段落を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, paras=PARAS, words=WORDS, share=EVEN):
    """語の長さ［段落×語］と、足す1語の長さ［段落］"""
    cut = np.cumsum(share) / np.sum(share)
    pick = lambda u: 1 + np.minimum(np.searchsorted(cut, u, side="right"), len(cut) - 1)
    u = np.random.default_rng([seed, 0]).random((paras, WORDS_MAX))[:, :words]
    v = np.random.default_rng([seed, 1]).random(paras)
    return pick(u).astype(np.int64), pick(v).astype(np.int64)


# ---- 行の分け方（どちらも「その語が行の始まりか」［段落×語］を返す） ----
def wrap_front(L, w=WIDTH):
    """前から詰める：次の語が入る間は同じ行に入れ、入らなければ次の行へ送る"""
    st = np.zeros(L.shape, bool); col = np.full(len(L), w + 1)
    for i in range(L.shape[1]):
        new = col + 1 + L[:, i] > w; st[:, i] = new
        col = np.where(new, L[:, i], col + 1 + L[:, i])
    return st


def whole_table(L, w=WIDTH, power=2, tie="front"):
    """段落全体で決めるための表。best[i]＝i 番の語から行を始めたときの、余りの power 乗の合計のいちばん小さい値
    （最後の行は数えない）、to[i]＝そのときの次の行の始まりの語の番号"""
    N, n = L.shape; c = np.concatenate([np.zeros((N, 1), np.int64), np.cumsum(L + 1, 1)], 1); big = 1e15
    best = np.full((N, n + 1), big); best[:, n] = 0; to = np.zeros((N, n), np.int64)
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, min(n, i + (w + 1) // 2) + 1):
            s = w - (c[:, j] - c[:, i] - 1)
            v = np.where(s < 0, big, (0 if j == n else np.maximum(s, 0).astype(float) ** power) + best[:, j])
            t = (v <= best[:, i]) & (s >= 0) if tie == "front" else v < best[:, i]
            best[:, i] = np.where(t, v, best[:, i]); to[:, i] = np.where(t, j, to[:, i])
    return best, to


def wrap_whole(L, w=WIDTH, power=2, tie="front"):
    """段落全体で決める：最後の行を除く行の、余りの power 乗の合計をいちばん小さくする。
    同点なら前の行に語を多く入れる方（tie="back" なら少なく入れる方）"""
    N, n = L.shape; to = whole_table(L, w, power, tie)[1]
    st = np.zeros((N, n + 1), bool); at = np.zeros(N, np.int64); r = np.arange(N)
    while (at < n).any():
        st[r, at] = True; at = np.where(at < n, to[r, np.minimum(at, n - 1)], n)
    return st[:, :n]


# ---- 行ごとの表 ----
def lines_of(L, st, w=WIDTH):
    """行ごとの余り room と語の数 k［段落×行］（ない行は room が−1、k が0）、行の数 m。最後の行も入っている"""
    N = len(L); g = np.cumsum(st, 1) - 1; m = g[:, -1] + 1; top = int(m.max())
    f = (g + np.arange(N)[:, None] * top).ravel()
    k = np.bincount(f, minlength=N * top).reshape(N, top)
    ch = np.bincount(f, L.ravel(), minlength=N * top).reshape(N, top).astype(np.int64)
    return {"room": np.where(k > 0, w - ch - k + 1, -1), "k": k, "m": m}


def body(T):
    """最後の行を除いた行か［段落×行］"""
    return np.arange(T["k"].shape[1]) < T["m"][:, None] - 1


def loose(T, w=WIDTH, share=0.25, last=False):
    """余りが幅の share 倍を超える行の数と、行の数（段落ごと）。last=True なら最後の行も入れる"""
    b = T["k"] > 0 if last else body(T)
    return ((T["room"] > share * w) & b).sum(1), b.sum(1)


def room_sum(T):
    """最後の行を除いた余りの合計と行の数（段落ごと）"""
    b = body(T); return (T["room"] * b).sum(1), b.sum(1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    L, x = make_field(); g = {"first8_len": L[0, :8].tolist(), "first5_added": x[:5].tolist(),
                              "para1_chars": int(L[0].sum()), "mean_len": float(L.mean()), "mean_added": float(x.mean())}
    for w in WIDTHS:
        for nm, fn in (("front", wrap_front), ("whole", wrap_whole)):
            T = lines_of(L, fn(L, w), w); t = "w%d_%s_" % (w, nm); a, b = loose(T, w); s, _ = room_sum(T)
            if w == WIDTH:
                g[t + "para1_room"] = T["room"][0, :int(T["m"][0])].tolist()
            g[t + "lines"] = float(T["m"].mean()); g[t + "room"] = float(s.sum() / b.sum())
            g[t + "loose_pct"] = float(100 * a.sum() / b.sum())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
