"""共通：フォント・保存先・企画176の共通の場（場の種2901）"""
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


# ---------------- 企画176 共通の場（場の種2901） ----------------
# 架空の催しの物販。品10種（品A〜品J）、並ぶ人3,000人（記号だけ）。列の前から1人ずつ、欲しい品を欲しい数だけ買う。
# 買える数＝「欲しい数」「1品の上限」「残りの数」のいちばん小さいもの。残りが足りなければ残りだけ買う。
FIELD_SEED = 2901
RUNS = 500                     # 催しの回数（同じ場を乱数だけ変えてくり返す）
PEOPLE = 3000                  # 1回に並ぶ人
ITEMS = "ABCDEFGHIJ"
STOCK = np.array([100, 200, 300, 400, 500, 700, 900, 1200, 1600, 2000])      # 品ごとの数（合計7,900）
WEIGHT = np.array([5, 6, 7, 8, 9, 10, 11, 13, 14, 17])                       # 欲しがられやすさ（合計100）
KIND_P = (.30, .28, .20, .13, .09)                       # 欲しい品の数 1〜5種の割合（平均2.43種）
HEAVY_P = 0.10                                           # 多く欲しい人の割合
HEAVY_QTY = 8                                            # 多く欲しい人が、欲しい品ごとに欲しい数
QTY_P = (57 / 90, 21 / 90, 8 / 90, 3 / 90, 1 / 90)       # ほかの人が、欲しい品ごとに欲しい数 1〜5個の割合
BASE_LIMIT = 3                                           # 場面で書かないときの上限（1つの品につき1人3個まで）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first5_kinds": [2, 2, 4, 2, 5],
    "first3_want": ['0001000010', '0000030002', '0020001130'],
    "first3_order": ['ID', 'JF', 'HGIC'],
    "heavy_people": 149647,
    "kinds_mean": 2.4309,
    "qty_mean": 2.1978,
    "want_units": 8013865,
    "want_people_by_item": [399.146, 472.13, 541.872, 612.818, 677.816, 745.814, 804.208, 924.384, 979.346, 1135.222],
    "none_any_run1": 1878,
    "none_any_mean": 1920.078,
    "none_all_mean": 1073.84,
    "none_units_mean": 7900.0,
    "none_soldout_run1": [477, 698, 628, 797, 937, 1291, 1399, 1924, 2329, 2281],
    "none_soldout_items_mean": 10.0,
    "lim5_any_run1": 2201,
    "lim5_any_mean": 2221.0,
    "lim5_all_mean": 1119.074,
    "lim5_units_mean": 7899.896,
    "lim5_soldout_run1": [498, 775, 793, 944, 1125, 1476, 1713, 2187, 2711, 2658],
    "lim5_soldout_items_mean": 9.996,
    "lim3_any_run1": 2487,
    "lim3_any_mean": 2473.958,
    "lim3_all_mean": 1164.214,
    "lim3_units_mean": 7761.404,
    "lim3_soldout_run1": [530, 867, 989, 1122, 1328, 1721, 2021, 2490, 0, 0],
    "lim3_soldout_items_mean": 8.62,
    "lim1_any_run1": 2810,
    "lim1_any_mean": 2814.38,
    "lim1_all_mean": 769.744,
    "lim1_units_mean": 6042.826,
    "lim1_soldout_run1": [687, 1448, 1606, 1901, 2290, 2876, 0, 0, 0, 0],
    "lim1_soldout_items_mean": 5.98,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """催しごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """平均の比 a÷b と、催しを束にした引き直し2,000回の幅（2.5〜97.5%、引き直しの種1）"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (2000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return float(a.mean() / b.mean()), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 並ぶ人 ----
def pick(u, p):
    """一様乱数 u を、割合 p の区切りで 1, 2, 3… に直す"""
    return (1 + np.searchsorted(np.cumsum(p)[:-1], u, side="right")).astype(np.uint8)


def make_field(seed=FIELD_SEED, runs=RUNS, people=PEOPLE, heavy_p=HEAVY_P, heavy_qty=HEAVY_QTY):
    """場を作る。返り値：want（欲しい数［回×人×品］、欲しくない品は0）、rank（欲しい順［回×人×品］、0がいちばん欲しい品）、
    kinds（欲しい品の数）、heavy（多く欲しい人か）。人の並びが列の順（0番目が先頭）"""
    n = runs * people
    kinds = pick(np.random.default_rng([seed, 0]).random(n), KIND_P)
    e = np.random.default_rng([seed, 1]).standard_exponential((n, 10), dtype=np.float32) / WEIGHT.astype(np.float32)
    order = np.argsort(e, axis=1, kind="stable").astype(np.uint8); del e      # 小さい順＝欲しい順（欲しがられやすい品ほど前に来やすい）
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(10, dtype=np.uint8), order.shape), 1); del order
    heavy = np.random.default_rng([seed, 2]).random(n) < heavy_p
    want = pick(np.random.default_rng([seed, 3]).random((n, 10), dtype=np.float32), QTY_P)
    want[heavy] = heavy_qty
    want[rank >= kinds[:, None]] = 0
    s = (runs, people)
    return {"want": want.reshape(s + (10,)), "rank": rank.reshape(s + (10,)), "kinds": kinds.reshape(s), "heavy": heavy.reshape(s)}


# ---- 買い方 ----
def sell(ask, stock=STOCK):
    """1つの品ごとに、列の前から ask［回×人×品］だけ渡す（残りが足りなければ残りだけ）。返り値：買えた数［回×人×品］"""
    out = np.empty(ask.shape, np.uint8)
    for i in range(ask.shape[2]):
        a = ask[:, :, i].astype(np.int32); before = np.cumsum(a, 1) - a
        out[:, :, i] = np.clip(stock[i] - before, 0, a)
    return out


def buy(want, limit=None, stock=STOCK):
    """1つの品につき1人 limit 個まで（None なら上限なし。人ごとの上限の並び［人］でもよい）"""
    if limit is None:
        return sell(want, stock)
    lim = np.asarray(limit, np.uint8)
    return sell(np.minimum(want, lim[None, :, None] if lim.ndim else lim), stock)


def buy_total(want, rank, total, stock=STOCK):
    """10種の合計で1人 total 個まで。欲しい順に、欲しい数だけ買う"""
    R, N, M = want.shape; left = np.tile(np.asarray(stock, np.int32), (R, 1)); out = np.zeros_like(want)
    r = np.arange(R); order = np.argsort(rank, axis=2, kind="stable")[:, :, :5]
    for n in range(N):
        room = np.full(R, total, np.int32)
        for k in range(5):
            i = order[:, n, k]; b = np.minimum(np.minimum(want[r, n, i], room), left[r, i])
            out[r, n, i] = b; left[r, i] -= b; room -= b
    return out


# ---- 数え方 ----
def got_any(got):
    """何か1つでも買えたか［回×人］"""
    return got.any(2)


def got_all(want, got):
    """欲しい品を全部、欲しい数だけ買えたか［回×人］"""
    return (want == got).all(2)


def sold_out_at(got, stock=STOCK):
    """品ごとの、最後の1個が売れた人の列の番号（1始まり）［回×品］。売り切れなければ 0"""
    c = np.cumsum(got, 1, dtype=np.int32); full = c[:, -1] >= np.asarray(stock)
    return np.where(full, (c < np.asarray(stock)).sum(1) + 1, 0)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); W = F["want"]; g = {}
    g["first5_kinds"] = [int(x) for x in F["kinds"][0, :5]]
    g["first3_want"] = ["".join(str(int(x)) for x in W[0, n]) for n in range(3)]
    g["first3_order"] = ["".join(ITEMS[i] for i in np.argsort(F["rank"][0, n], kind="stable")[:F["kinds"][0, n]]) for n in range(3)]
    g["heavy_people"] = int(F["heavy"].sum()); g["kinds_mean"] = float(F["kinds"].mean()); g["qty_mean"] = float(W[W > 0].mean())
    g["want_units"] = int(W.sum(dtype=np.int64)); g["want_people_by_item"] = [float(x) for x in (W > 0).sum(1).mean(0)]
    for name, L in (("none", None), ("lim5", 5), ("lim3", 3), ("lim1", 1)):
        b = buy(W, L); s = sold_out_at(b); a = got_any(b)
        g[f"{name}_any_run1"] = int(a[0].sum()); g[f"{name}_any_mean"] = float(a.sum(1).mean())
        g[f"{name}_all_mean"] = float(got_all(W, b).sum(1).mean()); g[f"{name}_units_mean"] = float(b.sum((1, 2)).mean())
        g[f"{name}_soldout_run1"] = [int(x) for x in s[0]]; g[f"{name}_soldout_items_mean"] = float((s > 0).sum(1).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
