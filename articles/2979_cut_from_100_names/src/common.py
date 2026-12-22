"""共通：フォント・保存先・受付の窓口の分け方の共通の場（場の種2973）"""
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


# ---------------- 共通の場（場の種2973） ----------------
# 架空の催しの受付。2,500人の名簿（受付番号 0〜2499）のうち2,000人が、開始の120分前から開始までに来る。
# 名簿の読みの頭の音は「行1〜行10」の記号で置き、割合は作成者が決めた架空の値。どの行がどの音かは決めない。
# 時刻は秒。受付を開ける時刻（開始の120分前）を0、開始を7,200とする。
FIELD_SEED = 2973
RUNS = 1000                    # 催しの回数（同じ場を乱数だけ変えてくり返す）
PEOPLE, ROSTER = 2000, 2500    # 来る人・名簿の人
SHARES = np.array([9, 13, 4, 17, 11, 6, 15, 3, 12, 10]) / 100     # 行1〜行10 の割合（架空の名簿）
OPEN_SEC, PEAK_SEC = 7200, 1800      # 受付を開けてから開始まで・そのうち最後の30分
PEAK_SHARE = 0.5               # 最後の30分に来る人の割合（残りの半分は、その前の90分に均して来る）
SVC_MEAN, SVC_LOG_SD = 20.0, 0.5     # 1人の受付の時間の平均（秒）と、対数の幅

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first3_arr": [6.7733, 9.6334, 20.3206],
    "first3_svc": [13.6961, 10.5259, 6.0531],
    "first10_row": [5, 5, 5, 1, 3, 10, 1, 9, 2, 9],
    "first5_num": [824, 1566, 473, 2154, 317],
    "run1_row_counts": [176, 279, 79, 353, 229, 108, 308, 50, 242, 176],
    "run1_digit_counts": [200, 198, 205, 194, 195, 195, 213, 204, 205, 191],
    "arr_mean_min": 75.0403,
    "svc_mean": 20.0075,
    "svc_sd": 10.6658,
    "svc_median": 17.6522,
    "last30_pct": 49.9926,
    "cut6": [1, 1, 2, 2, 3, 4, 4, 5, 5, 6],
    "row10_wait_mean_min": 3.3478,
    "row10_wait_max_min": 27.7436,
    "row10_last_end_min": 27.8117,
    "digit10_wait_mean_min": 1.4554,
    "digit10_wait_max_min": 9.719,
    "digit10_last_end_min": 9.2334,
    "one10_wait_mean_min": 0.8887,
    "one10_wait_max_min": 3.6305,
    "one10_last_end_min": 4.0146,
    "row6_wait_mean_min": 8.3015,
    "row6_wait_max_min": 46.8743,
    "row6_last_end_min": 47.0472,
    "one6_wait_mean_min": 6.3992,
    "one6_wait_max_min": 25.5826,
    "one6_last_end_min": 26.0348,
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


def boot_band(fn, *cols, reps=2000):
    """催しごとの値の列 cols の平均から fn で出す値と、催しを束にした引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def arrival_sec(u, peak_share=PEAK_SHARE):
    """0〜1 の値 u を来る時刻（秒）に直す。peak_share=0.25 なら2時間に均した来方と同じ"""
    a = 1 - peak_share; early = OPEN_SEC - PEAK_SEC
    return np.where(u < a, u / a * early, early + (u - a) / peak_share * PEAK_SEC)


def make_field(seed=FIELD_SEED, runs=RUNS, people=PEOPLE, shares=SHARES, peak_share=PEAK_SHARE,
               svc_mean=SVC_MEAN, svc_log_sd=SVC_LOG_SD, roster=ROSTER):
    """場を作る。どれも［回×来た順の人］。arr 来る時刻、row 行（0〜9）、svc 受付の時間、num 受付番号"""
    s = (runs, people)
    u = np.sort(np.random.default_rng([seed, 0]).random(s), axis=1)
    row = np.searchsorted(np.cumsum(shares)[:-1], np.random.default_rng([seed, 1]).random(s), side="right").astype(np.int8)
    z = np.random.default_rng([seed, 2]).standard_normal(s)
    num = np.argsort(np.random.default_rng([seed, 3]).random((runs, roster)), axis=1)[:, :people].astype(np.int32)
    return {"arr": arrival_sec(u, peak_share), "row": row, "num": num, "u": u,
            "svc": svc_mean * np.exp(svc_log_sd * z - svc_log_sd ** 2 / 2)}


# ---- 区切り（となり合う行をまとめて窓口に割り当てる） ----
def all_cuts(windows, rows=10):
    """行1〜行10 を、並びを変えずに windows 個に区切る全部の区切り。1つの区切り＝行ごとの窓口の番号（0から）"""
    from itertools import combinations
    out = []
    for c in combinations(range(1, rows), windows - 1):
        m = np.zeros(rows, dtype=np.int64)
        for x in c:
            m[x:] += 1
        out.append(m)
    return np.array(out)


def cut_loads(cuts, weights):
    """区切りごとの、窓口に入る割合（または人数）［区切り×窓口］"""
    w = int(cuts.max()) + 1
    return np.stack([((cuts == k) * weights).sum(1) for k in range(w)], axis=1)


def best_cut(windows, weights=SHARES):
    """いちばん多い窓口がいちばん少なくなる区切り。同じなら、いちばん少ない窓口が多い方、それも同じなら先に出る方"""
    cuts = all_cuts(windows); L = np.round(cut_loads(cuts, np.asarray(weights, float)), 9)
    return cuts[np.lexsort((np.arange(len(cuts)), -L.min(1), L.max(1)))[0]]


def cut_text(m):
    """区切りを「行1-2｜行3-4…」の形で書く"""
    m = np.asarray(m); g = [np.flatnonzero(m == k) + 1 for k in range(m.max() + 1)]
    return "｜".join(f"行{a[0]}" if len(a) == 1 else f"行{a[0]}-{a[-1]}" for a in g)


# ---- 受付を流す（どの窓口も、来た順に1人ずつ） ----
def serve_lines(arr, win, svc, windows):
    """窓口ごとに並ぶ。返り値：待ち（秒）［回×人］、窓口ごとの最後の人が終わる時刻［回×窓口］"""
    runs, n = arr.shape; free = np.zeros((runs, windows)); r = np.arange(runs); wait = np.empty((runs, n))
    for i in range(n):
        w = win[:, i]; st = np.maximum(arr[:, i], free[r, w])
        wait[:, i] = st - arr[:, i]; free[r, w] = st + svc[:, i]
    return wait, free


def serve_one(arr, svc, windows):
    """1列に並び、空いた窓口から順に呼ぶ。返り値は serve_lines と同じ"""
    runs, n = arr.shape; free = np.zeros((runs, windows)); r = np.arange(runs); wait = np.empty((runs, n))
    for i in range(n):
        w = free.argmin(1); st = np.maximum(arr[:, i], free[r, w])
        wait[:, i] = st - arr[:, i]; free[r, w] = st + svc[:, i]
    return wait, free


def window_counts(win, windows):
    """窓口ごとの人数［回×窓口］"""
    return np.stack([(win == k).sum(1) for k in range(windows)], axis=1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); g = {}; f = lambda v: [float(x) for x in v]
    g["first3_arr"] = f(F["arr"][0, :3]); g["first3_svc"] = f(F["svc"][0, :3])
    g["first10_row"] = [int(x) + 1 for x in F["row"][0, :10]]
    g["first5_num"] = [int(x) for x in F["num"][0, :5]]
    g["run1_row_counts"] = [int(x) for x in window_counts(F["row"], 10)[0]]
    g["run1_digit_counts"] = [int(x) for x in window_counts(F["num"] % 10, 10)[0]]
    g["arr_mean_min"] = float(F["arr"].mean() / 60); g["svc_mean"] = float(F["svc"].mean())
    g["svc_sd"] = float(F["svc"].std()); g["svc_median"] = float(np.median(F["svc"]))
    g["last30_pct"] = float(100 * (F["arr"] >= OPEN_SEC - PEAK_SEC).mean())
    m6 = best_cut(6); g["cut6"] = [int(x) + 1 for x in m6]
    for name, (w, e) in {"row10": serve_lines(F["arr"], F["row"], F["svc"], 10),
                         "digit10": serve_lines(F["arr"], F["num"] % 10, F["svc"], 10),
                         "one10": serve_one(F["arr"], F["svc"], 10),
                         "row6": serve_lines(F["arr"], m6[F["row"]], F["svc"], 6),
                         "one6": serve_one(F["arr"], F["svc"], 6)}.items():
        g[name + "_wait_mean_min"] = float(w.mean() / 60)
        g[name + "_wait_max_min"] = float(w.max(1).mean() / 60)
        g[name + "_last_end_min"] = float(e.max(1).mean() / 60 - 120)
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
