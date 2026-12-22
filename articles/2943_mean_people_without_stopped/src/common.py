"""共通：フォント・保存先・企画179の共通の場（場の種2937）"""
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


# ---------------- 企画179 共通の場（場の種2937） ----------------
# 架空の講座。1期＝200回分。1回ごとに申し込みの数が決まり、締めの日に下限に届かない回は中止になる。
# 申し込みは30日前から3日前まで受け、締めの日に向けて増える。締めのあとは申し込みを受けず、受けた人の1割が取り消す。
FIELD_SEED = 2937
TERMS = 2000                   # 期の数（同じ場を乱数だけ変えてくり返す）
PER_TERM = 200                 # 1期の講座の回数
MEAN = 10.0                    # 1回の申し込みの見込みの平均（3日前の締めまでに来る人）
SPREAD = 0.3                   # 見込みのばらつき（標準偏差÷平均）
MINIMUM = 8                    # 下限（締めの日にこの人数以上なら開く）
CAPACITY = 20                  # 定員
CANCEL = 0.10                  # 締めのあとに取り消す割合（1人ずつ別々）
OPEN_DAY, CLOSE_DAY, EARLY_DAY = 30, 3, 7      # 受付の初めの日・締めの日・早い締めの日（開く日の何日前か）
TAU = 10.0                     # 締めに向けた増え方（1日前へさかのぼるごとに exp(-1/10) 倍）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first3_rate": [6.6576, 8.9329, 8.0905],
    "first10_apply": [7, 8, 11, 8, 9, 9, 7, 9, 8, 5],
    "first10_early": [6, 5, 7, 5, 7, 5, 4, 5, 6, 4],
    "first10_come": [6, 8, 9, 7, 8, 8, 7, 8, 8, 5],
    "term1_stopped": 58,
    "stopped_total": 123232,
    "apply_total": 4000230,
    "rate_mean": 10.0025,
    "apply_mean": 10.0006,
    "apply_sd": 4.3598,
    "early_mean": 6.49,
    "come_mean_held": 10.7972,
    "stop_pct": 30.808,
    "stop_pct_formula": 30.7601,
    "share_until_7_pct": 64.8974,
    "full_pct": 2.7525,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """期（または講座）ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=2000):
    """期ごとの合計の列 cols から fn（合計どうしの割り算など）で出す値と、期を束にした引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].sum() for x in c])
    return float(fn(*[x.sum() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 申し込みの来方 ----
def day_weights(tau=TAU):
    """30日前・29日前…3日前の、1日ごとの申し込みの割合（合計1）。tau=None なら毎日同じ"""
    d = np.arange(OPEN_DAY, CLOSE_DAY - 1, -1)
    w = np.ones(len(d)) if tau is None else np.exp(-(d - CLOSE_DAY) / tau)
    return d, w / w.sum()


def share_until(day, tau=TAU):
    """day 日前の終わりまでに来る割合"""
    d, w = day_weights(tau)
    return float(w[d >= day].sum())


def make_field(mean=MEAN, spread=SPREAD, seed=FIELD_SEED, terms=TERMS, per=PER_TERM):
    """場を作る。返り値：rate（その回の見込み［期×回］）、apply（3日前の締めまでの申し込みの数［期×回］）。
    mean は数でも、回ごとの並び［200］でもよい"""
    s = (terms, per)
    if spread > 0:
        k = 1 / spread ** 2
        rate = np.random.default_rng([seed, 0]).standard_gamma(k, s) / k * mean
    else:
        rate = np.broadcast_to(np.asarray(mean, float), s).copy()
    return {"rate": rate, "apply": np.random.default_rng([seed, 1]).poisson(rate).astype(np.int32)}


def early_count(apply, day=EARLY_DAY, tau=TAU, seed=FIELD_SEED):
    """day 日前の終わりまでに来ていた申し込みの数（1人ずつ別々に、来る日を割り当てる）"""
    return np.random.default_rng([seed, 2]).binomial(apply, share_until(day, tau)).astype(np.int32)


def come_count(taken, cancel=CANCEL, seed=FIELD_SEED):
    """受けた人のうち、締めのあとに取り消さずに当日来る人の数"""
    return np.random.default_rng([seed, 3]).binomial(taken, 1 - cancel).astype(np.int32)


# ---- 式 ----
def exact_counts(mean=MEAN, spread=SPREAD, top=400):
    """申し込みの数がちょうど n 人になる割合（n＝0〜top）。場の置き方から式で出す"""
    p = np.zeros(top + 1)
    if spread > 0:
        k = 1 / spread ** 2; q = mean / (k + mean); p[0] = (k / (k + mean)) ** k
        for n in range(top):
            p[n + 1] = p[n] * (n + k) / (n + 1) * q
    else:
        p[0] = np.exp(-mean)
        for n in range(top):
            p[n + 1] = p[n] * mean / (n + 1)
    return p


def exact_stop(minimum=MINIMUM, mean=MEAN, spread=SPREAD):
    """申し込みが下限に届かない割合（式）"""
    return float(exact_counts(mean, spread)[:minimum].sum())


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); A = F["apply"]; g = {}
    taken = np.minimum(A, CAPACITY); early = early_count(A); come = come_count(taken); held = A >= MINIMUM
    g["first3_rate"] = [float(x) for x in F["rate"][0, :3]]
    g["first10_apply"] = [int(x) for x in A[0, :10]]
    g["first10_early"] = [int(x) for x in early[0, :10]]
    g["first10_come"] = [int(x) for x in come[0, :10]]
    g["term1_stopped"] = int((~held[0]).sum())
    g["stopped_total"] = int((~held).sum())
    g["apply_total"] = int(A.sum())
    g["rate_mean"] = float(F["rate"].mean())
    g["apply_mean"] = float(A.mean())
    g["apply_sd"] = float(A.std())
    g["early_mean"] = float(early.mean())
    g["come_mean_held"] = float(come[held].mean())
    g["stop_pct"] = float(100 * (~held).mean())
    g["stop_pct_formula"] = 100 * exact_stop()
    g["share_until_7_pct"] = 100 * share_until(EARLY_DAY)
    g["full_pct"] = float(100 * (A >= CAPACITY).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
