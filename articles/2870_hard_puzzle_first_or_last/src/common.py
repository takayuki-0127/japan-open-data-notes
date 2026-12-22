"""共通：フォント・保存先・企画173の共通の場（場の種2865）"""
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


# ---------------- 企画173 共通の場（場の種2865） ----------------
# 架空の謎解きの催し。1,000組が、謎を順に1つずつ解く。制限時間は60分。1組は4人で、分かれずに同じ謎に向かう（場面7だけ分かれる）。
FIELD_SEED = 2865
RUNS = 500                     # 催しの回数（同じ置き方を乱数だけ変えてくり返す）
TEAMS = 1000                   # 1回の組の数
MAX_N = 12                     # 乱数を引いておく謎の数
N, MEAN, P = 8, 6.0, 0.9       # 基本の催し：謎8つ、1つの平均6分、解ける割合9割（合計の平均48分）
LIMIT = 60.0                   # 制限時間（分）
SKILL_P = 0.8                  # 腕前が解ける割合に効く大きさ
SKILL_T = 0.2                  # 腕前が時間に効く大きさ
SD_T = 0.5                     # 謎ごとの時間のばらつき（右に長い）
HINT_AT = 10.0                 # 1つの謎に10分かかったらヒントを1つ出す
HINT_MEAN, SD_H = 3.0, 0.5     # ヒントをもらってから解けるまでの平均（分）とばらつき
HINT_CAP = 3                   # 1組が使えるヒントの数の上限

FIELD_EXPECTED = {              # field_check() の値（企画の詳しい決まりの「共通の場の確かめの値」）
    "level": 2.4392,
    "p_mid_team": 0.9198,
    "theta_first3": [-0.4364, -0.7299, -0.9874],
    "time_first3": [2.3037, 4.7137, 4.3622],
    "can_solve_run1_team1": [1, 1, 1, 1, 0, 1, 0, 1],
    "can_solve_total": 3600284,
    "time_mean": 6.0019,
    "hint_time_mean": 3.0011,
    "formula_product": 0.4305,
    "formula_all_no_limit": 0.4951,
    "all_no_limit": 0.4952,
    "all_in_60_total": 226168,
    "all_in_60": 0.4523,
    "all_in_60_run1": 453,
    "solved_mean": 5.2992,
    "hint_all_in_60_total": 361185,
    "hint_all_in_60": 0.7224,
    "hints_total": 662804,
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


def per_run(x):
    """組ごとの値（組 or 組×謎）を、催しごとの平均にする"""
    x = np.asarray(x, float)
    return x.reshape(-1, TEAMS, *x.shape[1:]).mean(axis=1)


def ratio_band(a, b, seed=1):
    """催しごとの値の平均の比 a÷b と、催しを束にした引き直し2,000回の幅（2.5〜97.5%）"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(seed)
    i = g.integers(0, len(a), (2000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return float(a.mean() / b.mean()), float(q_inv(r, .025)), float(q_inv(r, .975))


# ---- 腕前と解ける割合 ----
_X = np.linspace(-8, 8, 3201); _W = np.exp(-_X ** 2 / 2); _W /= _W.sum()   # 腕前の山（左右対称）の刻み


def logistic(x):
    return 1 / (1 + np.exp(-x))


def level(p, skill=SKILL_P):
    """全部の組でならした1つの解ける割合が p になる、式の中の定数（二分法）"""
    if p >= 1:
        return np.inf
    lo, hi = -20.0, 20.0
    for _ in range(80):
        a = (lo + hi) / 2
        lo, hi = (a, hi) if (_W * logistic(a + skill * _X)).sum() < p else (lo, a)
    return (lo + hi) / 2


def p_of(theta, p=P, skill=SKILL_P):
    """腕前 theta の組が、1つの謎を（時間を気にしなければ）自力で解ける割合"""
    return logistic(level(p, skill) + skill * np.asarray(theta, float))


def all_solved_no_limit(n=N, p=P, skill=SKILL_P):
    """時間を気にしないとき、n 個とも自力で解ける組の割合（腕前の山で足し上げた式の値）"""
    return float((_W * p_of(_X, p, skill) ** n).sum())


# ---- 場 ----
def make_field(seed=FIELD_SEED, runs=RUNS):
    """場：組ごとの腕前 theta、組×謎12個の乱数 u（解けるか）・z（時間）・w（ヒントの後の時間）。催し r の組は r×1000〜r×1000＋999 番目"""
    m = runs * TEAMS; g = [np.random.default_rng([seed, k]) for k in range(4)]
    return {"theta": g[0].standard_normal(m), "u": g[1].random((m, MAX_N)),
            "z": g[2].standard_normal((m, MAX_N)), "w": g[3].standard_normal((m, MAX_N))}


def own_time(F, n=N, mean=MEAN, skill=SKILL_T, sd=SD_T):
    """自力で解ける謎にかかる時間（分、組×謎）。全部の組でならした平均が mean。mean は謎ごとの並びでもよい"""
    a = np.exp(-skill * F["theta"] - skill ** 2 / 2)[:, None]
    return np.asarray(mean) * a * np.exp(sd * F["z"][:, :n] - sd ** 2 / 2)


def can_solve(F, n=N, p=P, skill=SKILL_P):
    """自力で解けるか（組×謎）。p は謎ごとの並びでもよい"""
    ps = np.broadcast_to(np.asarray(p, float), (n,)); out = np.ones((len(F["theta"]), n), bool)
    for q in set(ps.tolist()):
        if q < 1:
            j = np.where(ps == q)[0]; out[:, j] = F["u"][:, j] < p_of(F["theta"], q, skill)[:, None]
    return out


def hint_time(F, n=N, mean=HINT_MEAN, skill=SKILL_T, sd=SD_H):
    """ヒントをもらってから解けるまでの時間（分、組×謎）"""
    return mean * np.exp(-skill * F["theta"] - skill ** 2 / 2)[:, None] * np.exp(sd * F["w"][:, :n] - sd ** 2 / 2)


# ---- 順に解く ----
def play(T, S, H=None, hint_at=None, cap=None, limit=LIMIT):
    """謎を順に解く。S が False の謎は、ヒントがなければ終わりまでそこに止まる。
    ヒント：1つの謎に hint_at 分（組ごとの並びでもよい）かかって解けていなければ1つ出し、そこから H 分で解ける（自力の方が早ければその時刻）。
    1つの謎に1つまで、1組に cap まで（None は上限なし）。limit より後の時刻のヒントは数えない。
    返り値：end＝謎ごとの解けた時刻（分、解けなければ inf）、hinted＝その謎でヒントを使ったか、short＝上限を使い切った後に、また hint_at 分かかった組か"""
    m, n = T.shape; t = np.zeros(m); left = np.full(m, np.inf if cap is None else cap, float)
    end = np.empty((m, n)); hinted = np.zeros((m, n), bool); short = np.zeros(m, bool)
    for i in range(n):
        d = np.where(S[:, i], T[:, i], np.inf)
        if hint_at is not None:
            stuck = (d > hint_at) & (t + hint_at <= limit)
            h = stuck & (left > 0); short |= stuck & (left <= 0)
            d = np.where(h, np.minimum(d, hint_at + H[:, i]), d); hinted[:, i] = h; left -= h
        t = t + d; end[:, i] = t
    return {"end": end, "hinted": hinted, "short": short}


def solved(r, limit=LIMIT):
    """時間内に解けた謎の数（組ごと）"""
    return (r["end"] <= limit).sum(axis=1)


def all_done(r, limit=LIMIT):
    """時間内に全部解けたか（組ごと）"""
    return r["end"][:, -1] <= limit


def field_check(raw=False):
    """共通の場の確かめの値（基本の催し：謎8つ・平均6分・9割・60分）"""
    F = make_field(); T, S, H = own_time(F), can_solve(F), hint_time(F)
    a = play(T, S); b = play(T, S, H, HINT_AT, HINT_CAP); k = solved(a)
    g = {"level": level(P), "p_mid_team": float(p_of(0.0)), "theta_first3": F["theta"][:3].tolist(), "time_first3": T[0, :3].tolist(),
         "can_solve_run1_team1": S[0].astype(int).tolist(), "can_solve_total": int(S.sum()), "time_mean": float(T.mean()),
         "hint_time_mean": float(H.mean()), "formula_product": P ** N, "formula_all_no_limit": all_solved_no_limit(),
         "all_no_limit": float(S.all(axis=1).mean()), "all_in_60_total": int(all_done(a).sum()), "all_in_60": float(all_done(a).mean()),
         "all_in_60_run1": int(all_done(a)[:TEAMS].sum()), "solved_mean": float(k.mean()),
         "hint_all_in_60_total": int(all_done(b).sum()), "hint_all_in_60": float(all_done(b).mean()), "hints_total": int(b["hinted"].sum())}
    rd = lambda v: [round_half_up(x, 4) if isinstance(x, float) else x for x in v] if isinstance(v, list) else round_half_up(v, 4) if isinstance(v, float) else v
    return g if raw else {c: rd(v) for c, v in g.items()}


if __name__ == "__main__":
    import json, time, resource
    t0 = time.time(); c0 = time.process_time()
    print(json.dumps(field_check(raw=True), ensure_ascii=False)); got = field_check(); print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1), "cpu", round(time.process_time() - c0, 1),
          "MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
