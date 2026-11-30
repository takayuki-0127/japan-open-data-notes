"""共通：フォント・保存先・企画79の共通の場（架空の会員制のサービス1つ。天井200,000人・60か月）・S字の当てはめ・分位点"""
from pathlib import Path
import logging, warnings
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


# ---- 企画79の共通の場 ----
FIELD_SEED = 1737      # 共通の場を作る乱数（企画の最初の記事番号）
K = 200_000            # 天井
P_OUT, Q_NEAR = 0.01, 0.25   # 外から来る割合・まわりから来る割合
MONTHS = 60
N_REP = 1000           # 各場面のくり返し
FIELD_EXPECTED = {"exp_peak_month": 14, "exp_peak_new": 13496, "exp_cum_at_peak": 105107, "exp_cum_13": 91611,
                  "exp_reach10": 6, "exp_reach50": 14, "exp_reach90": 22, "exp_reach95": 24, "exp_reach99": 30,
                  "exp_cum24": 190126, "exp_cum36": 199716,
                  "path_new1": 2026, "path_peak_month": 15, "path_peak_new": 13438,
                  "path_cum24": 190376, "path_cum36": 199700, "path_cum60": 200000,
                  "churn_active_peak_month": 24, "churn_active_peak": 154687, "churn_active60": 79927}


def season(t):
    """季節（場面8だけ）：新規の2つの平均に掛ける"""
    return 1 + 0.15 * np.sin(2 * np.pi * (t - 3) / 12)


def expected_path(p=P_OUT, q=Q_NEAR, k=K, months=MONTHS, seasonal=False, start=1):
    """期待値どおりに動いたときの道（乱数を使わない）。返り値：月ごとの新規（外・まわり・合計）と累積（どれも小数のまま）。
    start より前の月は新規0（場面9の遅い層用）"""
    ext = np.zeros(months); nb = np.zeros(months); cum = np.zeros(months)
    c = 0.0
    for i in range(months):
        t = i + 1
        if t >= start:
            m = season(t) if seasonal else 1.0
            ext[i] = p * (k - c) * m
            nb[i] = q * c / k * (k - c) * m
        c += ext[i] + nb[i]
        cum[i] = c
    return {"ext": ext, "near": nb, "new": ext + nb, "cum": cum}


def sim_path(rng, p=P_OUT, q=Q_NEAR, k=K, months=MONTHS, seasonal=False):
    """乱数の道1本。月ごとに 外から来る人数 → まわりから来る人数 の順に、平均を決めたでたらめの人数の分布で引き、残りを超えたらまわり→外の順に削る"""
    ext = np.zeros(months, np.int64); nb = np.zeros(months, np.int64); cum = np.zeros(months, np.int64)
    c = 0
    for i in range(months):
        t = i + 1
        m = season(t) if seasonal else 1.0
        rest = k - c
        e = int(rng.poisson(p * rest * m))
        n = int(rng.poisson(q * c / k * rest * m))
        if e + n > rest:
            n = max(rest - e, 0)
            if e > rest:
                e = rest
        ext[i] = e; nb[i] = n
        c += e + n
        cum[i] = c
    return {"ext": ext, "near": nb, "new": ext + nb, "cum": cum}


def sim_two_layers(rng, months=MONTHS):
    """2つの層（場面9だけ）：月ごとに 早い層の外→早い層のまわり→遅い層の外→遅い層のまわり の順に引く。遅い層は18か月目から"""
    layers = [(120_000, 0.01, 0.35, 1), (80_000, 0.005, 0.20, 18)]
    c = [0, 0]
    new = np.zeros((2, months), np.int64)
    for i in range(months):
        t = i + 1
        for j, (kk, p, q, st) in enumerate(layers):
            if t < st:
                continue
            rest = kk - c[j]
            e = int(rng.poisson(p * rest)); n = int(rng.poisson(q * c[j] / kk * rest))
            if e + n > rest:
                n = max(rest - e, 0)
                if e > rest:
                    e = rest
            new[j, i] = e + n; c[j] += e + n
    return new


def expected_two_layers(months=MONTHS):
    a = expected_path(0.01, 0.35, 120_000, months)
    b = expected_path(0.005, 0.20, 80_000, months, start=18)
    return a["new"], b["new"]


def active_from_new(new, churn=0.02, rng=None):
    """やめる人（場面7だけ）：その月の新規を足した人数を、その月の「使っている人」と数え、そのあと月の終わりに
    使っている人から churn が1人ずつ別々にやめる（次の月はやめたあとの人数から始まる）。
    rng を渡すと二項分布で引き、渡さないと期待値どおり。共通の場の確かめ（24か月目154,687人が山、60か月目79,927人）はこの数え方で出る"""
    a = np.zeros(len(new)); cur = 0
    for i, n in enumerate(new):
        cur = cur + n
        a[i] = cur
        if rng is None:
            cur = cur * (1 - churn)
        else:
            cur = cur - int(rng.binomial(int(cur), churn))
    return a


def make_field():
    """種1737で、1か月目から順に（外→まわり）引いた1回の道"""
    return sim_path(np.random.default_rng(FIELD_SEED))


def reach_month(cum, frac, k=K):
    """累積が天井の frac 以上に初めて届く月（届かなければ None）"""
    idx = np.nonzero(np.asarray(cum) >= frac * k)[0]
    return int(idx[0] + 1) if len(idx) else None


def peak_month(new):
    """新規がいちばん多い月（同じ値なら早い月）"""
    return int(np.argmax(new) + 1)


def first_ge(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    i = int(np.ceil(q * len(s) - 1e-12)) - 1
    v = s[max(i, 0)]
    return v.item() if hasattr(v, "item") else v


def logistic(t, kk, k, t0):
    return kk / (1 + np.exp(-k * (t - t0)))


def fit_logistic(cum, fixed_k=None):
    """S字の当てはめ（重みなしの最小二乗、bounds 付きなので trf 法、maxfev=20000）。
    返り値：(K, k, t0, 状態)。状態は "ok"・"cap"（K が上限の99.9%以上）・"fail"（止まった）"""
    from scipy.optimize import curve_fit
    y = np.asarray(cum, float); t = np.arange(1, len(y) + 1, dtype=float)
    try:
        if fixed_k is None:
            p0 = [2 * y[-1], 0.3, float(len(y))]
            lo = [y[-1], 1e-6, -np.inf]; hi = [1e7, np.inf, np.inf]
            if lo[0] >= p0[0]:
                p0[0] = lo[0] * 1.000001 + 1
            par, _ = curve_fit(logistic, t, y, p0=p0, bounds=(lo, hi), maxfev=20000)
            st = "cap" if par[0] >= 0.999 * 1e7 else "ok"
            return float(par[0]), float(par[1]), float(par[2]), st
        f2 = lambda tt, k, t0: logistic(tt, fixed_k, k, t0)
        par, _ = curve_fit(f2, t, y, p0=[0.3, float(len(y))], bounds=([1e-6, -np.inf], [np.inf, np.inf]), maxfev=20000)
        return float(fixed_k), float(par[0]), float(par[1]), "ok"
    except Exception:
        return None, None, None, "fail"


def check_field():
    """共通の場の確かめの値を、この作りで出して並べる"""
    e = expected_path()
    f = make_field()
    pk = peak_month(e["new"])
    got = {"exp_peak_month": pk, "exp_peak_new": int(round(e["new"][pk - 1])), "exp_cum_at_peak": int(round(e["cum"][pk - 1])),
           "exp_cum_13": int(round(e["cum"][12])),
           "exp_reach10": reach_month(e["cum"], 0.10), "exp_reach50": reach_month(e["cum"], 0.50),
           "exp_reach90": reach_month(e["cum"], 0.90), "exp_reach95": reach_month(e["cum"], 0.95),
           "exp_reach99": reach_month(e["cum"], 0.99),
           "exp_cum24": int(round(e["cum"][23])), "exp_cum36": int(round(e["cum"][35])),
           "path_new1": int(f["new"][0]), "path_peak_month": peak_month(f["new"]),
           "path_peak_new": int(f["new"].max()), "path_cum24": int(f["cum"][23]),
           "path_cum36": int(f["cum"][35]), "path_cum60": int(f["cum"][59])}
    a = active_from_new(e["new"], 0.02)
    got.update({"churn_active_peak_month": int(np.argmax(a) + 1), "churn_active_peak": int(round(a.max())),
                "churn_active60": int(round(a[59]))})
    return {"expected": FIELD_EXPECTED, "got": got,
            "all_match": all(FIELD_EXPECTED[k] == got[k] for k in FIELD_EXPECTED)}
