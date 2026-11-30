"""共通：フォント・保存先"""
from pathlib import Path
import logging, warnings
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
                     "figure.dpi": 150, "savefig.bbox": "tight", "svg.hashsalt": "k79"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name, metadata={"Software": None})
    plt.close(fig)


# ---- 企画79「伸びの頭打ちの落とし穴」の共通の場（KBRIEF_ALL.md の決まりどおり） ----
import numpy as np

FIELD_SEED = 1737      # 共通の場の種（企画の最初の記事番号）
CEIL = 200000          # 天井
MONTHS = 60            # 1〜60か月目
P_OUT = 0.01           # 外から来る割合（残りの人に掛ける）
Q_NB = 0.25            # まわりから来る割合（使う人の割合×残りの人に掛ける）
N_RUNS = 1000          # 場面のくり返し
WEEKS = 257            # 週で数える場面：1〜257週


def means(cum, ceil=CEIL, p=P_OUT, q=Q_NB, mult=1.0):
    """前の月までの累積から、外から来る人数・まわりから来る人数の平均"""
    rest = ceil - cum
    return mult * p * rest, mult * q * cum / ceil * rest


def season_mult(t):
    """季節（場面8だけ）：1＋0.15×sin(2π(t−3)/12)"""
    return 1.0 + 0.15 * np.sin(2 * np.pi * (t - 3) / 12)


def expected_path(n=MONTHS, ceil=CEIL, p=P_OUT, q=Q_NB, scale=1.0, season=False):
    """期待値どおりに動いたときの道（乱数なし、丸めない）。scale は週で数えるとき 7/30。
    返すもの：新規・外から・まわりから・累積（いずれも長さ n、添字0が1か月目）"""
    cum = 0.0
    new, ext, nb, cs = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        m = scale * (season_mult(i + 1) if season else 1.0)
        a, b = means(cum, ceil, p, q, m)
        ext[i], nb[i] = a, b
        new[i] = a + b
        cum += new[i]
        cs[i] = cum
    return {"new": new, "ext": ext, "nb": nb, "cum": cs}


def random_path(rng, n=MONTHS, ceil=CEIL, p=P_OUT, q=Q_NB, scale=1.0, season=False):
    """乱数の道：月ごとに 外から→まわりから の順にポアソン分布で引く。
    合計が残りを超えたら、まわりから来る人数を削り、それでも超えれば外から来る人数も削る"""
    cum = 0
    new = np.zeros(n, np.int64); ext = np.zeros(n, np.int64); nb = np.zeros(n, np.int64); cs = np.zeros(n, np.int64)
    for i in range(n):
        m = scale * (season_mult(i + 1) if season else 1.0)
        a, b = means(cum, ceil, p, q, m)
        e = int(rng.poisson(a)); g = int(rng.poisson(b))
        rest = ceil - cum
        if e + g > rest:
            g = max(rest - e, 0)
            e = min(e, rest)
        ext[i], nb[i] = e, g
        new[i] = e + g
        cum += e + g
        cs[i] = cum
    return {"new": new, "ext": ext, "nb": nb, "cum": cs}


def make_field():
    """共通の場（種1737）：本文と図で見せる1回の道"""
    return random_path(np.random.default_rng(FIELD_SEED))


def make_runs(seed, n_runs=N_RUNS, **kw):
    """場面の乱数：記事番号の種の生成器1つから、同じ作り方の道を n_runs 回、1本ずつ続けて作る"""
    rng = np.random.default_rng(seed)
    return [random_path(rng, **kw) for _ in range(n_runs)]


def logistic(t, K, k, t0):
    return K / (1.0 + np.exp(-k * (t - t0)))


def fit_logistic(cum, n_use, K_fixed=None):
    """1〜n_use か月目の累積に N(t)＝K÷(1＋exp(−k(t−t0))) を重みなしの最小二乗で当てはめる。
    初期値 K＝最後の累積の2倍、k＝0.3、t0＝最後の月の番号。K は最後の累積以上10,000,000以下、k は0.000001以上。
    K_fixed を渡すと K を固定して k と t0 だけを当てはめる（場面10）。
    返すもの：(K, k, t0, 張りついたか) 、止まったときは None"""
    from scipy.optimize import curve_fit
    t = np.arange(1, n_use + 1, dtype=float)
    y = np.asarray(cum[:n_use], dtype=float)
    last = y[-1]
    try:
        if K_fixed is None:
            p0 = [2 * last, 0.3, float(n_use)]
            lo, hi = [last, 1e-6, -np.inf], [1e7, np.inf, np.inf]
            if lo[0] >= hi[0]:
                hi[0] = lo[0] * (1 + 1e-9)
            par, _ = curve_fit(logistic, t, y, p0=p0, bounds=(lo, hi), maxfev=20000)
            K, k, t0 = par
            return K, k, t0, bool(K >= 0.999 * 1e7)
        f = lambda tt, k, t0: logistic(tt, K_fixed, k, t0)
        par, _ = curve_fit(f, t, y, p0=[0.3, float(n_use)], bounds=([1e-6, -np.inf], [np.inf, np.inf]), maxfev=20000)
        return float(K_fixed), par[0], par[1], False
    except Exception:
        return None


def quantile_step(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    i = int(np.ceil(q * s.size - 1e-9)) - 1
    return s[max(i, 0)]


def first_month_reach(cum, share, ceil=CEIL):
    """累積が天井の share 以上に初めて届く月（1始まり）"""
    idx = np.nonzero(np.asarray(cum) >= share * ceil - 1e-9)[0]
    return int(idx[0] + 1) if idx.size else None


def peak_index(new):
    """新規の山：いちばん多い月（同じ値なら早い方。1始まり）"""
    return int(np.argmax(np.asarray(new)) + 1)


def field_check():
    """共通の場の確かめの値（KBRIEF_ALL.md）が出るかを確かめる。合わなければ止める"""
    ex = expected_path()
    f = make_field()
    pk = peak_index(ex["new"])
    got = {
        "expected_peak_month": pk, "expected_peak_new": int(round(ex["new"][pk - 1])),
        "expected_cum_at_peak": int(round(ex["cum"][pk - 1])), "expected_cum_before_peak": int(round(ex["cum"][pk - 2])),
        "expected_reach_10_50_90_95_99": [first_month_reach(ex["cum"], s) for s in (0.1, 0.5, 0.9, 0.95, 0.99)],
        "expected_cum_24": int(round(ex["cum"][23])), "expected_cum_36": int(round(ex["cum"][35])),
        "field_new_1": int(f["new"][0]), "field_peak_month": peak_index(f["new"]),
        "field_peak_new": int(f["new"].max()), "field_cum_24": int(f["cum"][23]),
        "field_cum_36": int(f["cum"][35]), "field_cum_60": int(f["cum"][59]),
    }
    want = {
        "expected_peak_month": 14, "expected_peak_new": 13496, "expected_cum_at_peak": 105107,
        "expected_cum_before_peak": 91611, "expected_reach_10_50_90_95_99": [6, 14, 22, 24, 30],
        "expected_cum_24": 190126, "expected_cum_36": 199716,
        "field_new_1": 2026, "field_peak_month": 15, "field_peak_new": 13438, "field_cum_24": 190376,
        "field_cum_36": 199700, "field_cum_60": 200000,
    }
    for key in want:
        if got[key] != want[key]:
            raise SystemExit(f"共通の場の確かめの値と合わない: {key} {got[key]} != {want[key]}")
    return {"got": got, "match": True}
