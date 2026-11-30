"""共通：フォント・保存先"""
from pathlib import Path
import logging, warnings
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




# ---- 企画79「伸びの頭打ちの落とし穴」の共通の場（KBRIEF_ALL.md の決まりどおり） ----
import math
import numpy as np
from scipy.optimize import curve_fit

FIELD_SEED = 1737      # 共通の場の種（企画の最初の記事番号）
CEIL = 200_000         # 天井
N_MONTH = 60           # 1〜60か月目
P_OUT = 0.01           # 外から来る割合
P_NEI = 0.25           # 使う人の割合に比例してまわりから来る割合
K_UPPER = 10_000_000   # 当てはめの天井の上限


def season_factor(t, amp=0.15, shift=3):
    """季節（場面8だけ）：1＋amp×sin(2π(t−shift)/12)"""
    return 1.0 + amp * math.sin(2 * math.pi * (t - shift) / 12)


def expected_path(ceil=CEIL, p_out=P_OUT, p_nei=P_NEI, n=N_MONTH, start=1, season=None):
    """期待値どおりに動いたときの道（乱数を使わない）。返すもの：新規・外・まわり・累積（1〜n か月目、0始まりの配列）"""
    new, out, nei, cum = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    c = 0.0
    for i in range(n):
        t = i + 1
        if t >= start:
            f = season(t) if season else 1.0
            o = p_out * (ceil - c) * f
            b = p_nei * c / ceil * (ceil - c) * f
            out[i], nei[i] = o, b
            new[i] = o + b
            c += new[i]
        cum[i] = c
    return {"new": new, "out": out, "nei": nei, "cum": cum}


def draw_month(rng, c, ceil=CEIL, p_out=P_OUT, p_nei=P_NEI, f=1.0):
    """1か月分：外から→まわりから の順にポアソン分布で引く。残りを超えたら、まわり→外の順に削る"""
    rem = ceil - c
    o = int(rng.poisson(p_out * rem * f))
    b = int(rng.poisson(p_nei * c / ceil * rem * f))
    if o + b > rem:
        b = max(rem - o, 0)
        if o > rem:
            o = rem
    return o, b


def sim_path(rng, ceil=CEIL, p_out=P_OUT, p_nei=P_NEI, n=N_MONTH, season=None):
    """乱数の道1本（1か月目から順に引く）。返すもの：新規・外・まわり・累積（整数）"""
    out, nei, cum = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    c = 0
    for i in range(n):
        f = season(i + 1) if season else 1.0
        o, b = draw_month(rng, c, ceil, p_out, p_nei, f)
        out[i], nei[i] = o, b
        c += o + b
        cum[i] = c
    return {"new": out + nei, "out": out, "nei": nei, "cum": cum}


def make_field():
    """共通の場（種1737）：本文と図で例として見せる1回の道"""
    return sim_path(np.random.default_rng(FIELD_SEED))


def logistic(t, K, k, t0):
    return K / (1.0 + np.exp(-k * (t - t0)))


def fit_s(cum, K_fixed=None):
    """S字の当てはめ（1〜m か月目の累積）。重みなしの最小二乗、bounds 付き（trf 法）、maxfev=20000。
    初期値 K＝最後の累積の2倍、k＝0.3、t0＝最後の月の番号。K は最後の累積以上 10,000,000 以下、k は 0.000001 以上。
    返すもの：dict(K, k, t0, status)。status は ok・upper（K が上限の99.9%以上）・fail（止まった）"""
    cum = np.asarray(cum, dtype=float)
    m = cum.size
    t = np.arange(1, m + 1, dtype=float)
    last = cum[-1]
    try:
        if K_fixed is None:
            p, _ = curve_fit(logistic, t, cum, p0=[2 * last, 0.3, float(m)],
                             bounds=([last, 1e-6, -np.inf], [K_UPPER, np.inf, np.inf]), maxfev=20000)
            K, k, t0 = p
        else:
            g = lambda tt, k, t0: logistic(tt, K_fixed, k, t0)
            p, _ = curve_fit(g, t, cum, p0=[0.3, float(m)], bounds=([1e-6, -np.inf], [np.inf, np.inf]), maxfev=20000)
            K, (k, t0) = float(K_fixed), p
    except Exception:
        return {"K": float("nan"), "k": float("nan"), "t0": float("nan"), "status": "fail"}
    st = "upper" if (K_fixed is None and K >= 0.999 * K_UPPER) else "ok"
    return {"K": float(K), "k": float(k), "t0": float(t0), "status": st}


def qpt(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    return s[max(int(math.ceil(q * s.size - 1e-9)) - 1, 0)]


def field_check():
    """共通の場の確かめの値（KBRIEF_ALL.md）。合わなければ止まる"""
    e = expected_path()
    pk = int(np.argmax(e["new"]))
    first = lambda p: int(np.argmax(e["cum"] >= p * CEIL)) + 1
    f = make_field()
    fpk = int(np.argmax(f["new"]))
    chk = {
        "expected_peak_month": pk + 1, "expected_peak_new": int(round(e["new"][pk])),
        "expected_cum_at_peak": int(round(e["cum"][pk])), "expected_cum_m13": int(round(e["cum"][12])),
        "expected_month_10pct": first(0.10), "expected_month_50pct": first(0.50), "expected_month_90pct": first(0.90),
        "expected_month_95pct": first(0.95), "expected_month_99pct": first(0.99),
        "expected_cum_m24": int(round(e["cum"][23])), "expected_cum_m36": int(round(e["cum"][35])),
        "field_new_m1": int(f["new"][0]), "field_peak_month": fpk + 1, "field_peak_new": int(f["new"][fpk]),
        "field_cum_m24": int(f["cum"][23]), "field_cum_m36": int(f["cum"][35]), "field_cum_m60": int(f["cum"][59]),
    }
    want = {"expected_peak_month": 14, "expected_peak_new": 13496, "expected_cum_at_peak": 105107,
            "expected_cum_m13": 91611, "expected_month_10pct": 6, "expected_month_50pct": 14,
            "expected_month_90pct": 22, "expected_month_95pct": 24, "expected_month_99pct": 30,
            "expected_cum_m24": 190126, "expected_cum_m36": 199716, "field_new_m1": 2026,
            "field_peak_month": 15, "field_peak_new": 13438, "field_cum_m24": 190376, "field_cum_m36": 199700,
            "field_cum_m60": 200000}
    bad = {k: (chk[k], v) for k, v in want.items() if chk[k] != v}
    if bad:
        raise SystemExit(f"共通の場の確かめの値と合わない: {bad}")
    chk["all_match"] = True
    return chk
