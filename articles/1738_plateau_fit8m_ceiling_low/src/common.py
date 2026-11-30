"""共通：フォント・保存先・企画79の共通の場（架空の会員制のサービス1つ、天井200,000人、60か月）"""
from pathlib import Path
import json, logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import curve_fit
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight", "svg.hashsalt": "k79",
                     "path.simplify": False})
ROOT = Path(__file__).resolve().parents[1]
DATA, SRC, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name, metadata={"Software": None})
    plt.close(fig)


def _conv(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def dump_json(obj, name):
    (RES / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_conv), encoding="utf-8")


# ---- 企画79の共通の場 ----
FIELD_SEED = 1737        # 共通の場を作る乱数（企画の最初の記事番号）
CAP = 200_000            # 天井
MONTHS = 60              # 1〜60か月目
A_EXT = 0.01             # 外から来る割合（残りの人に対して）
B_IN = 0.25              # まわりから来る割合（使う人の割合に比例）
REPS = 1000              # 各場面のくり返し

FIELD_EXPECTED = {
    # 場（種1737）の道
    "field_new_m1": 2026, "field_peak_month": 15, "field_peak_new": 13438,
    "field_cum_m24": 190376, "field_cum_m36": 199700, "field_cum_m60": 200000,
    # 期待値どおりの道（式）
    "exp_peak_month": 14, "exp_peak_new": 13496, "exp_cum_peak": 105107, "exp_cum_peak_pct": 52.55,
    "exp_cum_m13": 91611, "exp_reach_month": {"10": 6, "50": 14, "90": 22, "95": 24, "99": 30},
    "exp_cum_m24": 190126, "exp_cum_m36": 199716,
    # 場面ごとの式の道の確かめ
    "s1_growth_pct": 58.01, "s1_proj_m24": 94206676, "s1_ratio_m24": 495.5,
    "s5_mom_pct_m2_m3_m4": [123.7, 68.1, 49.6],
    "s7_active_peak_month": 24, "s7_active_peak": 154687, "s7_active_m60": 79927,
    "s9_peak1_month": 12, "s9_peak1_new": 11108, "s9_cum_m17": 109545, "s9_peak2_month": 37, "s9_peak2_new": 4202,
    "s11_inner_share_pct": {"1": 0.0, "3": 35.9, "6": 66.4, "10": 84.8, "14": 92.0, "24": 95.9},
    "s12_week_peak": 55, "s12_week_peak_new": 3155,
}


def gen_path(rng, T=MONTHS, a=A_EXT, b=B_IN, cap=CAP):
    """乱数の道1本。月ごとに 外から来る人数→まわりから来る人数 の順にポアソン分布で引く。
    合計が残りを超えたら、まわりから来る人数を削り、それでも超えれば外から来る人数も削る。
    返り値は 0〜T か月目の配列（0か月目は0）：外から・まわりから・新規・累積"""
    ext = np.zeros(T + 1, np.int64); inn = np.zeros(T + 1, np.int64); cum = np.zeros(T + 1, np.int64)
    for t in range(1, T + 1):
        c = int(cum[t - 1]); rem = cap - c
        e = int(rng.poisson(a * rem))
        i = int(rng.poisson(b * c / cap * rem))
        if e + i > rem:
            i = max(rem - e, 0)
            e = min(e, rem)
        ext[t], inn[t], cum[t] = e, i, c + e + i
    return ext, inn, ext + inn, cum


def make_field():
    """場（種1737）の道"""
    return gen_path(np.random.default_rng(FIELD_SEED))


def expected_path(T=MONTHS, a=A_EXT, b=B_IN, cap=CAP, scale=1.0, start=1):
    """期待値どおりに動いたときの道（乱数を使わない。人数は丸めずに持つ）：外から・新規・累積"""
    ext = np.zeros(T + 1); new = np.zeros(T + 1); cum = np.zeros(T + 1)
    for t in range(1, T + 1):
        if t < start:
            continue
        c = cum[t - 1]; rem = cap - c
        ext[t] = a * rem * scale
        new[t] = ext[t] + b * c / cap * rem * scale
        cum[t] = c + new[t]
    return ext, new, cum


def s_curve(t, K, k, t0):
    return K / (1 + np.exp(-k * (t - t0)))


def fit_s(t, y, K0=None, k0=0.3, t00=None):
    """S字の当てはめ（重みなしの最小二乗、bounds 付き、maxfev=20000）。
    返り値：(K, k, t0, 状態)。状態は ok / upper（K が上限の99.9%以上）/ fail（例外）"""
    t = np.asarray(t, float); y = np.asarray(y, float)
    K0 = 2 * y[-1] if K0 is None else K0
    t00 = t[-1] if t00 is None else t00
    try:
        p, _ = curve_fit(s_curve, t, y, p0=[K0, k0, t00],
                         bounds=([y[-1], 1e-6, -np.inf], [1e7, np.inf, np.inf]), maxfev=20000)
    except Exception:
        return np.nan, np.nan, np.nan, "fail"
    return float(p[0]), float(p[1]), float(p[2]), ("upper" if p[0] >= 0.999 * 1e7 else "ok")


def fit_growth(t, y):
    """伸び率一定の見込み：累積の自然対数に1次の直線（最小二乗）。返り値：(傾き, 切片)"""
    s, c = np.polyfit(np.asarray(t, float), np.log(np.asarray(y, float)), 1)
    return float(s), float(c)


def first_ge(x, q):
    """分位点：小さい順に並べて、累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    k = int(np.ceil(q * len(s) - 1e-9))
    return s[max(k, 1) - 1].item()


def reach_month(cum, share):
    return int(np.argmax(cum >= share * CAP - 1e-9))


def field_check():
    """共通の場の確かめの値を、この作りで出し直す"""
    ext, inn, new, cum = make_field()
    eext, enew, ecum = expected_path()
    g = {"field_new_m1": int(new[1]), "field_peak_month": int(np.argmax(new)), "field_peak_new": int(new.max()),
         "field_cum_m24": int(cum[24]), "field_cum_m36": int(cum[36]), "field_cum_m60": int(cum[60])}
    pk = int(np.argmax(enew))
    g.update({"exp_peak_month": pk, "exp_peak_new": int(round(enew[pk])), "exp_cum_peak": int(round(ecum[pk])),
              "exp_cum_peak_pct": round(ecum[pk] / CAP * 100, 2), "exp_cum_m13": int(round(ecum[13])),
              "exp_reach_month": {str(int(s * 100)): reach_month(ecum, s) for s in (0.1, 0.5, 0.9, 0.95, 0.99)},
              "exp_cum_m24": int(round(ecum[24])), "exp_cum_m36": int(round(ecum[36]))})
    sl, ic = fit_growth(np.arange(1, 7), ecum[1:7])
    p24 = np.exp(ic + sl * 24)
    g.update({"s1_growth_pct": round((np.exp(sl) - 1) * 100, 2), "s1_proj_m24": int(round(p24)),
              "s1_ratio_m24": round(p24 / ecum[24], 1)})
    g["s5_mom_pct_m2_m3_m4"] = [round((ecum[t] / ecum[t - 1] - 1) * 100, 1) for t in (2, 3, 4)]
    act = np.zeros(MONTHS + 1)
    for t in range(1, MONTHS + 1):
        act[t] = act[t - 1] * 0.98 + enew[t]
    g.update({"s7_active_peak_month": int(np.argmax(act)), "s7_active_peak": int(round(act.max())),
              "s7_active_m60": int(round(act[60]))})
    _, n1, c1 = expected_path(a=0.01, b=0.35, cap=120_000)
    _, n2, c2 = expected_path(a=0.005, b=0.20, cap=80_000, start=18)
    n2l = n1 + n2
    g.update({"s9_peak1_month": int(np.argmax(n2l[:30])), "s9_peak1_new": int(round(n2l[:30].max())),
              "s9_cum_m17": int(round(c1[17] + c2[17])), "s9_peak2_month": 30 + int(np.argmax(n2l[30:])),
              "s9_peak2_new": int(round(n2l[30:].max()))})
    g["s11_inner_share_pct"] = {str(t): round((1 - eext[t] / enew[t]) * 100, 1) for t in (1, 3, 6, 10, 14, 24)}
    _, wn, _ = expected_path(T=257, scale=7 / 30)
    g.update({"s12_week_peak": int(np.argmax(wn)), "s12_week_peak_new": int(round(wn.max()))})
    match = {k: (g[k] == v) for k, v in FIELD_EXPECTED.items()}
    return {"expected": FIELD_EXPECTED, "got": g, "match": match, "all_match": all(match.values()),
            "note_s7": "使っている人を、その月の新規を足した時点で数える（やめる2%はそのあと月の終わりに引く）と、確かめの値と一致した。やめたあとの人数で数えると山は151,594人で合わない"}


def write_field_csv():
    """場の道と式の道を data/ に書く"""
    ext, inn, new, cum = make_field()
    eext, enew, ecum = expected_path()
    lines = ["month,field_from_outside,field_from_around,field_new,field_cum,expected_new,expected_cum"]
    for t in range(1, MONTHS + 1):
        lines.append(f"{t},{ext[t]},{inn[t]},{new[t]},{cum[t]},{enew[t]:.3f},{ecum[t]:.3f}")
    (DATA / "field_path_60m.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
