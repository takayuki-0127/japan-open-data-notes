"""共通：フォント・保存先・周期探しの共通の場（場の種3561）"""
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
PURPLE, BROWN = "#7b5ea7", "#8a5a3b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3561） ----------------
# 3.7日でくり返す架空の値に、1回ごとのばらつきを足し、100日の中のとびとびの時刻に記録する。
# 800通りの周期の波を1つずつ当てはめ、いちばん合う周期を選ぶ。周期のない記録でも同じことをする。
FIELD_SEED = 3561
RUNS = 4000                    # 記録のまとまりの数（1つごとに時刻・始まりのずれ・ばらつきを引き直す）
MAX_N = 320                    # 1つのまとまりで引いておく記録の数（使うのは始めの n 回）
PERIOD = 3.7                   # 本当の周期（日）
AMP = 1.0                      # 波の振れ（真ん中から山までの高さ）
NOISE = 1.0                    # 1回ごとのばらつき（標準偏差）
DAYS = 100                     # 記録する期間（日）
RECORDS = 40                   # 記録の回数（既定）
TRIALS = 800                   # 試す周期の数
FIRST, STEP = 0.01, 0.002      # 1日あたりのくり返しの回数を 0.01 から 0.002 おきに試す（周期100日〜約0.6219日）
TOL = 0.02                     # 本当の周期から2%以内なら「正しい周期を選んだ」
NIGHT_MIN = 10                 # 「毎晩同じ時刻」の、時刻の前後の幅（分）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_random_time_1_to_5": [67.0168, 34.8328, 92.3301, 41.434, 14.5871],
    "run1_random_value_1_to_5": [-0.688, 1.1835, 0.5666, 0.6246, 2.3597],
    "run1_night_1_to_5": [14, 70, 1, 38, 15],
    "run1_night_time_1_to_5": [13.9981, 70.0018, 0.9984, 37.9979, 15.002],
    "run1_night_value_1_to_5": [-0.3038, 3.1823, -1.0252, 0.225, 2.0031],
    "found_random_1_to_5": [5.0, 2.5641, 3.7313, 0.9294, 1.1211],
    "found_night_1_to_5": [1.3736, 1.3736, 0.6468, 1.3736, 1.3699],
    "mean_time_random": 49.9978,
    "mean_value_random": 0.0014,
    "sd_value_random": 1.228,
    "right_count_random40": 2889,
    "right_pct_random40": 72.225,
    "right_count_night40": 144,
    "right_pct_night40": 3.6,
    "mean_fit_random40": 0.3951,
    "mean_fit_night40": 0.3873,
    "right_count_random20": 987,
    "right_count_random100": 3993,
    "mean_fit_no_cycle40": 0.2974,
    "look_alikes": [1.3704, 0.7872],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pct_band(ok):
    """当たり外れの列 ok の割合（%）と、散らばりの幅（平均±1.96×標準誤差）"""
    v = 100.0 * np.asarray(ok, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def diff_band(a, b):
    """同じ番号のまとまりどうしを組にした、割合の差 a−b（ポイント）と幅"""
    return pct_band(np.asarray(a, float) - np.asarray(b, float))


# ---- 記録を作る ----
def draws(seed=FIELD_SEED):
    """場の乱数。u：ばらばらの時刻と時刻のずれに使う、phase：波の始まりのずれ、e：ばらつき、
    night：100日の並べかえ（始めの n 個が、記録する日）"""
    r = lambda k: np.random.default_rng([seed, k])
    return {"u": r(0).random((RUNS, MAX_N)), "phase": r(1).random(RUNS), "e": r(2).standard_normal((RUNS, MAX_N)),
            "night": np.argsort(r(3).random((RUNS, DAYS)), 1), "shift": r(4).random((RUNS, DAYS))}


def times_random(d, n=RECORDS, days=DAYS):
    """ばらばらの時刻：0〜days 日の間のでたらめな時刻（日）"""
    return days * d["u"][:, :n]


def times_nightly(d, n=RECORDS, minutes=NIGHT_MIN):
    """毎晩同じ時刻：100日から n 日を選び、決まった時刻の前後 minutes 分の間のでたらめな時刻（日）"""
    return d["night"][:, :n] + (2 * d["shift"][:, :n] - 1) * minutes / 1440


def wave(t, d, period=PERIOD, amp=AMP):
    """なめらかな波の値"""
    return amp * np.sin(2 * np.pi * (t / period + d["phase"][:, None]))


def values(t, d, period=PERIOD, amp=AMP, noise=NOISE):
    """記録の値：波＋ばらつき。amp=0 なら周期のない記録"""
    return wave(t, d, period, amp) + noise * d["e"][:, :t.shape[1]]


# ---- 周期を探す ----
def trial_freq(trials=TRIALS, step=STEP, first=FIRST):
    """試す周期の、1日あたりのくり返しの回数。周期は 1÷この値。
    0.002 おきだと、1日1回の記録で見分けのつかない周期どうしが刻みの同じ位置に来て、刻みによる有利不利が出ない"""
    return first + step * np.arange(trials)


def scan(t, y, freq=None):
    """freq の1つごとに、波と真ん中の高さを当てはめ、（合い具合の最大, その番号）をまとまりごとに返す。
    合い具合＝当てはめて減ったばらつきの割合（0〜1）。freq は等間隔（1つだけでもよい）か、
    まとまりごとに始まりの違う［まとまり×個数］の表"""
    freq = trial_freq() if freq is None else np.asarray(freq, float)
    f = np.broadcast_to(freq, (len(t), freq.shape[-1]))
    n = t.shape[1]; y = y - y.mean(1, keepdims=True); yy = (y * y).sum(1)
    z = np.exp(2j * np.pi * f[:, :1] * t); step = np.exp(2j * np.pi * (f[:, 1:2] - f[:, :1]) * t) if f.shape[1] > 1 else None
    best, arg = np.full(len(t), -1.0), np.zeros(len(t), int)
    for j in range(f.shape[1]):
        if j:
            z *= step
        s = z.sum(1); q = np.einsum("ij,ij->i", z, z); p = np.einsum("ij,ij->i", y, z)
        cc = (n + q.real) / 2 - s.real ** 2 / n; ss = (n - q.real) / 2 - s.imag ** 2 / n
        cs = q.imag / 2 - s.real * s.imag / n; det = cc * ss - cs * cs
        fit = (p.real ** 2 * ss + p.imag ** 2 * cc - 2 * p.real * p.imag * cs) / np.where(det > 1e-9, det, np.inf) / yy
        up = fit > best; best[up] = fit[up]; arg[up] = j
    return best, arg


def search(t, y, freq=None):
    """いちばん合う周期（日）と、その合い具合"""
    f = trial_freq() if freq is None else freq; b, a = scan(t, y, f)
    return 1 / f[a], b


def refine(t, y, found, width=STEP, parts=40):
    """選んだ周期のまわり（1日あたりのくり返しの回数で ±width）を、片側 parts 刻みで細かく探し直した周期（日）"""
    g = 1 / found[:, None] + width * np.linspace(-1, 1, 2 * parts + 1)[None]
    return 1 / g[np.arange(len(t)), scan(t, y, g)[1]]


def near(found, period=PERIOD, tol=TOL):
    """選んだ周期が period から tol（割合）以内か"""
    return np.abs(found / period - 1) <= tol


def look_alikes(period=PERIOD, every=1.0):
    """every 日おきちょうどの記録で、period と見分けがつかない周期（式の値。試す範囲の中）"""
    out, f = [], trial_freq()
    for k in range(-5, 6):
        g = abs(1 / period + k / every)
        if k and f[0] <= g <= f[-1]:
            out.append(1 / g)
    return sorted(out, reverse=True)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    d = draws(); t = times_random(d); y = values(t, d); tn = times_nightly(d); yn = values(tn, d)
    fr, br = search(t, y); fn, bn = search(tn, yn)
    out = {"run1_random_time_1_to_5": t[0, :5].tolist(), "run1_random_value_1_to_5": y[0, :5].tolist(),
           "run1_night_1_to_5": d["night"][0, :5].tolist(), "run1_night_time_1_to_5": tn[0, :5].tolist(),
           "run1_night_value_1_to_5": yn[0, :5].tolist(),
           "found_random_1_to_5": fr[:5].tolist(), "found_night_1_to_5": fn[:5].tolist(),
           "mean_time_random": float(t.mean()), "mean_value_random": float(y.mean()), "sd_value_random": float(y.std()),
           "right_count_random40": int(near(fr).sum()), "right_pct_random40": float(100 * near(fr).mean()),
           "right_count_night40": int(near(fn).sum()), "right_pct_night40": float(100 * near(fn).mean()),
           "mean_fit_random40": float(br.mean()), "mean_fit_night40": float(bn.mean())}
    for n in (20, 100):
        t = times_random(d, n); out[f"right_count_random{n}"] = int(near(search(t, values(t, d))[0]).sum())
    t = times_random(d); out["mean_fit_no_cycle40"] = float(search(t, values(t, d, amp=0))[1].mean())
    out["look_alikes"] = look_alikes()
    return out


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
