"""共通：フォント・保存先・企画168の共通の場（場の種2805）"""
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


# ---------------- 企画168 共通の場（場の種2805） ----------------
# 架空の釣りの大会。選手100人（記号 A001〜A100）、1大会5時間、1,000大会。釣れた魚の重さを量って記録する。
# 腕前は釣れる速さだけに掛かり、1匹の重さの分布は誰でも同じ。
FIELD_SEED = 2805
N_ANG, N_TOUR, HOURS = 100, 1000, 5.0
RATE = 1.2                 # 腕前1.0の選手が1時間に釣る平均の匹数（5時間で6匹）
SKILL_LO, SKILL_HI = 0.7, 1.3
W_MED, W_SIG = 400.0, 0.6  # 1匹の重さ：中央値400g、右に長い山 400×exp(0.6z) を g の整数に四捨五入
SLOTS = 40                 # 1人・1大会に用意する魚の数（場ではここまで届かない。届いたら止める）
GOOD, BAD = 1.2, 0.8       # 場面7：良い場所・悪い場所の倍率（1.5倍違い、平均は1.0）
BIG_Z = 2.3263478740408408 # 場面11：上位1%の境（左右対称の山の上から1%の点）


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, n_tour=N_TOUR, skill=None):
    """場の乱数を作る。配列ごとに別の流れ default_rng([seed, k]) から引く：
    k＝0：腕前の割り当て（0.7〜1.3 を等間隔に100個並べた値を permutation で番号に当てる）
    k＝1：釣れる間隔のもと standard_exponential((大会, 選手, 40))。足し上げた値 cum が
          「釣れる速さ×時間」以下の魚が釣れた魚
    k＝2：重さのもと z standard_normal((大会, 選手, 40))
    skill を渡すとその腕前（並びの長さ＝人数）を使い、k＝0 は引かない。返り値 dict：skill・cum・z"""
    if skill is None:
        base = SKILL_LO + (SKILL_HI - SKILL_LO) * np.arange(N_ANG) / (N_ANG - 1)
        skill = base[np.random.default_rng([seed, 0]).permutation(N_ANG)]
    skill = np.asarray(skill, dtype=float)
    shape = (n_tour, len(skill), SLOTS)
    cum = np.cumsum(np.random.default_rng([seed, 1]).standard_exponential(shape), axis=2)
    z = np.random.default_rng([seed, 2]).standard_normal(shape)
    return {"skill": skill, "cum": cum, "z": z}


def weights(z, sig=W_SIG, med=W_MED):
    """1匹の重さ（g の整数、四捨五入）"""
    return np.floor(med * np.exp(sig * z) + 0.5).astype(np.int32)


def catch(f, hours=HOURS, rate=RATE, mult=None, sig=W_SIG, skill=None, min_g=0):
    """釣れた魚の重さ（大会, 選手, 40）。釣れなかった所は0。釣れた順に並ぶ。
    mult：選手ごとの釣れる速さの倍率（場所など）。skill：腕前の置きかえ。min_g：この重さに届かない魚は数えない"""
    s = f["skill"] if skill is None else np.asarray(skill, dtype=float)
    m = 1.0 if mult is None else np.asarray(mult, dtype=float)
    lim = np.broadcast_to(rate * hours * s * m, (len(f["skill"]),))[None, :]
    if (f["cum"][:, :, -1] <= lim).any():
        raise RuntimeError("魚の数の用意（40）が足りない")
    w = weights(f["z"], sig)
    return np.where((f["cum"] <= lim[:, :, None]) & (w >= min_g), w, 0)


def scores(w):
    """4つの物差し（大会, 選手）：total 合計の重さ・max 1匹の最大・count 匹数・top5 重い順5匹の合計（5匹に届かなければある分）"""
    top5 = -np.partition(-w, 4, axis=2)[:, :, :5].sum(axis=2)
    return {"total": w.sum(axis=2), "max": w.max(axis=2), "count": (w > 0).sum(axis=2), "top5": top5}


def rank_avg(x):
    """大きい順の順位（大会, 選手）。同じ値は順位の平均を分け合う（2人が3位と4位なら、どちらも3.5位）"""
    x = np.asarray(x)
    gt = (x[:, None, :] > x[:, :, None]).sum(axis=2)
    eq = (x[:, None, :] == x[:, :, None]).sum(axis=2)
    return 1 + gt + (eq - 1) / 2


def top_k(x, k=10):
    """大きい順の上位 k 人（True/False の配列）。同じ値は番号の若い方を上にして、ちょうど k 人を選ぶ"""
    x = np.asarray(x)
    idx = np.argsort(-x.astype(np.int64), axis=1, kind="stable")[:, :k]
    m = np.zeros(x.shape, dtype=bool)
    np.put_along_axis(m, idx, True, axis=1)
    return m


def agree_pct(x, skill):
    """腕前の順との合い方（%）：2人の組のうち、腕前の高い方が物差しでも上の組の割合。同じ値の組は半分と数える。大会ごとの値"""
    o = np.argsort(-np.asarray(skill), kind="stable")
    y = np.asarray(x)[:, o]
    i, j = np.triu_indices(y.shape[1], 1)
    return ((y[:, i] > y[:, j]).mean(axis=1) + 0.5 * (y[:, i] == y[:, j]).mean(axis=1)) * 100


_FT = {}


def total_pmf(mean_n, sig=W_SIG, med=W_MED, size=1 << 16):
    """合計の重さ（g）の分布を式で出す（場面3・10 の比べ用。乱数を使わない）。匹数が平均 mean_n のでたらめな回数、
    1匹の重さが weights() と同じ分布のときの、合計が 0〜size−1 g になる割合の並び"""
    if (sig, med, size) not in _FT:
        from math import erf, log, sqrt
        e = np.array([0.0] + [0.5 * (1 + erf(log((g + 0.5) / med) / sig / sqrt(2))) for g in range(size)])
        _FT[(sig, med, size)] = np.fft.rfft(np.diff(e))     # 1匹の重さが g になる割合（整数 g）を変換した値
    out = np.fft.irfft(np.exp(mean_n * (_FT[(sig, med, size)] - 1)), size)
    return np.clip(out, 0, None)


def field_check(raw=False):
    """共通の場の確かめの値"""
    f = make_field(); w = catch(f); s = scores(w); caught = w[w > 0]
    R = (lambda x, n=4: float(x)) if raw else round_half_up
    n1 = int(s["count"][0, 0])
    return {
        "skill_first3": [R(x, 4) for x in f["skill"][:3]], "skill_mean": R(f["skill"].mean(), 4),
        "best_angler": f"A{int(f['skill'].argmax()) + 1:03d}",
        "t1_a001_weights_g": [int(x) for x in w[0, 0, :n1]],
        "t1_total_first5_g": [int(x) for x in s["total"][0, :5]], "t1_max_first5_g": [int(x) for x in s["max"][0, :5]],
        "t1_count_first5": [int(x) for x in s["count"][0, :5]], "t1_top5_first5_g": [int(x) for x in s["top5"][0, :5]],
        "n_fish": int(caught.size), "max_count": int(s["count"].max()),
        "mean_weight_g": R(caught.mean(), 4), "median_weight_g": int(q_inv(caught, 0.5)),
        "mean_count": R(s["count"].mean(), 4), "mean_total_g": R(s["total"].mean(), 4),
        "mean_max_g": R(s["max"].mean(), 4), "mean_top5_g": R(s["top5"].mean(), 4),
        "share_no_fish_pct": R((s["count"] == 0).mean() * 100, 4),
        "mean_winning_total_g": R(s["total"].max(axis=1).mean(), 4),
        "agree_total_pct": R(agree_pct(s["total"], f["skill"]).mean(), 4),
    }


FIELD_EXPECTED = {              # field_check() の値（企画の詳しい決まり の「共通の場の確かめの値」）
    "skill_first3": [1.2697, 1.203, 0.7], "skill_mean": 1.0, "best_angler": "A053",
    "t1_a001_weights_g": [482, 152, 152, 491, 313, 428, 536, 500],
    "t1_total_first5_g": [3054, 3431, 2364, 4153, 1971], "t1_max_first5_g": [536, 851, 1099, 1355, 540],
    "t1_count_first5": [8, 7, 4, 7, 5], "t1_top5_first5_g": [2437, 2895, 2364, 3612, 1971],
    "n_fish": 601247, "max_count": 20, "mean_weight_g": 478.5991, "median_weight_g": 400,
    "mean_count": 6.0125, "mean_total_g": 2877.563, "mean_max_g": 896.472, "mean_top5_g": 2461.2088,
    "share_no_fish_pct": 0.391, "mean_winning_total_g": 7597.839, "agree_total_pct": 61.6061,
}


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("raw", json.dumps(field_check(raw=True), ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
