"""共通：フォント・保存先・みんなの見当の共通の場（場の種3489）"""
from pathlib import Path
from math import comb, erf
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
PURPLE, BROWN, PINK = "#7b5ea7", "#7a5a2f", "#c2408f"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3489） ----------------
# 本当の数を1とする。架空の人が1人ずつ見当を言い、それを1つの数にまとめる。人は番号で呼ぶ。
#   見当 ＝ 共通のかたより（倍） × exp( 散らばり × ( √似かより × その回の全員に同じずれ ＋ √(1−似かより) × その人だけのずれ ) )
# ずれは平均0・標準偏差1の左右対称の山の形。散らばり0.5なので、見当は右に長くばらつき、真ん中の人はちょうど1になる。
# 外れ ＝ |まとめた数 − 1| × 100（％）。それを20,000回で平均したものを「平均の外れ」とする。
FIELD_SEED = 3489
RUNS = 20000                             # 回の数（どのまとめ方でも、同じ回は同じ見当を使う）
PEOPLE = 100                             # 1回に用意する人（少ない場では頭の人から使う）
SPREAD = 0.5                             # 見当の散らばり（対数の標準偏差）
CUT = 0.1                                # 端を除いた平均で、上と下からそれぞれ除く割合

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first4_own": [-0.8389, 1.8468, -1.8198, -0.7863],
    "run1_to_4_both": [-0.9766, -0.056, -0.6101, 1.3066],
    "run1_first4_guess": [0.6574, 2.5179, 0.4026, 0.6749],
    "run1_first4_guess_alike": [0.5388, 1.6572, 0.3575, 0.5508],
    "own_mean": 0.0002,
    "own_sd": 1.0011,
    "both_sd": 1.0012,
    "one_person_miss": 44.0574,
    "average_5_miss": 22.613,
    "middle_5_miss": 22.0222,
    "average_20_miss": 15.1581,
    "middle_20_miss": 10.8946,
    "average_100_miss": 13.3938,
    "middle_100_miss": 4.9712,
    "trimmed_20_miss": 11.0034,
    "run1_middle_20": 0.8671,
    "middle_20_miss_alike": 24.2592,
    "middle_100_miss_alike": 22.7896,
    "rank_end_20": 6,
    "rank_rule_20": 0.9586,
    "rank_end_100": 40,
    "rank_rule_100": 0.9648,
    "inside_20": 95.895,
    "inside_100": 96.59,
    "rule_one_person": 43.3911,
    "rule_middle_4": 22.919,
    "rule_middle_5": 21.8566,
    "rule_middle_20": 10.8835,
    "rule_middle_100": 4.9705,
    "rule_middle_100_alike": 22.8282,
    "rule_alike_no_end": 22.4055,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、確かさの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """同じ回で対にした値 a・b の、平均どうしの割り算と幅。回を1つの単位にする"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / abs(b.mean()) / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


# ---- 見当を作る ----
def make_noise(seed=FIELD_SEED, people=PEOPLE, runs=RUNS, shape="hill"):
    """その人だけのずれ own［人×回］と、全員に同じずれ both［回］。どちらも平均0・標準偏差1
    hill：左右対称の山の形（主）。確かめ用に、flat：均しい、tails：10人に1人ほどは散らばりが3倍"""
    own = np.random.default_rng([seed, 0]).standard_normal((people, runs)); both = np.random.default_rng([seed, 1]).standard_normal(runs)
    if shape != "hill":
        u = np.random.default_rng([seed, 2]).random((people, runs))
        own = {"flat": lambda: (2 * u - 1) * np.sqrt(3), "tails": lambda: own * np.where(u < 0.1, 3, 1) / np.sqrt(1.8)}[shape]()
    return own, both


def guesses(own, both=None, alike=0.0, spread=SPREAD, lean=1.0):
    """見当［人×回］。alike：似かより（0〜1）　spread：散らばり（人ごとの列でもよい）　lean：全員に共通のかたより（倍）"""
    z = own if not alike else np.sqrt(alike) * both + np.sqrt(1 - alike) * own
    return lean * np.exp(spread * z)


def even_guesses(own, spread=SPREAD):
    """確かめ用：上にも下にも同じ幅でばらつく見当（1＋散らばり×ずれ。0.05より小さい値は0.05にする）"""
    return np.maximum(1 + spread * own, 0.05)


# ---- 1つの数にまとめる ----
def average(g):
    return g.mean(0)


def middle(g):
    """真ん中の値。人数が偶数なら、真ん中の2人の平均"""
    return np.median(g, axis=0)


def trimmed(g, cut=CUT):
    """端を除いた平均：大きい方と小さい方から、それぞれ人数×cut 人（小数は切り捨て）を除いた平均"""
    k = int(len(g) * cut + 1e-9); s = np.sort(g, axis=0)
    return s[k:len(g) - k].mean(0)


def miss(v):
    """外れ（％）［回］"""
    return 100 * np.abs(v - 1)


# ---- ほかの人の見当を聞く ----
def in_turn(g, share, to="mean"):
    """1人目から順に言う。k人目の言う数 ＝ (1−share)×自分の見当 ＋ share×聞いた数。1人目は自分の見当のまま
    to：mean それまでに言った全員の平均、middle それまでの真ん中の値、last すぐ前の1人、first 1人目"""
    said = np.empty_like(g); said[0] = g[0]; total = g[0].copy()
    for k in range(1, len(g)):
        heard = {"mean": lambda: total / k, "middle": lambda: np.median(said[:k], axis=0), "last": lambda: said[k - 1], "first": lambda: said[0]}[to]()
        said[k] = (1 - share) * g[k] + share * heard; total += said[k]
    return said


def say_again(g, share, shown=average):
    """全員の見当をまとめた数 shown(g) を見せ、全員が share だけそこへ寄せて同時に言い直す"""
    return (1 - share) * g + share * shown(g)


# ---- 幅 ----
def rank_ends(n, level=0.95):
    """真ん中の値に付ける幅：小さい方から a 番目と、大きい方から a 番目（番号は1から）の間。
    互いに関わりのない見当なら、本当の真ん中が入る割合が level 以上になるいちばん狭い組。返り値：a、式の割合"""
    low = 0.0; a = 0
    while True:
        nxt = low + comb(n, a) / 2 ** n
        if 1 - 2 * nxt < level:
            return a, 1 - 2 * low
        low = nxt; a += 1


def inside(g, level=0.95):
    """幅に本当の数1が入ったか［回］と、幅の広さ［回］"""
    a = rank_ends(len(g), level)[0]; s = np.sort(g, axis=0); lo, hi = s[a - 1], s[len(g) - a]
    return (lo <= 1) & (1 <= hi), hi - lo


# ---- 式 ----
BELOW_X = np.linspace(-9, 9, 36001)      # 下の割合の表（0.0005きざみ。間はまっすぐ結ぶ）
BELOW_P = np.array([0.5 * (1 + erf(v / 2 ** 0.5)) for v in BELOW_X])


def below(x):
    """左右対称の山の形で、x より小さい割合"""
    return np.interp(x, BELOW_X, BELOW_P)


def miss_by_rule(sd, lean=1.0):
    """まとめた数が lean×exp(sd×ずれ) のときの平均の外れ（％）。lean は列でもよい"""
    lean = np.asarray(lean, float)
    if sd == 0:
        return 100 * np.abs(lean - 1)
    c = -np.log(lean) / sd
    return 100 * (lean * np.exp(sd * sd / 2) * (1 - 2 * below(c - sd)) + 2 * below(c) - 1)


def middle_miss_by_rule(n, alike=0.0, spread=SPREAD):
    """n 人の真ん中の値の平均の外れ（％）。真ん中の人（偶数なら真ん中の2人）のずれの分布を細かく区切って足す"""
    a, b = spread * np.sqrt(alike), spread * np.sqrt(1 - alike)
    x = np.linspace(-5.5, 5.5, 1101); p = below(x); d = -x * x / 2
    if n % 2:
        k = (n - 1) // 2; w = k * np.log(p * (1 - p)) + d; v = np.exp(b * x)
    else:
        k = n // 2 - 1; i, j = np.triu_indices(len(x)); w = k * (np.log(p[i]) + np.log(1 - p[j])) + d[i] + d[j] + np.where(i == j, np.log(0.5), 0)
        v = (np.exp(b * x[i]) + np.exp(b * x[j])) / 2
    w = np.exp(w - w.max()); keep = w > 1e-10; w = w[keep] / w[keep].sum()
    return float((w * miss_by_rule(a, v[keep])).sum())


def field_check():
    """共通の場の確かめの値（丸める前）"""
    own, both = make_noise(); g = guesses(own); h = guesses(own, both, 0.3)
    r = {"run1_first4_own": own[:4, 0].tolist(), "run1_to_4_both": both[:4].tolist(), "run1_first4_guess": g[:4, 0].tolist(),
         "run1_first4_guess_alike": h[:4, 0].tolist(), "own_mean": float(own.mean()), "own_sd": float(own.std()), "both_sd": float(both.std()),
         "one_person_miss": float(miss(g[0]).mean())}
    for n in (5, 20, 100):
        for name, f in (("average", average), ("middle", middle)):
            r["%s_%d_miss" % (name, n)] = float(miss(f(g[:n])).mean())
    r["trimmed_20_miss"] = float(miss(trimmed(g[:20])).mean()); r["run1_middle_20"] = float(middle(g[:20])[0])
    r["middle_20_miss_alike"] = float(miss(middle(h[:20])).mean()); r["middle_100_miss_alike"] = float(miss(middle(h)).mean())
    r["rank_end_20"], r["rank_rule_20"] = rank_ends(20); r["rank_end_100"], r["rank_rule_100"] = rank_ends(100)
    r["inside_20"] = float(100 * inside(g[:20])[0].mean()); r["inside_100"] = float(100 * inside(g)[0].mean())
    r["rule_one_person"] = float(miss_by_rule(SPREAD)); r["rule_middle_4"] = middle_miss_by_rule(4); r["rule_middle_5"] = middle_miss_by_rule(5)
    r["rule_middle_20"] = middle_miss_by_rule(20); r["rule_middle_100"] = middle_miss_by_rule(100); r["rule_middle_100_alike"] = middle_miss_by_rule(100, 0.3)
    r["rule_alike_no_end"] = float(miss_by_rule(SPREAD * np.sqrt(0.3)))
    return r


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
