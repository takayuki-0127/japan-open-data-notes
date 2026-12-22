"""共通：フォント・保存先・書き手の見分けの共通の場（場の種3069）"""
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


# ---------------- 共通の場（場の種3069） ----------------
# 架空の書き手に、よく使う語100個の割合の癖を置き、語をその割合ででたらめに並べて手本と調べる文を作る。
# 調べる文の語の割合と、候補の手本の語の割合をくらべ、いちばん近い候補を書き手とする。
# 書き手・語の癖・手本・文は、組ごとに全部作り直す。文は100語ずつ書き足すので、長い文の頭は短い文と同じ。
FIELD_SEED = 3069
RUNS = 2000                              # くり返し（書き手10人の組の数。1組で10人が1本ずつ書く）
WRITERS = 10                             # 候補の書き手の数（場面で3・50人）
VOCAB = 100                              # 割合を置く語の数。残りは「ほかの語」としてまとめる
WORDS = 30                               # 照らすのに使う語の数（よく使う順の上から）
BASE = 0.12 / (np.arange(1, VOCAB + 1) + 2)      # 語ごとのふつうの割合：1番4%、10番1%、30番0.375%、100番0.1176%
HABIT = (0.10, 0.40)                     # 語ごとの癖の大きさ（割合の対数の標準偏差）をこの間で均しく引く
SAMPLE_STEPS = (1000, 2000, 5000, 20000) # 手本の長さ（短い手本は長い手本の頭）
SAMPLE = 20000                           # 手本の長さ（ふつう）
BLOCK = 100                              # 文を書き足す単位（語）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "base_pct_1_10_30_100": [4.0, 1.0, 0.375, 0.1176],
    "base_sum_pct_30_100": [30.7019, 44.485],
    "run1_size_first3": [0.1589, 0.2739, 0.1197],
    "run1_writer1_rate_pct_first3": [3.9257, 3.5302, 2.6198],
    "run1_writer1_sample_count_first5": [809, 734, 540, 366, 305],
    "mean_size": 0.2497,
    "mean_rate_sum_pct_30": 31.7927,
    "max_rate_sum_pct_100": 59.3623,
    "run1_writer1_text200_first5": [7, 7, 8, 1, 2],
    "hit_pct_200": 62.815,
    "run1_pick500": [9, 2, 1, 4, 5, 6, 7, 8, 9, 10],
    "run1_text1_distance500_first3": [0.045, 0.0695, 0.0562],
    "hit_pct_500": 87.095,
    "hit_pct_1000": 96.805,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """組ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√組の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=2000):
    """組ごとの値の列 cols の平均から fn で出す値と、組を束にした引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, runs=RUNS, writers=WRITERS, habit=HABIT, sample=SAMPLE):
    """場を作る。writers は10の倍数。habit は癖の大きさの下と上
    rate 書き手ごとの語の割合［組×書き手×語］、size 語ごとの癖の大きさ［組×語］、sample 手本での割合［組×書き手×語］"""
    size = habit[0] + (habit[1] - habit[0]) * np.random.default_rng([seed, 1]).random((runs, VOCAB))
    z = np.concatenate([np.random.default_rng([seed, 2, g]).standard_normal((runs, 10, VOCAB)) for g in range(writers // 10)], 1)
    rate = BASE * np.exp(size[:, None] * z)
    return {"seed": seed, "size": size, "rate": rate, "sample": write_sample(rate, sample, seed)}


def draw(rate, n, key):
    """割合 rate で n 語をでたらめに並べたときの、語ごとの回数［組×書き手×語］。key は種の並び（書き手10人ごとに番号を足す）"""
    out = []
    for g in range(-(-rate.shape[1] // 10)):
        r = rate[:, 10 * g:10 * g + 10]
        out.append(np.random.default_rng(list(key) + [g]).multinomial(n, np.concatenate([r, 1 - r.sum(2, keepdims=True)], 2))[:, :, :-1])
    return np.concatenate(out, 1)


def write_sample(rate, n=SAMPLE, seed=FIELD_SEED):
    """手本 n 語（SAMPLE_STEPS のどれか）での語の割合"""
    c, a = 0, 0
    for k, b in enumerate(SAMPLE_STEPS):
        if b <= n:
            c = c + draw(rate, b - a, [seed, 3, k]); a = b
    assert a == n
    return c / n


def write_text(rate, n, seed=FIELD_SEED, start=0):
    """調べる文 n 語（100の倍数）の語ごとの回数。start は何番目の100語から始めるか"""
    return sum(draw(rate, BLOCK, [seed, 4, start + k]) for k in range(n // BLOCK))


# ---- 照らし方 ----
def distance(x, q, use=slice(0, WORDS)):
    """近さの測り方：語ごとの割合の差の2乗÷その語の割合（候補の手本の平均）を、使う語で足す。小さいほど近い
    x 文での割合［組×文×語］、q 候補の手本での割合［組×候補×語］、use は使う語（範囲、番号の並び、または組ごとの重み0・1［組×語］）→［組×文×候補］"""
    m = q.mean(1); w = np.where(m > 0, 1 / np.where(m > 0, m, 1), 0.0)      # 候補のだれの手本にも出ない語は使わない
    if isinstance(use, np.ndarray) and use.ndim == 2:
        w = w * use
    else:
        x, q, w = x[:, :, use], q[:, :, use], w[:, use]
    qw = q * w[:, None]
    return (x * x * w[:, None]).sum(2)[:, :, None] + (q * qw).sum(2)[:, None] - 2 * x @ qw.transpose(0, 2, 1)


def pick(d):
    """いちばん近い候補の番号［組×文］"""
    return d.argmin(2)


def hit(d):
    """組ごとの当たる割合（%）。文 i の本当の書き手は候補 i"""
    return 100.0 * (pick(d) == np.arange(d.shape[1])).mean(1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); g = {}; r, q = F["rate"], F["sample"]
    g["base_pct_1_10_30_100"] = [float(100 * BASE[j]) for j in (0, 9, 29, 99)]
    g["base_sum_pct_30_100"] = [float(100 * BASE[:30].sum()), float(100 * BASE.sum())]
    g["run1_size_first3"] = [float(v) for v in F["size"][0, :3]]
    g["run1_writer1_rate_pct_first3"] = [float(100 * v) for v in r[0, 0, :3]]
    g["run1_writer1_sample_count_first5"] = [int(round(v * SAMPLE)) for v in q[0, 0, :5]]
    g["mean_size"] = float(F["size"].mean()); g["mean_rate_sum_pct_30"] = float(100 * r[:, :, :30].sum(2).mean())
    g["max_rate_sum_pct_100"] = float(100 * r.sum(2).max())
    x = 0
    for k in range(10):
        x = x + write_text(r, BLOCK, start=k); n = BLOCK * (k + 1)
        if n == 200:
            g["run1_writer1_text200_first5"] = [int(v) for v in x[0, 0, :5]]
        if n in (200, 500, 1000):
            d = distance(x / n, q)
            if n == 500:
                g["run1_pick500"] = [int(v) + 1 for v in pick(d)[0]]
                g["run1_text1_distance500_first3"] = [float(v) for v in d[0, 0, :3]]
            g["hit_pct_%d" % n] = float(hit(d).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
