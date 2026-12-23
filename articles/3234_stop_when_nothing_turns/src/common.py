"""共通：フォント・保存先・ねじ締めの順番の共通の場（場の種3225）"""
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
PURPLE, BROWN = "#7b5ea7", "#7a5a2f"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3225） ----------------
# 輪の形の架空の部品を、円の上に等しい間隔で並んだねじで留める。力は、目標の力を1とした大きさで表す。
# 1本を締めて力が増えると、増えた分の15%が隣のねじから、離れるごとにその半分ずつが先のねじから抜ける。
FIELD_SEED = 3225
SETS = 20000                             # 組の数（どの締め方でも同じ組・同じぶれを使う）
BOLTS = 8                                # 主なねじの本数
BOLTS_MAX = 16                           # 引いておくねじの本数（8本の組は、頭の8本のぶれを使う）
DROP = 0.15                              # 隣のねじから抜ける割合（増えた力に対して）
FAR = 0.5                                # 1つ離れるごとに、抜ける割合が何倍になるか
NOISE = 0.10                             # 締めのぶれ（目標の力に対する標準偏差）
WEAK = 0.8                               # 「弱いねじ」の線（目標の8割）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first4_z": [0.3718, -0.7324, -0.3457, 1.8135],
    "lap2_first2_z": [-2.3073, -0.0043],
    "sd_z": 0.9998,
    "around_calm_lap1": [45.625, 60.625, 68.125, 71.875, 73.75, 77.5, 85.0, 100.0],
    "around_calm_pull": 2.1831,
    "around_set1_lap1": [48.5875, 51.4316, 60.8337, 88.5901, 85.2807, 77.4739, 70.8021, 114.3827],
    "around_lap1_mean": 72.8353,
    "around_lap1_weakest": 43.9095,
    "around_lap1_spread": 57.8863,
    "around_lap1_has_weak_pct": 100.0,
    "around_lap2_mean": 90.7387,
    "around_lap2_weakest": 73.3462,
    "around_lap2_spread": 34.6156,
    "around_lap2_has_weak_pct": 85.505,
    "around_lap3_mean": 97.6495,
    "around_lap3_weakest": 83.8296,
    "around_lap3_spread": 28.0055,
    "around_lap3_has_weak_pct": 21.505,
    "around_pull": 2.1897,
    "across_calm_lap1": [45.625, 83.125, 60.625, 98.125, 47.5, 85.0, 62.5, 100.0],
    "across_calm_pull": 1.0002,
    "across_set1_lap1": [48.5875, 73.3761, 55.2614, 115.9901, 56.8444, 81.8077, 48.0097, 114.3827],
    "across_lap1_mean": 72.8387,
    "across_lap1_weakest": 40.1169,
    "across_lap1_spread": 65.3972,
    "across_lap1_has_weak_pct": 100.0,
    "across_lap2_mean": 91.2735,
    "across_lap2_weakest": 72.7705,
    "across_lap2_spread": 36.5705,
    "across_lap2_has_weak_pct": 86.52,
    "across_lap3_mean": 98.0391,
    "across_lap3_weakest": 84.0698,
    "across_lap3_spread": 28.2369,
    "across_lap3_has_weak_pct": 20.935,
    "across_pull": 1.0735,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """組ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。組を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ組での2つの割合の差 a÷b − c÷d と幅。組ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """組ごとの値の列 cols の平均から fn で出す値と、組を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_noise(seed=FIELD_SEED, laps=3, sets=SETS, flat=False):
    """締めのぶれのもと z［組×周×ねじの番号］。周ごとに種を分けて引くので、周を増やしても前の周は変わらない。
    flat=True は確かめ用：標準偏差は同じ1で、±√3 の間に均しくばらつく形（別の乱数の列を引く）"""
    out = np.empty((sets, laps, BOLTS_MAX))
    for r in range(laps):
        if flat:
            out[:, r] = (np.random.default_rng([seed, 1000 + r]).random((sets, BOLTS_MAX)) * 2 - 1) * np.sqrt(3)
        else:
            out[:, r] = np.random.default_rng([seed, r]).standard_normal((sets, BOLTS_MAX))
    return out


def drop_table(n=BOLTS, drop=DROP, far=FAR):
    """抜ける割合の表［締めたねじ×抜けるねじ］。隣が drop、1つ離れるごとに far 倍。自分は0"""
    a = np.arange(n); d = np.abs(a[:, None] - a); d = np.minimum(d, n - d)
    c = drop * far ** (d - 1.0); np.fill_diagonal(c, 0.0)
    return c


def around(n=BOLTS):
    """順に締める：1番から隣へ順に"""
    return list(range(n))


def across(n=BOLTS):
    """向かい合わせに締める：1本の次は真向かい、その次はまだ空いている間の真ん中へ。
    8本なら 1・5・3・7・2・6・4・8番、16本まで同じ考え方（12本は 1・7・4・10・2・8・5・11・3・9・6・12番）"""
    table = {4: [1, 3, 2, 4], 8: [1, 5, 3, 7, 2, 6, 4, 8], 12: [1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12],
             16: [1, 9, 5, 13, 3, 11, 7, 15, 2, 10, 6, 14, 4, 12, 8, 16]}
    return [i - 1 for i in table[n]]


def side_pull(F):
    """力の片寄り：ねじの向きを付けて足した大きさ（1本だけを目標の力で締めたとき1）"""
    t = 2 * np.pi * np.arange(F.shape[1]) / F.shape[1]
    return np.hypot(F @ np.cos(t), F @ np.sin(t))


def turn_one(F, i, aim, c, gap=None, loosen=False, floor=True):
    """i 番のねじを aim の力まで締める（F を書きかえる）。もう aim 以上なら回さない。増やした力を返す。
    gap：この締めで閉じるすき間（閉じるのにかかる力）。閉じる力の分も、近いねじから同じ割合で抜ける。
    loosen=True は確かめ用：aim より強いねじをゆるめて aim に合わせる。floor=False は確かめ用：力が0より下がってもよい"""
    up = aim - F[:, i]
    if not loosen:
        up = np.maximum(up, 0.0)
    push = up if gap is None else up + gap
    row = c[i] if c.ndim == 2 else c[:, i]
    F -= push[:, None] * row
    if floor:
        np.maximum(F, 0.0, out=F)
    F[:, i] += up
    return up


def tighten(z, order=None, aims=(1.0, 1.0, 1.0), n=BOLTS, noise=NOISE, c=None, skip=None, gap=None,
            loosen=False, floor=True):
    """aims の数だけ周を回して締める。どの組も力0から始める。
    aims：周ごとの狙いの力（数、または ねじの番号ごとの列）。1回の締めの狙い＝狙いの力×(1＋ぶれ×z[組, 周, ねじの番号])
    skip=(周, 組ごとのねじの番号)：その周にそのねじを締め忘れる。gap［組×ねじ］：始めのすき間（1周目に締めたとき全部閉じる）
    返り値：force［周の終わりごとの 組×ねじ の力］、turned［周ごとの、増やした力の最大（組ごと）］、
            pull［組ごとの、締めている途中の片寄りの最大］"""
    order = around(n) if order is None else order
    c = drop_table(n) if c is None else c
    F = np.zeros((z.shape[0], n)); force, turned = [], []; pull = np.zeros(z.shape[0])
    for r, aim in enumerate(aims):
        aim = np.broadcast_to(np.asarray(aim, float), (n,)); top = np.zeros(z.shape[0])
        for i in order:
            goal = aim[i] * (1 + noise * z[:, r, i])
            if skip is not None and skip[0] == r:
                goal = np.where(skip[1] == i, F[:, i] if loosen else 0.0, goal)
            up = turn_one(F, i, goal, c, gap[:, i] if gap is not None and r == 0 else None, loosen, floor)
            top = np.maximum(top, up); pull = np.maximum(pull, side_pull(F))
        force.append(F.copy()); turned.append(top)
    return force, turned, pull


def weakest(F):
    """組ごとの、いちばん弱いねじの力（目標を100とした%）"""
    return 100 * F.min(axis=1)


def spread(F):
    """組ごとの、いちばん強いねじといちばん弱いねじの差（ポイント）"""
    return 100 * (F.max(axis=1) - F.min(axis=1))


def mixed_drop(seed=FIELD_SEED, sets=SETS, n=BOLTS):
    """確かめ用：締めるねじごとに抜ける割合を0.5〜1.5倍に均しくばらつかせた表［組×締めたねじ×抜けるねじ］"""
    u = 0.5 + np.random.default_rng([seed, 2000]).random((sets, n))
    return u[:, :, None] * drop_table(n)


def has_weak(F, line=WEAK):
    """組ごとに、line に届かないねじが1本でもあれば1"""
    return (F.min(axis=1) < line).astype(float)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    z = make_noise(); got = {"first4_z": [float(v) for v in z[0, 0, :4]], "lap2_first2_z": [float(v) for v in z[0, 1, :2]],
                             "sd_z": float(z[:, :, :BOLTS].std())}
    calm = np.zeros((1, 3, BOLTS_MAX))
    for name, order in (("around", around()), ("across", across())):
        F, _, p = tighten(calm, order)
        got[f"{name}_calm_lap1"] = [float(100 * v) for v in F[0][0]]; got[f"{name}_calm_pull"] = float(p[0])
        F, _, p = tighten(z, order)
        got[f"{name}_set1_lap1"] = [float(100 * v) for v in F[0][0]]
        for r in range(3):
            got[f"{name}_lap{r + 1}_mean"] = float(100 * F[r].mean()); got[f"{name}_lap{r + 1}_weakest"] = float(weakest(F[r]).mean())
            got[f"{name}_lap{r + 1}_spread"] = float(spread(F[r]).mean()); got[f"{name}_lap{r + 1}_has_weak_pct"] = float(100 * has_weak(F[r]).mean())
        got[f"{name}_pull"] = float(p.mean())
    return got


def rounded(got, nd=4):
    """四捨五入（round half up）で小数 nd 桁"""
    return {k: [round_half_up(x, nd) for x in v] if isinstance(v, list) else round_half_up(v, nd) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); got = rounded(raw)
    for k in got:
        print(k, got[k], raw[k])
    print("all_equal", got == FIELD_EXPECTED)
