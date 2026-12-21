"""共通：フォント・保存先・企画144の共通の場（場の種2517）"""
from pathlib import Path
from itertools import combinations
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


# ---------------- 企画144 共通の場（場の種2517） ----------------
# 架空の歯車の手持ち。歯の数は整数。比は「1:r」と書き、r＝回される側の歯の数の積÷回す側の歯の数の積
# （入る軸を r 回転させると出る軸が1回転する。r＞1 で回る速さが落ちる）。
# 手持ちは20種を1枚ずつ。1つの組の中で同じ歯車を2度使わない（2段なら4枚、3段なら6枚がすべて別の歯車）。
# 自転車の前後の歯車（場面7・8・12）は別に置き、そこでは比＝前の歯の数÷後ろの歯の数（ペダル1回転で後ろの輪が回る回数）。
FIELD_SEED = 2517
TEETH_RANGE = (12, 60)         # 手持ちに入りうる歯の数（両端を含む整数）
N_HAND = 20                    # 手持ち20種
FIXED_TEETH = (24, 36)         # 必ず手持ちに入れる（場面5）
EXCLUDED_TEETH = (37,)         # 手持ちに入れない（場面5で足す歯の数・場面10でぴったりの分数が作れないこと）
N_SMALL = 10                   # 場面9：手持ちを10種に減らす
TARGET = 3.7                   # 目標の比 1:3.7（＝37:10）
TARGET_NUM, TARGET_DEN = 37, 10
FRONT = (28, 38, 48)           # 自転車の前3枚
REAR = (11, 12, 13, 14, 16, 18, 20, 22, 25, 28)   # 自転車の後ろ10枚
OVERLAP_TOL = 0.03             # 差が3%以内なら重なる（場面7・12）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_144.md の「共通の場の確かめの値」）
    "hand": [12, 14, 17, 18, 21, 23, 24, 25, 32, 34, 35, 36, 39, 41, 43, 46, 48, 53, 54, 57],
    "hand10": [14, 18, 21, 23, 35, 36, 41, 43, 46, 48], "order_first5": [16, 5, 15, 4, 13],
    "hand_mean": 33.6, "n_trains": [380, 29070, 775200], "n_distinct_1to10": [166, 8035],
    "mean_r1_reduce": 1.855, "best1": [14, 53, 3.785714], "best2_r": 3.70068, "best3_r": 3.699994,
    "bike_mean": 2.3249, "bike_minmax": [1.0, 4.3636],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED):
    """手持ちの歯車を作る。乱数を引く順番（この順）：
    ① 12〜60 から 24・36・37 を除いた46個の歯の数から、18個を重ならないように選ぶ（rng.choice(pool, 18, replace=False)）
       → 24・36 を足して20種（小さい順に並べる）
    ② 20種の並びかえ（rng.permutation(20)）→ 先頭の10個（小さい順に並べる）を「10種に減らした手持ち」とする
    返り値 dict：hand（20種、小さい順の int 配列）、hand10（10種）、order（②の並び）"""
    rng = np.random.default_rng(seed)
    pool = np.array([t for t in range(TEETH_RANGE[0], TEETH_RANGE[1] + 1)
                     if t not in FIXED_TEETH and t not in EXCLUDED_TEETH])
    others = rng.choice(pool, N_HAND - len(FIXED_TEETH), replace=False)
    hand = np.sort(np.concatenate([others, np.array(FIXED_TEETH)])).astype(np.int64)
    order = rng.permutation(N_HAND)
    hand10 = np.sort(hand[order[:N_SMALL]])
    return dict(hand=hand, hand10=hand10, order=order)


def reduce_frac(num, den):
    """分数を約す（num, den は int 配列）"""
    num = np.asarray(num, dtype=np.int64); den = np.asarray(den, dtype=np.int64)
    g = np.gcd(num, den)
    return num // g, den // g


def stage_pairs(hand):
    """1段（2枚）：回す側 a・回される側 b の、順を区別した組（a≠b、20種なら380通り）。返り値 (a, b) の int 配列"""
    h = np.asarray(hand, dtype=np.int64)
    i, j = np.meshgrid(np.arange(len(h)), np.arange(len(h)), indexing="ij")
    m = i != j
    return h[i[m]], h[j[m]]


def trains(hand, stages):
    """stages 段の組を全部数え上げる。組＝回す側 stages 枚の集まりと回される側 stages 枚の集まり（全部で 2×stages 枚、
    すべて別の歯車）。どの回す側とどの回される側を組むか・段の順は比を変えないので区別しない
    （20種なら 1段 380、2段 29,070、3段 775,200 通り）。
    返り値 dict：num（回される側の積）、den（回す側の積）、r＝num/den、drv・dvn（各組の歯の数、(n, stages)）"""
    h = np.asarray(hand, dtype=np.int64)
    n = len(h)
    combs = np.array(list(combinations(range(n), stages)), dtype=np.int64)       # (C, stages)
    mask = (np.left_shift(1, combs)).sum(axis=1)
    prod = h[combs].prod(axis=1)
    I, J = np.meshgrid(np.arange(len(combs)), np.arange(len(combs)), indexing="ij")
    ok = (mask[I] & mask[J]) == 0
    di, vj = I[ok], J[ok]
    num, den = prod[vj], prod[di]
    return dict(num=num, den=den, r=num / den, drv=h[combs[di]], dvn=h[combs[vj]])


def paired_trains(hand, stages, reduce_only=False):
    """段ごとの組（どの回す側とどの回される側を組むか）まで区別した組。段の順は区別しない（段の比の集まりとして数える）。
    すべての歯車は別々（2×stages 枚）。reduce_only=True なら各段が「回される側＞回す側」（各段で速さが落ちる）の組だけ。
    20種なら 2段 58,140 通り（＝trains の29,070 × 組み方2通り）、各段が落ちる3段 581,400 通り。
    3段で reduce_only=False は数が多く重いので使わない。
    返り値 dict：a（回す側、(n, stages)）、b（回される側）、rs＝b/a（段ごとの比）、r（全体の比＝rs の積）"""
    a, b = stage_pairs(hand)
    if reduce_only:
        k = b > a; a, b = a[k], b[k]
    idx = np.array(list(combinations(range(len(a)), stages)), dtype=np.int64)
    ga, gb = a[idx], b[idx]
    srt = np.sort(np.concatenate([ga, gb], axis=1), axis=1)
    ok = (np.diff(srt, axis=1) != 0).all(axis=1)
    ga, gb = ga[ok], gb[ok]
    rs = gb / ga
    return dict(a=ga, b=gb, rs=rs, r=rs.prod(axis=1))


def distinct_ratios(num, den, lo=None, hi=None):
    """約した分数で数えた、違う比の値（小さい順の float 配列）と約した (num, den)。lo≤r≤hi で絞る"""
    rn, rd = reduce_frac(num, den)
    r = rn / rd
    m = np.ones(len(r), bool)
    if lo is not None:
        m &= rn >= lo * rd
    if hi is not None:
        m &= rn <= hi * rd
    key = np.unique(np.stack([rn[m], rd[m]], axis=1), axis=0)
    vals = key[:, 0] / key[:, 1]
    o = np.argsort(vals)
    return vals[o], key[o]


def max_gap(vals, lo, hi):
    """lo〜hi に端を足して並べたときの、隣どうしのいちばん大きい隙間：(比で見た隙間＝大÷小−1, 差で見た隙間)"""
    v = np.unique(np.concatenate([[lo], vals[(vals >= lo) & (vals <= hi)], [hi]]))
    return float((v[1:] / v[:-1]).max() - 1), float(np.diff(v).max())


def dev(r, target=TARGET):
    """目標の比からのずれ（相対）：|r − target| ÷ target"""
    return np.abs(np.asarray(r) - target) / target


def mesh_period(z1, z2):
    """歯の数 z1 と z2 の2枚で、同じ歯どうしが再びかみ合うまで：かみ合う歯の数＝最小公倍数、
    z1 の回転数＝lcm/z1、z2 の回転数＝lcm/z2（式どおり）"""
    l = int(np.lcm(z1, z2))
    return dict(lcm=l, turns1=l // z1, turns2=l // z2, gcd=int(np.gcd(z1, z2)))


def mesh_period_sim(z1, z2, max_teeth=100000):
    """確かめ用：歯を1枚ずつ送って、歯1番どうしが再びかみ合うまでの歯の数を数える"""
    for k in range(1, max_teeth + 1):
        if k % z1 == 0 and k % z2 == 0:
            return k
    return None


def bike_ratios(front=FRONT, rear=REAR):
    """自転車の比＝前÷後ろ（前の数×後ろの数 通り）。返り値 (比, 前, 後ろ) の配列"""
    F, R = np.meshgrid(np.asarray(front, float), np.asarray(rear, float), indexing="ij")
    return (F / R).ravel(), F.ravel().astype(int), R.ravel().astype(int)


def overlap_pairs(r, tol=OVERLAP_TOL):
    """比の組どうしで、大÷小−1 ≤ tol となる組の対の数"""
    r = np.sort(np.asarray(r, float))
    i, j = np.triu_indices(len(r), 1)
    return int((r[j] / r[i] - 1 <= tol + 1e-12).sum())


def usable_steps(r, tol=OVERLAP_TOL):
    """違う比として使える段の数：小さい順に並べ、段の最初の比の (1+tol) 倍以内に入る比は同じ段にまとめる。返り値 (段の数, 段の代表＝各段の最初の比)"""
    r = np.sort(np.asarray(r, float))
    reps = [r[0]]
    for x in r[1:]:
        if x > reps[-1] * (1 + tol) + 1e-12:
            reps.append(x)
    return len(reps), np.array(reps)


def jumps(seq):
    """隣どうしの比の飛び（%）：大÷小−1"""
    s = np.sort(np.asarray(seq, float))
    return (s[1:] / s[:-1] - 1) * 100


def field_check(field=None):
    """共通の場の確かめの値"""
    F = make_field() if field is None else field
    h = F["hand"]
    t1, t2, t3 = trains(h, 1), trains(h, 2), trains(h, 3)
    d1 = distinct_ratios(t1["num"], t1["den"], 1, 10)[0]
    d2 = distinct_ratios(t2["num"], t2["den"], 1, 10)[0]
    i1 = int(np.argmin(dev(t1["r"]))); i2 = int(np.argmin(dev(t2["r"]))); i3 = int(np.argmin(dev(t3["r"])))
    br = bike_ratios()[0]
    got = {
        "hand": [int(x) for x in h],
        "hand10": [int(x) for x in F["hand10"]],
        "order_first5": [int(x) for x in F["order"][:5]],
        "hand_mean": round_half_up(h.mean(), 2),
        "n_trains": [len(t1["r"]), len(t2["r"]), len(t3["r"])],
        "n_distinct_1to10": [len(d1), len(d2)],
        "mean_r1_reduce": round_half_up(t1["r"][t1["r"] > 1].mean(), 4),
        "best1": [int(t1["drv"][i1, 0]), int(t1["dvn"][i1, 0]), round_half_up(t1["r"][i1], 6)],
        "best2_r": round_half_up(t2["r"][i2], 6),
        "best3_r": round_half_up(t3["r"][i3], 6),
        "bike_mean": round_half_up(br.mean(), 4),
        "bike_minmax": [round_half_up(br.min(), 4), round_half_up(br.max(), 4)],
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
