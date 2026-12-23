"""共通：フォント・保存先・部品の相手選びの共通の場（場の種3273）"""
from pathlib import Path
import logging, math, warnings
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


# ---------------- 共通の場（場の種3273） ----------------
# 架空の穴と軸。寸法は「それぞれの基準の寸法との差」で書く。穴の散らばり（標準偏差）を1目盛りとし、軸の散らばりは1.3。
# すき間＝穴−軸（基準のすき間との差。0がちょうど合う組）。1度に1,000個ずつ組むことを4,000回くり返す。
FIELD_SEED = 3273
LOTS = 4000                              # くり返しの回数（どの組み方でも同じ部品を使う）
PARTS = 1000                             # 1度に組む穴の数と軸の数
SD_HOLE, SD_SHAFT = 1.0, 1.3
MORE_HOLES, MORE_SHAFTS = 100, 500       # 足すときに使う穴と軸（1回あたり）
REACH = 2.0                              # 等しい幅の組は−2〜+2を等分する（外側は両端の組に入れる）
GROUPS = (1, 3, 5, 10)
MAIN = 5                                 # 主な組の数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first5_hole": [0.6432, -0.5813, -1.0978, -0.8184, 0.1704],
    "first5_shaft": [-0.2682, 0.658, -0.3208, -0.4767, -0.2705],
    "first3_more_hole": [1.0756, -1.2614, 0.3479],
    "first3_more_shaft": [-0.0889, 0.5822, 2.055],
    "mean_hole": -0.0012,
    "sd_hole": 1.0,
    "mean_shaft": -0.0004,
    "sd_shaft": 1.3001,
    "g1_sd": 1.6405,
    "g1_left_pct": 0.0,
    "g3_sd": 0.7376,
    "g3_left_pct": 10.3662,
    "lot1_g5_hole": [110, 224, 319, 224, 123],
    "lot1_g5_shaft": [179, 189, 249, 204, 179],
    "g5_sd": 0.4775,
    "g5_left_pct": 12.7043,
    "g10_sd": 0.2887,
    "g10_left_pct": 13.531,
    "g5_same_count_sd": 0.6022,
    "g5_same_count_left_pct": 0.0,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols の平均から fn で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = np.stack([np.asarray(x, float) for x in cols], 1); g = np.random.default_rng(1); n = len(c)
    r = np.array([fn(*c[g.integers(0, n, n)].mean(0)) for _ in range(reps)])
    return float(fn(*c.mean(0))), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, lots=LOTS, parts=PARTS, sd_shaft=SD_SHAFT, shift=0.0):
    """穴の寸法と軸の寸法［回×個］。shift は軸の平均のずれ"""
    H = np.random.default_rng([seed, 0]).normal(0, SD_HOLE, (lots, parts))
    A = np.random.default_rng([seed, 1]).normal(0, 1, (lots, parts)) * sd_shaft + shift
    return H, A


def more_parts(seed=FIELD_SEED, lots=LOTS):
    """足すときに使う穴［回×100］と軸［回×500］"""
    return (np.random.default_rng([seed, 2]).normal(0, SD_HOLE, (lots, MORE_HOLES)),
            np.random.default_rng([seed, 3]).normal(0, 1, (lots, MORE_SHAFTS)) * SD_SHAFT)


# ---- 組に分ける（どれも組の番号0〜g−1を返す） ----
def even_cuts(g=MAIN, reach=REACH):
    """等しい幅の区切り（g−1個）：−reach〜+reach を g 等分した内側の境"""
    return -reach + 2 * reach / g * np.arange(1, g)


def by_cuts(x, cuts):
    """区切りの値で分ける。cuts は全部の回で同じ1列か、回ごとの［回×(g−1)］。境ちょうどは上の組"""
    cuts = np.asarray(cuts); out = np.zeros(x.shape, np.uint8)
    for k in range(cuts.shape[-1]):
        out += x >= (cuts[k] if cuts.ndim == 1 else cuts[:, k][:, None])
    return out


def by_rank(x, g=MAIN):
    """その回の寸法の順位で、等しい個数に分ける"""
    n = x.shape[1]; o = np.argsort(x, 1); out = np.empty(x.shape, np.uint8)
    np.put_along_axis(out, o, np.broadcast_to((np.arange(n) * g // n).astype(np.uint8), x.shape), 1)
    return out


# ---- 同じ番号の組どうしで組む ----
def counts(gr, g):
    """組ごとの個数［回×組］"""
    R = len(gr); return np.bincount((gr + np.arange(R)[:, None] * g).ravel(), minlength=R * g).reshape(R, g)


def pair_up(H, A, gh, ga, g=MAIN):
    """同じ番号の組の中で、来た順に1個ずつ組む。数の足りない側に合わせ、あとは残る。
    戻り値：gap・lot・group（組んだ組ごとのすき間・回・組の番号）と、nh・na・made（回×組の穴・軸・組んだ数）"""
    nh, na = counts(gh, g), counts(ga, g); m = np.minimum(nh, na); R = np.arange(len(H))[:, None]

    def front(x, gr, cnt):
        o = np.argsort(gr, 1, kind="stable"); gs = np.take_along_axis(gr, o, 1)
        first = np.cumsum(cnt, 1) - cnt
        keep = np.arange(x.shape[1]) - first[R, gs] < m[R, gs]
        return np.take_along_axis(x, o, 1)[keep]
    cell = np.repeat(np.arange(m.size), m.ravel())
    return {"gap": front(H, gh, nh) - front(A, ga, na), "lot": cell // g, "group": cell % g, "nh": nh, "na": na, "made": m}


def left_pct(P):
    """相手がなくて残った穴の割合（%、回ごと）"""
    n = P["nh"].sum(1); return 100 * (n - P["made"].sum(1)) / n


def gap_sums(P):
    """回ごとの、組んだ数・すき間の合計・すき間の2乗の合計"""
    R = len(P["nh"]); f = lambda w=None: np.bincount(P["lot"], w, minlength=R).astype(float)
    return f(), f(P["gap"]), f(P["gap"] ** 2)


def sd_of(n, s, q):
    """数・合計・2乗の合計から標準偏差（全部の回の組をまとめた1つの散らばり）"""
    return math.sqrt(q / n - (s / n) ** 2)


def pick_from_box(H, A, box):
    """軸を来た順に取り、手持ちの穴 box 個からすき間がいちばん0に近い穴を選ぶ。使った穴の所へ次の穴を1個足す。
    H は［回×(軸の数＋box−1)以上］。戻り値：すき間［回×軸の順］と、終わりに手持ちに残った穴［回×(box−1)］"""
    R, n = A.shape; hand = H[:, :box].copy(); r = np.arange(R); gap = np.empty((R, n))
    for i in range(n):
        j = np.abs(hand - A[:, i][:, None]).argmin(1); gap[:, i] = hand[r, j] - A[:, i]
        if i < n - 1:
            hand[r, j] = H[:, box + i]
        else:
            keep = np.ones(hand.shape, bool); keep[r, j] = False
    return gap, hand[keep].reshape(R, box - 1)


# ---- 式 ----
def below(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def share_in(cuts, sd, mean=0.0):
    """区切りごとに入る割合（式）"""
    c = [0.0] + [below((x - mean) / sd) for x in cuts] + [1.0]; return np.diff(c)


def left_formula(g, reach=REACH, sd_shaft=SD_SHAFT, shift=0.0):
    """個数がとても多いときの、残る穴の割合（%）＝組ごとの割合の差のうち、穴が多い分の合計"""
    c = even_cuts(g, reach); return float(100 * np.maximum(share_in(c, SD_HOLE) - share_in(c, sd_shaft, shift), 0).sum())


def field_check():
    """共通の場の確かめの値（丸める前）"""
    H, A = make_field(); H2, A2 = more_parts()
    g = {"first5_hole": H[0, :5].tolist(), "first5_shaft": A[0, :5].tolist(), "first3_more_hole": H2[0, :3].tolist(),
         "first3_more_shaft": A2[0, :3].tolist(), "mean_hole": float(H.mean()), "sd_hole": float(H.std()),
         "mean_shaft": float(A.mean()), "sd_shaft": float(A.std())}
    for k in GROUPS:
        P = pair_up(H, A, by_cuts(H, even_cuts(k)), by_cuts(A, even_cuts(k)), k); c = gap_sums(P)
        if k == MAIN:
            g["lot1_g5_hole"] = P["nh"][0].tolist(); g["lot1_g5_shaft"] = P["na"][0].tolist()
        g["g%d_sd" % k] = sd_of(*[x.sum() for x in c]); g["g%d_left_pct" % k] = float(left_pct(P).mean())
    P = pair_up(H, A, by_rank(H), by_rank(A)); g["g5_same_count_sd"] = sd_of(*[x.sum() for x in gap_sums(P)])
    g["g5_same_count_left_pct"] = float(left_pct(P).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
