"""共通：フォント・保存先・企画151の共通の場（場の種2601）"""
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

# ---------------- 企画151 共通の場（場の種2601） ----------------
# 架空のまっすぐな通り（長さ1,000m、左端0m・右端1,000m）に客10,000人が住む。売り場は通りの上の
# 1mおきの点（0, 1, …, 1,000m の1,001か所）に置く。客はいちばん近い売り場へ行く（距離が同じなら等分）。
# 場面によって、四角い会場（100m×100m、売り場は1mおきの格子点 101×101 か所）に客10,000人を置く。
FIELD_SEED = 2601
N_CUST = 10_000                # 客の数（通り・四角い会場とも）
STREET = 1000.0                # 通りの長さ（m）
SPOTS = np.arange(0, 1001, dtype=float)    # 売り場を置ける所（1mおき）
SKEW_SHARE = 0.6               # 片寄った置き方：客の6割が左3分の1に住む
SKEW_EDGE = STREET / 3         # 左3分の1の境（333.33…m）
SQUARE = 100.0                 # 四角い会場の1辺（m）
SQ_SPOTS = np.arange(0, 101, dtype=float)  # 四角い会場の売り場の座標（1mおき）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_151.md の「共通の場の確かめの値」）
    "x_first3": [219.47, 461.474, 552.728], "skew_first3": [264.662, 818.122, 503.989], "skew_left_n": 6028,
    "x_mean": 501.607, "x_median": 503.119, "skew_mean": 367.219, "skew_median": 278.112, "sq_first": [33.047, 76.226],
    "share_quarter": [49.55, 50.45], "dist_quarter": 125.541, "dist_center": 249.174, "br_250": [251.0, 75.41],
    "settle2": [503.0, 503.0], "settle2_moves": 250,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, n=N_CUST):
    """客の住む所を作る。乱数を引く順番（各 n 個ずつ、この順）：
    ① 通りの客（一様）x：一様 0〜1,000m
    ② 片寄りの組 g：一様 0〜1（g < 0.6 なら左3分の1に住む）
    ③ 片寄りの位置 r：一様 0〜1（左の組は r×1,000/3、右の組は 1,000/3＋r×2,000/3）
    ④ 四角い会場の客の横 X：一様 0〜100m
    ⑤ 四角い会場の客の縦 Y：一様 0〜100m
    返り値 dict：x（一様）、skew（片寄り）、left（左3分の1の組か）、g、r（片寄りを作り直す確かめ用）、X、Y。
    どれも引いた順のまま（並べ替えない）"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, STREET, n)
    g = rng.uniform(0.0, 1.0, n)
    r = rng.uniform(0.0, 1.0, n)
    left = g < SKEW_SHARE
    skew = np.where(left, r * SKEW_EDGE, SKEW_EDGE + r * (STREET - SKEW_EDGE))
    X = rng.uniform(0.0, SQUARE, n)
    Y = rng.uniform(0.0, SQUARE, n)
    return dict(x=x, skew=skew, left=left, g=g, r=r, X=X, Y=Y)


# ---------------- 通りの上 ----------------
def _assign(d, tie="half", order=None, cutoff=None):
    """距離の表 d（客×売り場）から、客ごとの行き先の重み（客×売り場、行の合計は来る客なら1・来ない客は0）
    tie="half"：距離が同じなら等分。tie="first"：距離が同じなら先に置いた側（order の小さい方）へ全部
    cutoff：いちばん近い売り場まで cutoff m より遠い客は来ない（ちょうど cutoff は来る）"""
    dmin = d.min(axis=1, keepdims=True)
    near = d == dmin
    if tie == "first":
        n = d.shape[1]
        rank = np.arange(n) if order is None else np.asarray(order)
        big = np.where(near, rank[None, :], n + 10**6)
        w = (big == big.min(axis=1, keepdims=True)).astype(float)
    else:
        w = near / near.sum(axis=1, keepdims=True)
    if cutoff is not None:
        w = w * (dmin <= cutoff)
    return w


def shares_line(x, stores, tie="half", order=None, cutoff=None):
    """通りの客 x と売り場の位置 stores（並び順のまま）で数える。
    返り値 dict：share（売り場ごとの取り分＝来る客÷客全員）、come（来る客の割合）、
    dist_total（来る客の歩く距離の合計、m）、dist_mean（来る客1人あたりの歩く距離、m）、
    dist_all_mean（来ない客も含めた全員でのいちばん近い売り場までの距離の平均、m）"""
    s = np.asarray(stores, dtype=float)
    d = np.abs(np.asarray(x)[:, None] - s[None, :])
    w = _assign(d, tie, order, cutoff)
    come = w.sum(axis=1) > 0
    dmin = d.min(axis=1)
    n = len(x)
    return dict(share=w.sum(axis=0) / n, come=come.mean(), dist_total=float(dmin[come].sum()),
                dist_mean=float(dmin[come].mean()) if come.any() else np.nan, dist_all_mean=float(dmin.mean()))


def response_line(xs_sorted, others, spots=SPOTS, tie="half", cutoff=None):
    """ほかの売り場が others にあるとき、新しい売り場を spots の各点に置いた場合の取り分（客全員に対する割合）。
    xs_sorted は並べた客の位置。区間の端にちょうど客がいることはない（連続の乱数）として、区間の数え上げで出す。
    同じ点に置くと、その点の売り場の受け持ちを（その点の数＋1）で等分（tie="half"）、tie="first" なら0"""
    xs = xs_sorted
    n = len(xs)
    o = np.sort(np.asarray(others, dtype=float))
    u, m = np.unique(o, return_counts=True)
    c = np.asarray(spots, dtype=float)
    k = np.searchsorted(u, c, side="left")          # u[k-1] < c <= u[k]
    same = (k < len(u)) & (u[np.minimum(k, len(u) - 1)] == c)
    # 重ならないとき：左右の隣
    Lft = np.where(k > 0, u[np.maximum(k - 1, 0)], -np.inf)
    Rgt = np.where(k < len(u), u[np.minimum(k, len(u) - 1)], np.inf)
    lo = np.where(np.isfinite(Lft), (Lft + c) / 2, 0.0)
    hi = np.where(np.isfinite(Rgt), (c + Rgt) / 2, STREET)
    # 重なるとき：その点の受け持ち（隣は u[k-1] と u[k+1]）
    kk = np.minimum(k, len(u) - 1)
    L2 = np.where(kk > 0, u[np.maximum(kk - 1, 0)], -np.inf)
    R2 = np.where(kk + 1 < len(u), u[np.minimum(kk + 1, len(u) - 1)], np.inf)
    lo = np.where(same, np.where(np.isfinite(L2), (L2 + c) / 2, 0.0), lo)
    hi = np.where(same, np.where(np.isfinite(R2), (c + R2) / 2, STREET), hi)
    if cutoff is not None:
        lo = np.maximum(lo, c - cutoff); hi = np.minimum(hi, c + cutoff)
    cnt = (np.searchsorted(xs, hi, side="right") - np.searchsorted(xs, lo, side="left")).astype(float)
    cnt = np.maximum(cnt, 0.0)
    if tie == "first":
        cnt = np.where(same, 0.0, cnt)
    else:
        cnt = np.where(same, cnt / (m[kk] + 1), cnt)
    return cnt / n


def pick(spots, val, current=None):
    """取り分がいちばん大きい点を選ぶ（差が 1e-12 以内は同じとみる）。
    同じ値が並ぶとき：今の位置が入っていれば動かない → 今の位置にいちばん近い点 → 小さい方"""
    best = val.max()
    cand = spots[val >= best - 1e-12]
    if current is not None:
        if np.any(cand == current):
            return float(current), float(best)
        dd = np.abs(cand - current)
        cand = cand[dd == dd.min()]
    return float(cand.min()), float(best)


def best_response_line(x, others, spots=SPOTS, tie="half", cutoff=None, current=None):
    """いちばん良い位置と、その取り分"""
    xs = np.sort(np.asarray(x))
    val = response_line(xs, others, spots, tie, cutoff)
    return pick(np.asarray(spots, dtype=float), val, current)


def init_positions(n):
    """n個の売り場の始めの位置：(i−0.5)/n×1,000m を四捨五入（n=2 で 250・750、n=3 で 167・500・833）"""
    return [round_half_up((i - 0.5) / n * STREET, 0) for i in range(1, n + 1)]


def dynamics(x, init, moves=2000, tie="half", cutoff=None, spots=SPOTS, order=None):
    """交互に動かす：売り場1, 2, …, n, 1, 2, … の順に1回に1つずつ、ほかの位置を見ていちばん良い点へ動く
    （pick の決まり）。n回続けてどれも動かなければ「落ち着いた」として止める。
    order：tie="first" のときの置いた順（既定は売り場の番号の順）。動いた売り場は、その回からいちばんあとに置いたものとする。
    返り値 dict：pos（各回のあとの位置、(回数+1)×n）、share（各回のあとの取り分）、settled（落ち着いたか）、
    moves（数えた回数）"""
    xs = np.sort(np.asarray(x))
    pos = [list(map(float, init))]
    n = len(init)
    sh = [shares_line(x, pos[-1], tie, None if order is None else list(order), cutoff)["share"]]
    still = 0
    settled = False
    rank = list(range(n)) if order is None else list(order)
    for t in range(moves):
        i = t % n
        p = list(pos[-1])
        others = p[:i] + p[i + 1:]
        if tie == "first":
            # 先に置いた側へ行く決まり：動く売り場は、重なる相手より後に置いたものとして数える
            val = response_line(xs, others, spots, "first", cutoff)
        else:
            val = response_line(xs, others, spots, "half", cutoff)
        newp, _ = pick(np.asarray(spots, dtype=float), val, p[i])
        if newp == p[i]:
            still += 1
        else:
            still = 0
            rank[i] = max(rank) + 1          # 動いた売り場は「いちばんあとに置いた」とする（tie="first" で使う）
        p[i] = newp
        pos.append(p)
        sh.append(shares_line(x, p, tie, rank, cutoff)["share"])
        if still >= n:
            settled = True
            break
    return dict(pos=np.array(pos), share=np.array(sh), settled=settled, moves=len(pos) - 1)


# ---------------- 四角い会場 ----------------
def shares_square(X, Y, stores, metric="straight", tie="half", order=None):
    """四角い会場の取り分。metric="straight"：まっすぐの距離、"aisle"：通路に沿った距離（縦＋横）。
    返り値 dict：share、dist_mean（全員のいちばん近い売り場までの距離の平均）、tie_share（距離が同じ売り場が
    2つ以上ある客の割合）"""
    s = np.asarray(stores, dtype=float)
    dx = np.abs(np.asarray(X)[:, None] - s[None, :, 0]); dy = np.abs(np.asarray(Y)[:, None] - s[None, :, 1])
    d = np.hypot(dx, dy) if metric == "straight" else dx + dy
    w = _assign(d, tie, order)
    dmin = d.min(axis=1)
    return dict(share=w.sum(axis=0) / len(X), dist_mean=float(dmin.mean()),
                tie_share=float(((d == dmin[:, None]).sum(axis=1) > 1).mean()))


def response_square(X, Y, others, metric="straight", tie="half", chunk=200):
    """ほかの売り場が others（[(x, y), …]）にあるとき、新しい売り場を格子点 101×101 の各点に置いた取り分（101×101）。
    重いので chunk 点ずつ数える（1回 約2〜7秒）"""
    X = np.asarray(X); Y = np.asarray(Y)
    o = np.asarray(others, dtype=float).reshape(-1, 2)
    if metric == "straight":
        do = np.hypot(X[:, None] - o[None, :, 0], Y[:, None] - o[None, :, 1]).min(axis=1)
    else:
        do = (np.abs(X[:, None] - o[None, :, 0]) + np.abs(Y[:, None] - o[None, :, 1])).min(axis=1)
    gx, gy = np.meshgrid(SQ_SPOTS, SQ_SPOTS, indexing="ij")
    cx, cy = gx.ravel(), gy.ravel()
    out = np.empty(len(cx))
    for a in range(0, len(cx), chunk):
        bx, by = cx[a:a + chunk], cy[a:a + chunk]
        if metric == "straight":
            dc = np.hypot(X[:, None] - bx[None], Y[:, None] - by[None])
        else:
            dc = np.abs(X[:, None] - bx[None]) + np.abs(Y[:, None] - by[None])
        win = (dc < do[:, None]).sum(axis=0).astype(float)
        eq = (dc == do[:, None]).sum(axis=0).astype(float)
        if tie == "half":
            # 等分：同じ距離の客は、新しい売り場と、同じ距離のほかの売り場の数で割る
            if len(o) == 1:
                win = win + eq / 2
            else:
                if metric == "straight":
                    dd = np.hypot(X[:, None] - o[None, :, 0], Y[:, None] - o[None, :, 1])
                else:
                    dd = np.abs(X[:, None] - o[None, :, 0]) + np.abs(Y[:, None] - o[None, :, 1])
                k = (dd == do[:, None]).sum(axis=1).astype(float)
                win = win + ((dc == do[:, None]) / (k[:, None] + 1)).sum(axis=0)
        out[a:a + chunk] = win / len(X)
    return out.reshape(len(SQ_SPOTS), len(SQ_SPOTS))


def field_check(field=None):
    """共通の場の確かめの値"""
    F = make_field() if field is None else field
    x = F["x"]
    q = shares_line(x, [250, 750])
    c = shares_line(x, [500, 500])
    br = best_response_line(x, [250])
    dy = dynamics(x, init_positions(2))
    got = {
        "x_first3": [round_half_up(v, 3) for v in x[:3]],
        "skew_first3": [round_half_up(v, 3) for v in F["skew"][:3]],
        "skew_left_n": int(F["left"].sum()),
        "x_mean": round_half_up(x.mean(), 3),
        "x_median": round_half_up(q_inv(x, 0.5), 3),
        "skew_mean": round_half_up(F["skew"].mean(), 3),
        "skew_median": round_half_up(q_inv(F["skew"], 0.5), 3),
        "sq_first": [round_half_up(F["X"][0], 3), round_half_up(F["Y"][0], 3)],
        "share_quarter": [round_half_up(v * 100, 2) for v in q["share"]],
        "dist_quarter": round_half_up(q["dist_mean"], 3),
        "dist_center": round_half_up(c["dist_mean"], 3),
        "br_250": [br[0], round_half_up(br[1] * 100, 2)],
        "settle2": [float(v) for v in dy["pos"][-1]],
        "settle2_moves": int(dy["moves"]),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
