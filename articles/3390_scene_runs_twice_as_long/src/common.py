"""共通：フォント・保存先・撮影の順番の共通の場（場の種3381）"""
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


# ---------------- 共通の場（場の種3381） ----------------
# 架空の出番の表1,000通り。1つの表は20場面×8人。場面の番号は話の順。
# 出番の表は「どの場面にだれが出るか」を、場面ごとに1つの整数（人pが出れば2のp乗を足す）で持つ。
# 待つ回＝その人の最初の出番から最後の出番までの間にある、その人の出ない場面の数。1つの表では8人の合計を見る。
FIELD_SEED = 3381
TABLES = 1000                            # 出番の表の数
SCENES = 20                              # 場面の数
PEOPLE = 8                               # 出る人の数
RATE = 0.35                              # 出番の割合
CARRY = 0.3                              # 前の場面の「出る・出ない」をそのまま引きつぐ割合（残りは RATE で新しく決める）
TRIES = 3000                             # 入れかえを試す回数（始まり1つあたり）
STARTS = 20                              # 始まりの順の数（いちばん待つ回の少ない順を採る）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "table1_first5": ["D", "BDFH", "ABFH", "CDEGH", "CDEF"],
    "table1_counts": [5, 3, 10, 9, 8, 10, 9, 10],
    "table1_story": 63,
    "table1_big_order": [1, 8, 9, 13, 18, 3, 2, 6, 11, 20, 12, 7, 5, 14, 19, 17, 15, 10, 4, 16],
    "table1_big": 41,
    "table1_swap_order": [13, 10, 15, 12, 11, 20, 19, 14, 17, 18, 16, 4, 5, 7, 6, 3, 2, 9, 1, 8],
    "first5_swap": [19, 23, 27, 30, 22],
    "appear_mean": 57.127,
    "appear_rate_pct": 35.7044,
    "formula_mean": 70.3401,
    "random_mean": 70.162,
    "story_mean": 62.684,
    "big_mean": 51.121,
    "swap_mean": 22.141,
    "swap_worst_person": 6.527,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """表ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√表の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """表ごとの値 a・b の平均どうしの割り算 a÷b と幅。同じ表どうしを対にして出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def boot_band(fn, *cols, reps=1000):
    """表ごとの値の列 cols の平均から fn で出す値と、表を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 出番の表を作る ----
def make_field(seed=FIELD_SEED, tables=TABLES, scenes=SCENES, people=PEOPLE, rate=RATE, carry=CARRY):
    """出番の表［場面×表］（整数で持つ）。だれも出ない場面には、でたらめに選んだ1人を出す"""
    u = np.random.default_rng([seed, 0]).random((tables, scenes, people))   # 新しく決めるときの値
    c = np.random.default_rng([seed, 1]).random((tables, scenes, people))   # 引きつぐかどうか
    one = np.random.default_rng([seed, 2]).integers(0, people, (tables, scenes))
    on = u < rate
    for s in range(1, scenes):
        on[:, s] = np.where(c[:, s] < carry, on[:, s - 1], on[:, s])
    M = (on * (1 << np.arange(people))).sum(2)
    return np.where(M == 0, 1 << one, M).T.astype(np.uint8 if people <= 8 else np.uint16)


def counts(M, people=PEOPLE):
    """人ごとの出番の数［人×表］"""
    return np.stack([((M >> p) & 1).sum(0) for p in range(people)]).astype(np.int64)


# ---- 待つ回を数える（X は撮る順に並べた出番の表［撮る順×表］） ----
def waiting(X):
    """撮る順の各場面で、待っている人［撮る順×表］（整数で持つ）"""
    return np.bitwise_or.accumulate(X, 0) & np.bitwise_or.accumulate(X[::-1], 0)[::-1] & ~X


def total_wait(X):
    """待つ回の8人の合計［表］"""
    return np.bitwise_count(waiting(X)).sum(0, dtype=np.int64)


def person_wait(X, people=PEOPLE):
    """人ごとの待つ回［人×表］"""
    w = waiting(X); return np.stack([((w >> p) & 1).sum(0) for p in range(people)]).astype(np.int64)


def take(M, P):
    """出番の表 M を、撮る順 P［撮る順×表］に並べる"""
    return np.take_along_axis(M, P, 0)


# ---- 撮る順の決め方 ----
def random_orders(n, tables, rng):
    """でたらめな順［撮る順×表］"""
    return np.argsort(rng.random((n, tables)), 0)


def big_first(M, people=PEOPLE):
    """出番の多い人から順に、出番を続けてまとめる。いまある場面のかたまりを、その人が出る場面と出ない場面に分け、
    出る場面どうしが隣のかたまりとつながる向きに置く。出番の数が同じ人は番号の小さい方から。かたまりの中は話の順"""
    n, T = M.shape; k = counts(M, people); P = np.empty((n, T), np.int64)
    for t in range(T):
        blocks = [list(range(n))]
        for p in np.argsort(-k[:, t], kind="stable"):
            new, tail = [], False                       # tail＝直前のかたまりが、その人の出る場面で終わっているか
            for b in blocks:
                a = [s for s in b if M[s, t] >> p & 1]; z = [s for s in b if not M[s, t] >> p & 1]
                if a and z:
                    new += [a, z] if tail else [z, a]; tail = not tail
                else:
                    new.append(b); tail = bool(a)
            blocks = new
        P[:, t] = [s for b in blocks for s in b]
    return P


def swap_search(M, rng, cost=total_wait, tries=TRIES, starts=STARTS, begin=None, pick=None):
    """入れかえで決める。始まりの順から、2つの場面をでたらめに選んで入れかえ、cost が増えなければ残す。これを tries 回。
    starts 通りの始まりのうち、cost がいちばん小さい順を返す（同じなら先の始まり）。
    cost(X, P)：X は並べた出番の表、P は順（X だけの関数でもよい。引数が2つの関数には P も渡す）。begin：始まりの順［始まり×撮る順×表］を渡すとそれを先に使う。
    pick(rng, 本数, P)：入れかえる2つの位置の選び方（決めなければ、どの2つも同じ割合）"""
    n, T = M.shape; R = T * starts; c = np.arange(R)
    P = random_orders(n, R, rng)
    if begin is not None:
        b = np.concatenate(list(begin), 1); P[:, :b.shape[1]] = b
    X = take(np.tile(M, (1, starts)), P)
    two = cost.__code__.co_argcount > 1
    f = (lambda: cost(X, P)) if two else (lambda: cost(X))
    now = f()
    for _ in range(tries):
        if pick is None:
            i = rng.integers(0, n, R); j = (i + rng.integers(1, n, R)) % n
        else:
            i, j = pick(rng, R, P)
        for Z in (P, X):
            a = Z[i, c]; Z[i, c] = Z[j, c]; Z[j, c] = a
        v = f(); bad = np.flatnonzero(v > now); now = np.minimum(now, v)
        for Z in (P, X):
            a = Z[i[bad], bad]; Z[i[bad], bad] = Z[j[bad], bad]; Z[j[bad], bad] = a
    w = now.reshape(starts, T); s = w.argmin(0); t = np.arange(T)
    return P[:, s * T + t], w[s, t]


def base_orders(M, seed=FIELD_SEED):
    """12本で共通に使う「入れかえで決めた順」と、その待つ回の合計"""
    return swap_search(M, np.random.default_rng([seed, 3]))


def random_wait(k, n=SCENES):
    """式：出番 k 回の人を n 場面の中にでたらめに置いたときの、待つ回の平均＝（k−1）×（n−k）÷（k＋1）。k が0・1なら0"""
    k = np.asarray(k, float); return np.where(k >= 1, (k - 1) * (n - k) / (k + 1), 0.0)


def least_wait(m, weight=None):
    """確かめ用：1つの表 m［場面］の、待つ回の合計の本当のいちばん小さい値。撮り終えた場面の組（2の場面数乗通り）ごとに、
    そこまでの待つ回のいちばん小さい値を、少ない組から順に表にする。weight は場面の長さ"""
    n = len(m); full = 1 << n; m = np.asarray(m).astype(np.uint16); weight = np.ones(n, int) if weight is None else weight
    U = np.zeros(full, np.uint16)
    for s in range(n):
        U[1 << s:2 << s] = U[:1 << s] | m[s]
    act = U & U[::-1]                                    # 撮り終えた場面にも残りの場面にも出番がある人
    size = np.bitwise_count(np.arange(full, dtype=np.uint32)); order = np.argsort(size, kind="stable")
    edge = np.searchsorted(size[order], np.arange(n + 2)); best = np.full(full, 1 << 14, np.int32); best[0] = 0
    for q in range(n):
        S = order[edge[q]:edge[q + 1]]
        for s in range(n):
            a = S[(S >> s & 1) == 0]
            v = best[a] + int(weight[s]) * np.bitwise_count(act[a] & ~m[s]).astype(np.int32)
            b = a | 1 << s; best[b] = np.minimum(best[b], v)
    return int(best[-1])


def field_check():
    """共通の場の確かめの値（丸める前）"""
    M = make_field(); k = counts(M); P, w = base_orders(M)
    names = lambda m: "".join("ABCDEFGH"[p] for p in range(PEOPLE) if m >> p & 1)
    B = big_first(M); r = total_wait(take(M, random_orders(SCENES, TABLES, np.random.default_rng([FIELD_SEED, 4]))))
    pw = person_wait(take(M, P))
    return {"table1_first5": [names(int(x)) for x in M[:5, 0]], "table1_counts": k[:, 0].tolist(),
            "table1_story": int(total_wait(M)[0]), "table1_big_order": (B[:, 0] + 1).tolist(),
            "table1_big": int(total_wait(take(M, B))[0]), "table1_swap_order": (P[:, 0] + 1).tolist(),
            "first5_swap": w[:5].tolist(), "appear_mean": float(k.sum(0).mean()), "appear_rate_pct": float(100 * k.mean() / SCENES),
            "formula_mean": float(random_wait(k).sum(0).mean()), "random_mean": float(r.mean()),
            "story_mean": float(total_wait(M).mean()), "big_mean": float(total_wait(take(M, B)).mean()),
            "swap_mean": float(w.mean()), "swap_worst_person": float(pw.max(0).mean())}


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
