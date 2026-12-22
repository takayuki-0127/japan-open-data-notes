"""共通：フォント・保存先・企画170の共通の場（場の種2829）"""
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


# ---------------- 企画170 共通の場（場の種2829） ----------------
# 4つの数と、足す・引く・掛ける・割るで目標の数を作るパズル。4つの数はどれも1回ずつ使い、並べ方とかっこは自由。
# 計算はすべて分数のまま（分子, 分母）の整数の組で行い、小数の誤差を入れない。
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, permutations, product
from math import factorial, gcd

FIELD_SEED = 2829
N_DRAWS = 10_000               # 1つずつ引いて出す問題の数
TARGET = 10
OPS = "+-*/"

FIELD_EXPECTED = {             # field_check() の値（企画の詳しい決まり の「共通の場の確かめの値」）
    "groups": 495, "first3": [[1, 1, 1, 1], [1, 1, 1, 2], [1, 1, 1, 3]], "orders_sum": 6561,
    "draws_first3": [[7, 5, 5, 6], [1, 2, 8, 8], [6, 7, 1, 7]], "draws_sum": 199629,
    "makes10": 447, "makes10_pct": 90.303,
    "cannot_first5": [[1, 1, 1, 1], [1, 1, 1, 2], [1, 1, 1, 3], [1, 1, 2, 2], [1, 1, 5, 9]],
    "draws_makes10": 9454, "written_total": 25069, "answers_total": 2278,
    "g1234_values_written_answers": [230, 244, 17], "g1199": ["9×(1＋1÷9)"],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 組と問題 ----
def groups(lo=1, hi=9):
    """lo〜hi から重複ありで選ぶ4つの数の組（小さい順の4つ組、辞書の順）。1〜9 なら495組"""
    return list(combinations_with_replacement(range(lo, hi + 1), 4))


def n_orders(g):
    """1つずつ引いたときに組 g になる並びの数（24÷同じ数の個数の階乗）"""
    m = 24
    for c in Counter(g).values():
        m //= factorial(c)
    return m


def make_field(seed=FIELD_SEED, n=N_DRAWS, lo=1, hi=9):
    """場：groups＝全部の組、orders＝組ごとの並びの数、draws＝1つずつ引いた問題 n 問（n×4 の整数を1度に引く）"""
    rng = np.random.default_rng(seed)
    gs = groups(lo, hi)
    return {"groups": gs, "orders": [n_orders(g) for g in gs], "draws": rng.integers(lo, hi + 1, size=(n, 4))}


# ---- 分数の計算 ----
def _norm(n, d):
    if d < 0:
        n, d = -n, -d
    g = gcd(n, d)
    return (n // g, d // g)


def calc(x, op, y):
    """分数 x＝(分子, 分母) と y の計算。0で割るときは None"""
    a, b = x; c, d = y
    if op == "+":
        return _norm(a * d + c * b, b * d)
    if op == "-":
        return _norm(a * d - c * b, b * d)
    if op == "*":
        return _norm(a * c, b * d)
    return None if c == 0 else _norm(a * d, b * c)


def _ok(v, frac, neg):
    return v is not None and (frac or v[1] == 1) and (neg or v[0] >= 0)


# ---- 作れる数 ----
@lru_cache(maxsize=None)
def _vals(t, ops, frac, neg):
    """小さい順の数の並び t を全部1回ずつ使って作れる値の集まり"""
    if len(t) == 1:
        return frozenset([(t[0], 1)])
    out = set(); seen = set()
    for m in range(1, 2 ** len(t) - 1):
        a = tuple(t[i] for i in range(len(t)) if m >> i & 1)
        if a in seen:
            continue
        seen.add(a)
        b = tuple(t[i] for i in range(len(t)) if not m >> i & 1)
        for x in _vals(a, ops, frac, neg):
            for y in _vals(b, ops, frac, neg):
                for op in ops:
                    v = calc(x, op, y)
                    if _ok(v, frac, neg):
                        out.add(v)
    return frozenset(out)


def values(g, ops=OPS, frac=True, neg=True):
    """組 g で作れる値の集まり（分子, 分母）。frac=False：途中も答えも整数だけ、neg=False：途中も答えも0以上だけ"""
    return _vals(tuple(sorted(g)), ops, frac, neg)


def makes(g, target=TARGET, **kw):
    return (target, 1) in values(g, **kw)


def values_no_paren(g, ops=OPS):
    """かっこを使わない式（掛け算と割り算を先に、同じ強さは左から）で作れる値の集まり。数の並べ方は自由"""
    out = set()
    for p in set(permutations(g)):
        for o in product(ops, repeat=3):
            terms = [(1, (p[0], 1))]; bad = False
            for op, n in zip(o, p[1:]):
                if op in "+-":
                    terms.append((1 if op == "+" else -1, (n, 1)))
                else:
                    v = calc(terms[-1][1], op, (n, 1))
                    if v is None:
                        bad = True; break
                    terms[-1] = (terms[-1][0], v)
            if bad:
                continue
            tot = (0, 1)
            for s, v in terms:
                tot = calc(tot, "+" if s > 0 else "-", v)
            out.add(tot)
    return out


# ---- 答えの式の数（まとめない） ----
@lru_cache(maxsize=None)
def _count(t, ops, frac, neg):
    if len(t) == 1:
        return {(t[0], 1): 1}
    out = Counter()
    for m in range(1, 2 ** len(t) - 1):
        a = tuple(t[i] for i in range(len(t)) if m >> i & 1)
        b = tuple(t[i] for i in range(len(t)) if not m >> i & 1)
        for x, cx in _count(a, ops, frac, neg).items():
            for y, cy in _count(b, ops, frac, neg).items():
                for op in ops:
                    v = calc(x, op, y)
                    if _ok(v, frac, neg):
                        out[v] += cx * cy
    return out


def count_written(g, target=TARGET, ops=OPS, frac=True, neg=True):
    """まとめない数え方：数の並べ方・計算の種類・計算する順（かっこの付け方5通り）のどれかが違えば別の式。
    同じ数どうしを入れかえただけの式は、書くと同じなので1つ。4つとも違う数なら式は全部で24×64×5＝7,680通り"""
    c = _count(tuple(sorted(g)), ops, frac, neg).get((target, 1), 0)
    k = 24 // n_orders(g)          # 同じ数の入れかえの分
    assert c % k == 0
    return c // k


# ---- 答えの式の数（まとめる） ----
# 式を (向き, かたち) で表す。かたち：("n", 数) / ("s", ((符号, かたち), …)) 足し引きの並び / ("p", ((±1, かたち), …)) 掛け割りの並び
def _selfneg(k):
    """符号を逆にしても同じかたち（3−3 など）か"""
    if k[0] == "s":
        return k[1] == _negate(k[1])
    if k[0] == "p":
        return any(_selfneg(f) for _, f in k[1])
    return False


def _negate(terms):
    return tuple(sorted((s if _selfneg(f) else -s, f) for s, f in terms))


def _join(x, op, y, mode):
    (sx, kx), (sy, ky) = x, y
    if mode == "swap":                       # 足す・掛けるの左右の入れかえだけをまとめる
        return (1, (op,) + (tuple(sorted((kx, ky))) if op in "+*" else (kx, ky)))
    if op in "+-":
        terms = []
        for s, k in ((sx, kx), (sy if op == "+" else -sy, ky)):
            if k[0] == "s":
                terms += [(s * s2 if not _selfneg(f) else 1, f) for s2, f in k[1]]
            else:
                terms.append((1 if _selfneg(k) else s, k))
        t = tuple(sorted(terms)); u = _negate(t)
        return (1, ("s", t)) if t >= u else (-1, ("s", u))
    fac = []
    for e, k in ((1, kx), (1 if op == "*" else -1, ky)):
        fac += [(e * e2, f) for e2, f in k[1]] if k[0] == "p" else [(e, k)]
    if mode == "one":                        # 1を掛けるのと1で割るのも同じとみる
        fac = [(1, f) if f == ("n", 1) else (e, f) for e, f in fac]
    k = ("p", tuple(sorted(fac)))
    return (1 if _selfneg(k) else sx * sy, k)


@lru_cache(maxsize=None)
def _forms(t, mode):
    if len(t) == 1:
        return {(1, ("n", t[0])): (t[0], 1)}
    out = {}; seen = set()
    for m in range(1, 2 ** len(t) - 1):
        a = tuple(t[i] for i in range(len(t)) if m >> i & 1)
        if a in seen:
            continue
        seen.add(a)
        b = tuple(t[i] for i in range(len(t)) if not m >> i & 1)
        for x, vx in _forms(a, mode).items():
            for y, vy in _forms(b, mode).items():
                for op in OPS:
                    v = calc(vx, op, vy)
                    if v is not None:
                        out[_join(x, op, y, mode)] = v
    return out


def answers(g, target=TARGET, mode="order"):
    """まとめる数え方の答えの式の並び。
    mode="order"（既定）：足し引きの並びの順、掛け割りの並びの順、それで決まるかっこの付け方、引く向きを2か所で逆にしただけ、の違いをまとめる
    mode="swap"：足す・掛けるの左右の入れかえだけをまとめる
    mode="one"：order に加えて、1を掛けるのと1で割るのも同じとみる"""
    return sorted((f for f, v in _forms(tuple(sorted(g)), mode).items() if v == (target, 1)), key=repr)


def has_div(form):
    """order・one の式に割り算があるか"""
    k = form[1]
    if k[0] == "n":
        return False
    return any((k[0] == "p" and e < 0) or has_div((1, f)) for e, f in k[1])


def text(form):
    """order・one の式を読める文字にする（例 9×(1＋1÷9)）"""
    s, k = form
    if k[0] == "n":
        return ("" if s > 0 else "−") + str(k[1])
    if k[0] == "s":
        t = sorted([(s * e, f) for e, f in k[1]], key=lambda z: -z[0])
        return "".join(("" if i == 0 and e > 0 else "＋" if e > 0 else "−") + text((1, f)) for i, (e, f) in enumerate(t))
    fs = [[e, 1, f] for e, f in sorted(k[1], key=lambda z: -z[0])]
    if s < 0:                                # 引く向きを1か所だけ逆にして符号を合わせる
        next(z for z in fs if z[2][0] == "s")[1] = -1
    if fs[0][0] < 0:
        raise ValueError("割る数だけの並びはない")
    return "".join(("" if i == 0 else "×" if e > 0 else "÷") + (f"({text((q, f))})" if f[0] == "s" else text((1, f)))
                   for i, (e, q, f) in enumerate(fs))


def field_check():
    """共通の場の確かめの値"""
    F = make_field(); gs = F["groups"]
    ok = [makes(g) for g in gs]
    wr = [count_written(g) for g in gs]; an = [len(answers(g)) for g in gs]
    okd = {g: o for g, o in zip(gs, ok)}
    dr = [okd[tuple(sorted(int(v) for v in r))] for r in F["draws"]]
    return {
        "groups": len(gs), "first3": [list(g) for g in gs[:3]], "orders_sum": sum(F["orders"]),
        "draws_first3": F["draws"][:3].tolist(), "draws_sum": int(F["draws"].sum()),
        "makes10": sum(ok), "makes10_pct": round_half_up(sum(ok) / len(gs) * 100, 4),
        "cannot_first5": [list(g) for g, o in zip(gs, ok) if not o][:5],
        "draws_makes10": sum(dr),
        "written_total": sum(wr), "answers_total": sum(an),
        "g1234_values_written_answers": [len(values((1, 2, 3, 4))), count_written((1, 2, 3, 4)), len(answers((1, 2, 3, 4)))],
        "g1199": [text(f) for f in answers((1, 1, 9, 9))],
    }


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
