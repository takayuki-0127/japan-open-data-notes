"""共通：フォント・保存先・企画169の共通の場（場の種2817）"""
from pathlib import Path
import logging, warnings
from functools import lru_cache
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


# ---------------- 企画169 共通の場（場の種2817） ----------------
# 架空の盤のゲーム：盤に b 本の列があり、列ごとに 1〜9点のコマが奥まで並ぶ（全部見えている）。
# 2人が交互に、どれか1つの列の先頭のコマを取り、その点を得る。取るとその列の次のコマが先頭に出る。
# 40手で終わり、点の合計が多い方の勝ち。「1手で選べる手」＝コマの残る列の数。
FIELD_SEED = 2817
B_DEF = 10                     # 対局で使う盤の列の数（1手で選べる手）
B_COUNT = 20                   # 局面の数を数える盤の列の数
PLIES = 40                     # 1局の手の数（2人合わせて）
LEN = 60                       # 1列のコマの数（既定では尽きない）
PT_MAX = 9                     # コマの点は 1〜9 の整数（一様）
SIGMA = 2.0                    # 局面の良さの見込みの誤差の標準偏差（点）
US_PER_POS = 10                # 1つの局面を調べる時間 10µs（置いた値）
TAB = 1 << 20                  # 誤差の表の長さ
NONE = -1.0e6                  # 尽きた列（選べない）の印


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


class Boards:
    """盤 n 枚。引く順：①コマの点（盤・列・奥行き）②誤差の番号（席2・盤・列・取った数）③誤差の表。
    lengths を渡すと、列 i は lengths[盤, i] 個で尽きる"""
    def __init__(self, seed=FIELD_SEED, n=500, b=B_DEF, lengths=None):
        rng = np.random.default_rng(seed)
        self.n, self.b = n, b
        self.pt = rng.integers(1, PT_MAX + 1, (n, b, LEN)).astype(np.float32)
        self.key = rng.integers(0, TAB, (2, n, b, LEN + 1))
        self.tab = rng.standard_normal(TAB).astype(np.float32)
        if lengths is not None:
            self.pt[np.arange(LEN)[None, None, :] >= np.asarray(lengths)[:, :, None]] = NONE


@lru_cache(None)
def layers(b, d):
    """根から k 手で着く盤の面（列ごとの取った数の組）を1つずつ。順の違う手で着く同じ面は1つにまとめる。
    返り値：lay[k]（面×列）、child[k][面, 列]＝次の面の番号、par[k]＝(前の面, 列)"""
    lay, child, par = [np.zeros((1, b), np.int64)], [], [None]
    for k in range(d):
        idx, rows, p = {}, [], []
        ch = np.empty((len(lay[-1]), b), np.int64)
        for s, c in enumerate(lay[-1].tolist()):
            for i in range(b):
                c[i] += 1
                t = tuple(c)
                j = idx.get(t)
                if j is None:
                    j = idx[t] = len(rows); rows.append(t); p.append((s, i))
                ch[s, i] = j
                c[i] -= 1
        lay.append(np.array(rows)); child.append(ch); par.append(np.array(p))
    return lay, child, par


def _leaf_err(bd, sel, seat, taken, d, sigma):
    """深さ d の面ごとの見込みの誤差（席 seat の相手から見た点）"""
    lay, _, par = layers(bd.b, d)
    n, b = taken.shape
    if sigma == 0:
        return np.zeros((n, len(lay[d])), np.float32)
    K = bd.key[seat][sel[:, None, None], np.arange(b)[None, :, None], taken[:, :, None] + np.arange(d + 1)[None, None, :]]
    H = K[:, :, 0].sum(1)[:, None]
    step = (K[:, :, 1:] - K[:, :, :-1]).reshape(n, -1)
    for k in range(1, d + 1):
        p = par[k]
        H = H[:, p[:, 0]] + step[:, p[:, 1] * d + lay[k - 1][p[:, 0], p[:, 1]]]
    return np.float32(sigma) * bd.tab[H & (TAB - 1)]


def soft_weights(q, h):
    """選ばれる割合：見込みが h 点よい手ほど2倍選ばれやすい"""
    w = np.exp2((q - q.max(-1, keepdims=True)) / h)
    return w / w.sum(-1, keepdims=True)


def read_moves(bd, taken, depth, seat=0, sigma=SIGMA, remain=PLIES, opp_h=None, sel=None):
    """全部読む：手ごとの値（その手で得る点＋そのあと depth 手目までの点差の見込み、指す側から見た点）を 盤×列 で返す。
    同じ面を1つにまとめて計算するだけで、1つずつ全部読んだ値と同じ。残りの手が depth 以下なら終わりまで読み誤差0。
    opp_h を渡すと、相手の番は「いちばん良い手」でなく、選ばれる割合（soft_weights）の平均で読む"""
    n, b = taken.shape
    sel = np.arange(n) if sel is None else sel
    d = min(depth, remain)
    sg = sigma if d < remain else 0.0
    lay, child, _ = layers(b, d)
    W = bd.pt[sel[:, None, None], np.arange(b)[None, :, None], taken[:, :, None] + np.arange(d)[None, None, :]].reshape(n, -1)
    V = _leaf_err(bd, sel, seat, taken, d, sg) * (1 if d % 2 == 0 else -1)
    for k in range(d - 1, -1, -1):
        flat = (np.arange(b) * d + lay[k]).ravel()
        Q = np.take(W, flat, axis=1) - np.take(V, child[k].ravel(), axis=1)
        Q = Q.reshape(n, -1, b)
        if k == 0:
            return Q[:, 0]
        V = (soft_weights(Q, opp_h) * Q).sum(2) if (opp_h is not None and k % 2 == 1) else Q.max(2)


def play(bd, first, second, plies=PLIES, stop=None, taken=None, t0=0, seed=None, chunk=125, hook=None):
    """対局。first・second は dict(depth, sigma, opp_h, pick_h)。pick_h があると、いちばん良い手でなく選ばれる割合で選ぶ
    （乱数は手ごとに盤の数だけ一様を引く。種 seed）。同じ値の手は列の番号の小さい方。
    返り値：点差（先に動く側−後）と取った数。stop 手まで進めて止められる。hook(t, taken, a) を手ごとに呼ぶ"""
    n, b = bd.n, bd.b
    taken = np.zeros((n, b), np.int64) if taken is None else taken.copy()
    diff = np.zeros(n)
    rng = None if seed is None else np.random.default_rng(seed)
    g = np.arange(n)
    for t in range(t0, plies if stop is None else stop):
        who = (first, second)[t % 2]
        q = np.concatenate([read_moves(bd, taken[s:s + chunk], who["depth"], t % 2, who.get("sigma", SIGMA), plies - t,
                                       who.get("opp_h"), g[s:s + chunk]) for s in range(0, n, chunk)])
        if who.get("pick_h"):
            cum = soft_weights(q, who["pick_h"]).cumsum(1)
            a = np.minimum((cum < rng.random(n)[:, None]).sum(1), b - 1)
        else:
            a = q.argmax(1)
        if hook is not None:
            hook(t, taken, a)
        diff += (1 if t % 2 == 0 else -1) * bd.pt[g, a, taken[g, a]]
        taken[g, a] += 1
    return diff, taken


def match(bd, x, y, seed=None, plies=PLIES):
    """盤ごとに先後を入れかえて2局。x から見た点差（前半：x が先、後半：x が後）"""
    s = (None, None) if seed is None else ([seed, 0], [seed, 1])
    return np.concatenate([play(bd, x, y, plies, seed=s[0])[0], -play(bd, y, x, plies, seed=s[1])[0]])


def win_rate(d):
    """勝つ割合（%）：同じ点は半分の勝ちと数える"""
    d = np.asarray(d)
    return float(100 * ((d > 0).mean() + 0.5 * (d == 0).mean()))


def full_count(b, d):
    """全部読むときの調べる局面の数（1手目〜d手目に着く局面の合計、式）"""
    return sum(b ** k for k in range(1, d + 1))


def tree_count(left, d):
    """列ごとの残りのコマの数 left から、d 手までの局面の数の合計（尽きた列は選べない）"""
    from math import factorial
    poly = [1.0] + [0.0] * d
    for r in left:
        r = int(min(r, d))
        poly = [sum(poly[m - j] / factorial(j) for j in range(0, min(r, m) + 1)) for m in range(d + 1)]
    return sum(round(poly[k] * factorial(k)) for k in range(1, d + 1))


def prune_read(bd, i, taken, depth, seat=0, sigma=SIGMA, order="good", margin=0.0, memory=False, rng=None):
    """見込みのない枝を捨てて読む（盤 i の1局面）。返り値：選ぶ手、その値、調べた局面の数。
    order：good＝先頭のコマの点の大きい順、bad＝小さい順、random＝でたらめ。同じ点は列の番号の順。
    margin：いま確保している値より margin 点より多く良くならない枝も捨てる（0 なら全部読むときと同じ手になる）。
    memory：調べた面を覚えておき、同じ面に着いたら読み直さない（着いた1回は局面の数に入れない）"""
    b = bd.b
    pt = [bd.pt[i, j, taken[j]:taken[j] + depth].tolist() for j in range(b)]
    key = [bd.key[seat, i, j, taken[j]:taken[j] + depth + 1].tolist() for j in range(b)]
    tab, mask = bd.tab, TAB - 1
    leaf_sign = sigma if depth % 2 == 0 else -sigma
    c = [0] * b
    cnt = 0
    memo = {}
    cols = range(b)

    def rec(left, alpha, beta, h):
        nonlocal cnt
        if order == "good":
            mv = sorted(cols, key=lambda j: -pt[j][c[j]])
        elif order == "bad":
            mv = sorted(cols, key=lambda j: pt[j][c[j]])
        else:
            mv = rng.permutation(b).tolist()
        best, arg = -1e18, -1
        for j in mv:
            cj = c[j]
            gain = pt[j][cj]
            h2 = h + key[j][cj + 1] - key[j][cj]
            lo = best if best > alpha else alpha
            if left == 1:
                if memory:
                    c[j] = cj + 1; kk = tuple(c); c[j] = cj
                    if kk not in memo:
                        memo[kk] = 0; cnt += 1
                else:
                    cnt += 1
                v = gain - leaf_sign * float(tab[h2 & mask])
            else:
                c[j] = cj + 1
                a2, b2 = gain - beta, gain - lo
                r = None
                if memory:
                    kk = tuple(c); m = memo.get(kk)
                    if m is not None:
                        lb, ub = m
                        if lb == ub or lb >= b2:
                            r = lb
                        elif ub <= a2:
                            r = ub
                    else:
                        cnt += 1
                else:
                    cnt += 1
                if r is None:
                    r = rec(left - 1, a2, b2, h2)[0]
                    if memory:
                        lb, ub = memo.get(kk, (-1e18, 1e18))
                        if r >= b2:
                            lb = max(lb, r)
                        elif r <= a2:
                            ub = min(ub, r)
                        else:
                            lb = ub = r
                        memo[kk] = (lb, ub)
                c[j] = cj
                v = gain - r
            if v > best:
                best, arg = v, j
            if best >= beta - margin:
                return (best if best > beta else beta), arg
        return best, arg

    v, a = rec(depth, -1e17, 1e17, sum(k[0] for k in key))
    return a, v, cnt


def positions(bd, t=20, depth=3, sigma=SIGMA):
    """深さ depth の相手どうしで t 手まで進めた局面（取った数）"""
    p = dict(depth=depth, sigma=sigma)
    return play(bd, p, p, stop=t)[1]


FIELD_EXPECTED = {
    "board1_col1_first5": [6, 8, 4, 3, 8],
    "board1_heads": [6, 1, 8, 6, 9, 7, 2, 5, 6, 8],
    "point_mean": 4.9991,
    "key_first3": [793772, 569501, 614672],
    "err_first3": [0.1179, 0.5227, 0.0428],
    "board1_depth3_first3": [5.1241, 1.6747, 7.8399],
    "board1_depth3_pick": 5,
    "game1_taken_3v2": [6, 0, 9, 5, 4, 6, 0, 2, 5, 3],
    "first5_diff_3v2": [3, 6, 21, 5, 23],
    "match_3v2_win_pct": 80.1,
    "match_3v2_mean_diff": 9.034,
    "prune_first3_counts": [507, 478, 543],
    "prune_mean_count": 549.55,
    "prune_same_pick": 20,
    "full_count_20_4": 168420,
    "full_count_20_5": 3368420,
}


def field_check():
    """共通の場の確かめの値"""
    bd = Boards()
    r4 = lambda x: round_half_up(x, 4)
    z = np.zeros((bd.n, bd.b), np.int64)
    q3 = read_moves(bd, z, 3)
    p2, p3 = dict(depth=2), dict(depth=3)
    d, tk = play(bd, p3, p2)
    m = match(bd, p3, p2)
    bc = Boards(n=20, b=B_COUNT)
    pr = [prune_read(bc, i, np.zeros(B_COUNT, np.int64), 3) for i in range(20)]
    fq = read_moves(bc, np.zeros((20, B_COUNT), np.int64), 3)
    raw = {
        "board1_col1_first5": [int(v) for v in bd.pt[0, 0, :5]],
        "board1_heads": [int(v) for v in bd.pt[0, :, 0]],
        "point_mean": float(bd.pt.mean(dtype=np.float64)),
        "key_first3": [int(v) for v in bd.key[0, 0, 0, :3]],
        "err_first3": [float(v) for v in bd.tab[:3]],
        "board1_depth3_first3": [float(v) for v in q3[0, :3]],
        "board1_depth3_pick": int(q3[0].argmax()) + 1,
        "game1_taken_3v2": tk[0].tolist(),
        "first5_diff_3v2": [int(v) for v in d[:5]],
        "match_3v2_win_pct": win_rate(m),
        "match_3v2_mean_diff": float(m.mean()),
        "prune_first3_counts": [int(p[2]) for p in pr[:3]],
        "prune_mean_count": float(np.mean([p[2] for p in pr])),
        "prune_same_pick": int(sum(p[0] == int(a) for p, a in zip(pr, fq.argmax(1)))),
        "full_count_20_4": full_count(20, 4), "full_count_20_5": full_count(20, 5),
    }
    got = {k: ([r4(x) if isinstance(x, float) else x for x in v] if isinstance(v, list) else r4(v) if isinstance(v, float) else v)
           for k, v in raw.items()}
    return got, raw


if __name__ == "__main__":
    import json, time
    t = time.time()
    got, raw = field_check()
    print(json.dumps(raw, ensure_ascii=False)); print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t, 1))
