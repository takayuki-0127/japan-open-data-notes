"""共通：フォント・保存先・跳び越して抜く駒の共通の場（場の種3861）"""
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


# ---------------- 共通の場（場の種3861） ----------------
# 三角に並んだ15の穴。1つだけ空けて14個の駒を置く。となりの駒を跳び越し、その先の空いた穴へ移ると、跳び越した駒を抜く。
# 動かせる駒がなくなったら終わり。1個だけ残れば「解けた」。
# 穴の番号は上の段から、左から右へ 0・1・2…。盤は「駒のある穴の番号 h の 2**h を足した整数」で表す。
#            0
#          1   2
#        3   4   5
#      6   7   8   9
#   10  11  12  13  14
FIELD_SEED = 3861
PLAYS = 100_000                # 数え上げと照らすための、でたらめな遊びの回数
SIDE = 5                       # 1辺の穴の数
STARTS = {"角": 0, "角のとなり": 1, "辺の真ん中": 3, "真ん中の内側": 4}   # ほかの穴は、回すか裏返すとこのどれかに重なる
SAME = (0, 1, 1, 3, 4, 3, 1, 4, 4, 1, 0, 1, 3, 1, 0)                     # 穴0〜14が、4通りのどれと同じか

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの。4つ並ぶ値は STARTS の順
    "jumps": 36,
    "start_boards": [32766, 32765, 32759, 32751],
    "first_jumps": [2, 2, 4, 2],
    "mean_left": [3.9162, 4.0212, 3.8527, 4.2165],
    "one_left_pct": [0.6862, 0.3431, 0.709, 0.1726],
    "corner_left_1_to_8_pct": [0.6862, 5.8234, 25.4511, 47.1162, 14.191, 3.6443, 3.0549, 0.0331],
    "routes_all": [568630, 294543, 1149568, 137846],
    "routes_one_left": [29760, 14880, 85258, 1550],
    "solvable_boards": 13935,
    "play_first5_end": [18438, 4137, 5416, 4137, 18472],
    "play_first10_left": [4, 4, 5, 4, 4, 4, 4, 2, 3, 3],
    "play_mean_left": 3.9182,
    "play_one_left": 664,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(x):
    """平均と幅（平均±1.96×標準誤差）"""
    x = np.asarray(x, float); e = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - e), float(x.mean() + e)


# ---- 盤と跳び方 ----
class Board:
    """穴の場所と、跳び方の表。跳び方1つ＝（跳ぶ駒の穴 a、跳び越される穴 b、着く穴 c、向き d）。
    向きの番号÷2（切り捨て）が線の向き：0＝横、1＝左下がりの線、2＝右下がりの線（十字の盤では 0＝横、1＝縦）"""

    def __init__(self, holes, ways, ban=(), ban_way=()):
        self.holes = holes; at = {p: i for i, p in enumerate(holes)}; self.n = len(holes); self.full = (1 << self.n) - 1
        m = [(i, at[(r + x, c + y)], at[(r + 2 * x, c + 2 * y)], d) for (r, c), i in at.items() for d, (x, y) in enumerate(ways)
             if (r + 2 * x, c + 2 * y) in at and (r + x, c + y) in at and d // 2 not in ban and d not in ban_way]
        self.a, self.b, self.c, self.d = np.array(m, dtype=np.int64).T
        self.need = (1 << self.a) | (1 << self.b); self.look = self.need | (1 << self.c)   # look の3穴のうち need の2穴だけに駒があれば跳べる
        self.jumps = len(m)

    def start(self, *empty):
        """empty の穴だけを空けた盤"""
        s = self.full
        for h in empty:
            s &= ~(1 << int(h))
        return s


def triangle(side=SIDE, **kw):
    """三角の盤。向きは 0右・1左・2左下・3右上・4右下・5左上（盤を正三角に描いたとき）"""
    return Board([(r, c) for r in range(side) for c in range(r + 1)], ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1)), **kw)


def cross(**kw):
    """33の穴の十字の盤（7×7の四隅から2×2ずつを除いた形）。穴の番号は上の段から左から右へ。真ん中は16"""
    return Board([(r, c) for r in range(7) for c in range(7) if 2 <= r <= 4 or 2 <= c <= 4], ((0, 1), (0, -1), (1, 0), (-1, 0)), **kw)


def pegs(s):
    """残っている駒の数"""
    return np.bitwise_count(np.asarray(s, dtype=np.int64)).astype(np.int64)


def can_jump(bd, s):
    """盤 s（いくつでも）で、どの跳び方ができるか［盤×跳び方］"""
    return (np.asarray(s, dtype=np.int64)[:, None] & bd.look) == bd.need


def count_jumps(bd, s, size=200_000):
    """盤ごとの、跳べる手の数"""
    s = np.asarray(s, dtype=np.int64)
    return np.concatenate([can_jump(bd, s[i:i + size]).sum(1) for i in range(0, len(s), size)]) if len(s) else np.zeros(0, np.int64)


def weights(bd, s, ok, rule):
    """手の選び方。返り値は［盤×跳び方］の重み（合計1に割る前）
    even＝動ける手から同じ割合、piece＝動ける駒を同じ割合で選び、その駒の跳べる先から同じ割合、
    most＝次に動ける手がいちばん多く残る手（同点は同じ割合）、least＝いちばん少なく残る手、
    centre＝着く穴が盤の真ん中にいちばん近い手（同点は同じ割合）"""
    if rule == "even":
        return ok.astype(float)
    if rule == "piece":
        w = np.zeros(ok.shape)
        for h in range(bd.n):
            j = np.flatnonzero(bd.a == h)
            if len(j):
                k = ok[:, j].sum(1, keepdims=True); w[:, j] = ok[:, j] / np.maximum(k, 1)
        return w
    i, j = np.nonzero(ok)
    if rule == "centre":
        p = np.array(bd.holes, float); xy = p if bd.n == 33 else np.c_[p[:, 1] - p[:, 0] / 2, p[:, 0] * np.sqrt(3) / 2]
        v = -np.round(((xy - xy.mean(0)) ** 2).sum(1), 9)[bd.c[j]]
    else:
        v = count_jumps(bd, s[i] ^ bd.look[j]) * (1 if rule == "most" else -1)
    score = np.full(ok.shape, -np.inf); score[i, j] = v
    return (ok & (score == score.max(1, keepdims=True))).astype(float)


# ---- 全部の局面を数え上げる（15の穴なら 2**15＝32,768 の盤） ----
def table(bd, end, rule="even", size=50_000):
    """どの盤から始めても、終わったときの end の平均がいくらになるかの表［盤×項目］。end は終わりの盤に付ける値［盤×項目］。
    rule が "routes" なら平均せずに足す（end が1なら、終わりまでの道の数）。駒の少ない盤から順に決める"""
    v = np.array(end, dtype=float); s_all = np.arange(1 << bd.n, dtype=np.int64); k_all = pegs(s_all)
    for k in range(2, bd.n):
        g = s_all[k_all == k]
        for x in range(0, len(g), size):
            s = g[x:x + size]; ok = can_jump(bd, s); live = ok.any(1); s, ok = s[live], ok[live]
            if not len(s):
                continue
            w = ok.astype(float) if rule == "routes" else weights(bd, s, ok, rule)
            if rule != "routes":
                w /= w.sum(1, keepdims=True)
            new = np.zeros((len(s), v.shape[1]))
            for j in range(bd.jumps):
                i = np.flatnonzero(w[:, j])
                new[i] += w[i, j][:, None] * v[s[i] ^ bd.look[j]]
            v[s] = new
    return v


def left_table(bd, rule="even"):
    """終わったときに残る駒の数の割合［盤×（0〜穴の数）］"""
    return table(bd, np.eye(bd.n + 1)[pegs(np.arange(1 << bd.n))], rule)


def route_table(bd):
    """盤ごとの、終わりまでの道の数［盤×残る駒の数］。同じ盤に別の順で着く道も、左右を裏返した道も、別々に数える"""
    return table(bd, np.eye(bd.n + 1)[pegs(np.arange(1 << bd.n))], "routes")


def last_table(bd, rule="routes"):
    """1個だけ残って終わる道の、最後の駒の場所［盤×穴］。rule を "even" にすると、道の数ではなく、でたらめに動かしたときの割合"""
    e = np.zeros((1 << bd.n, bd.n)); e[1 << np.arange(bd.n), np.arange(bd.n)] = 1
    return table(bd, e, rule)


def after(bd, start, rule="even", steps=None):
    """start から rule で動かし、0手・1手・2手…のあとに、まだ動いている（または今止まった）盤と、その割合の列"""
    s, p, out = np.array([start], dtype=np.int64), np.array([1.0]), []
    while len(s) and (steps is None or len(out) <= steps):
        out.append((s, p)); ok = can_jump(bd, s); live = ok.any(1); s, p, ok = s[live], p[live], ok[live]
        if not len(s):
            break
        w = weights(bd, s, ok, rule); w /= w.sum(1, keepdims=True); i, j = np.nonzero(w)
        t, where = np.unique(s[i] ^ bd.look[j], return_inverse=True)
        p = np.bincount(where, weights=p[i] * w[i, j], minlength=len(t)); s = t
    return out


def turning_point(bd, start, solvable, rule="even"):
    """手遅れ（1個だけにできない盤）に変わったのが何手目か、その割合［1手目から］。solvable＝1個だけにできる盤の表"""
    out = []
    for s, p in after(bd, start, rule):
        keep = solvable[s]; s, p = s[keep], p[keep]; ok = can_jump(bd, s); live = ok.any(1); s, p, ok = s[live], p[live], ok[live]
        if not len(s):
            break
        w = weights(bd, s, ok, rule); w /= w.sum(1, keepdims=True); i, j = np.nonzero(w)
        out.append(float((p[i] * w[i, j])[~solvable[s[i] ^ bd.look[j]]].sum()))
    return np.array(out)


def hand_counts(bd, start, chance=False):
    """1個だけ残す道を、手数（ほかの駒をはさまずに同じ駒が続けて跳ぶのを1手）で分けた数［手数0〜14］。
    chance＝True なら、道の数ではなく、でたらめに動かしたときにその道を通る割合"""
    now, out = {(start, -1): {0: 1}}, np.zeros(bd.n)
    while now:
        nxt = {}
        for (s, last), h in now.items():
            if s.bit_count() == 1:
                for k, v in h.items():
                    out[k] += v
                continue
            js = np.flatnonzero(can_jump(bd, [s])[0])
            for j in js:
                to = nxt.setdefault((s ^ int(bd.look[j]), int(bd.c[j])), {}); more = int(bd.a[j] != last)
                for k, v in h.items():
                    to[k + more] = to.get(k + more, 0) + (v / len(js) if chance else v)
        now = nxt
    return out


# ---- くり返して遊ぶ（大きい盤と、数え上げの確かめ） ----
def play(bd, starts, seed, rule="even", size=2_000):
    """starts（始めの盤の列）からそれぞれ1回ずつ遊び、終わりの盤を返す。seed は default_rng に渡す数の並び。
    size 回ずつまとめ、1手ごとに random(まとめた回数) を1回引く（終わった回の分も引いて捨てる）"""
    rng = np.random.default_rng(seed); starts = np.asarray(starts, dtype=np.int64); out = []
    for x in range(0, len(starts), size):
        s = starts[x:x + size].copy()
        while True:
            ok = can_jump(bd, s); live = np.flatnonzero(ok.any(1))
            if not len(live):
                break
            u = rng.random(len(s))[live]; w = np.cumsum(weights(bd, s[live], ok[live], rule), 1)
            j = (w <= (u * w[:, -1])[:, None]).sum(1); s[live] ^= bd.look[j]
        out.append(s)
    return np.concatenate(out)


def random_starts(bd, plays, seed):
    """始めに空ける穴を、回ごとに全部の穴から同じ割合で選んだ盤の列"""
    return bd.full ^ (1 << np.random.default_rng(seed).integers(0, bd.n, plays))


# ---- 描く ----
def draw_board(ax, bd, s, colour=INK, number=False, size=170):
    """盤を1つ描く（塗った丸＝駒、白い丸＝空いた穴）。三角の盤だけ正三角の形にずらす"""
    tri = bd.n != 33
    for i, (r, c) in enumerate(bd.holes):
        x, y = (c - r / 2, -r * np.sqrt(3) / 2) if tri else (c, -r); on = (int(s) >> i) & 1
        ax.scatter([x], [y], s=size, color=colour if on else "white", edgecolor=GRAY if not on else colour, zorder=2)
        if number:
            ax.text(x, y, str(i), ha="center", va="center", fontsize=8, color="white" if on else INK, zorder=3)
    ax.set_aspect("equal"); ax.axis("off"); ax.margins(0.12)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    bd = triangle(); v = left_table(bd); w = route_table(bd); k = np.arange(bd.n + 1); st = [bd.start(h) for h in STARTS.values()]
    e = play(bd, np.full(PLAYS, st[0]), [FIELD_SEED, 0]); x = pegs(e)
    return {"jumps": bd.jumps, "start_boards": st, "first_jumps": count_jumps(bd, st).tolist(),
            "mean_left": [float(v[s] @ k) for s in st], "one_left_pct": [float(v[s, 1] * 100) for s in st],
            "corner_left_1_to_8_pct": (v[st[0], 1:9] * 100).tolist(),
            "routes_all": [int(w[s].sum()) for s in st], "routes_one_left": [int(w[s, 1]) for s in st],
            "solvable_boards": int((w[:, 1] > 0).sum()),
            "play_first5_end": e[:5].tolist(), "play_first10_left": x[:10].tolist(), "play_mean_left": float(x.mean()), "play_one_left": int((x == 1).sum())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
