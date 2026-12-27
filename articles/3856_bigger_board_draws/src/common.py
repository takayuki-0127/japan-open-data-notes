"""共通：フォント・保存先・三つ並べの遊びの共通の場（場の種3849）"""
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


# ---------------- 三つ並べの遊びの共通の場（場の種3849） ----------------
# 3×3の盤に、2人が交互に自分の印を置く。縦・横・斜めのどれかに3つ並べた人の勝ち、全部埋まれば引き分け。
# マスの番号は左上から右へ 0,1,2／3,4,5／6,7,8（4が真ん中、0・2・6・8が角、1・3・5・7が辺）。
# 盤は3進数の番号で持つ（0＝空き、1＝先の人、2＝後の人。i 番のマスの重みは3の i 乗）。
FIELD_SEED = 3849
FIELD_GAMES = 200_000          # 数え上げと照らすために回す回数
CENTER, CORNER, SIDE = 4, 0, 1
FIRST, SECOND, DRAW = 0, 1, 2  # 結果の列の番号（先の人の勝ち・後の人の勝ち・引き分け）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "ways": [131184, 77904, 46080], "ways_total": 255168,
    "boards_by_move": [1, 9, 72, 252, 756, 1260, 1520, 1140, 390, 78], "boards_total": 5478,
    "boards_going": [1, 9, 72, 252, 756, 1140, 1372, 696, 222, 0], "boards_ended": [626, 316, 16],
    "random_pct": [58.4921, 28.8095, 12.6984], "random_mean_moves": 7.6262,
    "both_pct": [31.1376, 17.381, 51.4815], "best_result": 0,
    "run_game1_cells": [5, 4, 3, 1, 6, 8, 0, -1, -1], "run_game2_cells": [8, 6, 2, 0, 3, 4, 7, 5, 1],
    "run_first5_result": [0, 2, 1, 2, 0], "run_first5_moves": [7, 9, 8, 9, 5],
    "run_counts": [117095, 57495, 25410], "run_mean_moves": 7.6221,
}


def round_half_up(x, nd=4):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(v, nd=4):
    """入れ子の値を、四捨五入で小数 nd 桁にそろえる（整数はそのまま）"""
    if isinstance(v, dict):
        return {k: rounded(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [rounded(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round_half_up(v, nd)


def share_band(p, n):
    """割合 p（0〜1）を n 回で数えたときの、散らばりの幅（±1.96×標準誤差）"""
    e = 1.96 * (p * (1 - p) / n) ** 0.5
    return p - e, p + e


def make_lines(h, w, k):
    """h 行 w 列の盤で、k 個並ぶ所の一覧（縦・横・斜め）"""
    out = []
    for y in range(h):
        for x in range(w):
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= y + dy * (k - 1) < h and 0 <= x + dx * (k - 1) < w:
                    out.append(tuple((y + dy * t) * w + x + dx * t for t in range(k)))
    return out


def line_spots(D, p, lines, k):
    """盤 D（行＝盤、列＝マス）で、p が置けば k 個並ぶ空きマスに印を付けた表"""
    hit = np.zeros(D.shape, dtype=bool)
    for l in lines:
        near = (D[:, l] == p).sum(axis=1) == k - 1
        for i in l:
            hit[:, i] |= near & (D[:, i] == 0)
    return hit


class Game:
    """ありうる盤を全部たどる遊び。小さい盤（12マスまで）で使う。
    blocked＝始めからふさぐマス、misere＝True なら並べた人の負け。"""

    def __init__(self, h=3, w=3, k=3, blocked=(), misere=False):
        self.k, self.n = k, h * w
        self.blocked = tuple(blocked)
        self.lines = [l for l in make_lines(h, w, k) if not set(l) & set(blocked)]
        self.pow3 = 3 ** np.arange(self.n)
        self.moves = self.n - len(self.blocked)        # いちばん長い手数
        self.end = np.zeros(3 ** self.n, dtype=np.int8)  # 0＝途中、1＝先の勝ち、2＝後の勝ち、3＝引き分け
        self.codes, self.cells = [], []                # 手数ごとの、ありうる盤の番号と中身
        code = np.array([0])
        for t in range(self.moves + 1):
            D = (code[:, None] // self.pow3 % 3).astype(np.int8)
            e = np.zeros(len(code), dtype=np.int8)
            if t:
                last = 1 if t % 2 else 2
                made = np.zeros(len(code), dtype=bool)
                for l in self.lines:
                    made |= (D[:, l] == last).all(axis=1)
                e[made] = (3 - last) if misere else last
            if t == self.moves:
                e[e == 0] = 3
            self.end[code] = e
            self.codes.append(code); self.cells.append(D)
            if t < self.moves:
                nxt = self.after(t)
                code = np.unique(nxt[self.free(t) & (e == 0)[:, None]])

    def free(self, t):
        """t 手のあとの盤で、置けるマス"""
        f = self.cells[t] == 0
        f[:, list(self.blocked)] = False
        return f

    def after(self, t):
        """t 手のあとの盤の、各マスに次の人が置いたあとの盤の番号"""
        return self.codes[t][:, None] + (1 if t % 2 == 0 else 2) * self.pow3

    def going(self, t):
        """t 手のあとで、まだ終わっていない盤"""
        return self.end[self.codes[t]] == 0

    def back(self, weigh, width, dtype):
        """終わりの盤から始めの盤へ向かって値を戻す。weigh(t)＝その手の重みの表"""
        V = np.zeros((3 ** self.n, width), dtype=dtype)
        for t in range(self.moves, -1, -1):
            c, e = self.codes[t], self.end[self.codes[t]]
            for j in range(3):
                V[c[e == j + 1], j] = 1
            if t < self.moves:
                g = e == 0
                W, A = weigh(t)[g], self.after(t)[g]
                total = np.zeros((g.sum(), width), dtype=dtype)
                for i in range(self.n):
                    ok = W[:, i] > 0
                    total[ok] += W[ok, i][:, None] * V[A[ok, i]]
                V[c[g]] = total
        return V

    def ways(self):
        """盤ごとの、そこから先の遊び方の数（先の勝ち・後の勝ち・引き分け）"""
        return self.back(lambda t: self.free(t).astype(np.int64), 3, np.int64)

    def best(self):
        """盤ごとの、2人とも最後まで読んだときの結果（1＝先の勝ち、0＝引き分け、-1＝後の勝ち）"""
        if not hasattr(self, "_best"):
            V = np.zeros(3 ** self.n, dtype=np.int8)
            for t in range(self.moves, -1, -1):
                c, e = self.codes[t], self.end[self.codes[t]]
                V[c[e == 1]], V[c[e == 2]] = 1, -1
                if t < self.moves:
                    g = e == 0
                    sign = 1 if t % 2 == 0 else -1
                    x = np.where(self.free(t)[g], sign * V[self.after(t)[g] % len(V)], -9)
                    V[c[g]] = sign * x.max(axis=1)
            self._best = V
        return self._best

    def keep_best(self, t):
        """t 手のあとの盤で、最善の結果を守れるマス"""
        V, sign = self.best(), 1 if t % 2 == 0 else -1
        x = np.where(self.free(t), sign * V[self.after(t) % len(V)], -9)
        return self.free(t) & (x == x.max(axis=1)[:, None])

    def choice(self, how, t):
        """手の選び方：盤ごとに、各マスへ置く割合の表（同じ良さのマスは同じ割合）。
        random＝でたらめ、win＝勝てる手があれば打つ、block＝止める手があれば打つ、
        both＝勝てる手、なければ止める手、block_first＝止める手、なければ勝てる手、
        best＝最善の結果を守る、avoid＝自分が並ぶ手をさける（ほかになければ置く）、
        ("slip", e)＝割合 e でその手だけでたらめ、残りは best"""
        f, me = self.free(t), 1 if t % 2 == 0 else 2
        if isinstance(how, tuple):
            return how[1] * self.choice("random", t) + (1 - how[1]) * self.choice("best", t)
        pick = f
        if how == "best":
            pick = self.keep_best(t)
        elif how != "random":
            mine = line_spots(self.cells[t], me, self.lines, self.k) & f
            stop = line_spots(self.cells[t], 3 - me, self.lines, self.k) & f
            order = {"win": [mine], "block": [stop], "both": [mine, stop], "block_first": [stop, mine],
                     "avoid": [f & ~mine]}[how]
            for spots in reversed(order):
                pick = np.where(spots.any(axis=1)[:, None], spots, pick)
        return pick / np.maximum(pick.sum(axis=1), 1)[:, None]

    def _weigh(self, first, second):
        return lambda t: self.choice(first if t % 2 == 0 else second, t)

    def chances(self, first="random", second="random"):
        """盤ごとの、そこから先の人の勝ち・後の人の勝ち・引き分けの割合（全部の道の掛け算）"""
        return self.back(self._weigh(first, second), 3, float)

    def flow(self, first="random", second="random", start=0):
        """始めの盤から、各盤に着く割合。返り値：盤ごとの割合、（手数×結果3列）の終わる割合"""
        P = np.zeros(3 ** self.n); P[start] = 1
        done = np.zeros((self.moves + 1, 3)); weigh = self._weigh(first, second)
        for t in range(self.moves + 1):
            c = self.codes[t]
            for j in range(3):
                done[t, j] = P[c[self.end[c] == j + 1]].sum()
            if t < self.moves:
                g = self.going(t)
                M = weigh(t)[g] * P[c[g]][:, None]
                ok = M > 0
                np.add.at(P, self.after(t)[g][ok], M[ok])
        return P, done

    def run(self, first, second, games, rng, start=0):
        """games 回遊んで数える。乱数は1手ごとに random(games) を1回引き、その手の割合の表で置くマスを決める。
        返り値：結果（0＝先の勝ち、1＝後の勝ち、2＝引き分け）、手数、1手目からのマス（行＝回、終わったあとは-1）"""
        code = np.full(games, start); t0 = int((start // self.pow3 % 3 > 0).sum())
        length = np.full(games, t0); path = np.full((games, self.moves), -1, dtype=np.int8)
        weigh = self._weigh(first, second)
        for t in range(t0, self.moves):
            u = rng.random(games)
            live = self.end[code] == 0
            C = np.cumsum(weigh(t), axis=1)
            row = np.searchsorted(self.codes[t], code[live])
            C = C[row]; C /= C[:, -1:]
            i = (u[live][:, None] >= C).sum(axis=1)
            code[live] += (1 if t % 2 == 0 else 2) * self.pow3[i]
            length[live] += 1; path[live, t] = i
        return self.end[code].astype(int) - 1, length, path


def put(*cells):
    """1手目から順に置いたマスの並びを、盤の番号にする"""
    return int(sum((1 if t % 2 == 0 else 2) * 3 ** i for t, i in enumerate(cells)))


# ---------------- 大きい盤（回して数える） ----------------
def play_big(h, w, k, how, games, rng, batch=20_000):
    """h×w の盤で k 個並べる遊びを games 回。how は random か both（2人とも同じ選び方）。
    乱数は1手ごとに random((その組の回数, マスの数)) を引き、選べるマスの中でいちばん大きいマスに置く。
    返り値：先の勝ち・後の勝ち・引き分けの回数、手数の合計"""
    lines, n = make_lines(h, w, k), h * w
    L = np.zeros((n, len(lines)), dtype=np.float32)
    for j, l in enumerate(lines):
        L[list(l), j] = 1
    count, total = np.zeros(3, dtype=np.int64), 0
    for a in range(0, games, batch):
        m = min(batch, games - a)
        own = np.zeros((2, m, n), dtype=np.float32); live = np.arange(m)
        for t in range(n):
            u = rng.random((m, n))[live]
            me, other = own[t % 2][live], own[1 - t % 2][live]
            free = (me + other) == 0
            pick = free
            if how == "both":
                mine = ((me @ L == k - 1).astype(np.float32) @ L.T > 0) & free
                stop = ((other @ L == k - 1).astype(np.float32) @ L.T > 0) & free
                pick = np.where(stop.any(axis=1)[:, None], stop, pick)
                pick = np.where(mine.any(axis=1)[:, None], mine, pick)
            i = np.where(pick, u, -1).argmax(axis=1)
            own[t % 2][live, i] = 1
            made = (own[t % 2][live] @ L == k).any(axis=1)
            count[t % 2] += made.sum(); total += (t + 1) * made.sum()
            live = live[~made]
            if not len(live):
                break
        count[DRAW] += len(live); total += n * len(live)
    return count, int(total)


def draw_share_random(h, w, k):
    """2人ともでたらめのとき、どちらも並ばずに埋まる割合（埋まった盤の印の分かれ方を全部数える）。
    返り値：並ばない分かれ方の数、全部の分かれ方の数"""
    n = h * w; masks = [sum(1 << i for i in l) for l in make_lines(h, w, k)]
    good = every = 0
    for a in range(0, 1 << n, 1 << 20):
        x = np.arange(a, min(a + (1 << 20), 1 << n), dtype=np.uint32)
        x = x[np.bitwise_count(x) == (n + 1) // 2]
        every += len(x)
        for m in masks:
            x = x[((x & m) != m) & ((x & m) != 0)]
        good += len(x)
    return good, every


# ---------------- 古い印が消える決まり（3×3） ----------------
def vanish(keep=3, how="random", check="after", stop_mass=1e-13, max_steps=100_000):
    """1人の印を keep 個までにし、次を置くといちばん古い自分の印が消える遊び。全部の並び方に割合を流す。
    check：after＝置く→古い印が消える→並んだか見る、before＝置く→並んだか見る→消える、
    lift＝古い印が先に消える→置く（消えたマスにも置ける）→見る。
    how：random か both（勝てる手、なければ止める手。消えたあとに並ぶかどうかで見る）。
    返り値：手数ごとの（先の勝ち・後の勝ち）の割合、終わらずに残った割合"""
    from itertools import permutations
    line = np.zeros(512, dtype=bool)
    for l in make_lines(3, 3, 3):
        m = sum(1 << i for i in l)
        line |= (np.arange(512) & m) == m
    states, moves = [], []
    # 並び＝次に置く人の印（古い順）、相手の印（古い順）
    shapes = [((t) // 2, (t + 1) // 2) for t in range(2 * keep)] + [(keep, keep)]
    look = []
    for a, b in shapes:
        every = list(permutations(range(9), a + b))
        S = np.array(every, dtype=np.int64).reshape(len(every), a + b)
        T = np.full(9 ** (a + b), -1, dtype=np.int32)
        T[(S * 9 ** np.arange(a + b)).sum(axis=1)] = np.arange(len(S))
        states.append(S); look.append(T)

    def bits(S):
        return (1 << S).sum(axis=1) if S.shape[1] else np.zeros(len(S), dtype=np.int64)

    def made_by(own):
        """その印の持ち主が次に c へ置いたら並ぶか（列＝マス）"""
        full = own.shape[1] == keep
        base = bits(own[:, 1:] if full and check != "before" else own)
        return line[base[:, None] | (1 << np.arange(9))]

    for s, (a, b) in enumerate(shapes):
        S = states[s]; me, other = S[:, :a], S[:, a:]
        full = a == keep
        used = bits(me[:, 1:] if full and check == "lift" else me) | bits(other)
        free = (used[:, None] >> np.arange(9) & 1) == 0
        mine = made_by(me) & free
        pick = free
        if how == "both":
            stop = made_by(other) & free
            pick = np.where(stop.any(axis=1)[:, None], stop, pick)
            pick = np.where(mine.any(axis=1)[:, None], mine, pick)
        W = pick / pick.sum(axis=1)[:, None]
        win = (W * mine).sum(axis=1)
        row, c = np.nonzero(pick & ~mine)
        kept = me[row, 1:] if full else me[row]
        new = np.concatenate([other[row], kept, c[:, None]], axis=1)   # 次は相手の番
        to = look[min(s + 1, len(shapes) - 1)][(new * 9 ** np.arange(new.shape[1])).sum(axis=1)]
        moves.append((win, row, to, W[row, c]))
    mass, out = np.ones(1), [[0.0, 0.0]]
    for t in range(max_steps):
        s = min(t, len(shapes) - 1)
        win, row, to, w = moves[s]
        x = float((mass * win).sum())
        out.append([x, 0.0] if t % 2 == 0 else [0.0, x])
        mass = np.bincount(to, weights=mass[row] * w, minlength=len(states[min(s + 1, len(shapes) - 1)]))
        if mass.sum() < stop_mass:
            break
    return np.array(out), float(mass.sum())


def field_check():
    """共通の場の確かめの値を出す"""
    g = Game(); ways, ch = g.ways()[0], g.chances()[0]
    going = [int(g.going(t).sum()) for t in range(10)]
    res, length, path = g.run("random", "random", FIELD_GAMES, np.random.default_rng(FIELD_SEED))
    _, done = g.flow()
    _, done2 = g.flow("both", "both")
    return {"ways": [int(v) for v in ways], "ways_total": int(ways.sum()),
            "boards_by_move": [len(c) for c in g.codes], "boards_total": sum(len(c) for c in g.codes),
            "boards_going": going, "boards_ended": [int((g.end[np.concatenate(g.codes)] == j).sum()) for j in (1, 2, 3)],
            "random_pct": [100 * v for v in ch], "random_mean_moves": float((done.sum(axis=1) * np.arange(10)).sum()),
            "both_pct": [100 * v for v in done2.sum(axis=0)],
            "best_result": int(g.best()[0]),
            "run_game1_cells": [int(v) for v in path[0]], "run_game2_cells": [int(v) for v in path[1]],
            "run_first5_result": [int(v) for v in res[:5]], "run_first5_moves": [int(v) for v in length[:5]],
            "run_counts": [int((res == j).sum()) for j in range(3)], "run_mean_moves": float(length.mean())}
