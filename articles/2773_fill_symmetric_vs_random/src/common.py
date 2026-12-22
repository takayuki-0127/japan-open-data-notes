"""共通：フォント・保存先・企画165の共通の場（場の種2769）"""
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


# ---------------- 企画165 共通の場（場の種2769） ----------------
# 9×9 のマス目に1〜9の数字を、横の行・縦の列・3×3の枠で重ならないように埋めるパズル。
# 答えの盤を1,000枚作り、最初に置く数字（手がかり）を残して残りを消す。
# 答えの数を全部数える計算（limit で打ち切り）と、決まった手順だけで解く計算の2つで数える。
FIELD_SEED = 2769
N_BOARDS = 1000
LEVEL_NAMES = ("", "段1 1つしか入らないマス", "段2 1つの列にしか入らない数", "段3 2つの組", "段4 仮に置いて確かめる")
LEVEL_SHORT = ("", "1つしか入らないマス", "1つの列にしか入らない数", "2つの組", "仮に置いて確かめる")

ROWS = [[r * 9 + c for c in range(9)] for r in range(9)]
COLS = [[r * 9 + c for r in range(9)] for c in range(9)]
BOXES = [[(br * 3 + i) * 9 + bc * 3 + j for i in range(3) for j in range(3)] for br in range(3) for bc in range(3)]
UNITS = ROWS + COLS + BOXES          # 行0〜8・列0〜8・枠0〜8 の順（枠は左上から横へ）
R_OF = [i // 9 for i in range(81)]
C_OF = [i % 9 for i in range(81)]
B_OF = [(i // 27) * 3 + (i % 9) // 3 for i in range(81)]
PEERS = [sorted(set(ROWS[R_OF[i]] + COLS[C_OF[i]] + BOXES[B_OF[i]]) - {i}) for i in range(81)]
POP = [bin(m).count("1") for m in range(512)]
ALL = 511
SYM_ORBITS = [(i, 80 - i) for i in range(40)] + [(40,)]   # 点対称の組（マス i と 80−i）。40 番目は真ん中のマス

FIELD_EXPECTED = {              # field_check() の値（企画の詳しい決まり の「共通の場の確かめの値」）
    "boards": 1000,
    "board1_row1": [9, 2, 4, 1, 7, 5, 8, 6, 3], "board1_row9": [1, 9, 2, 3, 5, 7, 4, 8, 6],
    "board1_order_first10": [39, 33, 46, 9, 27, 21, 12, 68, 63, 6], "board1_sym_first5": [33, 17, 6, 36, 3],
    "board1_empty_box_missing": [5, [2, 3]], "digit_sum_cell0_all": 4948,
    "unique_random30_pct": 1.2, "unique_random40_pct": 35.8, "unique_sym40_pct": 35.0,
    "nodes_random30_first100_mean": 101.37,
    "ladder_min_first20": [24, 25, 24, 23, 23, 23, 26, 24, 24, 22, 24, 23, 24, 24, 26, 23, 24, 22, 24, 23],
    "ladder_min_first20_mean": 23.75,
    "level30_first20": [4, 1, 1, 2, 1, 2, 2, 2, 2, 1, 2, 1, 2, 4, 3, 1, 2, 2, 1, 2],
    "steps30_first20_mean": 51.55,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 答えの盤を作る ----
def fill_grid(order_tab):
    """答えの盤を1枚埋める。order_tab：81×9 の、マスごとに数字を試す順（0〜8＝数字1〜9）。
    候補のいちばん少ないマス（同じならマスの番号の小さい方）から埋め、行きづまったら戻る"""
    grid = [0] * 81
    row = [0] * 9; col = [0] * 9; box = [0] * 9

    def rec(empt):
        if not empt:
            return True
        best = -1; bm = 0; bc = 10
        for k, i in enumerate(empt):
            m = ALL & ~(row[R_OF[i]] | col[C_OF[i]] | box[B_OF[i]])
            p = POP[m]
            if p < bc:
                bc = p; best = k; bm = m
                if p <= 1:
                    break
        if bc == 0:
            return False
        i = empt[best]; rest = empt[:best] + empt[best + 1:]
        r, c, bx = R_OF[i], C_OF[i], B_OF[i]
        for d in order_tab[i]:
            b = 1 << d
            if bm & b:
                row[r] |= b; col[c] |= b; box[bx] |= b; grid[i] = d + 1
                if rec(rest):
                    return True
                row[r] ^= b; col[c] ^= b; box[bx] ^= b; grid[i] = 0
        return False

    assert rec(list(range(81)))
    return grid


def make_field(seed=FIELD_SEED, n=N_BOARDS):
    """場：盤 n 枚。盤1から順に、1枚ごとに次の6つを、使わなくても全部この順に引く。
    1 一様0〜1 を81×9（マスごとの数字を試す順＝小さい順に並べた位置）
    2 一様0〜1 を81（消す順：小さい順に並べたマスの並び order。手がかり k 個＝order の前から k 個を残す）
    3 一様0〜1 を41（点対称の組の順）
    4 整数0〜8（手がかりを置かない枠）
    5 整数1〜9（置かない数字の1つ目）
    6 整数1〜8（置かない数字の2つ目＝(1つ目−1＋これ) を9で割った余り＋1）"""
    rng = np.random.default_rng(seed)
    boards = []
    for _ in range(n):
        tab = np.argsort(rng.random((81, 9)), axis=1, kind="stable").tolist()
        order = np.argsort(rng.random(81), kind="stable").tolist()
        sym = np.argsort(rng.random(41), kind="stable").tolist()
        ebox = int(rng.integers(0, 9))
        d1 = int(rng.integers(1, 10))
        off = int(rng.integers(1, 9))
        boards.append({"grid": fill_grid(tab), "order": order, "sym_order": sym, "empty_box": ebox,
                       "missing": (d1, (d1 - 1 + off) % 9 + 1)})
    return boards


# ---- 手がかりの置き方 ----
def _puz(grid, cells):
    p = [0] * 81
    for i in cells:
        p[i] = grid[i]
    return p


def puzzle_random(b, k):
    """でたらめに置く：消す順 order の前から k 個のマスを残す"""
    return _puz(b["grid"], b["order"][:k])


def puzzle_sym(b, k):
    """点対称に置く：k が偶数なら真ん中を除く組を sym_order の順に k/2 組、奇数なら真ん中＋(k−1)/2 組"""
    cells = [40] if k % 2 else []
    for o in b["sym_order"]:
        if len(cells) >= k:
            break
        if o == 40:
            continue
        cells += list(SYM_ORBITS[o])
    return _puz(b["grid"], cells)


def puzzle_empty_box(b, k, box=None):
    """1つの枠（empty_box）に置かない：その枠を除いたマスを order の順に k 個"""
    box = b["empty_box"] if box is None else box
    return _puz(b["grid"], [i for i in b["order"] if B_OF[i] != box][:k])


def puzzle_balanced(b, k):
    """9つの枠にそろえて置く：order の順に、どの枠も k//9 個になるまで取り、
    足りない分は order の順に、まだ k//9 個の枠のマスから取る（1つの枠は多くて k//9＋1 個）"""
    base = k // 9; cnt = [0] * 9; cells = []
    for i in b["order"]:
        if cnt[B_OF[i]] < base:
            cells.append(i); cnt[B_OF[i]] += 1
    for i in b["order"]:
        if len(cells) >= k:
            break
        if i not in cells and cnt[B_OF[i]] == base:
            cells.append(i); cnt[B_OF[i]] += 1
    return _puz(b["grid"], cells)


def puzzle_missing(b, k, n_missing=1):
    """置かない数字がある：missing の前から n_missing 個の数字のマスを除き、order の順に k 個"""
    miss = set(b["missing"][:n_missing])
    return _puz(b["grid"], [i for i in b["order"] if b["grid"][i] not in miss][:k])


def n_clues(p):
    return sum(1 for v in p if v)


# ---- 答えを数える ----
def count_solutions(puz, limit=2):
    """答えの数（limit 個見つけたら打ち切り）と計算の回数（数字を仮に置いた回数）。
    候補のいちばん少ないマス（同じなら空きマスの並びで前）から、数字を小さい順に置いて調べる。
    答えが1つの盤では limit＝2 でも全部を調べ切るので、計算の回数は「全部数えて1つと確かめる」回数"""
    row = [0] * 9; col = [0] * 9; box = [0] * 9
    empt = []
    for i, v in enumerate(puz):
        if v:
            b = 1 << (v - 1)
            if (row[R_OF[i]] | col[C_OF[i]] | box[B_OF[i]]) & b:
                return 0, 0
            row[R_OF[i]] |= b; col[C_OF[i]] |= b; box[B_OF[i]] |= b
        else:
            empt.append(i)
    nodes = [0]; found = [0]

    def rec(empt):
        if not empt:
            found[0] += 1
            return found[0] >= limit
        best = -1; bm = 0; bc = 10
        for k, i in enumerate(empt):
            m = ALL & ~(row[R_OF[i]] | col[C_OF[i]] | box[B_OF[i]])
            p = POP[m]
            if p < bc:
                bc = p; best = k; bm = m
                if p <= 1:
                    break
        if bc == 0:
            return False
        i = empt[best]
        rest = empt[:best] + empt[best + 1:]
        r, c, bx = R_OF[i], C_OF[i], B_OF[i]
        m = bm
        while m:
            b = m & -m; m ^= b
            nodes[0] += 1
            row[r] |= b; col[c] |= b; box[bx] |= b
            stop = rec(rest)
            row[r] ^= b; col[c] ^= b; box[bx] ^= b
            if stop:
                return True
        return False

    rec(empt)
    return found[0], nodes[0]


def is_unique(puz):
    return count_solutions(puz, 2)[0] == 1


def ladder(b):
    """答えが1つに決まるまま消せるだけ消す：消す順 order の後ろから1マスずつ消し、
    答えが1つでなくなるなら戻す（消さない）。返り値 (snaps, min_k, checks)：
    snaps＝{手がかりの数: その時の盤}（81 から、消せた時ごと。答えが1つの盤だけ）、min_k＝残った手がかりの数、checks＝調べた回数"""
    p = b["grid"][:]; snaps = {81: p[:]}; k = 81; checks = 0
    for i in b["order"][::-1]:
        v = p[i]; p[i] = 0; checks += 1
        if count_solutions(p, 2)[0] != 1:
            p[i] = v
        else:
            k -= 1; snaps[k] = p[:]
    return snaps, k, checks


# ---- 決まった手順で解く ----
class _Contra(Exception):
    pass


def _place(cand, val, i, d):
    b = 1 << (d - 1)
    if not cand[i] & b:
        raise _Contra
    val[i] = d; cand[i] = 0
    for j in PEERS[i]:
        if cand[j] & b:
            cand[j] &= ~b
            if not cand[j] and not val[j]:
                raise _Contra


def logic_solve(puz, max_level=4):
    """決まった手順だけで解く。いつも低い段の手順から探して1回ずつ当てる。
    段1 1つしか入らないマス：候補が1つのマス（マスの番号の小さい方から）に置く
    段2 1つの列にしか入らない数：行・列・枠（UNITS の順）のうち、ある数字（1から）の入る所が1マスしかなければ置く
    段3 2つの組：1つの行・列・枠に同じ2つの候補だけのマスが2つあれば、その2つの数字をほかのマスの候補から消す（消せた時だけ1回）
    段4 仮に置いて確かめる：候補のいちばん少ないマス（同じなら番号の小さい方）に小さい数字から仮に置き、
        段1〜4 で続けて食い違えばその数字を候補から消す（1回）、解ければそれを答えとする
    手順の数＝当てた回数（置く・消すをそれぞれ1回。仮に置いた1回と、仮に置いた先で当てた回数も足す）。
    返り値 (解けたか, 要った段, 手順の数, 盤)"""
    val = [0] * 81; cand = [ALL] * 81
    try:
        for i, v in enumerate(puz):
            if v:
                _place(cand, val, i, v)
    except _Contra:
        return False, 0, 0, None
    st = {"level": 0, "steps": 0}
    ok = _run(cand, val, max_level, st)
    return ok == 1, st["level"], st["steps"], val


def _run(cand, val, max_level, st):
    """1 解けた / 0 行きづまり / −1 食い違い"""
    try:
        while True:
            if all(val):
                return 1
            hit = False
            for i in range(81):                                   # 段1
                if not val[i] and POP[cand[i]] == 1:
                    _place(cand, val, i, cand[i].bit_length()); st["steps"] += 1; st["level"] = max(st["level"], 1)
                    hit = True; break
            if hit:
                continue
            if max_level < 2:
                return 0
            for u in UNITS:                                       # 段2
                for d in range(9):
                    b = 1 << d; where = -1; n = 0; done = False
                    for i in u:
                        if val[i] == d + 1:
                            done = True; break
                        if cand[i] & b:
                            n += 1; where = i
                    if done:
                        continue
                    if n == 0:
                        raise _Contra
                    if n == 1:
                        _place(cand, val, where, d + 1); st["steps"] += 1; st["level"] = max(st["level"], 2)
                        hit = True; break
                if hit:
                    break
            if hit:
                continue
            if max_level < 3:
                return 0
            for u in UNITS:                                       # 段3
                pairs = {}
                for i in u:
                    if not val[i] and POP[cand[i]] == 2:
                        pairs.setdefault(cand[i], []).append(i)
                for m, cells in pairs.items():
                    if len(cells) >= 3:
                        raise _Contra
                    if len(cells) == 2:
                        ch = False
                        for j in u:
                            if j not in cells and not val[j] and cand[j] & m:
                                cand[j] &= ~m; ch = True
                                if not cand[j]:
                                    raise _Contra
                        if ch:
                            st["steps"] += 1; st["level"] = max(st["level"], 3); hit = True; break
                if hit:
                    break
            if hit:
                continue
            if max_level < 4:
                return 0
            best = min((POP[cand[i]], i) for i in range(81) if not val[i])[1]   # 段4
            st["level"] = 4
            m = cand[best]
            while m:
                b = m & -m; m ^= b; d = b.bit_length()
                c2 = cand[:]; v2 = val[:]
                st["steps"] += 1
                try:
                    _place(c2, v2, best, d)
                    r = _run(c2, v2, max_level, st)
                except _Contra:
                    r = -1
                if r == 1:
                    cand[:] = c2; val[:] = v2
                    return 1
                if r == -1:
                    cand[best] &= ~b
                    if not cand[best]:
                        raise _Contra
                    hit = True; break
            if hit:
                continue
            return 0
    except _Contra:
        return -1


def unique_rate(boards, maker, k, **kw):
    """答えが1つに決まる盤の割合（%）と、その盤の番号の並び"""
    ok = [j for j, b in enumerate(boards) if is_unique(maker(b, k, **kw))]
    return len(ok) / len(boards) * 100, ok


def field_check(boards=None):
    """共通の場の確かめの値（盤1,000枚。消せるだけ消すのは盤1〜20 だけ）"""
    boards = make_field() if boards is None else boards
    b1 = boards[0]
    r30, _ = unique_rate(boards, puzzle_random, 30)
    r40, _ = unique_rate(boards, puzzle_random, 40)
    s40, _ = unique_rate(boards, puzzle_sym, 40)
    mins = []; lv = []; st = []
    for b in boards[:20]:
        sn, mk, _ = ladder(b); mins.append(mk)
        ok, l, s, v = logic_solve(sn[30]); assert ok and v == b["grid"]
        lv.append(l); st.append(s)
    n30 = [count_solutions(puzzle_random(b, 30), 2)[1] for b in boards[:100]]
    got = {
        "boards": len(boards),
        "board1_row1": b1["grid"][:9],
        "board1_row9": b1["grid"][72:],
        "board1_order_first10": b1["order"][:10],
        "board1_sym_first5": b1["sym_order"][:5],
        "board1_empty_box_missing": [b1["empty_box"], list(b1["missing"])],
        "digit_sum_cell0_all": int(sum(b["grid"][0] for b in boards)),
        "unique_random30_pct": round_half_up(r30, 4),
        "unique_random40_pct": round_half_up(r40, 4),
        "unique_sym40_pct": round_half_up(s40, 4),
        "nodes_random30_first100_mean": round_half_up(np.mean(n30), 4),
        "ladder_min_first20": mins,
        "ladder_min_first20_mean": round_half_up(np.mean(mins), 4),
        "level30_first20": lv,
        "steps30_first20_mean": round_half_up(np.mean(st), 4),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
