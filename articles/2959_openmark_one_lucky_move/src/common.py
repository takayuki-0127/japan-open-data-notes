"""共通：フォント・保存先・企画180の共通の場（場の種2949）"""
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


# ---------------- 企画180 共通の場（場の種2949） ----------------
# マス目の盤に隠れた印を置き、開けたマスに周り8マスの印の数が出るパズル。
# 手がかり（開いたマスの数）だけで確実に決まるマスを順に開け、決まらなくなったら運に頼って1マス開ける。
# 多くの盤をまとめて numpy で解く。確実に決まるマスは、当てる順番を変えても同じになる。
FIELD_SEED = 2949
N_BOARDS = 10000
SMALL, LARGE = (9, 9), (16, 30)          # （縦, 横）。LARGE は横30×縦16
PAD = 2                                  # 盤の外側に2マスの空き（周りの計算ではみ出さないため）

# 図の色（12本で、同じものには同じ色）
COL = {"small": BLUE, "large": ORANGE,            # 9×9の盤、30×16の盤（どちらも既定の置き方）
       "first_only": GRAY,                        # 最初の1マスだけ印でない決まり
       "one_number": LIGHT,                       # 1つのマスの数だけで決める解き方
       "random_guess": "#8a5cc2",                 # 運に頼るとき、でたらめに選ぶ
       "independent": GREEN}                      # マスごとにでたらめに置く（印の数が盤ごとに違う）

FIELD_EXPECTED = {'small_u_first3': [0.805607, 0.989237, 0.896784],
 'small_first5': [23, 66, 69, 23, 64],
 'small_marks': 12,
 'small_board1_marks_first5': [3, 4, 16, 18, 37],
 'small_solved_1000': 690,
 'small_win_1000': 906,
 'small_guesses_sum_1000': 547,
 'small_guesses_first10': [0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
 'small_stuck_open_first10': [-1, -1, -1, -1, 68, -1, 68, -1, -1, -1],
 'small_only_solved_1000': 221,
 'small_only_first_zero_1000': 334,
 'small_only_first_area_sum_1000': 10509,
 'large_u_first3': [0.967791, 0.989995, 0.411109],
 'large_first5': [363, 101, 6, 394, 8],
 'large_marks': 72,
 'large_board1_marks_first5': [5, 7, 13, 16, 37],
 'large_solved_1000': 568,
 'large_win_1000': 826,
 'large_guesses_sum_1000': 898,
 'large_guesses_first10': [0, 0, 0, 1, 2, 0, 0, 2, 1, 0],
 'large_stuck_open_first10': [-1, -1, -1, 405, 404, -1, -1, 16, 407, -1],
 'large_only_solved_1000': 159,
 'large_only_first_zero_1000': 307,
 'large_only_first_area_sum_1000': 20760}


def round_half_up(x, nd=0):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def se_pct(p_pct, n):
    """割合（%）の標準誤差（ポイント）"""
    p = p_pct / 100
    return 100 * float(np.sqrt(p * (1 - p) / n))


def se_mean(x):
    """平均の標準誤差（盤ごとの差に使えば、同じ盤どうしの差の標準誤差）"""
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def n_marks(density, size):
    """印の数＝密度×マスの数を四捨五入（0.5は切り上げ）"""
    return int(round_half_up(density * size[0] * size[1]))


def make_field(size, n=N_BOARDS, seed=FIELD_SEED):
    """盤ごとの乱数。盤1から順に、1枚ごとに 一様0〜1 を（マスの数×2＋1）個引く：
    u（印の置き順：小さい順に印を置く）、v（割合が同じマスを選ぶ順・でたらめに選ぶ順）、最初の1マス"""
    cells = size[0] * size[1]
    x = np.random.default_rng([seed, size[0], size[1]]).random((n, 2 * cells + 1))
    return {"size": size, "u": x[:, :cells], "v": x[:, cells:2 * cells],
            "first": np.floor(x[:, -1] * cells).astype(np.int64)}


def place(field, density=None, marks=None, around=True, independent=False):
    """印の盤（盤の数×マスの数、True＝印）。最初の1マスとその周りには置かない（around=False なら最初の1マスだけに置かない）。
    ふつうは印の数をちょうど marks（なければ n_marks(density)）個。independent=True なら、置けるマスごとに
    「その個数÷置けるマスの数」の割合ででたらめに置く（印の数の平均はちょうど置くときと同じ）"""
    h, w = field["size"]
    u, first = field["u"].copy(), field["first"]
    rows = np.arange(len(u))
    if around:
        fr, fc = first // w, first % w
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = fr + dr, fc + dc
                ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
                u[rows[ok], r[ok] * w + c[ok]] = 9.0
    else:
        u[rows, first] = 9.0
    m = n_marks(density, field["size"]) if marks is None else marks
    if independent:
        return u < m / (u < 9).sum(1, keepdims=True)
    out = np.zeros(u.shape, dtype=bool)
    if m > 0:
        np.put_along_axis(out, np.argpartition(u, m - 1, axis=1)[:, :m], True, axis=1)
    return out


def _sum8(a):
    """周り8マスの合計（a は 盤×縦×横 の uint8、外側の空きつき）"""
    s = a.copy()
    s[:, 1:] += a[:, :-1]; s[:, :-1] += a[:, 1:]
    t = s.copy()
    t[:, :, 1:] += s[:, :, :-1]; t[:, :, :-1] += s[:, :, 1:]
    return t - a


def numbers(mark, size):
    """マスごとの周りの印の数（印のマスにも数は入る）"""
    h, w = size
    a = np.zeros((len(mark), h + 2, w + 2), dtype=np.uint8)
    a[:, 1:-1, 1:-1] = mark.reshape(-1, h, w)
    return _sum8(a)[:, 1:-1, 1:-1].reshape(len(mark), h * w)


def _pair_table(width):
    """2つのマス A・B（ずれは縦横とも2以内）の、共通の周り・Aだけの周り・Bだけの周り（A からの位置）"""
    around = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)]
    table = []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if (dr, dc) == (0, 0):
                continue
            a, b = set(around), {(r + dr, c + dc) for r, c in around}
            f = lambda s: np.array([r * width + c for r, c in sorted(s)], dtype=np.int64)
            table.append((dr * width + dc, f(a & b), f(a - b), f(b - a)))
    return table


def _solve_chunk(mark, first, v, size, level, guess, stop, use_total):
    h, w = size
    n, H, W = len(mark), h + 2 * PAD, w + 2 * PAD
    inside = np.zeros((H, W), dtype=bool); inside[PAD:-PAD, PAD:-PAD] = True
    mk = np.zeros((n, H, W), dtype=bool); mk[:, PAD:-PAD, PAD:-PAD] = mark.reshape(n, h, w)
    num = _sum8(mk.view(np.uint8))
    op, fl = np.zeros((n, H, W), dtype=bool), np.zeros((n, H, W), dtype=bool)
    op[np.arange(n), PAD + first // w, PAD + first % w] = True
    total, goal = mark.sum(1), h * w - mark.sum(1)
    table = _pair_table(W)
    out = {"stuck_open": np.full(n, -1), "guesses": np.zeros(n, dtype=np.int64), "hits": np.zeros(n, dtype=np.int64),
           "first_hit": np.zeros(n, dtype=np.int64), "opened": np.zeros(n, dtype=np.int64),
           "guess_map": np.zeros((n, h * w), dtype=bool)}
    act = np.arange(n)                                   # まだ続いている盤
    while len(act):
        o, f = op[act], fl[act]
        o0, f0 = o.copy(), f.copy()
        unk = ~o & ~f & inside
        u = _sum8(unk.view(np.uint8))
        r = num[act] - _sum8(f.view(np.uint8))           # そのマスの周りに残る印の数
        front = o & (u > 0)
        # 段1：1つのマスの数だけで決める
        o |= unk & (_sum8((front & (r == 0)).view(np.uint8)) > 0)
        f |= unk & (_sum8((front & (r == u)).view(np.uint8)) > 0)
        moved = ((o != o0) | (f != f0)).any((1, 2))
        # 段2：2つのマスの数を合わせて決める（段1 で進まなかった盤だけ）
        if level >= 2 and not moved.all():
            still = front & ~moved[:, None, None]
            p = np.flatnonzero(still)
            fr, uu, uf, rf = still.ravel(), unk.ravel(), u.ravel(), r.ravel().astype(np.int16)
            of, ff = o.reshape(-1), f.reshape(-1)
            for shift, both, a_only, b_only in table:
                q = p[fr[p + shift]]
                if not len(q):
                    continue
                common = np.zeros(len(q), dtype=np.int16)
                for d in both:
                    common += uu[q + d]
                hit = q[rf[q] - rf[q + shift] == uf[q] - common]
                for d in a_only:
                    c = hit + d; ff[c[uu[c]]] = True
                for d in b_only:
                    c = hit + d; of[c[uu[c]]] = True
            moved |= ((o != o0) | (f != f0)).any((1, 2))
        if use_total and not moved.all():                # 残りの印の数が0なら残りを全部開ける
            z = ~moved & (total[act] == f.sum((1, 2)))
            o[z] |= unk[z]
            moved |= z & unk.any((1, 2))
        op[act], fl[act] = o, f
        cnt = o.sum((1, 2))
        done = cnt == goal[act]
        stuck = ~moved & ~done
        out["opened"][act] = cnt
        if stuck.any():
            s = np.flatnonzero(stuck); b = act[s]
            new = out["stuck_open"][b] < 0
            out["stuck_open"][b[new]] = cnt[s[new]]
            if guess is None:
                done |= stuck
            else:
                key = np.full((len(b), H, W), 99.0)
                vv = np.zeros((len(b), H, W)); vv[:, PAD:-PAD, PAD:-PAD] = v[b].reshape(-1, h, w)
                k = unk[s]
                if guess == "random":
                    key[k] = vv[k]
                else:
                    ratio = np.where(front[s], r[s] / np.maximum(u[s], 1), 0.0)
                    near = np.zeros_like(ratio)           # 周りの数から見た割合のうち、いちばん高いもの
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr or dc:
                                near = np.maximum(near, np.roll(ratio, (dr, dc), (1, 2)))
                    rest = (total[b] - f[s].sum((1, 2))) / k.sum((1, 2))
                    near = np.where(near > 0, near, rest[:, None, None])
                    key[k] = (near + vv * 1e-9)[k]
                pick = key.reshape(len(b), -1).argmin(1)
                pr, pc = pick // W, pick % W
                bad = mk[b, pr, pc]
                op[b[~bad], pr[~bad], pc[~bad]] = True
                fl[b[bad], pr[bad], pc[bad]] = True       # 印を開けたら、印と分かったことにして続ける
                out["guesses"][b] += 1
                out["guess_map"][b, (pr - PAD) * w + pc - PAD] = True
                out["hits"][b] += bad
                fh = bad & (out["first_hit"][b] == 0)
                out["first_hit"][b[fh]] = out["guesses"][b[fh]]
                out["opened"][b] += ~bad
                done[s] = out["opened"][b] == goal[b]
                if stop == "hit":
                    done[s] |= bad
        act = act[~done]
    return out


def solve(mark, field, level=2, guess="low", stop="end", use_total=False, chunk=500):
    """盤をまとめて解く。返り値は盤ごとの並び（dict）：
      solved     手がかりだけで最後まで解けた（運に頼った回数が0）
      stuck_open 初めて確実に決まるマスがなくなった時に開いていたマスの数（なければ −1）
      guesses    運に頼って開けた回数、hits そのうち印だった回数、first_hit 初めて印を開けたのが何回目か（なければ0）
      win        印を1つも開けずに最後まで開けた
      guess_map  運に頼って開けたマス（盤×マスの数）
    level  1＝1つのマスの数だけ、2＝2つのマスの数も合わせる
    guess  "low"＝印のありそうな割合がいちばん低いマス、"random"＝でたらめ、None＝運に頼らず止まる
    stop   "end"＝印を開けても続ける、"hit"＝印を開けたら終わり
    use_total  True なら、残りの印の数が0になったら残りを全部開ける"""
    parts = [_solve_chunk(mark[i:i + chunk], field["first"][i:i + chunk], field["v"][i:i + chunk],
                          field["size"], level, guess, stop, use_total) for i in range(0, len(mark), chunk)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    safe = mark.shape[1] - mark.sum(1)
    out["solved"] = out["stuck_open"] < 0
    out["win"] = (out["opened"] == safe) & (out["hits"] == 0)
    out["open_share"] = np.where(out["solved"], 100.0, 100.0 * out["stuck_open"] / safe)
    return out


def first_open(mark, field):
    """最初の1マスの数と、そこから広がって開くマスの数（数が0なら周りを開け、開いたマスも0ならさらに周りを開ける）"""
    h, w = field["size"]
    n = len(mark); num = numbers(mark, field["size"])
    rows = np.arange(n)
    zero = np.zeros((n, h + 2, w + 2), dtype=bool); zero[:, 1:-1, 1:-1] = (num == 0).reshape(n, h, w) & ~mark.reshape(n, h, w)
    op = np.zeros_like(zero); op[rows, 1 + field["first"] // w, 1 + field["first"] % w] = True
    while True:
        src = op & zero
        new = op | (_sum8(src.view(np.uint8)) > 0)
        new[:, [0, -1]] = False; new[:, :, [0, -1]] = False
        if (new == op).all():
            break
        op = new
    return num[rows, field["first"]].astype(np.int64), op.sum((1, 2))


def place_kind(size):
    """マスの場所：0＝真ん中（周りが8マス）、1＝端（角でない、周りが5マス）、2＝角（周りが3マス）"""
    r, c = np.divmod(np.arange(size[0] * size[1]), size[1])
    return ((r == 0) | (r == size[0] - 1)).astype(int) + ((c == 0) | (c == size[1] - 1)).astype(int)


def field_check():
    """共通の場の確かめの値を出す"""
    got = {}
    for name, size, dens in (("small", SMALL, 0.15), ("large", LARGE, 0.15)):
        fd = make_field(size, 1000)
        mk = place(fd, dens)                             # 最初の1マスの周りも印でない（既定）
        only = place(fd, dens, around=False)             # 最初の1マスだけ印でない
        got[f"{name}_u_first3"] = [round_half_up(x, 6) for x in fd["u"][0, :3]]
        got[f"{name}_first5"] = [int(x) for x in fd["first"][:5]]
        got[f"{name}_marks"] = int(mk[0].sum())
        got[f"{name}_board1_marks_first5"] = [int(x) for x in np.flatnonzero(mk[0])[:5]]
        r = solve(mk, fd)
        got[f"{name}_solved_1000"] = int(r["solved"].sum())
        got[f"{name}_win_1000"] = int(r["win"].sum())
        got[f"{name}_guesses_sum_1000"] = int(r["guesses"].sum())
        got[f"{name}_guesses_first10"] = [int(x) for x in r["guesses"][:10]]
        got[f"{name}_stuck_open_first10"] = [int(x) for x in r["stuck_open"][:10]]
        got[f"{name}_only_solved_1000"] = int(solve(only, fd, guess=None)["solved"].sum())
        num, area = first_open(only, fd)
        got[f"{name}_only_first_zero_1000"] = int((num == 0).sum())
        got[f"{name}_only_first_area_sum_1000"] = int(area.sum())
    return got


if __name__ == "__main__":
    import json
    g = field_check()
    print(json.dumps(g, ensure_ascii=False, indent=1))
    print("all_equal", g == FIELD_EXPECTED)
