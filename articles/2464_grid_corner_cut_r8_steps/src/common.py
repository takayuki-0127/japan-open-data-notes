"""共通：フォント・保存先・企画139の共通の場（場の種2457）"""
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


# ---------------- 企画139 共通の場（場の種2457） ----------------
# 架空のマス目の盤の上を動くゲーム。1マスの長さを1とし、マスの位置はマスの真ん中の点 (x, y)（整数）で表す。
# 動き方の決まり（rule）：
#   "r4"  縦横4方向だけ。1歩＝となりのマス（縦か横）
#   "r8"  8方向。斜めのとなりへの1歩も1歩と数える
#   "r8h" 8方向。斜めの1歩を1.5歩と数える
# まっすぐの距離：マスの真ん中どうしの距離 sqrt(dx^2+dy^2)
FIELD_SEED = 2457
RULES = ("r4", "r8", "r8h")
REACH_N = 10                   # 既定の届く範囲（10歩）
BOARD = 60                     # ふさいだ盤の大きさ（60×60）
N_BOARDS = 200                 # ふさいだ盤の枚数
BLOCK_P = 0.2                  # 既定のふさぐ割合（2割）。u＜p のマスをふさぐ
N_STARTS = 5                   # 1枚の盤の出発のマスの数
N_ENEMY_SETS = 1000            # 敵の置き方の組の数
N_ENEMIES = 20                 # 1組の敵の数
ENEMY_R = 15                   # 敵を置くのは、自分のマス（0,0）からまっすぐの距離15以内のマス（自分のマスを除く）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_139.md の「共通の場の確かめの値」）
    "board1_u_first3": [0.238269, 0.314088, 0.159511], "board1_perm_first5": [2583, 218, 1539, 2274, 2237],
    "board1_blocked_n": 703, "blocked_share_all": 0.200244, "board1_starts": [2583, 218, 1539, 2274, 3290],
    "set1_enemy_first3": [[-12, 5], [-13, -2], [-10, -7]], "n_enemy_candidates": 708,
    "reach10_r4_r8_r8h_circle": [221, 441, 281, 317],
    "r4_mean_blocked": 41.9269, "r4_mean_open": 40.0628, "r4_ratio_pct": 4.653, "r4_n_pairs": 2862136,
    "r8_mean_blocked": 32.1509, "r8h_mean_blocked": 37.2018, "r4_reach_share": 0.994448, "enemy_r8_disc_mean": 11.706,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- ふさいでいない盤の歩数（式） ----
def steps_open(dx, dy, rule):
    """ふさいでいない盤での歩数（式）。r4＝|dx|+|dy|、r8＝max、r8h＝max＋0.5×min"""
    ax, ay = np.abs(np.asarray(dx, float)), np.abs(np.asarray(dy, float))
    mx, mn = np.maximum(ax, ay), np.minimum(ax, ay)
    if rule == "r4":
        return ax + ay
    if rule == "r8":
        return mx
    if rule == "r8h":
        return mx + 0.5 * mn
    if rule == "alt":          # 斜めを1歩と2歩に交互に数える（1つ目の斜めは1歩）：max＋floor(min/2)
        return mx + np.floor(mn / 2)
    raise ValueError(rule)


def euclid(dx, dy):
    return np.hypot(np.asarray(dx, float), np.asarray(dy, float))


def square_offsets(R):
    """自分のマス（0,0）から縦横 R 以内のマスの (dx, dy)。並びは dy の小さい順、同じ dy では dx の小さい順"""
    dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
    return dx.ravel(), dy.ravel()


def reach_mask(n=REACH_N, rule="r4", R=None):
    """n 歩で届くマス（自分のマスを含む。歩数≤n）。rule="circle" はまっすぐの距離≤n のマス（円の中のマス）"""
    R = int(np.ceil(n)) + 1 if R is None else R
    dx, dy = square_offsets(R)
    d = euclid(dx, dy) if rule == "circle" else steps_open(dx, dy, rule)
    return dx, dy, d <= n + 1e-9


def reach_count(n=REACH_N, rule="r4"):
    return int(reach_mask(n, rule)[2].sum())


# ---- 六角のマスの盤（場面12） ----
def hex_offsets(R):
    """六角のマス（となりのマスの真ん中どうしの距離1）。座標 (q, r)：真ん中の点は x＝q＋r/2、y＝r×√3/2。
    返り値：q, r, 歩数（6方向で何歩）, まっすぐの距離"""
    r, q = np.mgrid[-R:R + 1, -R:R + 1]
    q, r = q.ravel(), r.ravel()
    steps = (np.abs(q) + np.abs(r) + np.abs(q + r)) / 2
    x, y = q + r / 2, r * np.sqrt(3) / 2
    return q, r, steps, np.hypot(x, y)


# ---- 共通の場：ふさいだ盤と敵の置き方 ----
def make_field(seed=FIELD_SEED, n_boards=N_BOARDS, board=BOARD, n_sets=N_ENEMY_SETS):
    """乱数の引く順番：
    1. 盤1から盤200まで順に、盤ごとに：一様乱数 board×board 個（行が y、列が x）→ u、続けて 0〜board²−1 の並べかえ → perm
    2. 敵の組1から組1,000まで順に：候補のマス（enemy_candidates() の順）から20個を重なりなしで選ぶ番号（rng.choice(候補の数, 20, replace=False)）
    返り値：u (n_boards, board, board)、perm (n_boards, board²)、enemy_idx (n_sets, 20)"""
    rng = np.random.default_rng(seed)
    u = np.empty((n_boards, board, board)); perm = np.empty((n_boards, board * board), dtype=np.int64)
    for b in range(n_boards):
        u[b] = rng.random((board, board))
        perm[b] = rng.permutation(board * board)
    ncand = len(enemy_candidates()[0])
    enemy_idx = np.empty((n_sets, N_ENEMIES), dtype=np.int64)
    for s in range(n_sets):
        enemy_idx[s] = rng.choice(ncand, N_ENEMIES, replace=False)
    return u, perm, enemy_idx


def enemy_candidates(R=ENEMY_R):
    """敵を置ける候補のマス：まっすぐの距離 R 以内、自分のマス（0,0）を除く。並びは square_offsets と同じ"""
    dx, dy = square_offsets(R)
    e = euclid(dx, dy)
    keep = (e <= R + 1e-9) & (e > 0)
    return dx[keep], dy[keep]


def free_cells(u, p=BLOCK_P):
    """通れるマス（u≥p）。ふさぐのは u＜p のマス。盤の外はふさいだマスとみなす"""
    return u >= p


def pick_starts(free, perm, k=N_STARTS):
    """出発のマス：perm の順に見て、通れるマスを先頭から k 個（盤ごと）。平らな番号（y×board＋x）で返す"""
    B = free.shape[0]
    out = np.empty((B, k), dtype=np.int64)
    flat = free.reshape(B, -1)
    for b in range(B):
        ok = perm[b][flat[b][perm[b]]]
        out[b] = ok[:k]
    return out


MOVES4 = [(0, 1), (0, -1), (1, 0), (-1, 0)]          # (dy, dx)
MOVESD = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def grid_steps(free, starts, rule="r4", cut="none"):
    """ふさいだ盤での歩数（近い順に広げて数えるのと同じ値を、くり返しの書きかえで出す）。
    free (B,H,W) 通れるマス、starts (B,K) 出発のマスの平らな番号。
    cut：斜めの1歩でふさいだマスの角をすり抜けてよいか。
      "none" 縦と横のとなりの2マスがどちらも通れるときだけ斜めに動ける（既定）
      "one"  2マスのうち1つでも通れれば斜めに動ける
      "all"  行き先が通れれば斜めに動ける（角をすり抜けてよい）
    返り値 (B,K,H,W) の歩数（float）。届かないマス・ふさいだマスは inf"""
    B, H, W = free.shape
    K = starts.shape[1]
    INF = np.int32(1 << 28)
    c_orth = 2
    c_diag = {"r4": None, "r8": 2, "r8h": 3}[rule]
    d = np.full((B, K, H, W), INF, dtype=np.int32)
    bi = np.repeat(np.arange(B), K); ki = np.tile(np.arange(K), B)
    d[bi, ki, starts.ravel() // W, starts.ravel() % W] = 0
    fpad = np.zeros((B, H + 2, W + 2), dtype=bool); fpad[:, 1:-1, 1:-1] = free
    moves = [(dy, dx, c_orth, None) for dy, dx in MOVES4]
    if c_diag is not None:
        for dy, dx in MOVESD:
            # 行き先 t、元 s＝t−(dy,dx)。角の2マス：s＋(dy,0) と s＋(0,dx)＝t−(0,dx) と t−(dy,0)
            a = fpad[:, 1 - 0:H + 1 - 0, 1 - dx:W + 1 - dx]     # t−(0,dx)
            b = fpad[:, 1 - dy:H + 1 - dy, 1:W + 1]             # t−(dy,0)
            corner = {"none": a & b, "one": a | b, "all": np.ones_like(a)}[cut]
            moves.append((dy, dx, c_diag, corner))
    # 行き先も元も通れること
    ok_list = []
    for dy, dx, c, corner in moves:
        src = fpad[:, 1 - dy:H + 1 - dy, 1 - dx:W + 1 - dx]
        ok = free & src
        if corner is not None:
            ok = ok & corner
        ok_list.append(ok[:, None, :, :])
    dp = np.full((B, K, H + 2, W + 2), INF, dtype=np.int32)
    while True:
        dp[:, :, 1:-1, 1:-1] = d
        new = d.copy()
        for (dy, dx, c, _), ok in zip(moves, ok_list):
            cand = dp[:, :, 1 - dy:H + 1 - dy, 1 - dx:W + 1 - dx] + np.int32(c)
            np.minimum(new, np.where(ok, cand, INF), out=new)
        if np.array_equal(new, d):
            break
        d = new
    out = d.astype(float) / 2
    out[d >= INF] = np.inf
    return out


def open_steps_from(starts, H, W, rule="r4"):
    """同じ出発のマスから、ふさいでいない盤での歩数（式）。(B,K,H,W)"""
    sy, sx = starts // W, starts % W
    yy, xx = np.mgrid[0:H, 0:W]
    return steps_open(xx[None, None] - sx[:, :, None, None], yy[None, None] - sy[:, :, None, None], rule)


def pair_mask(dist, starts, W):
    """数える組：出発のマスから届く通れるマス（出発のマス自身を除く）"""
    m = np.isfinite(dist)
    B, K = starts.shape
    bi = np.repeat(np.arange(B), K); ki = np.tile(np.arange(K), B)
    m[bi, ki, starts.ravel() // W, starts.ravel() % W] = False
    return m


def blocked_stats(u, perm, p=BLOCK_P, rule="r4", cut="none"):
    """ふさいだ盤の歩数と、同じ組のふさいでいない盤の歩数（式）。返り値 dict：
    mean_blocked・mean_open（届く組の平均）・ratio（平均どうしの比−1）・ratio_pair（組ごとの比−1の平均）・n_pairs・reach_share（通れるマスのうち届く割合）"""
    free = free_cells(u, p)
    st = pick_starts(free, perm)
    B, H, W = free.shape
    dist = grid_steps(free, st, rule, cut)
    m = pair_mask(dist, st, W)
    op = open_steps_from(st, H, W, rule)
    db, do = dist[m], op[m]
    nfree = free.reshape(B, -1).sum(axis=1)
    return {"mean_blocked": db.mean(), "mean_open": do.mean(), "ratio": db.mean() / do.mean() - 1,
            "ratio_pair": (db / do - 1).mean(), "n_pairs": int(m.sum()),
            "reach_share": (m.sum(axis=(2, 3)) + 1).sum() / (nfree.sum() * N_STARTS),
            "dist": dist, "open": op, "mask": m, "starts": st, "free": free}


def enemy_positions(enemy_idx):
    """敵の (dx, dy)：(n_sets, 20)"""
    cx, cy = enemy_candidates()
    return cx[enemy_idx], cy[enemy_idx]


def discordant_pairs(steps, dist):
    """20の敵の190組のうち、歩数の順とまっすぐの距離の順が逆になる組の数（どちらかが同じ値の組は入れない）。
    steps・dist は (n_sets, 20)。返り値：逆の組の数・歩数だけ同じ組の数（まっすぐの距離は違う）、どちらも (n_sets,)"""
    i, j = np.triu_indices(steps.shape[1], 1)
    ds = steps[:, i] - steps[:, j]
    de = dist[:, i] - dist[:, j]
    disc = ((ds * de) < 0).sum(axis=1)
    tie_s = ((ds == 0) & (np.abs(de) > 1e-9)).sum(axis=1)
    return disc, tie_s


def field_check(field=None):
    """共通の場の確かめの値"""
    u, perm, eidx = make_field() if field is None else field
    free = free_cells(u)
    st = pick_starts(free, perm)
    s4 = blocked_stats(u, perm, rule="r4")
    s8 = blocked_stats(u, perm, rule="r8")
    s8h = blocked_stats(u, perm, rule="r8h")
    ex, ey = enemy_positions(eidx)
    e = euclid(ex, ey)
    disc8, _ = discordant_pairs(steps_open(ex, ey, "r8"), e)
    _, _, circ = reach_mask(REACH_N, "circle")
    got = {
        "board1_u_first3": [round_half_up(v, 6) for v in u[0, 0, :3]],
        "board1_perm_first5": [int(v) for v in perm[0, :5]],
        "board1_blocked_n": int((~free[0]).sum()),
        "blocked_share_all": round_half_up((~free).mean(), 6),
        "board1_starts": [int(v) for v in st[0]],
        "set1_enemy_first3": [[int(ex[0, k]), int(ey[0, k])] for k in range(3)],
        "n_enemy_candidates": int(len(enemy_candidates()[0])),
        "reach10_r4_r8_r8h_circle": [reach_count(10, "r4"), reach_count(10, "r8"), reach_count(10, "r8h"), int(circ.sum())],
        "r4_mean_blocked": round_half_up(s4["mean_blocked"], 4), "r4_mean_open": round_half_up(s4["mean_open"], 4),
        "r4_ratio_pct": round_half_up(100 * s4["ratio"], 3), "r4_n_pairs": s4["n_pairs"],
        "r8_mean_blocked": round_half_up(s8["mean_blocked"], 4), "r8h_mean_blocked": round_half_up(s8h["mean_blocked"], 4),
        "r4_reach_share": round_half_up(s4["reach_share"], 6),
        "enemy_r8_disc_mean": round_half_up(disc8.mean(), 3),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
