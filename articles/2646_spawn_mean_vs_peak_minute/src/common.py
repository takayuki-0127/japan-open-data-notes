"""共通：フォント・保存先・企画154の共通の場（場の種2637）"""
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

# ---------------- 企画154 共通の場（場の種2637） ----------------
# 架空の「敵が時間ごとに出てくるゲーム」。1回の遊び＝600秒（10分）。敵は出る時刻に1体ずつ出る。
# 遊ぶ人は画面の中の敵を、出た順に1体ずつ倒す（1体を倒し終えたら、次にいちばん早く出た敵にかかる）。
# 同時にいる数＝出たがまだ倒されていない敵の数。上限に届いている時刻に出る敵は出ない（捨てる、既定）。
FIELD_SEED = 2637
N_PLAYS = 10_000               # 1回10分の遊びを10,000回
T_PLAY = 600.0                 # 1回の長さ（秒）
K_DRAW = 600                   # 1回ごとに出る間隔・倒す時間の基を600個ずつ引く
INTERVAL = 2.0                 # 出る間隔（秒、既定は一定）
CAP = 20                       # 同時にいる数の上限（既定）
SYM_SD = 0.2                   # 左右対称の山の形：平均×(1＋0.2z)、平均の0.2倍より下は0.2倍に
RIGHT_CV = 1.0                 # 右に長い形：平均×exp(σz−σ²/2)、σ=√ln(1+CV²)
PLAYERS = {"A": 1.5, "B": 1.8, "C": 2.0, "D": 2.2, "E": 2.5}   # 遊ぶ人A〜E の倒す時間の平均（秒）
FIELD_SIZE = 40.0              # 広場 40×40（単位なし）
SPAWN_XY = np.array([[0, 0], [20, 0], [40, 0], [0, 20], [40, 20], [0, 40], [20, 40], [40, 40]], float)  # 出る場所8か所
PLAYER_AREA = (10.0, 30.0)     # 遊ぶ人は真ん中の20×20 の中、10秒ごとに置き直す
POS_STEP = 10.0
ENEMY_SPEED = 2.0              # 敵の近づく速さ（1秒に2）。近づくまでの時間＝距離÷2

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_154.md の「共通の場の確かめの値」）
    "e_first5": [0.0951, 0.3106, 0.7143, 0.0773, 0.1119],
    "z_first5": [0.417, 0.5502, -1.2506, -1.8429, 0.2414],
    "place_first5": [7, 7, 3, 6, 7],
    "e_mean": 1.0001,
    "z_mean": 0.0001,
    "A": {"mean_count": 0.7534, "max_count": 2.0, "blocked": 0.0, "killed": 299.9509, "play1_blocked": 0, "play1_killed": 300, "little_maxdiff_ok": True},
    "B": {"mean_count": 0.9789, "max_count": 2.0979, "blocked": 0.0, "killed": 299.5716, "play1_blocked": 0, "play1_killed": 299, "little_maxdiff_ok": True},
    "C": {"mean_count": 2.7103, "max_count": 5.5828, "blocked": 0.0, "killed": 296.8498, "play1_blocked": 0, "play1_killed": 295, "little_maxdiff_ok": True},
    "D": {"mean_count": 13.1445, "max_count": 19.9973, "blocked": 8.9215, "killed": 272.1155, "play1_blocked": 11, "play1_killed": 270, "little_maxdiff_ok": True},
    "E": {"mean_count": 16.6771, "max_count": 20.0, "blocked": 41.354, "killed": 239.4689, "play1_blocked": 42, "play1_killed": 239, "little_maxdiff_ok": True},
    "random_spawned_mean": 301.0244,
    "random_first5": [0.0, 0.1901, 0.8114, 2.24, 2.3946],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, N=N_PLAYS, K=K_DRAW):
    """遊び N 回ぶんの乱数の基を作る。乱数を引く順番（この順、使うかどうかに関係なく全部引く）：
    ① 出る間隔の基 e：平均1の指数（でたらめに出る間隔、N×K）。でたらめの間隔＝平均の間隔×e
    ② 倒す時間の基 z：平均0・標準偏差1の左右対称の山（N×K）。k 番目に出た（上限で捨てられなかった）敵に z[:, k] を使う
    ③ 出る場所：整数0〜7（N×K）。k 番目に出る時刻の敵の場所（上限で捨てられた時刻も1つ使う）
    ④ 遊ぶ人の場所：一様10〜30（N×60×2）。0〜10秒、10〜20秒…の60区間の x・y"""
    rng = np.random.default_rng(seed)
    e = rng.exponential(1.0, (N, K))
    z = rng.standard_normal((N, K))
    place = rng.integers(0, 8, (N, K)).astype(np.int8)
    pos = rng.uniform(PLAYER_AREA[0], PLAYER_AREA[1], (N, int(T_PLAY / POS_STEP), 2))
    return {"e": e, "z": z, "place": place, "pos": pos, "N": N, "K": K}


# ---------- 出る時刻（N×K、600秒以降は inf） ----------
def spawn_const(F, interval=INTERVAL):
    """一定の間隔：1体目は0秒、k 体目は interval×(k−1) 秒"""
    t = np.arange(F["K"]) * float(interval)
    A = np.broadcast_to(t, (F["N"], F["K"])).copy()
    A[A >= T_PLAY] = np.inf
    return A


def spawn_random(F, mean=INTERVAL):
    """でたらめな間隔（平均 mean）：1体目は0秒、間隔＝mean×e（①を前から使う）"""
    A = np.zeros((F["N"], F["K"]))
    A[:, 1:] = np.cumsum(mean * F["e"][:, :-1], axis=1)
    A[A >= T_PLAY] = np.inf
    return A


def spawn_wave(F, fast=1.0, slow=4.0, fast_len=20.0, period=60.0):
    """波のような出方：period 秒ごとに、はじめの fast_len 秒は fast 秒に1体、残りは slow 秒に1体（どちらも区間の頭から）"""
    t = []
    for p0 in np.arange(0, T_PLAY, period):
        t += list(p0 + np.arange(0, fast_len, fast)) + list(p0 + fast_len + np.arange(0, period - fast_len, slow))
    t = np.array(sorted(x for x in t if x < T_PLAY))
    A = np.full((F["N"], F["K"]), np.inf)
    A[:, :len(t)] = t
    return A


def spawn_shrink(F, start=2.0, end=1.0):
    """出る間隔を T_PLAY 秒かけて start から end へまっすぐ縮める：t_{k+1}＝t_k＋(start−(start−end)×t_k/600)"""
    t = [0.0]
    while True:
        nxt = t[-1] + start - (start - end) * t[-1] / T_PLAY
        if nxt >= T_PLAY:
            break
        t.append(nxt)
    A = np.full((F["N"], F["K"]), np.inf)
    A[:, :len(t)] = t
    return A


# ---------- 倒す時間（N×K、k 番目に出た敵の時間） ----------
def kill_sym(F, mean, sd=SYM_SD):
    """左右対称の山の形（既定）：mean×max(1＋sd×z, 0.2)"""
    return mean * np.maximum(1.0 + sd * F["z"], 0.2)


def kill_right(F, mean, cv=RIGHT_CV):
    """右に長い形：mean×exp(σz−σ²/2)、σ＝√ln(1＋cv²)（平均は mean のまま）"""
    s = np.sqrt(np.log(1.0 + cv * cv))
    return mean * np.exp(s * F["z"] - s * s / 2)


# ---------- 遊びを流す ----------
def run_drop(A, S, cap=CAP, T=T_PLAY):
    """上限に届いている時刻に出る敵は出ない（捨てる、既定）。cap=None は上限なし。
    出た敵は出た順に倒す：倒し終わる時刻 D＝max(出た時刻, 前の敵を倒し終えた時刻)＋倒す時間。
    返り値 dict：A（出た時刻、捨てた敵と600秒以降は inf）、D（倒し終わる時刻、出なかった敵は inf）、
    blocked（上限で出なかった数、回ごと）、spawned（出た数）"""
    N, K = A.shape
    Aout = np.full((N, K), np.inf); D = np.full((N, K), np.inf)
    last = np.full(N, -np.inf); nacc = np.zeros(N, np.int64); blocked = np.zeros(N, np.int64)
    rows = np.arange(N)
    if cap is not None:
        buf = np.full((N, cap), -np.inf); pos = np.zeros(N, np.int64)
    for k in range(K):
        a = A[:, k]
        act = a < T
        if not act.any():
            break
        if cap is not None:
            ok = act & ((buf > a[:, None]).sum(1) < cap)
        else:
            ok = act
        blocked += act & ~ok
        s = S[rows, np.minimum(nacc, K - 1)]
        d = np.maximum(a, last) + s
        Aout[ok, k] = a[ok]; D[ok, k] = d[ok]; last[ok] = d[ok]
        if cap is not None:
            r = rows[ok]; buf[r, pos[r]] = d[ok]; pos[r] = (pos[r] + 1) % cap
        nacc += ok
    return {"A": Aout, "D": D, "blocked": blocked, "spawned": nacc}


def run_pause(I, S, cap=CAP, T=T_PLAY):
    """上限に届いている間は出る時計を止める決まり。I は k 体目のあとの間隔（N×K）。
    上限に届いた瞬間に時計が止まり、いちばん早く出た敵が倒されたら動きだし、そこから I 秒後に次が出る。"""
    N, K = I.shape
    Aout = np.full((N, K), np.inf); D = np.full((N, K), np.inf)
    last = np.full(N, -np.inf); nxt = np.zeros(N); n = np.zeros(N, np.int64)
    buf = np.full((N, cap), -np.inf); pos = np.zeros(N, np.int64); rows = np.arange(N)
    for k in range(K):
        a = nxt.copy(); act = a < T
        if not act.any():
            break
        insys = (buf > a[:, None]).sum(1)
        s = S[rows, k]
        d = np.maximum(a, last) + s
        Aout[act, k] = a[act]; D[act, k] = d[act]; last[act] = d[act]
        r = rows[act]; buf[r, pos[r]] = d[act]; pos[r] = (pos[r] + 1) % cap
        full = (insys + 1) >= cap
        head = np.where(buf > a[:, None], buf, np.inf).min(1)
        nxt = np.where(act, np.where(full, head + I[:, k], a + I[:, k]), np.inf)
        n += act
    return {"A": Aout, "D": D, "blocked": np.zeros(N, np.int64), "spawned": n}


def run_trigger(S, n0=5, delay=1.0, T=T_PLAY):
    """1体倒すと delay 秒後に次が出る決まり。0秒に n0 体出て、時間では出ない。"""
    N, K = S.shape
    A = np.full((N, K), np.inf); D = np.full((N, K), np.inf)
    A[:, :n0] = 0.0; last = np.full(N, -np.inf)
    for k in range(K):
        a = A[:, k]
        if not (a < T).any():
            break
        d = np.maximum(a, last) + S[:, k]
        act = a < T
        D[act, k] = d[act]; last[act] = d[act]
        if k + n0 < K:
            A[:, k + n0] = np.where(act & (d + delay < T), d + delay, np.inf)
    return {"A": A, "D": D, "blocked": np.zeros(N, np.int64), "spawned": (A < T).sum(1)}


def count_stats(A, D, T=T_PLAY, above=(), minutes=True, chunk=1000):
    """同時にいる数の時間の動き（回ごと、0〜T 秒）。A＝数え始める時刻、D＝数え終わる時刻（A<D の分だけ数える）。
    返り値 dict：mean（時間で平均した数）、max（いちばん多い瞬間の数）、above[th]（数が th を超えていた秒）、
    minute（1分ごとの平均、N×10）、killed（T 秒までに倒した数）"""
    N, K = A.shape
    out = {"mean": np.zeros(N), "max": np.zeros(N, np.int64), "killed": np.zeros(N, np.int64),
           "above": {th: np.zeros(N) for th in above}}
    nb = int(T // 60)
    if minutes:
        out["minute"] = np.zeros((N, nb))
    bounds = np.arange(0, T + 1e-9, 60.0)
    for c0 in range(0, N, chunk):
        a = A[c0:c0 + chunk]; d = D[c0:c0 + chunk]; n = a.shape[0]
        valid = (a < T) & (d > a)
        ta = np.where(valid, a, np.inf)
        td = np.where(valid & (d < T), d, np.inf)
        out["killed"][c0:c0 + n] = (np.isfinite(D[c0:c0 + n]) & (D[c0:c0 + n] < T)).sum(1)
        tb = np.broadcast_to(bounds, (n, len(bounds)))
        t = np.concatenate([ta, td, tb], 1)
        dl = np.concatenate([np.isfinite(ta) * 1.0, -1.0 * np.isfinite(td), np.zeros_like(tb)], 1)
        key = t + dl * 1e-9          # 同じ時刻なら倒すのが先
        o = np.argsort(key, axis=1, kind="stable")
        t = np.take_along_axis(t, o, 1); dl = np.take_along_axis(dl, o, 1)
        t = np.minimum(t, T)
        cnt = np.cumsum(dl, 1)
        dur = np.diff(np.concatenate([t, np.full((n, 1), T)], 1), axis=1)
        out["mean"][c0:c0 + n] = (cnt * dur).sum(1) / T
        out["max"][c0:c0 + n] = cnt.max(1)
        for th in above:
            out["above"][th][c0:c0 + n] = (dur * (cnt > th)).sum(1)
        if minutes:
            mid = np.floor(np.minimum(t, T - 1e-9) / 60.0).astype(int)
            for m in range(nb):
                out["minute"][c0:c0 + n, m] = (cnt * dur * (mid == m)).sum(1) / 60.0
    return out


def approach_time(F, A, rule="random", chunk=1000):
    """出る場所から遊ぶ人のそばまで近づく時間（N×K、出ない所は inf）。rule="random"：③の場所（既定）、
    "near"：その時刻の遊ぶ人にいちばん近い場所。遊ぶ人の場所は出た時刻の10秒区間の値（④）。近づく時間＝距離÷ENEMY_SPEED"""
    N, K = A.shape
    fin = np.isfinite(A)
    kf = int(np.nonzero(fin.any(0))[0].max()) + 1 if fin.any() else 0
    out = np.full((N, K), np.inf)
    for c0 in range(0, N, chunk):
        a = A[c0:c0 + chunk, :kf]
        seg = np.clip(np.floor(np.where(np.isfinite(a), a, 0) / POS_STEP).astype(int), 0, F["pos"].shape[1] - 1)
        px = np.take_along_axis(F["pos"][c0:c0 + chunk, :, 0], seg, 1)
        py = np.take_along_axis(F["pos"][c0:c0 + chunk, :, 1], seg, 1)
        if rule == "near":
            dd = np.full(a.shape, np.inf)
            for xy in SPAWN_XY:
                dd = np.minimum(dd, np.hypot(px - xy[0], py - xy[1]))
        else:
            pl = F["place"][c0:c0 + chunk, :kf].astype(int)
            dd = np.hypot(px - SPAWN_XY[pl, 0], py - SPAWN_XY[pl, 1])
        out[c0:c0 + chunk, :kf] = np.where(np.isfinite(a), dd / ENEMY_SPEED, np.inf)
    return out


def field_check(field=None):
    """共通の場の確かめの値（一定2秒・上限20・遊ぶ人A〜E・左右対称の山・10,000回）"""
    F = make_field() if field is None else field
    A = spawn_const(F)
    got = {
        "e_first5": [round_half_up(x, 4) for x in F["e"][0, :5]],
        "z_first5": [round_half_up(x, 4) for x in F["z"][0, :5]],
        "place_first5": [int(x) for x in F["place"][0, :5]],
        "e_mean": round_half_up(F["e"].mean(), 4),
        "z_mean": round_half_up(F["z"].mean(), 4),
    }
    for p, m in PLAYERS.items():
        r = run_drop(A, kill_sym(F, m))
        st = count_stats(r["A"], r["D"], minutes=False)
        w = np.where(r["A"] < T_PLAY, np.minimum(r["D"], T_PLAY) - r["A"], np.nan)
        little = (r["spawned"] / T_PLAY) * np.nanmean(w, 1)
        got[p] = {"mean_count": round_half_up(st["mean"].mean(), 4), "max_count": round_half_up(st["max"].mean(), 4),
                  "blocked": round_half_up(r["blocked"].mean(), 4), "killed": round_half_up(st["killed"].mean(), 4),
                  "play1_blocked": int(r["blocked"][0]), "play1_killed": int(st["killed"][0]),
                  "little_maxdiff_ok": bool(np.abs(little - st["mean"]).max() < 1e-6)}
    R = spawn_random(F)
    got["random_spawned_mean"] = round_half_up((R < T_PLAY).sum(1).mean(), 4)
    got["random_first5"] = [round_half_up(x, 4) for x in R[0, :5]]
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
