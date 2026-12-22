"""共通：フォント・保存先・企画161の共通の場（場の種2721）"""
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

# ---------------- 企画161 共通の場（場の種2721） ----------------
# 架空の計算機の台 n 台で仕事を分け合う仕組み。台ごとの「ふだんの使用の割合」u（1＝100%）を作成者が置く。
# 1台が止まると、その台が持っていた仕事（受け持った分を含む）を決まりに従って残りの台が受け持ち、
# 受け持ったあとの使用の割合が 100% を超えた（＞1）台も止まる。止まった台は戻らない（1回の連鎖の中で）。
# 「止まる台数」＝最初に止まった台を除き、連鎖で続けて止まった台数（0〜n−1）。
FIELD_SEED = 2721
N_RUNS = 20_000                # 1回＝1台が止まる出来事。20,000回
N_MAX = 40                     # 乱数は40台分引く（n 台の場面は先頭 n 列を使う）
N_DEF = 10                     # 台数（既定）
M_DEF = 0.85                   # ふだんの使用の割合の平均（既定 85%）
D_DEF = 0.05                   # 台ごとのばらつきの幅（既定 ±5ポイント、一様）
CAP = 1.0                      # 止まる上限（使用の割合 100% を超えたら止まる）
RULES = ("均等", "隣の1台", "空いている台へ", "近い3台")

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_161.md の「共通の場の確かめの値」）
    "run1_v_first3": [0.141166, 0.704471, 0.482639], "r_first3": [0.430708, 0.310358, 0.147184],
    "run1_u_first5": [0.814117, 0.870447, 0.848264, 0.880017, 0.808152], "first_first10": [4, 3, 1, 9, 6, 5, 5, 9, 8, 3],
    "first_count": [2076, 1996, 1981, 2011, 1920, 1996, 2052, 1983, 2021, 1964], "u_mean": 0.850031, "sum_mean": 8.50031,
    "equal85": [0.0, 0.0], "equal86": [3.4034, 37.815], "equal88": [8.5302, 94.78], "equal90": [8.978, 99.755],
    "neighbor85": [9.0, 100.0], "neighbor50": [4.4748, 49.72], "fill88": [0.1202, 1.335], "fill90": [4.4951, 49.945],
    "local3_73": [4.7205, 52.45],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, N=N_RUNS):
    """場の乱数を引く。引く順番（この順、場面に関係なく全部引く）：
    ① 台ごとのばらつき v：一様 0〜1（N×40個）
    ② 最初に止まる台を決める r：一様 0〜1（N個）
    返り値 dict：v（N×40）、r（N）"""
    rng = np.random.default_rng(seed)
    v = rng.random((N, N_MAX))
    r = rng.random(N)
    return {"v": v, "r": r}


def loads(F, n=N_DEF, m=M_DEF, d=D_DEF):
    """台ごとのふだんの使用の割合 u＝m＋d×(2v−1)（先頭 n 列。台 0〜n−1）。m＋d は 1 未満にする"""
    if m + d >= CAP:
        raise ValueError("ふだんの使用の割合が100%以上の台ができる（m＋d＜1 にする）")
    return m + d * (2 * F["v"][:, :n] - 1)


def first_mask(F, n=N_DEF):
    """最初に止まる台：floor(r×n) 番の台（どの台も同じ割合）。N×n の bool"""
    f = np.floor(F["r"] * n).astype(np.int64)
    M = np.zeros((len(f), n), dtype=bool)
    M[np.arange(len(f)), f] = True
    return M


# ---- 受け持たせ方（どれも N 回をまとめて数える。返り値は止まった台の N×n の bool。最初の台を含む） ----
def cascade_equal(u, failed0, shed=0.0, cap=CAP):
    """残り全部で均等：止まった台の仕事の合計 S を、動いている台 k 台で等しく分ける。
    動いている台の使用の割合＝(u＋S／k)×(1−shed)。shed は断る仕事の割合（場面7、既定0）。
    ＞cap の台が止まり、止まる台がなくなるまでくり返す"""
    u = np.asarray(u, float); dead = failed0.copy()
    tot = u.sum(1)
    while True:
        alive = ~dead
        k = alive.sum(1)
        S = tot - np.where(alive, u, 0).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = (u + np.where(k > 0, S / np.maximum(k, 1), 0)[:, None]) * (1 - shed)
        new = alive & (L > cap)
        if not new.any():
            return dead
        dead |= new


def cascade_local(u, failed0, k=3, cap=CAP):
    """近い k 台：止まった台が持っていた仕事（受け持った分を含む）を、輪の上で後ろに続く（番号の大きい方へ、
    最後の台の次は台0）動いている k 台で等しく分ける（動いている台が k 台より少なければその全部で）。
    1回りごとに ＞cap の台をまとめて止め、止まった台の仕事を、その回りで止まった台を除いた動いている台へ渡す。
    k=1 が「隣の1台が全部」"""
    u = np.asarray(u, float)
    N, n = u.shape
    L = u.copy()
    dead = np.zeros((N, n), dtype=bool)
    new = failed0.copy()
    ar = np.arange(N)
    while new.any():
        dead |= new
        alive = ~dead
        cnt = alive.sum(1)
        order = np.argsort(~alive, axis=1, kind="stable")       # 動いている台の番号が小さい順に前へ
        le = np.cumsum(alive, axis=1)                            # 番号 i までに動いている台の数
        rows, cols = np.nonzero(new & (cnt > 0)[:, None])
        if len(rows):
            kk = np.minimum(k, cnt[rows])
            share = L[rows, cols] / kk
            r0 = le[rows, cols]                                  # 止まった台 i の後ろで最初に動いている台の順位
            for j in range(int(kk.max())):
                ok = j < kk
                tgt = order[rows[ok], (r0[ok] + j) % cnt[rows[ok]]]
                np.add.at(L, (rows[ok], tgt), share[ok])
        L[dead] = 0.0
        new = (~dead) & (L > cap)
    return dead


def cascade_neighbor(u, failed0, cap=CAP):
    """隣の1台が全部：cascade_local(k=1)"""
    return cascade_local(u, failed0, k=1, cap=cap)


def cascade_fill(u, failed0, cap=CAP):
    """空いている台へ：止まった台の仕事を、余力（cap−使用の割合）の大きい台から順に cap ちょうどまで詰めて受け持たせる。
    仕事の合計が動いている台の cap の合計以下なら誰も止まらない。超えるときは入りきらない分を動いている台で
    等しく分けるので、動いている台は全部止まる（全部か、最初の台だけか、になる）"""
    u = np.asarray(u, float); dead = failed0.copy()
    tot = u.sum(1)
    k = (~dead).sum(1)
    over = tot > k * cap
    dead[over] = True
    return dead


def n_stopped(dead, failed0):
    """最初に止まった台を除く、連鎖で止まった台数"""
    return (dead & ~failed0).sum(1)


def field_check(F=None):
    """共通の場の確かめの値（台10・ばらつき±5ポイント・20,000回。使用の割合の平均は既定85%と、88%・90%などを並べる）"""
    F = make_field() if F is None else F
    f0 = first_mask(F)
    first = np.argmax(f0, 1)
    u = loads(F)
    def mean_all(rule, m, **kw):
        x = n_stopped(rule(loads(F, m=m), f0, **kw), f0)
        return round_half_up(x.mean(), 4), round_half_up((x == N_DEF - 1).mean() * 100, 4)
    got = {
        "run1_v_first3": [round_half_up(x, 6) for x in F["v"][0, :3]],
        "r_first3": [round_half_up(x, 6) for x in F["r"][:3]],
        "run1_u_first5": [round_half_up(x, 6) for x in u[0, :5]],
        "first_first10": [int(x) for x in first[:10]],
        "first_count": [int(x) for x in np.bincount(first, minlength=N_DEF)],
        "u_mean": round_half_up(u.mean(), 6), "sum_mean": round_half_up(u.sum(1).mean(), 6),
        "equal85": mean_all(cascade_equal, 0.85), "equal86": mean_all(cascade_equal, 0.86),
        "equal88": mean_all(cascade_equal, 0.88), "equal90": mean_all(cascade_equal, 0.90),
        "neighbor85": mean_all(cascade_neighbor, 0.85), "neighbor50": mean_all(cascade_neighbor, 0.50),
        "fill88": mean_all(cascade_fill, 0.88), "fill90": mean_all(cascade_fill, 0.90),
        "local3_73": mean_all(cascade_local, 0.73, k=3),
    }
    got = {k: (list(v) if isinstance(v, tuple) else v) for k, v in got.items()}
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
