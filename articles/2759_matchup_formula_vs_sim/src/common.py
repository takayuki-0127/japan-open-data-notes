"""共通：フォント・保存先・企画164の共通の場（場の種2757）"""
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

# ---------------- 企画164 共通の場（場の種2757） ----------------
# 架空の対戦のゲーム。遊ぶ人は型（A・B・C…）を1つ選んで対戦する。型どうしの相性表（行の型が列の型に勝つ割合）を作成者が置く。
# 遊ぶ人の一部が毎日、前の日の勝率の高い型ほど選びやすい決まりで型を選び直し、使われる割合が日ごとに動く。
FIELD_SEED = 2757
N_PLAYERS = 10_000              # 遊ぶ人 10,000人
DAYS = 200                      # 200日
GAMES = 10                      # 1人1日10戦（相手は使われる割合どおりに選ばれる）
M_DEF = 0.05                    # 1日に選び直す人の割合（既定5%）
H_DEF = 0.01                    # 選び方の鋭さ：前の日の勝率が1ポイント（0.01）高い型ほど2倍選ばれやすい
TYPES3 = ("A", "B", "C")
TYPES5 = ("A", "B", "C", "D", "E")

FIELD_EXPECTED = {              # field_check() の値（企画の詳しい決まり の「共通の場の確かめの値」）
    "day1_3_counts": [[3334, 3333, 3333], [3198, 3509, 3293], [3061, 3756, 3183]],
    "day1_3_winrate_pct": [[48.0444, 51.6322, 50.072], [48.3333, 51.8324, 49.3532], [48.6377, 51.672, 49.2931]],
    "day200_counts": [3703, 4109, 2188],
    "mean_101_200_pct": [36.0122, 42.9471, 21.0407],
    "mean_1_200_pct": [35.3563, 43.2663, 21.3775],
    "wave_width_101_200_pt": [4.34, 4.67, 3.33],
    "iter_day200_pct": [35.8664, 43.0718, 21.0618],
    "eq_iter_pct": [35.8697, 43.0741, 21.0562],
    "equilibrium3_pct": [40.0, 40.0, 20.0],
    "equilibrium5_pct": [0.0, 6.25, 0.0, 56.25, 37.5],
    "table5_pick": "A",
    "sim5_mean_101_200_pct": [1.3345, 6.6895, 0.3984, 46.1254, 45.4522],
    "random_table1_upper_pct": [44, 38, 46, 31, 41, 59, 49, 65, 68, 54],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def table3(ab=0.60, bc=0.60, ca=0.60):
    """3つの型の相性表（三すくみ）。A が B に勝つ割合 ab、B が C に bc、C が A に ca。逆向きは 1−それ、同じ型どうしは0.5"""
    W = np.full((3, 3), 0.5)
    W[0, 1], W[1, 2], W[2, 0] = ab, bc, ca
    W[1, 0], W[2, 1], W[0, 2] = 1 - ab, 1 - bc, 1 - ca
    return W


TABLE3_BASE = table3()              # 調整の前：3つとも60%
TABLE3_ADJ = table3(ab=0.55)        # 調整の後（共通の場の既定）：A が B に勝つ割合だけ 55%


def table_from_upper(up, K):
    """上三角（i<j の順に、行 i が列 j に勝つ割合）から K×K の表を作る"""
    W = np.full((K, K), 0.5); k = 0
    for i in range(K):
        for j in range(i + 1, K):
            W[i, j] = up[k]; W[j, i] = 1 - up[k]; k += 1
    return np.round(W, 10)


# 5つの型の表（強さの違う相性）。random_tables(2757) の50枚目（どの型にも勝ち越す型がない・式の割合で2つの型が0）を置いた
TABLE5 = table_from_upper([0.53, 0.68, 0.32, 0.56,   # A が B・C・D・E に勝つ割合
                           0.52, 0.62, 0.32,         # B が C・D・E に
                           0.51, 0.30,               # C が D・E に
                           0.52], 5)                 # D が E に


def random_tables(seed, n, K=5):
    """でたらめな相性表を n 枚。i<j の組ごとに次の2つをこの順に引く：勝つ側の割合 整数51〜70（%）、勝つ側 整数0〜1（1なら行 i が勝つ）"""
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        up = []
        for i in range(K):
            for j in range(i + 1, K):
                r = int(rng.integers(51, 71)) / 100; s = int(rng.integers(0, 2))
                up.append(r if s else round(1 - r, 2))
        out.append(table_from_upper(up, K))
    return out


def equilibrium(W, tol=1e-9):
    """式で出す落ち着く割合：どの使われる型の勝率も50%、使われない型は50%以下になる割合（組み合わせを全部試して解く）"""
    K = len(W); M = W - 0.5
    for s in range(1, K + 1):
        for S in __import__("itertools").combinations(range(K), s):
            S = list(S)
            A = np.vstack([M[np.ix_(S, S)], np.ones(s)]); b = np.r_[np.zeros(s), 1.0]
            x, _, rk, _ = np.linalg.lstsq(A, b, rcond=None)
            if rk < s or np.abs(A @ x - b).max() > 1e-9 or x.min() < -tol:
                continue
            full = np.zeros(K); full[S] = np.clip(x, 0, None); full /= full.sum()
            if (M @ full).max() <= 1e-9:
                return full
    raise ValueError("no equilibrium")


def table_pick(W):
    """相性表を見て選ぶ型：勝ち越す（50%を超える）相手の数がいちばん多い型。同じなら勝つ割合の平均の高い型、それも同じなら前の型"""
    wins = (W > 0.5 + 1e-12).sum(1); mean = W.mean(1)
    return int(np.lexsort((np.arange(len(W)), -mean, -wins))[0])


def opp_dist(x, mirror=0.0):
    """対戦の相手の割合（行＝自分の型）。mirror＞0 なら同じ型どうしが (1+mirror) 倍当たりやすい：q_ij ∝ x_j×(1+mirror×[i=j])"""
    K = x.shape[-1]
    q = x[..., None, :] * (1 + mirror * np.eye(K))
    return q / q.sum(-1, keepdims=True)


def choice_prob(w, H=H_DEF):
    """選び直す人が型 i を選ぶ割合：2^((w_i−最大)/H) に比例（H＝0.01 なら勝率が1ポイント高いごとに2倍）"""
    z = np.exp((w - w.max(-1, keepdims=True)) / H * np.log(2))
    return z / z.sum(-1, keepdims=True)


def simulate(W, days=DAYS, m=M_DEF, H=H_DEF, start=None, fixed=None, mirror=0.0, seed=FIELD_SEED, reps=1,
             games=GAMES, W_after=None, change_day=None, det=False):
    """使われる割合の動き。返り値 dict：X（reps×days×K、d 日目の対戦に使われた割合。X[:, 0] が1日目）、
    w（reps×days×K、d 日目の型ごとの勝率）、n（reps×days×K、人数）。
    start：1日目の選び直す人の人数（型ごと、既定は残りの人を等分し、割り切れない分は前の型から1人ずつ）。
    fixed：選び直さない人の人数（型ごと、既定0）。W_after・change_day：change_day 日目から表を W_after にする。
    det=True なら乱数を使わない「割合のくり返し」（勝率は表と割合から出した値、選び直す人数・選ぶ人数も割合のまま）。
    1日の順番（乱数を引く順番。reps の行をまとめて、1日ずつ次の4つを引く）：
      ① 相手：型 i の人の対戦 人数×10戦 を、相手の割合 q_i で多項に分ける（rng.multinomial、行 i の順）
      ② 勝ち：①の数ごとに相性表の割合で勝ちの数（rng.binomial、行 i・列 j の順）→ その日の型ごとの勝率
         （使う人が0の型は、表と相手の割合から出した値を勝率とする）
      ③ 選び直す人：選び直す人の各型の人数から割合 m で（rng.binomial、型の順）
      ④ 選ぶ型：③の合計を、その日の勝率から出した choice_prob で多項に分ける（rng.multinomial）→ 次の日の人数"""
    W0 = np.asarray(W, float); K = len(W0)
    fx = np.zeros(K, np.int64) if fixed is None else np.asarray(fixed, np.int64)
    if start is None:
        rest = N_PLAYERS - int(fx.sum()); base = np.full(K, rest // K); base[:rest % K] += 1
        start = base
    mov = np.tile(np.asarray(start, float if det else np.int64), (reps, 1))
    rng = None if det else np.random.default_rng(seed)
    Xs, ws, ns = [], [], []
    for d in range(1, days + 1):
        Wd = W_after if (W_after is not None and change_day is not None and d >= change_day) else W0
        n = mov + fx
        N = n.sum(1, keepdims=True); x = n / N
        q = opp_dist(x, mirror)
        exp_w = (q * Wd[None]).sum(-1)
        if det:
            w = exp_w
        else:
            opp = rng.multinomial(n * games, q)
            wins = rng.binomial(opp, np.broadcast_to(Wd, opp.shape))
            tot = opp.sum(-1)
            w = np.where(tot > 0, wins.sum(-1) / np.maximum(tot, 1), exp_w)
        Xs.append(x); ws.append(w); ns.append(n)
        p = choice_prob(w, H)
        if det:
            L = mov * m
            mov = mov - L + L.sum(1, keepdims=True) * p
        else:
            L = rng.binomial(mov, m)
            mov = mov - L + rng.multinomial(L.sum(1), p)
    return {"X": np.stack(Xs, 1), "w": np.stack(ws, 1), "n": np.stack(ns, 1)}


def iterate(W, days=DAYS, **kw):
    """割合のくり返し（乱数なし）。simulate(..., det=True) と同じ"""
    kw["det"] = True
    return simulate(W, days=days, **kw)


def eq_iter(W, days=5000, **kw):
    """割合のくり返しを長く回して落ち着いた割合（選び方の鋭さのぶん、式の割合からずれる）"""
    return iterate(W, days=days, **kw)["X"][0, -1]


def wave_width(X, d0=101, d1=DAYS):
    """波の幅：d0〜d1日目の型ごとの割合の（最大−最小）。…×K を返す（X は reps×days×K）"""
    s = X[:, d0 - 1:d1]
    return s.max(1) - s.min(1)


def settle_day(x_days, target, band=0.01):
    """落ち着いた日：どの型の割合も target±band に入り、その後の最後の日まで出ない最初の日（1始まり）。最後の日も外なら nan"""
    out = np.abs(np.asarray(x_days) - np.asarray(target)).max(-1) > band
    idx = np.nonzero(out)[0]
    if len(idx) == 0:
        return 1
    return float(idx[-1] + 2) if idx[-1] + 1 < len(out) else np.nan


def field_check():
    """共通の場の確かめの値（3つの型・A が B に55%・選び直す5%・場の種2757）"""
    S = simulate(TABLE3_ADJ)
    X, w, n = S["X"][0], S["w"][0], S["n"][0]
    It = iterate(TABLE3_ADJ)["X"][0]
    e3 = equilibrium(TABLE3_ADJ); e5 = equilibrium(TABLE5)
    S5 = simulate(TABLE5)
    rt = random_tables(FIELD_SEED, 1)[0]
    R4 = lambda v: [round_half_up(a, 4) for a in np.ravel(v)]
    return {
        "day1_3_counts": [[int(a) for a in n[d]] for d in range(3)],
        "day1_3_winrate_pct": [R4(w[d] * 100) for d in range(3)],
        "day200_counts": [int(a) for a in n[-1]],
        "mean_101_200_pct": R4(X[100:].mean(0) * 100),
        "mean_1_200_pct": R4(X.mean(0) * 100),
        "wave_width_101_200_pt": R4(wave_width(S["X"])[0] * 100),
        "iter_day200_pct": R4(It[-1] * 100),
        "eq_iter_pct": R4(eq_iter(TABLE3_ADJ) * 100),
        "equilibrium3_pct": R4(e3 * 100),
        "equilibrium5_pct": R4(e5 * 100),
        "table5_pick": TYPES5[table_pick(TABLE5)],
        "sim5_mean_101_200_pct": R4(S5["X"][0, 100:].mean(0) * 100),
        "random_table1_upper_pct": [int(round(rt[i, j] * 100)) for i in range(5) for j in range(i + 1, 5)],
    }


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
