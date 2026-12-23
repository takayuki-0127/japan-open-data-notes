"""共通：フォント・保存先・案内板の置き場所の共通の場（場の種3237）"""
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
PURPLE = "#7b5ea7"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3237） ----------------
# 架空の会場。縦横8×8の角があり、隣どうしの角が通路でつながる。1歩＝隣の角へ1つ進むこと。
# 角の番号＝8×縦＋横（横も縦も0〜7）。入口は(0,0)＝0番、目的の所は(7,7)＝63番で、最短は14歩。
# 角に着くたびに、道が分かる人は目的の所へ近づく向きへ進み（2つあれば半々）、
# 道が分からない人はそこから出る通路のどれかへ同じ割合で進む（近づく向きに当たることもある）。
FIELD_SEED = 3237
SIDE = 8                                 # 1辺の角の数
KNOW = 0.60                              # 板のない角で道が分かる割合
BOARD = 0.95                             # 板のある角で道が分かる割合
BOARDS = 16                              # 主な板の枚数
COUNTS = (8, 16, 32)
PLACES = 10000                           # でたらめな置き方の通り数
PEOPLE = 2000                            # 歩いた記録の人数
START, GOAL = 0, 63                      # 入口と目的の所
STARTS = (0, 7, 56)                      # 3つの入口：(0,0)・(7,0)・(0,7)
GOALS4 = (63, 31, 59, 36)                # 4か所の目的の所：(7,7)・(7,3)・(3,7)・(4,4)
SLOW = 0.10                              # 遅い1割

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "place1_first8": [52, 5, 50, 37, 7, 36, 61, 12],
    "record_first8_steps": [16, 30, 20, 32, 24, 22, 16, 20],
    "record_total_steps": [45848, 27216, 27012],
    "record_mean": 22.924,
    "busy_first16": [0, 1, 9, 8, 55, 62, 61, 47, 10, 17, 18, 54, 39, 60, 26, 19],
    "busy_first16_passes": [2384, 1505, 1498, 1418, 1386, 1385, 1297, 1283, 1183, 1165, 1125, 1084, 1014, 997, 915, 906],
    "steps0": 22.9296,
    "steps0_from7": 13.4411,
    "slow0": 36.3666,
    "random8": 21.516,
    "busy8": 20.6181,
    "random16": 20.2424,
    "busy16": 18.7813,
    "random32": 18.038,
    "busy32": 16.4782,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_boot(a, b, reps=1000):
    """対になった値 a・b の平均どうしの比と、組を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1); n = len(a); r = np.empty(reps)
    for k in range(reps):
        i = g.integers(0, n, n); r[k] = a[i].mean() / b[i].mean()
    return float(a.mean() / b.mean()), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 角の網 ----
def make_net(goal=GOAL, side=SIDE):
    """角ごとの4つの向き（右・左・上・下）の行き先 to、出られる向き any、近づく向き near、遠ざかる向き away の割合［角×4］"""
    x, y = np.arange(side * side) % side, np.arange(side * side) // side; gx, gy = goal % side, goal // side
    nx, ny = x[:, None] + [1, -1, 0, 0], y[:, None] + [0, 0, 1, -1]
    ok = (nx >= 0) & (nx < side) & (ny >= 0) & (ny < side); far = abs(x - gx) + abs(y - gy)
    d = abs(nx - gx) + abs(ny - gy) - far[:, None]
    part = lambda m: m / np.maximum(m.sum(1, keepdims=True), 1)
    to = np.where(ok, ny * side + nx, 0)
    return {"to": to, "any": part(ok), "near": part(ok & (d < 0)), "away": part(ok & (d > 0)), "far": far, "goal": goal}


def turn(net, know, wrong=None):
    """角ごとに道が分かる割合 know［置き方×角］から、4つの向きへ進む割合［置き方×角×4］。
    wrong は逆の向きを指す板の角（True の角では、道が分かる分が全部、遠ざかる向きへ進む）"""
    know = np.atleast_2d(np.asarray(know, float))[..., None]
    aim = net["near"] if wrong is None else np.where(np.atleast_2d(wrong)[..., None], net["away"], net["near"])
    return know * aim + (1 - know) * net["any"]


def know_with(corners, board=BOARD, base=KNOW, size=SIDE * SIDE):
    """板を置いた角 corners［置き方×枚数］から、角ごとに道が分かる割合［置き方×角］"""
    corners = np.atleast_2d(np.asarray(corners, int)); k = np.full((len(corners), size), float(base))
    if corners.shape[1]:
        np.put_along_axis(k, corners, board, 1)
    return k


# ---- 式で解く（人を歩かせない） ----
def _solve(net, P, start=None, chunk=200):
    """連立の式を、番号の小さい角から順に消して解く。start がなければ歩数の平均、あれば通る回数の平均［置き方×角］。
    つながるのは番号の差が1辺以下の角だけなので、近い番号の所だけを消せばよい"""
    n, c, _ = P.shape; w = int(round(c ** .5)); out = np.empty((n, c)); r = np.arange(c); goal = net["goal"]
    for a in range(0, n, chunk):
        p = P[a:a + chunk]; A = np.zeros((c, c, len(p))); b = np.zeros((c, len(p)))
        for j in range(4):
            on = net["any"][:, j] > 0; i, t = r[on], net["to"][on, j]
            A[(i, t) if start is None else (t, i)] = -p[:, on, j].T
        A[goal, :] = 0; A[:, goal] = 0; A[r, r] = 1.0
        if start is None:
            b[:] = 1; b[goal] = 0
        else:
            b[start] = 1
        for k in range(c - 1):
            e = min(c, k + w + 1); f = A[k + 1:e, k] / A[k, k]
            A[k + 1:e, k + 1:e] -= f[:, None] * A[k, k + 1:e]; b[k + 1:e] -= f * b[k]
        for k in range(c - 1, -1, -1):
            e = min(c, k + w + 1); b[k] = (b[k] - (A[k, k + 1:e] * b[k + 1:e]).sum(0)) / A[k, k]
        out[a:a + chunk] = b.T
    return out


def mean_steps(net, P):
    """どの角から出ても、目的の所へ着くまでの歩数の平均［置き方×角］。連立の式で解く"""
    return _solve(net, P)


def mean_passes(net, P, start=START):
    """入口 start から出た1人が角ごとに通る回数の平均［置き方×角］。連立の式で解く（目的の所は0）"""
    return _solve(net, P, start)


def still_walking(net, P, start=START, tiny=1e-10, chunk=250):
    """t 歩（t＝0・1・2…）を歩いてもまだ着いていない割合［置き方×歩数］。角ごとの割合を1歩ずつ送る"""
    n, c, _ = P.shape; w = int(round(c ** .5)); parts = []
    for a in range(0, n, chunk):
        p = P[a:a + chunk].reshape(-1, w, w, 4); at = np.zeros((len(p), c)); at[:, start] = 1; out = []
        while True:
            at[:, net["goal"]] = 0; s = at.sum(1); out.append(s)
            if s.max() < tiny:
                break
            f = at.reshape(-1, w, w)[..., None] * p; to = np.zeros(f.shape[:3])
            to[:, :, 1:] += f[:, :, :-1, 0]; to[:, :, :-1] += f[:, :, 1:, 1]
            to[:, 1:] += f[:, :-1, :, 2]; to[:, :-1] += f[:, 1:, :, 3]; at = to.reshape(-1, c)
        parts.append(np.array(out).T)
    top = max(q.shape[1] for q in parts); return np.concatenate([np.pad(q, ((0, 0), (0, top - q.shape[1]))) for q in parts])


def slow_mean(left, share=SLOW):
    """歩数の多い方から share の人の、歩数の平均［置き方］"""
    return np.minimum(left, share).sum(1) / share


# ---- 人を歩かせる ----
def walk(net, P, people, rng, start=START, groups=1):
    """P［1×角×4］か［人×角×4］の会場を people 人が歩く。1歩ごとに全員分の0〜1の乱数を引く（着いた人の分は使わない）。
    返す値：歩数［人］、角ごとに通った回数［組×角］（前から同じ人数ずつ groups 組に分ける。入口も1回と数え、目的の所は数えない）"""
    c = P.shape[1]; cum = np.cumsum(P, 2); cum[:, :, 3] = 1.0; one = len(P) == 1
    at = np.full(people, start); steps = np.zeros(people, int); who = np.arange(people); grp = who * groups // people
    seen = np.zeros(groups * c, int)
    while len(who):
        u = rng.random(people)[who]; p = at[who]; seen += np.bincount(grp[who] * c + p, minlength=groups * c)
        j = (u[:, None] >= cum[0 if one else who, p]).sum(1); at[who] = net["to"][p, j]; steps[who] += 1
        who = who[at[who] != net["goal"]]
    return steps, seen.reshape(groups, c)


# ---- 場を作る ----
def busy_order(seen, goal=GOAL):
    """通った回数の多い角の順［組×（角−1）］。同じ回数なら番号の小さい角が先。目的の所は除く"""
    s = np.atleast_2d(np.asarray(seen, float)).copy(); s[:, goal] = -1
    return np.argsort(-s, axis=1, kind="stable")[:, :-1]


def make_field(seed=FIELD_SEED, places=PLACES, people=PEOPLE):
    """order：でたらめな置き方ごとの角の順［置き方×63］（m 枚なら前から m 個）。
    steps・seen：板のない会場を入口ごとに people 人が歩いた記録（歩数［入口×人］、通った回数［入口×角］）"""
    order = np.random.default_rng([seed, 0]).random((places, SIDE * SIDE - 1)).argsort(1)
    net = make_net(); P = turn(net, know_with(np.empty((1, 0), int)))
    rec = [walk(net, P, people, np.random.default_rng([seed, 1 + k]), s) for k, s in enumerate(STARTS)]
    return {"net": net, "order": order, "steps": np.array([r[0] for r in rec]), "seen": np.array([r[1][0] for r in rec])}


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); net = F["net"]; top = busy_order(F["seen"][0])[0]
    E0 = mean_steps(net, turn(net, know_with(np.empty((1, 0), int))))[0]
    left = still_walking(net, turn(net, know_with(np.empty((1, 0), int))))
    g = {"place1_first8": F["order"][0, :8].tolist(), "record_first8_steps": F["steps"][0, :8].tolist(),
         "record_total_steps": F["steps"].sum(1).tolist(), "record_mean": float(F["steps"][0].mean()),
         "busy_first16": top[:16].tolist(), "busy_first16_passes": F["seen"][0][top[:16]].tolist(),
         "steps0": float(E0[START]), "steps0_from7": float(E0[7]), "slow0": float(slow_mean(left)[0])}
    for m in COUNTS:
        E = mean_steps(net, turn(net, know_with(F["order"][:, :m])))[:, START]
        g["random%d" % m] = float(E.mean())
        g["busy%d" % m] = float(mean_steps(net, turn(net, know_with(top[:m])))[0, START])
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
