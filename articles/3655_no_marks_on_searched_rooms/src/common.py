"""共通：フォント・保存先・なくし物の探し方の共通の場（場の種3645）"""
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


# ---------------- 共通の場（場の種3645） ----------------
# 横5・縦4に並ぶ架空の20部屋のどこかに、なくした物が1つある。1部屋を2分見ると、そこにあれば70%で見つかる。
# となりの部屋まで8m、1分に60m歩く。見つかるまでの時間（部屋を見る時間＋歩く時間）を、秒の整数で数える。
FIELD_SEED = 3645
RUNS = 20000                  # 探す回数（1回ごとに、ありそうな割合と物のある部屋を引き直す）
COLS, ROWS = 5, 4             # 部屋の並び（横・縦）
SD = 1.0                      # ありそうな割合の偏り：exp(SD×z) に比例させる
LOOK_S = 120                  # 1部屋を見る時間（秒）
FIND = 0.7                    # 物のある部屋を1回見て見つかる割合
STEP_S = 8                    # となりの部屋まで歩く時間（秒）。8m を1分60m で歩く
TRIES = 100                   # 物のある部屋を見るたびに使う乱数の数（見つかるまでにこの数を超える回は出ない）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_share_room_1_to_5": [0.0157, 0.003, 0.0351, 0.0271, 0.018],
    "run1_likely_order_1_to_5": [18, 19, 10, 12, 6],
    "run1_to_5_room": [4, 19, 17, 7, 6],
    "run1_to_5_found_try": [1, 2, 2, 2, 1],
    "mean_top_share": 0.2168,
    "mean_top5_share": 0.5987,
    "found_first_try": 13997,
    "run1_to_5_seconds_likely": [1280, 3320, 5672, 4184, 448],
    "all_seconds_likely": 41470616,
    "mean_minutes_likely": 34.5588,
    "run1_to_5_seconds_edge": [504, 5000, 4744, 3464, 760],
    "all_seconds_edge": 49006112,
    "mean_minutes_edge": 40.8384,
    "run1_to_5_seconds_lower": [1840, 1680, 7488, 3776, 448],
    "all_seconds_lower": 37307536,
    "mean_minutes_lower": 31.0896,
    "run1_to_5_seconds_lower_by_time": [1808, 1528, 7080, 3328, 416],
    "all_seconds_lower_by_time": 35989008,
    "mean_minutes_lower_by_time": 29.9908,
    "formula_minutes_likely": 34.2819,
    "formula_minutes_edge": 40.6552,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """値の列 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """1回ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の回を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 部屋の並びと歩く時間 ----
def grid(cols=COLS, rows=ROWS):
    """部屋の番号ごとの場所（横・縦）。番号は入口の角から端を折り返しながら1段ずつ付ける（続いた番号の部屋はいつもとなり）"""
    return np.array([(c if r % 2 == 0 else cols - 1 - c, r) for r in range(rows) for c in range(cols)])


def walk_seconds(cols=COLS, rows=ROWS, step=STEP_S):
    """部屋から部屋へ歩く時間（秒）［部屋×部屋］。横と縦に、となりへ移る数×step"""
    g = grid(cols, rows); return np.abs(g[:, None] - g[None]).sum(2) * step


# ---- 場を作る ----
def draw_field(seed=FIELD_SEED, runs=RUNS, rooms=COLS * ROWS, sd=SD):
    """返り値：p［回×部屋］（ありそうな割合）、room［回］（物のある部屋。0から）、v［回×何回目］（0〜1の値。見つかる割合より小さければ見つかる）"""
    w = np.exp(sd * np.random.default_rng([seed, 0]).standard_normal((runs, rooms))); p = w / w.sum(1, keepdims=True)
    room = pick_room(p, np.random.default_rng([seed, 1]).random(runs))
    return p, room, np.random.default_rng([seed, 2]).random((runs, TRIES))


def pick_room(p, u):
    """0〜1の値 u から、割合 p のとおりに部屋を選ぶ"""
    return np.minimum((np.cumsum(p, 1) <= u[:, None]).sum(1), p.shape[1] - 1)


def found_try(v, find=FIND):
    """物のある部屋を見た何回目で見つかるか（1から数える）"""
    hit = v < find
    if not hit.any(1).all():
        raise RuntimeError("乱数が足りない")
    return hit.argmax(1) + 1


# ---- 探す ----
def likely_order(p):
    """ありそうな順（割合の大きい順。同じなら番号の小さい部屋が先）［回×順番］"""
    return np.argsort(-p, 1, kind="stable")


def edge_order(runs=RUNS, rooms=COLS * ROWS):
    """端から順（番号の順）［回×順番］"""
    return np.broadcast_to(np.arange(rooms), (runs, rooms))


def cycle_time(order, room, k, walk, look=LOOK_S):
    """決めた順で回り、終わりまで見たら同じ順をくり返す。入口は番号0の部屋の前。
    物のある部屋を k 回目に見終わったときまでの時間（秒）"""
    n = order.shape[1]; first = walk[0, order[:, 0]]; leg = walk[order[:, :-1], order[:, 1:]]
    at = first[:, None] + np.concatenate([np.zeros((len(order), 1), np.int64), np.cumsum(leg, 1)], 1) + look * np.arange(1, n + 1)
    lap = leg.sum(1) + walk[order[:, -1], order[:, 0]] + look * n
    pos = (order == room[:, None]).argmax(1)
    return at[np.arange(len(order)), pos] + (k - 1) * lap


def cycle_mean(order, p, walk, look=LOOK_S, find=FIND):
    """cycle_time の平均を、割合 p と見つかる割合から計算した値（秒）［回］"""
    k = np.ones(len(p), np.int64); n = p.shape[1]; one = np.zeros(len(p)); lap = None
    for i in range(n):
        r = np.full(len(p), i); a = cycle_time(order, r, k, walk, look); one += p[:, i] * a
        if lap is None:
            lap = cycle_time(order, r, k + 1, walk, look) - a
    return one + (1 - find) / find * lap


def lower_time(belief, room, k, walk, look=LOOK_S, find=FIND, by_time=False):
    """見て外れた部屋の見込みに（1−見つかる割合）を掛けて下げ、いつも今いちばん見込みの大きい部屋を次に見る（同じなら番号の小さい部屋）。
    by_time=True なら、見込み÷（歩く時間＋見る時間）のいちばん大きい部屋を次に見る。見つかるまでの時間（秒）"""
    b = np.array(belief, float); n = len(b); here = np.zeros(n, np.int64); t = np.zeros(n, np.int64); seen = np.zeros(n, np.int64)
    out = np.zeros(n, np.int64); live = np.arange(n)
    while len(live):
        nxt = (b[live] / (walk[here[live]] + look) if by_time else b[live]).argmax(1)
        t[live] += walk[here[live], nxt] + look; here[live] = nxt; b[live, nxt] *= 1 - find
        seen[live] += nxt == room[live]; done = seen[live] >= k[live]
        out[live[done]] = t[live[done]]; live = live[~done]
    return out


def field_check():
    """共通の場の確かめの値（丸める前）"""
    p, room, v = draw_field(); k = found_try(v); walk = walk_seconds(); likely = likely_order(p); s = np.sort(p, 1)[:, ::-1]
    times = {"likely": cycle_time(likely, room, k, walk), "edge": cycle_time(edge_order(), room, k, walk),
             "lower": lower_time(p, room, k, walk), "lower_by_time": lower_time(p, room, k, walk, by_time=True)}
    out = {"run1_share_room_1_to_5": [float(x) for x in p[0, :5]], "run1_likely_order_1_to_5": (likely[0, :5] + 1).tolist(),
           "run1_to_5_room": (room[:5] + 1).tolist(), "run1_to_5_found_try": k[:5].tolist(),
           "mean_top_share": float(s[:, 0].mean()), "mean_top5_share": float(s[:, :5].sum(1).mean()), "found_first_try": int((k == 1).sum())}
    for a, t in times.items():
        out[f"run1_to_5_seconds_{a}"] = t[:5].tolist(); out[f"all_seconds_{a}"] = int(t.sum()); out[f"mean_minutes_{a}"] = float(t.mean() / 60)
    out["formula_minutes_likely"] = float(cycle_mean(likely, p, walk).mean() / 60)
    out["formula_minutes_edge"] = float(cycle_mean(edge_order(), p, walk).mean() / 60)
    return out


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
