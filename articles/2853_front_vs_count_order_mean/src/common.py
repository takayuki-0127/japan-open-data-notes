"""共通：フォント・保存先・企画172の共通の場（場の種2853）"""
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


# ---------------- 企画172 共通の場（場の種2853） ----------------
# 架空の一覧（棚）に物が1列に並ぶ。使うときは前から順に見て、見つけた所の番目を「探す回数」とする。
# 物の番号は使われ方の多い順（0＝いちばん使われる）。始めの並びはでたらめ。
FIELD_SEED = 2853
RUNS = 100                     # 回の数（同じ場を乱数だけ変えてくり返す）
USES = 100_000                 # 1回の使う回数
N_ITEMS = 100
SHARE = 0.6                    # よく使う1割が使う回数に占める割合
SETTLED = 50_000               # 落ち着いた後＝50,001〜100,000回目

FIELD_EXPECTED = {             # field_check() の値（企画の詳しい決まりの「共通の場の確かめの値」）
    "exponent": 1.0567, "share_1st": 0.2156, "share_10th": 0.0189, "first5_uses_run1": [86, 60, 26, 11, 2],
    "start_first5_run1": [60, 69, 82, 24, 73], "uses_number_sum": 175684515, "top10_share": 0.5999,
    "front_first5_run1": [53, 2, 32, 66, 52], "front_total": 241374875, "front_settled_mean": 24.1307,
    "swap_first5_run1": [53, 1, 31, 66, 50], "swap_total": 185175178, "swap_settled_mean": 17.9439,
    "count_first5_run1": [53, 2, 32, 66, 52], "count_total": 176758475, "count_settled_mean": 17.5953,
    "front_formula": 24.1399, "sorted_formula": 17.5682,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


# ---- 使われ方の偏り ----
def exponent(n=N_ITEMS, share=SHARE):
    """k番目の物の割合を k^(−a) に比例させたとき、上位1割の合計が share になる a（二分法）"""
    top = max(1, round(n * 0.1)); k = np.arange(1, n + 1.0)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        a = (lo + hi) / 2; w = k ** -a
        lo, hi = (a, hi) if w[:top].sum() / w.sum() < share else (lo, a)
    return (lo + hi) / 2


def shares(n=N_ITEMS, share=SHARE, a=None):
    """物ごとの使われる割合（多い順、合計1）。a を渡すとその傾きを使う"""
    w = np.arange(1, n + 1.0) ** -(exponent(n, share) if a is None else a)
    return w / w.sum()


def shares_two_level(n=N_ITEMS, share=SHARE):
    """確かめ用：上位1割の中は同じ割合、残りの中も同じ割合"""
    top = max(1, round(n * 0.1)); p = np.full(n, (1 - share) / (n - top)); p[:top] = share / top
    return p


# ---- 場 ----
def draw_uses(u, p):
    """一様乱数 u を、割合 p の物の番号にする"""
    c = np.cumsum(p); c[-1] = 1.0
    return np.searchsorted(c, u, side="right").astype(np.int16)


def start_pos(rng, runs, n):
    """始めの並び：1,000個ぶんの乱数を引き、最初の n 個を小さい順に並べる。pos[回, 物]＝前から何番目か（0始まり）"""
    r = rng.random((runs, 1000))[:, :n]
    return np.argsort(np.argsort(r, axis=1), axis=1).astype(np.int16)


def make_field(n=N_ITEMS, share=SHARE, p=None, seed=FIELD_SEED, runs=RUNS, uses=USES):
    """場：p＝割合、pos0＝始めの並び（回×物）、x＝使う物の番号（使う順×回）"""
    p = shares(n, share) if p is None else p
    pos0 = start_pos(np.random.default_rng([seed, 0]), runs, n)
    rng = np.random.default_rng([seed, 1]); x = np.empty((uses, runs), np.int16)
    for s in range(0, uses, 10_000):
        m = min(10_000, uses - s); x[s:s + m] = draw_uses(rng.random((m, runs)), p)
    return {"p": p, "pos0": pos0, "x": x}


# ---- 並べ方 ----
class Shelf:
    """回をまとめて進める棚。rule：front＝使った物をいちばん前へ、swap＝1つ前と入れかえる、count＝使った回数の順、stay＝動かさない
    count は回数0から数え、回数が増えて前の物を上回ったらその前へ出る（同じ回数なら動かない）"""

    def __init__(self, pos0, rule):
        self.pos = pos0.copy(); self.rule = rule
        self.R, self.n = pos0.shape; self.r = np.arange(self.R)
        if rule == "swap":
            self.order = np.argsort(pos0, axis=1).astype(np.int16)
        if rule == "count":
            self.cnt = np.zeros((self.R, self.n), np.int32)

    def use(self, x):
        """各回で物 x を1回使う。返り値：探す回数（1始まり）と、ずらした物の数（物を1つ前へ出すのに、追いこした物の数）"""
        r, pos = self.r, self.pos
        k = pos[r, x]
        if self.rule == "front":
            pos += pos < k[:, None]; pos[r, x] = 0
            return k + 1, k
        if self.rule == "swap":
            to = np.maximum(k - 1, 0); y = self.order[r, to]
            pos[r, y] = k; pos[r, x] = to; self.order[r, k] = y; self.order[r, to] = x
            return k + 1, k - to
        if self.rule == "count":
            c = self.cnt[r, x]; to = (self.cnt > c[:, None]).sum(axis=1).astype(np.int16)
            pos += (pos >= to[:, None]) & (pos < k[:, None]); pos[r, x] = to; self.cnt[r, x] = c + 1
            return k + 1, k - to
        return k + 1, np.zeros_like(k)


def run_rule(F, rule, moves=False):
    """場 F を最初から最後まで流す。返り値：探す回数（使う順×回）。moves=True なら ずらした数 も"""
    s = Shelf(F["pos0"], rule); x = F["x"]
    k = np.empty(x.shape, np.int16); m = np.empty(x.shape, np.int16) if moves else None
    for t in range(len(x)):
        a, b = s.use(x[t]); k[t] = a
        if moves:
            m[t] = b
    return (k, m) if moves else k


# ---- 式（毎回、割合 p で独立に使うとき） ----
def front_item_means(p):
    """前へ戻す並べ方が落ち着いた後、物ごとの番目の平均：1＋Σ_{j≠i} p_j÷(p_i＋p_j)"""
    p = np.asarray(p, float)
    return 0.5 + (p[None, :] / (p[None, :] + p[:, None])).sum(axis=1)


def front_mean(p):
    """前へ戻す並べ方の探す回数の平均（式）"""
    return float((p * front_item_means(p)).sum())


def sorted_mean(p):
    """使われる割合の多い順に並べきったときの探す回数の平均（式）"""
    return float((np.sort(p)[::-1] * np.arange(1, len(p) + 1)).sum())


def _grid(m=2101):
    """0〜無限の積分の刻み（対数、台形）。返り値：点と重み"""
    s = np.linspace(-26, 16, m); t = np.exp(s); w = t * (s[1] - s[0]); w[0] /= 2; w[-1] /= 2
    return t, w


def front_tail(p, k):
    """前へ戻す並べ方で、使う物が前から k 番より後ろにある割合（式を数の積分で計算）"""
    p = np.asarray(p, float); t, w = _grid(); out = 0.0
    e = np.exp(-np.outer(t, p))                       # 時間 t の間に使われない割合
    for i in range(len(p)):
        d = np.zeros((len(t), k)); d[:, 0] = 1.0      # 使われた別の物の数が 0〜k−1 の割合
        for j in range(len(p)):
            if j != i:
                q = e[:, j:j + 1]; d[:, 1:] = d[:, 1:] * q + d[:, :-1] * (1 - q); d[:, :1] *= q
        out += p[i] * float((w * p[i] * e[:, i] * d.sum(axis=1)).sum())
    return 1 - out


def front_all_top(p, m):
    """前へ戻す並べ方で、割合の多い m 個がそろって前から m 番以内にある割合（式を数の積分で計算）"""
    p = np.sort(p)[::-1]; t, w = _grid(); rest = p[m:].sum()
    return float((w * rest * np.exp(-rest * t) * np.prod(1 - np.exp(-np.outer(t, p[:m])), axis=1)).sum())


def field_check(raw=False):
    """共通の場の確かめの値"""
    F = make_field(); x = F["x"]; g = {"exponent": exponent(), "share_1st": F["p"][0], "share_10th": F["p"][9],
         "first5_uses_run1": (x[:5, 0] + 1).tolist(), "start_first5_run1": (np.argsort(F["pos0"][0])[:5] + 1).tolist(),
         "uses_number_sum": int((x.astype(np.int64) + 1).sum()), "top10_share": float((x < 10).mean())}
    for rule in ("front", "swap", "count"):
        k = run_rule(F, rule); g[rule + "_first5_run1"] = k[:5, 0].tolist()
        g[rule + "_total"] = int(k.sum(dtype=np.int64)); g[rule + "_settled_mean"] = float(k[SETTLED:].mean())
    g["front_formula"] = front_mean(F["p"]); g["sorted_formula"] = sorted_mean(F["p"])
    return g if raw else {a: round_half_up(b, 4) if isinstance(b, float) else b for a, b in g.items()}


if __name__ == "__main__":
    import json, time
    t0 = time.time(); c0 = time.process_time()
    raw = field_check(raw=True); print(json.dumps(raw, ensure_ascii=False))
    got = {a: round_half_up(b, 4) if isinstance(b, float) else b for a, b in raw.items()}
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1), "cpu", round(time.process_time() - c0, 1))
