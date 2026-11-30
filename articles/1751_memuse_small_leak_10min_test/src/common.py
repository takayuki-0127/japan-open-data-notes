"""共通：フォント・保存先・企画80の共通の場（場の種1749）"""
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


# ---------------- 企画80 共通の場 ----------------
FIELD_SEED = 1749
HOURS = 200
T_MS = 3_600_000          # 1回＝1時間（0〜3,599,999ms）
COUNT_FROM = 60_000       # 最初の60秒は数えない
BASE_MB = 300             # アプリ自体の量
CLEAN_MS = 1_000          # 片付けの間隔

FIELD_EXPECTED = {
    "hour1_n": 71723, "first_t_ms": 75, "first_size_mb": 69, "first_dur_ms": 1054,
    "total_n": 14395948, "size_mean_mb": 28.054536, "size_max_mb": 1326, "size_q99_mb": 129,
    "dur_mean_ms": 500.671, "usage_mean_mb": 860.941, "hourly_max_mean_mb": 2144.005,
    "hourly_max_min_mb": 1859, "hourly_max_max_mb": 2624,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def iter_field(seed=FIELD_SEED, hours=HOURS):
    """場：1時間ずつ (t 来た時刻ms, s 量MB, d 処理の時間ms) を来た順で返す（場の種1749、この順で引く）"""
    rng = np.random.default_rng(seed)
    for _ in range(hours):
        c = rng.poisson(20, 3600)
        n = int(c.sum())
        off = rng.integers(0, 1000, n)
        z = rng.standard_normal(n)
        e = rng.exponential(0.5, n)
        t = 1000 * np.repeat(np.arange(3600, dtype=np.int64), c) + off
        o = np.argsort(t, kind="stable")
        t = t[o]
        s = np.ceil(np.exp(np.log(20) + 0.8 * z[o])).astype(np.int64)
        d = np.maximum(1, np.ceil(1000 * e[o])).astype(np.int64)
        yield t, s, d


def release_time(t, d, every=CLEAN_MS):
    """返る時刻＝終わった時刻を片付けの間隔の倍数に切り上げた時刻"""
    end = t + d
    return -(-end // every) * every


def usage_ms(t, s, R, base=BASE_MB):
    """各ミリ秒（0〜3,599,999）の使用量（その時刻の出来事を全部済ませたあとの値。整数）。
    始まりで量を足し、返る時刻で量を引いた差分を積み上げる"""
    idx = np.concatenate([t, np.minimum(R, T_MS)])
    w = np.concatenate([s, -s]).astype(np.float64)
    diff = np.bincount(idx, weights=w, minlength=T_MS + 1)[:T_MS]
    return base + np.cumsum(diff).astype(np.int64)


def usage_steps(t, s, R, base=BASE_MB):
    """使用量の階段：値 v[i] が時刻 tu[i] から次の tu[i+1] の直前まで続く（同じ時刻の出来事は全部済ませたあとの値）"""
    tm = np.concatenate([t, R]); w = np.concatenate([s, -s])
    m = tm < T_MS
    tm, w = tm[m], w[m]
    o = np.argsort(tm, kind="stable")
    tm = tm[o]; cw = base + np.cumsum(w[o])
    last = np.r_[tm[1:] != tm[:-1], True]
    return tm[last], cw[last]


def step_window(tu, v, a=COUNT_FROM, b=T_MS, base=BASE_MB):
    """[a, b) の中の階段：(区切りの始まり, 値, 長さms)"""
    i = np.searchsorted(tu, a, side="right") - 1
    v0 = v[i] if i >= 0 else base
    inside = (tu > a) & (tu < b)
    st = np.r_[a, tu[inside]]; val = np.r_[v0, v[inside]]
    ln = np.diff(np.r_[st, b])
    return st, val, ln


def step_stats(tu, v, a=COUNT_FROM, b=T_MS):
    """[a, b) の各ミリ秒の使用量の最大と平均（各ミリ秒を同じ重み）"""
    st, val, ln = step_window(tu, v, a, b)
    return float(val.max()), float((val * ln).sum() / (b - a))


def value_at(tu, v, times, base=BASE_MB):
    """時刻 times（ms）の使用量（その時刻の出来事を済ませたあとの値）"""
    i = np.searchsorted(tu, times, side="right") - 1
    return np.where(i >= 0, v[np.maximum(i, 0)], base)


class FieldCheck:
    """共通の場の確かめの値を、1時間ずつ足しながらこの作りで出す"""
    def __init__(self):
        self.n = 0; self.ssum = 0; self.dsum = 0; self.shist = np.zeros(1, np.int64)
        self.means = []; self.maxs = []; self.first = None

    def add(self, t, s, d, mx, mn):
        if self.first is None:
            self.first = (int(len(t)), int(t[0]), int(s[0]), int(d[0]))
        self.n += len(t); self.ssum += int(s.sum()); self.dsum += int(d.sum())
        h = np.bincount(s)
        if len(h) > len(self.shist):
            h[:len(self.shist)] += self.shist; self.shist = h
        else:
            self.shist[:len(h)] += h
        self.means.append(float(mn)); self.maxs.append(float(mx))

    def result(self):
        q99 = q_hist(self.shist, 0.99)
        got = {"hour1_n": self.first[0], "first_t_ms": self.first[1], "first_size_mb": self.first[2],
               "first_dur_ms": self.first[3], "total_n": int(self.n), "size_mean_mb": round(self.ssum / self.n, 6),
               "size_max_mb": int(len(self.shist) - 1), "size_q99_mb": q99, "dur_mean_ms": round(self.dsum / self.n, 3),
               "usage_mean_mb": round(float(np.mean(self.means)), 3), "hourly_max_mean_mb": round(float(np.mean(self.maxs)), 3),
               "hourly_max_min_mb": int(min(self.maxs)), "hourly_max_max_mb": int(max(self.maxs))}
        ok = all((got[k] == v) if isinstance(v, int) else abs(got[k] - v) <= 0.0005 + 1e-9 for k, v in FIELD_EXPECTED.items())
        return {"expected": FIELD_EXPECTED, "got": got, "all_match": bool(ok)}, np.array(self.means), np.array(self.maxs)


def q_hist(hist, q):
    """度数（値ごとの数）から分位点（補間しない）"""
    import math
    cum = np.cumsum(hist)
    need = math.ceil(round(q * int(cum[-1]), 9))
    return int(np.searchsorted(cum, need, side="left"))
