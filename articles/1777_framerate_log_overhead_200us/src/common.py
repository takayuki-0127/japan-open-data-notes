"""共通：フォント・保存先・企画82の共通の場（場の種1773）"""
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


# ---------------- 企画82 共通の場 ----------------
FIELD_SEED = 1773
RUNS = 1000
DRAW = 8000                    # 1回ごとに z・u・s を8,000ずつ引く
T_US = 60_000_000              # 1回＝60秒（µs）
SEC_US = 10_000_000            # 10秒ずつ6区間
MEDIANS = (10.0, 11.0, 12.0, 13.0, 14.0, 18.0)   # 区間ごとの描く時間の中央値（ms）
LOG_SD = 0.15
HEAVY_P = 0.005                # 重い処理の引っかかり（1コマあたり0.5%）
REFRESH_60 = np.floor(np.arange(1, 3601) * 1_000_000 / 60 + 0.5).astype(np.int64)   # 60Hz の書き換えの時刻（µs）

FIELD_EXPECTED = {
    "run1_first3_us": [9577, 8609, 8349], "run1_n": 4570, "run1_last_end_us": 59985137,
    "run1_heavy_n": 23, "run1_low1": 16.935,
    "mean_fps": 76.328, "mean_low1": 17.422, "mean_inv": 82.745, "mean_stutter": 22.885,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def iter_field(seed=FIELD_SEED, runs=RUNS):
    """場：1回ずつ (z, u, s) を返す（場の種1773、この順で引く）"""
    rng = np.random.default_rng(seed)
    for _ in range(runs):
        z = rng.standard_normal(DRAW)
        u = rng.random(DRAW)
        s = rng.uniform(40, 120, DRAW)
        yield z, u, s


def dur_us(med, z, u, s, log_sd=LOG_SD, heavy_p=HEAVY_P):
    """1コマを描く時間（µs の整数）：r＝中央値×exp(0.15z)＋（u＜0.005 なら s）ms を floor(r×1000＋0.5)"""
    r = med * np.exp(log_sd * z) + np.where(u < heavy_p, s, 0.0)
    return np.floor(r * 1000 + 0.5).astype(np.int64)


def frames_nowait(z, u, s, medians=MEDIANS, add_us=0, log_sd=LOG_SD, heavy_p=HEAVY_P, t_end=T_US, sec_us=SEC_US):
    """待たずに出す設定：最初のコマは0µsに描き始め、描き終わったらすぐ次を描く。
    区間はコマを描き始めた時刻で決める。描き終わりが t_end 以下のコマを返す。
    返り値：start, end, dur（µs）、sec（区間0〜）、idx（何番目に描いたコマか）"""
    n_all = len(z)
    cand = [dur_us(m, z, u, s, log_sd, heavy_p) + add_us for m in medians]
    dur = np.empty(n_all, dtype=np.int64); sec = np.empty(n_all, dtype=np.int64)
    i, t = 0, 0
    nsec = len(medians)
    while i < n_all:
        k = min(t // sec_us, nsec - 1)
        d = cand[k][i:]
        st = t + np.concatenate([[0], np.cumsum(d)[:-1]])
        bound = (k + 1) * sec_us if k < nsec - 1 else np.iinfo(np.int64).max
        m = int(np.searchsorted(st, bound, side="left"))   # 描き始めが次の区間の境より前のコマ
        dur[i:i + m] = d[:m]; sec[i:i + m] = k
        t = int(st[m - 1] + d[m - 1]) if m > 0 else t
        i += m
        if k == nsec - 1 or t >= t_end:
            break
    dur, sec = dur[:i], sec[:i]
    end = np.cumsum(dur); start = end - dur
    keep = end <= t_end
    if keep.all() and len(dur) == n_all:
        raise RuntimeError("乱数が足りない")
    return start[keep], end[keep], dur[keep], sec[keep], np.arange(i)[keep]


def low1_fps(times_us):
    """下位1%のコマ数：長い順に ceil(n/100) コマの時間の平均（ms）で1,000を割る"""
    x = np.sort(np.asarray(times_us))[::-1]
    k = -(-len(x) // 100)
    return 1000.0 / (x[:k].mean() / 1000.0)


def field_check():
    """共通の場の確かめの値を出す"""
    fps, low, inv, stut = [], [], [], []
    got = {}
    for r, (z, u, s) in enumerate(iter_field()):
        st, en, d, sec, idx = frames_nowait(z, u, s)
        med = np.asarray(MEDIANS)[sec] * 1000
        heavy = u[idx] < HEAVY_P
        if r == 0:
            got.update(run1_first3_us=[int(v) for v in d[:3]], run1_n=int(len(d)), run1_last_end_us=int(en[-1]),
                       run1_heavy_n=int(heavy.sum()), run1_low1=round(float(low1_fps(d)), 3))
        fps.append(len(d) / 60); low.append(low1_fps(d)); inv.append(np.mean(1e6 / d)); stut.append(int((d > 2 * med).sum()))
    got.update(mean_fps=round(float(np.mean(fps)), 3), mean_low1=round(float(np.mean(low)), 3),
               mean_inv=round(float(np.mean(inv)), 3), mean_stutter=round(float(np.mean(stut)), 3))
    return got
