"""共通：フォント・保存先"""
from pathlib import Path
import logging, warnings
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


# ---- 企画80「メモリの使用量の落とし穴」の共通の場（KBRIEF_ALL.md の決まりどおり） ----
import numpy as np

FIELD_SEED = 1749          # 共通の場の種（企画の最初の記事番号）
N_HOURS = 200              # 場の200時間（1回＝1時間）
H_MS = 3_600_000           # 1時間のミリ秒（0〜3,599,999）
SKIP_MS = 60_000           # 最初の60秒は数えない
BASE_MB = 300              # アプリ自体の量（一定）
RATE = 20                  # 1秒に来る件数の平均
CLEAN_MS = 1_000           # 片付けの間隔（既定）


def make_hour(rng):
    """1時間分の処理を引く（秒ごとの件数 → 秒の中の時刻 → 量 → 時間 の順）。来た順に並べて返す。
    t：来た時刻（ms）、size：量（MB、整数）、dur：処理の時間（ms、整数）"""
    counts = rng.poisson(RATE, 3600)
    n = int(counts.sum())
    sec = np.repeat(np.arange(3600, dtype=np.int64), counts)
    ms = rng.integers(0, 1000, n)
    z = rng.standard_normal(n)
    e = rng.exponential(0.5, n)
    t = 1000 * sec + ms
    size = np.ceil(np.exp(np.log(20) + 0.8 * z)).astype(np.int64)
    dur = np.maximum(1, np.ceil(1000 * e)).astype(np.int64)
    o = np.argsort(t, kind="stable")
    return t[o], size[o], dur[o]


def field_hours(n_hours=N_HOURS, seed=FIELD_SEED):
    """場の200時間を1時間ずつ返す（1つの生成器から続けて引く）"""
    rng = np.random.default_rng(seed)
    for _ in range(n_hours):
        yield make_hour(rng)


def release_time(end, clean_ms=CLEAN_MS):
    """返る時刻＝終わった時刻を片付けの間隔の倍数に切り上げた時刻"""
    return -(-end // clean_ms) * clean_ms


def usage_series(t, size, dur, clean_ms=CLEAN_MS, keep=None):
    """各ミリ秒の使用量（その時刻の出来事を全部済ませたあとの値）。始まりにまるごと取る既定の取り方。
    keep：通した処理だけを数えるときの真偽の配列"""
    if keep is not None:
        t, size, dur = t[keep], size[keep], dur[keep]
    rel = release_time(t + dur, clean_ms)
    w = size.astype(float)
    d = np.bincount(t, weights=w, minlength=H_MS)[:H_MS]
    m = rel < H_MS
    d -= np.bincount(rel[m], weights=w[m], minlength=H_MS)[:H_MS]
    return BASE_MB + np.cumsum(d)


def max_mean(u):
    """60,000〜3,599,999ms の最大と平均"""
    v = u[SKIP_MS:]
    return float(v.max()), float(v.mean())


def q_inv(x, q):
    """分位点（小さい順に並べて累積の割合が初めて q 以上になる値。補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def r_half_up(x, k):
    """四捨五入（ちょうど半分はいつも上へ）"""
    return float(np.floor(x * 10 ** k + 0.5) / 10 ** k)


# 共通の場の確かめの値（KBRIEF_ALL.md に書かれた値）
FIELD_EXPECTED = {
    "hour1_n": 71723, "hour1_first_t_ms": 75, "hour1_first_size_mb": 69, "hour1_first_dur_ms": 1054,
    "n_total": 14395948, "size_mean_mb_3dp": 28.055, "size_max_mb": 1326, "size_q99_mb": 129,
    "dur_mean_ms_3dp": 500.671, "usage_mean_mb_3dp": 860.941, "hourly_max_mean_mb_3dp": 2144.005,
    "hourly_max_min_mb": 1859, "hourly_max_max_mb": 2624,
}


class FieldCheck:
    """場を流しながら確かめの値を集める"""

    def __init__(self):
        self.n = 0; self.size_sum = 0; self.dur_sum = 0; self.size_max = 0
        self.hist = np.zeros(1, dtype=np.int64); self.first = None; self.maxes = []; self.means = []

    def add(self, t, size, dur, mx, mn):
        if self.first is None:
            self.first = (int(len(t)), int(t[0]), int(size[0]), int(dur[0]))
        self.n += len(t); self.size_sum += int(size.sum()); self.dur_sum += int(dur.sum())
        self.size_max = max(self.size_max, int(size.max()))
        b = np.bincount(size)
        if len(b) > len(self.hist):
            b[:len(self.hist)] += self.hist; self.hist = b
        else:
            self.hist[:len(b)] += b
        self.maxes.append(mx); self.means.append(mn)

    def result(self):
        cdf = np.cumsum(self.hist) / self.n
        q99 = int(np.argmax(cdf >= 0.99))
        got = {
            "hour1_n": self.first[0], "hour1_first_t_ms": self.first[1], "hour1_first_size_mb": self.first[2],
            "hour1_first_dur_ms": self.first[3], "n_total": int(self.n),
            "size_mean_mb_3dp": r_half_up(self.size_sum / self.n, 3), "size_max_mb": self.size_max, "size_q99_mb": q99,
            "dur_mean_ms_3dp": r_half_up(self.dur_sum / self.n, 3),
            "usage_mean_mb_3dp": r_half_up(float(np.mean(self.means)), 3),
            "hourly_max_mean_mb_3dp": r_half_up(float(np.mean(self.maxes)), 3),
            "hourly_max_min_mb": int(min(self.maxes)), "hourly_max_max_mb": int(max(self.maxes)),
        }
        return {"expected": FIELD_EXPECTED, "got": got,
                "all_match": all(got[k] == v for k, v in FIELD_EXPECTED.items()),
                "size_mean_mb_raw": self.size_sum / self.n, "dur_mean_ms_raw": self.dur_sum / self.n}
