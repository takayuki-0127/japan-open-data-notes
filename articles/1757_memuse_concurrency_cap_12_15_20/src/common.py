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
HOUR_MS = 3_600_000        # 1時間＝0〜3,599,999ms
SKIP_MS = 60_000           # 最初の60秒は数えない
N_WIN = HOUR_MS - SKIP_MS  # 数えるミリ秒の数（3,540,000）
BASE_MB = 300              # アプリ自体の量（一定）
RATE = 20                  # 1秒に来る件数の平均
GC_MS = 1_000              # 片付けの間隔（既定）


def make_field(seed=FIELD_SEED, n_hours=N_HOURS):
    """場の200時間。1時間ごとに 秒ごとの件数 → 秒の中の時刻 → 量の z → 時間の e の順に引く。
    来た時刻で並べ（stable。同じ時刻は引いた順）、来た順の (来た時刻ms, 量MB, 処理の時間ms) を返す"""
    rng = np.random.default_rng(seed)
    hours = []
    for _ in range(n_hours):
        cnt = rng.poisson(RATE, 3600)
        n = int(cnt.sum())
        within = rng.integers(0, 1000, n)
        z = rng.standard_normal(n)
        e = rng.exponential(0.5, n)
        sec = np.repeat(np.arange(3600, dtype=np.int64), cnt)
        t = 1000 * sec + within
        size = np.ceil(np.exp(np.log(20) + 0.8 * z)).astype(np.int64)
        dur = np.maximum(1, np.ceil(1000 * e)).astype(np.int64)
        o = np.argsort(t, kind="stable")
        hours.append((t[o], size[o], dur[o]))
    return hours


def usage_from_events(up_t, up_mb, down_t, down_mb, base=BASE_MB):
    """増える時刻と量・減る時刻と量から、各ミリ秒（0〜3,599,999）の使用量を出す（その時刻の出来事を全部済ませたあとの値）。
    1時間の外の出来事は捨てる"""
    k1 = up_t < HOUR_MS
    k2 = down_t < HOUR_MS
    diff = np.bincount(up_t[k1], weights=up_mb[k1], minlength=HOUR_MS)
    diff -= np.bincount(down_t[k2], weights=down_mb[k2], minlength=HOUR_MS)
    return base + np.cumsum(diff)


def default_usage(t, size, dur, gc_ms=GC_MS):
    """既定の決まり：来た時刻に始まりまるごと取る。終わった時刻を gc_ms の倍数に切り上げた時刻に返る"""
    end = t + dur
    rel = -(-end // gc_ms) * gc_ms
    return usage_from_events(t, size, rel, size)


def max_mean(u):
    """数える範囲（60,000〜3,599,999ms）の最大と平均"""
    w = u[SKIP_MS:]
    return float(w.max()), float(w.sum() / N_WIN)


def q_inv(x, q):
    """分位点（補間しない：累積の割合が初めて q 以上になる値）"""
    return float(np.quantile(np.asarray(x), q, method="inverted_cdf"))


def r_half_up(x, k):
    """四捨五入（ちょうど半分はいつも上へ）。2進の誤差で半分が下に落ちないよう、10進の表記から丸める"""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP))


FIELD_CHECK = {"hour1_n": 71723, "first_t": 75, "first_size": 69, "first_dur": 1054,
               "n_all": 14395948, "size_mean": 28.054536, "size_max": 1326, "size_q99": 129,
               "dur_mean": 500.671, "usage_mean": 860.941, "hourmax_mean": 2144.005,
               "hourmax_min": 1859, "hourmax_max": 2624}


def field_check(hours):
    """場の確かめの値と同じになるかを確かめる（合わなければ止める）。field_check の辞書を返す"""
    t0, s0, d0 = hours[0]
    S = np.concatenate([h[1] for h in hours]); D = np.concatenate([h[2] for h in hours])
    mx, mn = [], []
    for t, s, d in hours:
        a, b = max_mean(default_usage(t, s, d)); mx.append(a); mn.append(b)
    got = {"hour1_n": int(t0.size), "first_t": int(t0[0]), "first_size": int(s0[0]), "first_dur": int(d0[0]),
           "n_all": int(S.size), "size_mean": round(float(S.mean()), 6), "size_max": int(S.max()),
           "size_q99": int(q_inv(S, 0.99)), "dur_mean": round(float(D.mean()), 3),
           "usage_mean": round(float(np.mean(mn)), 3), "hourmax_mean": round(float(np.mean(mx)), 3),
           "hourmax_min": int(min(mx)), "hourmax_max": int(max(mx))}
    ok = all(abs(got[k] - FIELD_CHECK[k]) < 1e-6 for k in FIELD_CHECK)
    if not ok:
        raise SystemExit(f"場の確かめの値と合わない: {got}")
    return {"expected": FIELD_CHECK, "got": got, "match": ok}, np.array(mx), np.array(mn)
