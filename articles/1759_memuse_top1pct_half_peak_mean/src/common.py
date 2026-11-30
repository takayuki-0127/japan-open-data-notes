"""共通：フォント・保存先・企画80の共通の場（架空のアプリ1つと台1つ、処理の列200時間）・使用量の数え方・上限つきの流し方"""
from pathlib import Path
import logging, warnings
import numpy as np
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


def first_ge(x, q):
    """分位点：小さい順に並べ、累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf").item()


def half_up(x, nd):
    """四捨五入（ちょうど半分はいつも上へ）"""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 企画80の共通の場 ----
FIELD_SEED = 1749          # 共通の場を作る乱数（企画の最初の記事番号）
HOURS = 200
HOUR_MS = 3_600_000        # 1回＝1時間（0〜3,599,999ms）
SKIP_MS = 60_000           # 最初の60秒は数えない
BASE_MB = 300              # アプリ自体の量
RATE = 20                  # 1秒に来る件数の平均
CLEAN_MS = 1000            # 片付けの間隔
FIELD_EXPECTED = {"h1_n": 71723, "first_t": 75, "first_mb": 69, "first_ms": 1054, "n_total": 14395948,
                  "mb_mean": 28.055, "mb_max": 1326, "mb_q99": 129, "dur_mean": 500.671,
                  "use_mean": 860.941, "max_mean": 2144.005, "max_min": 1859, "max_max": 2624}


def make_field():
    """場（種1749）：1時間ごとに 秒ごとの件数→秒の中の時刻→量のz→時間のe の順に引き、来た時刻で並べる"""
    rng = np.random.default_rng(FIELD_SEED)
    hours = []
    for _ in range(HOURS):
        cnt = rng.poisson(RATE, 3600)
        n = int(cnt.sum())
        ms = rng.integers(0, 1000, n)
        z = rng.standard_normal(n)
        e = rng.exponential(0.5, n)
        t = 1000 * np.repeat(np.arange(3600), cnt) + ms
        mb = np.ceil(np.exp(np.log(20) + 0.8 * z)).astype(np.int64)
        dur = np.maximum(1, np.ceil(1000 * e)).astype(np.int64)
        o = np.argsort(t, kind="stable")
        hours.append((t[o].astype(np.int64), mb[o], dur[o]))
    return hours


def release_time(start, dur, clean=CLEAN_MS):
    """返る時刻＝終わった時刻を片付けの間隔の倍数に切り上げた時刻"""
    end = start + dur
    return -((-end) // clean) * clean


def usage_ms(start, mb, rel):
    """各ミリ秒（0〜3,599,999）の使用量。始まりで足し、返る時刻で引く（同じ時刻は返る→始まりの順で、済ませたあとの値）"""
    mb = np.asarray(mb, dtype=np.float64)
    add = np.bincount(start[start < HOUR_MS], weights=mb[start < HOUR_MS], minlength=HOUR_MS)
    k = rel < HOUR_MS
    sub = np.bincount(rel[k], weights=mb[k], minlength=HOUR_MS)
    return BASE_MB + np.cumsum(add[:HOUR_MS] - sub[:HOUR_MS])


def max_mean(u):
    v = u[SKIP_MS:]
    return float(v.max()), float(v.mean())


def check_field(hours):
    """共通の場の確かめの値を出して並べる"""
    allmb = np.concatenate([h[1] for h in hours])
    alldur = np.concatenate([h[2] for h in hours])
    mx, mn = [], []
    for t, mb, d in hours:
        a, b = max_mean(usage_ms(t, mb, release_time(t, d)))
        mx.append(a); mn.append(b)
    got = {"h1_n": int(len(hours[0][0])), "first_t": int(hours[0][0][0]), "first_mb": int(hours[0][1][0]),
           "first_ms": int(hours[0][2][0]), "n_total": int(len(allmb)), "mb_mean": round(float(allmb.mean()), 3),
           "mb_max": int(allmb.max()), "mb_q99": int(first_ge(allmb, 0.99)), "dur_mean": round(float(alldur.mean()), 3),
           "use_mean": round(float(np.mean(mn)), 3), "max_mean": round(float(np.mean(mx)), 3),
           "max_min": int(round(min(mx))), "max_max": int(round(max(mx)))}
    return {"expected": FIELD_EXPECTED, "got": got, "all_match": got == FIELD_EXPECTED,
            "hourly_max": mx, "hourly_mean": mn}


def run_limited(t, mb, dur, limit, retry_delay=None):
    """台の上限つきで流す。始まるとき「その時刻の使用量＋その処理の量」が上限を超える（＞）処理を断る。
    retry_delay を置くと、断られた処理を retry_delay ms 後に1回だけやり直す（同じ時刻ではやり直しが先、
    やり直しどうしは元の来た順）。返す：出来事の表（時刻・やり直しか・元の番号・量・返る時刻・通ったか）。
    u は各出来事の始まりの直後の使用量（その時刻の返る分を済ませ、同じ時刻の前の始まりを足したあと）"""
    n = len(t)
    nmax = n + 1
    time = t.copy(); prio = np.ones(n, np.int64); orig = np.arange(n, dtype=np.int64)
    m = mb.astype(np.int64).copy(); d0 = dur.copy()
    rel = release_time(time, d0)
    ok = np.ones(n, bool)
    key = (time * 2 + prio) * nmax + orig
    nsec = int(rel.max()) // 1000 + 2
    freed = np.concatenate([[0], np.cumsum(np.bincount(rel // 1000, weights=m, minlength=nsec))]).astype(np.int64)
    u = BASE_MB + np.cumsum(m) - freed[time // 1000 + 1]
    win = int((rel - time).max()) + 1000 + int(retry_delay or 0)
    k0 = 0
    while True:
        bad = np.flatnonzero(u[k0:] > limit)
        if len(bad) == 0:
            break
        k = k0 + int(bad[0])
        ok[k] = False
        hi = int(np.searchsorted(time, rel[k], "left"))
        u[k + 1:hi] -= m[k]          # 断った分は、返るはずだった時刻までの使用量から引く
        u[k] -= m[k]
        k0 = k + 1
        if retry_delay is not None and prio[k] == 1:
            tr = int(time[k] + retry_delay)
            kr = (tr * 2 + 0) * nmax + orig[k]
            pos = int(np.searchsorted(key, kr))
            rr = int(release_time(tr, d0[k]))
            lo = int(np.searchsorted(time, tr - win, "left"))
            sl = slice(lo, pos)
            before = BASE_MB + int(m[sl][ok[sl] & (rel[sl] > tr)].sum())   # その時刻に返る分を済ませたあとの使用量
            time = np.insert(time, pos, tr); prio = np.insert(prio, pos, 0); orig = np.insert(orig, pos, orig[k])
            m = np.insert(m, pos, m[k]); d0 = np.insert(d0, pos, d0[k])
            rel = np.insert(rel, pos, rr); ok = np.insert(ok, pos, True)
            key = np.insert(key, pos, kr)
            u = np.insert(u, pos, before + m[pos])
            hi2 = int(np.searchsorted(time, rr, "left"))
            u[pos + 1:hi2] += m[pos]
    return {"time": time, "retry": prio == 0, "orig": orig, "mb": m, "rel": rel, "ok": ok, "u": u}


def fast_max_mean(t, mb, rel):
    """usage_ms と同じ最大・平均を、処理の表から出す（使用量は始まりでしか増えないので、最大は60秒の時刻か
    60秒以後の始まりの直後のどれか。平均は各処理の量×60秒〜1時間の中にいたミリ秒の和÷3,540,000＋基本の量）"""
    m = np.asarray(mb, dtype=np.int64)
    nsec = int(rel.max()) // 1000 + 2
    freed = np.concatenate([[0], np.cumsum(np.bincount(rel // 1000, weights=m, minlength=nsec))]).astype(np.int64)
    u = BASE_MB + np.cumsum(m) - freed[t // 1000 + 1]
    at60 = BASE_MB + int(m[(t <= SKIP_MS) & (rel > SKIP_MS)].sum())
    k = t >= SKIP_MS
    mx = max(at60, int(u[k].max())) if k.any() else at60
    stay = np.clip(np.minimum(rel, HOUR_MS) - np.maximum(t, SKIP_MS), 0, None)
    mn = BASE_MB + float((m * stay).sum()) / (HOUR_MS - SKIP_MS)
    return float(mx), mn
