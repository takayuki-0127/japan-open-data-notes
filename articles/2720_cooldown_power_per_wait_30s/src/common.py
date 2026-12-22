"""共通：フォント・保存先・企画160の共通の場（場の種2709）"""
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

# ---------------- 企画160 共通の場（場の種2709） ----------------
# 架空の「技に待ち時間があるゲーム」。遊ぶ人1人が技1〜技4を持ち、戦いの始まり（0秒）には4つともすぐ使える。
# 技を使うと、その技は待ち時間のあいだ使えない。技を使う動きに1秒かかり、その間はほかの技も使えない。
# 時刻はすべてミリ秒（ms）の整数で数える。待ち時間を縮める道具は遊んで手に入れる物と置く（お金の話にしない）。
FIELD_SEED = 2709
N_BATTLES = 100_000            # 戦い 100,000回
N_PLAYERS = 10_000             # 道具を集める人 10,000人
N_ITEMS = 10                   # 1人が順に手に入れる道具 10個
L_RANGE_S = (30.0, 300.0)      # 戦いの長さ 30秒〜300秒（長さの対数が一様）、0.1秒刻みに丸める
CD_MS = np.array([3000, 8000, 20000, 60000], dtype=np.int64)   # 技1〜技4の待ち時間（ms）
POWER = np.array([15, 36, 80, 210], dtype=np.int64)            # 技1〜技4の効き目（点）
MOTION_MS = 1000               # 技を使う動き 1秒
CAP_PCT = 80                   # 縮める割合の上限 80%
ITEM_PCTS = np.array([10, 20, 30, 40, 50])   # 道具1個の縮める割合（%）、5通りから等しい見込みで引く
SKILLS = ("技1", "技2", "技3", "技4")

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_160.md の「共通の場の確かめの値」）
    "L_first5_ms": [46700, 213200, 96800, 38600, 80000], "L_mean_s": 117.1118, "L_median_s": 94.6,
    "L_min_max_s": [30.0, 300.0], "items_p1_pct": [20, 20, 50, 40, 10, 20, 20, 40, 50, 20], "items_mean_pct": 30.0722,
    "alone_mean": [39.5237, 15.1309, 6.3401, 2.4149], "naive_mean": [39.0373, 14.639, 5.8556, 1.9519], "sim60_ready_counts": [20, 7, 3, 1],
    "sim60_ready_total": 1002, "sim_ready_counts_mean": [39.1863, 13.6129, 5.9515, 2.3703], "sim_ready_total_mean": 2051.7409,
    "sim_power_total_mean": 2071.7244, "first4_add_mean_pct": 79.13, "first4_mul_mean_pct": 74.0954,
    "first4_add_at_cap_pct": 94.59,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, N=N_BATTLES, P=N_PLAYERS, K=N_ITEMS):
    """場：乱数をこの順で引く。
    1. 戦いの長さ：u＝一様0〜1（N個）、長さ＝30×10^u 秒を0.1秒刻みに四捨五入して ms の整数（30,000〜300,000）
    2. 道具の並び：整数0〜4（P×K個）→ ITEM_PCTS（10〜50%）。1人が手に入れる順
    返り値：dict（L_ms：N個の int64、items：P×K の縮める割合%）"""
    rng = np.random.default_rng(seed)
    u = rng.random(N)
    L_s = L_RANGE_S[0] * 10.0 ** (u * np.log10(L_RANGE_S[1] / L_RANGE_S[0]))
    L_ms = (np.floor(L_s * 10 + 0.5).astype(np.int64)) * 100
    items = ITEM_PCTS[rng.integers(0, len(ITEM_PCTS), size=(P, K))]
    return {"L_ms": L_ms, "items": items}


def factor_add(pcts, cap=CAP_PCT):
    """足して重ねる：残る割合＝(100−min(合計%, 上限))÷100。pcts は最後の軸に並べる"""
    s = np.sum(np.asarray(pcts), axis=-1)
    return (100 - np.minimum(s, cap)) / 100.0


def factor_mul(pcts, cap=CAP_PCT):
    """掛けて重ねる：残る割合＝Π(1−p÷100)。縮める割合が上限を超えるときは (100−上限)÷100"""
    f = np.prod(1 - np.asarray(pcts) / 100.0, axis=-1)
    return np.maximum(f, (100 - cap) / 100.0)


def reduced_ms(cd_ms, factor):
    """縮めた待ち時間（ms の整数）＝floor(待ち時間×残る割合＋0.5)"""
    return np.floor(np.asarray(cd_ms) * np.asarray(factor) + 0.5).astype(np.int64)


def uses_alone(L_ms, cd_ms, motion_ms=MOTION_MS):
    """技1つだけを明けたらすぐ使うときの使える回数。0秒に1回目、間隔＝max(待ち時間, 動き)。
    使った時刻が戦いの長さより前（t＜L）なら数える → ceil(L÷間隔)"""
    per = np.maximum(np.asarray(cd_ms, dtype=np.int64), motion_ms)
    L = np.asarray(L_ms, dtype=np.int64)
    return (L + per - 1) // per


def naive_uses(L_ms, cd_ms):
    """「戦いの長さ÷待ち時間」の見込み（小数のまま）"""
    return np.asarray(L_ms) / np.asarray(cd_ms)


def simulate(L_ms, cd_ms=CD_MS, power=POWER, rule="ready", motion_ms=MOTION_MS, refund_ms=0):
    """4つの技を1人で使う（戦いごとに並べて同時に進める）。
    時刻 t＝max(動きの終わり, いちばん早く明ける時刻)。t に明けている技から1つ選ぶ：
      rule="ready"：明けた時刻がいちばん早い技（同じなら番号の小さい技）＝待ち時間の明けた順
      rule="power"：効き目がいちばん大きい技（同じなら番号の小さい技）＝効き目の大きい順
    t＜L なら使う：回数＋1、その技は t＋待ち時間まで使えない、動きの終わり＝t＋動き。
    refund_ms＞0：技を1つ使うたびに、ほかの技の残りの待ち時間を refund_ms 縮める（明ける時刻は t より前にしない）。
    返り値：counts（N×4 の使った回数）、total（効き目の合計）"""
    L = np.asarray(L_ms, dtype=np.int64)
    cd = np.broadcast_to(np.asarray(cd_ms, dtype=np.int64), (len(L), 4)) if np.ndim(cd_ms) == 1 else np.asarray(cd_ms, dtype=np.int64)
    pw = np.asarray(power)
    N = len(L)
    ready = np.zeros((N, 4), dtype=np.int64)
    free = np.zeros(N, dtype=np.int64)
    counts = np.zeros((N, 4), dtype=np.int64)
    rows = np.arange(N)
    BIG = np.iinfo(np.int64).max // 4
    act = np.ones(N, dtype=bool)
    while act.any():
        r = rows[act]
        t = np.maximum(free[r], ready[r].min(axis=1))
        go = t < L[r]
        r, t = r[go], t[go]
        act[:] = False
        act[r] = True
        if len(r) == 0:
            break
        avail = ready[r] <= t[:, None]
        if rule == "ready":
            k = np.where(avail, ready[r], BIG).argmin(axis=1)
        else:
            k = np.where(avail, pw[None, :], -1).argmax(axis=1)
        counts[r, k] += 1
        if refund_ms > 0:
            rr = ready[r]
            later = rr > t[:, None]
            rr = np.where(later, np.maximum(rr - refund_ms, t[:, None]), rr)
            ready[r] = rr
        ready[r, k] = t + cd[r, k]
        free[r] = t + motion_ms
    return counts, counts @ pw


def field_check(field=None):
    """共通の場の確かめの値"""
    F = make_field() if field is None else field
    L = F["L_ms"]
    alone = np.stack([uses_alone(L, c) for c in CD_MS], axis=1)
    c60, t60 = simulate(np.array([60000]))
    cR, tR = simulate(L, rule="ready")
    cP, tP = simulate(L, rule="power")
    fa = factor_add(F["items"][:, :4]); fm = factor_mul(F["items"][:, :4])
    got = {
        "L_first5_ms": [int(x) for x in L[:5]],
        "L_mean_s": round_half_up(L.mean() / 1000, 4),
        "L_median_s": round_half_up(q_inv(L, 0.5) / 1000, 4),
        "L_min_max_s": [round_half_up(L.min() / 1000, 1), round_half_up(L.max() / 1000, 1)],
        "items_p1_pct": [int(x) for x in F["items"][0]],
        "items_mean_pct": round_half_up(F["items"].mean(), 4),
        "alone_mean": [round_half_up(x, 4) for x in alone.mean(axis=0)],
        "naive_mean": [round_half_up(x, 4) for x in (L.mean() / CD_MS)],
        "sim60_ready_counts": [int(x) for x in c60[0]], "sim60_ready_total": int(t60[0]),
        "sim_ready_counts_mean": [round_half_up(x, 4) for x in cR.mean(axis=0)],
        "sim_ready_total_mean": round_half_up(tR.mean(), 4),
        "sim_power_total_mean": round_half_up(tP.mean(), 4),
        "first4_add_mean_pct": round_half_up((1 - fa).mean() * 100, 4),
        "first4_mul_mean_pct": round_half_up((1 - fm).mean() * 100, 4),
        "first4_add_at_cap_pct": round_half_up((fa <= 0.2 + 1e-12).mean() * 100, 4),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
