"""共通：フォント・保存先・企画152の共通の場（場の種2613）"""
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

# ---------------- 企画152 共通の場（場の種2613） ----------------
# 架空の「重さの上限の中で持ち物を選ぶゲーム」。1つの組＝物 n 種（各1個まで）と重さの上限 W。
# 物ごとに重さ（整数）と働き（点、整数1〜50）を作成者が置く。重さは単位なし（実在の単位にしない）。
FIELD_SEED = 2613
N_SETS = 10_000                # 物の組 10,000通り
N_ITEMS = 20                   # 物20種
W_CAP = 50                     # 重さの上限
W_RANGE = (1, 30)              # 重さ（整数、一様、両端を含む）
V_MAX = 50                     # 働き 1〜50（整数）
U_RANGE = (0.7, 1.3)           # 関係1・2の働きのばらつき（掛ける、一様）
RELS = ("無関係", "重さに比例", "重さの平方根")   # 重さと働きの関係3通り

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_152.md の「共通の場の確かめの値」）
    "rel_counts": [3359, 3371, 3270], "set1_w_first5": [7, 28, 15, 11, 29], "set1_v_first5": [2, 31, 12, 40, 23],
    "w_mean": 15.5127, "v_mean": 28.0989, "v_mean_by_rel": [25.4495, 25.4673, 33.5332],
    "best_first5": [190, 163, 104, 208, 191], "brute_first3": [190, 163, 104], "best_mean": 162.9028,
    "best_weight_mean": 49.3301, "best_items_mean": 5.8849, "ratio_first5": [187, 145, 71, 165, 168],
    "ratio_mean": 150.5033, "ratio_gap_mean_pct": 9.1135, "ratio_gap_max_pct": 51.1111,
    "value_mean": 86.8629, "value_gap_mean_pct": 46.4854,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, N=N_SETS, n=N_ITEMS, wmin=W_RANGE[0], wmax=W_RANGE[1], step=1):
    """物の組を N 通り作る。乱数を引く順番（この順、形に関係なく全部引く）：
    ① 重さと働きの関係 rel：整数 0〜2（N 個。0 無関係・1 重さに比例・2 重さの平方根）
    ② 重さ：整数 wmin/step〜wmax/step（両端を含む、N×n 個）に step を掛ける（既定 step=1 で 1〜30）
    ③ 関係0 の働き：整数 1〜50（N×n 個）
    ④ 関係1・2 のばらつき u：一様 0.7〜1.3（N×n 個）
    働き：関係0 は③そのまま。関係1 は 50×(重さ/wmax)×u、関係2 は 50×√(重さ/wmax)×u を
    四捨五入（floor(x＋0.5)）し、1〜50 に収める。
    返り値 dict：w（重さ、float）、wu（重さを step で割った整数）、v（働き、int）、rel、step、wmax"""
    rng = np.random.default_rng(seed)
    rel = rng.integers(0, 3, N)
    lo, hi = int(round(wmin / step)), int(round(wmax / step))
    wu = rng.integers(lo, hi + 1, (N, n))
    v0 = rng.integers(1, V_MAX + 1, (N, n))
    u = rng.uniform(*U_RANGE, (N, n))
    w = wu * step
    v1 = np.clip(np.floor(V_MAX * (w / wmax) * u + 0.5), 1, V_MAX)
    v2 = np.clip(np.floor(V_MAX * np.sqrt(w / wmax) * u + 0.5), 1, V_MAX)
    v = np.where(rel[:, None] == 0, v0, np.where(rel[:, None] == 1, v1, v2)).astype(np.int64)
    return {"w": w.astype(float), "wu": wu.astype(np.int64), "v": v, "rel": rel, "step": step, "wmax": wmax}


def subset(F, mask):
    """組の一部を取り出す（例 subset(F, F["rel"]==1)）"""
    return {k: (val[mask] if isinstance(val, np.ndarray) else val) for k, val in F.items()}


# ---- いちばん良い選び方（重さごとの表を作って調べる。全部の組を調べたのと同じ答え） ----
def dp_best(wu, v, cap, keep=True):
    """各1個までの、重さの上限ごとの最良の働きの合計（重さは整数 wu、上限 cap も同じ単位の整数）。
    返り値：best（N×(cap+1)、best[:, c]＝上限 c の最良）、take（N×n×(cap+1) の bool、keep=False なら None）
    表の更新：物を番号順に1つずつ足し、上限 c ごとに「入れると今の最良より真に大きい」ときだけ入れる"""
    wu = np.asarray(wu, dtype=np.int64); v = np.asarray(v, dtype=float)
    N, n = wu.shape
    best = np.zeros((N, cap + 1))
    take = np.zeros((N, n, cap + 1), dtype=bool) if keep else None
    cs = np.arange(cap + 1)
    for i in range(n):
        idx = cs[None, :] - wu[:, i:i + 1]
        ok = idx >= 0
        cand = np.take_along_axis(best, np.clip(idx, 0, None), axis=1) + v[:, i:i + 1]
        cand[~ok] = -np.inf
        t = cand > best
        best = np.where(t, cand, best)
        if keep:
            take[:, i, :] = t
    return best, take


def dp_choice(take, wu, cap):
    """dp_best の take から上限 cap の選び方を戻す（最後の物から順に見る）。
    同じ働きの合計の選び方が何通りもあるときは、この決まりで1つに決まる（番号の大きい物を入れない方を選ぶ）"""
    wu = np.asarray(wu, dtype=np.int64)
    N, n = wu.shape
    c = np.full(N, cap, dtype=np.int64)
    sel = np.zeros((N, n), dtype=bool)
    ar = np.arange(N)
    for i in range(n - 1, -1, -1):
        t = take[ar, i, c]
        sel[:, i] = t
        c = c - np.where(t, wu[:, i], 0)
    return sel


def best_set(F, cap=W_CAP):
    """最良の働きの合計・選び方・詰めた重さ（cap は重さの単位、step=0.1 なら 50.0 など）"""
    cu = int(round(cap / F["step"]))
    best, take = dp_best(F["wu"], F["v"], cu)
    sel = dp_choice(take, F["wu"], cu)
    return {"value": best[:, cu], "sel": sel, "weight": (F["w"] * sel).sum(1)}


def brute_best(w, v, cap):
    """全部の組（2^n 通り）を調べる最良（1つの組だけ、n≤22）。確かめ用"""
    w = np.asarray(w, dtype=float); v = np.asarray(v, dtype=float); n = len(w)
    out, chunk = -1.0, 1 << 16
    bits_all = (np.arange(chunk)[:, None] >> np.arange(min(n, 16))[None, :]) & 1
    lo = min(n, 16)
    for hi_mask in range(1 << (n - lo)):
        hb = (hi_mask >> np.arange(n - lo)) & 1
        ww = bits_all @ w[:lo] + hb @ w[lo:]
        vv = bits_all @ v[:lo] + hb @ v[lo:]
        ok = ww <= cap + 1e-9
        if ok.any():
            out = max(out, vv[ok].max())
    return out


# ---- 決め方（順に取る） ----
def order_ratio(F):
    """軽さあたりの働き（働き÷重さ）の大きい順。同じ値は番号の小さい順"""
    return np.argsort(-(F["v"] / F["w"]), axis=1, kind="stable")


def order_value(F):
    """働きの大きい順。同じ値は番号の小さい順"""
    return np.argsort(-F["v"].astype(float), axis=1, kind="stable")


def greedy(F, order, cap=W_CAP, skip=False):
    """順に取る決め方。skip=False：順に入れ、初めて入らない物が出たらそこでやめる（既定）。
    skip=True：入らない物は飛ばして、次の順の物から入るものを詰める（場面4）。
    返り値 dict：value、weight、sel"""
    w, v = F["w"], F["v"]
    N, n = w.shape
    ar = np.arange(N)
    rem = np.full(N, float(cap)); act = np.ones(N, bool)
    sel = np.zeros((N, n), bool)
    for k in range(n):
        i = order[:, k]
        wi = w[ar, i]
        fit = act & (wi <= rem + 1e-9)
        sel[ar[fit], i[fit]] = True
        rem = rem - np.where(fit, wi, 0.0)
        if not skip:
            act = act & fit
    return {"value": (v * sel).sum(1).astype(float), "weight": (w * sel).sum(1), "sel": sel}


def gap_pct(best, got):
    """最良より何%少ないか（組ごと）：(最良−決め方)÷最良×100"""
    best = np.asarray(best, float); got = np.asarray(got, float)
    return (best - got) / best * 100.0


# ---- 同じ物を何個でも持てる場合（場面5） ----
def dp_unbounded(wu, v, cap):
    """同じ物を何個でも持てるときの最良（上限 cap）"""
    wu = np.asarray(wu, dtype=np.int64); v = np.asarray(v, dtype=float)
    N, n = wu.shape
    best = np.zeros((N, cap + 1))
    for c in range(1, cap + 1):
        idx = c - wu
        ok = idx >= 0
        cand = np.take_along_axis(best, np.clip(idx, 0, None), axis=1) + v
        cand[~ok] = -np.inf
        best[:, c] = np.maximum(best[:, c - 1], cand.max(1))
    return best[:, cap]


# ---- 持てる個数の上限も加える（場面10） ----
def dp_best_count(wu, v, cap, kmax):
    """各1個まで・重さの上限 cap・持てる個数 kmax 個までの最良"""
    wu = np.asarray(wu, dtype=np.int64); v = np.asarray(v, dtype=float)
    N, n = wu.shape
    best = np.zeros((N, kmax + 1, cap + 1))
    cs = np.arange(cap + 1)
    for i in range(n):
        idx = cs[None, :] - wu[:, i:i + 1]
        ok = idx >= 0
        prev = best[:, :-1, :]
        cand = np.take_along_axis(prev, np.clip(idx, 0, None)[:, None, :].repeat(kmax, 1), axis=2) + v[:, i, None, None]
        cand[~np.broadcast_to(ok[:, None, :], cand.shape)] = -np.inf
        best[:, 1:, :] = np.maximum(best[:, 1:, :], cand)
    return best[:, kmax, cap]


# ---- 同じ働きの最良が何通りあるか（場面12） ----
def dp_ties(wu, v, cap):
    """重さがちょうど c の選び方のうち最良の働き f[c] と、その選び方の数 cnt[c]（N×(cap+1)）"""
    wu = np.asarray(wu, dtype=np.int64); v = np.asarray(v, dtype=np.int64)
    N, n = wu.shape
    NEG = -10 ** 9
    f = np.full((N, cap + 1), NEG, dtype=np.int64); f[:, 0] = 0
    cnt = np.zeros((N, cap + 1), dtype=np.int64); cnt[:, 0] = 1
    cs = np.arange(cap + 1)
    for i in range(n):
        idx = cs[None, :] - wu[:, i:i + 1]
        ok = idx >= 0
        cf = np.take_along_axis(f, np.clip(idx, 0, None), axis=1) + v[:, i:i + 1]
        cc = np.take_along_axis(cnt, np.clip(idx, 0, None), axis=1)
        cf = np.where(ok & (cf > NEG // 2), cf, NEG); cc = np.where(cf > NEG // 2, cc, 0)
        nf = np.maximum(f, cf)
        cnt = np.where(f == nf, cnt, 0) + np.where(cf == nf, cc, 0)
        f = nf
    return f, cnt


def field_check(field=None):
    """共通の場の確かめの値（物20種・上限50・各1個まで・10,000通り）"""
    F = make_field() if field is None else field
    b = best_set(F)
    gr = greedy(F, order_ratio(F))
    gv = greedy(F, order_value(F))
    g1 = gap_pct(b["value"], gr["value"])
    g2 = gap_pct(b["value"], gv["value"])
    brute = [brute_best(F["w"][k], F["v"][k], W_CAP) for k in range(3)]
    got = {
        "rel_counts": [int((F["rel"] == k).sum()) for k in range(3)],
        "set1_w_first5": [int(x) for x in F["w"][0, :5]],
        "set1_v_first5": [int(x) for x in F["v"][0, :5]],
        "w_mean": round_half_up(F["w"].mean(), 4),
        "v_mean": round_half_up(F["v"].mean(), 4),
        "v_mean_by_rel": [round_half_up(F["v"][F["rel"] == k].mean(), 4) for k in range(3)],
        "best_first5": [int(x) for x in b["value"][:5]],
        "brute_first3": [int(x) for x in brute],
        "best_mean": round_half_up(b["value"].mean(), 4),
        "best_weight_mean": round_half_up(b["weight"].mean(), 4),
        "best_items_mean": round_half_up(b["sel"].sum(1).mean(), 4),
        "ratio_first5": [int(x) for x in gr["value"][:5]],
        "ratio_mean": round_half_up(gr["value"].mean(), 4),
        "ratio_gap_mean_pct": round_half_up(g1.mean(), 4),
        "ratio_gap_max_pct": round_half_up(g1.max(), 4),
        "value_mean": round_half_up(gv["value"].mean(), 4),
        "value_gap_mean_pct": round_half_up(g2.mean(), 4),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
