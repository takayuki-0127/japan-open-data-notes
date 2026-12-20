"""共通：フォント・保存先・企画138の共通の場（場の種2445）"""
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


# ---------------- 企画138 共通の場（場の種2445） ----------------
# 架空の会場・工場の平面 100m×60m。真ん中に親の盤（線の出どころ）を1つ置き、機器をつなぐ。単位は m。
FIELD_SEED = 2445
W, H = 100.0, 60.0             # 平面の横・縦（m）
HUB = (50.0, 30.0)             # 真ん中の親の盤の位置
LAYOUTS = 200                  # 置き方（配置）200通り
N_MAX = 500                    # 1つの置き方で引く機器の数（場面では先頭の n か所を使う。既定 100）
N_DEF = 100
K_CLU = 5                      # 塊の置き方：塊の数
CLU_SD = 6.0                   # 塊の置き方：塊の真ん中からの振れ（縦横それぞれ、m）
CLU_MARGIN = 10.0              # 塊の真ん中は端から10m より内側に一様

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_138.md の「共通の場の確かめの値」）
    "uni1_first3": [[11.312, 25.624], [7.19, 49.808], [14.792, 25.936]],
    "clu1_first3": [[72.596, 44.315], [66.269, 46.697], [53.537, 9.269]],
    "clu1_lab_first5": [3, 3, 4, 0, 0], "uni_mean_xy_all": [50.058, 30.054],
    "uni1_radial100": 4124.541, "uni1_mst100": 675.672,
    "uni_radial100_mean": 4007.119, "uni_mst100_mean": 656.643,
    "clu_radial100_mean": 3139.035, "clu_mst100_mean": 388.328,
    "uni_ratio_radial_over_mst_mean": 6.1086,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _reflect(v, lo, hi):
    """平面の外へ出た値を端で折り返す（何度でも）"""
    span = hi - lo
    v = np.mod(v - lo, 2 * span)
    return lo + np.where(v > span, 2 * span - v, v)


def make_field(seed=FIELD_SEED, layouts=LAYOUTS, n=N_MAX):
    """場を作る。乱数を引く順番（置き方1から順に、置き方ごとに）：
    ① 一様の置き方：x を一様 [0,100) で n 個、続けて y を一様 [0,60) で n 個
    ② 塊の置き方：塊の真ん中 x を一様 [10,90) で5個、y を一様 [10,50) で5個、
       機器ごとの塊の番号を整数 0〜4 で n 個、x の振れの標準正規 n 個、y の振れの標準正規 n 個
       （位置＝塊の真ん中＋6m×振れ。平面の外へ出たら端で折り返す）
    返り値：uni (layouts, n, 2), clu (layouts, n, 2), lab (layouts, n)"""
    rng = np.random.default_rng(seed)
    uni = np.empty((layouts, n, 2)); clu = np.empty((layouts, n, 2)); lab = np.empty((layouts, n), np.int64)
    for r in range(layouts):
        uni[r, :, 0] = rng.uniform(0, W, n)
        uni[r, :, 1] = rng.uniform(0, H, n)
        cx = rng.uniform(CLU_MARGIN, W - CLU_MARGIN, K_CLU)
        cy = rng.uniform(CLU_MARGIN, H - CLU_MARGIN, K_CLU)
        k = rng.integers(0, K_CLU, n)
        zx = rng.standard_normal(n); zy = rng.standard_normal(n)
        clu[r, :, 0] = _reflect(cx[k] + CLU_SD * zx, 0, W)
        clu[r, :, 1] = _reflect(cy[k] + CLU_SD * zy, 0, H)
        lab[r] = k
    return uni, clu, lab


def with_hub(pts):
    """先頭（番号0）に親の盤を足した点の並び (n+1, 2)"""
    return np.vstack([np.asarray(HUB, float)[None, :], pts])


def d_route(p, q):
    """通路に沿う長さ：棚の列が縦横にそろうので、線は縦と横にしか引けない＝|dx|+|dy|"""
    p = np.asarray(p, float); q = np.asarray(q, float)
    return np.abs(p[..., 0] - q[..., 0]) + np.abs(p[..., 1] - q[..., 1])


def d_straight(p, q):
    """まっすぐの距離"""
    p = np.asarray(p, float); q = np.asarray(q, float)
    return np.hypot(p[..., 0] - q[..., 0], p[..., 1] - q[..., 1])


def dmat(pts, metric="route"):
    f = d_route if metric == "route" else d_straight
    return f(pts[:, None, :], pts[None, :, :])


def mst(pts, metric="route", D=None):
    """木の形でいちばん短くつなぐ（番号0から、木にまだ入っていない点のうちいちばん近い点を足していく）。
    いちばん短い木は、短い線から順に輪を作らないものを足していく決まりでも同じ木になる（長さが全部違えば同じ）。
    返り値：合計の長さ、parent（parent[0] = -1）、各点の親への線の長さ"""
    D = dmat(pts, metric) if D is None else D
    n = len(D)
    inT = np.zeros(n, bool); inT[0] = True
    best = D[0].copy(); par = np.zeros(n, np.int64); best[0] = np.inf
    parent = np.full(n, -1, np.int64); elen = np.zeros(n)
    for _ in range(n - 1):
        cand = np.where(inT, np.inf, best)
        j = int(np.argmin(cand))
        inT[j] = True; parent[j] = par[j]; elen[j] = best[j]
        upd = (~inT) & (D[j] < best)
        best[upd] = D[j][upd]; par[upd] = j
    return float(elen.sum()), parent, elen


def radial(pts, metric="route"):
    """真ん中の親の盤から1本ずつ放射状につなぐ線の合計"""
    f = d_route if metric == "route" else d_straight
    return float(f(np.asarray(HUB), pts).sum())


def tree_depth(parent, elen):
    """木の線をたどって親の盤（番号0）から各点までの長さ"""
    n = len(parent)
    depth = np.full(n, np.nan); depth[0] = 0.0
    order = [0]; children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parent[i]].append(i)
    while order:
        i = order.pop()
        for c in children[i]:
            depth[c] = depth[i] + elen[c]; order.append(c)
    return depth


def field_check(field=None):
    """共通の場の確かめの値（既定：一様と塊の置き方200通りの先頭100か所、通路に沿う長さ）"""
    uni, clu, lab = make_field() if field is None else field
    n = N_DEF
    rad_u, mst_u, rad_c, mst_c = [], [], [], []
    for r in range(len(uni)):
        pu, pc = uni[r, :n], clu[r, :n]
        rad_u.append(radial(pu)); mst_u.append(mst(with_hub(pu))[0])
        rad_c.append(radial(pc)); mst_c.append(mst(with_hub(pc))[0])
    rad_u, mst_u, rad_c, mst_c = map(np.array, (rad_u, mst_u, rad_c, mst_c))
    rh = round_half_up
    got = {
        "uni1_first3": [[rh(v, 3) for v in p] for p in uni[0, :3]],
        "clu1_first3": [[rh(v, 3) for v in p] for p in clu[0, :3]],
        "clu1_lab_first5": [int(v) for v in lab[0, :5]],
        "uni_mean_xy_all": [rh(uni[..., 0].mean(), 3), rh(uni[..., 1].mean(), 3)],
        "uni1_radial100": rh(rad_u[0], 3), "uni1_mst100": rh(mst_u[0], 3),
        "uni_radial100_mean": rh(rad_u.mean(), 3), "uni_mst100_mean": rh(mst_u.mean(), 3),
        "clu_radial100_mean": rh(rad_c.mean(), 3), "clu_mst100_mean": rh(mst_c.mean(), 3),
        "uni_ratio_radial_over_mst_mean": rh((rad_u / mst_u).mean(), 4),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
