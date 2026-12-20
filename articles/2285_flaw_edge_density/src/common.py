"""共通：フォント・保存先・企画124の共通の場（場の種2277）"""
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


# ---------------- 企画124 共通の場 ----------------
# 板：長さ（流れる向き、x）2,000mm × 幅（左右、y）1,000mm。位置は mm の小数（float64）。
FIELD_SEED = 2277
PLATES = 10_000                 # 板10,000枚
L_MM, W_MM = 2000.0, 1000.0     # 長さ・幅（mm）
PLATE_AREA = L_MM * W_MM        # 2,000,000 mm²（2m²）
MEAN_DEFECTS = 4.0              # 1枚あたりの欠点の数の平均
SIZE_MIN, SIZE_MEAN_ADD = 2.0, 8.0   # 欠点の大きさ（直径 mm）＝2＋（平均8の指数分布）。小さいものほど多い
MISS_P = 0.05                   # 検査で見落とす欠点の割合（u＜0.05 なら見落とす）
CL_MEAN = 1.0                   # かたまり：1枚あたりのかたまりの数の平均
CL_EXTRA = 3.0                  # かたまり1つの欠点の数＝1＋（平均3のでたらめに起きる回数）
CL_SD = 40.0                    # かたまりの中心からのずれ（長さ・幅それぞれ、標準偏差40mm の左右対称の山）
PART_SIZES_CM = (10, 20, 30, 40, 50)

FIELD_EXPECTED = {   # 共通の場の確かめの値（KBRIEF_124.md と同じ。field_check() の既定の出力）
    "rand_n_first5": [3, 8, 2, 5, 2],
    "rand_first3_x": [168.065, 1230.31, 1690.763],
    "rand_first3_y": [67.306, 335.232, 180.388],
    "rand_first3_d": [25.084, 12.339, 10.987],
    "rand_total": 39424,
    "rand_mean_per_plate": 3.9424,
    "rand_clean_plate_pct": 2.06,
    "rand_mean_d": 10.017,
    "rand_missed_total": 2019,
    "clus_c_first5": [0, 0, 0, 1, 2],
    "clus_n_first5": [0, 0, 0, 3, 7],
    "clus_first3_x": [267.623, 256.295, 164.212],
    "clus_first3_y": [22.096, 13.129, 29.611],
    "clus_total": 39750,
    "clus_clusters": 9987,
    "clus_mean_per_plate": 3.975,
    "clus_clean_plate_pct": 36.92,
    "clus_missed_total": 1956,
    "rand_good_10cm_pct": 98.048,
    "clus_good_10cm_pct": 98.845,
    "rand_good_20cm_pct": 92.419,
    "clus_good_20cm_pct": 96.789,
    "rand_good_30cm_pct": 83.801,
    "clus_good_30cm_pct": 93.55,
    "rand_good_40cm_pct": 72.912,
    "clus_good_40cm_pct": 89.828,
    "rand_good_50cm_pct": 61.26,
    "clus_good_50cm_pct": 86.154,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _mirror(v, size):
    """板の外に出た位置を板の縁で折り返す（何度でも）"""
    t = np.mod(v, 2 * size)
    return np.where(t > size, 2 * size - t, t)


def make_field(seed=FIELD_SEED, plates=PLATES, mean_defects=MEAN_DEFECTS, cl_mean=CL_MEAN, cl_extra=CL_EXTRA, cl_sd=CL_SD):
    """共通の場を作る。乱数はこの順で引く（rng = default_rng(seed)）：
    でたらめ：①枚ごとの欠点の数 n（平均4、plates 個）②x（0〜2000 の一様、合計 N 個）③y（0〜1000 の一様、N 個）
              ④大きさ d＝2＋指数（平均8、N 個）⑤見落としの u（0〜1 の一様、N 個）
    かたまり：⑥枚ごとのかたまりの数 c（平均1、plates 個）⑦中心 cx（C 個）⑧中心 cy（C 個）
              ⑨かたまりごとの欠点の数 m＝1＋（平均3、C 個）⑩ずれ dx（標準偏差40、M 個）⑪ずれ dy（M 個）
              ⑫大きさ d（M 個）⑬見落としの u（M 個）
    欠点は板の番号の順、同じ板の中は引いた順に並ぶ。かたまりの欠点は板の縁で折り返して板の中に入れる。
    引数を変えると場面の確かめ用の場になる（引く順は同じ。種は場面の記事番号を使う）。"""
    rng = np.random.default_rng(seed)
    n = rng.poisson(mean_defects, plates)
    N = int(n.sum())
    x = rng.uniform(0.0, L_MM, N)
    y = rng.uniform(0.0, W_MM, N)
    d = SIZE_MIN + rng.exponential(SIZE_MEAN_ADD, N)
    u = rng.random(N)
    rand = {"plate": np.repeat(np.arange(plates), n), "x": x, "y": y, "d": d, "u": u, "n": n}

    c = rng.poisson(cl_mean, plates)
    C = int(c.sum())
    cx = rng.uniform(0.0, L_MM, C)
    cy = rng.uniform(0.0, W_MM, C)
    m = 1 + rng.poisson(cl_extra, C)
    M = int(m.sum())
    dx = rng.normal(0.0, cl_sd, M)
    dy = rng.normal(0.0, cl_sd, M)
    d2 = SIZE_MIN + rng.exponential(SIZE_MEAN_ADD, M)
    u2 = rng.random(M)
    cl_plate = np.repeat(np.arange(plates), c)
    cid = np.repeat(np.arange(C), m)
    clus = {"plate": cl_plate[cid], "x": _mirror(cx[cid] + dx, L_MM), "y": _mirror(cy[cid] + dy, W_MM),
            "d": d2, "u": u2, "n": np.bincount(cl_plate[cid], minlength=plates), "cluster": cid, "c": c}
    return {"rand": rand, "clus": clus}


def grid(a_cm):
    """a cm 角の決まったマス目：長さに nx 個・幅に ny 個、余りは両側に等分（真ん中に寄せる）。
    返り値：nx, ny, ox, oy（mm）、a（mm）"""
    a = a_cm * 10.0
    nx, ny = int(L_MM // a), int(W_MM // a)
    return nx, ny, (L_MM - nx * a) / 2, (W_MM - ny * a) / 2, a


def part_of_point(x, y, a_cm):
    """点としての欠点が入る部品の番号（板の中で 列×ny＋行、どの部品にも入らない余りは -1）。
    境ちょうどの点は大きいほうの部品に入れる（floor）。"""
    nx, ny, ox, oy, a = grid(a_cm)
    i = np.floor((np.asarray(x) - ox) / a).astype(np.int64)
    j = np.floor((np.asarray(y) - oy) / a).astype(np.int64)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    return np.where(ok, i * ny + j, -1)


def part_counts(f, a_cm, plates=PLATES, mask=None):
    """板×部品の欠点の数（点として数える）。mask で数える欠点を絞る（例：見つかった欠点だけ）。"""
    nx, ny, *_ = grid(a_cm)
    k = part_of_point(f["x"], f["y"], a_cm)
    ok = k >= 0 if mask is None else (k >= 0) & mask
    cnt = np.bincount(f["plate"][ok] * (nx * ny) + k[ok], minlength=plates * nx * ny)
    return cnt.reshape(plates, nx * ny)


def disk_part_counts(f, a_cm, plates=PLATES):
    """欠点を直径 d の円として、円が少しでもかかる部品をすべて数える（境にかかると両方の部品）。"""
    nx, ny, ox, oy, a = grid(a_cm)
    x, y, r, p = f["x"], f["y"], f["d"] / 2, f["plate"]
    cnt = np.zeros(plates * nx * ny, dtype=np.int64)
    i0 = np.floor((x - r - ox) / a).astype(np.int64); i1 = np.floor((x + r - ox) / a).astype(np.int64)
    j0 = np.floor((y - r - oy) / a).astype(np.int64); j1 = np.floor((y + r - oy) / a).astype(np.int64)
    span = int(max((i1 - i0).max(), (j1 - j0).max())) + 1
    for di in range(span):
        for dj in range(span):
            i, j = i0 + di, j0 + dj
            ok = (i <= i1) & (j <= j1) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            # 円の中心から部品（正方形）までのいちばん近い距離
            qx = np.clip(x, ox + i * a, ox + (i + 1) * a); qy = np.clip(y, oy + j * a, oy + (j + 1) * a)
            ok &= (x - qx) ** 2 + (y - qy) ** 2 < r ** 2
            np.add.at(cnt, p[ok] * (nx * ny) + i[ok] * ny + j[ok], 1)
    return cnt.reshape(plates, nx * ny)


def formula_good(lam_plate, a_cm):
    """でたらめに散らばるときの良品の割合（式）：exp(−1枚の平均×部品の面積÷板の面積)"""
    return float(np.exp(-lam_plate * (a_cm * 10.0) ** 2 / PLATE_AREA))


def field_check(field=None, raw=False):
    """共通の場の確かめの値。raw=True で丸める前の値、既定は四捨五入（round half up）した値
    （位置・大きさは mm で小数3桁、1枚あたりの平均は小数4桁、割合は % で小数3桁）。"""
    f = make_field() if field is None else field
    r, c = f["rand"], f["clus"]
    rh = (lambda v, nd: float(v)) if raw else round_half_up
    got = {
        "rand_n_first5": [int(v) for v in r["n"][:5]],
        "rand_first3_x": [rh(v, 3) for v in r["x"][:3]], "rand_first3_y": [rh(v, 3) for v in r["y"][:3]],
        "rand_first3_d": [rh(v, 3) for v in r["d"][:3]],
        "rand_total": int(r["n"].sum()), "rand_mean_per_plate": rh(r["n"].mean(), 4),
        "rand_clean_plate_pct": rh(100 * np.mean(r["n"] == 0), 3), "rand_mean_d": rh(r["d"].mean(), 3),
        "rand_missed_total": int((r["u"] < MISS_P).sum()),
        "clus_c_first5": [int(v) for v in c["c"][:5]], "clus_n_first5": [int(v) for v in c["n"][:5]],
        "clus_first3_x": [rh(v, 3) for v in c["x"][:3]], "clus_first3_y": [rh(v, 3) for v in c["y"][:3]],
        "clus_total": int(c["n"].sum()), "clus_clusters": int(c["c"].sum()),
        "clus_mean_per_plate": rh(c["n"].mean(), 4), "clus_clean_plate_pct": rh(100 * np.mean(c["n"] == 0), 3),
        "clus_missed_total": int((c["u"] < MISS_P).sum()),
    }
    for a in PART_SIZES_CM:
        got[f"rand_good_{a}cm_pct"] = rh(100 * np.mean(part_counts(r, a) == 0), 3)
        got[f"clus_good_{a}cm_pct"] = rh(100 * np.mean(part_counts(c, a) == 0), 3)
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    g = field_check()
    print(json.dumps(g, ensure_ascii=False))
    print(json.dumps(field_check(raw=True), ensure_ascii=False))
    print("all_equal", g == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
