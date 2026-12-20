"""共通：フォント・保存先・企画140の共通の場（場の種2469）"""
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



# ---------------- 企画140 共通の場（場の種2469） ----------------
# 架空の板金の部品。板を曲げて作る部品20種（記号 P01〜P20）。長さの単位は mm、角度は度。
# 曲げの角度＝平らな板から何度曲げるか（0度＝平ら、90度＝直角に立つ）。
# 外の寸法＝各辺の外側の面の線を延ばした交点（曲げの丸みを無視した角）どうしの長さ。
# 仕上がりの長さ＝外の寸法の合計。
FIELD_SEED = 2469
N_PARTS = 20
N_PIECES = 10000               # 1種あたり10,000個
MAX_BENDS = 8
T_LIST = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])   # 板の厚さの候補（P03〜P20）
R_LIST = np.array([1.0, 2.0, 4.0, 6.0])                      # 内側の丸みの候補（P03〜P20）
FLANGE_MIN, FLANGE_MAX = 20, 80     # 辺のまっすぐな部分の長さ s（整数 mm、両端を含む）。外の寸法 F = s + （隣の曲げの数）×(r+t)
THICK_SD = 0.01                # 板の厚さのばらつき：標準偏差1%（±3%＝標準偏差の3倍）
POS_SD = 0.2 / 3               # 曲げる位置のずれ：標準偏差0.2/3mm（±0.2mm＝標準偏差の3倍）
TOL = 0.5                      # 仕上がりの長さの許容差 ±0.5mm（20種とも）
K_INF, K_AMP, K_RATE = 0.5, 0.2, 0.5   # 長さの変わらない位置 k(r/t) = 0.5 − 0.2·exp(−0.5·r/t)

# 手で置く2種（P01・P02）。P03〜P20 は乱数で引く
P01 = dict(name="P01", t=2.0, r=2.0, ang=[90.0], F=[50.0, 50.0])
P02 = dict(name="P02", t=2.0, r=2.0, ang=[90.0] * 8,
           F=[40.0, 30.0, 40.0, 30.0, 40.0, 30.0, 40.0, 30.0, 40.0])   # 段々の形（上下に交互に曲げる）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_140.md の「共通の場の確かめの値」）
    "P03_spec": [6, 0.5, 2.0, [42.5, 67.0, 50.0, 25.0, 83.0, 80.0, 68.5]],
    "P20_spec": [5, 2.0, 6.0, [88.0, 93.0, 62.0, 60.0, 93.0, 76.0]], "bends_total": 99,
    "P01_ded": 3.6687, "P01_cut_true": 96.3313, "P02_cut_true": 290.6504,
    "P01_zt_first3": [0.3953, 0.9654, 0.0854], "P01_zp_piece1_first3": [-0.4885, 0.9028, -1.4776],
    "P02_piece1_total": 319.9494, "P02_piece1_last_flange": 39.9594, "P02_total_mean": 319.9961,
    "P02_total_sd": 0.2381, "P02_width_sd": 0.2209, "all_total_err_mean": -0.0003,
    "out_tol_by_part": [0, 372, 0, 3998, 0, 66, 90, 0, 0, 0, 4, 0, 0, 54, 1017, 432, 0, 0, 0, 7], "out_tol_total": 6040,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def k_true(r, t):
    """曲げても長さの変わらない位置（内側の面から測った、板の厚さに対する割合）。作成者が置いた式"""
    return K_INF - K_AMP * np.exp(-K_RATE * np.asarray(r, float) / np.asarray(t, float))


def arc_len(ang, r, t, k=None):
    """曲げた所の長さの変わらない線の弧の長さ（mm）＝ 角度(rad) × (r + k·t)。k を省くと k_true"""
    k = k_true(r, t) if k is None else k
    return np.deg2rad(ang) * (r + k * t)


def setback(ang, r, t):
    """外の寸法の角（外側の面の交点）から曲げの始まりまでの長さ ＝ tan(角度/2)×(r+t)"""
    return np.tan(np.deg2rad(ang) / 2) * (r + t)


def bend_ded(ang, r, t, k=None):
    """伸びの分（曲げ1か所で、外の寸法の合計から差し引く長さ）＝ 2×setback − 弧の長さ"""
    return 2 * setback(ang, r, t) - arc_len(ang, r, t, k)


def make_parts(rng):
    """部品20種。P01・P02 は手で置き、P03〜P20 を順に引く。1種ごとに：
    曲げの数 n＝rng.integers(1, 9)、厚さ t＝rng.choice(T_LIST)、内側の丸み r＝rng.choice(R_LIST)、
    辺のまっすぐな部分 s＝rng.integers(20, 81, size=n+1)（整数 mm）、外の寸法 F＝s＋（隣の曲げの数）×(r+t)
    （隣の曲げの数は両端の辺が1、間の辺が2。90度の曲げでは r+t が角から曲げの始まりまでの長さ）。角度は全部90度"""
    parts = [dict(P01), dict(P02)]
    for i in range(3, N_PARTS + 1):
        n = int(rng.integers(1, MAX_BENDS + 1))
        t = float(rng.choice(T_LIST)); r = float(rng.choice(R_LIST))
        s = rng.integers(FLANGE_MIN, FLANGE_MAX + 1, size=n + 1).astype(float)
        adj = np.full(n + 1, 2.0); adj[0] = adj[-1] = 1.0
        F = s + adj * (r + t)
        parts.append(dict(name=f"P{i:02d}", t=t, r=r, ang=[90.0] * n, F=list(F)))
    for p in parts:
        p["n"] = len(p["ang"]); p["tol"] = TOL
    return parts


def make_field(seed=FIELD_SEED, pieces=N_PIECES):
    """場を作る。乱数を引く順番（np.random.default_rng(seed)）：
    ① 部品 P03〜P20 の形（make_parts の順）
    ② P01 から P20 まで順に、1種ごとに：厚さの標準正規 pieces 個、続けて位置の標準正規 pieces×8 個（行が1個、列が1〜8か所目）
    返り値：parts（20個の dict）, zt (20, pieces), zp (20, pieces, 8)  ※ 標準正規のまま（mm にするのは finished で）"""
    rng = np.random.default_rng(seed)
    parts = make_parts(rng)
    zt = np.empty((N_PARTS, pieces)); zp = np.empty((N_PARTS, pieces, MAX_BENDS))
    for i in range(N_PARTS):
        zt[i] = rng.standard_normal(pieces)
        zp[i] = rng.standard_normal((pieces, MAX_BENDS))
    return parts, zt, zp


def cut_length(p, method="true", t=None, r=None, ang=None, k=None, ded=None):
    """切る長さ（曲げる前の板の長さ、mm）。
    method：'outer' 外の寸法の合計／'inner' 内の寸法の合計（ΣF − 2Σtan(角度/2)·t）／
            'middle' 外と内の真ん中（ΣF − Σtan(角度/2)·t）／'true' ΣF − Σ伸びの分（k_true）／
            'k' ΣF − Σ伸びの分（k を与えた値に固定）／'ded' ΣF − Σded（曲げ1か所ごとの伸びの分を与える。スカラーか n 個）"""
    t = p["t"] if t is None else t; r = p["r"] if r is None else r
    ang = np.asarray(p["ang"] if ang is None else ang, float)
    S = float(np.sum(p["F"]))
    tn = np.tan(np.deg2rad(ang) / 2)
    if method == "outer":
        return S
    if method == "inner":
        return S - float(np.sum(2 * tn * t))
    if method == "middle":
        return S - float(np.sum(tn * t))
    if method == "true":
        return S - float(np.sum(bend_ded(ang, r, t)))
    if method == "k":
        return S - float(np.sum(bend_ded(ang, r, t, k)))
    if method == "ded":
        return S - float(np.sum(np.broadcast_to(ded, ang.shape)))
    raise ValueError(method)


def finished(p, zt, zp, L=None, thick_sd=THICK_SD, pos_sd=POS_SD, ref="edge", ang=None):
    """仕上がりの辺の外の寸法（mm）を 1個ずつ出す。返り値 (pieces, n+1)。
    L：切る長さ（省くと 'true'）。厚さ t' = t×(1 + thick_sd×zt)（1個の中で全部の曲げに同じ）。
    曲げの位置：板の端から測った、曲げの真ん中の本当の位置
      x_i = Σ_{j<i} F_j − Σ_{m<i} D_m − D_i/2（D は呼びの厚さでの伸びの分）
    に、ずれを足す。ref='edge'（端を基準：i か所目のずれ = pos_sd×zp[:, i]）／
    ref='chain'（前の曲げを基準：ずれが順に足される = pos_sd×Σ_{m≤i} zp[:, m]）。
    切る長さの違いは最後の辺に出る。
      F'_0 = x'_1 + D'_1/2、F'_j = x'_{j+1} − x'_j + D'_j/2 + D'_{j+1}/2、F'_n = L − x'_n + D'_n/2
    （D' は実際の厚さ t' での伸びの分）。合計は L + ΣD'"""
    ang = np.asarray(p["ang"] if ang is None else ang, float)
    n = len(ang); F = np.asarray(p["F"], float)
    D = bend_ded(ang, p["r"], p["t"])
    L = cut_length(p, "true", ang=ang) if L is None else L
    x = np.array([F[:i + 1].sum() - D[:i].sum() - D[i] / 2 for i in range(n)])
    tp = p["t"] * (1 + thick_sd * zt)[:, None]
    Dp = bend_ded(ang[None, :], p["r"], tp)                      # (pieces, n)
    e = pos_sd * zp[:, :n]
    if ref == "chain":
        e = np.cumsum(e, axis=1)
    xp = x[None, :] + e
    out = np.empty((zt.shape[0], n + 1))
    out[:, 0] = xp[:, 0] + Dp[:, 0] / 2
    for j in range(1, n):
        out[:, j] = xp[:, j] - xp[:, j - 1] + Dp[:, j - 1] / 2 + Dp[:, j] / 2
    out[:, n] = L - xp[:, n - 1] + Dp[:, n - 1] / 2
    return out


def field_check(field=None):
    """共通の場の確かめの値（既定：切る長さ 'true'・厚さ±3%・位置±0.2mm・端を基準）"""
    parts, zt, zp = make_field() if field is None else field
    fin = [finished(p, zt[i], zp[i]) for i, p in enumerate(parts)]
    tot = [f.sum(axis=1) for f in fin]
    p2 = parts[1]
    width2 = fin[1][:, 0::2].sum(axis=1)
    out_n = [int((np.abs(tt - np.sum(p["F"])) > p["tol"]).sum()) for tt, p in zip(tot, parts)]
    got = {
        "P03_spec": [parts[2]["n"], parts[2]["t"], parts[2]["r"], [float(v) for v in parts[2]["F"]]],
        "P20_spec": [parts[19]["n"], parts[19]["t"], parts[19]["r"], [float(v) for v in parts[19]["F"]]],
        "bends_total": int(sum(p["n"] for p in parts)),
        "P01_ded": round_half_up(bend_ded(90.0, 2.0, 2.0), 4),
        "P01_cut_true": round_half_up(cut_length(parts[0]), 4),
        "P02_cut_true": round_half_up(cut_length(p2), 4),
        "P01_zt_first3": [round_half_up(v, 4) for v in zt[0, :3]],
        "P01_zp_piece1_first3": [round_half_up(v, 4) for v in zp[0, 0, :3]],
        "P02_piece1_total": round_half_up(tot[1][0], 4),
        "P02_piece1_last_flange": round_half_up(fin[1][0, -1], 4),
        "P02_total_mean": round_half_up(tot[1].mean(), 4),
        "P02_total_sd": round_half_up(tot[1].std(), 4),
        "P02_width_sd": round_half_up(width2.std(), 4),
        "all_total_err_mean": round_half_up(np.mean([(tt - np.sum(p["F"])).mean() for tt, p in zip(tot, parts)]), 4),
        "out_tol_by_part": out_n,
        "out_tol_total": int(sum(out_n)),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
