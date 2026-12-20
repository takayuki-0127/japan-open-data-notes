"""共通：フォント・保存先・企画131の共通の場（場の種2361）"""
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


# ---------------- 企画131 共通の場 ----------------
FIELD_SEED = 2361
N_LOGS = 5000
DX = 0.01                      # 本当の体積：長さ方向に1cm（0.01m）ずつ刻み、刻みの真ん中の断面積×0.01m を足す

FIELD_EXPECTED = {
    "log1": {"L_m": 5.17311, "D0_cm": 22.03078, "taper_cm_per_m": 0.65415, "r": 1.42462, "d_small_cm": 18.6468,
             "d_mid_cm": 20.36722, "v_true_m3": 0.168772},
    "log2": {"L_m": 5.79391, "D0_cm": 31.27576, "taper_cm_per_m": 1.30423, "r": 1.4538, "d_small_cm": 23.71919,
             "d_mid_cm": 27.59509, "v_true_m3": 0.347866},
    "log3": {"L_m": 2.32622, "D0_cm": 42.11729, "taper_cm_per_m": 1.34424, "r": 1.64279, "d_small_cm": 38.99028,
             "d_mid_cm": 40.56034, "v_true_m3": 0.300686},
    "sum_true_m3": 2442.667, "mean_true_m3": 0.488533, "mean_L_m": 3.98505, "mean_D0_cm": 40.0067,
    "mean_d_small_cm": 36.02418, "sum_small_end_m3": 2193.541, "small_end_total_pct": -10.1989,
    "max_abs_slice_vs_formula_m3": 0.0,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, n=N_LOGS):
    """場：丸太 n 本。乱数はこの順に n 個ずつ引く（場の種2361）。
    L   長さ（m）            一様 2〜6
    D0  元の太さ（cm、皮の内側、断面と同じ面積の円の直径）  一様 20〜60
    t   1mあたり細くなる量（cm/m、元から細い方の端までの平均）  一様 0.5〜1.5
    r   形の曲がり（断面積が「仮の先の点」までの距離の r 乗に比例）  一様 1.2〜1.8
    e   断面の楕円の短い径÷長い径  一様 0.80〜1.00（場面4・5・10で使う。ほかは円とみなす）
    phi 1方向で測るときの向き（長い径からの角度、度）  一様 0〜180（場面4・10で使う）
    bark 皮の厚さ（cm、片側、長さ方向に一定）  一様 0.5〜1.5（場面8で使う）
    flare 元の膨らみの大きさ（元の端で太さが何割増えるか）  一様 0.10〜0.30（場面7で使う）
    lam  膨らみが減る長さ（m）  一様 0.3〜0.8（場面7で使う）
    sweep 曲がりの大きさ（cm/m、真ん中の片寄り÷長さ）  一様 0〜4（場面9で使う）"""
    rng = np.random.default_rng(seed)
    f = {}
    f["L"] = rng.uniform(2.0, 6.0, n)
    f["D0"] = rng.uniform(20.0, 60.0, n)
    f["t"] = rng.uniform(0.5, 1.5, n)
    f["r"] = rng.uniform(1.2, 1.8, n)
    f["e"] = rng.uniform(0.80, 1.00, n)
    f["phi"] = rng.uniform(0.0, 180.0, n)
    f["bark"] = rng.uniform(0.5, 1.5, n)
    f["flare"] = rng.uniform(0.10, 0.30, n)
    f["lam"] = rng.uniform(0.3, 0.8, n)
    f["sweep"] = rng.uniform(0.0, 4.0, n)
    return f


def tip_H(D0, t, r, L):
    """仮の先の点までの距離 H（m）：D(x)＝D0×((H−x)/H)^(r/2)、D(L)＝D0−t×L になるように決める"""
    q = ((D0 - t * L) / D0) ** (2.0 / r)
    return L / (1.0 - q)


def diam(D0, t, r, L, x, flare=None, lam=None):
    """元の端から x（m）の所の太さ（cm、皮の内側）。flare・lam を渡すと元の膨らみ（×(1＋flare×exp(−x/lam))）を掛ける。
    引数は同じ形の配列か、x だけ (n, k) にして D0 などを (n, 1) にする"""
    H = tip_H(D0, t, r, L)
    d = D0 * np.clip((H - x) / H, 0.0, None) ** (r / 2.0)
    if flare is not None:
        d = d * (1.0 + flare * np.exp(-x / lam))
    return d


def area_m2(d_cm):
    """円の断面積（㎡）"""
    return np.pi / 4.0 * (np.asarray(d_cm) / 100.0) ** 2


def cyl_m3(d_cm, length_m):
    """太さ d の円柱とみなした体積（m³）＝π/4×(d/100)²×長さ"""
    return area_m2(d_cm) * length_m


def true_volume(D0, t, r, L, x0=None, x1=None, flare=None, lam=None, dx=DX, chunk=500):
    """本当の体積（m³）：x0〜x1（既定は0〜L）を dx ずつ刻み、刻みの真ん中の断面積×刻みの長さを足す。
    端に dx に満たない刻みが残るときは、その長さと真ん中で足す"""
    D0, t, r, L = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (D0, t, r, L))
    n = len(D0)
    x0 = np.zeros(n) if x0 is None else np.broadcast_to(np.asarray(x0, dtype=float), (n,))
    x1 = L if x1 is None else np.broadcast_to(np.asarray(x1, dtype=float), (n,))
    fl = None if flare is None else np.broadcast_to(np.asarray(flare, dtype=float), (n,))
    lm = None if lam is None else np.broadcast_to(np.asarray(lam, dtype=float), (n,))
    out = np.empty(n)
    kmax = int(np.ceil((x1 - x0).max() / dx + 1e-9))
    j = np.arange(kmax)[None, :]
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        a, b = x0[sl][:, None], x1[sl][:, None]
        lo = a + j * dx
        hi = np.minimum(lo + dx, b)
        w = np.clip(hi - lo, 0.0, None)
        mid = (lo + hi) / 2.0
        d = diam(D0[sl][:, None], t[sl][:, None], r[sl][:, None], L[sl][:, None], np.minimum(mid, b),
                 None if fl is None else fl[sl][:, None], None if lm is None else lm[sl][:, None])
        out[sl] = (area_m2(d) * w).sum(axis=1)
    return out


def formula_volume(D0, t, r, L, x0=0.0, x1=None):
    """膨らみのない形の体積の式（m³）：∫ π/4×(D0/100)²×((H−x)/H)^r dx"""
    H = tip_H(D0, t, r, L)
    x1 = L if x1 is None else x1
    c = np.pi / 4.0 * (D0 / 100.0) ** 2 / H ** r
    return c * ((H - x0) ** (r + 1) - (H - x1) ** (r + 1)) / (r + 1)


def ellipse_axes(d_cm, e):
    """断面と同じ面積の円の直径 d と、短い径÷長い径 e から、長い径・短い径（cm）"""
    return d_cm / np.sqrt(e), d_cm * np.sqrt(e)


def caliper_width(d_cm, e, phi_deg):
    """楕円の断面を、長い径から phi 度の向きの物差しで挟んで測った幅（cm）＝√(長い径²cos²φ＋短い径²sin²φ)"""
    A, B = ellipse_axes(d_cm, e)
    p = np.deg2rad(phi_deg)
    return np.sqrt((A * np.cos(p)) ** 2 + (B * np.sin(p)) ** 2)


def chord_length(L, sweep_cm_per_m, k=400, iters=60):
    """曲がった丸太の両端の直線の距離（m）。軸は y＝h×sin(πu/C)（u は両端を結ぶ線の上の位置 0〜C、
    h＝sweep/100×L は真ん中の片寄り）、軸に沿った長さが L になる C を二分法で求める（軸の長さは k 区間の台形で足す）"""
    L = np.asarray(L, dtype=float); h = np.asarray(sweep_cm_per_m, dtype=float) / 100.0 * L
    u = (np.arange(k + 1) / k)[None, :]
    wts = np.full(k + 1, 1.0); wts[0] = wts[-1] = 0.5

    def arc(C):
        g = np.sqrt(1.0 + (h[:, None] * np.pi / C[:, None] * np.cos(np.pi * u)) ** 2)
        return C * (g * wts).sum(axis=1) / k

    lo, hi = np.maximum(L * 0.5, 1e-9), L.copy()
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        big = arc(mid) > L
        hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
    return (lo + hi) / 2.0


def field_check():
    """共通の場の確かめの値を出す（丸めは小数の桁まで round_half_up）"""
    f = make_field()
    L, D0, t, r = f["L"], f["D0"], f["t"], f["r"]
    ds = D0 - t * L
    dm = diam(D0, t, r, L, L / 2.0)
    v = true_volume(D0, t, r, L)
    vf = formula_volume(D0, t, r, L)
    se = cyl_m3(ds, L)
    got = {}
    for i in range(3):
        got[f"log{i + 1}"] = {"L_m": round_half_up(L[i], 5), "D0_cm": round_half_up(D0[i], 5),
                              "taper_cm_per_m": round_half_up(t[i], 5), "r": round_half_up(r[i], 5),
                              "d_small_cm": round_half_up(ds[i], 5), "d_mid_cm": round_half_up(dm[i], 5),
                              "v_true_m3": round_half_up(v[i], 6)}
    got.update(sum_true_m3=round_half_up(v.sum(), 3), mean_true_m3=round_half_up(v.mean(), 6),
               mean_L_m=round_half_up(L.mean(), 5), mean_D0_cm=round_half_up(D0.mean(), 5),
               mean_d_small_cm=round_half_up(ds.mean(), 5), sum_small_end_m3=round_half_up(se.sum(), 3),
               small_end_total_pct=round_half_up((se.sum() / v.sum() - 1) * 100, 4),
               max_abs_slice_vs_formula_m3=round_half_up(np.abs(v - vf).max(), 6))
    raw = {"sum_true_m3": float(v.sum()), "mean_true_m3": float(v.mean()), "mean_L_m": float(L.mean()),
           "mean_D0_cm": float(D0.mean()), "mean_d_small_cm": float(ds.mean()), "sum_small_end_m3": float(se.sum()),
           "small_end_total_pct": float((se.sum() / v.sum() - 1) * 100),
           "max_abs_slice_vs_formula_m3": float(np.abs(v - vf).max()),
           "log1_v_true_m3": float(v[0]), "log2_v_true_m3": float(v[1]), "log3_v_true_m3": float(v[2])}
    return got, raw


if __name__ == "__main__":
    import json
    got, raw = field_check()
    print(json.dumps(got, ensure_ascii=False, indent=1))
    print(json.dumps(raw, ensure_ascii=False, indent=1))
    print("一致" if got == FIELD_EXPECTED else "不一致")
