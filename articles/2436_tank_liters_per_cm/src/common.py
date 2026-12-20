"""共通：フォント・保存先・企画137の共通の場（場の種2433）"""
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


# ---------------- 企画137 共通の場（場の種2433） ----------------
# 架空の容器と水などの液。長さは m、量は m³ で計算し、表に出すときは L（×1,000）にする。
FIELD_SEED = 2433
# 寝かせた円い槽（両端が平ら）：既定
D_TANK = 2.0                   # 直径 m
L_TANK = 6.0                   # 長さ m（円い柱の部分）
# 両端が丸い槽（場面8）：両端に、深さ0.5m の半分の回転だ円体（断面は直径2m の円）を1つずつ付ける
HEAD_DEPTH = 0.5
# 口が上に広がる円すいの器（場面5）：底が平らで、底の半径0.2m・口の半径0.6m・高さ1.0m
CONE_R0, CONE_R1, CONE_H = 0.2, 0.6, 1.0
# 底の丸い槽（場面12）：立てた円い槽、半径1.0m、底は深さ0.3m の球の一部（その上に高さ3.0m の円い柱）
DOME_R, DOME_A, DOME_HC = 1.0, 0.3, 3.0
READ_STEP = 0.01               # 高さの読みの刻み 1cm（四捨五入で読む）
FINE_DH = 1e-4                 # 細かく刻んだ足し算の刻み 0.1mm（真ん中の幅で足す）
# 使う量（場面9・10）：毎日 200＋40z L（z は標準正規、0 未満は0）。満杯から始め、毎朝読む
USE_MEAN, USE_SD = 200.0, 40.0
RUNS, DAYS = 1000, 120

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_137.md の「共通の場の確かめの値」）
    "full_L": 18849.556, "frac_h05_pct": 19.55, "frac_h05_fine_pct": 19.55,
    "per_cm_bottom_L": 11.297, "per_cm_middle_L": 119.999, "cone_full_L": 544.543,
    "dome_full_L": 9910.154, "run1_use_first3": [156.6, 186.348, 204.927], "use_mean": 199.829,
    "run1_h_day1to3": [1.942013, 1.901806, 1.8653], "run1_read_day1to3": [1.94, 1.9, 1.87], "run1_empty_day": 93,
    "empty_day_mean": 94.867, "empty_days_cont_mean": 94.35,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def read_cm(h):
    """高さの読み：1cm 刻みに四捨五入（m で返す）。9桁で丸めてから 0.5 を足して切り捨てる"""
    return np.floor(np.round(np.asarray(h, dtype=float) * 100, 9) + 0.5) / 100


# ---- 寝かせた円い槽 ----
def seg_area(h, D=D_TANK):
    """直径 D の円の、底から高さ h までの断面積（m²）。式どおり"""
    R = D / 2
    h = np.clip(np.asarray(h, dtype=float), 0, D)
    return R * R * np.arccos((R - h) / R) - (R - h) * np.sqrt(np.maximum(2 * R * h - h * h, 0))


def width(y, D=D_TANK):
    """高さ y での液の面の幅（m）"""
    y = np.asarray(y, dtype=float)
    return 2 * np.sqrt(np.maximum(y * (D - y), 0))


def vol_hcyl(h, D=D_TANK, L=L_TANK):
    """両端が平らな寝かせた円い槽の量（m³）：断面積×長さ（式どおり）"""
    return L * seg_area(h, D)


def vol_hcyl_fine(h, D=D_TANK, L=L_TANK, dh=FINE_DH):
    """細かく刻んだ足し算：0〜h を dh ずつに切り、各切れの真ん中の幅×dh×長さを足す（h は1つの値）"""
    n = int(np.floor(h / dh + 1e-9))
    y = (np.arange(n) + 0.5) * dh
    v = width(y, D).sum() * dh
    rest = h - n * dh
    if rest > 1e-12:
        v += width(n * dh + rest / 2, D) * rest
    return L * float(v)


def h_from_vol(V, D=D_TANK, L=L_TANK, iters=60):
    """量（m³）から高さ（m）を出す（2つに分けて狭める）。V は配列可"""
    V = np.asarray(V, dtype=float)
    lo = np.zeros_like(V); hi = np.full_like(V, D)
    for _ in range(iters):
        mid = (lo + hi) / 2
        m = vol_hcyl(mid, D, L) < V
        lo = np.where(m, mid, lo); hi = np.where(m, hi, mid)
    return (lo + hi) / 2


def vol_trap(h, D=D_TANK, L=L_TANK, step=0.1):
    """断面を高さ step ごとの台形で足した量（m³）。step の倍数の高さの幅を直線で結んで足す"""
    h = float(h)
    n = int(np.floor(h / step + 1e-9))
    ys = np.arange(n + 1) * step
    a = float(((width(ys[:-1], D) + width(ys[1:], D)) / 2 * step).sum()) if n > 0 else 0.0
    rest = h - n * step
    if rest > 1e-12:
        y0 = n * step; w0 = float(width(y0, D)); w1 = float(width(min(y0 + step, D), D))
        wr = w0 + (w1 - w0) * rest / step
        a += (w0 + wr) / 2 * rest
    return L * a


def vol_heads(h, D=D_TANK, c=HEAD_DEPTH):
    """両端の丸い所2つ分の量（m³）：2つ合わせると半径 R・R・c の回転だ円体なので、球の一部の量×c/R"""
    R = D / 2
    h = np.clip(np.asarray(h, dtype=float), 0, D)
    return (c / R) * np.pi * h * h * (3 * R - h) / 3


def vol_hcyl_heads(h, D=D_TANK, L=L_TANK, c=HEAD_DEPTH):
    return vol_hcyl(h, D, L) + vol_heads(h, D, c)


def vol_tilt(h_mid, deg, D=D_TANK, L=L_TANK, n=6000):
    """長さの向きに deg 度傾いた槽の量（m³）。h_mid は真ん中で軸に直角に測った液の深さ。
    液の面は水平なので、真ん中から x（m、低い端の向きを＋）の所の深さは h_mid＋x·tan(deg)（作りどおり）。
    長さを n 切れに分け、各切れの真ん中の深さの断面積×切れの長さを足す"""
    x = (np.arange(n) + 0.5) / n * L - L / 2
    return float(seg_area(h_mid + x * np.tan(np.radians(deg)), D).sum() * L / n)


def depth_at(h_mid, x, deg):
    """真ん中から x（m、低い端を＋）の所の液の深さ（m）"""
    return h_mid + x * np.tan(np.radians(deg))


# ---- 円すいの器・底の丸い槽 ----
def vol_cone(h, r0=CONE_R0, r1=CONE_R1, H=CONE_H):
    """口が上に広がる円すいの器（底が平ら）の、底から高さ h までの量（m³）。式どおり"""
    h = np.clip(np.asarray(h, dtype=float), 0, H)
    r = r0 + (r1 - r0) * h / H
    return np.pi * h * (r0 * r0 + r0 * r + r * r) / 3


def vol_dome(h, R=DOME_R, a=DOME_A, Hc=DOME_HC):
    """底の丸い槽の、いちばん低い所から高さ h までの量（m³）。球の半径 S＝(R²＋a²)/(2a)。式どおり"""
    h = np.clip(np.asarray(h, dtype=float), 0, a + Hc)
    S = (R * R + a * a) / (2 * a)
    hc = np.minimum(h, a)
    cap = np.pi * hc * hc * (S - hc / 3)
    return cap + np.pi * R * R * np.maximum(h - a, 0)


def vol_dome_flat(h, R=DOME_R):
    """底の丸い槽を、平らな底の円い柱として読んだ量（m³）"""
    return np.pi * R * R * np.asarray(h, dtype=float)


# ---- 使う量の場 ----
def make_field(seed=FIELD_SEED, runs=RUNS, days=DAYS):
    """使う量の場を作る。乱数を引く順番：1回目から順に、回ごとに標準正規を days 個（1日目から順）。
    1日の使う量＝max(200＋40z, 0) L。返り値 use (runs, days)（L）"""
    rng = np.random.default_rng(seed)
    use = np.empty((runs, days))
    for r in range(runs):
        use[r] = np.maximum(USE_MEAN + USE_SD * rng.standard_normal(days), 0.0)
    return use


def simulate_levels(use, D=D_TANK, L=L_TANK):
    """満杯から使う。朝 t（t＝0 が満杯の朝、t 日分使ったあとの朝）の量 V（L、0 で止める）と高さ h（m）。
    空になる日 empty_day：使った量の合計が初めて満杯の量以上になる日（1始まり、その日のうちに空になる）。
    empty_cont：満杯から空になるまでの日数を、空になる日の途中まで割合で数えたもの（日）"""
    full = vol_hcyl(D, D, L) * 1000
    cum = np.concatenate([np.zeros((len(use), 1)), np.cumsum(use, axis=1)], axis=1)
    V = np.maximum(full - cum, 0.0)
    if (cum[:, -1] < full).any():
        raise RuntimeError("日数が足りない")
    empty_day = np.argmax(cum >= full, axis=1)          # cum の列 t は t 日目まで → そのまま1始まりの日
    before = V[np.arange(len(use)), empty_day - 1]
    empty_cont = (empty_day - 1) + before / use[np.arange(len(use)), empty_day - 1]
    h = h_from_vol(V / 1000, D, L)
    return {"V": V, "h": h, "empty_day": empty_day, "empty_cont": empty_cont, "full_L": full}


def field_check(use=None):
    """共通の場の確かめの値"""
    use = make_field() if use is None else use
    s = simulate_levels(use)
    full = vol_hcyl(D_TANK) * 1000
    got = {
        "full_L": round_half_up(full, 3),
        "frac_h05_pct": round_half_up(vol_hcyl(0.5) / vol_hcyl(D_TANK) * 100, 3),
        "frac_h05_fine_pct": round_half_up(vol_hcyl_fine(0.5) / vol_hcyl(D_TANK) * 100, 3),
        "per_cm_bottom_L": round_half_up(vol_hcyl(0.01) * 1000, 3),
        "per_cm_middle_L": round_half_up((vol_hcyl(1.005) - vol_hcyl(0.995)) * 1000, 3),
        "cone_full_L": round_half_up(vol_cone(CONE_H) * 1000, 3),
        "dome_full_L": round_half_up(vol_dome(DOME_A + DOME_HC) * 1000, 3),
        "run1_use_first3": [round_half_up(v, 3) for v in use[0, :3]],
        "use_mean": round_half_up(use.mean(), 3),
        "run1_h_day1to3": [round_half_up(v, 6) for v in s["h"][0, 1:4]],
        "run1_read_day1to3": [round_half_up(v, 2) for v in read_cm(s["h"][0, 1:4])],
        "run1_empty_day": int(s["empty_day"][0]),
        "empty_day_mean": round_half_up(s["empty_day"].mean(), 3),
        "empty_days_cont_mean": round_half_up(s["empty_cont"].mean(), 3),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
