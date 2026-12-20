"""共通：フォント・保存先・企画135の共通の場（場の種2409）"""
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


# ---------------- 企画135 共通の場（場の種2409） ----------------
# 架空の建物の曲がり角と、運び入れる物（板と箱）5,000個。単位は m。
# 物は 長さ L・幅 w・厚さ t。平らに回すときは、床に映した形が L×w の長方形（厚さ t が上下）。
FIELD_SEED = 2409
N_OBJ = 5000
L_RANGE = (1.0, 4.0)           # 長さ（一様、cm に丸める）
W_RANGE = (0.3, 1.0)           # 幅（一様、cm に丸める）
T_RANGE = (0.05, 0.8)          # 厚さ（一様、cm に丸める）
A_IN = 1.0                     # 基準の曲がり角：入る通路の幅
B_OUT = 1.4                    # 基準の曲がり角：曲がった先の通路の幅
TURN = 90.0                    # 曲がる角度（度）。直角の角＝90。通路どうしの開きが120度の角＝60
CEIL = 2.4                     # 天井の高さ
DOOR_W, DOOR_H = 0.8, 2.0      # 扉の幅・高さ（場面11）
GAP2 = 4.0                     # 2つめの角までの間（場面10）
C_OUT2 = 0.9                   # 2つめの角の先の通路の幅（場面10。2つめの角は 1.4m → 0.9m）
ERR = 0.01                     # 測り違い・許容差の幅（±1cm）
STEP_DEG, FINE_DEG = 0.1, 0.001   # 向きを変える刻み（粗く0.1°、いちばん狭い向きの前後±0.1°を0.001°）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_135.md の「共通の場の確かめの値」）
    "first3_L": [1.32, 3.0, 2.41], "first3_w": [0.32, 0.91, 0.36], "first3_t": [0.07, 0.62, 0.7],
    "mean_L": 2.491, "mean_w": 0.65, "mean_t": 0.418,
    "stick_base_grid": 3.378297, "stick_base_formula": 3.378297,
    "lmax_first3": [2.73287, 1.51296, 2.65192],
    "pass_flat_n": 1760, "pass_tilt_n": 2993, "pass_flat_door_n": 1494,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def to_cm(x):
    """m の値を cm に丸める（四捨五入）"""
    return np.floor(np.asarray(x) * 100 + 0.5) / 100


def make_field(seed=FIELD_SEED, n=N_OBJ):
    """場を作る。乱数を引く順番（np.random.default_rng(seed)）：
    ① 長さ：一様乱数 n 個 → L = 1 + 3u ② 幅：一様乱数 n 個 → w = 0.3 + 0.7u ③ 厚さ：一様乱数 n 個 → t = 0.05 + 0.75u
    どれも cm に丸める（四捨五入）。返り値 L, w, t（各 (n,)、m）"""
    rng = np.random.default_rng(seed)
    out = []
    for lo, hi in (L_RANGE, W_RANGE, T_RANGE):
        out.append(to_cm(lo + (hi - lo) * rng.random(n)))
    return tuple(out)


def measure(x, rng, err=ERR):
    """測り違い：本当の値に ±err の一様な違いを足す（丸めない）"""
    x = np.asarray(x, dtype=float)
    return x + rng.uniform(-err, err, x.shape)


def stick_formula(a, b):
    """直角の角を平らに回せる細い棒の長さの上限（式）：(a^(2/3)+b^(2/3))^(3/2)"""
    return (a ** (2 / 3) + b ** (2 / 3)) ** 1.5


def env(theta_deg, a, b, w, turn=TURN):
    """向き θ（入る通路の向きから測った度、0〜turn）で、内側の角に長い辺を当てたとき置ける最も長い長さ：
    (a − w cos θ)/sin θ + (b − w cos(turn−θ))/sin(turn−θ)"""
    th = np.radians(theta_deg); ph = np.radians(turn) - th
    return (a - w * np.cos(th)) / np.sin(th) + (b - w * np.cos(ph)) / np.sin(ph)


def lmax(a, b, w, turn=TURN, step=STEP_DEG, fine=FINE_DEG, return_theta=False):
    """幅 w の物を平らに回して角を通せる長さの上限（m）。
    向きを step 度刻みで変えて env のいちばん小さい所を探し、その前後 ±step を fine 度刻みで見直す。
    a・b・w は配列でもよい（形をそろえる）。w が min(a, b) を超えると 0。"""
    a, b, w = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float), np.asarray(w, float))
    shp = a.shape
    a, b, w = a.ravel(), b.ravel(), w.ravel()
    th = np.arange(step, turn - step / 2, step)
    df = np.arange(-step, step + fine / 2, fine)
    out = np.empty(a.size); tout = np.empty(a.size)
    for s in range(0, a.size, 4000):
        aa, bb, ww = a[s:s + 4000, None], b[s:s + 4000, None], w[s:s + 4000, None]
        e = env(th[None, :], aa, bb, ww, turn)
        i = e.argmin(axis=1)
        t2 = np.clip(th[i][:, None] + df[None, :], fine, turn - fine)
        e2 = env(t2, aa, bb, ww, turn)
        j = e2.argmin(axis=1)
        out[s:s + 4000] = e2[np.arange(len(j)), j]
        tout[s:s + 4000] = t2[np.arange(len(j)), j]
    bad = w > np.minimum(a, b)
    out[bad] = 0.0; tout[bad] = np.nan
    if return_theta:
        return out.reshape(shp), tout.reshape(shp)
    return out.reshape(shp)


def foot_tilt(L, cv, ceil=CEIL):
    """長さの向きを上へ傾けたとき、床に映した長さのいちばん短い値（m）。
    上下の面に入る短い辺 cv（平らなら厚さ t）。傾き φ で 高さ L sinφ + cv cosφ ≤ ceil、床に映した長さ L cosφ + cv sinφ。
    天井に当たらない最も大きい φ と φ=0 の短い方（その間では短くならない）。L と cv の両方が ceil を超えると nan"""
    L, cv = np.broadcast_arrays(np.asarray(L, float), np.asarray(cv, float))
    D = np.hypot(L, cv); al = np.arctan2(cv, L)
    with np.errstate(invalid="ignore"):
        phi = np.where(D <= ceil, np.pi / 2, np.arcsin(np.minimum(ceil / D, 1.0)) - al)
    p = np.where(D <= ceil, cv, L * np.cos(phi) + cv * np.sin(phi))
    p = np.minimum(p, L)
    return np.where(cv > ceil, np.nan, p)


def pass_flat(L, w, a=A_IN, b=B_OUT, turn=TURN):
    """平らに回して通れるか（床に映した形 L×w）"""
    return np.asarray(L) <= lmax(a, b, w, turn)


def pass_tilt(L, w, t, a=A_IN, b=B_OUT, turn=TURN, ceil=CEIL):
    """幅 w を横に保ったまま、長さの向きを天井まで傾けてよいとき通れるか（床に映した形 P×w）"""
    return foot_tilt(L, t, ceil) <= lmax(a, b, w, turn)


def pass_door(w, door=DOOR_W):
    """平らのまま扉をまっすぐ通れるか（幅 w ≤ 扉の幅。厚さは扉の高さ2.0m より必ず低い）"""
    return np.asarray(w) <= door


def field_check(field=None):
    """共通の場の確かめの値（基準の角：入る1.0m・先1.4m・直角、天井2.4m）"""
    L, w, t = make_field() if field is None else field
    lm = lmax(A_IN, B_OUT, w)
    pf = L <= lm
    got = {
        "first3_L": [float(v) for v in L[:3]], "first3_w": [float(v) for v in w[:3]], "first3_t": [float(v) for v in t[:3]],
        "mean_L": round_half_up(L.mean(), 3), "mean_w": round_half_up(w.mean(), 3), "mean_t": round_half_up(t.mean(), 3),
        "stick_base_grid": round_half_up(float(lmax(A_IN, B_OUT, 0.0)), 6),
        "stick_base_formula": round_half_up(stick_formula(A_IN, B_OUT), 6),
        "lmax_first3": [round_half_up(v, 5) for v in lm[:3]],
        "pass_flat_n": int(pf.sum()),
        "pass_tilt_n": int(pass_tilt(L, w, t).sum()),
        "pass_flat_door_n": int((pf & pass_door(w)).sum()),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
