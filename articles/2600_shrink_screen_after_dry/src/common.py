"""共通：フォント・保存先・企画150の共通の場（場の種2589）"""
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

# ---------------- 企画150 共通の場（場の種2589） ----------------
# 架空の焼き物（型で作る部品）。型の寸法 M（mm）で作った物が、乾かすときに d、焼くときに f の割合で縮み、
# 仕上がり＝M×(1−d)×(1−f)。縦（長さを測る向き）と横で焼く縮みが違う（横が1ポイント多い）。
# 縮みのばらつき（標準偏差）は厚さ t（mm）で大きくなる：sd(t)＝0.002＋0.00025×t（乾かす・焼くの各段で同じ）。
FIELD_SEED = 2589
N_ITEMS = 10_000               # 物 10,000個
T_RANGE = (3.0, 20.0)          # 厚さ（mm、一様）
D_MEAN = 0.06                  # 乾かす縮み（縦・横とも）の平均 6%
F_MEAN = 0.10                  # 焼く縮み（縦）の平均 10%
DIR_DIFF = 0.01                # 焼く縮みの向きの差（横は縦より1ポイント多い）
SD_A, SD_B = 0.002, 0.00025    # 縮みの標準偏差＝SD_A＋SD_B×厚さ（3mm で0.275ポイント、20mm で0.7ポイント）
TARGET = 100.0                 # 仕上がりの狙い（mm）
TOL = 0.01                     # 許容差 ±1%（|仕上がり−狙い| ≤ 狙い×0.01 なら入る）
S_TOTAL = 1 - (1 - D_MEAN) * (1 - F_MEAN)       # 合わせた縮み 15.4%（縦、平均どうし）
MOLD = TARGET / ((1 - D_MEAN) * (1 - F_MEAN))   # 共通の場の型 118.2033…mm（縦、÷で戻す）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_150.md の「共通の場の確かめの値」）
    "t_first3": [11.8, 12.759, 12.173], "zd_first3": [-0.9445, -0.5517, -1.3241], "d_first3": [0.05532, 0.05714, 0.05332],
    "fx_first3": [0.10312, 0.10796, 0.09687], "fin_first3": [100.149, 99.417, 101.061], "t_mean": 11.559,
    "d_mean": 0.05998, "fx_mean": 0.1, "fy_mean": 0.10999, "fin_mean": 100.002, "fin_sd": 0.7793,
    "fin_y_mean": 98.893, "pass_x": 0.8127, "pass_y": 0.4352, "pass_both": 0.3575, "mold": 118.2033,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def sd_of(t, a=SD_A, b=SD_B):
    """厚さ t（mm）の物の縮みの標準偏差（割合）"""
    return a + b * np.asarray(t, dtype=float)


def make_field(seed=FIELD_SEED, n=N_ITEMS):
    """物 n 個を作る。乱数を引く順番（各 n 個ずつ、この順）：
    ① 厚さ t：一様 3〜20mm
    ② 乾かす縮みの振れ zd：標準正規（縦・横で同じ）
    ③ 焼く縮み（縦）の振れ zx：標準正規
    ④ 焼く縮み（横）の振れ zy：標準正規
    ⑤ 場面で使う一様の数 u：一様 0〜1（共通の場では使わない。場面6などで使う）
    返り値 dict（t, zd, zx, zy, u）"""
    rng = np.random.default_rng(seed)
    t = rng.uniform(*T_RANGE, n)
    zd = rng.standard_normal(n)
    zx = rng.standard_normal(n)
    zy = rng.standard_normal(n)
    u = rng.random(n)
    return {"t": t, "zd": zd, "zx": zx, "zy": zy, "u": u}


def shrink(P, d_mean=D_MEAN, f_mean=F_MEAN, dir_diff=DIR_DIFF, t=None, sd_scale=1.0, a=SD_A, b=SD_B):
    """1個ずつの縮む割合 (d, fx, fy) を返す。d＝d_mean＋sd(t)·zd、fx＝f_mean＋sd(t)·zx、fy＝f_mean＋dir_diff＋sd(t)·zy。
    t を数で与えると全部の物をその厚さにする（場面4）。sd_scale で標準偏差を何倍かにする"""
    tt = P["t"] if t is None else np.full_like(P["t"], float(t))
    s = sd_of(tt, a, b) * sd_scale
    d = d_mean + s * P["zd"]
    fx = f_mean + s * P["zx"]
    fy = f_mean + dir_diff + s * P["zy"]
    return d, fx, fy


def finish(mold, d, f):
    """仕上がり＝型×(1−d)×(1−f)"""
    return np.asarray(mold) * (1 - np.asarray(d)) * (1 - np.asarray(f))


def mold_div(target, s):
    """型＝仕上がり÷(1−縮む割合)（正しい戻し方）"""
    return target / (1 - s)


def mold_mul(target, s):
    """型＝仕上がり×(1＋縮む割合)（足して戻す読み違い）"""
    return target * (1 + s)


def pass_rate(fin, target=TARGET, tol=TOL, tol_abs=None):
    """許容差に入る割合：|仕上がり−狙い| ≤ 狙い×tol（tol_abs を与えると ≤ tol_abs mm）"""
    lim = target * tol if tol_abs is None else tol_abs
    return float(np.mean(np.abs(np.asarray(fin) - target) <= lim + 1e-12))


def field_check(field=None):
    """共通の場の確かめの値（型 118.2033mm・狙い100mm・許容差±1%）"""
    P = make_field() if field is None else field
    d, fx, fy = shrink(P)
    fin = finish(MOLD, d, fx)
    fin_y = finish(MOLD, d, fy)
    inx = np.abs(fin - TARGET) <= TARGET * TOL + 1e-12
    iny = np.abs(fin_y - TARGET) <= TARGET * TOL + 1e-12
    r = round_half_up
    return {
        "t_first3": [r(v, 3) for v in P["t"][:3]], "zd_first3": [r(v, 4) for v in P["zd"][:3]],
        "d_first3": [r(v, 5) for v in d[:3]], "fx_first3": [r(v, 5) for v in fx[:3]],
        "fin_first3": [r(v, 3) for v in fin[:3]], "t_mean": r(P["t"].mean(), 3), "d_mean": r(d.mean(), 5),
        "fx_mean": r(fx.mean(), 5), "fy_mean": r(fy.mean(), 5), "fin_mean": r(fin.mean(), 3),
        "fin_sd": r(fin.std(), 4), "fin_y_mean": r(fin_y.mean(), 3),
        "pass_x": r(inx.mean(), 4), "pass_y": r(iny.mean(), 4), "pass_both": r((inx & iny).mean(), 4),
        "mold": r(MOLD, 4),
    }


def field_raw(field=None):
    """確かめの値の丸める前の値"""
    P = make_field() if field is None else field
    d, fx, fy = shrink(P)
    fin = finish(MOLD, d, fx); fin_y = finish(MOLD, d, fy)
    inx = np.abs(fin - TARGET) <= TARGET * TOL + 1e-12
    iny = np.abs(fin_y - TARGET) <= TARGET * TOL + 1e-12
    return {"t_first3": P["t"][:3].tolist(), "zd_first3": P["zd"][:3].tolist(), "d_first3": d[:3].tolist(),
            "fx_first3": fx[:3].tolist(), "fin_first3": fin[:3].tolist(), "t_mean": P["t"].mean(),
            "d_mean": d.mean(), "fx_mean": fx.mean(), "fy_mean": fy.mean(), "fin_mean": fin.mean(),
            "fin_sd": fin.std(), "fin_y_mean": fin_y.mean(), "pass_x": inx.mean(), "pass_y": iny.mean(),
            "pass_both": (inx & iny).mean(), "mold": MOLD}


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
