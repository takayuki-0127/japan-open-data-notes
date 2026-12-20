"""共通：フォント・保存先・企画134の共通の場（場の種2397）"""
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


# ---------------- 企画134 共通の場（場の種2397） ----------------
# 架空の巻き物（紙・フィルム・電線など。記号 R0001〜R1000）を芯に巻く。長さの単位は mm（長さの結果は m でも書く）。
# 巻きは「同心の輪を1巻きずつ重ねる」作り：i 巻き目（1始まり）の送り（1巻きで増える半径）を p_i とすると
#   r_i = r_{i-1} + p_i、 i 巻き目の長さ = 2π(r_{i-1} + p_i/2)（その巻きの厚さの真ん中の周）。r_0 = 芯の半径。
# 送り p_i = t ×(1 + a)×(1 + 0.03 z_i)：t は1枚の厚さ、a は巻きの締まりのすき間（巻き物ごとに一様）、z_i は標準正規。
# 巻き終わり：r_i が目標の外の半径以上になった最初の巻きで止める（端の半端な巻きはない）。
FIELD_SEED = 2397
N_ROLLS = 1000
CORE_MIN, CORE_MAX = 30, 150        # 芯の直径（mm、整数、一様）
OUTER_MIN, OUTER_MAX = 100, 600     # 目標の外の直径（mm、一様。芯＋20mm より小さくならないよう下限を max(100, 芯＋20)）
T_MIN, T_MAX = 0.05, 2.0            # 1枚の厚さ（mm、対数で一様）
AIR_MIN, AIR_MAX = 0.0, 0.04        # 巻きの締まりのすき間 a（巻き物ごと、一様）
WRAP_SD = 0.03                      # 巻きごとの送りのばらつき（相対、標準偏差）
W_MAX = 6000                        # 1,000巻で引く巻きごとの乱数の数（いちばん多い巻きでも5,700巻きほど）
READ_STEP = 1.0                     # 外の直径の読みの刻み（mm。四捨五入で読む）
# 決まった巻き（場面1〜7・10・12 のもと）
STD_CORE, STD_OUTER, STD_T, STD_AIR = 76.0, 300.0, 0.1, 0.02
STD_W = 1200                        # 決まった巻きの巻きごとの乱数の数（0.1mm で約1,100巻き）

FIELD_EXPECTED = {                  # field_check() の値（KBRIEF_134.md の「共通の場の確かめの値」）
    "core_first3": [67.0, 75.0, 79.0], "outer_target_first3": [245.062, 520.817, 570.523],
    "t_first3": [0.7285, 0.5558, 0.9042], "air_first3": [0.0251, 0.0383, 0.0092],
    "z_R0001_first3": [-0.5133, -0.0927, 1.3134], "N_first3": [120, 386, 269],
    "D_first3": [246.284, 521.584, 570.69], "L_m_first3": [59.065, 361.582, 274.444], "N_max": 5210,
    "mean_core": 91.07, "mean_D": 364.025, "mean_t": 0.5492, "mean_air": 0.01995,
    "sum_L_m": 557894.508, "sum_est_m": 568783.465, "mean_est_over_pct": 2.021,
    "std_N": 1099, "std_D": 300.0974, "std_L_m": 649.666, "std_est_m": 661.494,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def read_mm(D, step=READ_STEP):
    """外の直径の読み：step 刻みに四捨五入（round half up）"""
    return step * np.floor(np.asarray(D, dtype=float) / step + 0.5)


def est_len(D, core, t):
    """輪の面積÷厚さの見込み（mm）：π(D²−d²)/4 ÷ t"""
    D = np.asarray(D, dtype=float); core = np.asarray(core, dtype=float)
    return np.pi * (D ** 2 - core ** 2) / 4.0 / np.asarray(t, dtype=float)


def make_field(seed=FIELD_SEED, n=N_ROLLS, w_max=W_MAX, std_w=STD_W):
    """場を作る。乱数を引く順番（np.random.default_rng(seed)）：
    ① 芯の直径 core：rng.integers(30, 151, n)
    ② 目標の外の直径の一様乱数 u：rng.random(n) → outer = lo + u×(600 − lo)、lo = max(100, core + 20)
    ③ 1枚の厚さ t：exp(rng.uniform(log 0.05, log 2, n))
    ④ すき間 a：rng.uniform(0, 0.04, n)
    ⑤ 1,000巻の巻きごとの標準正規 z：rng.standard_normal((n, w_max))（行が巻き物、列が巻きの番号 0始まり）
    ⑥ 決まった巻きの巻きごとの標準正規 z_std：rng.standard_normal(std_w)
    返り値 dict：core, outer, t, air (n,), z (n, w_max), z_std (std_w,)"""
    rng = np.random.default_rng(seed)
    core = rng.integers(CORE_MIN, CORE_MAX + 1, n).astype(float)
    u = rng.random(n)
    lo = np.maximum(OUTER_MIN, core + 20)
    outer = lo + u * (OUTER_MAX - lo)
    t = np.exp(rng.uniform(np.log(T_MIN), np.log(T_MAX), n))
    air = rng.uniform(AIR_MIN, AIR_MAX, n)
    z = rng.standard_normal((n, w_max))
    z_std = rng.standard_normal(std_w)
    return dict(core=core, outer=outer, t=t, air=air, z=z, z_std=z_std)


def wind(core, outer, pitch):
    """巻く（まとめて）。core, outer: (n,)、pitch: (n, w) 巻きごとの送り（mm）。
    返り値 dict：N 巻きの数 (n,)、D 本当の外の直径 (n,)、L 本当の長さ mm (n,)、
    r 巻きごとの外の半径 (n, w)（N 巻きより先も入っている。使うのは :N）、seg 巻きごとの長さ (n, w)"""
    core = np.atleast_1d(np.asarray(core, float)); outer = np.atleast_1d(np.asarray(outer, float))
    pitch = np.atleast_2d(np.asarray(pitch, float))
    r0 = core[:, None] / 2.0
    r = r0 + np.cumsum(pitch, axis=1)
    reach = r >= outer[:, None] / 2.0
    if not reach[:, -1].all():
        raise RuntimeError("巻きごとの乱数が足りない（w を増やす）")
    N = reach.argmax(axis=1) + 1
    rprev = np.concatenate([r0, r[:, :-1]], axis=1)
    seg = 2 * np.pi * (rprev + pitch / 2.0)
    mask = np.arange(pitch.shape[1])[None, :] < N[:, None]
    L = (seg * mask).sum(axis=1)
    D = 2 * r[np.arange(len(N)), N - 1]
    return dict(N=N, D=D, L=L, r=r, seg=seg)


def field_rolls(field=None):
    """共通の場の1,000巻を巻く（送り p = t(1+a)(1+0.03z)）"""
    f = make_field() if field is None else field
    p = f["t"][:, None] * (1 + f["air"][:, None]) * (1 + WRAP_SD * f["z"])
    return wind(f["core"], f["outer"], p)


def std_roll(field=None, core=STD_CORE, outer=STD_OUTER, t=STD_T, air=STD_AIR, loose=0.0, z=None, wrap_sd=WRAP_SD):
    """決まった巻き（既定：芯76mm・外300mm・厚さ0.1mm・すき間2%、巻きごとのばらつきは z_std）を1巻き作る。
    loose：外ほどゆるい巻き。i 巻き目の送りに (1 + loose ×(r_{i-1} − r0)/(R − r0)) を掛ける（R＝目標の外の半径）。
    いちばん外で送りが (1+loose) 倍になる。0 なら一様。
    返り値 dict（wind と同じ。ただし配列は1巻き分に直してある）"""
    if z is None:
        f = make_field() if field is None else field
        z = f["z_std"]
    z = np.asarray(z, float)
    base = t * (1 + air) * (1 + wrap_sd * z)
    r0, R = core / 2.0, outer / 2.0
    if loose == 0.0:
        w = wind([core], [outer], base[None, :])
        return {k: (v[0] if np.ndim(v) else v) for k, v in w.items()}
    # 外ほどゆるい：1巻きずつ進める
    p = np.empty_like(base); r = r0
    for i in range(len(base)):
        p[i] = base[i] * (1 + loose * (r - r0) / (R - r0))
        r += p[i]
        if r >= R:
            p[i + 1:] = base[i + 1:]
            break
    w = wind([core], [outer], p[None, :])
    return {k: (v[0] if np.ndim(v) else v) for k, v in w.items()}


def remaining_at(roll, D_now):
    """使いかけ：外から1巻きずつほどき、外の直径が D_now 以下になったときに残っている長さ（mm）。
    roll は std_roll() の返り値。残りの巻き＝外の直径（2r_i）が D_now 以下の巻き（i ≤ N）"""
    N = roll["N"]; r = roll["r"][:N]; seg = roll["seg"][:N]
    keep = 2 * r <= D_now
    return seg[keep].sum()


def field_check(field=None):
    """共通の場の確かめの値"""
    f = make_field() if field is None else field
    w = field_rolls(f)
    Dr = read_mm(w["D"])
    est = est_len(Dr, f["core"], f["t"])
    s = std_roll(f)
    s_est = est_len(read_mm(s["D"]), STD_CORE, STD_T)
    got = {
        "core_first3": [float(v) for v in f["core"][:3]],
        "outer_target_first3": [round_half_up(v, 3) for v in f["outer"][:3]],
        "t_first3": [round_half_up(v, 4) for v in f["t"][:3]],
        "air_first3": [round_half_up(v, 4) for v in f["air"][:3]],
        "z_R0001_first3": [round_half_up(v, 4) for v in f["z"][0, :3]],
        "N_first3": [int(v) for v in w["N"][:3]],
        "D_first3": [round_half_up(v, 3) for v in w["D"][:3]],
        "L_m_first3": [round_half_up(v / 1000, 3) for v in w["L"][:3]],
        "N_max": int(w["N"].max()),
        "mean_core": round_half_up(f["core"].mean(), 3),
        "mean_D": round_half_up(w["D"].mean(), 3),
        "mean_t": round_half_up(f["t"].mean(), 4),
        "mean_air": round_half_up(f["air"].mean(), 5),
        "sum_L_m": round_half_up(w["L"].sum() / 1000, 3),
        "sum_est_m": round_half_up(est.sum() / 1000, 3),
        "mean_est_over_pct": round_half_up((est / w["L"] - 1).mean() * 100, 3),
        "std_N": int(s["N"]), "std_D": round_half_up(s["D"], 4),
        "std_L_m": round_half_up(s["L"] / 1000, 3), "std_est_m": round_half_up(s_est / 1000, 3),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
