"""共通：フォント・保存先・企画129の共通の場（場の種2337）"""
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


# ---------------- 企画129 共通の場 ----------------
FIELD_SEED = 2337
N = 100_000                    # 1回の選別＝10万個
DAYS = 10                      # 10日×1日1万個（i 番目の個は i//10000 日目、日の中は選別に流れた順）
PER_DAY = N // DAYS
MEAN_G, SD_G = 250.0, 35.0     # 本当の重さ：平均250g・ばらつき35g（左右対称の山の形）
DAY_SD = 0.0                   # 日ごとの平均の動き（既定0g。場面8で10g）
ERR_SD = 3.0                   # 測りの誤差のばらつき（既定3g、場面で8g）
BIAS = 0.0                     # 測りの癖（既定0g、場面3で+2g）
EDGES_G = (200, 240, 280, 320) # 等級の境（g）。境ちょうどは上の等級（「以上」）
EDGES_T = np.array(EDGES_G, dtype=np.int64) * 10   # 0.1g単位
GRADE_NAMES = ("等級1（200g未満）", "等級2（200〜240g）", "等級3（240〜280g）", "等級4（280〜320g）", "等級5（320g以上）")
BOX = 20                       # 1箱に同じ等級（測った等級）20個

FIELD_EXPECTED = {   # 共通の場の確かめの値（小数は四捨五入。丸める前の値は KBRIEF_129.md）
    "first3_true_g": [199.007, 291.036, 265.656], "first3_meas_t": [1985, 2922, 2613], "first3_meas2_t": [1957, 2885, 2692],
    "mean_true_g": 250.14, "sd_true_g": 35.031, "mean_meas_g": 250.082, "sd_meas_g": 35.164,
    "n_true_by_grade": [7557, 31058, 41717, 17337, 2331], "n_meas_by_grade": [7615, 31042, 41586, 17425, 2332],
    "n_wrong_3g": 5842, "n_wrong_8g": 15615, "n_wrong_bias2": 7117, "n_meas_by_grade_bias2": [6846, 29680, 42114, 18662, 2698],
    "n_wrong_avg2": 4174, "boxes_by_grade": [380, 1552, 2079, 871, 116], "mixed_boxes_by_grade": [292, 1058, 1384, 661, 97],
    "zd": [-0.807806, 0.602074, -2.710561, -1.977824, 0.745373, 0.085746, -1.061154, -2.917569, -0.478504, 0.683717],
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def draw_field(rng):
    """1回分の場を引く。引く順番：zd（日10個）→ z（10万）→ e1（10万）→ e2（10万）、どれも標準正規"""
    zd = rng.standard_normal(DAYS)
    z = rng.standard_normal(N)
    e1 = rng.standard_normal(N)
    e2 = rng.standard_normal(N)
    return zd, z, e1, e2


def make_field(seed=FIELD_SEED):
    """共通の場（場の種2337）"""
    return draw_field(np.random.default_rng(seed))


def iter_fields(seed, reps):
    """くり返し：種（記事の番号）の1本の乱数から、場と同じ順で reps 回分を続けて引く"""
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        yield draw_field(rng)


def day_index(n=N):
    return np.arange(n) // PER_DAY


def true_weight(zd, z, mean=MEAN_G, sd=SD_G, day_sd=DAY_SD):
    """本当の重さ（g、小数のまま）＝ 平均＋日ごとの動き×zd[日]＋ばらつき×z"""
    return mean + day_sd * zd[day_index(len(z))] + sd * z


def measure_t(w, e, err_sd=ERR_SD, bias=BIAS):
    """測った重さの表示（0.1g単位の整数）＝ floor((本当の重さ＋癖＋誤差のばらつき×e)×10)（0.1g未満を切り捨て）。
    切り捨てなので「表示≧境」は「測った値（連続）≧境」と同じになり、表示の刻みで境の判定は片寄らない"""
    return np.floor((w + bias + err_sd * e) * 10).astype(np.int64)


def grade_true(w, edges_g=EDGES_G):
    """本当の等級（0〜4＝等級1〜5）。境ちょうどは上"""
    return np.searchsorted(np.asarray(edges_g, dtype=float), w, side="right")


def grade_t(m_t, edges_t=EDGES_T):
    """表示（0.1g単位の整数）からの等級（0〜4）。境ちょうどは上"""
    return np.searchsorted(np.asarray(edges_t), m_t, side="right")


def grade_avg2(m1_t, m2_t, edges_t=EDGES_T):
    """2回の表示の平均での等級：m1＋m2 ≧ 2×境 なら上（平均は丸めない）"""
    return np.searchsorted(2 * np.asarray(edges_t), m1_t + m2_t, side="right")


def boxes(g_meas, g_true, ngrade=5, box=BOX):
    """箱詰め：測った等級ごとに、流れた順（番号順）に20個ずつ箱に入れる。20個に満たない残りは箱にしない。
    返り値：等級ごとの (箱の数, 違う等級の個が1個以上の箱の数) と、箱ごとの違う個の数の配列"""
    out, mixed_counts = [], []
    for k in range(ngrade):
        idx = np.flatnonzero(g_meas == k)
        nb = len(idx) // box
        wrong = (g_true[idx[:nb * box]] != k).reshape(nb, box).sum(axis=1)
        out.append((int(nb), int((wrong > 0).sum())))
        mixed_counts.append(wrong)
    return out, mixed_counts


def field_check(raw=False):
    """共通の場の確かめの値を出す（raw=True で丸める前の値）"""
    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z)
    m1 = measure_t(w, e1); m2 = measure_t(w, e2)
    gt = grade_true(w); g1 = grade_t(m1)
    m8 = measure_t(w, e1, err_sd=8.0); g8 = grade_t(m8)
    mb = measure_t(w, e1, bias=2.0); gb = grade_t(mb)
    ga = grade_avg2(m1, m2)
    bx, _ = boxes(g1, gt)
    r = (lambda x, nd: float(x)) if raw else round_half_up
    got = {
        "first3_true_g": [r(v, 3) for v in w[:3]],
        "first3_meas_t": [int(v) for v in m1[:3]],
        "first3_meas2_t": [int(v) for v in m2[:3]],
        "mean_true_g": r(w.mean(), 3), "sd_true_g": r(w.std(ddof=1), 3),
        "mean_meas_g": r(m1.mean() / 10, 3), "sd_meas_g": r((m1 / 10).std(ddof=1), 3),
        "n_true_by_grade": np.bincount(gt, minlength=5).tolist(),
        "n_meas_by_grade": np.bincount(g1, minlength=5).tolist(),
        "n_wrong_3g": int((g1 != gt).sum()),
        "n_wrong_8g": int((g8 != gt).sum()),
        "n_wrong_bias2": int((gb != gt).sum()),
        "n_meas_by_grade_bias2": np.bincount(gb, minlength=5).tolist(),
        "n_wrong_avg2": int((ga != gt).sum()),
        "boxes_by_grade": [b[0] for b in bx], "mixed_boxes_by_grade": [b[1] for b in bx],
        "zd": [r(v, 6) for v in zd],
    }
    return got


def field_match():
    """確かめの値がすべて FIELD_EXPECTED と一致するか（一致しない項目の名前のリストを返す。空なら全部一致）"""
    got = field_check()
    return [k for k, v in FIELD_EXPECTED.items() if got.get(k) != v]


if __name__ == "__main__":
    import json
    print(json.dumps(field_check(), ensure_ascii=False))
    print(json.dumps(field_check(raw=True), ensure_ascii=False))
    print("一致しない項目:", field_match())
