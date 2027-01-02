"""共通：フォント・保存先・波の跡の線の共通の場（場の種4053）"""
from pathlib import Path
import logging, math, warnings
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
PURPLE, BROWN = "#8056b8", "#8a6242"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 波の跡の線 共通の場 ----------------
FIELD_SEED = 4053
WAVES_PER_HOUR = 450           # 8秒に1つの波
MEAN_CM = 40.0                 # のぼる高さの平均（上下の高さ、cm）
SYM_SD = 0.4                   # 左右対称の形の標準偏差（平均の何倍か）
SHAPES = ("long", "sym", "longer")   # 右に長い（主）・左右対称・とくに右に長い
SHAPE_NAMES = {"long": "右に長い形", "sym": "左右対称の形", "longer": "とくに右に長い形"}
RUNS = 4000                    # くり返しの基本
SWAY = 0.3                     # 浜にそった高さのゆれ（標準偏差、高さの何倍か）
SWAY_M = 4.0                   # ゆれのなめらかさ（m）
SWAY_COS = 8                   # 1つの波のゆれに足す波形の数

# 指数の形の値 e から、左右対称の山の形の値を出すための表（z は −8〜8、0.001刻み）
_Z = np.linspace(-8.0, 8.0, 16001)
_E = np.array([-math.log(0.5 * math.erfc(z / math.sqrt(2.0))) for z in _Z])


def base_waves(rng, runs, waves, keep=0.0):
    """波の高さのもとになる値 e（指数の形、平均1）。keep は前の波に似る強さ（0ならばらばら）。
    keep が0より大きいときは、山の形の数を2つずつ引き、前の波から keep だけ引き継ぐ。
    keep によらず、1つの波だけを見た高さの散らばりは同じ"""
    if keep == 0:
        return rng.standard_exponential((runs, waves))
    now = rng.standard_normal((runs, 2))
    out = np.empty((runs, waves))
    out[:, 0] = (now ** 2).sum(1) / 2
    rest = math.sqrt(1 - keep * keep)
    for i in range(1, waves):
        now = keep * now + rest * rng.standard_normal((runs, 2))
        out[:, i] = (now ** 2).sum(1) / 2
    return out


def heights(e, shape="long", mean=MEAN_CM, sym_sd=SYM_SD):
    """もとの値 e を、のぼる高さ（cm）に直す。どの形も e の大小の順は変えない。左右対称の形は0cmより下を0にする"""
    if shape == "long":
        return mean * np.sqrt(e) * 2 / math.sqrt(math.pi)
    if shape == "longer":
        return mean * e
    if shape == "sym":
        return np.maximum(mean * (1 + sym_sd * np.interp(e, _E, _Z)), 0.0)
    raise ValueError(shape)


def hours(waves, per_hour=WAVES_PER_HOUR):
    """i番目（1から）の波が来る時刻（時間）"""
    return np.arange(1, waves + 1) / per_hour


def reached(e, fall=0.0, shape="long", mean=MEAN_CM, per_hour=WAVES_PER_HOUR):
    """波がのぼった先の高さ（cm）。見始めの水面を0とし、水面は1時間に fall cm ずつ下がる（負なら上がる）"""
    return heights(e, shape, mean) - fall * hours(e.shape[-1], per_hour)


def remains(z):
    """残る線：あとの波がどれも届いていない（同じ高さに届いたら消える）波を True にする"""
    after = np.maximum.accumulate(z[..., ::-1], axis=-1)[..., ::-1]
    keep = np.ones(z.shape, dtype=bool)
    keep[..., :-1] = z[..., :-1] > after[..., 1:]
    return keep


def line_count_by_formula(waves):
    """止まった潮で残る線の平均の数：1＋1/2＋…＋1/波の数"""
    return float((1.0 / np.arange(1, waves + 1)).sum())


def sway_draw(rng, waves, smooth_m=SWAY_M):
    """1つの浜の、波ごとのゆれの種（向きの細かさ k と始まり p）を引く"""
    return rng.standard_normal((waves, SWAY_COS)) / smooth_m, rng.uniform(0, 2 * np.pi, (waves, SWAY_COS))


def sway_at(k, p, x):
    """場所 x（m）でのゆれ。平均0・標準偏差1。離れるほど似なくなり、smooth_m で約0.61"""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros((k.shape[0], len(x)))
    for c in range(k.shape[1]):
        out += np.cos(k[:, c:c + 1] * x[None, :] + p[:, c:c + 1])
    return out * math.sqrt(2.0 / k.shape[1])


def half_width(hits_or_values):
    """平均の、±1.96×標準誤差"""
    a = np.asarray(hits_or_values, dtype=float)
    return 1.96 * a.std(ddof=1) / math.sqrt(len(a))


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    f = lambda v: v if isinstance(v, int) else round_half_up(v, nd)
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in d.items()}


def field_check():
    """共通の場の確かめの値（丸める前）。種4053で、もとの値 e を4,000回×900波、続けて1つの浜のゆれを450波分引く"""
    rng = np.random.default_rng(FIELD_SEED)
    e = base_waves(rng, RUNS, 2 * WAVES_PER_HOUR)
    k, p = sway_draw(rng, WAVES_PER_HOUR)
    got = {"base_first3": [float(v) for v in e[0, :3]]}
    for s in SHAPES:
        h = heights(e, s)
        got[f"height_first3_{s}"] = [float(v) for v in h[0, :3]]
        got[f"height_mean_{s}"] = float(h.mean())
        got[f"height_sd_{s}"] = float(h.std())
    still, fall = remains(reached(e)), remains(reached(e, 25.0))
    got.update(
        run1_lines_still=int(still[0].sum()), run1_lines_fall25=int(fall[0].sum()),
        run1_line_waves_still=[int(i) + 1 for i in np.flatnonzero(still[0])],
        run1_line_heights_still=[float(v) for v in reached(e[:1])[0][still[0]]],
        lines_still_1h=float(remains(reached(e[:, :450])).sum(1).mean()),
        lines_still_2h=float(still.sum(1).mean()), lines_still_2h_formula=line_count_by_formula(900),
        lines_fall25_2h=float(fall.sum(1).mean()),
        sway_first3=[float(v) for v in sway_at(k, p, [0.0, 0.25, 0.5])[0]])
    return got


FIELD_EXPECTED = {'base_first3': [4.055, 0.6761, 1.3561],
 'height_first3_long': [90.889, 37.1133, 52.5607],
 'height_mean_long': 40.0118,
 'height_sd_long': 20.8956,
 'height_first3_sym': [73.795, 39.6558, 50.409],
 'height_mean_sym': 40.0435,
 'height_sd_sym': 15.8988,
 'height_first3_longer': [162.2008, 27.0452, 54.244],
 'height_mean_longer': 40.0076,
 'height_sd_longer': 39.959,
 'run1_lines_still': 8,
 'run1_lines_fall25': 15,
 'run1_line_waves_still': [129, 144, 425, 696, 884, 888, 889, 900],
 'run1_line_heights_still': [116.4575, 101.4903, 100.9598, 97.6348, 97.5633, 74.9959, 62.769, 60.5043],
 'lines_still_1h': 6.7363,
 'lines_still_2h': 7.3828,
 'lines_still_2h_formula': 7.3802,
 'lines_fall25_2h': 10.816,
 'sway_first3': [-1.1576, -1.1978, -1.217]}
