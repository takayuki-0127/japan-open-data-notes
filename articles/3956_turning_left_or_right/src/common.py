"""共通：フォント・保存先・風向きの場（場の種3945）。向きは度で、北が0、東が90。角度は時計回り"""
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
PURPLE, BROWN = "#7b5cc4", "#8a5a2b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 風向きの共通の場 ----------------
FIELD_SEED = 3945
DAYS = 20000                   # 日数
STEP = 10                      # 何分おきに読むか（1日144回。0:00、0:10、…、23:50）
KEEP = 120                     # 似方が約37%に薄れるまでの分
NIGHT_DAY_WOBBLE = 20          # 昼夜で向きが替わる日のゆれ（度）
SIDE_SHIFT = 15                # 夜の向き・昼の向きが日ごとにずれる標準偏差（度）
DAY_SHARE = (0.35, 0.65)       # 昼の長さ（1日に占める割合）
DAY_MIDDLE = 13 * 60           # 昼の真ん中（0:00 からの分）
STRENGTH_SD = 0.4              # 風の強さのゆれ（対数の標準偏差）


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def wave(e, step=STEP, keep=KEEP):
    """続きやすいゆれ（標準偏差1）。e は日×読む回の標準正規の乱数。
    となりの読みとの似方は exp(-step/keep)。1日の始めも同じ散らばりから始める"""
    f = np.exp(-step / keep)
    z = np.empty_like(e)
    z[:, 0] = e[:, 0]
    k = np.sqrt(1 - f * f)
    for i in range(1, e.shape[1]):
        z[:, i] = f * z[:, i - 1] + k * e[:, i]
    return z


def field(seed=FIELD_SEED, days=DAYS, step=STEP, keep=KEEP):
    """場。乱数は main・wobble・strength・share・shift の順に引く。
    main：その日の主な向き（0〜360度）　wobble：向きのゆれ（標準偏差1。度の標準偏差を掛けて使う）
    strength：強さのゆれ（標準偏差1）　share：昼の長さの割合　shift：夜・昼の向きの日ごとのずれ（標準偏差1）"""
    rng = np.random.default_rng(seed)
    n = 24 * 60 // step
    main = rng.uniform(0, 360, days)
    wobble = wave(rng.standard_normal((days, n)), step, keep)
    strength = wave(rng.standard_normal((days, n)), step, keep)
    share = rng.uniform(DAY_SHARE[0], DAY_SHARE[1], days)
    shift = rng.standard_normal((days, 2))
    return dict(main=main, wobble=wobble, strength=strength, share=share, shift=shift, step=step)


def one_way(f, sd):
    """向きが1つの風（0以上360未満の度）。sd はゆれの標準偏差（度）"""
    return (f["main"][:, None] + sd * f["wobble"]) % 360


def is_day(f):
    """昼なら True。昼の真ん中は13:00"""
    t = np.arange(f["wobble"].shape[1]) * f["step"]
    return np.abs(t[None, :] - DAY_MIDDLE) < f["share"][:, None] * 720


def two_way(f, turn, sd=NIGHT_DAY_WOBBLE, side=SIDE_SHIFT):
    """昼と夜で向きが替わる風。夜は main、昼は main から時計回りに turn 度の向きのまわり"""
    d = is_day(f)
    base = np.where(d, turn + side * f["shift"][:, 1:2], side * f["shift"][:, 0:1])
    return (f["main"][:, None] + base + sd * f["wobble"]) % 360


def speed(f, day_times=1.0, sd=STRENGTH_SD):
    """風の強さ（夜の真ん中の値が1）。昼は day_times 倍"""
    v = np.exp(sd * f["strength"])
    return v * np.where(is_day(f), day_times, 1.0) if day_times != 1 else v


def gap(a, b=0.0):
    """a から b を引いた向きの差。近い側で -180 以上 180 未満"""
    return (a - b + 180) % 360 - 180


def add_arrows(a, w=None):
    """矢印を足した平均の向き（度）と、矢印の長さの平均（0〜1。w を付けると w で重みを付けた値）"""
    t = np.deg2rad(a)
    if w is None:
        x, y = np.cos(t).mean(-1), np.sin(t).mean(-1)
    else:
        s = w.sum(-1)
        x, y = (w * np.cos(t)).sum(-1) / s, (w * np.sin(t)).sum(-1) / s
    return np.rad2deg(np.arctan2(y, x)) % 360, np.hypot(x, y)


def looks(n, step=STEP):
    """1日を n 等分した区切りの、真ん中の時刻に当たる読みの番号"""
    size = 24 * 60 // step // n
    return np.arange(n) * size + size // 2


def to_points(a, k):
    """k 方位に丸めた向き（度）。境ちょうどは時計回りの側"""
    q = 360 / k
    return np.floor(a / q + 0.5) * q % 360


def width(a, share=1.0):
    """読みのうち share 以上が入る、いちばん狭い角度。share=1 なら、いちばん広くあいた所を除いた角度"""
    s = np.sort(a % 360, axis=1)
    n = s.shape[1]
    m = int(np.ceil(n * share - 1e-9))
    two = np.concatenate([s, s + 360], axis=1)
    return (two[:, m - 1:m - 1 + n] - two[:, :n]).min(axis=1)


def mean_ci(x):
    """平均と ±1.96×標準誤差（1日を1つの単位にする）"""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def field_check():
    f = field()
    a = one_way(f, 40)
    b = two_way(f, 120)
    ma, la = add_arrows(a)
    mb, lb = add_arrows(b)
    return {
        "main_first3": [float(v) for v in f["main"][:3]],
        "wobble_day1_first3": [float(v) for v in f["wobble"][0, :3]],
        "strength_day1_first3": [float(v) for v in f["strength"][0, :3]],
        "share_first3": [float(v) for v in f["share"][:3]],
        "shift_day1": [float(v) for v in f["shift"][0]],
        "one_way40_day1_first3": [float(v) for v in a[0, :3]],
        "one_way40_day1_mean": float(ma[0]), "one_way40_day1_length": float(la[0]),
        "two_way120_day1_mean": float(mb[0]), "two_way120_day1_length": float(lb[0]),
        "main_mean": float(f["main"].mean()), "wobble_sd": float(f["wobble"].std()),
        "wobble_next": float((f["wobble"][:, 1:] * f["wobble"][:, :-1]).mean()),
        "share_mean": float(f["share"].mean()), "day_reads_mean": float(is_day(f).sum(1).mean()),
        "one_way40_length_mean": float(la.mean()), "two_way120_length_mean": float(lb.mean()),
        "speed_mean": float(speed(f).mean()),
    }


def rounded(d, nd=4):
    return {k: [round_half_up(x, nd) for x in v] if isinstance(v, list) else round_half_up(v, nd) for k, v in d.items()}


FIELD_EXPECTED = {'main_first3': [30.9256, 285.6676, 152.4082],
 'wobble_day1_first3': [-0.656, -0.4048, -0.2852],
 'strength_day1_first3': [0.7837, 1.0995, 0.4214],
 'share_first3': [0.6343, 0.5047, 0.5738],
 'shift_day1': [-0.9218, 1.3448],
 'one_way40_day1_first3': [4.6858, 14.7326, 19.5171],
 'one_way40_day1_mean': 55.1205,
 'one_way40_day1_length': 0.7527,
 'two_way120_day1_mean': 185.2622,
 'two_way120_day1_length': 0.266,
 'main_mean': 180.7699,
 'wobble_sd': 1.0003,
 'wobble_next': 0.9206,
 'share_mean': 0.5005,
 'day_reads_mean': 72.0774,
 'one_way40_length_mean': 0.8132,
 'two_way120_length_mean': 0.4922,
 'speed_mean': 1.0816}
