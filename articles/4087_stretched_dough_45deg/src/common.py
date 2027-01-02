"""共通：フォント・保存先・丸い生地の切り分けの共通の場（場の種4077）"""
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


# ---------------- 丸い生地の切り分け 共通の場 ----------------
FIELD_SEED = 4077
R = 12.0                       # 生地の半径（cm）
DOUGH = math.pi * R * R        # 生地の広さ（平方cm）
RUNS = 20000                   # くり返しの基本
BLUR = 5.0                     # 1本の向きのぶれ（標準偏差、度）
TINY = 1e-7                    # これより狭い所（平方cm）は切れに数えない（計算機の端数よけ）
DEG = math.pi / 180


def line_angles(z, slices, blur=BLUR):
    """端から端までの直線の向き（ラジアン）。slices 切れには slices÷2 本。z は標準のぶれ（回数×本数）"""
    k = slices // 2
    return np.arange(k) * math.pi / k + blur * DEG * z[:, :k]


def through(angles, x=0.0, y=0.0):
    """点 (x, y) を通る直線の、生地の中心からの外れ（左向きを正、cm）"""
    return -np.sin(angles) * x + np.cos(angles) * y


def cut_by_lines(angles, off=0.0, lean=0.0):
    """端から端までの直線で切った切れの広さ・ふちの長さ・量を、式で出す（マス目は使わない）。
    angles：向き（回数×本数）、off：中心からの外れ（cm）、lean：右の端の厚みの増し分（0.2なら右が2割厚く左が2割薄い）
    返す値：広さ・ふちの長さ・量（どれも 回数×2の本数乗。切れのない所は0）"""
    a = np.asarray(angles, float)
    n, k = a.shape
    o = np.broadcast_to(np.asarray(off, float), a.shape)
    cells = 1 << k
    area, rim, mom = (np.zeros(n * cells) for _ in range(3))
    row = np.arange(n) * cells
    c, s = np.cos(a), np.sin(a)
    half = np.sqrt(np.maximum(R * R - o * o, 0.0))

    def cell(x, y, skip=-1):
        out = np.zeros(n, dtype=np.int64)
        for j in range(k):
            if j != skip:
                out += ((c[:, j] * y - s[:, j] * x) > o[:, j]).astype(np.int64) << j
        return out

    for i in range(k):
        ts = [-half[:, i], half[:, i]]
        for j in range(k):
            if j != i:
                sn = np.sin(a[:, i] - a[:, j])
                sn = np.where(np.abs(sn) < 1e-12, 1e-12, sn)
                ts.append(np.clip((o[:, j] - o[:, i] * np.cos(a[:, i] - a[:, j])) / sn, -half[:, i], half[:, i]))
        t = np.sort(np.stack(ts, 1), 1)
        px, py = -o[:, i:i + 1] * s[:, i:i + 1] + t * c[:, i:i + 1], o[:, i:i + 1] * c[:, i:i + 1] + t * s[:, i:i + 1]
        for m in range(k):
            x1, y1, x2, y2 = px[:, m], py[:, m], px[:, m + 1], py[:, m + 1]
            w = cell((x1 + x2) / 2, (y1 + y2) / 2, i)
            da, dm = (x1 * y2 - x2 * y1) / 2, (y2 - y1) * (x1 * x1 + x1 * x2 + x2 * x2) / 6
            left, right = row + w + (1 << i), row + w
            np.add.at(area, left, da); np.add.at(area, right, -da)
            np.add.at(mom, left, dm); np.add.at(mom, right, -dm)
    ends = np.concatenate([a + np.arctan2(o, half), a + np.arctan2(o, -half)], 1) % (2 * math.pi)
    ends = np.sort(ends, 1)
    ends = np.concatenate([ends, ends[:, :1] + 2 * math.pi], 1)
    for m in range(2 * k):
        p, q = ends[:, m], ends[:, m + 1]
        w = row + cell(R * np.cos((p + q) / 2), R * np.sin((p + q) / 2))
        np.add.at(area, w, R * R * (q - p) / 2)
        np.add.at(rim, w, R * (q - p))
        np.add.at(mom, w, R ** 3 / 2 * ((np.sin(q) - np.sin(q) ** 3 / 3) - (np.sin(p) - np.sin(p) ** 3 / 3)))
    area, rim, mom = (v.reshape(n, cells) for v in (area, rim, mom))
    none = area < TINY
    amount = area + lean / R * mom
    return tuple(np.where(none, 0.0, v) for v in (area, rim, amount))


def round_slices(angles, x=0.0, y=0.0):
    """点 (x, y) からふちへ向かって切った切れの、広さとふちの長さ（向きの順、回数×切れの数）。
    向きは昇順。端から端までの直線を点で交わらせるときは both_ways を通す"""
    c, s = np.cos(angles), np.sin(angles)
    b = x * c + y * s
    r = -b + np.sqrt(b * b + R * R - x * x - y * y)
    ex, ey = x + r * c, y + r * s
    nx, ny = np.roll(ex, -1, 1), np.roll(ey, -1, 1)
    turn = (np.arctan2(ny, nx) - np.arctan2(ey, ex)) % (2 * math.pi)
    tri = ((ex - x) * (ny - y) - (nx - x) * (ey - y)) / 2
    return tri + R * R * (turn - np.sin(turn)) / 2, R * turn


def both_ways(angles):
    """端から端までの直線の向きを、点からふちへ向かう2つの向きに直して、小さい順に並べる"""
    a = angles % math.pi
    a = np.sort(a, 1)
    return np.concatenate([a, a + math.pi], 1)


def in_turn(err):
    """前の線から順に切る：err は角のぶれ（ラジアン、回数×(切れの数−1)）。最後の1切れは残り"""
    n = err.shape[1] + 1
    first = 2 * math.pi / n + err
    return np.concatenate([first, 2 * math.pi - first.sum(1, keepdims=True)], 1)


def by_halves(err, share=False):
    """半分ずつに分ける：err は回数×(切れの数−1)。share が True なら、ぶれを分けた後の角に対する割合とみる"""
    n = err.shape[0]
    x, used = np.full((n, 1), 2 * math.pi), 0
    while used < err.shape[1]:
        m = x.shape[1]
        e = err[:, used:used + m] * (x / 2 if share else 1.0)
        y = np.empty((n, 2 * m))
        y[:, ::2], y[:, 1::2] = x / 2 + e, x / 2 - e
        x, used = y, used + m
    return x


def ratio(a):
    """1枚ごとの 最大の切れ÷最小の切れ"""
    return a.max(1) / a.min(1)


def put_toppings(rng, runs, count=15, size=1.5):
    """半径 size の具を count 個、生地からはみ出さず、互いに重ならないように1つずつ置く（置けるまで引き直す）"""
    p = np.empty((runs, count, 2))
    for j in range(count):
        todo = np.arange(runs)
        while len(todo):
            far, way = (R - size) * np.sqrt(rng.random(len(todo))), 2 * math.pi * rng.random(len(todo))
            q = np.stack([far * np.cos(way), far * np.sin(way)], 1)
            if j:
                near = ((p[todo, :j] - q[:, None]) ** 2).sum(2).min(1)
                ok = near >= (2 * size) ** 2
            else:
                ok = np.ones(len(todo), dtype=bool)
            p[todo[ok], j] = q[ok]
            todo = todo[~ok]
    return p


def middle(v):
    """真ん中の値と、その95%の幅（順番から出す）"""
    s = np.sort(np.asarray(v, float))
    n = len(s)
    d = 1.96 * math.sqrt(n) / 2
    return float(np.median(s)), float(s[max(int(math.floor(n / 2 - d)), 0)]), float(s[min(int(math.ceil(n / 2 + d)), n - 1)])


def half_width(hits_or_values):
    """平均の、±1.96×標準誤差"""
    a = np.asarray(hits_or_values, dtype=float)
    return 1.96 * a.std(ddof=1) / math.sqrt(len(a))


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    f = lambda v: v if isinstance(v, (int, str)) else round_half_up(v, nd)
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in d.items()}


def field_check():
    """共通の場の確かめの値（丸める前）。種4077で、標準のぶれを20,000回×6本、続けて具を2,000枚に15個ずつ置く"""
    rng = np.random.default_rng(FIELD_SEED)
    z = rng.standard_normal((RUNS, 6))
    p = put_toppings(rng, 2000)
    got = {"blur_first3": [float(v) for v in z[0, :3]], "blur_mean": float(z.mean()), "blur_sd": float(z.std())}
    for n in (4, 8, 12):
        a, rim = round_slices(both_ways(line_angles(z, n)))
        got[f"slices_first3_{n}"] = [float(v) for v in a[0, :3]]
        got[f"ratio_run1_{n}"] = float(ratio(a)[0])
        got[f"ratio_middle_{n}"] = float(np.median(ratio(a)))
        got[f"ratio_mean_{n}"] = float(ratio(a).mean())
    area, _, _ = cut_by_lines(line_angles(z, 8), through(line_angles(z, 8), 2.0, 0.0))
    b, _ = round_slices(both_ways(line_angles(z, 8)), 2.0, 0.0)
    got.update(
        dough=DOUGH, mean_slice_8=DOUGH / 8,
        off2_run1_max=float(b[0].max()), off2_run1_min=float(b[0].min()), off2_ratio_middle=float(np.median(ratio(b))),
        two_ways_gap_below_1e6=bool(np.abs(np.sort(area, 1)[:, -8:] - np.sort(b, 1)).max() < 1e-6),
        topping_first=[float(v) for v in p[0, 0]], topping_mean_distance=float(np.hypot(p[..., 0], p[..., 1]).mean()))
    return got


FIELD_EXPECTED = {'blur_first3': [0.5338, -0.0373, 0.4209],
 'blur_mean': 0.0006,
 'blur_sd': 0.9987,
 'slices_first3_4': [109.509, 116.6857, 109.509],
 'ratio_run1_4': 1.0655,
 'ratio_middle_4': 1.1123,
 'ratio_mean_4': 1.1395,
 'slices_first3_8': [52.9603, 59.4272, 47.1333],
 'ratio_run1_8': 1.4146,
 'ratio_middle_8': 1.4273,
 'ratio_mean_8': 1.4826,
 'slices_first3_12': [34.1108, 40.5777, 28.2837],
 'ratio_run1_12': 1.6832,
 'ratio_middle_12': 1.8965,
 'ratio_mean_12': 2.0935,
 'dough': 452.3893,
 'mean_slice_8': 56.5487,
 'off2_run1_max': 87.3051,
 'off2_run1_min': 38.1086,
 'off2_ratio_middle': 2.3156,
 'two_ways_gap_below_1e6': True,
 'topping_first': [6.0047, -3.0683],
 'topping_mean_distance': 7.2316}
