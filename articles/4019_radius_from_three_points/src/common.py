"""共通：フォント・保存先・きのこの輪の共通の場（場の種4017）"""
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
PURPLE, BROWN = "#7b5ea7", "#8a5a3b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種4017） ----------------
# 縦横100mの架空の草の原。1年に平均1つの割合で、でたらめな時・でたらめな所に輪が生まれ、1年に20cmずつ外へ広がる。
# 原の端は反対側につながる。輪の線のうち、ほかの輪が広がった円の内側に入った所は消え、あとで戻らない。
# すでにほかの円の内側になった所に生まれた輪は、生まれた数には入れるが、線は始めから残らない。
# 速さがどの輪も同じなら、線が残るかは見る年の円の重なりだけで決まる（先に消えた輪の円で数えても同じ）。
# 残る線は、向きを刻まず、弧の両端の角度で持つ。
FIELD_SEED = 4017
WIDE = 100.0                   # 原の1辺（m）
RATE = 1.0                     # 1年に生まれる輪の数の平均
SPEED = 0.2                    # 広がる速さ（m/年）
LAST = 90                      # 見る年の終わり
FIELDS = 2000                  # 原の数
TURN = 2 * np.pi

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "原1の輪の数（90年まで）": 83,
    "原1の始めの3つの生まれた時": [1.3217, 3.61, 4.8608],
    "原1の始めの輪の所": [66.8812, 40.1938],
    "原1の60年目（生まれた・残る・切れはし・丸ごと・長さ）": [57.0, 47.0, 65.0, 6.0, 798.6652],
    "30年目の平均（生まれた・残る・切れはし・丸ごと・長さ）": [29.9285, 29.099, 30.0535, 21.1145, 504.6027],
    "30年目の線の長さの式": 505.0156,
    "45年目の平均（生まれた・残る・切れはし・丸ごと・長さ）": [44.789, 40.797, 50.0605, 15.026, 867.6792],
    "45年目の線の長さの式": 868.6267,
    "60年目の平均（生まれた・残る・切れはし・丸ごと・長さ）": [59.6915, 47.597, 72.1865, 6.4925, 913.8344],
    "60年目の線の長さの式": 915.2547,
    "90年目の平均（生まれた・残る・切れはし・丸ごと・長さ）": [89.6615, 29.3645, 39.403, 0.3995, 239.6134],
    "90年目の線の長さの式": 240.1547,
}


def make_field(seed, k, rate=RATE, last=LAST, wide=WIDE):
    """k番目（0から）の原：生まれた時（年、早い順）と所（m）。生まれる数・時・所の順に引く"""
    rng = np.random.default_rng([seed, k])
    n = rng.poisson(rate * last * (wide / WIDE) ** 2)
    born = np.sort(rng.uniform(0, last, n))
    return born, rng.uniform(0, wide, (n, 2))


def arcs(born, place, year, speed=SPEED, wide=WIDE):
    """year 年目に残る弧。返り値：半径（生まれた輪の全部）、弧ごとの 輪の番号・始まりの角度・開き（ラジアン。丸ごとなら2π）"""
    n = int(np.searchsorted(born, year))
    born, place = born[:n], place[:n]
    r = speed * (year - born)
    gap = (place[None] - place[:, None] + wide / 2) % wide - wide / 2      # i から見た j の向き
    big = n > 0 and 2 * r.max() >= wide / 2
    shifts = [(a * wide, b * wide) for a in (-1, 0, 1) for b in (-1, 0, 1)] if big else [(0.0, 0.0)]
    mids, halves = [], []
    for sx, sy in shifts:
        x, y = gap[..., 0] + sx, gap[..., 1] + sy
        d2 = x * x + y * y
        with np.errstate(divide="ignore", invalid="ignore"):
            c = (d2 + r[:, None] ** 2 - r[None] ** 2) / (2 * np.sqrt(d2) * r[:, None])
        np.fill_diagonal(c, 2.0)
        mids.append(np.arctan2(y, x)); halves.append(np.where(c >= 1, 0.0, np.arccos(np.clip(c, -1, 1))))
    mid, half = np.concatenate(mids, 1), np.concatenate(halves, 1)
    who, start, width = [], [], []
    for i in range(n):
        h = half[i]; hit = h > 0
        if not hit.any():
            who.append(i); start.append(0.0); width.append(TURN); continue
        if h.max() >= np.pi:
            continue
        a = (mid[i][hit] - h[hit]) % TURN; w = 2 * h[hit]
        o = np.argsort(a); a, w = a[o], w[o]
        far = np.maximum.accumulate(a + w)                 # ここまでに消えた所の先
        far = np.maximum(far, far[-1] - TURN)              # 1周して始めへ回りこむ分
        nxt = np.append(a[1:], a[0] + TURN)
        for k in np.flatnonzero(nxt > far):
            who.append(i); start.append(far[k] % TURN); width.append(nxt[k] - far[k])
    return r, np.array(who, int), np.array(start), np.array(width)


def look(born, place, year, speed=SPEED, wide=WIDE):
    """1つの原の year 年目：生まれた輪・残る輪・切れはし・丸ごとの輪・線の長さの合計（m）"""
    r, who, _, width = arcs(born, place, year, speed, wide)
    return len(r), len(np.unique(who)), len(who), int((width >= TURN).sum()), float((width * r[who]).sum())


def look_many(year, seed=FIELD_SEED, fields=FIELDS, rate=RATE, speed=SPEED, wide=WIDE):
    """原ごとの look を縦に並べた表"""
    return np.array([look(*make_field(seed, k, rate, wide=wide), year, speed, wide) for k in range(fields)], float)


def line_by_formula(year, rate=RATE, speed=SPEED):
    """線の長さの合計の平均（m、1辺100mの原）。式：通り抜ける輪の長さ × exp(−1平方mに1年で生まれる数×π×速さ²×年³÷3)"""
    lam = rate / WIDE ** 2
    return rate * np.pi * speed * year ** 2 * np.exp(-lam * np.pi * speed ** 2 * year ** 3 / 3)


def keep_by_formula(year, rate=RATE, speed=SPEED):
    """線のうち残る割合の平均（式）"""
    return float(np.exp(-rate / WIDE ** 2 * np.pi * speed ** 2 * year ** 3 / 3))


def on_grid(born, place, year, n_dir, speed=SPEED, wide=WIDE):
    """向きを n_dir に刻んだ別の数え方：残る向きの表（輪×向き）と半径"""
    n = int(np.searchsorted(born, year)); born, place = born[:n], place[:n]
    r = speed * (year - born)
    th = (np.arange(n_dir) + 0.5) * TURN / n_dir
    tip = place[:, None] + r[:, None, None] * np.c_[np.cos(th), np.sin(th)][None]
    ok = np.ones((n, n_dir), bool)
    for j in range(n):
        d = (tip - place[j] + wide / 2) % wide - wide / 2
        inside = (d ** 2).sum(2) < r[j] ** 2
        inside[j] = False
        ok &= ~inside
    return ok, r


def draw_field(ax, born, place, year, color=BLUE, faint=LIGHT, speed=SPEED, wide=WIDE):
    """残る線（color）を原の地図に描く。faint があれば、消えた所も薄い線で描く"""
    r, who, start, width = arcs(born, place, year, speed, wide)
    def line(i, t, **kw):
        x, y = place[i, 0] + r[i] * np.cos(t), place[i, 1] + r[i] * np.sin(t)
        for a in (-wide, 0, wide):
            for b in (-wide, 0, wide):
                if (x + a).max() > 0 and (x + a).min() < wide and (y + b).max() > 0 and (y + b).min() < wide:
                    ax.plot(x + a, y + b, **kw)
    if faint:
        for i in range(len(r)):
            line(i, np.linspace(0, TURN, 181), color=faint, lw=0.6, zorder=1)
    for i, s, w in zip(who, start, width):
        line(i, np.linspace(s, s + w, max(int(w / TURN * 180), 2) + 1), color=color, lw=1.6, zorder=2)
    ax.set_xlim(0, wide); ax.set_ylim(0, wide); ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(True)


def width_of_mean(x):
    """平均の散らばりの幅（1.96×標準誤差）"""
    x = np.asarray(x, float)
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


YEARS = (30, 45, 60, 90)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    born, place = make_field(FIELD_SEED, 0)
    got = {"原1の輪の数（90年まで）": len(born), "原1の始めの3つの生まれた時": born[:3].tolist(), "原1の始めの輪の所": place[0].tolist(),
           "原1の60年目（生まれた・残る・切れはし・丸ごと・長さ）": [float(v) for v in look(born, place, 60)]}
    for year in YEARS:
        got[f"{year}年目の平均（生まれた・残る・切れはし・丸ごと・長さ）"] = look_many(year).mean(0).tolist()
        got[f"{year}年目の線の長さの式"] = float(line_by_formula(year))
    return got


def rounded(got, nd=4):
    """数を四捨五入で小数 nd 桁にそろえる"""
    if isinstance(got, dict):
        return {k: rounded(v, nd) for k, v in got.items()}
    if isinstance(got, list):
        return [rounded(v, nd) for v in got]
    return round_half_up(got, nd) if isinstance(got, float) else got
