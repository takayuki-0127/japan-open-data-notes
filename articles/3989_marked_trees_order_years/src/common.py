"""共通：フォント・保存先・花の見ごろの共通の場（場の種3981）"""
from pathlib import Path
from math import erf, sqrt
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
PURPLE, BROWN = "#7a5bb5", "#8a5a2b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場 ----------------
FIELD_SEED = 3981
TREES, FLOWERS = 200, 500      # 林の木の数、1本の木の花の数
TREE_SD, FLOWER_SD = 3.0, 2.0  # 咲く日のずれの標準偏差（日）：木ごと、花ごと
LIFE = 7.0                     # 花が開いてから散るまで（日）
STEP = 0.25                    # 林を見る時刻の刻み（日）
LO, HI = -40.0, 60.0           # 数える時刻の範囲（日。0＝その年の日）
GOOD = 0.5                     # 見ごろの線：林の花の5割以上が開いている
FIELD_YEARS = 200
# 気温の場
DAYS = 200                     # 1月1日を0日目として200日
T_MEAN, T_SWING, T_COLD = 14.0, 11.0, 25     # 1年の平均（度）、夏冬の振れ（度）、いちばん寒い日（0日目から数えて）
T_YEAR_SD, T_DAY_SD, T_KEEP = 1.0, 3.0, 0.7  # 年ごとのずれ（度）、日々のゆれ（度）、前の日のゆれが残る割合
T_BASE, T_NEED = 5.0, 300.0    # 足し始める線（度）、咲くまでに足す合計

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "year1_first3_days": [-0.0511, 0.181, -0.3286],
    "year1_first": -16.7817,
    "year1_mean": -0.1306,
    "year1_peak_pct": 67.568,
    "year1_peak_day": 3.25,
    "year1_good_days": 6.5,
    "mean_first": -14.5661,
    "mean_peak_pct": 66.9615,
    "mean_peak_day": 3.5013,
    "mean_good_days": 6.425,
    "mean_one_tree_peak_pct": 92.341,
    "formula_peak_pct": 66.8315,
    "temp_first3": [5.8551, -0.1336, 2.5835],
    "bloom_first3": [116, 115, 110],
    "bloom_mean": 117.4273,
    "bloom_sd": 9.1948,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def below(z):
    """左右対称の山の形（正規分布、平均0・標準偏差1）で、z 以下になる割合（式）"""
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(z, dtype=float) / sqrt(2)))


def peak_by_formula(life=LIFE, tree_sd=TREE_SD, flower_sd=FLOWER_SD):
    """木と花が限りなく多いときの、いちばん開いた日の割合（式）"""
    return float(2 * below(life / 2 / np.hypot(tree_sd, flower_sd)) - 1)


# ---- 1年の林 ----
def one_year(rng, trees=TREES, flowers=FLOWERS, tree_sd=TREE_SD, flower_sd=FLOWER_SD):
    """1年分の花が開く日（木, 花）。0＝その年の日。乱数は木のずれ（本数）、花のずれ（本数×花の数）の順に引く"""
    tree = tree_sd * rng.standard_normal(trees)
    return tree[:, None] + flower_sd * rng.standard_normal((trees, flowers))


def times(step=STEP, lo=LO, hi=HI):
    return lo + step * np.arange(int(round((hi - lo) / step)) + 1)


def opened(x, step=STEP, lo=LO, hi=HI):
    """各時刻までに開いた花の割合（開く日がその時刻以前の花）"""
    n = int(round((hi - lo) / step)) + 1
    k = np.ceil((np.ravel(x) - lo) / step).astype(np.int64)
    return np.bincount(np.clip(k, 0, n), minlength=n + 1)[:n].cumsum() / np.size(x)


def open_share(x, life=LIFE, step=STEP, lo=LO, hi=HI):
    """各時刻に開いている花の割合。開く日 x の花は、x 以後で x＋life より前に開いている。life は step の倍数"""
    c = opened(x, step, lo, hi); m = int(round(life / step))
    out = c.copy(); out[m:] -= c[:-m]
    return out


def peak_day(share, t):
    """いちばん開いた日。同じ割合の時刻が2つ以上あれば、早い方"""
    return float(t[int(np.argmax(share))])


# ---- 気温で咲く日 ----
def season():
    """平年の日ごとの平均気温（度）"""
    return T_MEAN - T_SWING * np.cos(2 * np.pi * (np.arange(DAYS) - T_COLD) / 365)


def weather(rng, years, year_sd=T_YEAR_SD, day_sd=T_DAY_SD, keep=T_KEEP):
    """日ごとの平均気温（年, 日）。乱数は年のずれ（年数）、日々のゆれ（年数×200）の順に引く"""
    year = year_sd * rng.standard_normal((years, 1))
    e = rng.standard_normal((years, DAYS))
    z = np.empty_like(e); z[:, 0] = e[:, 0]
    for i in range(1, DAYS):
        z[:, i] = keep * z[:, i - 1] + sqrt(1 - keep ** 2) * e[:, i]
    return season() + year + day_sd * z


def warm_sum(temp, base=T_BASE):
    """線を超えた分を1月1日から足した合計"""
    return np.maximum(temp - base, 0).cumsum(axis=-1)


def bloom_day(total, need=T_NEED):
    """合計が初めて need に届いた日（0日目から）。200日で届かない年があれば止める"""
    if not (total[..., -1] >= need).all():
        raise RuntimeError("200日のうちに咲かない年がある")
    return (total >= need).argmax(axis=-1)


# ---- 年どうしの前後 ----
def wrong_order(true_a, true_b, seen_a, seen_b):
    """2つの年の前後が、本当の前後と逆になった組（真偽）。見た日が同じ組は逆に数えない"""
    return (true_a - true_b) * (seen_a - seen_b) < 0


# ---- 確かめの値 ----
def field_check():
    """共通の場の確かめの値（丸める前）"""
    got, t = {}, times()
    rng = np.random.default_rng(FIELD_SEED)
    first, mean, peak, day, long, one = [], [], [], [], [], []
    for y in range(FIELD_YEARS):
        x = one_year(rng); s = open_share(x)
        if y == 0:
            got["year1_first3_days"] = [float(v) for v in x[0, :3]]
        first.append(x.min()); mean.append(x.mean()); peak.append(s.max()); day.append(peak_day(s, t))
        long.append((s >= GOOD).sum() * STEP); one.append(open_share(x[0]).max())
    got.update(year1_first=float(first[0]), year1_mean=float(mean[0]), year1_peak_pct=100 * float(peak[0]),
               year1_peak_day=day[0], year1_good_days=float(long[0]),
               mean_first=float(np.mean(first)), mean_peak_pct=100 * float(np.mean(peak)), mean_peak_day=float(np.mean(day)),
               mean_good_days=float(np.mean(long)), mean_one_tree_peak_pct=100 * float(np.mean(one)),
               formula_peak_pct=100 * peak_by_formula())
    T = weather(np.random.default_rng([FIELD_SEED, 1]), 4000); b = bloom_day(warm_sum(T))
    got.update(temp_first3=[float(v) for v in T[0, :3]], bloom_first3=[int(v) for v in b[:3]],
               bloom_mean=float(b.mean()), bloom_sd=float(b.std()))
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); now = rounded(raw)
    for k in raw:
        print(k, now[k], raw[k], "" if now[k] == FIELD_EXPECTED.get(k) else "← 確かめの値と違う")
    print("全部一致", now == FIELD_EXPECTED)
