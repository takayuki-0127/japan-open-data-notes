"""共通：フォント・保存先・雪の足跡の共通の場（場の種4005）"""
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


# ---------------- 共通の場（場の種4005） ----------------
# 縦横2kmの架空の雪の原。右の端は左の端へ、上の端は下の端へつながる。動物は、でたらめな場所から、でたらめな向きに歩き始め、
# 20m進むごとに、向きが左右対称の山の形（正規分布）で変わる。雪は降りやんでいて、歩いた跡は全部残り、消えない。
# 人は長さ1kmのまっすぐな線を1本歩き、線を横切る跡を数える。線は東西（横）に置く。
FIELD_SEED = 4005
WIDE = 2000.0                  # 原の一辺（m）
ANIMALS = 10                   # 一晩に歩く動物の数
SHORT, LONG = 300.0, 2700.0    # 一晩に歩く長さの、いちばん短い値と長い値（m）。この間のどの長さも同じ出やすさ
STEP = 20.0                    # 向きを変える刻み（m）
TURN = 25.0                    # 20mごとの、向きの変わり方の標準偏差（度）
STRAIGHT, WINDING = 10.0, 60.0 # ほぼまっすぐ歩く動物と、よく曲がる動物の、向きの変わり方（度）
LINE = 1000.0                  # 人が歩く線の長さ（m）
BLOCK = 500                    # 一度に作る晩の数。乱数はこのまとまりごとに引く

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "walk_first3": [2526.4121, 1026.3514, 1835.2389],
    "start_first": [688.8187, 1187.0992],
    "after20m_first": [693.5143, 1167.6582],
    "tracks_first10": [4, 5, 0, 4, 3, 0, 1, 1, 1, 3],
    "cross_first": [0, 2, 438.5986, 688.3932],
    "meets_night1": 15,
    "tracks_formula": 2.3873,
    "tracks_mean": 2.4115,
    "tracks_sd": 2.0229,
    "animals_mean": 1.5945,
    "none_pct": 17.65,
    "tracks_per_animal": 1.5124,
    "walk_mean": 1497.5126,
    "end_distance_mean": 642.7922,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 歩き方 ----
def walk(rng, nights=BLOCK, animals=ANIMALS, turn=TURN, step=STEP, short=SHORT, long=LONG, valley=1.0):
    """nights 晩ぶんの歩いた道。乱数は、長さ・始めの向き・向きの変わり方・始めの場所の横・縦の順に引く。
    x, y は（晩, 動物, 点）で、原の端で折り返さずに続けた座標（m）。sum は（晩, 動物）の歩いた長さ。
    turn は20mごとの値。刻み step を変えたときは、20m進んだあとの変わり方が同じになるように √(step/20) を掛ける。
    valley は、谷を横切る向き（縦）の進みに掛ける割合。掛けたあと、1歩の長さはもとにそろえる"""
    n = int(np.ceil(long / step))
    total = short + (long - short) * rng.random((nights, animals))
    head = 2 * np.pi * rng.random((nights, animals, 1))
    head = head + np.deg2rad(turn * np.sqrt(step / STEP)) * rng.standard_normal((nights, animals, n)).cumsum(axis=2)
    x0, y0 = WIDE * rng.random((nights, animals, 1)), WIDE * rng.random((nights, animals, 1))
    go = np.clip(total[..., None] - step * np.arange(n), 0, step)      # 1歩の長さ。最後の1歩は残りの長さだけ
    cx, cy = np.cos(head), np.sin(head) * valley
    if valley != 1.0:
        size = np.hypot(cx, cy); cx, cy = cx / size, cy / size
    x = np.concatenate([x0, x0 + (cx * go).cumsum(axis=2)], axis=2)
    y = np.concatenate([y0, y0 + (cy * go).cumsum(axis=2)], axis=2)
    return {"x": x, "y": y, "sum": total, "step": step}


def crossings(w, length=LINE, x0=0.0, y0=0.0, upright=False):
    """線を横切った跡の一覧。線は (x0, y0) から東へ length m（upright=True なら北へ）。
    night・animal は番号、s は歩き始めからそこまで歩いた長さ、at は線の始めからの場所、up は北へ（upright なら東へ）横切ったか、x・y は続けた座標"""
    a, b = (w["y"], w["x"]) if upright else (w["x"], w["y"])
    a0, b0 = (y0, x0) if upright else (x0, y0)
    row = np.floor((b - b0) / WIDE)
    k = np.nonzero(row[..., 1:] != row[..., :-1])
    nx = (k[0], k[1], k[2] + 1)
    wall = np.maximum(row[k], row[nx]) * WIDE + b0
    f = (wall - b[k]) / (b[nx] - b[k])
    at = (a[k] + f * (a[nx] - a[k]) - a0) % WIDE
    ok = at < length
    go = np.minimum(w["sum"][k[0], k[1]] - k[2] * w["step"], w["step"])
    x = w["x"][k] + f * (w["x"][nx] - w["x"][k]); y = w["y"][k] + f * (w["y"][nx] - w["y"][k])
    return {"night": k[0][ok], "animal": k[1][ok], "s": (k[2] * w["step"] + f * go)[ok], "at": at[ok],
            "up": (row[nx] > row[k])[ok], "x": x[ok], "y": y[ok]}


def table(c, w, keep=None):
    """横切った跡の数の表（晩, 動物）。keep は、数える跡だけ真にした印"""
    n, a = w["sum"].shape
    code = c["night"] * a + c["animal"]
    return np.bincount(code if keep is None else code[keep], minlength=n * a).reshape(n, a)


def tracks_by_formula(animals=ANIMALS, mean_walk=(SHORT + LONG) / 2, length=LINE):
    """線を横切る跡の平均の数（式）：2×線の長さ×歩いた長さの合計÷（円周率×原の広さ）"""
    return 2 * length * animals * mean_walk / (np.pi * WIDE ** 2)


def animals_from_tracks(tracks, length=LINE, mean_walk=(SHORT + LONG) / 2):
    """跡の数から式で見込む匹数（上の式を逆に解く）。歩く長さの平均は知っているとする"""
    return np.asarray(tracks) / tracks_by_formula(1, mean_walk, length)


def inside(w, side=1000.0):
    """一辺 side m の四角い囲いの中にいるか（晩, 動物, 点）。囲いは原の左下の角に置く"""
    return ((w["x"] % WIDE) < side) & ((w["y"] % WIDE) < side)


def meets(w, night):
    """その晩の跡どうしが交わる所の一覧（動物 i・j、i の歩いた長さ、j の歩いた長さ）。i＜j の組だけ。原の端のつながりも見る"""
    x, y, tot, st = w["x"][night], w["y"][night], w["sum"][night], w["step"]
    who, k = np.nonzero(st * np.arange(x.shape[1] - 1) < tot[:, None])
    px, py = x[who, k], y[who, k]; ux, uy = x[who, k + 1] - px, y[who, k + 1] - py
    fx, fy = (px % WIDE).astype(np.float32), (py % WIDE).astype(np.float32)
    near = np.abs(fx[:, None] - fx[None]); near = np.minimum(near, WIDE - near) <= 2 * st + 0.01
    i, j = np.nonzero(near & (who[:, None] < who[None]))
    dx = (px[j] - px[i] + WIDE / 2) % WIDE - WIDE / 2; dy = (py[j] - py[i] + WIDE / 2) % WIDE - WIDE / 2
    cr = ux[i] * uy[j] - uy[i] * ux[j]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (dx * uy[j] - dy * ux[j]) / cr; t = (dx * uy[i] - dy * ux[i]) / cr
    ok = (s >= 0) & (s < 1) & (t >= 0) & (t < 1); i, j, s, t = i[ok], j[ok], s[ok], t[ok]
    size = np.hypot(ux, uy)
    return who[i], who[j], k[i] * st + s * size[i], k[j] * st + t * size[j]


# ---- くり返し ----
def blocks(seed, nights, **kw):
    """nights 晩を BLOCK 晩ずつ作って返す。seed は数か、数の並び"""
    rng = np.random.default_rng(seed)
    for _ in range(nights // BLOCK):
        yield walk(rng, **kw)


def ratio(parts):
    """まとまりごとの（分子, 分母）の表から、合わせた割合と、1.96×標準誤差（まとまりを1つずつ抜いて出す）"""
    p = np.asarray(parts, float); s = p.sum(axis=0); n = len(p)
    out = (s[0] - p[:, 0]) / (s[1] - p[:, 1])
    return s[0] / s[1], 1.96 * np.sqrt((n - 1) / n * ((out - out.mean()) ** 2).sum())


# ---- 図 ----
def draw_night(ax, w, night, colours, lw=1.5):
    """一晩の跡を原に描く。端を越えた跡は反対側から続ける"""
    for a in range(w["sum"].shape[1]):
        n = int(np.ceil(w["sum"][night, a] / w["step"])) + 1
        x, y = w["x"][night, a, :n] % WIDE, w["y"][night, a, :n] % WIDE
        cut = np.nonzero((np.abs(np.diff(x)) > WIDE / 2) | (np.abs(np.diff(y)) > WIDE / 2))[0] + 1
        ax.plot(np.insert(x, cut, np.nan), np.insert(y, cut, np.nan), color=colours[a % len(colours)], lw=lw)
    ax.set_xlim(0, WIDE); ax.set_ylim(0, WIDE); ax.set_aspect("equal"); ax.set_xlabel("東西（m）"); ax.set_ylabel("南北（m）")


# ---- 確かめの値 ----
def field_check():
    """共通の場の確かめの値（丸める前）。場の種4005で2,000晩"""
    got = {}; tabs, longs, ends = [], [], []
    for b, w in enumerate(blocks(FIELD_SEED, 2000)):
        c = crossings(w); t = table(c, w); tabs.append(t); longs.append(w["sum"])
        ends.append(np.hypot(w["x"][..., -1] - w["x"][..., 0], w["y"][..., -1] - w["y"][..., 0]))
        if b == 0:
            got["walk_first3"] = [float(v) for v in w["sum"][0, :3]]
            got["start_first"] = [float(w["x"][0, 0, 0]), float(w["y"][0, 0, 0])]
            got["after20m_first"] = [float(w["x"][0, 0, 1]), float(w["y"][0, 0, 1])]
            got["tracks_first10"] = [int(v) for v in t.sum(axis=1)[:10]]
            got["cross_first"] = [int(c["night"][0]), int(c["animal"][0]), float(c["s"][0]), float(c["at"][0])]
            got["meets_night1"] = int(len(meets(w, 0)[0]))
    t, s, e = np.concatenate(tabs), np.concatenate(longs), np.concatenate(ends)
    got["tracks_formula"] = float(tracks_by_formula())
    got["tracks_mean"] = float(t.sum(axis=1).mean()); got["tracks_sd"] = float(t.sum(axis=1).std())
    got["animals_mean"] = float((t > 0).sum(axis=1).mean()); got["none_pct"] = 100 * float((t.sum(axis=1) == 0).mean())
    got["tracks_per_animal"] = float(t.sum() / (t > 0).sum())
    got["walk_mean"] = float(s.mean()); got["end_distance_mean"] = float(e.mean())
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); now = rounded(raw)
    for k in raw:
        print(k, now[k], raw[k], "" if now[k] == FIELD_EXPECTED.get(k) else "← 確かめの値と違う")
    print("全部一致", now == FIELD_EXPECTED)
