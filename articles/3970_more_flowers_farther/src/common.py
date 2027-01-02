"""共通：フォント・保存先・花の香りの届き方の共通の場（場の種3969）"""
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


# ---------------- 共通の場（場の種3969） ----------------
# 平らな原の原点に香る木が1本。1秒に1つ、香りのかたまり（量1）を放す。かたまりは、そのときの風に乗って動き、
# 進んだ道のり1mごとに0.12m ずつ大きくなって薄まる。風は原のどこでも同じ向き・強さで、時間とともにゆれる。
# x の正の向きが、ならした風の風下。立つ人の所の濃さは、まわりのかたまりの分を足した値で、
# それが線（0.02）を超えている秒を「香る」と数える。
FIELD_SEED = 3969
RUNS = 200                     # 風の通りの数
MINUTES = 20                   # 1通りで数える時間（分）
SPEED = 1.0                    # 風の速さの平均（秒速m）
TURN = 20.0                    # 風の向きのゆれの標準偏差（度）
SWING = 0.3                    # 風の速さのゆれ（速さの対数の標準偏差）
CHANGE = 20.0                  # 風の変わる速さ（秒）：この秒数たつと、前の値とのつながりが約0.37になる
START, SPREAD = 0.15, 0.12     # かたまりの大きさ：放した所の値（m）と、1m進むごとの広がり（m）
SIDE = 0.15                    # かたまり1つずつの横流れの標準偏差（秒速m）
LINE = 0.02                    # 香ると書く線（木が1秒に放す量を1とした、1立方mあたり）
LIFE = 120                     # かたまりを追う秒数
DISTANCES = (5, 10, 15, 20, 25, 30)

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "draw_first3": [0.4705, 0.5803, 0.0877],
    "side_first3": [1.3188, -0.2487, 0.7688],
    "deg_first3": [19.8222, 6.3656, 8.1893],
    "speed_first3": [0.7524, 0.7502, 0.8865],
    "smell_10m_first3": [0.0174, 0.0243, 0.0272],
    "run1_seconds": [996, 872, 721, 521, 227, 14],
    "deg_sd": 20.149,
    "speed_mean": 1.0006,
    "time_pct": [83.2929, 73.7783, 62.2871, 43.5992, 15.8638, 1.5492],
    "mean_smell": [0.2236, 0.0639, 0.0302, 0.0177, 0.0117, 0.0083],
    "on_mean_5_15_25": [29.1276, 26.8575, 10.9563],
    "off_mean_5_15_25": [5.935, 16.3466, 55.6733],
    "straight_mean": [0.5659, 0.1747, 0.0837, 0.049, 0.0321, 0.0226],
    "straight_reach": 31.9952,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_air(seed=FIELD_SEED, runs=RUNS, minutes=MINUTES, dt=1.0, every=1.0, life=LIFE, change=CHANGE, trees=1):
    """風と、かたまりの横流れのもと（標準正規）を引く。順番は、始めの値（runs×2）→ 1刻みごとの値（runs×刻み×2）→
    横流れ（木×runs×かたまり）。始めの life 秒は、かたまりが行きわたるまでの助走で、数えない。
    every はかたまりを放す間（秒）、dt は動かす・読む刻み（秒）。"""
    rng = np.random.default_rng(seed)
    steps = int(round((life + minutes * 60) / dt)); keep = np.exp(-dt / change)
    turn = np.empty((runs, steps, 2)); now = rng.standard_normal((runs, 2))
    push = rng.standard_normal((runs, steps, 2)) * np.sqrt(1 - keep * keep)
    for i in range(steps):
        if i:
            now = keep * now + push[:, i]
        turn[:, i] = now
    puffs = int(round((life + minutes * 60) / every))
    return dict(turn=turn, side=rng.standard_normal((trees, runs, puffs)), dt=dt, every=every, life=life)


def wind(air, speed=SPEED, turn=TURN, swing=SWING):
    """風の向き（度、0が真の風下向き）と速さ（秒速m）。どちらも runs×刻み（助走も入る）"""
    return turn * air["turn"][:, :, 0], speed * np.exp(swing * air["turn"][:, :, 1] - swing * swing / 2)


def smell(air, points, tree=(0.0, 0.0), which=0, amount=1.0, speed=SPEED, turn=TURN, swing=SWING, side=SIDE,
          start=START, spread=SPREAD):
    """立つ所（点の並び）での濃さ。runs×数える刻み×点。i 番目の刻みの濃さは、その刻みの風で動いたあとに読む"""
    dt, every, life = air["dt"], air["every"], air["life"]
    deg, v = wind(air, speed, turn, swing); a = np.deg2rad(deg)
    runs, steps = v.shape; gap = int(round(every / dt)); first = int(round(life / dt))
    zero = np.zeros((runs, 1))
    X = np.hstack([zero, np.cumsum(v * np.cos(a) * dt, axis=1)])      # 刻みの始まりの位置（木から放した物の動き）
    Y = np.hstack([zero, np.cumsum(v * np.sin(a) * dt, axis=1)])
    W = np.hstack([zero, np.cumsum(v * dt, axis=1)])                  # 進んだ道のり
    pts = np.asarray(points, float) - np.asarray(tree, float)
    out = np.zeros((runs, steps - first, len(pts))); puff = side * air["side"][which]
    for lag in range(1, first + 1):                                   # 放してから lag 刻みたったかたまり
        b0 = (first + 1 - lag + gap - 1) // gap                       # 数える時間に入る、始めのかたまり
        beg = slice(b0 * gap, steps + 1 - lag, gap); end = slice(b0 * gap + lag, steps + 1, gap)
        s = start + spread * (W[:, end] - W[:, beg]); two = -0.5 / (s * s)
        x = X[:, end] - X[:, beg]; y = Y[:, end] - Y[:, beg] + puff[:, b0:b0 + s.shape[1]] * (lag * dt)
        top = amount * every * 2 / ((2 * np.pi) ** 1.5) / (s * s * s)
        into = slice(b0 * gap + lag - first - 1, None, gap)
        for k, (px, py) in enumerate(pts):
            dx = x - px; dy = y - py; q = (dx * dx + dy * dy) * two
            np.maximum(q, -80.0, out=q)                               # 遠すぎるかたまりは0と同じ（計算を軽くする）
            np.exp(q, out=q); q *= top; out[:, into, k] += q
    return out


def puffs_at(air, run, second, tree=(0.0, 0.0), which=0, speed=SPEED, turn=TURN, swing=SWING, side=SIDE, start=START, spread=SPREAD):
    """図のため：数え始めて second 秒目（smell の second/dt−1 番目）に空中にあるかたまりの x・y・大きさ"""
    dt, gap = air["dt"], int(round(air["every"] / air["dt"])); n = int(round((air["life"] + second) / dt))
    deg, v = wind(air, speed, turn, swing); a = np.deg2rad(deg[run, :n]); v = v[run, :n]
    X, Y, W = (np.concatenate([[0.0], np.cumsum(q * dt)]) for q in (v * np.cos(a), v * np.sin(a), v))
    beg = np.arange(0, n, gap); beg = beg[(n - beg) * dt <= air["life"]]; age = (n - beg) * dt
    return (tree[0] + X[n] - X[beg], tree[1] + Y[n] - Y[beg] + side * air["side"][which][run, beg // gap] * age,
            start + spread * (W[n] - W[beg]))


def wind_now(air, **k):
    """数える時間だけの風の向き（度）と速さ"""
    first = int(round(air["life"] / air["dt"])); d, v = wind(air, **k)
    return d[:, first:], v[:, first:]


def downwind(distances=DISTANCES):
    """風下の真ん中の、木からの距離ごとの立つ所"""
    return [(float(d), 0.0) for d in distances]


def pct(x):
    return 100 * float(np.mean(x))


def spread_of(x):
    """通りごとの値の平均と、±1.96×標準誤差（通りを1つの値として数える）"""
    x = np.asarray(x, float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def straight_mean(distance, speed=SPEED, start=START, spread=SPREAD):
    """式：風がまっすぐで一定のとき、真ん中のならした濃さ＝1÷（円周率×大きさの2乗×速さ）"""
    s = start + spread * np.asarray(distance, float)
    return 1 / (np.pi * s * s * speed)


def straight_reach(amount=1.0, line=LINE, speed=SPEED, start=START, spread=SPREAD):
    """式：風がまっすぐで一定のとき、真ん中のならした濃さが線と同じになる距離（m）"""
    return (np.sqrt(amount / (np.pi * line * speed)) - start) / spread


def lengths(flag, value=True):
    """True（または False）が続く長さ（刻みの数）。flag は通り×刻み。返り値は（長さ、端で切れたか）"""
    out, cut = [], []
    for row in np.asarray(flag, bool):
        b = np.flatnonzero(np.diff(row)) + 1; b = np.concatenate([[0], b, [len(row)]]); n = np.diff(b)
        pick = row[b[:-1]] == value; edge = np.zeros(len(n), bool); edge[0] = edge[-1] = True
        out.append(n[pick]); cut.append(edge[pick])
    return np.concatenate(out), np.concatenate(cut)


# ---- 確かめの値 ----
def field_check():
    """共通の場の確かめの値（丸める前）"""
    air = make_air(); deg, v = wind_now(air); c = smell(air, downwind()); h = c > LINE; got = {}
    got["draw_first3"] = [float(x) for x in air["turn"][0, :3, 0]]
    got["side_first3"] = [float(x) for x in air["side"][0, 0, :3]]
    got["deg_first3"] = [float(x) for x in deg[0, :3]]; got["speed_first3"] = [float(x) for x in v[0, :3]]
    got["smell_10m_first3"] = [float(x) for x in c[0, :3, 1]]
    got["run1_seconds"] = [int(x) for x in h[0].sum(0)]
    got["deg_sd"] = float(deg.std()); got["speed_mean"] = float(v.mean())
    got["time_pct"] = [pct(h[:, :, k]) for k in range(len(DISTANCES))]
    got["mean_smell"] = [float(x) for x in c.mean((0, 1))]
    got["on_mean_5_15_25"] = [float(lengths(h[:, :, k])[0].mean()) for k in (0, 2, 4)]
    got["off_mean_5_15_25"] = [float(lengths(h[:, :, k], False)[0].mean()) for k in (0, 2, 4)]
    got["straight_mean"] = [float(x) for x in straight_mean(DISTANCES)]; got["straight_reach"] = float(straight_reach())
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); now = rounded(raw)
    for k in raw:
        print(k, now[k], raw[k], "" if now[k] == FIELD_EXPECTED.get(k) else "← 確かめの値と違う")
    print("全部一致", now == FIELD_EXPECTED)
