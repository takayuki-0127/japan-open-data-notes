"""共通：フォント・保存先・川を流れる葉の共通の場（場の種3765）"""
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


# ---------------- 共通の場（場の種3765） ----------------
# 幅4mのまっすぐな架空の小川に葉を放す。葉は放した所の流れの速さで進みながら、左右へでたらめにゆれる。
# 岸に近い帯に入ると止まることがあり、しばらくするとまた流れる。速さ・ゆれ・止まり方は、どれも作成者が置いたもの。
FIELD_SEED = 3765
LEAVES = 20000                # 1つの放し方で流す葉の数
WIDTH = 4.0                   # 川幅（m）
BANK_SPEED = 0.1              # 岸ぎわの流れの速さ（m/秒）
EXTRA_SPEED = 0.5             # 真ん中で足される速さ（m/秒）。真ん中は 0.6
SHAPE = 2                     # 流れの形：岸ぎわ＋足される速さ×(1−|真ん中からの距離÷川幅の半分|^SHAPE)
SWAY = 0.09                   # 左右のゆれ：1秒後の横のずれの標準偏差（m）。t 秒なら √t 倍
EDGE = 0.2                    # 止まることのある、岸からの帯の幅（m）
CATCH = 0.02                  # 帯の中で止まる割合（1秒あたり）
REST = 60.0                   # 止まっている時間の平均（秒）
DT = 0.25                     # 時間の刻み（秒）
MARKS = (25, 50, 100, 200, 400)   # 着く時刻を読む所（m）
NEAR_BANK = 0.3               # 「岸の近く」は、左の岸からこの距離（m）
BLOCKS = 20                   # 散らばりの幅を出すときの組の数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "mean_flow": 0.4333,
    "random_start_1_to_3": [0.4973, -0.5685, -1.5813],
    "center_leaf_1_to_3_time_100m": [201.241, 347.0658, 225.5707],
    "center_mean_time": [43.6323, 94.2167, 211.6362, 465.9537, 982.8224],
    "center_speed_pct": [132.2239, 122.4673, 109.0405, 99.0524, 93.921],
    "bank_leaf_1_to_3_time_100m": [213.5285, 365.6641, 247.8042],
    "bank_mean_time": [117.2833, 200.833, 343.3735, 606.73, 1125.6012],
    "bank_speed_pct": [49.1906, 57.453, 67.2065, 76.0698, 82.0075],
    "random_leaf_1_to_3_time_100m": [330.6443, 176.3032, 255.2712],
    "random_mean_time": [75.2244, 144.1155, 275.8415, 536.0024, 1054.7369],
    "random_speed_pct": [76.6937, 80.064, 83.6601, 86.1075, 87.5173],
    "random_mean_rest_100m": 34.8399,
    "random_caught_100m": 6048,
    "random_right_100m": 10047,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def band(stat, n, blocks=BLOCKS):
    """stat(葉の番号の範囲) の値と、散らばりの幅。n 枚（組）を番号の順に blocks 組に分け、組ごとの値の
    標準偏差÷√組の数 の2.09倍を、全部で出した値の上下に付ける（2.09は20組のときの95%の倍率）"""
    m = float(stat(slice(0, n)))
    k = n // blocks
    v = np.array([stat(slice(i * k, (i + 1) * k)) for i in range(blocks)], float)
    h = 2.09 * v.std(ddof=1) / np.sqrt(blocks)
    return m, float(m - h), float(m + h)


# ---- 流れ ----
def flow(y, width=WIDTH, shape=SHAPE, bank=BANK_SPEED, extra=EXTRA_SPEED):
    """真ん中から横に y（m）の所の、流れの速さ（m/秒）。左が負、右が正"""
    return bank + extra * (1 - np.abs(np.asarray(y) / (width / 2)) ** shape)


def mean_flow(shape=SHAPE, bank=BANK_SPEED, extra=EXTRA_SPEED):
    """川の表の速さの、幅全体の平均（式）。共通の場では 0.1＋0.5×2/3＝0.4333…"""
    return bank + extra * shape / (shape + 1)


def starts(kind, n=LEAVES, seed=FIELD_SEED, width=WIDTH):
    """放す所。center＝真ん中、bank＝左の岸から30cm、random＝幅全体から同じ確率（種 [seed, 0]）"""
    if kind == "center":
        return np.zeros(n)
    if kind == "bank":
        return np.full(n, -(width / 2 - NEAR_BANK))
    return np.random.default_rng([seed, 0]).uniform(-width / 2, width / 2, n)


def _fold(y, half):
    """岸をこえた分は、岸で折り返す"""
    y = np.where(y > half, 2 * half - y, y)
    return np.where(y < -half, -2 * half - y, y)


# ---- 葉を流す ----
def drift(start, key, marks=MARKS, dt=DT, sway=SWAY, width=WIDTH, edge=EDGE, catch=CATCH, rest=REST,
          shape=SHAPE, bank=BANK_SPEED, extra=EXTRA_SPEED):
    """葉をまとめて流し、marks の所に着くまでを数える。key は乱数の種（並びでもよい）。
    1刻みごとに、まだ流れている葉の数だけ standard_normal・random をこの順に引く（最後の所に着いた葉は外す）。
    順番：①止まっていない葉が横へゆれる（岸で折り返す）②始めと終わりの所の流れの平均で前へ進む
    ③止まっていた葉は、また流れ始めるかを決める。流れていた葉は、帯の中なら止まるかを決める。
    返り値（どれも［所×葉］）：time 着くまでの秒、rest 着くまでに止まっていた秒、side 着いたときの横の所、
    caught 着くまでに一度でも止まったか"""
    rng = np.random.default_rng(key)
    half = width / 2; n = len(start); marks = np.asarray(marks, float); m = len(marks)
    y = np.array(start, float); x = np.zeros(n); lost = np.zeros(n)
    held = np.zeros(n, bool); ever = np.zeros(n, bool); step_no = 0
    nxt = np.zeros(n, int); who = np.arange(n)
    out = {"time": np.zeros((m, n)), "rest": np.zeros((m, n)), "side": np.zeros((m, n)),
           "caught": np.zeros((m, n), bool)}
    p_stop, p_go, s = -np.expm1(-catch * dt), -np.expm1(-dt / rest), sway * np.sqrt(dt)
    v = flow(y, width, shape, bank, extra)
    goal = np.full(n, marks[0])
    while len(who):
        z = rng.standard_normal(len(who)); r = rng.random(len(who))
        y2 = np.where(held, y, _fold(y + s * z, half))
        v2 = flow(y2, width, shape, bank, extra)
        dx = np.where(held, 0.0, 0.5 * (v + v2) * dt)
        x2 = x + dx
        for j in np.nonzero(x2 >= goal)[0]:
            while nxt[j] < m and x2[j] >= marks[nxt[j]]:
                k, w, f = nxt[j], who[j], (marks[nxt[j]] - x[j]) / dx[j]
                out["time"][k, w] = (step_no + f) * dt
                out["rest"][k, w] = lost[j]
                out["side"][k, w] = y[j] + f * (y2[j] - y[j])
                out["caught"][k, w] = ever[j]
                nxt[j] += 1
            goal[j] = marks[nxt[j]] if nxt[j] < m else np.inf
        lost = lost + held * dt
        held = np.where(held, r >= p_go, (half - np.abs(y2) < edge) & (r < p_stop))
        ever = ever | held
        x, y, v = x2, y2, v2; step_no += 1
        done = nxt >= m
        if done.any():
            a = ~done
            who, x, y, v, lost, held, ever, nxt, goal = (q[a] for q in (who, x, y, v, lost, held, ever, nxt, goal))
    return out


def follow(start, key, seconds, every, dt=DT, sway=SWAY, width=WIDTH, edge=EDGE, catch=CATCH, rest=REST,
           shape=SHAPE, bank=BANK_SPEED, extra=EXTRA_SPEED):
    """葉を seconds 秒のあいだ追い、every 秒ごとに、進んだ長さ x・横の所 y・止まっているか held を返す
    （［時刻×葉］、0秒を含む）。動かし方と乱数の順番は drift と同じで、葉は外さない"""
    rng = np.random.default_rng(key)
    half = width / 2; n = len(start)
    y = np.array(start, float); x = np.zeros(n); held = np.zeros(n, bool)
    p_stop, p_go, s = -np.expm1(-catch * dt), -np.expm1(-dt / rest), sway * np.sqrt(dt)
    v = flow(y, width, shape, bank, extra); gap = round(every / dt)
    xs, ys, hs = [x.copy()], [y.copy()], [held.copy()]
    for i in range(1, round(seconds / dt) + 1):
        z = rng.standard_normal(n); r = rng.random(n)
        y2 = np.where(held, y, _fold(y + s * z, half))
        v2 = flow(y2, width, shape, bank, extra)
        x = x + np.where(held, 0.0, 0.5 * (v + v2) * dt)
        held = np.where(held, r >= p_go, (half - np.abs(y2) < edge) & (r < p_stop))
        y, v = y2, v2
        if i % gap == 0:
            xs.append(x.copy()); ys.append(y.copy()); hs.append(held.copy())
    return np.array(xs), np.array(ys), np.array(hs)


def speed_pct(time, length, shape=SHAPE):
    """葉の速さ（進んだ長さ÷着くまでの時間の平均）が、川の表の速さの平均の何%か"""
    return 100 * length / np.mean(time) / mean_flow(shape)


# ---- 乱数を使わない別の計算（確かめ用） ----
def _cells(start, width, cells):
    """横を cells 個に区切り、始めの葉の割合を作る。start は center・bank・random・left（左半分）か、横の所の数値"""
    dy = width / cells; mid = -width / 2 + dy * (np.arange(cells) + 0.5); p = np.zeros(cells)
    if start == "random":
        p[:] = 1 / cells
    elif start == "left":
        p[mid < 0] = 2 / cells
    else:
        y0 = {"center": 0.0, "bank": -(width / 2 - NEAR_BANK)}.get(start, start)
        f = (y0 - mid[0]) / dy; i = min(int(np.floor(f + 1e-9)), cells - 2); w = f - i
        p[i], p[i + 1] = 1 - w, w
    return dy, mid, p


def _spread(cells, dy, sway):
    """横へのゆれを、となりのますとのやりとりに直した行列（岸の外へは出ない）"""
    a = np.diag(np.full(cells - 1, 1.0), 1) + np.diag(np.full(cells - 1, 1.0), -1)
    a -= np.diag(a.sum(axis=0))
    return a * (sway ** 2 / 2) / dy ** 2


def by_length(start, lengths, sway=SWAY, width=WIDTH, edge=EDGE, catch=CATCH, rest=REST, shape=SHAPE,
              bank=BANK_SPEED, extra=EXTRA_SPEED, cells=400):
    """進んだ長さを軸にした計算。返り値は所ごとの、着く時間の平均・止まった時間の平均・右半分にいる割合・
    一度も止まらない割合"""
    dy, mid, p = _cells(start, width, cells)
    u = flow(mid, width, shape, bank, extra); g = _spread(cells, dy, sway) / np.sqrt(u)[:, None] / np.sqrt(u)
    near = (width / 2 - np.abs(mid) < edge).astype(float)
    lam, vec = np.linalg.eigh(g); lam = np.minimum(lam, 0)
    lam2, vec2 = np.linalg.eigh(g - np.diag(catch * near / u)); root = np.sqrt(u); res = []
    for length in lengths:
        c = vec.T @ (p / root)
        now = root * (vec @ (np.exp(lam * length) * c))
        safe = np.where(lam < -1e-12, lam, -1.0)
        total = root * (vec @ (np.where(lam < -1e-12, np.expm1(lam * length) / safe, length) * c))
        never = root * (vec2 @ (np.exp(lam2 * length) * (vec2.T @ (p / root))))
        stop = float((total * catch * rest * near / u).sum())
        res.append({"time": float((total / u).sum()) + stop, "rest": stop,
                    "right": float(now[mid > 0].sum()), "never": float(never.sum())})
    return res


def by_time(start, seconds, within, sway=SWAY, width=WIDTH, edge=EDGE, catch=CATCH, rest=REST, cells=400, dt=0.25):
    """時間を軸にした計算。0秒から1秒ごとの、岸から within（m）以内にいる葉の割合を返す"""
    dy, mid, p = _cells(start, width, cells)
    near = np.diag((width / 2 - np.abs(mid) < edge).astype(float)); eye = np.eye(cells)
    a = np.block([[_spread(cells, dy, sway) - catch * near, eye / rest], [catch * near, -eye / rest]])
    one = np.linalg.matrix_power(np.linalg.inv(np.eye(2 * cells) - a * dt), round(1 / dt))
    q = np.concatenate([p, np.zeros(cells)]); zone = np.tile(width / 2 - np.abs(mid) < within, 2)
    out = [q[zone].sum()]
    for _ in range(int(seconds)):
        q = one @ q; out.append(q[zone].sum())
    return np.array(out)


def long_run(width=WIDTH, edge=EDGE, catch=CATCH, rest=REST, shape=SHAPE):
    """とても長く流したときの、葉の速さ÷川の表の速さの平均（式）。1÷(1＋帯の割合×止まる割合×止まる時間)"""
    return 1 / (1 + 2 * edge / width * catch * rest)


# ---- 共通の場 ----
RELEASES = ("center", "bank", "random")


def field(seed=FIELD_SEED, n=LEAVES, marks=MARKS, which=RELEASES, **kw):
    """3つの放し方（種 [seed, 1]・[seed, 2]・[seed, 3]）で葉を流す。返り値は {放し方: drift の返り値}"""
    return {k: drift(starts(k, n, seed, kw.get("width", WIDTH)), [seed, RELEASES.index(k) + 1], marks, **kw)
            for k in which}


def field_check(f=None):
    """共通の場の確かめの値（丸める前）"""
    f = field() if f is None else f
    got = {"mean_flow": mean_flow(), "random_start_1_to_3": [float(v) for v in starts("random")[:3]]}
    for k in RELEASES:
        got[k + "_leaf_1_to_3_time_100m"] = [float(v) for v in f[k]["time"][2, :3]]
        got[k + "_mean_time"] = [float(v) for v in f[k]["time"].mean(axis=1)]
        got[k + "_speed_pct"] = [float(speed_pct(t, m)) for t, m in zip(f[k]["time"], MARKS)]
    got["random_mean_rest_100m"] = float(f["random"]["rest"][2].mean())
    got["random_caught_100m"] = int(f["random"]["caught"][2].sum())
    got["random_right_100m"] = int((f["random"]["side"][2] > 0).sum())
    return got


def rounded(d, nd=4):
    r = lambda v: v if isinstance(v, (int, str)) else round_half_up(v, nd)
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in d.items()}
