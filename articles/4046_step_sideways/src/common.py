"""共通：フォント・保存先・山並みの見え方の共通の場（場の種4041）"""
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


# ---------------- 共通の場（場の種4041） ----------------
# 平らな原の真ん中（原点）に人が立ち、まわり5〜50kmの輪の中に山が60、広さに均しくでたらめに並ぶ。
# 山は1つの盛り上がり。頂から半値の幅 w だけ離れると、高さが半分になる。地面の高さは、そこでいちばん高い山の高さ（足し合わせない）。
# 目は、立つ所の地面より100m上。立つ所の地面が150mを超える原は、山を全部引き直す。
# 遠い所は、丸みと光の曲がりの分だけ 距離²÷(2×7,300km) 沈む。
FIELD_SEED = 4041
N = 60
NEAR, FAR = 5_000.0, 50_000.0          # 山のある輪（m）
MID_H, SPREAD_H = 700.0, 0.45          # 高さの真ん中の値（m）と、対数のばらつき
WIDE, WIDE_LOW, WIDE_HIGH = 2.5, 0.7, 1.3   # 半値の幅＝高さ×2.5×（0.7〜1.3の一様）
EYE = 100.0                            # 目の高さ（立つ所の地面から、m）
STAND_MAX = 150.0                      # 立つ所の地面の高さの上限（m）
ROUND_R = 7_300_000.0                  # 沈みに使う半径（m）
STEP = 150.0                           # 見る線の刻み（m）
LN2 = float(np.log(2.0))

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_dist3_km": [29.3397, 45.3981, 40.508],
    "run1_height3_m": [607.7419, 353.23, 784.7202],
    "run1_width3_m": [1148.0727, 693.1322, 1469.1819],
    "run1_eye_m": 100.0,
    "run1_angle3_deg": [0.8763, 0.1414, 0.8095],
    "run1_seen": 28,
    "run1_buried": 6,
    "run1_bumps": 19,
    "run1_sky_max_deg": 4.0097,
    "mean_height_m": 778.5005,
    "redrawn_total": 19,
    "mean_open": 55.91,
    "mean_seen": 29.335,
    "highest_looks_highest_pct": 12.0,
    "mean_hidden_of_top5": 1.26,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 山の形 ----
def fall(d2, w, shape="round"):
    """頂からの距離の2乗 d2 での高さの割合。どの形も、距離 w でちょうど半分"""
    if shape == "round":                       # なだらかな盛り上がり（共通の場）
        return np.exp(-LN2 * d2 / w ** 2)
    if shape == "point":                       # 頂がとがり、裾が長い
        return np.exp(-LN2 * np.sqrt(d2) / w)
    if shape == "tail":                        # 頂は丸く、裾がとても長い
        return 1.0 / (1.0 + d2 / w ** 2)
    if shape == "cone":                        # まっすぐな斜面。距離 2w で地面
        return np.maximum(0.0, 1.0 - np.sqrt(d2) / (2 * w))
    raise ValueError(shape)


def ground(q, x, h, w, shape="round"):
    """点 q（…, 2）の地面の高さ（いちばん高い山のもの。山がなければ0）"""
    q = np.asarray(q, dtype=float)
    d2 = ((q[..., None, :] - x) ** 2).sum(-1)
    return (h * fall(d2, w, shape)).max(-1)


# ---- 場を作る ----
def place_ring(rng, n):
    """輪の中に、広さに均しく n の山を置く。距離の n 個、向きの n 個の順に引く"""
    R = np.sqrt(rng.uniform(NEAR ** 2, FAR ** 2, n)); a = rng.uniform(0, 2 * np.pi, n)
    return np.c_[R * np.cos(a), R * np.sin(a)]


def make_field(r, n=N, wide=WIDE, sd=SPREAD_H, mid=MID_H, shape="round", seed=FIELD_SEED, place=place_ring, check_wide=None, size_sd=None):
    """r 番目の原（0から）。乱数の種は [seed, r]。place（距離・向き）→ 高さの標準正規 n 個 → 幅の一様 n 個、の順に引く。
    立つ所の地面が150mを超えたら、同じ乱数の続きで全部引き直す。check_wide を渡すと、その広がりで150mの条件を見る。
    返り値：場所 x（m）、高さ h、半値の幅 w、引き直した回数"""
    rng = np.random.default_rng([seed, r]); again = 0
    while True:
        x = place(rng, n); h = mid * np.exp(sd * rng.standard_normal(n)); u = rng.uniform(WIDE_LOW, WIDE_HIGH, n)
        if ground(np.zeros(2), x, h, (check_wide or wide) * h * u, shape) <= STAND_MAX:
            return x, h, wide * h * u, again
        again += 1


# ---- 見る ----
def tilt(e, d, eye, sink=True):
    """高さ e・距離 d の点を見上げる角度（度。水平が0、下がマイナス）。eye は目の高さ（m、もとの地面から）"""
    return np.rad2deg(np.arctan((e - eye - (d * d / (2 * ROUND_R) if sink else 0.0)) / d))


def buried(x, h, w, shape="round"):
    """頂がほかの山の斜面の中に埋もれている山（真偽）。頂として数えない"""
    z = h * fall(((x[:, None] - x[None]) ** 2).sum(-1), w, shape); np.fill_diagonal(z, 0.0)
    return z.max(1) > h


def look(o, eye, x, h, w, shape="round", step=STEP, sink=True, back=False, wall=None, shoulder=False):
    """o に立ち、目の高さ eye（m、もとの地面から）で、1つずつの頂へ線を引く。
    頂までの線の上に、頂より高く見える地面があれば隠れる。自分の山の肩は、自分の頂を隠さないと決める。
    shoulder=True は、手前の肩が頂より高く見える山では、その肩のいちばん高く見える所を頂の代わりにする（確かめ用）。
    返り値：見える（真偽）、見上げる角度、距離、埋もれている（真偽）。back=True なら、頂の向こうに頂より高く見える地面がない（空を背にする）かも。
    wall=(場所, 高さ, 幅) を渡すと、頂としては数えず、隠すだけの山として足す（自分の立つ山の肩を入れるとき）"""
    n = len(h); v = x - np.asarray(o, dtype=float); D = np.hypot(v[:, 0], v[:, 1]); ang = tilt(h, D, eye, sink)
    bur = buried(x, h, w, shape); seen = np.zeros(n, bool); sky = np.zeros(n, bool)
    end = 65_000.0 if back else D.max(); s = np.arange(step, end, step)
    V, H, W, V2 = v, h, w, D ** 2
    if wall is not None:
        V = np.vstack([v, np.atleast_2d(wall[0]) - np.asarray(o, dtype=float)]); H = np.append(h, wall[1]); W = np.append(w, wall[2]); V2 = (V ** 2).sum(1)
    for i in np.flatnonzero(~bur):
        g = s if back else s[s < D[i] - 1]
        t = V @ (v[i] / D[i]); p2 = np.maximum(V2 - t ** 2, 0.0)
        m = H * fall(p2, W, shape) > 1.0; m[i] = False      # 線の上のどこでも1m以下の山は、平らな地面と同じに扱う
        z = np.zeros(len(g)) if not m.any() else (H[m, None] * fall(p2[m, None] + (g - t[m, None]) ** 2, W[m, None], shape)).max(0)
        a = tilt(z, g, eye, sink); f = g < D[i] - 1
        if shoulder:
            own = tilt(h[i] * fall((g[f] - D[i]) ** 2, w[i], shape), g[f], eye, sink); j = int(own.argmax())
            if own[j] > ang[i]:
                ang[i] = own[j]; f = g < g[j]
        seen[i] = not (a[f] > ang[i]).any()
        if back:
            sky[i] = not (a[g > D[i] + 1] > ang[i]).any()
    return (seen, ang, D, bur, sky) if back else (seen, ang, D, bur)


def stand(x, h, w, o=(0.0, 0.0), up=EYE, shape="round"):
    """o に立つ人の目の高さ（もとの地面から、m）"""
    return up + float(ground(np.asarray(o, dtype=float), x, h, w, shape))


def skyline(eye, x, h, w, turn=0.5, step=STEP, shape="round", sink=True, o=(0.0, 0.0)):
    """空との境の線。向き turn 度おきに65kmまで見て、いちばん高く見える地面の角度と、それを持つ山の番号を返す。
    平らな地平より0.02度以上高くない向きは、番号を −1 にする"""
    a = np.deg2rad(np.arange(round(360 / turn)) * turn); s = np.arange(step, 65_000.0, step)
    v = x - np.asarray(o, dtype=float); D2 = (v ** 2).sum(1); top = np.empty(len(a)); who = np.empty(len(a), int)
    flat = tilt(0.0, s, eye, sink).max()
    for k, b in enumerate(a):
        t = v @ np.array([np.cos(b), np.sin(b)]); p2 = np.maximum(D2 - t ** 2, 0.0)
        best = h * fall(p2, w, shape); m = np.flatnonzero(best > 1.0)      # この向きで1mより高くなる山だけ
        if len(m) == 0:
            top[k], who[k] = flat, -1; continue
        z = h[m, None] * fall(p2[m, None] + (s - t[m, None]) ** 2, w[m, None], shape)
        g = z.max(0); ang = tilt(g, s, eye, sink); j = int(ang.argmax())
        top[k] = ang[j]; who[k] = m[z[:, j].argmax()] if ang[j] > flat + 0.02 else -1
    return np.rad2deg(a), top, who


def bumps(top, who, dip=0.1):
    """空との境の線の出っぱりの数（平らな地平は除く）。となりの出っぱりとの間が dip 度以上くぼまなければ、1つに見えると数える。
    dip=0 なら、両どなりの向きより高い所を全部数える（向きの刻みを細かくすると増えるので、確かめ用）"""
    if dip <= 0:
        return int(((top > np.roll(top, 1)) & (top >= np.roll(top, -1)) & (who >= 0)).sum())
    k = int(np.argmax(top)); t = np.roll(top, -k); w = np.roll(who, -k)      # いちばん高い向きから1周する
    n = int(w[0] >= 0); low = t[0]; high = t[0]; at = 0; up = False
    for i in range(1, len(t) + 1):
        v = t[i % len(t)]
        if up:
            if v > high:
                high, at = v, i % len(t)
            if high - v >= dip:
                n += int(w[at] >= 0); low, up = v, False
        else:
            low = min(low, v)
            if v - low >= dip:
                high, at, up = v, i % len(t), True
    return n


def by_direction(x, seen):
    """見える頂の番号を、見える向きの順（反時計まわり）に並べる"""
    i = np.flatnonzero(seen)
    return i[np.argsort(np.arctan2(x[i, 1], x[i, 0]))]


# ---- ほかの場面の置き方 ----
def make_range(r, n=20, length=30_000.0, side=1_500.0, centre=25_000.0, wide=WIDE, sd=SPREAD_H, mid=MID_H, shape="round", seed=FIELD_SEED):
    """長さ30kmの列に並ぶ20の山。列にそう場所（一様 n 個）→ 横のずれ（標準偏差1.5kmの標準正規 n 個）→ 高さ → 幅 の順に引く。
    同じ列を、横から見る置き方と、端の方から見る置き方（列の真ん中のまわりに90度回す）の2つの場所を返す"""
    rng = np.random.default_rng([seed, 10, r])
    while True:
        s = rng.uniform(-length / 2, length / 2, n); e = side * rng.standard_normal(n)
        h = mid * np.exp(sd * rng.standard_normal(n)); w = wide * h * rng.uniform(WIDE_LOW, WIDE_HIGH, n)
        a, b = np.c_[centre + e, s], np.c_[centre + s, e]
        if max(ground(np.zeros(2), a, h, w, shape), ground(np.zeros(2), b, h, w, shape)) <= STAND_MAX:
            return a, b, h, w


def look_from_top(i, x, h, w, shape="round", up=2.0, own=False, step=STEP):
    """i 番目の山の頂に立ち（目は頂の up m 上）、ほかの頂が見えるか。own=False は、頂のまわりを歩いて自分の山の肩にじゃまされない見方、
    own=True は、頂の1点から動かず、自分の山の肩にも隠される見方。返り値：見える（ほかの山の順の真偽）"""
    m = np.arange(len(h)) != i
    return look(x[i], h[i] + up, x[m], h[m], w[m], shape, step, wall=(x[i], h[i], w[i]) if own else None)[0]


def move_to(x, h, w, far, shape="round"):
    """far（m）横へ動いた先。東・北・西・南の順に試し、地面が150m以下の最初の所。なければ None"""
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        o = np.array([c * far, s * far], dtype=float)
        if ground(o, x, h, w, shape) <= STAND_MAX:
            return o
    return None


# ---- 確かめの値 ----
def field_check(runs=200):
    """共通の場の確かめの値（丸める前）"""
    got = {}; n_seen, n_open, again, first, hid5, mean_h = [], [], [], [], [], []
    for r in range(runs):
        x, h, w, g = make_field(r); eye = stand(x, h, w); seen, ang, D, bur = look((0, 0), eye, x, h, w)
        if r == 0:
            got["run1_dist3_km"] = [float(v) / 1000 for v in np.hypot(x[:3, 0], x[:3, 1])]
            got["run1_height3_m"] = [float(v) for v in h[:3]]; got["run1_width3_m"] = [float(v) for v in w[:3]]
            got["run1_eye_m"] = eye; got["run1_angle3_deg"] = [float(v) for v in ang[:3]]
            got["run1_seen"] = int(seen.sum()); got["run1_buried"] = int(bur.sum())
            t, top, who = skyline(eye, x, h, w, turn=0.25)
            got["run1_bumps"] = bumps(top, who); got["run1_sky_max_deg"] = float(top.max())
        n_seen.append(seen.sum()); n_open.append((~bur).sum()); again.append(g); mean_h.append(h.mean())
        first.append(int(np.where(seen, ang, -99).argmax() == h.argmax())); hid5.append(int((~seen[np.argsort(-h)[:5]]).sum()))
    got["mean_height_m"] = float(np.mean(mean_h)); got["redrawn_total"] = int(np.sum(again))
    got["mean_open"] = float(np.mean(n_open)); got["mean_seen"] = float(np.mean(n_seen))
    got["highest_looks_highest_pct"] = 100 * float(np.mean(first)); got["mean_hidden_of_top5"] = float(np.mean(hid5))
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); now = rounded(raw)
    for k in raw:
        print(k, now[k], raw[k], "" if now[k] == FIELD_EXPECTED.get(k) else "← 確かめの値と違う")
    print("全部一致", now == FIELD_EXPECTED)
