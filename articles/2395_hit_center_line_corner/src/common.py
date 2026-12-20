"""共通：フォント・保存先・企画133の共通の場（場の種2385）"""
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


# ---------------- 企画133 共通の場（場の種2385） ----------------
# 架空の面（2次元）。弾（丸い物）がまっすぐ一定の速さで壁へ向かう。長さは架空の単位、時間は秒。
# 壁は x=0〜w の帯（y 方向には切れ目なく続く）。弾の「大きさ」は直径 s（半径 s/2）。
FIELD_SEED = 2385
ROUNDS = 1000                  # 面の数（大枠の10,000回を1,000回に減らした。KBRIEF_133.md 参照）
N_SHOTS = 2000                 # 1面の弾の数
SIZE_MIN, SIZE_MAX = 2.0, 20.0         # 大きさ（直径）：一様
SPEED_MIN, SPEED_MAX = 50.0, 3000.0    # 速さ（1秒あたり）：一様
WALLS = np.array([5, 10, 15, 20, 25, 30, 35, 40], dtype=float)   # 壁の厚さ：8種類から等しい割合
ANGLE_MAX = 30.0               # 向き：壁に垂直な向きからのずれ θ（度）、−30〜30 の一様
GAP = 100.0                    # 撃った時の、弾の前の端から壁の面までの距離（x の向き）
HZ = 60                        # 既定の刻み：1秒に60回
T_MAX = 10.0                   # 刻みの時刻を作る長さ（秒）。どの弾も4秒より前に壁を抜ける

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_133.md の「共通の場の確かめの値」）
    "r1_s_first3": [8.227, 15.136, 14.402], "r1_v_first3": [1301.837, 2287.812, 1062.898],
    "r1_w_first3": [35.0, 15.0, 40.0], "r1_theta_first3": [-29.719, 27.195, 11.606],
    "r1_ph_first3": [0.8897, 0.9392, 0.7447], "mean_s": 10.9982, "mean_v": 1525.396, "mean_w": 22.5009,
    "miss_pct_30": 31.3097, "r1_miss_n_60": 199, "r1_first3_miss_60": [False, False, False],
    "mean_miss_per_round_60": 206.357, "mean_delay_ms_60": 7.8186, "mean_depth_60": 10.2797,
    "miss_pct_line_60": 0.0, "miss_pct_60": 10.3179, "miss_pct_120": 1.7354,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, rounds=ROUNDS, n=N_SHOTS):
    """場を作る。乱数を引く順番（np.random.default_rng(seed)、どれも形 (rounds, n)、面1の弾1から順に行ごと）：
    ① 大きさ s：一様(2, 20)
    ② 速さ v：一様(50, 3000)
    ③ 壁の厚さ w：整数 0〜7 を等しい割合（rng.integers(0, 8)）→ WALLS[番号]＝5・10・…・40
    ④ 向き θ（度）：一様(−30, 30)
    ⑤ 撃つ時刻の位相 ph：一様[0, 1)。撃つ時刻＝ph×（刻みの並びの1周の長さ）
    返り値 dict：s, v, w, theta, ph"""
    rng = np.random.default_rng(seed)
    s = rng.uniform(SIZE_MIN, SIZE_MAX, (rounds, n))
    v = rng.uniform(SPEED_MIN, SPEED_MAX, (rounds, n))
    w = WALLS[rng.integers(0, len(WALLS), (rounds, n))]
    theta = rng.uniform(-ANGLE_MAX, ANGLE_MAX, (rounds, n))
    ph = rng.random((rounds, n))
    return dict(s=s, v=v, w=w, theta=theta, ph=ph)


def tick_times(hz=HZ, pattern=(1,), t_max=T_MAX):
    """刻みの時刻（秒）の並び。1刻みの長さは pattern[i]/hz を順にくり返す（既定は一定の 1/hz）。
    最初の刻みは時刻0。返り値：(ticks, period)。period＝sum(pattern)/hz（1周の長さ）"""
    d = np.asarray(pattern, dtype=float) / hz
    period = d.sum()
    reps = int(np.ceil(t_max / period)) + 2
    ticks = np.concatenate([[0.0], np.cumsum(np.tile(d, reps))])
    return ticks, period


def slab_interval(F, period, s=None, v=None, w=None, theta=None, gap=GAP):
    """壁（帯）と弾が重なっている時間 [t_in, t_out]（本当の当たり。細かく刻んだ連続の動きでの値）。
    撃つ時刻 t0＝ph×period。x の向きの速さ vx＝v·cosθ。
    t_in＝t0＋gap/vx（弾の前の端が壁の面に触れる時刻）、t_out＝t_in＋(w＋s)/vx（弾の後ろの端が壁を抜ける時刻）。
    s・v・w・theta は場の値を置きかえるとき（スカラーか同じ形）に渡す"""
    s = F["s"] if s is None else s
    v = F["v"] if v is None else v
    w = F["w"] if w is None else w
    th = F["theta"] if theta is None else theta
    vx = v * np.cos(np.deg2rad(th))
    t_in = F["ph"] * period + gap / vx
    t_out = t_in + (w + s) / vx
    return t_in, t_out, vx


def detect(t_in, t_out, ticks, mode="end"):
    """刻みごとの確かめ。
    mode="end"：刻みの終わりの位置だけで重なりを見る。t_in 以後の最初の刻み t_det が t_out 以下なら当たりと分かる。
    mode="line"：前の刻みの位置から今の位置までの線（弾の大きさ込み）で見る。止まった壁なら必ず当たりと分かり、
                 分かる時刻は t_in を含む刻みの終わり（= t_in 以後の最初の刻み）。
    返り値：(found bool, t_det 秒。見逃しは nan)"""
    i = np.searchsorted(ticks, t_in, side="left")
    t_det = ticks[i]
    found = np.ones(t_in.shape, bool) if mode == "line" else (t_det <= t_out)
    return found, np.where(found, t_det, np.nan)


def rect_interval(x0, y0, ux, uy, v, xmin, xmax, ymin, ymax, r):
    """まっすぐ動く丸（中心 (x0,y0)、向き (ux,uy) の単位ベクトル、速さ v、半径 r）が、
    長方形 [xmin,xmax]×[ymin,ymax] と重なる時間 [t_in, t_out]（時刻0＝出発）。重ならなければ nan。
    r=0 なら中心の点（真ん中の線）だけで見る。丸めた長方形（長方形を r だけ太らせた形）は凸なので、
    重なる時間は1つの区間になる"""
    x0, y0, ux, uy, v, r = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in (x0, y0, ux, uy, v, r)])
    vx, vy = ux * v, uy * v
    tin = np.full(x0.shape, np.inf); tout = np.full(x0.shape, -np.inf)

    def box(ax0, ax1, ay0, ay1):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1x = (ax0 - x0) / vx; t2x = (ax1 - x0) / vx
            t1y = (ay0 - y0) / vy; t2y = (ay1 - y0) / vy
        lo_x = np.where(vx == 0, np.where((x0 >= ax0) & (x0 <= ax1), -np.inf, np.inf), np.minimum(t1x, t2x))
        hi_x = np.where(vx == 0, np.where((x0 >= ax0) & (x0 <= ax1), np.inf, -np.inf), np.maximum(t1x, t2x))
        lo_y = np.where(vy == 0, np.where((y0 >= ay0) & (y0 <= ay1), -np.inf, np.inf), np.minimum(t1y, t2y))
        hi_y = np.where(vy == 0, np.where((y0 >= ay0) & (y0 <= ay1), np.inf, -np.inf), np.maximum(t1y, t2y))
        return np.maximum(lo_x, lo_y), np.minimum(hi_x, hi_y)

    def circ(cx, cy):
        dx, dy = x0 - cx, y0 - cy
        a = vx * vx + vy * vy; bq = 2 * (dx * vx + dy * vy); c = dx * dx + dy * dy - r * r
        disc = bq * bq - 4 * a * c
        sq = np.sqrt(np.where(disc >= 0, disc, 0.0))
        lo = np.where(disc >= 0, (-bq - sq) / (2 * a), np.inf)
        hi = np.where(disc >= 0, (-bq + sq) / (2 * a), -np.inf)
        return lo, hi

    pieces = [box(xmin - r, xmax + r, ymin, ymax), box(xmin, xmax, ymin - r, ymax + r)]
    if np.any(r > 0):
        pieces += [circ(xmin, ymin), circ(xmin, ymax), circ(xmax, ymin), circ(xmax, ymax)]
    for lo, hi in pieces:
        ok = (hi >= lo) & (hi >= 0)
        tin = np.where(ok, np.minimum(tin, np.maximum(lo, 0)), tin)
        tout = np.where(ok, np.maximum(tout, hi), tout)
    hit = tout >= tin
    return np.where(hit, tin, np.nan), np.where(hit, tout, np.nan)


def seg_point_dist(ax, ay, bx, by, px, py):
    """線分 A→B と点 P の距離（2つとも動く物の「線で確かめる」に使う）"""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(L2 > 0, ((px - ax) * dx + (py - ay) * dy) / L2, 0.0)
    t = np.clip(t, 0, 1)
    return np.hypot(ax + t * dx - px, ay + t * dy - py)


def field_check(F=None):
    """共通の場の確かめの値（既定：1秒に60回、刻みの終わりの位置だけで確かめる）"""
    F = make_field() if F is None else F
    got = {
        "r1_s_first3": [round_half_up(x, 3) for x in F["s"][0, :3]],
        "r1_v_first3": [round_half_up(x, 3) for x in F["v"][0, :3]],
        "r1_w_first3": [float(x) for x in F["w"][0, :3]],
        "r1_theta_first3": [round_half_up(x, 3) for x in F["theta"][0, :3]],
        "r1_ph_first3": [round_half_up(x, 4) for x in F["ph"][0, :3]],
        "mean_s": round_half_up(F["s"].mean(), 4), "mean_v": round_half_up(F["v"].mean(), 3),
        "mean_w": round_half_up(F["w"].mean(), 4),
    }
    for hz in (30, 60, 120):
        ticks, per = tick_times(hz)
        t_in, t_out, vx = slab_interval(F, per)
        found, t_det = detect(t_in, t_out, ticks, "end")
        miss = ~found
        if hz == 60:
            got["r1_miss_n_60"] = int(miss[0].sum())
            got["r1_first3_miss_60"] = [bool(x) for x in miss[0, :3]]
            got["mean_miss_per_round_60"] = round_half_up(miss.sum(axis=1).mean(), 3)
            dl = (t_det - t_in)[found] * 1000
            got["mean_delay_ms_60"] = round_half_up(dl.mean(), 4)
            got["mean_depth_60"] = round_half_up((vx * (t_det - t_in))[found].mean(), 4)
            fl, _ = detect(t_in, t_out, ticks, "line")
            got["miss_pct_line_60"] = round_half_up(100 * (~fl).mean(), 4)
        got[f"miss_pct_{hz}"] = round_half_up(100 * miss.mean(), 4)
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
