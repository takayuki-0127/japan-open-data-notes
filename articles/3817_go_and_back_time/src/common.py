"""共通：フォント・保存先・四つの棒の仕掛けの共通の場（場の種3813）"""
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


# ---------------- 共通の場（場の種3813） ----------------
# 4本の棒をピンで四角い輪につなぐ架空の木の仕掛け。1本を台に止め、となりの短い棒を手で1回りさせる。
# 棒の並びは、いつも a＝回す棒、b＝つなぐ棒、c＝ゆれる棒、d＝台の棒（cm）。棒の太さは考えない。
FIELD_SEED = 3813
DRAWS = 200_000                # でたらめに選ぶ4本の組
SETS = 20_000                  # 主に見る組（回す棒がいちばん短く、1回りできる組を、出た順に）
LOW, HIGH = 5.0, 20.0          # 棒の長さの範囲（cm）
STEPS = 720                    # 1回りを分ける数（0.5度おき）
BATCH = 2_000                  # まとめて計算する組の数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "set1_bars": [7.0267, 9.3268, 8.9253, 11.0257],
    "set2_bars": [5.1378, 7.9431, 8.4526, 7.7467],
    "set1_to_5_swing": [104.2426, 88.3091, 61.5708, 38.8984, 95.9736],
    "set1_to_5_go_back": [1.1108, 1.9195, 1.8405, 1.2888, 1.6003],
    "draws_some_bar_turns": 99906,
    "draws_hand_bar_turns": 50349,
    "draws_swings": 25277,
    "mean_bars": [8.0207, 14.9957, 14.9944, 14.997],
    "mean_swing": 82.8418,
    "median_swing": 79.4877,
    "swing_10pct": 48.657,
    "swing_90pct": 122.0543,
    "median_go_back": 1.5176,
    "tight_sets": 14541,
    "median_peak_over_mean": 3.0718,
    "mean_near_ends_pct": 32.0494,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 幅 ----
def share_band(hit):
    """当てはまる割合（%）と幅（割合±1.96×標準誤差）"""
    h = np.asarray(hit, float); p = h.mean(); e = 1.96 * np.sqrt(p * (1 - p) / len(h))
    return float(p * 100), float((p - e) * 100), float((p + e) * 100)


def median_band(x):
    """真ん中の値と幅（並べた順の番号を、半分±1.96×√個数÷2 だけずらした所の値）"""
    x = np.sort(np.asarray(x, float)); n = len(x); e = 1.96 * np.sqrt(n) / 2
    return float(q_inv(x, 0.5)), float(x[max(int(np.floor(n / 2 - e)), 0)]), float(x[min(int(np.ceil(n / 2 + e)), n - 1)])


def median_ratio_band(x, y, seed, times=400):
    """同じ組の2つの値の、真ん中の値どうしの割り算 x÷y と幅（組を引き直した400回の2.5%点と97.5%点）"""
    x, y = np.asarray(x, float), np.asarray(y, float); rng = np.random.default_rng([seed, 9]); v = []
    for _ in range(times):
        i = rng.integers(0, len(x), len(x)); v.append(q_inv(x[i], 0.5) / q_inv(y[i], 0.5))
    return float(q_inv(x, 0.5) / q_inv(y, 0.5)), float(q_inv(v, 0.025)), float(q_inv(v, 0.975))


# ---- 組を選ぶ ----
def draw_bars(seed=FIELD_SEED, draws=DRAWS, low=LOW, high=HIGH, how="flat"):
    """4本の棒の長さ［組×4］。how："flat"＝どの長さも同じ出やすさ、"short"＝短い棒ほど出やすい（長さの対数が同じ出やすさ）、
    "whole"＝1cm おきの長さだけ。乱数は random((draws, 4)) を1回だけ引く"""
    u = np.random.default_rng([seed, 0]).random((draws, 4))
    if how == "short":
        return low * (high / low) ** u
    if how == "whole":
        return low + np.floor(u * (high - low + 1))
    return low + (high - low) * u


def some_bar_turns(q):
    """どれか1本が、となりの棒に対して1回りできるか：いちばん短い＋いちばん長い ＜ 残り2本の合計"""
    s = np.sort(q, 1)
    return s[:, 0] + s[:, 3] < s[:, 1] + s[:, 2]


def hand_bar_turns(q):
    """回す棒 a が、台に対して1回りできるか：上の決まりに合い、いちばん短いのが a か d"""
    return some_bar_turns(q) & (np.minimum(q[:, 0], q[:, 3]) < np.minimum(q[:, 1], q[:, 2]))


def swings(q):
    """回す棒 a だけがいちばん短く、1回りできて、反対側の棒 c が行ったり来たりするか"""
    return some_bar_turns(q) & (q[:, 0] < q[:, 1:].min(1))


def field(seed=FIELD_SEED, sets=SETS, **kw):
    """主に見る組［sets×4］"""
    q = draw_bars(seed, **kw); q = q[swings(q)]
    if len(q) < sets:
        raise RuntimeError("組が足りない")
    return q[:sets]


# ---- 式で出る量（行ったり来たりする組だけに使う） ----
def _angle(x):
    return np.degrees(np.arccos(np.clip(x, -1, 1)))


def ends(q):
    """ゆれる棒の両端の向き（度。台の棒からの角度で、小さい方・大きい方）"""
    a, b, c, d = q.T
    near = 180 - _angle((c * c + d * d - (b - a) ** 2) / (2 * c * d)); far = 180 - _angle((c * c + d * d - (b + a) ** 2) / (2 * c * d))
    return far, near


def swing(q):
    """ゆれ幅（度）：いちばん右といちばん左の角度の差"""
    lo, hi = ends(q)
    return hi - lo


def go_back_ratio(q):
    """行きと帰りの時間の、長い方÷短い方（回す棒を同じ速さで回す）"""
    a, b, c, d = q.T
    k = np.abs(_angle((d * d + (b + a) ** 2 - c * c) / (2 * d * (b + a))) - _angle((d * d + (b - a) ** 2 - c * c) / (2 * d * (b - a))))
    return (180 + k) / (180 - k)


def pin_angle_ends(q):
    """つなぐ棒とゆれる棒の間の角度の、1回りの中のいちばん小さい値と大きい値（度）"""
    a, b, c, d = q.T
    return _angle((b * b + c * c - (d - a) ** 2) / (2 * b * c)), _angle((b * b + c * c - (d + a) ** 2) / (2 * b * c))


def tight(q, line=30.0):
    """角度が line 度より小さいか、180−line 度より大きくなる所があるか"""
    lo, hi = pin_angle_ends(q)
    return (lo < line) | (hi > 180 - line)


# ---- 1回りを刻んで動かす ----
def turn(q, steps=STEPS, crossed=False):
    """回す棒を0度から同じ角度ずつ進めたときの、向き（ラジアン）。返り値：回す棒［刻み］、つなぐ棒・ゆれる棒［組×刻み］。
    crossed：True なら、同じ4本をもう片方の形（つなぐ棒が台の棒の線をまたぐ側）に組む"""
    a, b, c, d = (v[:, None] for v in q.T); t = np.arange(steps) * 2 * np.pi / steps
    ex, ey = a * np.cos(t) - d, a * np.sin(t); r = np.hypot(ex, ey)
    g = np.arccos(np.clip((r * r + c * c - b * b) / (2 * r * c), -1, 1))
    out = np.pi + np.arctan2(-ey, -ex) + (g if crossed else -g)
    link = np.arctan2(c * np.sin(out) - ey, c * np.cos(out) - ex)
    return t, link, out


def speed(q, t, link, out):
    """ゆれる棒の速さ（回す棒が1度進む間に、何度動くか。向きの印つき）"""
    a, c = q[:, 0][:, None], q[:, 2][:, None]
    return a * np.sin(link - t) / (c * np.sin(link - out))


def by_batch(f, q, size=BATCH):
    """組を size ずつに分けて f に渡し、つなぐ（メモリを抑えるため）"""
    r = [f(q[i:i + size]) for i in range(0, len(q), size)]
    return tuple(np.concatenate(v) for v in zip(*r)) if isinstance(r[0], tuple) else np.concatenate(r)


def peak_over_mean(q, steps=STEPS):
    """ゆれる棒のいちばん速い瞬間の速さ÷1回りの平均の速さ（平均＝ゆれ幅の2倍÷360）"""
    return by_batch(lambda p: np.abs(speed(p, *turn(p, steps))).max(1) / (2 * swing(p) / 360), q)


def near_ends(q, part=0.05, steps=STEPS):
    """両端から「ゆれ幅×part」以内にいる時間の割合（%）：小さい角度の端、大きい角度の端"""
    def f(p):
        o = np.degrees(turn(p, steps)[2]); lo, hi = ends(p); w = part * (hi - lo)
        return (o <= (lo + w)[:, None]).mean(1) * 100, (o >= (hi - w)[:, None]).mean(1) * 100
    return by_batch(f, q)


def straight_miss(q, reach, steps=360, part=3):
    """つなぐ棒の線の上に付けた印（回す棒の先から、つなぐ棒の長さの reach 倍の所）の、まっすぐからの外れ（%）と、その間に進む長さ（cm）。
    外れ＝1回りの part 分の1の間の、始めと終わりを結ぶ線からのいちばん大きい離れ÷その線の長さ。始める位置を全部ためし、外れがいちばん小さい所を返す"""
    m = steps // part
    def f(p):
        t, link, _ = turn(p, steps); a, b = p[:, 0][:, None], p[:, 1][:, None]
        z = a * np.exp(1j * t) + reach * b * np.exp(1j * link); z = np.concatenate([z, z[:, :m]], 1)
        x, y = z.real, z.imag; ex, ey = x[:, m:] - x[:, :steps], y[:, m:] - y[:, :steps]; n = np.maximum(np.hypot(ex, ey), 1e-12)
        ex, ey = ex / n, ey / n; base = x[:, :steps] * ey - y[:, :steps] * ex; worst = np.zeros(n.shape)
        for k in range(1, m):
            np.maximum(worst, np.abs(x[:, k:k + steps] * ey - y[:, k:k + steps] * ex - base), out=worst)
        r = worst / n; i = r.argmin(1); j = np.arange(len(i))
        return r[j, i] * 100, n[j, i]
    return by_batch(f, q, 500)


def play(q, gap=0.05, steps=STEPS):
    """4つのピンの穴がピンより gap（cm）大きいとき、ゆれる棒がぶれる角度の幅（度）：いちばんぶれる位置と、ふだんの位置（1回りの真ん中の値）。
    ピンは穴の中でどの向きにも gap÷2 まで動く。4つが同じ向きにそろったときの端から端まで＝4×gap÷（ゆれる棒の長さ×sin（つなぐ棒とゆれる棒の間の角度））"""
    def f(p):
        t, link, out = turn(p, steps); x = np.degrees(4 * gap / (p[:, 2][:, None] * np.abs(np.sin(link - out))))
        return x.max(1), np.sort(x, 1)[:, (steps - 1) // 2]
    return by_batch(f, q)


def second_bars(sets, seed, low=LOW, high=HIGH):
    """2つ目の仕掛けの4本の長さ［sets×4］と、取り付ける角度［sets］（度）。乱数は random((sets, 5)) を1回だけ引く"""
    u = np.random.default_rng([seed, 1]).random((sets, 5))
    return low + (high - low) * u[:, :4], u[:, 4] * 360


def second_move(q, q2, fix, points=361, crossed=False):
    """1つ目のゆれる棒に、2つ目の回す棒を角度 fix で固く付けて動かす。
    返り値：止まらずに動くか、2つ目のゆれ幅（度）、片道の途中で向きが変わる回数（0なら1往復、1なら2往復）"""
    def f(i):
        lo, hi = ends(q[i]); a, b, c, d = (v[:, None] for v in q2[i].T)
        x = np.radians(lo + fix[i])[:, None] + np.radians(hi - lo)[:, None] * np.linspace(0, 1, points)
        ex, ey = a * np.cos(x) - d, a * np.sin(x); r = np.hypot(ex, ey)
        ok = ((r < b + c) & (r > np.abs(b - c))).all(1)
        g = np.arccos(np.clip((r * r + c * c - b * b) / (2 * r * c), -1, 1)); o = np.unwrap(np.arctan2(ey, ex), axis=1) + (g if crossed else -g)
        s = np.sign(np.diff(o, axis=1))
        return ok, np.degrees(o.max(1) - o.min(1)), (s[:, 1:] * s[:, :-1] < 0).sum(1)
    return by_batch(f, np.arange(len(q)))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    al = draw_bars(); q = field(); s = swing(q); r = go_back_ratio(q); lo, hi = near_ends(q)
    return {"set1_bars": q[0].tolist(), "set2_bars": q[1].tolist(), "set1_to_5_swing": s[:5].tolist(), "set1_to_5_go_back": r[:5].tolist(),
            "draws_some_bar_turns": int(some_bar_turns(al).sum()), "draws_hand_bar_turns": int(hand_bar_turns(al).sum()),
            "draws_swings": int(swings(al).sum()), "mean_bars": q.mean(0).tolist(), "mean_swing": float(s.mean()),
            "median_swing": float(q_inv(s, 0.5)), "swing_10pct": float(q_inv(s, 0.1)), "swing_90pct": float(q_inv(s, 0.9)),
            "median_go_back": float(q_inv(r, 0.5)), "tight_sets": int(tight(q).sum()),
            "median_peak_over_mean": float(q_inv(peak_over_mean(q), 0.5)), "mean_near_ends_pct": float((lo + hi).mean())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
