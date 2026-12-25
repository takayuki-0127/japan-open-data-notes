"""共通：フォント・保存先・歩く列の伸び縮みの共通の場（場の種3657）"""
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


# ---------------- 共通の場（場の種3657） ----------------
# 案内の人を先頭に、大人40人が1列で歩く（先頭1人と、あとに続く39人）。あとに続く人は、すぐ前の人との間だけを見て速さを決める。
# 0.5秒前に見えた間と、そのときの間の広がり方から、いまの間を見込み、（見込んだ間−0.8m）÷広がり方（平均0.9秒）を目指す速さとする。
# 目指す速さは0より小さくせず、その人の上限を超えない。速めるときは0.5秒、ゆるめるときは0.2秒の割合で近づける。
FIELD_SEED = 3657
RUNS = 200                    # 列の数（1列ごとに、上限と止まる時を引き直す）
PEOPLE = 40                   # 先頭も入れた人数
DRAW_PEOPLE = 160             # 引いておく、あとに続く人の数（人数を増やす場面で使う）
DT = 0.1                      # 刻み（秒）
MINUTES = 30
LEAD = 1.1                    # 先頭の速さ（毎秒m）
LIMIT_MEAN, LIMIT_SD, LIMIT_LOW = 1.35, 0.1, 1.15   # 上限の平均・ばらつき・いちばん低い値（毎秒m）
STAND_GAP = 0.8               # 止まるときの間（前の人との位置の差。m）
SPREAD, SPREAD_SD, SPREAD_LOW = 0.9, 0.15, 0.5   # 動く間の広がり方（速さ毎秒1mあたり0.9m広がる。秒）の平均・人ごとのばらつき・いちばん低い値
NOTICE = 0.5                  # 気づくまでの時間（秒）
AHEAD = 0.5                   # 先読みの長さ（秒）
SPEED_UP, SLOW_DOWN = 0.5, 0.2   # 目指す速さに近づける時間（秒）
STOP_SPEED = 0.1              # これより遅いときを「止まる」と数える（毎秒m）
STOPS = 20                    # 先頭が止まる回数
STOP_LOW, STOP_HIGH = 5.0, 20.0   # 1回の止まる時間（秒）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_limit_1_to_5": [1.4441, 1.3952, 1.4815, 1.4301, 1.161],
    "run1_spread_1_to_5": [1.0561, 1.1395, 0.6796, 0.9268, 0.8133],
    "run1_stop_sec_1_to_3": [13.8559, 10.8487, 18.9294],
    "run1_first_stop_at_sec": 12.5,
    "run1_lead_stop_total_sec": 253.4,
    "run1_length_at_10min": 64.1456,
    "run1_last_stopped_sec": 45.5,
    "usual_length": 69.81,
    "mean_lead_stop_total_sec": 250.914,
    "mean_length": 64.9451,
    "mean_longest": 71.2561,
    "mean_shortest": 41.7315,
    "mean_second_stopped_sec": 231.432,
    "mean_last_stopped_sec": 82.088,
    "min_gap": 0.6069,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """値の列 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """列ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の列を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def draw_field(seed=FIELD_SEED, runs=RUNS):
    """乱数：z（上限のばらつき［列×人］）、u（止まる時［列×20］）、sec（止まる秒［列×20］）、y（広がり方のばらつき［列×人］）"""
    z = np.random.default_rng([seed, 0]).standard_normal((runs, DRAW_PEOPLE))
    u = np.random.default_rng([seed, 1]).random((runs, STOPS))
    sec = np.random.default_rng([seed, 2]).uniform(STOP_LOW, STOP_HIGH, (runs, STOPS))
    y = np.random.default_rng([seed, 3]).standard_normal((runs, DRAW_PEOPLE))
    return z, u, sec, y


def limits(z, people=PEOPLE, sd=LIMIT_SD, low=LIMIT_LOW, mean=LIMIT_MEAN):
    """あとに続く人の、歩く速さの上限［列×（人数−1）］。low より低い値は low にそろえる"""
    return np.maximum(mean + sd * z[:, :people - 1], low)


def spreads(y, people=PEOPLE, mean=SPREAD, sd=SPREAD_SD, low=SPREAD_LOW):
    """あとに続く人の、動く間の広がり方［列×（人数−1）］。low より低い値は low にそろえる"""
    return np.maximum(mean + sd * y[:, :people - 1], low)


def steps_of(sec):
    return np.floor(np.asarray(sec, float) / DT + 0.5).astype(np.int64)


def lead_plan(u, sec, minutes=MINUTES):
    """先頭が歩く刻みの表［刻み×列］（歩くとき True）。止まる時は、先頭が歩いている時間の合計の中で、u の割合の所。
    止まる秒は0.1秒きざみに四捨五入する"""
    n = int(steps_of(minutes * 60)); d = steps_of(sec); w = np.sort(u, 1) * (n - d.sum(1, keepdims=True))
    s = np.floor(w).astype(np.int64) + np.cumsum(d, 1) - d
    go = np.ones((n, len(u)), bool)
    for r in range(len(u)):
        for a, b in zip(s[r], d[r]):
            go[a:a + b, r] = False
    return go


def one_stop(sec, runs=RUNS, before=60, after=240):
    """歩き始めて before 秒のところで1回だけ sec 秒止まる表"""
    a, b = int(steps_of(before)), int(steps_of(sec))
    go = np.ones((a + b + int(steps_of(after)), runs), bool); go[a:a + b] = False
    return go


def no_stop(minutes=MINUTES, runs=RUNS):
    return np.ones((int(steps_of(minutes * 60)), runs), bool)


# ---- 歩く ----
def walk(limit, spread, go, lead=LEAD, stand=STAND_GAP, notice=NOTICE, ahead=AHEAD, up=SPEED_UP, down=SLOW_DOWN,
         stop_speed=STOP_SPEED, group=None, group_gap=5.0, group_mode="slow", gate=None, wait=None, wait_back=5.0, trace=()):
    """列を歩かせる。limit・spread［列×あとに続く人］、go［刻み×列］。はじめは、全員が落ち着いた間で歩いている。
    group：何人ずつの組にするか（先頭の組は先頭の人も数える）。組の間は、先頭の速さで歩くときに group_gap m あく。
      group_mode "slow" は、組の先頭の人が、間が0.8mに詰まるまで止まらずゆっくり歩く。"keep" は group_gap に近い間を保って止まる。
    gate＝(場所 m, 秒)：先頭のはじめの位置から前へ場所 m の所を、前の人が通ってから秒がたつまで次の人は通れない。
    wait：列がこの長さ（m）を超えたら先頭が待ち、wait_back m 縮んだら歩き出す。
    trace：速さと位置を残す列の番号。
    返り値の辞書：length［刻み×列］、stopped［列×あとに続く人］（止まった秒）、x・v（終わりの位置と速さ［列×人］）、
    widest（前の人との間のいちばん広い値［刻み×列］）、min_gap、restart［列×人］（最後に動き出した刻み）、
    passed［列×人］（狭い所を通った刻み）、waited（先頭が待った秒）、xs・vs（trace の列の［刻み×列×人］）"""
    limit = np.asarray(limit, float); steps, R = go.shape; n = limit.shape[1]
    s0 = np.zeros((R, n)) + stand; sp = np.array(np.broadcast_to(spread, (R, n)), float)
    if group:
        first = np.arange(group - 1, n, group)
        if group_mode == "slow":
            sp[:, first] = (group_gap - stand) / lead
        else:
            s0[:, first] = group_gap - sp[:, first] * lead
    v = np.concatenate([np.full((R, 1), lead), np.minimum(np.minimum.accumulate(limit, 1), lead)], 1)
    gap = s0 + sp * v[:, 1:]; x = np.concatenate([np.zeros((R, 1)), -np.cumsum(gap, 1)], 1)
    d = int(steps_of(notice)); see = np.repeat(((gap + (v[:, :-1] - v[:, 1:]) * ahead - s0) / sp)[None], d + 1, 0)   # 見たときの、目指す速さ
    length = np.empty((steps, R)); widest = np.empty((steps, R)); stopped = np.zeros((R, n)); min_gap = np.inf
    restart = np.full((R, n + 1), -1); still = np.zeros((R, n + 1), bool); waiting = np.zeros(R, bool); waited = np.zeros(R)
    passed = np.full((R, n + 1), -1); trace = list(trace); xs, vs = [], []; want, pull, move = np.empty((R, n)), np.empty((R, n)), np.empty((R, n + 1))
    for k in range(steps):
        i = see[k % (d + 1)]; np.subtract(v[:, :-1], v[:, 1:], out=i); i *= ahead; i += gap; i -= s0; i /= sp
        np.maximum(see[(k + 1) % (d + 1)], 0, out=want); np.minimum(want, limit, out=want)
        if gate:
            shut = (passed[:, 1:] < 0) & ((passed[:, :-1] < 0) | (k - passed[:, :-1] < steps_of(gate[1])))
            np.copyto(want, np.minimum(want, np.maximum((gate[0] - x[:, 1:]) / sp, 0)), where=shut)
        want -= v[:, 1:]; np.multiply(want, DT / up, out=pull); want *= DT / down; np.copyto(want, pull, where=pull > 0); v[:, 1:] += want
        if wait:
            now = x[:, 0] - x[:, -1]; waiting = np.where(waiting, now > wait - wait_back, now > wait); waited += waiting & go[k]
        v[:, 0] = np.where(go[k] & ~waiting, lead, 0.0)
        np.multiply(v, DT, out=move); x += move
        if gate:
            x[:, 1:] = np.where(shut, np.minimum(x[:, 1:], gate[0]), x[:, 1:]); passed[(passed < 0) & (x > gate[0])] = k
        slow = v < stop_speed; stopped += slow[:, 1:]
        np.copyto(restart, k, where=still > slow); still = slow
        np.subtract(x[:, :-1], x[:, 1:], out=gap); length[k] = x[:, 0] - x[:, -1]; widest[k] = gap.max(1); min_gap = min(min_gap, float(gap.min()))
        if len(trace):
            xs.append(x[trace].copy()); vs.append(v[trace].copy())
    return dict(length=length, widest=widest, stopped=stopped * DT, x=x, v=v, min_gap=min_gap, restart=restart, passed=passed,
                waited=waited * DT, xs=np.array(xs), vs=np.array(vs))


def usual_length(people=PEOPLE, lead=LEAD, stand=STAND_GAP, spread=SPREAD):
    """全員が先頭と同じ速さで歩き続けるときの、列の長さの平均（式。広がり方は平均の値）"""
    return (people - 1) * (stand + spread * lead)


def field_check():
    """共通の場の確かめの値を出す（丸める前）"""
    z, u, sec, y = draw_field(); lim = limits(z); spr = spreads(y); go = lead_plan(u, sec); w = walk(lim, spr, go)
    a = np.argmax(~go[:, 0])
    return {
        "run1_limit_1_to_5": [float(t) for t in lim[0, :5]],
        "run1_spread_1_to_5": [float(t) for t in spr[0, :5]],
        "run1_stop_sec_1_to_3": [float(t) for t in sec[0, :3]],
        "run1_first_stop_at_sec": float(a * DT),
        "run1_lead_stop_total_sec": float((~go[:, 0]).sum() * DT),
        "run1_length_at_10min": float(w["length"][int(steps_of(600)) - 1, 0]),
        "run1_last_stopped_sec": float(w["stopped"][0, -1]),
        "usual_length": usual_length(),
        "mean_lead_stop_total_sec": float((~go).sum(0).mean() * DT),
        "mean_length": float(w["length"].mean()),
        "mean_longest": float(w["length"].max(0).mean()),
        "mean_shortest": float(w["length"].min(0).mean()),
        "mean_second_stopped_sec": float(w["stopped"][:, 0].mean()),
        "mean_last_stopped_sec": float(w["stopped"][:, -1].mean()),
        "min_gap": w["min_gap"],
    }


def rounded(d, nd=4):
    return {k: ([round_half_up(t, nd) for t in v] if isinstance(v, list) else round_half_up(v, nd)) for k, v in d.items()}
