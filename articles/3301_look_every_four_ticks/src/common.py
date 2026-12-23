"""共通：フォント・保存先・遅れて効くつまみの共通の場（場の種3297）"""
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
PURPLE, BROWN = "#7b5ea7", "#7a5a2f"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3297） ----------------
# 値が、遅れてつまみに付いていく架空の装置。1刻みごとに、次の順で進む。
#   1 見る　　　　 ： 見た値 ＝ いまの値 ＋ 測りのぶれ
#   2 つまみを回す ： 回す量 ＝ 決まった割合 ×（狙い − 見た値）。つまみは0〜100で止まる
#   3 値が動く　　 ： 次の値 ＝ いまの値 ＋ 速さ ×（効いているつまみ − いまの値）
# 遅れ d の装置では、ある刻みに回した量は、d 刻み後の 3 から効く（d＝0 なら、回したその刻みの 3 から効く）。
FIELD_SEED = 3297
RUNS = 10000                             # 回の数（どの決まりでも同じ回を使う）
TICKS = 300                              # 1回の刻みの数
START, AIM = 20.0, 40.0                  # 始めの値（始めのつまみも同じ）と、狙い
SPEED = 0.5                              # 値がつまみに近づく速さ（1刻みに、残りの半分）
SHARE, DELAY = 0.15, 3                   # 主な回す割合（差の15%）と、主な遅れ（刻み）
NEAR = 1.0                               # 「狙いの近く」とする幅（±1。ちょうどは中）
CALM = 101                               # 「落ち着いた後」とする最初の刻み（この刻みから終わりまで）
LONG, LONG_RUNS = 1100, 4000             # 急な動きの入る場面の、刻みの数と回の数
JUMP, JUMP_RATE = 10.0, 0.01             # 急な動きの大きさと、1刻みに起きる割合（平均100刻みに1回）
SLOW, LOW, HIGH = 0.1, 20.0, 60.0        # 入れる・切るの装置の速さ（1刻みに残りの1割）と、切・入のときに近づく先

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first4_noise": [-0.112, -0.4117, -0.5418, -2.8146],
    "run1_first4_noise2": [-0.4548, -1.581, 0.853, 0.013],
    "noise_sd": 0.9999,
    "jumps_per_100": 1.0076,
    "run1_first8_delays": [3, 4, 0, 4, 5, 1, 6, 3],
    "delay_mean": 2.9995,
    "plain_first8": [20.0, 20.0, 20.0, 20.0, 21.5, 23.75, 26.375, 29.1875],
    "over_delay0": 0.0, "settle_delay0": 16,
    "over_delay3": 3.2314, "settle_delay3": 23,
    "over_delay6": 11.6708, "settle_delay6": 93,
    "noisy_run1_first4": [20.0, 20.0, 20.0, 21.5084],
    "noisy_sway": 0.3622,
    "noisy_inside": 99.4249,
    "jumps_inside": 82.8674,
    "late_settle_mean": 25.3077,
    "switch_span": 14.9756,
    "switch_moves": 34.4799,
    "rule_sway": 0.3618,
    "rule_edge": 0.3985,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、確かさの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """回ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。回を1つの単位にする"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols から fn(選んだ列...) で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i] for x in c])
    return float(fn(*c)), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def half_away(x):
    """四捨五入で整数にする（0.5 は0から遠い方へ）"""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


# ---- 乱数 ----
def make_noise(seed=FIELD_SEED, ticks=TICKS, runs=RUNS, who=0, shape="hill"):
    """測りのぶれ［刻み×回］。平均0・標準偏差1。who=1 は2人目のぶれ。
    hill：左右対称の山の形（主）。確かめ用に、flat：±√3 の間で均しい、alike：前の刻みとの相関が0.8"""
    if shape == "flat":
        return (np.random.default_rng([seed, 5]).random((ticks, runs)) * 2 - 1) * np.sqrt(3)
    z = np.random.default_rng([seed, who]).standard_normal((ticks, runs))
    if shape == "alike":
        for t in range(1, ticks):
            z[t] = 0.8 * z[t - 1] + 0.6 * z[t]
    return z


def make_jumps(seed=FIELD_SEED, ticks=LONG, runs=LONG_RUNS, rate=JUMP_RATE, size=JUMP, most=2):
    """外からの急な動き［刻み×回］。起きない刻みは0、起きた刻みは +size か −size（半々）。
    動きの合計が ±most×size を超えるときは逆向きにする（つまみの0〜100の端に届かないように置いた。most=None なら置かない）"""
    g = np.random.default_rng([seed, 2]); hit = g.random((ticks, runs)) < rate
    way = np.where(g.random((ticks, runs)) < 0.5, 1, -1); way = np.where(hit, way, 0)
    if most:
        level = np.zeros(runs, int)
        for t in range(ticks):
            way[t] = np.where(np.abs(level + way[t]) > most, -way[t], way[t]); level += way[t]
    return size * way.astype(float)


def make_delays(seed=FIELD_SEED, ticks=TICKS, runs=RUNS, most=6):
    """回した分ごとの遅れ［刻み×回］。0〜most のどれも同じ割合（平均は most の半分）"""
    return np.random.default_rng([seed, 3]).integers(0, most + 1, (ticks, runs))


# ---- つまみを回す ----
def steer(noise=None, share=SHARE, delay=DELAY, every=1, first=0, line=0.0, mean=1, step=0.0, how="half",
          noise2=None, jumps=None, stay=True, start=START, ticks=TICKS, speed=SPEED):
    """noise・noise2［刻み×回］：1人目・2人目の見る値に足すぶれ（noise2 を渡すと2人が同じ割合で別々に回す）。どれもなければ1回だけ
    delay：遅れ。数か、回した分ごとの遅れ［刻み×回］　　every・first：何刻みごとに見て回すかと、最初に見る刻み
    line：見た差の大きさがこれより小さければ回さない　　mean：直前の何回の見た値の平均で回すか（足りない間はある分だけ）
    step：つまみの1刻み（0なら細かく回せる）。how="half" は四捨五入（0.5は0から遠い方へ）、"up" は切り上げ
    jumps［刻み×回］：外からの急な動き。stay=True はずれたまま続く、False はその刻みの値だけが動く
    返り値：value［刻み＋1×回］（0番目が始めの値）、knob［刻み×回］（回した後）、moved［刻み×回］（つまみが動いたか）"""
    shape = next((a.shape for a in (noise, jumps, delay) if isinstance(a, np.ndarray)), (ticks, 1))
    ticks, runs = shape; late = isinstance(delay, np.ndarray); most = int(delay.max()) if late else delay
    y, u, eff, out = (np.full(runs, float(v)) for v in (start, start, start, 0))
    coming = np.zeros((ticks + most + 1, runs)); col = np.arange(runs); seen = []
    value, knob, moved = np.empty((ticks + 1, runs)), np.empty((ticks, runs)), np.zeros((ticks, runs), bool)
    value[0] = y
    for t in range(ticks):
        if jumps is not None and stay:
            out = out + jumps[t]
        reads = [y if noise is None else y + noise[t]] + ([] if noise2 is None else [y + noise2[t]])
        seen = (seen + [reads])[-mean:]
        if t >= first and (t - first) % every == 0:
            total = 0.0
            for i in range(len(reads)):
                e = AIM - sum(s[i] for s in seen) / len(seen); m = share * e
                if line:
                    m = np.where(np.abs(e) < line, 0.0, m)
                if step:
                    m = step * (half_away(m / step) if how == "half" else np.sign(m) * np.ceil(np.abs(m) / step - 1e-9))
                total = total + m
            new = np.clip(u + total, 0, 100); m = new - u; moved[t] = m != 0; u = new
            if late:
                coming[t + delay[t], col] += m
            else:
                coming[t + delay] += m
        eff = eff + coming[t]; y = y + speed * (eff + out - y)
        if jumps is not None and not stay:
            y = y + jumps[t]
        value[t + 1] = y; knob[t] = u
    return {"value": value, "knob": knob, "moved": moved}


def switch(noise=None, delay=DELAY, gap=0.0, start=START, ticks=TICKS, speed=SLOW, low=LOW, high=HIGH):
    """入れる・切るの2つだけの装置。見た値が 狙い−gap より小さければ入れ、狙い＋gap より大きければ切り、間なら前のまま
    （始めの1刻みで間なら入れる）。入れると high へ、切ると low へ近づく。指令は delay 刻み後から効く（それまでは切のまま）
    start は数か［回］。返り値：value［刻み＋1×回］、moved［刻み×回］（指令が入れかわったか。始めの1刻みは数えない）"""
    y = np.atleast_1d(np.asarray(start, float)); runs = noise.shape[1] if noise is not None else len(y)
    ticks = len(noise) if noise is not None else ticks; y = np.broadcast_to(y, (runs,)).copy()
    on = np.ones(runs, bool); order = [np.zeros(runs, bool)] * delay
    value, moved = np.empty((ticks + 1, runs)), np.zeros((ticks, runs), bool); value[0] = y
    for t in range(ticks):
        r = y if noise is None else y + noise[t]
        new = np.where(r < AIM - gap, True, np.where(r > AIM + gap, False, on))
        moved[t] = (new != on) & (t > 0); on = new; order = order + [on]; act = order.pop(0)
        y = y + speed * (np.where(act, high, low) - y); value[t + 1] = y
    return {"value": value, "moved": moved}


# ---- 数える ----
def overshoot(value):
    """行き過ぎ［回］：値の最大 − 狙い（狙いを超えなければ0）"""
    return np.maximum(value.max(0) - AIM, 0)


def settle(value, near=NEAR):
    """落ち着くまでの刻み［回］：狙いの±near に入り、その後ずっと出ない最初の刻み。
    終わりの50刻みより前に入れなければ「落ち着かない」として inf"""
    out = np.abs(value - AIM) > near + 1e-9; n = len(value)
    last = np.where(out.any(0), n - np.argmax(out[::-1], axis=0), 0).astype(float)
    last[last > n - 51] = np.inf
    return last


def sway(value, first=CALM):
    """落ち着いた後の、狙いからの離れの2乗の平均［回］。揺れ＝全部の回で平均した平方根"""
    x = value[first:] - AIM; return np.einsum("ij,ij->j", x, x) / len(x)


def inside(value, first=CALM, near=NEAR):
    """落ち着いた後、狙いの±near の中にいる刻みの割合［回］"""
    return (np.abs(value[first:] - AIM) <= near + 1e-9).mean(0)


def span(value, first=CALM):
    """落ち着いた後の、値の上下の幅［回］（最大 − 最小）"""
    return value[first:].max(0) - value[first:].min(0)


def sway_band(a):
    """揺れと幅。a は sway の値"""
    a = np.asarray(a, float); r = np.sqrt(a.mean()); h = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) / (2 * r)
    return float(r), float(r - h), float(r + h)


def sway_ratio(a, b):
    """2つの決まりの揺れの比と幅。同じ回どうしで対にする。a・b は sway の値"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = np.sqrt(a.mean() / b.mean())
    h = r * 1.96 * (a / a.mean() - b / b.mean()).std(ddof=1) / np.sqrt(len(a)) / 2
    return float(r), float(r - h), float(r + h)


# ---- 式（毎刻み回し、線も刻みも上限もないとき） ----
def sway_by_rule(share=SHARE, delay=DELAY, mean=1, speed=SPEED, ticks=4000):
    """測りのぶれ1で、とても長く続けたときの揺れ。1回のぶれが後の値に残す分を2乗して足し上げ、平方根をとる"""
    y, u, total = 0.0, 0.0, 0.0; seen, order = [0.0] * mean, [0.0] * delay
    for t in range(ticks):
        seen = seen[1:] + [y + (1.0 if t == 0 else 0.0)]
        u -= share * sum(seen) / mean; order.append(u); y += speed * (order.pop(0) - y); total += y * y
    return float(np.sqrt(total))


def edge_share(delay=DELAY, speed=SPEED):
    """揺れが大きくも小さくもならずに続く、境目の回す割合（これより大きいと揺れが育つ）"""
    def grow(g):
        a = np.array([1.0, speed - 2, 1 - speed])       # (z−1)(z−1＋速さ)
        p = np.concatenate([a, np.zeros(max(delay - 1, 0))]); p[-1 if delay else 1] += speed * g
        return np.abs(np.roots(p)).max()
    lo, hi = 0.001, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if grow(mid) < 1 else (lo, mid)
    return float(lo)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    z = make_noise(); g = {"run1_first4_noise": z[:4, 0].tolist(), "run1_first4_noise2": make_noise(who=1)[:4, 0].tolist(),
                           "noise_sd": float(z.std())}
    j, d = make_jumps(), make_delays()
    g["jumps_per_100"] = float((j != 0).mean() * 100); g["run1_first8_delays"] = d[:8, 0].tolist(); g["delay_mean"] = float(d.mean())
    v = steer()["value"][:, 0]; g["plain_first8"] = v[:8].tolist()
    for k in (0, 3, 6):
        v = steer(delay=k)["value"]; g[f"over_delay{k}"] = float(overshoot(v)[0]); g[f"settle_delay{k}"] = int(settle(v)[0])
    R = steer(z); g["noisy_run1_first4"] = R["value"][1:5, 0].tolist(); g["noisy_sway"] = sway_band(sway(R["value"]))[0]
    g["noisy_inside"] = float(inside(R["value"]).mean() * 100)
    g["jumps_inside"] = float(inside(steer(jumps=j, start=AIM)["value"]).mean() * 100)
    g["late_settle_mean"] = float(settle(steer(delay=d)["value"]).mean())
    R = switch(z); g["switch_span"] = float(span(R["value"]).mean()); g["switch_moves"] = float(R["moved"][CALM - 1:].sum(0).mean())
    g["rule_sway"] = sway_by_rule(); g["rule_edge"] = edge_share()
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
