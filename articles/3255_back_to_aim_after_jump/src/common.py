"""共通：フォント・保存先・直しすぎの共通の場（場の種3249）"""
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


# ---------------- 共通の場（場の種3249） ----------------
# 狙いのまわりにばらつく品を1個ずつ作る架空の機械。1個作って測り、決まりに合えば設定を直して、次の1個から効く。
# 機械のずれ（設定を直さないときの狙いからの外れ）は、1個目が0。
#   狙いの外れ ＝ 機械のずれ ＋ 設定　　品の外れ ＝ 狙いの外れ ＋ 1個ごとのばらつき（標準偏差1）
# 直すとき ： 次の設定 ＝ いまの設定 − 直す割合 × 測った外れ（まとめて直すときは、測った外れの平均）
FIELD_SEED = 3249
RUNS = 10000                             # 回の数（どの決まりでも同じ回を使う）
ITEMS = 500                              # 1回に作る個数
WANDER = 0.2                             # でたらめに動く機械が、1個ごとに動く大きさ（標準偏差）
DRIFT = 0.05                             # 同じ向きにずれる機械が、1個ごとにずれる大きさ
JUMP, JUMP_AT = 2.0, 101                 # 急にずれる機械の、ずれの大きさと、ずれた後の最初の品の番号
SHARE = 0.2                              # 主な直す割合（外れの2割）
LINE = 3.0                               # 主な線（外れの大きさがこれを超えたら直す。ちょうどは直さない）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first4_noise": [0.5932, -2.3893, -1.2854, -1.1031],
    "run1_first4_wander": [0.0, 0.1996, 0.3062, 0.4795],
    "run1_last_wander": -2.3377,
    "noise_sd": 1.0005,
    "still_fifth_run1_first4_out": [0.5932, -2.508, -0.9024, -0.5397],
    "still_fifth_spread": 1.0545,
    "still_none_spread": 1.0005,
    "still_all_spread": 1.4151,
    "still_line3_spread": 1.2012,
    "still_line3_turns": 8.6235,
    "wander_none_spread": 3.2959,
    "wander_fifth_spread": 1.1052,
    "wander_all_spread": 1.429,
    "wander_line3_spread": 1.5258,
    "wander_line3_turns": 23.5636,
    "drift_fifth_aim_last100": 0.2495,
    "jump_fifth_spread": 1.065,
    "jump_fifth_aim_111": 0.2118,
    "jump_line3_spread": 1.4779,
    "rule_all_settled": 1.4142,
    "rule_best_share": 0.181,
    "rule_wander_none": 3.3136,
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


def square(out, first=1):
    """回ごとの、品の外れの2乗の平均［回］。first 番目の品から後を使う"""
    x = out[first - 1:]; return np.einsum("ij,ij->j", x, x) / len(x)


def spread_band(a):
    """散らばり（全部の回の外れの2乗の平均の平方根）と幅。a は square の値"""
    a = np.asarray(a, float); r = np.sqrt(a.mean()); h = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) / (2 * r)
    return float(r), float(r - h), float(r + h)


def spread_ratio(a, b):
    """2つの決まりの散らばりの比と幅。同じ回どうしで対にする。a・b は square の値"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = np.sqrt(a.mean() / b.mean())
    h = r * 1.96 * (a / a.mean() - b / b.mean()).std(ddof=1) / np.sqrt(len(a)) / 2
    return float(r), float(r - h), float(r + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols から fn(選んだ列...) で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i] for x in c])
    return float(fn(*c)), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_noise(seed=FIELD_SEED, items=ITEMS, runs=RUNS, shape="hill"):
    """1個ごとのばらつき［個×回］。平均0・標準偏差1。hill：左右対称の山の形（主）。確かめ用に、
    flat：±√3 の間で均しい、tails：10個に1個は散らばりが3倍、alike：隣どうしの相関が0.6"""
    if shape == "flat":
        return (np.random.default_rng([seed, 2]).random((items, runs)) * 2 - 1) * np.sqrt(3)
    z = np.random.default_rng([seed, 0]).standard_normal((items, runs))
    if shape == "tails":
        wide = np.random.default_rng([seed, 3]).random((items, runs)) < 0.1
        return z * np.where(wide, 3, 1) / np.sqrt(0.9 + 0.1 * 9)
    if shape == "alike":
        for t in range(1, items):
            z[t] = 0.6 * z[t - 1] + 0.8 * z[t]
    return z


def still(items=ITEMS):
    """ずれのない機械のずれ［個×1］"""
    return np.zeros((items, 1))


def wander(size=WANDER, seed=FIELD_SEED, items=ITEMS, runs=RUNS):
    """1個ごとにでたらめに動く機械のずれ［個×回］。1個目は0で、2個目から1個ごとに標準偏差 size だけ動く"""
    s = np.random.default_rng([seed, 1]).standard_normal((items, runs)); s[0] = 0
    np.cumsum(s, axis=0, out=s); s *= size
    return s


def drift(rate=DRIFT, items=ITEMS):
    """同じ向きに少しずつずれる機械のずれ［個×1］。1個目は0"""
    return rate * np.arange(items, dtype=float)[:, None]


def jump(size=JUMP, at=JUMP_AT, items=ITEMS):
    """at 番目の品から急に size だけずれる機械のずれ［個×1］"""
    return np.where(np.arange(1, items + 1) >= at, float(size), 0.0)[:, None]


# ---- 作って、測って、直す ----
def half_away(x):
    """四捨五入で整数にする（0.5 は0から遠い方へ）"""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def make(z, m, share=SHARE, line=0.0, every=1, step=0.0, keep=False):
    """1個ずつ作って直す。z［個×回］：1個ごとのばらつき、m［個×回か1］：機械のずれ
    share：直す割合（0 なら直さない）、line：外れの大きさがこれを超えたときだけ直す（0 なら毎回）
    every：この個数を作るごとに、その平均の外れで直す
    step：設定を回せる刻み（0 なら細かく回せる）。keep=False は1回に回す量を刻みへ四捨五入して端数を捨てる、
    keep=True は端数も足した設定を覚えておき、その設定にいちばん近い刻みに合わせる
    返り値：aim［狙いの外れ］、out［品の外れ］、dial［その品を作ったときの設定］、turn［その品の後で設定が動いたか］（どれも 個×回）"""
    n, runs = z.shape; aim, out, dial = np.empty((n, runs)), np.empty((n, runs)), np.empty((n, runs))
    turn = np.zeros((n, runs), bool); u, want, total = np.zeros(runs), np.zeros(runs), np.zeros(runs)
    for t in range(n):
        dial[t] = u; aim[t] = m[t] + u; out[t] = aim[t] + z[t]
        if not share:
            continue
        total += out[t]
        if (t + 1) % every:
            continue
        x = total / every; total[:] = 0
        move = -share * x
        if line:
            move = np.where(np.abs(x) > line, move, 0.0)
        if step and keep:
            want = want + move; new = step * half_away(want / step)
        else:
            new = u + (step * half_away(move / step) if step else move)
        turn[t] = new != u; u = new
    return {"aim": aim, "out": out, "dial": dial, "turn": turn}


# ---- 式（毎回、同じ割合を直すとき） ----
def settled_spread(share, size=0.0):
    """とても長く続けたときの散らばり。size は1個ごとにでたらめに動く大きさ"""
    return float(np.sqrt(1 + (share ** 2 + size ** 2) / (share * (2 - share))))


def spread_by_rule(share, size=0.0, items=ITEMS):
    """1個目から items 個目までの散らばり（狙いの外れの2乗の平均を1個ずつ足し上げる）。share=0 なら直さないとき"""
    v = total = 0.0
    for _ in range(items):
        total += 1 + v; v = (1 - share) ** 2 * v + share ** 2 + size ** 2
    return float(np.sqrt(total / items))


def best_share(size=WANDER):
    """とても長く続けたとき、散らばりがいちばん小さくなる直す割合"""
    return float((np.sqrt(size ** 4 + 4 * size ** 2) - size ** 2) / 2)


def spread_by_batch(every, size=0.0, items=None):
    """every 個の平均ごとに全部直すときの散らばり。items を渡すと1個目からその個数まで（every で割り切れる数）、なければ長く続けたとき"""
    k = every; later = 1 + 1 / k + size ** 2 * ((k + 1) / 2 + (k - 1) * (2 * k - 1) / (6 * k))
    if items is None:
        return float(np.sqrt(later))
    return float(np.sqrt(((1 + size ** 2 * (k - 1) / 2) * k + later * (items - k)) / items))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    z, w = make_noise(), wander(); s = lambda *a, **k: make(z, *a, **k)
    sp = lambda R: float(np.sqrt(square(R["out"]).mean()))
    g = {"run1_first4_noise": z[:4, 0].tolist(), "run1_first4_wander": w[:4, 0].tolist(), "run1_last_wander": float(w[-1, 0]),
         "noise_sd": float(z.std())}
    R = s(still()); g["still_fifth_run1_first4_out"] = R["out"][:4, 0].tolist(); g["still_fifth_spread"] = sp(R)
    g["still_none_spread"] = sp(s(still(), 0)); g["still_all_spread"] = sp(s(still(), 1))
    R = s(still(), 1, LINE); g["still_line3_spread"] = sp(R); g["still_line3_turns"] = float(R["turn"].sum(0).mean())
    g["wander_none_spread"] = sp(s(w, 0)); g["wander_fifth_spread"] = sp(s(w)); g["wander_all_spread"] = sp(s(w, 1))
    R = s(w, 1, LINE); g["wander_line3_spread"] = sp(R); g["wander_line3_turns"] = float(R["turn"].sum(0).mean())
    g["drift_fifth_aim_last100"] = float(s(drift())["aim"][-100:].mean())
    R = s(jump()); g["jump_fifth_spread"] = sp(R); g["jump_fifth_aim_111"] = float(R["aim"][110].mean())
    g["jump_line3_spread"] = sp(s(jump(), 1, LINE))
    g["rule_all_settled"] = settled_spread(1); g["rule_best_share"] = best_share(); g["rule_wander_none"] = spread_by_rule(0, WANDER)
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
