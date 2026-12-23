"""共通：フォント・保存先・点滅のそろいの共通の場（場の種3405）"""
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
PURPLE, BROWN, PINK = "#7b5ea7", "#7a5a2f", "#c2408f"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3405） ----------------
# 架空の灯り。1つずつ自分の速さで角度が進み、1回り（360度）するたびに1回光る。角度と速さはラジアン（1回り＝2π）で持つ。
#   角度の進む速さ ＝ 自分の速さ ＋ 合わせる強さ × （見える相手の「sin（相手の角度 − 自分の角度）」の平均）
# 自分の速さは、平均6・標準偏差0.5（1秒あたり。1回り約1.05秒）の、左右対称の山の形。始めの角度はでたらめ。
# 全部の灯りに同じ6を足しても差は変わらないので、角度は「平均の速さ6で回りながら見た角度」で計算する。
FIELD_SEED = 3405
RUNS = 1000                              # 回の数（どの決め方でも、同じ回は同じ速さと始めの角度を使う）
LIGHTS = 100                             # 主な灯りの数（少ない場では頭から使う）
MEAN_SPEED = 6.0                         # 自分の速さの平均（ラジアン／秒）
SPREAD = 0.5                             # 自分の速さの標準偏差（ラジアン／秒）
SECONDS = 60                             # 1回の長さ（秒）
STEP = 0.1                               # 計算の刻み（秒）
TAIL = 30                                # そろい具合を数える後ろの時間（秒）。30〜60秒の平均

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first4_z": [0.213, 0.6588, 1.2608, -0.0228],
    "run1_first4_start": [2.4307, 5.0269, 1.3696, 0.0653],
    "z_mean": 0.0052,
    "z_sd": 0.9957,
    "start_level": 0.0891,
    "all_0.2_run1_level": 0.1335,
    "all_0.2_level": 0.1074,
    "all_0.2_sd": 0.0197,
    "all_0.2_reach": 2.3913,
    "all_1_run1_level": 0.7372,
    "all_1_level": 0.7111,
    "all_1_sd": 0.1021,
    "all_1_reach": 11.6857,
    "all_2_run1_level": 0.9645,
    "all_2_level": 0.9649,
    "all_2_sd": 0.0058,
    "all_2_reach": 3.7428,
    "ring_2_level": 0.1924,
    "grid_2_level": 0.6872,
    "rule_turning_point": 0.7979,
    "rule_level_1": 0.7151,
    "rule_level_2": 0.9642,
    "rule_slowed_speed": 5.035,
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
    """同じ回で対にした値 a・b の、平均どうしの割り算と幅。回を1つの単位にする"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / abs(b.mean()) / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols から fn(選んだ列...) で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i] for x in c])
    return float(fn(*c)), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 乱数 ----
def make_field(seed=FIELD_SEED, lights=LIGHTS, runs=RUNS, shape="hill"):
    """速さのばらつきの元 z（平均0・標準偏差1）と始めの角度 a（0〜2π）。どちらも［灯り×回］
    hill：左右対称の山の形（主）。確かめ用に、flat：±√3 の間で均しい、tails：10個に1個ほどは散らばりが3倍、
    camps：速い組と遅い組が半分ずつ（±0.9のまわりに標準偏差√0.19）。どれも標準偏差は1"""
    size = (lights, runs); z = np.random.default_rng([seed, 0]).standard_normal(size)
    a = np.random.default_rng([seed, 1]).random(size) * 2 * np.pi
    if shape != "hill":
        u = np.random.default_rng([seed, 2]).random(size)
        z = {"flat": lambda: (2 * u - 1) * np.sqrt(3), "tails": lambda: z * np.where(u < 0.1, 3, 1) / np.sqrt(1.8),
             "camps": lambda: np.where(u < 0.5, 0.9, -0.9) + np.sqrt(0.19) * z}[shape]()
    return z, a


def make_links(seed, count, lights=60, runs=RUNS):
    """輪に足す線［2×線×回］。隣どうしでない2つの灯りを結び、同じ組は2度選ばない。少ない線の場は、多い場の頭の線"""
    i, j = np.triu_indices(lights, 2); keep = ~((i == 0) & (j == lights - 1)); i, j = i[keep], j[keep]
    g = np.random.default_rng([seed, 0]); p = np.stack([g.permutation(len(i))[:count] for _ in range(runs)], 1)
    return np.stack([i[p], j[p]])


def make_picks(seed, count, lights=LIGHTS, runs=RUNS):
    """見る相手［相手×灯り×回］。自分を除いたほかの灯りから、同じ相手を2度選ばずにでたらめに count 個（一方向に見る）"""
    u = np.random.default_rng([seed, 1]).random((lights, runs, lights - 1), dtype=np.float32)
    k = np.argpartition(u, count, axis=2)[:, :, :count].transpose(2, 0, 1)
    return k + (k >= np.arange(lights)[None, :, None])


# ---- 見える相手 ----
def sums(S, C, see, extra):
    """見える相手の sin と cos の合計［灯り×回］と、相手の数"""
    n, runs = S.shape
    if see == "all":                     # 全部（自分も入れる。自分との差は0なので、遅れのない場では効かない）
        return S.sum(0, keepdims=True), C.sum(0, keepdims=True), n
    if see == "ring":                    # 輪の両隣の2つ。extra があれば、足した線の相手も
        a, b = (np.roll(X, 1, 0) + np.roll(X, -1, 0) for X in (S, C)); k = 2
        if extra is not None:
            to, fro, k = extra
            a += np.bincount(to, S.ravel()[fro], n * runs).reshape(n, runs).astype(np.float32); b += np.bincount(to, C.ravel()[fro], n * runs).reshape(n, runs).astype(np.float32)
        return a, b, k
    if see == "line":                    # 端のある1列（端の灯りは相手が1つ）
        a, b = np.zeros_like(S), np.zeros_like(C)
        for X, y in ((S, a), (C, b)):
            y[1:] += X[:-1]; y[:-1] += X[1:]
        k = np.full((n, 1), 2, np.float32); k[[0, -1]] = 1
        return a, b, k
    if see == "grid":                    # 縦横の4つ（端は反対の端につながる正方形の格子）
        m = int(round(n ** 0.5)); f = lambda X: sum(np.roll(X.reshape(m, m, runs), d, ax) for ax in (0, 1) for d in (1, -1)).reshape(n, runs)
        return f(S), f(C), 4
    if see == "pick":                    # 灯りごとに決めた相手（extra は平らにした番号［相手×灯り×回］）
        return S.ravel()[extra].sum(0), C.ravel()[extra].sum(0), len(extra)
    raise ValueError(see)


# ---- 灯りを流す ----
def shine(speed, start, strength, see="all", seconds=SECONDS, step=STEP, delay=0.0, links=None, picks=None, deaf=0,
          cut=None, plain=False, mark=None):
    """speed：平均の速さ6からの差［灯り×回］（ラジアン／秒）　start：始めの角度［灯り×回］　strength：合わせる強さ
    delay：相手の光を何秒遅れて見るか（step の倍数。自分の角度は遅れない。光り始める前は速さ6で回っていたとみなす）
    links：make_links の線（see="ring" だけ）　picks：make_picks の相手（see="pick" だけ）
    deaf：頭から何個が相手に合わせないか（光は見える）　cut：この秒から後は強さ0（だれも合わせない）
    plain：True なら相手の数で割らずに足す　mark：この秒の角度を控える
    返り値：level［時刻×回］＝各時刻のそろい具合（角度の向きの平均の長さ、0〜1）、end［灯り×回］＝終わりの角度、
    mark［灯り×回］＝控えた角度、rest［時刻×回］＝合わせない灯りを除いたそろい具合（deaf＞0 のとき）"""
    n, runs = speed.shape; T = int(round(seconds / step)); d = int(round(delay / step)); extra = None
    speed = np.asarray(speed, np.float32); x = np.array(start, np.float32); step32 = np.float32(step)   # 32ビットの小数で軽くする
    if links is not None:
        i, j = (links[k] * runs + np.arange(runs) for k in (0, 1)); to = np.concatenate([i.ravel(), j.ravel()])
        extra = to, np.concatenate([j.ravel(), i.ravel()]), 2 + np.bincount(to, minlength=n * runs).reshape(n, runs).astype(np.float32)
    if picks is not None:
        extra = picks * runs + np.arange(runs)
    turn = MEAN_SPEED * delay; ct, st = np.float32(np.cos(turn)), np.float32(np.sin(turn)); past = []; out = {"level": np.empty((T + 1, runs))}
    if deaf:
        out["rest"] = np.empty((T + 1, runs))

    def pull(S, C, k):                   # 相手に引かれる速さ。k＝時刻の番号
        g = strength if cut is None or k * step < cut - 1e-9 else 0.0
        if g == 0:
            return np.zeros_like(S)
        if d:
            P, Q = past[max(k - d, 0)]; a, b, m = sums(P, Q, see, extra)
            if see == "all":
                a, b = a - P, b - Q      # 遅れた自分の光は見ない
            a, b = a * ct - b * st, b * ct + a * st
        else:
            a, b, m = sums(S, C, see, extra)
        v = np.float32(g) * (a * C - b * S)
        if not plain:
            v = v / (m if np.ndim(m) else np.float32(m))
        if deaf:
            v[:deaf] = 0
        return v

    for k in range(T + 1):
        S, C = np.sin(x), np.cos(x); out["level"][k] = np.hypot(S.mean(0), C.mean(0))
        if d:
            past.append((S, C))
            if len(past) > d + 2:
                past[len(past) - d - 3] = None
        if deaf:
            out["rest"][k] = np.hypot(S[deaf:].mean(0), C[deaf:].mean(0))
        if mark is not None and k == int(round(mark / step)):
            out["mark"] = x.copy()
        if k == T:
            break
        v = speed + pull(S, C, k); y = x + step32 * v
        if d:
            w = speed + pull(np.sin(y), np.cos(y), k + 1)
        else:
            w = speed + pull(np.sin(y), np.cos(y), k if cut is not None and k * step < cut - 1e-9 else k + 1)
        x = x + step32 / 2 * (v + w)
    out["end"] = x
    return out


# ---- 数える ----
def settled(level, tail=TAIL, step=STEP):
    """そろい具合：終わりの tail 秒の平均［回］"""
    return level[-int(round(tail / step)):].mean(0)


def first_cross(level, line, up=True, step=STEP):
    """level［時刻×回］が line［回］に初めて届く（up=False なら line まで落ちる）時刻［回］（秒）。刻みの間はまっすぐ結んで読む。届かない回は nan"""
    hit = level >= line if up else level <= line; k = hit.argmax(0); r = np.arange(level.shape[1])
    p, q = level[np.maximum(k - 1, 0), r], level[k, r]; t = np.where(k == 0, 0.0, k - 1 + (line - p) / np.where(k == 0, 1.0, q - p)) * step
    return np.where(hit.any(0), t, np.nan)


def reach(level, share=0.9, step=STEP):
    """そろうまでの時間［回］（秒）：その回の落ち着いた値（後ろ30秒の平均）の share 倍に初めて届いた時刻"""
    return first_cross(level, share * settled(level, step=step), True, step)


def off_beat(mark, end, turns=1.0):
    """全体の速さに入らない灯りか［灯り×回］：mark から end までに進んだ角度が、同じ回の灯りの真ん中の値から turns 回り以上離れたもの"""
    go = end - mark
    return np.abs(go - np.median(go, 0)) >= turns * 2 * np.pi


# ---- 式 ----
def turning_point(spread=SPREAD):
    """全部が見え、灯りがとても多いときの、そろい始める強さ＝2÷（π×速さの分布の真ん中の高さ）"""
    return float(2 * np.sqrt(2 * np.pi) * spread / np.pi)


def level_by_rule(strength, spread=SPREAD):
    """全部が見え、灯りがとても多く、長くたったときのそろい具合（速さが左右対称の山の形）。そろう所がなければ0"""
    if strength <= turning_point(spread):
        return 0.0
    t = np.linspace(-np.pi / 2, np.pi / 2, 20001); lo, hi = 1e-9, 1.0
    f = lambda r: strength * (np.cos(t) ** 2 * np.exp(-(strength * r * np.sin(t) / spread) ** 2 / 2)).mean() * np.pi / (spread * np.sqrt(2 * np.pi)) - 1
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) > 0 else (lo, m)
    return float(lo)


def slowed_speed(strength, delay, level=1.0):
    """相手を delay 秒遅れて見るときの、そろった全体の速さ（ラジアン／秒）：v ＝ 6 − 強さ×level×sin（v×遅れ）を満たす値（6から順にたどる）"""
    v = MEAN_SPEED
    for _ in range(2000):
        v = v + 0.2 * (MEAN_SPEED - strength * level * np.sin(v * delay) - v)
    return float(v)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    z, a = make_field(); g = {"run1_first4_z": z[:4, 0].tolist(), "run1_first4_start": a[:4, 0].tolist(), "z_mean": float(z.mean()),
                              "z_sd": float(z.std()), "start_level": float(np.hypot(np.sin(a).mean(0), np.cos(a).mean(0)).mean())}
    for s in (0.2, 1.0, 2.0):
        o = shine(SPREAD * z, a, s); t = "all_%g_" % s; v = settled(o["level"])
        g[t + "run1_level"] = float(v[0]); g[t + "level"] = float(v.mean()); g[t + "sd"] = float(v.std(ddof=1)); g[t + "reach"] = float(reach(o["level"]).mean())
    for see in ("ring", "grid"):
        g[see + "_2_level"] = float(settled(shine(SPREAD * z, a, 2.0, see)["level"]).mean())
    g["rule_turning_point"] = turning_point(); g["rule_level_1"] = level_by_rule(1.0); g["rule_level_2"] = level_by_rule(2.0)
    g["rule_slowed_speed"] = slowed_speed(2.0, 0.1)
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
