"""共通：フォント・保存先・無音の切り取りの共通の場（場の種3357）"""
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
PURPLE = "#7b5ea7"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3357） ----------------
# 架空の録音200本。1本は、話の区間26と、その間の無音の区間25。0.01秒ごとに1点の音量（デシベル）を持つ。
# 話の音量は平均−20のまわりで波を打ち、始めの0.05秒で立ち上がり、終わりの0.15秒で小さくなる。無音は平均−55でばらつく。
FIELD_SEED = 3357
RECS = 200                               # 録音の本数
TALKS = 26                               # 1本の話の区間の数（無音の区間はその間の25）
COLS = 20000                             # 1本に用意する点の数（200秒分。余りは使わない）
TALK_MID, TALK_SIG = 2.25, 0.5           # 話の長さ（秒）の真ん中の値と、対数の標準偏差。平均2.55秒
REST_MID, REST_SIG = 0.51, 0.67          # 無音の長さ（秒）の真ん中の値と、対数の標準偏差。平均0.64秒
TALK, WAVE_SD, WAVE_TIE = -20.0, 5.0, 0.95    # 話の音量の平均、波の標準偏差、隣の点とのつながり
NOISE, NOISE_SD = -55.0, 3.0             # 無音（背景の雑音）の音量の平均と標準偏差。隣の点と関係なく決まる
FALL, RISE, DEPTH = 15, 5, 40.0          # 話の終わりに小さくなる点の数、始めの立ち上がりの点の数、下がる深さ（デシベル）
LINE, SHORTEST = -45.0, 20               # 主な音量の線と、切る最短の点の数（0.2秒）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "rec1_first3_talk_points": [211, 298, 299],
    "rec1_first3_rest_points": [61, 12, 30],
    "rec1_first3_level": [-55.9371, -48.8005, -42.8793],
    "rec1_first3_rest_level": [-49.5541, -58.8031, -55.1109],
    "rec1_points": 7817,
    "mean_talk_sec": 2.5382,
    "mean_rest_sec": 0.6454,
    "mean_rec_sec": 82.1293,
    "rest_share_pct": 19.6463,
    "talk_middle_level": -20.0534,
    "rest_level": -55.0005,
    "line50_20_rest_pct": 62.8778,
    "line50_20_talk_pct": 0.6835,
    "line50_20_times": 6220,
    "line50_50_rest_pct": 15.101,
    "line50_50_talk_pct": 0.092,
    "line50_50_times": 791,
    "line45_20_rest_pct": 99.5652,
    "line45_20_talk_pct": 3.019,
    "line45_20_times": 4999,
    "line45_50_rest_pct": 82.9582,
    "line45_50_talk_pct": 1.9045,
    "line45_50_times": 3113,
    "line40_20_rest_pct": 99.9312,
    "line40_20_talk_pct": 4.0933,
    "line40_20_times": 4973,
    "line40_50_rest_pct": 86.181,
    "line40_50_talk_pct": 2.7524,
    "line40_50_times": 3317,
    "line35_20_rest_pct": 99.9811,
    "line35_20_talk_pct": 5.0815,
    "line35_20_times": 4992,
    "line35_50_rest_pct": 88.4772,
    "line35_50_talk_pct": 3.5999,
    "line35_50_times": 3515,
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
    """録音ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。録音を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ録音での2つの割合の差 a÷b − c÷d と幅。録音ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """録音ごとの値の列 cols の平均から fn で出す値と、録音を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, recs=RECS, talk_mid=TALK_MID, rest_mid=REST_MID, rest_sig=REST_SIG, wave_tie=WAVE_TIE,
               noise_tie=0.0):
    """区間の長さと、点ごとのばらつきのもと（標準正規）。kind は 1＝話、2＝無音、0＝録音の外"""
    g = [np.random.default_rng([seed, i]) for i in range(4)]
    pts = lambda mid, sig, z, low: np.maximum(np.floor(100 * mid * np.exp(sig * z) + 0.5).astype(np.int64), low)
    rest = pts(rest_mid, rest_sig, g[0].standard_normal((recs, TALKS - 1)), 5)
    talk = pts(talk_mid, TALK_SIG, g[1].standard_normal((recs, TALKS)), 40)
    size = np.empty((recs, 2 * TALKS - 1), np.int64); size[:, 0::2] = talk; size[:, 1::2] = rest
    stop = np.cumsum(size, 1); begin = stop - size; total = stop[:, -1]
    if total.max() > COLS:
        raise ValueError("点の数が足りない")
    top = int(total.max()); t = np.arange(top)
    no = np.stack([np.searchsorted(stop[r], t, side="right") for r in range(recs)]); inside = no < size.shape[1]
    q = np.minimum(no, size.shape[1] - 1); kind = np.where(inside, 1 + q % 2, 0).astype(np.int8)
    wave = tied(g[2].standard_normal((recs, COLS))[:, :top], wave_tie)
    noise = tied(g[3].standard_normal((recs, COLS))[:, :top], noise_tie)
    return {"kind": kind, "no": q, "from_begin": t - np.take_along_axis(begin, q, 1),
            "to_stop": np.take_along_axis(stop, q, 1) - 1 - t, "begin": begin, "stop": stop, "size": size,
            "total": total, "wave": wave, "noise": noise}


def tied(z, tie):
    """前の点の tie 倍に新しいばらつきを足してつなげる（標準偏差は1のまま）"""
    if tie == 0:
        return z
    x = z.copy(); c = np.sqrt(1 - tie * tie)
    for i in range(1, z.shape[1]):
        x[:, i] = tie * x[:, i - 1] + c * z[:, i]
    return x


def level(F, noise=NOISE, noise_sd=NOISE_SD, talk=TALK, wave_sd=WAVE_SD, fall=FALL, rise=RISE, hit=None, hit_level=-30.0):
    """点ごとの音量（デシベル）。話の点は、話と雑音を強さで足す。noise は数か録音ごとの列、talk は数か点ごとの表、
    hit は一瞬の物音がまざる点の印"""
    n = np.asarray(noise, float).reshape(-1, 1) + noise_sd * F["noise"]
    drop = np.zeros(n.shape if n.shape[0] > 1 else F["kind"].shape)
    if fall:
        drop += DEPTH * np.maximum(fall - F["to_stop"], 0) / fall
    if rise:
        drop += DEPTH * np.maximum(rise - F["from_begin"], 0) / rise
    s = talk + wave_sd * F["wave"] - drop
    x = np.where(F["kind"] == 1, 10 * np.log10(10 ** (s / 10) + 10 ** (n / 10)), n)
    if hit is not None:
        x = np.where(hit & (F["kind"] == 2), hit_level, x)
    return x


# ---- 切る決まり ----
def runs_of(F, x, line=LINE, line_out=None):
    """線より下が続く所。始まり・終わり（その次の点）を、全部の録音をつないだ番号で返す。
    line_out を置くと、line を下回ったら始まり、line_out を上回るまで続く"""
    ok = F["kind"] > 0; low = np.zeros((len(x), x.shape[1] + 1), bool); low[:, :-1] = (x < line) & ok
    if line_out is not None:
        keep = np.zeros_like(low); keep[:, :-1] = (x <= line_out) & ok; on = np.zeros(len(x), bool); st = np.zeros_like(low)
        for i in range(low.shape[1]):
            on = low[:, i] | (on & keep[:, i]); st[:, i] = on
        low = st
    d = np.diff(np.concatenate([[False], low.ravel()]).astype(np.int8))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1), low.shape[1]


def cut(F, x, line=LINE, shortest=SHORTEST, after_talk=0, before_talk=0, line_out=None):
    """切る点の印。線より下が shortest 点以上続いたら切る。そのうち前の話の側に after_talk 点、次の話の側に
    before_talk 点を残す。切る回数（録音ごと）と、切る所の始まり・終わりの表も返す"""
    a, b, w = runs_of(F, x, line, line_out); k = b - a >= shortest; a, b = a[k] + after_talk, b[k] - before_talk
    k = b > a; a, b = a[k], b[k]; m = np.zeros(F["kind"].shape[0] * w + 1, np.int32)
    m[a] += 1; m[b] -= 1
    return {"mask": (np.cumsum(m)[:-1].reshape(-1, w)[:, :-1]) > 0, "times": np.bincount(a // w, minlength=len(F["kind"])),
            "rec": a // w, "a": a % w, "b": b - (a // w) * w}


def tally(F, C):
    """録音ごとの、切れた無音の点・無音の点・切れた話の点・話の点・切る回数"""
    t, r = F["kind"] == 1, F["kind"] == 2
    return {"rest_cut": (C["mask"] & r).sum(1), "rest": r.sum(1), "talk_cut": (C["mask"] & t).sum(1), "talk": t.sum(1),
            "times": C["times"]}


def edges(F, C):
    """無音の区間25ごとに、前の話の終わりが欠けた点の数と、次の話の始めが欠けた点の数［録音×25］"""
    M = C["mask"]; R, T = M.shape; t = np.arange(T); i = np.arange(R)[:, None]
    gap_l = np.maximum.accumulate(np.where(M, -1, t), 1)             # その点までで、最後に切らなかった点
    gap_r = np.minimum.accumulate(np.where(M, T, t)[:, ::-1], 1)[:, ::-1]
    end = F["stop"][:, 0:-1:2] - 1; first = F["begin"][:, 2::2]
    return end - gap_l[i, end], gap_r[i, first] - first


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); x = level(F); s = F["size"]
    g = {"rec1_first3_talk_points": s[0, :6:2].tolist(), "rec1_first3_rest_points": s[0, 1:6:2].tolist(),
         "rec1_first3_level": [float(v) for v in x[0, :3]], "rec1_first3_rest_level": [float(v) for v in x[0, s[0, 0]:s[0, 0] + 3]],
         "rec1_points": int(F["total"][0]), "mean_talk_sec": float(s[:, 0::2].mean() / 100), "mean_rest_sec": float(s[:, 1::2].mean() / 100),
         "mean_rec_sec": float(F["total"].mean() / 100), "rest_share_pct": float(100 * (F["kind"] == 2).sum() / F["total"].sum()),
         "talk_middle_level": float(x[(F["kind"] == 1) & (F["from_begin"] >= RISE) & (F["to_stop"] >= FALL)].mean()),
         "rest_level": float(x[F["kind"] == 2].mean())}
    for line in (-50, -45, -40, -35):
        for m in (20, 50):
            T = {k: int(v.sum()) for k, v in tally(F, cut(F, x, line, m)).items()}; t = "line%d_%d_" % (-line, m)
            g[t + "rest_pct"] = 100 * T["rest_cut"] / T["rest"]; g[t + "talk_pct"] = 100 * T["talk_cut"] / T["talk"]
            g[t + "times"] = T["times"]
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
