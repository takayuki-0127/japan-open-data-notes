"""共通：フォント・保存先・積み木の塔のずれの共通の場（場の種3873）"""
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


# ---------------- 共通の場（場の種3873） ----------------
# 1辺4cm・高さ2cm・同じ重さの木の積み木を、机の上に1つずつ積む。置く場所は縦と横に別々にずれる（mm）。
# どの境目でも、その上にある積み木全部の重さの真ん中が、上下の積み木の重なりの中にあれば立っている。
# 1段置くごとに全部の境目を調べ、1か所でも外へ出たら、その段で崩れたとする。置く時の揺れやすべりは入れていない。
FIELD_SEED = 3873
TOWERS = 100_000               # 20段まで積む塔の数
HIGH_TOWERS = 20_000           # そのうち先頭の、150段まで積み続ける塔の数
LEVELS, HIGH_LEVELS = 20, 150
SPREAD = 3.0                   # 1段のずれの標準偏差（mm）
HALF = 20.0                    # 積み木の1辺の半分（mm）
BATCH = 500                    # まとめて計算する塔の数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "tower1_levels2_to_4_side_mm": [2.3867, -1.4483, -0.0871],
    "tower1_levels2_to_4_depth_mm": [2.8074, -0.9465, 5.0029],
    "tower1_top_mm": [2.4055, -4.4382],
    "tower1_to_5_room_mm": [9.8693, 5.7463, 12.9597, 7.5202, 5.223],
    "tower1_to_5_high_level": [37, 78, 139, 87, 54],
    "fallen_by_20": 4599,
    "mean_room_standing_mm": 7.7064,
    "median_room_standing_mm": 7.9936,
    "high_fallen_by_20_30_40_60_100_150": [933, 3570, 6943, 13092, 18587, 19855],
    "high_median_level": 50,
    "high_10pct_90pct_level": [25, 92],
    "mean_abs_shift_mm": 2.3936,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    f = lambda v: [f(a) for a in v] if isinstance(v, (list, tuple)) else (v if isinstance(v, int) else round_half_up(v, nd))
    return {k: f(v) for k, v in d.items()}


# ---- 幅 ----
def share_band(hit):
    """当てはまる割合（%）と幅（割合±1.96×標準誤差）"""
    h = np.asarray(hit, float); p = h.mean(); e = 1.96 * np.sqrt(p * (1 - p) / len(h))
    return float(p * 100), float((p - e) * 100), float((p + e) * 100)


def gap_band(a, b):
    """同じ塔どうしで比べた割合の差 a−b（ポイント）と幅"""
    d = np.asarray(a, float) - np.asarray(b, float); e = 1.96 * d.std() / np.sqrt(len(d))
    return float(d.mean() * 100), float((d.mean() - e) * 100), float((d.mean() + e) * 100)


def ratio_band(a, b):
    """同じ塔どうしで比べた割合の比 a÷b と幅（比の対数の散らばりから）"""
    a, b = np.asarray(a, float), np.asarray(b, float); p, q = a.mean(), b.mean()
    e = 1.96 * (a / p - b / q).std() / np.sqrt(len(a))
    return float(p / q), float(p / q * np.exp(-e)), float(p / q * np.exp(e))


def median_band(x):
    """真ん中の値と幅（並べた順の番号を、半分±1.96×√個数÷2 だけずらした所の値）"""
    x = np.sort(np.asarray(x, float)); n = len(x); e = 1.96 * np.sqrt(n) / 2
    return float(q_inv(x, 0.5)), float(x[max(int(np.floor(n / 2 - e)), 0)]), float(x[min(int(np.ceil(n / 2 + e)), n - 1)])


# ---- ずれを引く ----
def draws(seed=FIELD_SEED, high=True):
    """ずれのもと（標準偏差1）。返り値：20段の塔［100,000×19×2］と、150段の塔［20,000×149×2］。
    2段目から上の段の、横・縦の順。先に20段分を全部の塔で引き、次に先頭20,000本の21〜150段目を引く"""
    rng = np.random.default_rng([seed, 0]); z = rng.standard_normal((TOWERS, LEVELS - 1, 2))
    if not high:
        return z, None
    return z, np.concatenate([z[:HIGH_TOWERS], rng.standard_normal((HIGH_TOWERS, HIGH_LEVELS - LEVELS, 2))], 1)


# ---- 積む ----
def place_on_last(e):
    """すぐ下の積み木に合わせて置く。e：ずれ（mm）［塔×(段−1)×2］。返り値：置いた場所［塔×段×2］（いちばん下は0）"""
    return np.concatenate([np.zeros_like(e[:, :1]), np.cumsum(e, 1)], 1)


def place_on_first(e):
    """いちばん下の積み木に合わせて置く"""
    return np.concatenate([np.zeros_like(e[:, :1]), e], 1)


def place_pull_back(e, every, part=1.0, reach=15.0):
    """すぐ下に合わせて置くが、every 段ごとに、いちばん下の真上をねらう。
    ねらいは、すぐ下の積み木から横・縦それぞれ reach mm まで。part：戻す割合（1で全部、0.5で半分）。
    every 段ごと＝いちばん下を1段目として、(every＋1)・(2×every＋1)…段目で戻す"""
    p = np.zeros((e.shape[0], e.shape[1] + 1, 2))
    for i in range(1, p.shape[1]):
        last = p[:, i - 1]; aim = last
        if every and i % every == 0:
            aim = last + np.clip(-part * last, -reach, reach)
        p[:, i] = aim + e[:, i - 1]
    return p


# ---- 崩れを見る ----
def _first_out_1(x, w, half):
    """1方向だけで見る。x：場所［段×塔］、w：重さ［段×塔］か None。
    「真ん中がふちの中」を割り算せずに「重さ×場所の合計が、ふち×重さの合計の中」で調べる（同じこと）"""
    n, t = x.shape; level = np.full(t, n + 1); where = np.zeros(t, int); depth = np.zeros(t)
    lo = np.maximum(x[:-1], x[1:]) - half; hi = np.minimum(x[:-1], x[1:]) + half
    s = np.cumsum(x if w is None else x * w, 0); c = None if w is None else np.cumsum(w, 0); live = np.arange(t)
    up, dn = np.empty_like(lo), np.empty_like(lo)               # 境目ごとの、合計の上限と下限
    stand = np.ones(t, bool)
    for m in range(1, n):                       # m＋1段目を置いた所。境目は下から0〜m−1
        up[m - 1] = s[m - 1]; dn[m - 1] = s[m - 1]
        up[:m] += hi[:m] if w is None else hi[:m] * w[m]; dn[:m] += lo[:m] if w is None else lo[:m] * w[m]
        bad = ((s[m] > up[:m].min(0)) | (s[m] < dn[:m].max(0))) & stand
        if bad.any():
            k = np.arange(m, 0, -1)[:, None] if w is None else c[m, bad] - c[:m][:, bad]
            mid = (s[m, bad] - s[:m][:, bad]) / k; out = np.maximum(lo[:m][:, bad] - mid, mid - hi[:m][:, bad])
            i = live[bad]; level[i] = m + 1; where[i] = out.argmax(0) + 1; depth[i] = out.max(0)
            stand[bad] = False
            if not stand.any():
                break
            if stand.mean() < 0.85:             # 崩れた塔が増えたら、立っている塔だけに詰める（速くするため）
                lo, hi, s, up, dn = (v[:, stand] for v in (lo, hi, s, up, dn)); live = live[stand]
                if w is not None:
                    w, c = w[:, stand], c[:, stand]
                stand = np.ones(len(live), bool)
    return level, where, depth


def collapse(p, w=None, half=HALF, sides=(0, 1)):
    """塔ごとの、崩れた段（最後まで立っていれば 段＋1）と、その時いちばん大きく外へ出た境目（下から1、2…。立っていれば0）。
    横と縦は別々に調べてよい（重なりが四角なので）。sides=(0,) なら正面から見た横の向きだけ"""
    lv, wh = [], []
    for a in range(0, len(p), BATCH):
        q = p[a:a + BATCH]; v = None if w is None else w[a:a + BATCH].T
        r = [_first_out_1(q[:, :, s].T, v, half) for s in sides]
        level, where, depth = r[0]
        for l2, w2, d2 in r[1:]:
            take = (l2 < level) | ((l2 == level) & (d2 > depth))
            level, where, depth = np.where(take, l2, level), np.where(take, w2, where), np.where(take, d2, depth)
        lv.append(level); wh.append(where)
    return np.concatenate(lv), np.concatenate(wh)


def room(p, w=None, half=HALF):
    """積み終わった形での、境目ごとの余裕（mm）［塔×(段−1)］：重さの真ん中から、重なりのふちまでの近い方の長さ。外へ出ていれば負"""
    n = p.shape[1]
    if w is None:
        k = np.arange(n, 0, -1)[None, :, None]; mid = np.cumsum(p[:, ::-1], 1)[:, ::-1] / k
    else:
        mid = np.cumsum((p * w[..., None])[:, ::-1], 1)[:, ::-1] / np.cumsum(w[:, ::-1], 1)[:, ::-1][..., None]
    up = mid[:, 1:]
    return np.minimum(up - np.maximum(p[:, :-1], p[:, 1:]) + half, np.minimum(p[:, :-1], p[:, 1:]) + half - up).min(2)


def field_check():
    """共通の場の確かめの値を出す（丸める前）"""
    z, zh = draws(); p = place_on_last(SPREAD * z); lv, wh = collapse(p); r = room(p).min(1); hv, _ = collapse(place_on_last(SPREAD * zh))
    ok = lv > LEVELS
    return {
        "tower1_levels2_to_4_side_mm": [float(v) for v in p[0, 1:4, 0]],
        "tower1_levels2_to_4_depth_mm": [float(v) for v in p[0, 1:4, 1]],
        "tower1_top_mm": [float(v) for v in p[0, -1]],
        "tower1_to_5_room_mm": [float(v) for v in r[:5]],
        "tower1_to_5_high_level": [int(v) for v in hv[:5]],
        "fallen_by_20": int((~ok).sum()),
        "mean_room_standing_mm": float(r[ok].mean()),
        "median_room_standing_mm": float(q_inv(r[ok], 0.5)),
        "high_fallen_by_20_30_40_60_100_150": [int((hv <= n).sum()) for n in (20, 30, 40, 60, 100, 150)],
        "high_median_level": int(q_inv(hv, 0.5)),
        "high_10pct_90pct_level": [int(q_inv(hv, 0.1)), int(q_inv(hv, 0.9))],
        "mean_abs_shift_mm": float(np.abs(SPREAD * z).mean()),
    }
