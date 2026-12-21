"""共通：フォント・保存先・企画149の共通の場（場の種2577）"""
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

# ---------------- 企画149 共通の場（場の種2577） ----------------
# 架空の箱庭のゲーム。草（量）・草を食べる生き物（以下「食べられる側」、匹）・それを食べる生き物（以下「食べる側」、匹）。
# 1日ずつ、下の順で進める（step の説明）。「式」＝1日ずつ期待値で進める決まりのくり返し（1本の道）、
# 「1匹ずつ」＝1匹ごとに確率で決める（同じ確率の1匹ずつを数でまとめて二項分布で引く）を 1,000回くり返す。
FIELD_SEED = 2577
RUNS = 1000                    # くり返し 1,000回
DAYS = 1000                    # 1,000日
N0, P0 = 100, 10               # 初め：食べられる側100匹・食べる側10匹
AREA = 1.0                     # 箱庭の広さ（場面12だけ2）
G_CAP = 4000.0                 # 草の上限（広さ1あたり。初めは上限いっぱい）
G_GROW = 0.10                  # 草の伸び：毎日、上限までの残りの1割が伸びる
EAT_G = 1.0                    # 食べられる側1匹が1日に食べたい草の量
BIRTH_N = 0.12                 # 食べられる側の生まれる割合（1匹1日、食べたい草が足りた割合 φ を掛ける）
LOSS_N = 0.02                  # 食べられる側のいなくなる割合（1匹1日、食べられる分は別）
MEET = 0.001                   # 出会って食べる強さ：食べられる側1匹が1日に食べられる確率＝1−exp(−MEET×食べる側の数÷広さ)
BIRTH_P = 0.25                 # 食べる側：食べた1匹ごとに1匹生まれる確率
LOSS_P = 0.04                  # 食べる側のいなくなる割合（1匹1日）
CAP = None                     # 1匹が1日に食べる上限（既定なし。場面3）
HIDE = 0.0                     # 隠れる場所の広さの割合（既定0。場面6・8 で0.2）
HIDE_SPOTS = 250.0             # 隠れる場所に入れる数＝HIDE×HIDE_SPOTS×広さ（2割なら50匹まで）
PEAK_W = 20                    # 山・谷の見つけ方：前後20日の中でいちばん大きい（小さい）日

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_149.md の「共通の場の確かめの値」）
    "det_N_d10_50_100_200": [235.215, 110.664, 25.621, 19.799],
    "det_P_d10_50_100_200": [10.139, 237.522, 44.575, 91.596],
    "det_N_peak_days": [27, 151, 269, 385, 500, 616, 731, 847, 962],
    "det_N_period": 116.875,
    "det_N_ratio": 27.77,
    "run1_N_d1_5": [113, 118, 128, 136, 149],
    "run1_P_d1_5": [10, 10, 9, 10, 10],
    "run1to5_N_d100": [14, 11, 15, 41, 12],
    "mean_N_d50": 134.056,
    "mean_N_all": 162.058,
    "mean_P_all": 77.855,
    "gone_N_pct": 22.2,
    "gone_P_pct": 22.0,
    "gone_both_pct": 20.9,
    "gone_P_mean_day": 425.414,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def simulate(det=False, runs=RUNS, days=DAYS, seed=FIELD_SEED, n0=N0, p0=P0, area=AREA, g_cap=G_CAP,
             g_grow=G_GROW, eat_g=EAT_G, birth_n=BIRTH_N, loss_n=LOSS_N, meet=MEET, birth_p=BIRTH_P,
             loss_p=LOSS_P, cap=CAP, hide=HIDE, hide_spots=HIDE_SPOTS):
    """箱庭を days 日進める。det=True なら式（期待値で1本、runs は1になる）、False なら1匹ずつ runs 回。
    1日の進め方（この順）：
      ① 草が伸びる：G ← G + g_grow×(g_cap×area − G)
      ② 食べられる側が草を食べる：食べたい量 eat_g×N、足りた割合 φ＝min(1, G÷食べたい量)（N＝0 なら φ＝1）。G ← G − 食べたい量×φ
      ③ 食べられる側が生まれる：B ~ 二項(N, birth_n×φ)／いなくなる：L ~ 二項(N, loss_n)。N ← N + B − L
      ④ 隠れる：1匹ずつ、隠れる場所の広さの割合 hide の確率で隠れる場所に入る。入れるのは H＝hide×hide_spots×area 匹まで。
         隠れた数 S＝min(二項(N, hide), ⌊H⌋)（hide＝0 なら0）
      ⑤ 食べられる：E ~ 二項(N − S, 1 − exp(−meet×P÷area))。上限 cap があれば E ← min(E, ⌊cap×P⌋)。N ← N − E
      ⑥ 食べる側が生まれる：C ~ 二項(E, birth_p)／いなくなる：M ~ 二項(P, loss_p)。P ← P + C − M
    乱数は毎日 ③B・③L・④S・⑤E・⑥C・⑥M の順に、runs 個ずつ引く（H＝0 の日も④を引く）。
    式（det=True）は二項の代わりに期待値（S＝min(hide×N, H)、E は cap×P で頭打ち）を使い、
    その日の終わりに1未満になった数は0（いなくなった）にする。
    返り値 dict：N・P・G・S（(days+1)×runs。0行目が初め。S は④で隠れた数、0行目は0）、vis（見える数＝N−S、その日の終わり）"""
    rng = np.random.default_rng(seed)
    m = 1 if det else runs
    G = np.full(m, g_cap * area); N = np.full(m, float(n0)); P = np.full(m, float(p0))
    H = hide * hide_spots * area
    outN = np.zeros((days + 1, m)); outP = np.zeros((days + 1, m)); outG = np.zeros((days + 1, m))
    outS = np.zeros((days + 1, m))
    outN[0], outP[0], outG[0] = N, P, G
    pe_c = 1.0 - np.exp(-meet / area)
    for t in range(days):
        G = G + g_grow * (g_cap * area - G)
        need = eat_g * N
        phi = np.where(need > 0, np.minimum(1.0, G / np.where(need > 0, need, 1.0)), 1.0)
        G = G - need * phi
        ph = 1.0 - np.exp(-meet * P / area)
        if det:
            N = N + N * birth_n * phi - N * loss_n
            S = np.minimum(N * hide, H)
            E = (N - S) * ph
            if cap is not None:
                E = np.minimum(E, cap * P)
            N = N - E
            P = P + E * birth_p - P * loss_p
            N = np.where(N < 1.0, 0.0, N); P = np.where(P < 1.0, 0.0, P)
        else:
            Ni = N.astype(np.int64)
            B = rng.binomial(Ni, birth_n * phi); L = rng.binomial(Ni, loss_n)
            N = N + B - L
            Ni = N.astype(np.int64)
            S = np.minimum(rng.binomial(Ni, hide), np.floor(H)).astype(float)
            E = rng.binomial((N - S).astype(np.int64), ph).astype(float)
            if cap is not None:
                E = np.minimum(E, np.floor(cap * P))
            N = N - E
            C = rng.binomial(E.astype(np.int64), birth_p); M = rng.binomial(P.astype(np.int64), loss_p)
            P = P + C - M
        outN[t + 1], outP[t + 1], outG[t + 1], outS[t + 1] = N, P, G, S
    return dict(N=outN, P=outP, G=outG, S=outS, vis=outN - outS)


def peaks(x, w=PEAK_W, kind="max"):
    """山（kind="max"）・谷（"min"）の日：前後 w 日（w ≤ t ≤ 長さ−1−w の日だけ見る）の中でいちばん大きい（小さい）日。
    同じ値が並ぶときはいちばん早い日。山は値が0より大きい日だけ。返り値：日の配列"""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 * w + 1:
        return np.array([], dtype=int)
    win = np.lib.stride_tricks.sliding_window_view(x, 2 * w + 1)
    c = x[w:n - w]
    if kind == "max":
        ok = (c == win.max(axis=1)) & (np.argmax(win, axis=1) == w) & (c > 0)
    else:
        ok = (c == win.min(axis=1)) & (np.argmin(win, axis=1) == w)
    return np.nonzero(ok)[0] + w


def wave(x, w=PEAK_W, start=0, end=None):
    """1本の数の動き x の [start, end] 日の波（山は x 全体で peaks() で見つけ、その中で start〜end 日に入る山だけ使う）：山の日、周期（山と次の山の日の差の平均）、
    山の平均・谷の平均（谷＝となりあう山の間でいちばん小さい値）、開き＝山の平均÷谷の平均（谷の平均が0なら inf）。
    山が2つ未満なら周期・谷は nan"""
    x = np.asarray(x, float)
    end = len(x) - 1 if end is None else end
    pk = peaks(x, w)                                   # 山は1,000日全体で見つけ、[start, end] に入る日だけ使う
    pk = pk[(pk >= start) & (pk <= end)]
    out = dict(peak_days=pk, n_peaks=len(pk), period=np.nan, peak_mean=np.nan, trough_mean=np.nan, ratio=np.nan)
    if len(pk) >= 1:
        out["peak_mean"] = float(x[pk].mean())
    if len(pk) >= 2:
        tr = np.array([x[a:b + 1].min() for a, b in zip(pk[:-1], pk[1:])])
        out["period"] = float(np.diff(pk).mean())
        out["trough_mean"] = float(tr.mean())
        out["ratio"] = float(out["peak_mean"] / tr.mean()) if tr.mean() > 0 else np.inf
    return out


def gone_day(x):
    """いなくなった日（初めて0になった日。1,000日までいれば −1）。x は (days+1)×runs か1本"""
    x = np.asarray(x)
    z = x == 0
    if x.ndim == 1:
        return int(np.argmax(z)) if z.any() else -1
    return np.where(z.any(axis=0), np.argmax(z, axis=0), -1)


def field_check():
    """共通の場の確かめの値（既定の置き方。式1本と1匹ずつ1,000回）"""
    d = simulate(det=True)
    s = simulate()
    N, P = s["N"], s["P"]
    gN, gP = gone_day(N), gone_day(P)
    wd = wave(d["N"][:, 0])
    got = {
        "det_N_d10_50_100_200": [round_half_up(d["N"][t, 0], 3) for t in (10, 50, 100, 200)],
        "det_P_d10_50_100_200": [round_half_up(d["P"][t, 0], 3) for t in (10, 50, 100, 200)],
        "det_N_peak_days": [int(v) for v in wd["peak_days"]],
        "det_N_period": round_half_up(wd["period"], 3),
        "det_N_ratio": round_half_up(wd["ratio"], 3),
        "run1_N_d1_5": [int(v) for v in N[1:6, 0]],
        "run1_P_d1_5": [int(v) for v in P[1:6, 0]],
        "run1to5_N_d100": [int(v) for v in N[100, :5]],
        "mean_N_d50": round_half_up(N[50].mean(), 3),
        "mean_N_all": round_half_up(N[1:].mean(), 3),
        "mean_P_all": round_half_up(P[1:].mean(), 3),
        "gone_N_pct": round_half_up(100 * (gN >= 0).mean(), 1),
        "gone_P_pct": round_half_up(100 * (gP >= 0).mean(), 1),
        "gone_both_pct": round_half_up(100 * ((gN >= 0) & (gP >= 0)).mean(), 1),
        "gone_P_mean_day": round_half_up(gP[gP >= 0].mean(), 3),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
