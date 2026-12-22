"""共通：フォント・保存先・企画155の共通の場（場の種2649）"""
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

# ---------------- 企画155 共通の場（場の種2649） ----------------
# 架空の「投稿のできる場」。投稿 100,000件を30日の間に出し、各投稿は出してから30日の間に V 回見られる。
# 投稿ごとに「本当に決まりに外れるか」を作成者が持つ。見た人は一定の割合で通報する（外れる投稿と外れない投稿で割合が違う）。
# 通報が線に届いた投稿を隠す。誤って隠す＝外れない投稿を隠す、見逃す＝外れる投稿を30日たっても隠さない。
FIELD_SEED = 2649
N_POSTS = 100_000              # 投稿 100,000件
DAYS = 30                      # 投稿を出す期間・1件を追う期間（30日）
LOGV_MU, LOGV_SD = 3.0, 0.8    # 見られる数 V：log10 V が平均3.0・ばらつき0.8 の左右対称の山の形（中央値1,000回）
V_MIN, V_MAX = 10, 1_000_000   # 四捨五入した V を 10〜1,000,000 に収める
FRAC_BAD = 0.01                # 決まりに外れる投稿の割合 1%
P_BAD, P_GOOD = 0.005, 0.0001  # 1回見られたときに通報される割合：外れる 0.5%、外れない 0.01%
TAU = 1.0                      # 見られ方：出してからの見られる速さは平均1日で減る形（指数の形、30日で打ち切り）
THRESHOLDS = (3, 10, 30)       # 隠す線（通報の件数）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_155.md の「共通の場の確かめの値」）
    "V_first5": [1702, 13386, 6359, 392, 1336], "s_first3": [25.9028, 11.6391, 22.898], "bad_count": 1008, "first_bad_index": 120,
    "V_mean": 5248.4316, "V_median": 989.0, "V_sum": 524843160, "V_over_100k": 599,
    "V_under_100": 10537, "reports_total": 77772, "reports_bad": 25548, "reports_good": 52224,
    "K_first5": [0, 0, 0, 0, 1], "n3_false_hide": 4888, "n3_miss": 361, "n3_prec_pct": 11.6893,
    "n3_bad_views_sum": 446773, "n10_false_hide": 700, "n10_miss": 628, "n10_prec_pct": 35.1852,
    "n10_bad_views_sum": 1092137, "n30_false_hide": 97, "n30_miss": 824, "n30_prec_pct": 65.4804,
    "n30_bad_views_sum": 2091130,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def frac_viewed(t, tau=TAU, days=DAYS):
    """出してから t 日までに見られた割合（0〜1）。見られる速さは exp(−t/tau) の形で30日で打ち切り"""
    t = np.clip(np.asarray(t, float), 0, days)
    return (1 - np.exp(-t / tau)) / (1 - np.exp(-days / tau))


def view_time(j, V, tau=TAU, days=DAYS):
    """j 回目（1始まり）に見られた時刻（出してからの日）。j 回目は見られた割合 (j−0.5)/V の時刻とする"""
    q = (np.asarray(j, float) - 0.5) / np.asarray(V, float)
    return -tau * np.log(1 - q * (1 - np.exp(-days / tau)))


def make_reports(V, p, rng):
    """通報を作る。投稿 i の通報の件数 K_i ~ 二項（V_i 回、割合 p_i）、
    各通報が何回目の見られで来たか j＝floor(U×V_i)+1（U は一様0〜1、同じ j が重なっても別の通報として数える）。
    乱数の引く順番：① K（N 個）② U（K の合計個、投稿の番号順）。
    返り値 dict：post（投稿の番号）、j（何回目の見られ）、k（その投稿の何件目の通報、1始まり）、t（出してからの日）。
    post・j の順に並べてある"""
    V = np.asarray(V, np.int64)
    K = rng.binomial(V, np.broadcast_to(np.asarray(p, float), V.shape))
    post = np.repeat(np.arange(len(V)), K)
    U = rng.random(K.sum())
    j = np.floor(U * V[post]).astype(np.int64) + 1
    o = np.lexsort((j, post))
    post, j = post[o], j[o]
    start = np.concatenate([[0], np.cumsum(K)[:-1]])
    k = np.arange(len(post)) - np.repeat(start, K) + 1
    return {"post": post, "j": j, "k": k, "t": view_time(j, V[post]), "K": K}


def make_field(seed=FIELD_SEED, N=N_POSTS, frac_bad=FRAC_BAD, p_bad=P_BAD, p_good=P_GOOD,
               mu=LOGV_MU, sd=LOGV_SD):
    """共通の場を作る。乱数を引く順番（np.random.default_rng(seed)、この順）：
    ① 見られる数：log10 V ~ 平均 mu・ばらつき sd の左右対称の山の形（N 個）→ V＝floor(10^x＋0.5) を10〜1,000,000 に収める
    ② 外れるかどうか：一様0〜1（N 個）が frac_bad 未満なら外れる
    ③ 出した時刻：一様0〜30日（N 個）
    ④ 場面9 用の通報の割合のばらつき：一様0〜1（N 個。共通の場では使わない）
    ⑤ 通報：make_reports（外れる投稿 p_bad、外れない投稿 p_good）
    返り値 dict：V、bad、s（出した日）、u9、p（投稿ごとの通報の割合）、R（通報）"""
    rng = np.random.default_rng(seed)
    x = rng.normal(mu, sd, N)
    V = np.clip(np.floor(10 ** x + 0.5), V_MIN, V_MAX).astype(np.int64)
    bad = rng.random(N) < frac_bad
    s = rng.uniform(0, DAYS, N)
    u9 = rng.random(N)
    p = np.where(bad, p_bad, p_good)
    R = make_reports(V, p, rng)
    return {"V": V, "bad": bad, "s": s, "u9": u9, "p": p, "R": R}


def first_hit(R, hit, N):
    """通報ごとの条件 hit（bool）が初めて真になった通報を投稿ごとに選ぶ。
    返り値：hidden（bool、N）、j（隠したときの見られた数、隠さないなら −1）、t（隠した時刻・出してからの日、隠さないなら nan）"""
    idx = np.flatnonzero(hit)
    pst, first = np.unique(R["post"][idx], return_index=True)
    sel = idx[first]
    hidden = np.zeros(N, bool); hidden[pst] = True
    j = np.full(N, -1, np.int64); j[pst] = R["j"][sel]
    t = np.full(N, np.nan); t[pst] = R["t"][sel]
    return hidden, j, t


def hide_count(F, n, R=None):
    """通報が n 件に届いたらすぐ隠す（出してから30日の間）"""
    R = F["R"] if R is None else R
    return first_hit(R, R["k"] >= n, len(F["V"]))


def hide_rate(F, per10k, R=None, min_k=1):
    """見られた数1万回あたりの通報の数が per10k 以上になったらすぐ隠す（通報が来るたびに k/j×10,000 で確かめる。
    通報が min_k 件以上のときだけ）"""
    R = F["R"] if R is None else R
    return first_hit(R, (R["k"] * 10_000 >= per10k * R["j"]) & (R["k"] >= min_k), len(F["V"]))


def hide_tiered(F, n_low=3, v_edge=1_000, frac_high=0.003, R=None):
    """段の線：見られた数 j が v_edge 回までは n_low 件、それより上は j×frac_high 件（以上）で隠す。
    既定は場面11 の置き方（1,000回までは3件、それより上は見られた数の0.3%）"""
    R = F["R"] if R is None else R
    need = np.where(R["j"] <= v_edge, n_low, R["j"] * frac_high)
    return first_hit(R, R["k"] >= need - 1e-9, len(F["V"]))


def tally(F, hidden):
    """誤って隠した数（外れない投稿を隠した）・見逃した数（外れる投稿を隠さない）・隠した中の外れる割合（%）"""
    bad = F["bad"]
    fh = int((hidden & ~bad).sum()); ms = int((~hidden & bad).sum()); hb = int((hidden & bad).sum())
    prec = hb / max(hb + fh, 1) * 100
    return {"hidden": int(hidden.sum()), "hidden_bad": hb, "false_hide": fh, "miss": ms, "prec_pct": prec}


def views_until_hidden(F, j):
    """隠されるまでに見られた回数（隠さない投稿は30日の V 全部）"""
    return np.where(j >= 0, j, F["V"])


def field_check(field=None):
    """共通の場の確かめの値"""
    F = make_field() if field is None else field
    V, bad, R = F["V"], F["bad"], F["R"]
    got = {
        "V_first5": [int(x) for x in V[:5]],
        "s_first3": [round_half_up(x, 4) for x in F["s"][:3]],
        "bad_count": int(bad.sum()),
        "first_bad_index": int(np.flatnonzero(bad)[0]),
        "V_mean": round_half_up(V.mean(), 4),
        "V_median": float(np.median(V)),
        "V_sum": int(V.sum()),
        "V_over_100k": int((V > 100_000).sum()),
        "V_under_100": int((V < 100).sum()),
        "reports_total": int(len(R["post"])),
        "reports_bad": int(R["K"][bad].sum()),
        "reports_good": int(R["K"][~bad].sum()),
        "K_first5": [int(x) for x in R["K"][:5]],
    }
    for n in THRESHOLDS:
        h, j, t = hide_count(F, n)
        T = tally(F, h)
        got[f"n{n}_false_hide"] = T["false_hide"]
        got[f"n{n}_miss"] = T["miss"]
        got[f"n{n}_prec_pct"] = round_half_up(T["prec_pct"], 4)
        got[f"n{n}_bad_views_sum"] = int(views_until_hidden(F, j)[bad].sum())
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
