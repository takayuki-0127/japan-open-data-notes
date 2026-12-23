"""共通：フォント・保存先・図の送りの共通の場（場の種3153）"""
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


# ---------------- 共通の場（場の種3153） ----------------
# 架空の文書20,000本。1本は600行の文章で、1ページは40行。図は1枚ごとに「説明の行」と高さ（8〜20行）を持つ。
# 図は説明の行のすぐ後ろに置こうとし、そのページの残りの行に入らなければ次のページへ送る。
FIELD_SEED = 3153
DOCS = 20000                             # 文書の本数（どの決まり・どの枚数でも同じ文書を使う）
LINES = 600                              # 1本の文章の行の数
PAGE = 40                                # 1ページの行の数
FIGS = 20                                # 主な図の枚数
FIGS_MAX = 30                            # 引いておく図の枚数（10枚・20枚の文書は、その頭の10枚・20枚）
LOW, HIGH = 8, 20                        # 図の高さ（行）。8〜20行のどれも同じ割合
CHAPTER = 150                            # 1章の行の数（図を章の終わりに置くとき）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first8_say": [132, 569, 494, 405, 471, 126, 352, 208],
    "first8_high": [15, 9, 12, 17, 13, 11, 17, 12],
    "doc1_say_sorted": [91, 126, 132, 161, 203, 208, 294, 327, 352, 362, 403, 405, 422, 447, 461, 471, 494, 509, 569, 593],
    "doc1_high_sorted": [14, 11, 15, 17, 18, 12, 13, 16, 17, 16, 16, 17, 20, 20, 11, 13, 12, 19, 9, 20],
    "first5_added_line": [283, 283, 224, 282, 263],
    "first5_added_high": [11, 17, 14, 17, 11],
    "mean_say": 300.704,
    "mean_high": 14.0028,
    "n10_go_away_pct": 37.9955,
    "n10_go_pages": 18.9927,
    "n10_go_blank_pct": 0.0254,
    "n10_stop_away_pct": 35.9375,
    "n10_stop_pages": 19.6071,
    "n10_stop_blank_pct": 3.375,
    "n20_go_doc1_fig_page": [3, 4, 5, 6, 7, 8, 10, 12, 13, 13, 15, 15, 16, 17, 18, 18, 19, 20, 22, 23],
    "n20_go_away_pct": 41.9728,
    "n20_go_pages": 22.4878,
    "n20_go_blank_pct": 0.0542,
    "n20_stop_doc1_fig_page": [3, 4, 5, 6, 8, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 23, 24],
    "n20_stop_away_pct": 37.1248,
    "n20_stop_pages": 23.7658,
    "n20_stop_blank_pct": 5.6824,
    "n30_go_away_pct": 45.6772,
    "n30_go_pages": 25.9921,
    "n30_go_blank_pct": 0.0695,
    "n30_stop_away_pct": 38.0582,
    "n30_stop_pages": 27.9447,
    "n30_stop_blank_pct": 7.3516,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """文書ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。文書を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ文書での2つの割合の差 a÷b − c÷d と幅。文書ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """文書ごとの値の列 cols の平均から fn で出す値と、文書を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, docs=DOCS, lines=LINES, low=LOW, high=HIGH):
    """説明の行（1〜lines）と図の高さ［文書×30枚］。引いた順のまま（説明の行の順には並べていない）"""
    u = np.random.default_rng([seed, 0]).random((docs, FIGS_MAX))
    v = np.random.default_rng([seed, 1]).random((docs, FIGS_MAX))
    return 1 + np.floor(u * lines).astype(np.int64), low + np.floor(v * (high - low + 1)).astype(np.int64)


def extra_figure(seed=FIELD_SEED, docs=DOCS, first=101, last=300, low=LOW, high=HIGH):
    """途中に足す1枚の、説明の行（first〜last）と高さ［文書］"""
    u = np.random.default_rng([seed, 2]).random((docs, 2))
    return first + np.floor(u[:, 0] * (last - first + 1)).astype(np.int64), low + np.floor(u[:, 1] * (high - low + 1)).astype(np.int64)


def in_order(say, high, n=FIGS):
    """頭の n 枚を、説明の行の順に並べる（同じ行なら引いた順）"""
    o = np.argsort(say[:, :n], axis=1, kind="stable")
    return np.take_along_axis(say[:, :n], o, 1), np.take_along_axis(high[:, :n], o, 1)


def chapter_end(say, chapter=CHAPTER, lines=LINES):
    """説明の行のある章の、最後の行"""
    return np.minimum(-(-say // chapter) * chapter, lines)


# ---- ページへの流し込み ----
def flow(say, high, stop=False, limit=99, call=None, lines=LINES, page=PAGE, exact=True):
    """文章と図をページへ順に流す。say・high は説明の行の順［文書×枚］。
    図は call の行（書かなければ説明の行）のすぐ後ろに、図の順のまま置く。先頭の図が残りの行に入れば置く。
    入らないとき、stop=False は文を先に流してページを埋め、次のページの頭でまた試す。stop=True は残りを空けてページを変える。
    limit は1ページの図の数の上限。exact=False なら、残りの行と高さがちょうど同じときは入れない。
    返す値：say_page（説明のページ）・fig_page（図のページ）・pages（ページの数）・blank（ページの下の空き［文書×ページ］。
    ページがない所は−1。最後のページの空きも入っている）"""
    call = say if call is None else call
    N, n = say.shape; r = np.arange(N); top = lines // page + n + 3
    S = np.full((N, n + 1), lines + 1); S[:, :n] = call; H = np.zeros((N, n + 1), np.int64); H[:, :n] = high
    t = np.zeros(N, np.int64); q = np.zeros(N, np.int64); p = np.ones(N, np.int64)        # 流した行・次の図・いまのページ
    room = np.full(N, page); used = np.zeros(N, np.int64); live = np.ones(N, bool)          # 残りの行・そのページの図の数
    say_page = np.zeros((N, n), np.int64); fig_page = np.zeros((N, n + 1), np.int64); blank = np.full((N, top + 1), -1)
    while live.any():
        wait = live & (S[r, q] <= t); h = H[r, q]
        put = wait & (h <= room if exact else h < room) & (used < limit)
        fig_page[r[put], q[put]] = p[put]; room = room - put * h; used = used + put; q = q + put
        rest = live & ~put; held = rest & wait                                              # held＝図が入らずに待っている
        goal = np.where(held, 0 if stop else lines, np.minimum(S[r, q], lines))
        d = np.where(rest, np.clip(np.minimum(room, goal - t), 0, None), 0)
        new = (say > t[:, None]) & (say <= (t + d)[:, None]); say_page = np.where(new, p[:, None], say_page)
        t = t + d; room = room - d
        end = rest & (t >= lines) & (q >= n); live = live & ~end
        turn = rest & ~end & ((held) | (room == 0))                                         # ページを変える
        close = turn | end; blank[r[close], p[close]] = room[close]
        p = p + turn; room = np.where(turn, page, room); used = np.where(turn, 0, used)
    return {"say_page": say_page, "fig_page": fig_page[:, :n], "pages": p, "blank": blank[:, 1:]}


# ---- 数える量 ----
def away(F):
    """説明と違うページにある図か［文書×枚］"""
    return F["fig_page"] != F["say_page"]


def lag(F):
    """図のページ−説明のページ［文書×枚］"""
    return F["fig_page"] - F["say_page"]


def inner(F):
    """最後のページを除いたページか［文書×ページ］"""
    return np.arange(1, F["blank"].shape[1] + 1) < F["pages"][:, None]


def blank_sum(F, page=PAGE):
    """最後のページを除いた、空きの行の合計と、行の合計（文書ごと）"""
    b = inner(F); return (F["blank"] * b).sum(1), b.sum(1) * page


def wide_blank(F, share=0.25, page=PAGE):
    """空きがページの share 倍を超えるページの数と、ページの数（文書ごと。最後のページは除く）"""
    b = inner(F); return ((F["blank"] > share * page) & b).sum(1), b.sum(1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    say, high = make_field(); x, y = extra_figure(); s, h = in_order(say, high)
    g = {"first8_say": say[0, :8].tolist(), "first8_high": high[0, :8].tolist(), "doc1_say_sorted": s[0].tolist(), "doc1_high_sorted": h[0].tolist(),
         "first5_added_line": x[:5].tolist(), "first5_added_high": y[:5].tolist(), "mean_say": float(say.mean()), "mean_high": float(high.mean())}
    for n in (10, 20, 30):
        s, h = in_order(say, high, n)
        for nm, stop in (("go", False), ("stop", True)):
            F = flow(s, h, stop); k = "n%d_%s_" % (n, nm); a, b = blank_sum(F)
            if n == FIGS:
                g[k + "doc1_fig_page"] = F["fig_page"][0].tolist()
            g[k + "away_pct"] = float(100 * away(F).mean()); g[k + "pages"] = float(F["pages"].mean()); g[k + "blank_pct"] = float(100 * a.sum() / b.sum())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
