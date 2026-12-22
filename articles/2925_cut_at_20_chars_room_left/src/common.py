"""共通：フォント・保存先・企画178の共通の場（場の種2925）"""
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


# ---------------- 企画178 共通の場（場の種2925） ----------------
# 架空の見出し。1字ずつ「全角・半角・記号」のどれかと、語の切れ目だけを置く（言葉の中身は作らない）。
# 幅は半角1字を1とする整数で計算する（全角1字＝2、表示の幅20＝40）。人に見せる値は2で割って全角1字＝幅1にもどす。
FIELD_SEED = 2925
SETS = 100                     # 10,000本の組を、乱数だけ変えてくり返す数
PER_SET = 10000                # 1組の見出しの数
MAXLEN = 60                    # 見出しの長さは10〜60字
LEN_MEDIAN, LEN_SD = 20.2, 0.35     # 長さ＝中央値×exp(ばらつき×標準正規) を四捨五入し、10〜60字に収める
KIND_P = (0.30, 0.50, 0.20)          # 見出しの種類：全角だけ・まざる・半角が多い
HALF_WORD_P = (0.0, 0.35, 0.75)      # 種類ごとの、1つの語が半角の語になる割合
FULL_LEN = ((1, 3, .40), (4, 6, .36), (7, 10, .18), (11, 15, .06))   # 全角の語の字数（から・まで・割合。中は同じ割合）
HALF_LEN = ((1, 3, .35), (4, 7, .45), (8, 12, .20))                  # 半角の語の字数
SYM_P = 0.20                   # 語のすぐ後ろに記号が1字付く割合
WIDTHS = (12, 20, 32)          # 表示の幅（画面の大きさ3通り。小・中・大）
MARK = 1                       # 末尾の「…」の幅
FULL, HALF, SYM = 1, 2, 3      # 字の種類（0は見出しの終わりより後ろ）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first3": ["半半半|半半|全全全全全全|全全全全全全全全全全|", "全全全|半半半半半半半半半|全記|半半半半半|全|", "全全全全全|全全全全全全|半半半|半|"],
    "first5_len": [21, 20, 15, 19, 30],
    "first5_width": [18.5, 13.0, 13.0, 17.0, 23.0],
    "len_mean": 21.4924,
    "width_mean": 18.0315,
    "width_median": 17.0,
    "has_half_pct": 61.3174,
    "has_sym_pct": 54.1686,
    "words_mean": 4.7323,
    "sum_chars": 21492428,
    "sum_width": 18031521.0,
    "cut_set1_12": 7718,
    "cut_all_12": 770075,
    "midword_all_12": 621350,
    "keep_mean_12": 12.7695,
    "cut_set1_20": 3248,
    "cut_all_20": 318481,
    "midword_all_20": 256653,
    "keep_mean_20": 20.8459,
    "cut_set1_32": 460,
    "cut_all_32": 45671,
    "midword_all_32": 36998,
    "keep_mean_32": 32.8931,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """組ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√組の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def by_set(x, where=None, per_set=PER_SET):
    """見出しごとの値 x を10,000本の組ごとに平均する。where を渡すと、その見出しだけの平均（割合の分母）"""
    x = np.asarray(x, float).reshape(-1, per_set)
    if where is None:
        return x.mean(1)
    w = np.asarray(where, bool).reshape(-1, per_set)
    return (x * w).sum(1) / w.sum(1)


# ---- 見出しを作る ----
def length_table(parts):
    """語の字数の割合を、累積の表に直す（表の i 番目＝字数 i＋1 以下の割合）"""
    p = np.zeros(max(b for _, b, _ in parts))
    for a, b, s in parts:
        p[a - 1:b] += s / (b - a + 1)
    c = np.cumsum(p); c[-1] = 1.0
    return c


def make_field(seed=FIELD_SEED, sets=SETS, median=LEN_MEDIAN, sd=LEN_SD, kind_p=KIND_P, half_word_p=HALF_WORD_P,
               sym_p=SYM_P, full_len=FULL_LEN, half_len=HALF_LEN):
    """場を作る。返り値（N＝組の数×10,000）：
    ch 字の種類［N×60］、end その字の後ろが語の切れ目か［N×60］、n 字数［N］、kind 見出しの種類［N］"""
    N = sets * PER_SET
    z = np.random.default_rng([seed, 0]).standard_normal(N)
    n = np.clip(np.floor(median * np.exp(sd * z) + 0.5), 10, MAXLEN).astype(np.uint8)
    kind = np.searchsorted(np.cumsum(kind_p)[:-1], np.random.default_rng([seed, 1]).random(N), side="right").astype(np.uint8)
    hw = np.asarray(half_word_p)[kind]
    tf, th = length_table(full_len), length_table(half_len)
    rng = np.random.default_rng([seed, 2])
    ch = np.zeros((MAXLEN, N), np.uint8); end = np.zeros((MAXLEN, N), bool)
    left = np.zeros(N, np.int16)            # いまの語の残りの字数
    now = np.zeros(N, np.uint8)             # いまの語の種類
    sym = np.zeros(N, bool)                 # 次の1字が記号か
    for j in range(MAXLEN):                 # 1字目から順に。1字ごとに一様乱数を3本（語の種類・語の字数・記号）
        u1, u2, u3 = rng.random(N), rng.random(N), rng.random(N)
        new = (left == 0) & ~sym
        half = u1 < hw
        size = np.where(half, np.searchsorted(th, u2, side="right"), np.searchsorted(tf, u2, side="right")) + 1
        now = np.where(new, np.where(half, HALF, FULL), now).astype(np.uint8)
        left = np.where(new, size, left).astype(np.int16)
        ch[j] = np.where(sym, SYM, now)
        left -= ~sym
        nxt = ~sym & (left == 0) & (u3 < sym_p)        # 語が終わり、すぐ後ろに記号が付く
        end[j] = (left == 0) & ~nxt
        sym = nxt
    pos = np.arange(MAXLEN)[:, None]
    ch[pos >= n] = 0; end[pos >= n] = False
    end[n.astype(int) - 1, np.arange(N)] = True        # 決めた字数で終わる（最後の語はそこまで）
    return {"ch": np.ascontiguousarray(ch.T), "end": np.ascontiguousarray(end.T), "n": n, "kind": kind}


# ---- 幅と切り方（幅は半角1字＝1の整数） ----
def cum_width(f, sym_half=False):
    """前からの幅の合計［N×60］（見出しの終わりより後ろは255）と、見出し全体の幅［N］。sym_half＝記号を半角の幅で数える"""
    t = np.array([0, 2, 1, 1 if sym_half else 2], np.uint8)
    c = np.cumsum(t[f["ch"]], axis=1, dtype=np.uint8)
    total = c[:, -1].copy()
    c[f["ch"] == 0] = 255
    return c, total


def keep_width(c, limit):
    """幅 limit（半角1字＝1）までに入る字数。見出しが全部入るときは全部の字数"""
    return (c <= limit).sum(1, dtype=np.uint8)


def last_break(f):
    """その字までで最後の語の切れ目が前から何字目の後ろか［N×60］（なければ0）"""
    p = np.where(f["end"], np.arange(1, MAXLEN + 1, dtype=np.uint8), np.uint8(0))
    return np.maximum.accumulate(p, axis=1)


def at(a, k):
    """［N×60］の表から、前から k 字目の値をとる（k＝0 は0）"""
    k = np.asarray(k).astype(np.int64)
    return np.where(k > 0, a[np.arange(len(a)), np.maximum(k, 1) - 1], 0)


def field_check(f=None):
    f = make_field() if f is None else f
    c, w = cum_width(f); lb = last_break(f); n = f["n"]
    got = {"first3": ["".join("/全半記"[v] + ("|" if e else "") for v, e in zip(f["ch"][i, :n[i]], f["end"][i])) for i in range(3)],
           "first5_len": n[:5].tolist(), "first5_width": (w[:5] / 2).tolist(),
           "len_mean": n.mean(), "width_mean": w.mean() / 2, "width_median": float(q_inv(w, .5)) / 2,
           "has_half_pct": 100 * (f["ch"] == HALF).any(1).mean(), "has_sym_pct": 100 * (f["ch"] == SYM).any(1).mean(),
           "words_mean": f["end"].sum() / len(n), "sum_chars": int(n.sum()), "sum_width": float(w.sum() / 2)}
    for W in WIDTHS:
        cut = w > 2 * W; k = keep_width(c, 2 * (W - MARK)); b = at(lb, k)
        got[f"cut_set1_{W}"] = int(cut[:PER_SET].sum()); got[f"cut_all_{W}"] = int(cut.sum())
        got[f"midword_all_{W}"] = int((cut & (b < k)).sum())
        got[f"keep_mean_{W}"] = float(k[cut].mean())
    return got


def rounded(d, nd=4):
    r = lambda v: [r(x) for x in v] if isinstance(v, list) else round_half_up(v, nd) if isinstance(v, (float, np.floating)) else v
    return {k: r(v) for k, v in d.items()}


if __name__ == "__main__":
    import json
    g = field_check()
    print(json.dumps(g, ensure_ascii=False, indent=1, default=float))
    print(rounded(g)); print("all_equal", rounded(g) == FIELD_EXPECTED)
