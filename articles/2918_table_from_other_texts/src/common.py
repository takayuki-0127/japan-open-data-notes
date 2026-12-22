"""共通：フォント・保存先・企画177の共通の場（場の種2913）"""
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


# ---------------- 企画177 共通の場（場の種2913） ----------------
# 架空の文を1文字ずつ作り、文字ごとに決まった別の印へ置き換えた問題を、文字の出る割合の表だけを手がかりに戻す。
# 文は濁点の付く文字も別にした71種類で作り、主な数え方では元の文字にまとめて46種類にする。
FIELD_SEED = 2913
KANA71 = "いんうしかのとたてなくにはきがるこりまさつでれすおよらあもちけせえだをそわみやじどろひゆふばほめごぶびねげぐむべずざぎぼへぞぜぬぱづぷぽぺぴぢ"
# 出る割合（%、合計100）。KANA71 と同じ順。作成者が置いた値で、実際の文章で数えた値ではない
RATE71 = np.array([6.7, 6.2, 5.8, 5.4, 5.0, 4.7, 4.4, 4.1, 3.8, 3.6, 3.4, 3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3,
                   1.2, 1.1, 1.0, .95, .9, .86, .81, .76, .7, .66, .62, .58, .54, .5, .47, .44, .41, .38, .36, .34, .32, .3, .28, .26, .24]
                  + [i / 100 for i in range(22, 1, -1)]) / 100
_MARKED = "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ"
_PLAIN = "かきくけこさしすせそたちつてとはひふへほはひふへほ"
_BASE = [dict(zip(_MARKED, _PLAIN)).get(c, c) for c in KANA71]
_SUM = {c: sum(r for r, b in zip(RATE71, _BASE) if b == c) for c in dict.fromkeys(_BASE)}
KANA46 = "".join(sorted(_SUM, key=lambda c: -_SUM[c]))           # まとめたあとの46種類（割合の大きい順）
RATE46 = np.array([_SUM[c] for c in KANA46])
FOLD = np.array([KANA46.index(b) for b in _BASE], np.uint8)      # 71種類の番号 → 46種類の番号
PAIR_SD = 1.3                  # 2文字の続きやすさのかたよりの大きさ
HABIT_SD = 0.2                 # 文ごとのくせ（その文で文字の出やすさが動く大きさ）
TABLE_TEXTS, TABLE_LEN = 1000, 1000   # 表を作る文章の集まり：1,000文字の文を1,000本
LENGTHS = (50, 100, 300, 1000, 2000)
KICKS, KICK_SWAPS = 30, 8      # 2文字の組も使う解き方：揺さぶる回数と、1回に入れかえる組の数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの（共通の場の確かめの値）
    "col_first10": "いたかのんんいんとん", "table_top5": "かいんしう", "table_top3_pct": [7.6066, 6.6836, 6.2796], "pair_info_bits": 1.05,
    "text_first10": "をまいんわりてこきく",
    "rank_token_pct_50": 8.272, "kinds_50": 23.861, "rank_token_pct_100": 9.733, "kinds_100": 31.297,
    "rank_token_pct_300": 12.809, "kinds_300": 40.548, "rank_token_pct_1000": 16.3168, "kinds_1000": 45.066,
    "rank_token_pct_2000": 18.1504, "kinds_2000": 45.779,
    "pair_token_pct_100problems_1000": 73.342, "pair_full_100problems_1000": 22,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """問題ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√問題の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def share_band(ok):
    """割合と幅（端の割合にも合う形の95%の幅、件の数だけから出す）"""
    ok = np.asarray(ok, bool); n, p, z = len(ok), ok.mean(), 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(p), float(c - h), float(c + h)


def ratio_band(a, b):
    """合計の比 a÷b と、問題を束にした引き直し1,000回の幅（2.5〜97.5%、引き直しの種1）"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1); r = np.empty(1000)
    for k in range(1000):
        i = g.integers(0, len(a), len(a)); r[k] = a[i].sum() / b[i].sum()
    return float(a.sum() / b.sum()), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 文を作る ----
def pair_rates(rate=RATE71, sd=PAIR_SD, z=None, seed=FIELD_SEED):
    """2文字の続き方の割合［前の文字×次の文字］。1文字ずつの割合は rate のまま、組ごとに exp(sd×z) 倍の続きやすさを付ける"""
    n = len(rate)
    if z is None:
        z = np.random.default_rng([seed, 0]).standard_normal((n, n))
    Q = np.outer(rate, rate) * np.exp(sd * z)
    for _ in range(300):                      # 行と列の合計を交互に rate へそろえる
        Q *= (rate / Q.sum(1))[:, None]; Q *= rate / Q.sum(0)
    return Q


def other_pair_rates(draw=0, shift=0.3, mix=0.8, seed=FIELD_SEED):
    """別の文章の集まり：1文字ずつの割合を exp(shift×h) 倍（合計1にそろえる）、続きやすさを mix×z＋√(1−mix²)×別の z に。draw＝何番目の別の集まりか"""
    g = np.random.default_rng([seed, 2, draw]); n = len(RATE71)
    r = RATE71 * np.exp(shift * g.standard_normal(n)); r = r / r.sum()
    z = np.random.default_rng([seed, 0]).standard_normal((n, n))
    return pair_rates(r, z=mix * z + np.sqrt(1 - mix * mix) * g.standard_normal((n, n)))


def make_habit(n, seed, sd=HABIT_SD):
    """文ごとのくせ［文×71］：その文で各文字の出やすさに掛ける倍率"""
    return np.exp(sd * np.random.default_rng([seed, 9]).standard_normal((n, len(RATE71)))).astype(np.float32)


def make_texts(Q, n, length, seed, sd=HABIT_SD, habit=None):
    """架空の文［文×文字の位置］（71種類の番号）。1文字目は1文字ずつの割合、2文字目からは前の文字のあとの続き方で引く。どちらにもくせを掛ける"""
    w = make_habit(n, seed, sd) if habit is None else habit
    rng = np.random.default_rng([seed, 10]); k = len(Q)
    T = (Q / Q.sum(1, keepdims=True)).astype(np.float32)
    X = np.empty((n, length), np.uint8); c = np.cumsum(Q.sum(1).astype(np.float32) * w, 1)
    for t in range(length):
        u = rng.random(n, dtype=np.float32)
        X[:, t] = np.minimum((c < (u * c[:, -1])[:, None]).sum(1), k - 1)
        c = np.cumsum(T[X[:, t]] * w, 1)
    return X


# ---- 表と問題 ----
def count1(X, k):
    """文ごと・文字ごとの出た回数［文×k］"""
    n = len(X); return np.bincount((X + np.arange(n)[:, None] * k).ravel(), minlength=n * k).reshape(n, k)


def count2(X, k):
    """文ごとの、続いた2文字の組の回数［文×k×k］"""
    n = len(X); a = X[:, :-1].astype(np.int64) * k + X[:, 1:] + np.arange(n)[:, None] * k * k
    return np.bincount(a.ravel(), minlength=n * k * k).reshape(n, k, k)


def make_table(X, k):
    """文章の集まり X から作る表：文字の出る割合［k］と、2文字の組の点数［k×k］（組の回数＋0.5 の割合の対数。1/256 の刻みに丸める）"""
    c = sum(count2(X[i:i + 100], k).sum(0) for i in range(0, len(X), 100)) + 0.5
    return np.bincount(X.ravel(), minlength=k) / X.size, np.floor(np.log(c / c.sum()) * 256 + 0.5) / 256


def make_key(n, k, seed):
    """置き換えの決まり［問題×文字］→ 印の番号。問題ごとに引き直す"""
    return np.argsort(np.random.default_rng([seed, 11]).random((n, k)), 1)


def encode(X, key):
    """文を印の列に置き換える"""
    return np.take_along_axis(key, X.astype(np.int64), 1)


# ---- 解き方（返り値はどちらも［問題×印］→ 当てはめた文字の番号） ----
def solve_rank(C, rate):
    """出る回数の順に当てはめる：C＝印ごとの回数。同じ回数の印は番号の小さい順（印の番号はでたらめなので、でたらめに並べるのと同じ）"""
    G = np.empty(C.shape, np.int64)
    np.put_along_axis(G, np.argsort(-C, 1, kind="stable"), np.argsort(-rate, kind="stable")[None].repeat(len(C), 0), 1)
    return G


def _climb(C2, L, G, limit=500):
    """2つの印の当てはめを入れかえて点数がいちばん上がる入れかえを、上がらなくなるまで続ける"""
    G = G.copy(); n, k = G.shape; act = np.arange(n)
    for _ in range(limit):
        g, C = G[act], C2[act]; M = L[g[:, :, None], g[:, None, :]]
        A = C @ M.transpose(0, 2, 1) + C.transpose(0, 2, 1) @ M
        d, cd, md = (np.einsum("nii->ni", x) for x in (A, C, M))
        D = A + A.transpose(0, 2, 1) - d[:, :, None] - d[:, None, :]
        D += (cd[:, :, None] + cd[:, None, :] - C - C.transpose(0, 2, 1)) * (md[:, :, None] + md[:, None, :] - M - M.transpose(0, 2, 1))
        D = D.reshape(len(act), -1); j = D.argmax(1); up = D[np.arange(len(act)), j] > 0
        a, b = j[up] // k, j[up] % k; act = act[up]
        if len(act) == 0:
            break
        G[act, a], G[act, b] = G[act, b], G[act, a]
    return G


def pair_score(C2, L, G):
    """当てはめ G の点数：2文字の組の回数×表の点数 の合計"""
    return np.einsum("nij,nij->n", C2.astype(np.float64), L[G[:, :, None], G[:, None, :]])


def solve_pair(C2, L, G0, seed, kicks=KICKS, block=250):
    """2文字の組も使う：G0（出る回数の順）から始めて _climb。そのあと kicks 回、でたらめに8組を入れかえてから _climb し、点数が上がったときだけ採る"""
    out = []; L4 = L.astype(np.float32); rng = np.random.default_rng([seed, 12])
    for s in range(0, len(G0), block):
        c = C2[s:s + block].astype(np.float32); G = _climb(c, L4, G0[s:s + block]); best = pair_score(c, L, G); n, k = G.shape; i = np.arange(n)
        for _ in range(kicks):
            H = G.copy()
            for a, b in rng.integers(0, k, (KICK_SWAPS, 2, n)):
                H[i, a], H[i, b] = H[i, b], H[i, a]
            H = _climb(c, L4, H); v = pair_score(c, L, H); up = v > best
            G[up] = H[up]; best[up] = v[up]
        out.append(G)
    return np.concatenate(out)


# ---- 数える ----
def grade(X, key, G, k):
    """問題ごとの成績。token＝文の中の文字の数で数えた正しい割合、kind＝出てきた文字の種類の平均、full＝全部正しい、
    n_kind＝出てきた種類の数、ok＝［問題×文字］正しく戻せたか、count＝［問題×文字］出た回数、guess＝［問題×文字］戻した文字"""
    C = count1(X, k); g = np.take_along_axis(G, key, 1); ok = g == np.arange(k); seen = C > 0
    return {"token": (C * ok).sum(1) / X.shape[1], "kind": (ok & seen).sum(1) / seen.sum(1), "full": (ok | ~seen).all(1),
            "n_kind": seen.sum(1), "ok": ok, "count": C, "guess": g}


def run_rank(X, rate, seed):
    """出る回数の順の解き方をひと通り（X は番号をまとめたあとの文）"""
    k = len(rate); key = make_key(len(X), k, seed); return grade(X, key, solve_rank(count1(encode(X, key), k), rate), k)


def run_pair(X, rate, L, seed, kicks=KICKS):
    """2文字の組も使う解き方をひと通り"""
    k = len(rate); key = make_key(len(X), k, seed); E = encode(X, key)
    return grade(X, key, solve_pair(count2(E, k), L, solve_rank(count1(E, k), rate), seed, kicks), k)


def make_field(seed=FIELD_SEED):
    """共通の場：続き方 Q、表を作る文章の集まり col、46種類の表（rate・L）、71種類の表（rate71・L71）"""
    Q = pair_rates(seed=seed); col = make_texts(Q, TABLE_TEXTS, TABLE_LEN, seed)
    r, L = make_table(FOLD[col], 46); r71, L71 = make_table(col, 71)
    return {"Q": Q, "col": col, "rate": r, "L": L, "rate71": r71, "L71": L71}


def field_check(f=None):
    """共通の場の確かめの値（丸める前）。問題は、集まりと別の種（29130）で作る1,000問・2,000文字"""
    f = make_field() if f is None else f; g = {}
    g["col_first10"] = "".join(KANA71[i] for i in f["col"][0, :10])
    g["table_top5"] = "".join(KANA46[i] for i in np.argsort(-f["rate"], kind="stable")[:5])
    g["table_top3_pct"] = [float(100 * f["rate"][i]) for i in range(3)]
    g["pair_info_bits"] = float((f["Q"] * np.log2(f["Q"] / np.outer(RATE71, RATE71))).sum())
    X = FOLD[make_texts(f["Q"], 1000, 2000, 29130)]
    g["text_first10"] = "".join(KANA46[i] for i in X[0, :10])
    for n in LENGTHS:
        r = run_rank(X[:, :n], f["rate"], 29130)
        g[f"rank_token_pct_{n}"] = float(100 * r["token"].mean()); g[f"kinds_{n}"] = float(r["n_kind"].mean())
    r = run_pair(X[:100, :1000], f["rate"], f["L"], 29130)
    g["pair_token_pct_100problems_1000"] = float(100 * r["token"].mean()); g["pair_full_100problems_1000"] = int(r["full"].sum())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
