"""共通：フォント・保存先・写しの系統の共通の場（場の種2997）"""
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
PURPLE, RED, BROWN = "#7b5ea7", "#b5475a", "#8a6d3b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種2997） ----------------
# 架空の文書1,000語を、20本の写しに順に写していく。語は記号だけで、中身は置かない。
# 読みは 0＝もとの語、1〜4＝別の語。1回写すごとに、どの語も同じ割合で、手本の語とちがう4通りのどれかに変わる。
FIELD_SEED = 2997
RUNS = 1000                    # くり返し（写しの木・間違い・残り方を毎回引き直す）
WORDS, COPIES = 1000, 20       # 語の数・写しの本数
FIRST = 3                      # もとの文から直に写した写しの本数（写し1〜3）
P_ERR = 0.01                   # 1回写すごとに1語を間違える割合
ALT = 4                        # 間違えたときに変わりうる別の語の数
KEEP = 8                       # 残る写しの本数（20本からでたらめに選ぶ）
MIN_SAME = 2                   # 組と認めるのに要る、同じ間違いの語の数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_parent": [0, 0, 0, 1, 2, 5, 2, 4, 2, 3, 5, 4, 1, 1, 12, 9, 13, 12, 5, 15],
    "run1_kept": [5, 2, 12, 9, 11, 1, 3, 13],
    "run1_wrong": [8, 11, 16, 22, 19, 30, 24, 28, 18, 26, 29, 28, 17, 18, 37, 32, 32, 34, 32, 52],
    "run1_steps": [1, 1, 1, 2, 2, 3, 2, 3, 2, 2, 3, 3, 2, 2, 4, 3, 3, 4, 3, 5],
    "run1_vote_wrong": 7,
    "first5_vote_wrong": [7, 4, 13, 14, 1],
    "first3_tie": [0.1475, 0.9966, 0.4325],
    "steps_mean": 2.7642,
    "wrong_mean": 27.181,
    "kept_wrong_mean": 27.1539,
    "best_wrong_mean": 10.544,
    "vote_wrong_mean": 10.927,
    "true_groups_mean": 3.9,
    "tree_right_pct": 95.9,
    "tree_right_200_pct": 18.6,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """1回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=2000):
    """1回ごとの値の列 cols の平均から fn で出す値と、1回を束にした引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def pick_parent(seed=FIELD_SEED, runs=RUNS, copies=COPIES, first=FIRST, recent=None, root_share=0.0):
    """どの写しから写したか［回×写し］。-1＝もとの文。写し first+1 本目から後は、それまでの写しから同じ割合で1本選ぶ。
    recent=k なら直前の k 本だけから選ぶ。root_share はもとの文へ戻って写す割合（確かめ用）"""
    u = np.random.default_rng([seed, 0]).random((runs, copies)); par = np.full((runs, copies), -1, dtype=np.int64)
    for c in range(first, copies):
        k = c if recent is None else min(c, recent)
        w = (u[:, c] - root_share) / (1 - root_share)
        par[:, c] = np.where(w < 0, -1, c - k + np.minimum((np.maximum(w, 0) * k).astype(np.int64), k - 1))
    return par


def write_copies(par, seed=FIELD_SEED, p=P_ERR, words=WORDS, alt=ALT, fix=0.0, mix=None):
    """写しの本文［回×写し×語］。p は1つの値か、語ごとの割合。同じ種なら p を変えても同じ乱数を使う。
    fix＝手本の間違いに気づいて元の語へ直す割合（乱数 [種, 5]）。
    mix＝(写しの番号［回］, 2本目の手本の番号［回］, 2本目から取る語［回×語、真偽］)"""
    runs, copies = par.shape; g = np.random.default_rng([seed, 1]); h = np.random.default_rng([seed, 5]); r = np.arange(runs)
    X = np.zeros((runs, copies, words), dtype=np.int8)
    for c in range(copies):
        u = g.random((runs, words)); step = g.integers(1, alt + 1, (runs, words), dtype=np.int8)
        base = np.where((par[:, c] >= 0)[:, None], X[r, np.maximum(par[:, c], 0)], 0)
        if mix is not None:
            base = np.where((mix[0] == c)[:, None] & mix[2], X[r, mix[1]], base)
        if fix > 0:
            base = np.where(h.random((runs, words)) < fix, 0, base)
        X[:, c] = np.where(u < p, (base + step) % (alt + 1), base)
    return X


def make_field(seed=FIELD_SEED, runs=RUNS, p=P_ERR, words=WORDS, copies=COPIES, first=FIRST, alt=ALT, fix=0.0, recent=None, root_share=0.0):
    """場を作る。par 手本、text 本文、order 残る順（先頭の m 本が残る）、tie 同数の票の決め手"""
    par = pick_parent(seed, runs, copies, first, recent, root_share)
    order = np.random.default_rng([seed, 2]).random((runs, copies)).argsort(1)
    return {"par": par, "text": write_copies(par, seed, p, words, alt, fix), "order": order,
            "tie": np.random.default_rng([seed, 3]).random((runs, words)), "alt": alt}


def kept(F, m=KEEP):
    """残った m 本の本文［回×m×語］"""
    return np.take_along_axis(F["text"], F["order"][:, :m, None], axis=1)


# ---- 多数決 ----
def vote(X, tie, alt=ALT, valid=None):
    """語ごとの多数決［回×語］。いちばん票の多い読みを採る。同数なら、同数の読みの中から tie（0〜1）で同じ割合に1つ選ぶ。
    valid［回×本］が False の写しは票に入れない"""
    n = np.stack([((X == r) if valid is None else (X == r) & valid[:, :, None]).sum(1, dtype=np.int16) for r in range(alt + 1)], axis=2)
    top = n == n.max(2, keepdims=True); k = np.minimum((tie * top.sum(2)).astype(np.int64), top.sum(2) - 1)
    return ((top.cumsum(2) == (k + 1)[:, :, None]) & top).argmax(2).astype(np.int8)


def wrong(T):
    """もとの文とちがう語の数（最後の軸で数える）"""
    return (T != 0).sum(-1)


# ---- 写しの木 ----
def depth(par):
    """もとの文から何回写したか［回×写し］"""
    d = np.ones(par.shape, dtype=np.int64); r = np.arange(len(par))
    for c in range(par.shape[1]):
        d[:, c] = np.where(par[:, c] >= 0, d[r, np.maximum(par[:, c], 0)] + 1, 1)
    return d


def first_branch(par):
    """もとの文から直に写したどの写しの枝にいるか［回×写し］"""
    b = np.tile(np.arange(par.shape[1]), (len(par), 1)); r = np.arange(len(par))
    for c in range(par.shape[1]):
        b[:, c] = np.where(par[:, c] >= 0, b[r, np.maximum(par[:, c], 0)], c)
    return b


def popcount(a):
    a = np.asarray(a, dtype=np.int64); n = np.zeros(a.shape, dtype=np.int64)
    while a.any():
        n += a & 1; a = a >> 1
    return n


def common_steps(par, who):
    """残った写し who［回×m］の2本ずつが、分かれる前に一緒に通った写しの数［回×m×m］"""
    r = np.arange(len(par)); a = np.zeros(par.shape, dtype=np.int64)
    for c in range(par.shape[1]):
        a[:, c] = np.where(par[:, c] >= 0, a[r, np.maximum(par[:, c], 0)], 0) | (1 << c)
    a = np.take_along_axis(a, who, axis=1)
    return popcount(a[:, :, None] & a[:, None, :])


def true_groups(par, who):
    """本当の枝分かれ：ある写しと、そこから出た写しのうち、残ったものの組（2本以上、全部より少ない）。回ごとの集合。
    組は、who の並びの i 番目を 2の i 乗とした和で表す"""
    runs, copies = par.shape; m = who.shape[1]; r = np.arange(runs); a = np.zeros((runs, copies), dtype=np.int64)
    np.put_along_axis(a, who, np.tile(1 << np.arange(m), (runs, 1)), axis=1)
    for c in range(copies - 1, -1, -1):
        has = par[:, c] >= 0; a[r[has], par[has, c]] |= a[has, c]
    n = popcount(a)
    return [set(a[i][(n[i] >= 2) & (n[i] < m)].tolist()) for i in range(runs)]


def guess_groups(X, alt=ALT, need=MIN_SAME, ref=None):
    """見込んだ枝分かれ：同じ間違いを持つ写しの組を、その語の数の多い順に採る（need 語以上。先に採った組と食いちがう組は採らない）。
    間違いは、もとの文（ref があればその文）とちがう語。全部の写しにある間違いと、1本だけの間違いは使わない"""
    runs, m, _ = X.shape; Y = X if ref is None else (X - ref[:, None, :]) % (alt + 1)
    keys = []
    for k in range(1, alt + 1):
        a = np.zeros((runs, X.shape[2]), dtype=np.int64)
        for i in range(m):
            a |= (Y[:, i] == k).astype(np.int64) << i
        q, w = np.nonzero(a); keys.append((q.astype(np.int64) << m) | a[q, w])
    key, cnt = np.unique(np.concatenate(keys), return_counts=True); g = key & ((1 << m) - 1); n = popcount(g)
    ok = (n >= 2) & (n < m) & (cnt >= need); key, cnt, g = key[ok], cnt[ok], g[ok]
    out = [[] for _ in range(runs)]
    for i in np.lexsort((g, -cnt, key >> m)):
        got = out[int(key[i] >> m)]; s = int(g[i])
        if all((s & t) in (0, s, t) for t in got):
            got.append(s)
    return [set(x) for x in out]


def all_right(truth, guess):
    """枝分かれが全部合ったか（回ごとに 1・0）"""
    return np.array([float(a == b) for a, b in zip(truth, guess)])


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); g = {}; X = kept(F); who = F["order"][:, :KEEP]; W = wrong(F["text"]); d = depth(F["par"]); V = wrong(vote(X, F["tie"]))
    g["run1_parent"] = [int(x) + 1 for x in F["par"][0]]          # 0＝もとの文、1〜20＝写しの番号
    g["run1_kept"] = [int(x) + 1 for x in who[0]]
    g["run1_wrong"] = [int(x) for x in W[0]]
    g["run1_steps"] = [int(x) for x in d[0]]
    g["run1_vote_wrong"] = int(V[0])
    g["first5_vote_wrong"] = [int(x) for x in V[:5]]
    g["first3_tie"] = [float(x) for x in F["tie"][0, :3]]
    g["steps_mean"] = float(d.mean()); g["wrong_mean"] = float(W.mean())
    kw = wrong(X)
    g["kept_wrong_mean"] = float(kw.mean()); g["best_wrong_mean"] = float(kw.min(1).mean()); g["vote_wrong_mean"] = float(V.mean())
    T = true_groups(F["par"], who); g["true_groups_mean"] = float(np.mean([len(t) for t in T]))
    g["tree_right_pct"] = float(100 * all_right(T, guess_groups(X)).mean())
    g["tree_right_200_pct"] = float(100 * all_right(T, guess_groups(X[:, :, :200])).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
