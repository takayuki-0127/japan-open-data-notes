"""共通：フォント・保存先・似た文章探しの共通の場（場の種3477）"""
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


# ---------------- 共通の場（場の種3477） ----------------
# 記号の字を、前の字に応じて次の字が出やすい決まりで並べ、架空の文章を1,000本作る。
# 50組だけ、片方の文章の一部をもう片方へ写し、写した字の1割を別の字に置きかえる。
# 2本の文章で続いて同じになる字の長さを数え、線の長さ以上なら「見つかった組」とする。
FIELD_SEED = 3477
KINDS = 80                    # 字の種類
STEEP = 1.3                   # 次の字の出やすさ：前の字ごとに決めた順の r 番目が 1÷(r の1.3乗) に比例
TEXTS, LENGTH = 1000, 400     # 文章の本数、1本の字数
PAIRS = 50                    # 使い回しの組の数
SHORT, LONG = 30, 200         # 使い回し1か所の字数（この間のどの数も同じ割合）
CHANGE = 0.1                  # 写した字を別の字に置きかえる割合
SETS = 200                    # くり返し（1,000本の集まりをいくつ作るか）
PIECE = 8                     # 切れ端の字数（続きを探すときの始めの長さ）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "set1_text1_first10": [39, 46, 52, 0, 13, 2, 40, 64, 7, 45],
    "set1_first3_src": [287, 335, 8],
    "set1_first3_dst": [171, 772, 193],
    "set1_first3_size": [135, 160, 189],
    "set1_first3_changed": [18, 16, 19],
    "set1_letter_sum": 10870462,
    "same_next": 0.1414,
    "same_first": 0.0205,
    "set1_first5_longest": [16, 24, 33, 40, 21],
    "mean_chance_8": 1490.03,
    "mean_missed_8": 0.17,
    "mean_chance_12": 0.61,
    "mean_missed_12": 2.79,
    "mean_chance_16": 0.0,
    "mean_missed_16": 10.46,
    "mean_size": 115.2979,
    "mean_changed_pct": 10.0034,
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


def ratio_band(a, b, paired=True):
    """平均どうしの割り算 a÷b と幅。同じ集まりから出した2つの値は paired=True、別々に作った集まりなら False"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    if paired:
        s = (a - r * b).std(ddof=1) / np.sqrt(len(a))
    else:
        s = np.sqrt(a.var(ddof=1) / len(a) + r * r * b.var(ddof=1) / len(b))
    h = 1.96 * s / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 文章を作る ----
def make_habit(seed=FIELD_SEED, steep=STEEP, kinds=KINDS):
    """字の続き方の決まり。next[前の字, 順] が r 番目に続きやすい字、cum がその順までの割合の合計、
    share が長く並べたときの字ごとの割合、same が「前の字が同じ2か所で、次の字も同じになる割合」"""
    rng = np.random.default_rng([seed, 0])
    base = 1 / (np.arange(kinds) + 5.0)                       # 全体に出やすい字と、そうでない字
    order = np.argsort(-(np.log(base) + rng.gumbel(size=(kinds, kinds))), axis=1)
    w = np.arange(1, kinds + 1) ** -float(steep); w /= w.sum()
    P = np.zeros((kinds, kinds)); np.put_along_axis(P, order, np.tile(w, (kinds, 1)), axis=1)
    share = np.full(kinds, 1 / kinds)
    for _ in range(500):
        share = share @ P
    return {"next": order, "cum": np.cumsum(w), "share": share, "same": float((w * w).sum()), "kinds": kinds}


def write_texts(rng, habit, n=TEXTS, length=LENGTH):
    """文章 n 本（n×length の字の番号）。1字目は全体の割合、2字目からは前の字に応じて決める"""
    u = rng.random((length, n)); T = np.empty((length, n), dtype=np.int64); last = habit["kinds"] - 1
    T[0] = np.minimum(np.searchsorted(np.cumsum(habit["share"]), u[0], side="right"), last)
    r = np.minimum(np.searchsorted(habit["cum"], u[1:], side="right"), last)
    for t in range(1, length):
        T[t] = habit["next"][T[t - 1], r[t - 1]]
    return T.T.copy()


def reword(piece, hit, swap, kinds=KINDS):
    """hit が真の字を、別の字へ置きかえる（swap は1〜79のどれか。もとと同じ字にはならない）"""
    return np.where(hit, (piece + swap) % kinds, piece)


def one_set(rep, seed=FIELD_SEED, habit=None, n=TEXTS, length=LENGTH, pairs=PAIRS, change=CHANGE, short=SHORT, long=LONG, before=None, mark=None):
    """文章の集まりを1つ作る。before(T) を渡すと、写す前の文章に手を加える（決まり文句を入れるときなど）。
    mark(u, 割合) を渡すと、置きかえる字の選び方を変える（u は写した字ごとの0〜1の数。真の字を置きかえる）。戻り値：texts（文章）、src・dst（もとの文章と、写した先の文章）、size（写した字数）、
    at_src・at_dst（始まりの位置）、changed（置きかえた字数）。pairs=0 なら使い回しなし"""
    habit = habit or make_habit(seed)
    T = write_texts(np.random.default_rng([seed, 1, rep]), habit, n, length)
    if before is not None:
        before(T)
    rng = np.random.default_rng([seed, 2, rep])
    who = rng.permutation(n)[:2 * pairs].reshape(2, pairs)
    size = rng.integers(short, long + 1, pairs); a, b = (rng.random((2, pairs)) * (length - size + 1)).astype(int)
    u, swap = rng.random((pairs, long)), rng.integers(1, KINDS, (pairs, long)); changed = np.zeros(pairs, int)
    for i in range(pairs):
        m = size[i]; hit = u[i, :m] < change if mark is None else mark(u[i, :m], change)
        T[who[1, i], b[i]:b[i] + m] = reword(T[who[0, i], a[i]:a[i] + m], hit, swap[i, :m]); changed[i] = hit.sum()
    return {"texts": T, "src": who[0], "dst": who[1], "size": size, "at_src": a, "at_dst": b, "changed": changed}


# ---- 続いて同じになる字を探す ----
def pieces(T, k=PIECE):
    """文章ごとの、k 字の切れ端の番号（n×(字数−k＋1)）。k は18まで。違う切れ端が同じ番号になることはない"""
    if k > 18:
        raise ValueError("k は18まで")
    if k > 9:                                                  # 頭の9字と終わりの9字の番号を組み合わせる
        c = pieces(T, 9); c = np.unique(c, return_inverse=True)[1].reshape(c.shape)
        return c[:, :T.shape[1] - k + 1] * c.size + c[:, k - 9:]
    c = np.zeros((T.shape[0], T.shape[1] - k + 1), dtype=np.int64)
    for i in range(k):
        c = c * KINDS + T[:, i:T.shape[1] - k + 1 + i]
    return c


def same_places(T, k=PIECE, keep=None):
    """違う文章どうしで k 字の切れ端が同じになる所の全部。戻り値：a・b（文章の番号、a＜b）、i・j（それぞれの位置）。
    keep（切れ端と同じ形の真偽）を渡すと、True の切れ端だけで比べる"""
    c = pieces(T, k); wide = c.shape[1]; c = c.ravel(); place = np.arange(c.size)
    if keep is not None:
        place = place[keep.ravel()]; c = c[place]
    o = np.argsort(c, kind="stable"); c, place = c[o], place[o]
    head = np.r_[True, c[1:] != c[:-1]]; first = np.flatnonzero(head)[np.cumsum(head) - 1]
    before = np.arange(c.size) - first                         # 同じ切れ端の中で、自分より前にある数
    q = np.repeat(np.arange(c.size), before); start = np.repeat(np.cumsum(before) - before, before)
    p = np.repeat(first, before) + np.arange(q.size) - start
    x, y = place[p], place[q]; x, y = np.minimum(x, y), np.maximum(x, y)
    a, i, b, j = x // wide, x % wide, y // wide, y % wide; ok = a != b
    return a[ok], b[ok], i[ok], j[ok]


def runs(T, k=PIECE):
    """k 字以上続いて同じになる所を、続きごとにまとめる。戻り値：a・b・i・j（始まり）と len（続いて同じ字数）"""
    a, b, i, j = same_places(T, k); n, L = T.shape
    key = (((a * n + b) * (2 * L)) + (i - j + L)) * L + i; o = np.argsort(key); key = key[o]
    new = np.r_[True, np.diff(key) != 1] if key.size else np.zeros(0, bool)
    s = np.flatnonzero(new); return a[o][s], b[o][s], i[o][s], j[o][s], np.diff(np.r_[s, key.size]) + k - 1


def longest(T, k=PIECE):
    """組ごとの、いちばん長い続き（k 字以上ある組だけ）。戻り値：組の番号（a×本数＋b、小さい順）と字数"""
    a, b, _, _, m = runs(T, k); p = a * len(T) + b; o = np.lexsort((m, p)); p, m = p[o], m[o]
    e = np.r_[p[1:] != p[:-1], True] if p.size else np.zeros(0, bool)
    return p[e], m[e]


def pair_no(x, y, n=TEXTS):
    """2本の文章の番号から、組の番号"""
    return np.minimum(x, y) * n + np.maximum(x, y)


def split_pairs(s, k=PIECE):
    """集まり s の、使い回しでない組のいちばん長い続き（k 字以上だけ）と、使い回しの組のいちばん長い続き（k 字未満は0）"""
    p, m = longest(s["texts"], k); t = pair_no(s["src"], s["dst"], len(s["texts"]))
    at = np.searchsorted(p, t); hit = (at < p.size) & (p[np.minimum(at, max(p.size - 1, 0))] == t) if p.size else np.zeros(t.size, bool)
    made = np.zeros(t.size, int); made[hit] = m[at[hit]]
    return m[~np.isin(p, t)], made


def longest_same(x, y):
    """同じ長さの2つの列を、同じ位置どうしで比べたときの、いちばん長い続き（行ごと）"""
    best = run = np.zeros(len(x), int)
    for t in range(x.shape[1]):
        run = np.where(x[:, t] == y[:, t], run + 1, 0); best = np.maximum(best, run)
    return best


# ---- 式の値 ----
def expect_places(habit, line, n=TEXTS, length=LENGTH):
    """使い回しのない場で、line 字の切れ端が違う文章どうしで同じになる所の数の見込み。
    1字目が同じになる割合 × 次も同じになる割合の (line−1) 乗 × 位置の組の数 × 文章の組の数"""
    return float((habit["share"] ** 2).sum() * habit["same"] ** (line - 1) * (length - line + 1) ** 2 * n * (n - 1) / 2)


def no_run(size, line, keep):
    """size 字のそれぞれが keep の割合でもとのまま残るとき、line 字の続きが1つもない割合（式）"""
    p = np.zeros(line); p[0] = 1.0                             # p[r]＝いま続いている字数が r
    for _ in range(size):
        p = np.r_[p.sum() * (1 - keep), p[:-1] * keep]
    return float(p.sum())


# ---- 共通の場の確かめ ----
def field_check():
    habit = make_habit(); one = one_set(0, habit=habit); out = {}
    T = one["texts"]
    out["set1_text1_first10"] = [int(v) for v in T[0, :10]]
    out["set1_first3_src"] = [int(v) for v in one["src"][:3]]
    out["set1_first3_dst"] = [int(v) for v in one["dst"][:3]]
    out["set1_first3_size"] = [int(v) for v in one["size"][:3]]
    out["set1_first3_changed"] = [int(v) for v in one["changed"][:3]]
    out["set1_letter_sum"] = int(T.sum())
    out["same_next"] = habit["same"]; out["same_first"] = float((habit["share"] ** 2).sum())
    c = {k: [] for k in (8, 12, 16)}; m = {k: [] for k in (8, 12, 16)}; size = []; changed = []
    for r in range(SETS):
        s = one if r == 0 else one_set(r, habit=habit); other, made = split_pairs(s)
        if r == 0:
            out["set1_first5_longest"] = [int(v) for v in made[:5]]
        for k in c:
            c[k].append((other >= k).sum()); m[k].append(100 * (made < k).mean())
        size.append(s["size"].mean()); changed.append(100 * s["changed"].sum() / s["size"].sum())
    for k in c:
        out["mean_chance_%d" % k] = float(np.mean(c[k])); out["mean_missed_%d" % k] = float(np.mean(m[k]))
    out["mean_size"] = float(np.mean(size)); out["mean_changed_pct"] = float(np.mean(changed))
    return out


def rounded(d):
    return {k: round_half_up(v, 4) if isinstance(v, float) else v for k, v in d.items()}


if __name__ == "__main__":
    raw = field_check(); got = rounded(raw)
    for k in got:
        print(k, got[k], raw[k], "OK" if got[k] == FIELD_EXPECTED.get(k) else "—")
    print("all_equal", got == FIELD_EXPECTED)
