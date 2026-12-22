"""共通：フォント・保存先・欠け文字の補いの共通の場（場の種3033）"""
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
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a", "#7b5fb5"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3033） ----------------
# 50種の字が、前の字に応じた続きやすさで続く架空の文章を作り、字を消して、手本から数えたつながりの表で補い、消す前の字と比べる。
# 字は番号（字0〜字49、出る割合の大きい順）で表す。意味のある文ではない。
FIELD_SEED = 3033
KINDS = 50
RATE50 = (np.arange(1, KINDS + 1) + 20.0) ** -2          # 字の出る割合。作成者が置いた値で、実際の文章を数えた値ではない
RATE50 = RATE50 / RATE50.sum()
LINK_SD = 2.5                  # つながりの強さ：2字の組ごとに exp(2.5×z) 倍の続きやすさ
SETS = 200                     # 組の数。1組＝手本1つと資料1つ
BOOK_LEN = 40000               # 手本の長さ（1,000字・5,000字は頭を使う）
DOC_LEN = 5000                 # 資料の長さ
SPACING = 10                   # 1か所の欠けは10字ごと（位置5・15・25…から欠ける。先頭の字を0と数える）
SMOOTH = 5.0                   # 表の足し数：前の字ごとの回数に、字の出る割合×5回分を足す
TOP, RARE = 5, 25              # よく出る5字＝字0〜字4、めったに出ない25字＝字25〜字49（置いた割合の順で決める）
SHAPES = 5                     # 形の組の数（1組10字）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの（共通の場の確かめの値）
    "book_first10": [8, 33, 2, 15, 9, 16, 2, 18, 43, 32], "doc_first10": [22, 33, 14, 2, 27, 24, 6, 29, 33, 14],
    "rate_top3_pct": [6.5562, 5.9737, 5.4656], "rate_top5_pct": 27.6412, "rate_rare25_pct": 22.5317, "shape_of_first10": [4, 3, 1, 3, 4, 3, 3, 2, 0, 1],
    "ceiling_both_front_top_pct": [66.8352, 37.486, 6.5562], "both_pct_1000": 55.983, "both_pct_5000": 63.822, "both_pct_40000": 66.332,
    "front_pct_40000": 37.331, "top_pct_40000": 6.503, "blanks": 100000,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 幅（組を1つの単位にする） ----
def _rate(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    return r, (a - r * b) / b.mean()


def _band(v, e):
    h = 1.96 * e.std(ddof=1) / np.sqrt(len(e)); return float(v), float(v - h), float(v + h)


def rate_band(a, b):
    """組ごとの数 a・b から、合計の比 a÷b と95%の幅"""
    return _band(*_rate(a, b))


def diff_band(a1, b1, a2, b2):
    """a1÷b1 − a2÷b2 と幅。同じ組どうしを対にする"""
    (r, e), (s, g) = _rate(a1, b1), _rate(a2, b2); return _band(r - s, e - g)


def times_band(a1, b1, a2, b2):
    """（a1÷b1）÷（a2÷b2）と幅。同じ組どうしを対にする"""
    (r, e), (s, g) = _rate(a1, b1), _rate(a2, b2); return _band(r / s, e / s - r * g / s ** 2)


# ---- 文章を作る ----
def _balance(rate, w):
    """2字の続き方の割合［…×前の字×次の字］。行と列の合計を交互に rate へそろえる"""
    Q = rate[..., :, None] * rate[..., None, :] * w
    for _ in range(300):
        Q *= (rate / Q.sum(-1))[..., :, None]; Q *= (rate / Q.sum(-2))[..., None, :]
    return Q


def make_links(seed=FIELD_SEED, sd=LINK_SD):
    """共通の場の続き方 Q［前の字×次の字］。1字ずつの割合は RATE50 のまま"""
    return _balance(RATE50, np.exp(sd * np.random.default_rng([seed, 0]).standard_normal((KINDS, KINDS))))


def other_links(gap, sets, seed, field_seed=FIELD_SEED, sd=LINK_SD):
    """書きぶりの違う続き方［組×前の字×次の字］。違いの大きさ gap（0＝同じ、1＝続きやすさがまったく別）。組ごとに別の書きぶりを引く"""
    g = np.random.default_rng([seed, 20]); z = np.random.default_rng([field_seed, 0]).standard_normal((KINDS, KINDS))
    r = RATE50 * np.exp(0.5 * gap * g.standard_normal((sets, KINDS))); r /= r.sum(1, keepdims=True)
    return _balance(r, np.exp(sd * (np.sqrt(1 - gap * gap) * z + gap * g.standard_normal((sets, KINDS, KINDS)))))


def make_shapes(seed=FIELD_SEED):
    """形の組：50字をでたらめに10字ずつ5組に分ける［字］→組の番号"""
    s = np.empty(KINDS, np.int64); s[np.random.default_rng([seed, 1]).permutation(KINDS)] = np.repeat(np.arange(SHAPES), KINDS // SHAPES); return s


def make_texts(Q, sets, length, seed, stream):
    """文章［組×字の位置］。stream は乱数の番号（10＝手本、11＝資料、12＝書きぶりの違う手本）。Q は1つでも組ごとでもよい"""
    rng = np.random.default_rng([seed, stream]); X = np.empty((sets, length), np.uint8); one = Q.ndim == 2; i = np.arange(sets)
    first = np.cumsum(Q.sum(-1), -1); C = np.cumsum(Q / Q.sum(-1, keepdims=True), -1); c = np.broadcast_to(first, (sets, KINDS))
    for t in range(length):
        x = np.minimum((c < (rng.random(sets) * c[:, -1])[:, None]).sum(1), KINDS - 1); X[:, t] = x; c = C[x] if one else C[i, x]
    return X


# ---- 手本から表を作る ----
def count_book(X, known=None):
    """組ごとの、字の回数［組×50］と、続いた2字の組の回数［組×50×50］。known があれば、両方とも残っている所だけを数える"""
    n, k = len(X), KINDS; ok = np.ones(X.shape, bool) if known is None else known; s = np.arange(n)[:, None]
    c1 = np.bincount((X + s * k)[ok], minlength=n * k).reshape(n, k)
    c2 = np.bincount((X[:, :-1].astype(np.int64) * k + X[:, 1:] + s * k * k)[ok[:, :-1] & ok[:, 1:]], minlength=n * k * k).reshape(n, k, k)
    return c1, c2


def make_table(c1, c2, smooth=SMOOTH):
    """表：字の出る割合 p［組×50］（回数＋0.5）と、前の字のあとの続く割合 T［組×前×次］（回数＋smooth×p）"""
    p = (c1 + 0.5) / (c1 + 0.5).sum(-1, keepdims=True); T = c2 + smooth * p[:, None, :]
    return p, T / T.sum(-1, keepdims=True)


def book_table(X, length=BOOK_LEN, smooth=SMOOTH):
    return make_table(*count_book(X[:, :length]), smooth)


# ---- 欠けを作る（True＝欠け。資料の最初と最後の字は欠けない） ----
def blank_runs(sets, run=1, length=DOC_LEN):
    """10字ごとに1か所、位置5・15・25…から run 字続けて欠けさせる"""
    m = np.zeros((sets, length), bool); start = np.arange(SPACING // 2, length - run, SPACING)
    for j in range(run):
        m[:, start + j] = True
    return m


def blank_random(sets, share, seed, length=DOC_LEN):
    """1字ずつ share の割合ででたらめに欠けさせる"""
    m = np.random.default_rng([seed, 13]).random((sets, length)) < share; m[:, 0] = m[:, -1] = False; return m


# ---- 補う ----
def find_blanks(X, m):
    """欠けた字ごとの、組の番号 s、位置 t、左の残った字 a、右の残った字 b、左から何字目か i、続けて欠けた字数 run"""
    s, t = np.nonzero(m); pos = np.where(m, -1, np.arange(X.shape[1])); left = np.maximum.accumulate(pos, 1)
    pos = np.where(m, X.shape[1], np.arange(X.shape[1])); right = np.minimum.accumulate(pos[:, ::-1], 1)[:, ::-1]
    l, r = left[s, t], right[s, t]
    return {"s": s, "t": t, "a": X[s, l].astype(np.int64), "b": X[s, r].astype(np.int64), "i": t - l, "run": r - l - 1, "true": X[s, t].astype(np.int64)}


def powers(T, n):
    """T を1〜n回つないだ表［回数−1, 組, 前, 次］"""
    P = [T]
    for _ in range(n - 1):
        P.append(P[-1] @ T)
    return np.stack(P)


def chances(B, p, T, how="both"):
    """欠けた字ごとの、50字それぞれの見込み［欠け×50］（合計1）。how：both＝両隣、front＝前の字だけ、top＝字の出る割合だけ
    続けて欠けた所は、間の字を全部の場合で足し合わせ、1字ずつの見込みにする"""
    if how == "top":
        return p[B["s"]]
    P = powers(T, int(B["run"].max())); w = P[B["i"] - 1, B["s"], B["a"]]
    if how == "both":
        w = w * P[B["run"] - B["i"], B["s"], :, B["b"]]
    return w / w.sum(1, keepdims=True)


def per_set(ok, B, sets):
    """組ごとの、当たりの数と欠けの数"""
    return np.bincount(B["s"], weights=ok, minlength=sets), np.bincount(B["s"], minlength=sets)


def hit(X, m, table, how="both"):
    """いちばん見込みの高い字で補い、組ごとの当たりの数と欠けの数を返す"""
    B = find_blanks(X, m); return per_set(chances(B, *table, how).argmax(1) == B["true"], B, len(X))


def ceiling(Q):
    """置いた続き方そのものを表に使うときの、当たる割合（1字の欠け）：両隣、前の字だけ、いちばんよく出る字"""
    T = Q / Q.sum(1, keepdims=True)
    return float((Q[:, :, None] * T[None]).max(1).sum()), float(Q.max(1).sum()), float(Q.sum(1).max())


def make_field(seed=FIELD_SEED, sets=SETS, link_seed=FIELD_SEED, sd=LINK_SD):
    """共通の場：続き方 Q、手本 book［組×40,000］、資料 doc［組×5,000］。seed は手本と資料の種"""
    Q = make_links(link_seed, sd); return {"Q": Q, "book": make_texts(Q, sets, BOOK_LEN, seed, 10), "doc": make_texts(Q, sets, DOC_LEN, seed, 11)}


def field_check(f=None):
    """共通の場の確かめの値（丸める前）。手本・資料とも種3033"""
    f = make_field() if f is None else f; g = {}; m = blank_runs(len(f["doc"]))
    g["book_first10"] = f["book"][0, :10].tolist(); g["doc_first10"] = f["doc"][0, :10].tolist()
    g["rate_top3_pct"] = [float(100 * x) for x in RATE50[:3]]; g["rate_top5_pct"] = float(100 * RATE50[:TOP].sum()); g["rate_rare25_pct"] = float(100 * RATE50[RARE:].sum())
    g["shape_of_first10"] = make_shapes()[:10].tolist()
    g["ceiling_both_front_top_pct"] = [100 * x for x in ceiling(f["Q"])]
    for n in (1000, 5000, 40000):
        a, b = hit(f["doc"], m, book_table(f["book"], n)); g[f"both_pct_{n}"] = float(100 * a.sum() / b.sum())
    t = book_table(f["book"])
    for how in ("front", "top"):
        a, b = hit(f["doc"], m, t, how); g[f"{how}_pct_40000"] = float(100 * a.sum() / b.sum())
    g["blanks"] = int(b.sum())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
