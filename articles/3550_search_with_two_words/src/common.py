"""共通：フォント・保存先・自由な札の付け方の共通の場（場の種3549）"""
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


# ---------------- 共通の場（場の種3549） ----------------
# 架空の資料5,000件に、作成者が決めた本当の中身が1つずつある。5人が分けて、中身を表す言葉の札を自由に付ける。
# あとから言葉で探したとき、その中身の資料の何%が見つかるかを数える。
FIELD_SEED = 3549
PILES = 200                   # 資料の山の数（山ごとに、中身も好みも付ける人も引き直す）
DOCS = 5000                   # 1つの山の資料の数
CONTENTS = 200                # 中身の種類（資料の多い順に0番から）
SKEW = 0.5                    # 中身の多さの偏り（順位の −0.5乗）
FORM_COUNTS = (1, 3, 6)       # 1つの中身の言い方の数（どれも同じ確率）
FORMS = 6                     # 言い方の数の上限
LEAN_LOW, LEAN_HIGH = 0.5, 1.5 # 好みの偏り（中身ごとに、この間で同じ確率。k番目の言い方の好まれやすさ＝k の −偏り 乗）
TAGGERS = 5                   # 付ける人の数（既定）
MAX_TAGGERS = 20              # 好きな言い方を引いておく人の数
HABIT = 0.8                   # 自分の好きな言い方を使う割合。残りは、みんなの好みどおりに選ぶ
MISS = 0.2                    # 付け忘れ（札が付かない割合）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "pile1_forms_content_1_to_10": [6, 6, 1, 1, 1, 3, 1, 3, 1, 1],
    "pile1_top_like_content_1_to_5": [0.478, 0.3509, 1.0, 1.0, 1.0],
    "pile1_content_doc_1_to_10": [148, 48, 136, 82, 45, 89, 28, 167, 3, 116],
    "pile1_who_doc_1_to_10": [4, 1, 0, 1, 2, 1, 2, 2, 2, 4],
    "pile1_form_doc_1_to_10": [0, 0, 0, 5, 2, 0, 0, 0, 0, 1],
    "pile1_has_doc_1_to_10": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    "pile1_docs_content_1_to_5": [206, 125, 111, 95, 85],
    "pile1_tagged": 4014,
    "all_tagged": 799685,
    "min_docs": 2,
    "mean_found_top": 56.8816,
    "mean_found_liking": 44.4734,
    "mean_found_top_1": 79.9893,
    "mean_found_liking_1": 79.9893,
    "mean_found_top_3": 49.8852,
    "mean_found_liking_3": 32.8492,
    "mean_found_top_6": 40.6616,
    "mean_found_liking_6": 20.4447,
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
    """山ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の山を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def content_weight(skew=SKEW):
    """中身の多さ：多い順の順位の −skew 乗を、合計1にしたもの"""
    w = np.arange(1, CONTENTS + 1, dtype=float) ** -skew
    return w / w.sum()


def make_likes(seed=FIELD_SEED, counts=FORM_COUNTS, low=LEAN_LOW, high=LEAN_HIGH):
    """中身ごとの言い方の数［山×中身］と、好まれる割合［山×中身×言い方6］。言い方0番が、いちばん好まれる言い方"""
    rng = np.random.default_rng([seed, 0])
    n = np.asarray(counts)[rng.integers(0, len(counts), (PILES, CONTENTS))]
    lean = low + (high - low) * rng.random((PILES, CONTENTS))
    k = np.arange(1, FORMS + 1)
    w = np.where(k <= n[..., None], k ** -lean[..., None], 0.0)
    return n, w / w.sum(-1, keepdims=True)


def pick_content(rng, shape, skew=SKEW):
    """中身の番号を、多さどおりに引く"""
    return np.minimum(np.searchsorted(np.cumsum(content_weight(skew)), rng.random(shape), side="right"), CONTENTS - 1).astype(np.int16)


def pick_form(u, like):
    """0〜1の乱数 u［…］を、好まれる割合 like［…×言い方］で言い方の番号に変える"""
    cut = np.cumsum(like, -1); out = np.zeros(u.shape, np.int8)
    for k in range(FORMS - 1):
        out += (u >= cut[..., k]) & (like[..., k + 1:].sum(-1) > 0)
    return out


def make_field(seed=FIELD_SEED, taggers=TAGGERS, habit=HABIT, miss=MISS, skew=SKEW, **kw):
    """共通の場。n：言い方の数、like：好まれる割合、content：資料の中身、who：付ける人、
    fav：付ける人の好きな言い方［山×中身×人20］、own：候補を見ないで選ぶ言い方［山×資料］、has：札が付いたか［山×資料］"""
    n, like = make_likes(seed, **kw)
    rng = np.random.default_rng([seed, 1])
    content = pick_content(rng, (PILES, DOCS), skew)
    who = np.minimum((rng.random((PILES, DOCS)) * taggers).astype(np.int8), taggers - 1)
    fav = pick_form(np.random.default_rng([seed, 2]).random((PILES, CONTENTS, MAX_TAGGERS)), like[:, :, None, :])
    rng = np.random.default_rng([seed, 3]); f = {"n": n, "like": like, "content": content, "who": who, "fav": fav}
    f["has"] = rng.random((PILES, DOCS)) >= miss
    f["own"] = choose(f, content, who, rng, habit)
    return f


def choose(field, content, who, rng, habit=HABIT):
    """付ける人が選ぶ言い方［山×資料］：habit の割合で自分の好きな言い方、残りはみんなの好みどおり"""
    p = np.arange(PILES)[:, None]; use = rng.random(content.shape) < habit; u = rng.random(content.shape)
    return np.where(use, field["fav"][p, content, who], pick_form(u, field["like"][p, content])).astype(np.int8)


# ---- 数える ----
def count_docs(content):
    """中身ごとの資料の数［山×中身］"""
    p = np.arange(PILES)[:, None]
    return np.bincount((p * CONTENTS + content).ravel(), minlength=PILES * CONTENTS).reshape(PILES, CONTENTS)


def count_tags(content, form, has):
    """中身ごと・言い方ごとの、札の付いた資料の数［山×中身×言い方］"""
    p = np.arange(PILES)[:, None]
    key = (p * CONTENTS + content).astype(np.int64) * FORMS + form
    return np.bincount(key[has], minlength=PILES * CONTENTS * FORMS).reshape(PILES, CONTENTS, FORMS)


def found_by_top(tags, docs, words=1):
    """その山でいちばん多い札（words 個めまで）で探して見つかる割合［山×中身］。資料のない中身は nan"""
    top = np.sort(tags, -1)[..., ::-1][..., :words].sum(-1)
    return np.where(docs > 0, top / np.maximum(docs, 1), np.nan)


def found_by_liking(tags, docs, like):
    """みんなの好みどおりに言葉を1つ選ぶ人が探して見つかる割合の、選び方で平均した値［山×中身］"""
    return np.where(docs > 0, (tags * like).sum(-1) / np.maximum(docs, 1), np.nan)


def pile_mean(rate, pick=None):
    """山ごとの平均（%）。中身を1つずつ同じ重みで平均する。pick：平均に入れる中身［山×中身］"""
    return 100 * np.nanmean(rate if pick is None else np.where(pick, rate, np.nan), 1)


def formula_liking(n, miss=MISS, low=LEAN_LOW, high=LEAN_HIGH):
    """言い方が n 通りの中身で、みんなの好みどおりに1つ選んで探して見つかる割合の式の値（%）：
    （1−付け忘れ）×好まれる割合の2乗の合計を、好みの偏りで平均する"""
    lean = low + (high - low) * (np.arange(20000) + 0.5) / 20000
    w = np.arange(1, n + 1)[:, None] ** -lean; w = w / w.sum(0)
    return float(100 * (1 - miss) * (w ** 2).sum(0).mean())


def field_check():
    """共通の場の確かめの値（丸める前）"""
    f = make_field(); docs = count_docs(f["content"]); tags = count_tags(f["content"], f["own"], f["has"])
    a, b = found_by_top(tags, docs), found_by_liking(tags, docs, f["like"])
    out = {"pile1_forms_content_1_to_10": f["n"][0, :10].tolist(),
           "pile1_top_like_content_1_to_5": [float(x) for x in f["like"][0, :5, 0]],
           "pile1_content_doc_1_to_10": f["content"][0, :10].tolist(), "pile1_who_doc_1_to_10": f["who"][0, :10].tolist(),
           "pile1_form_doc_1_to_10": f["own"][0, :10].tolist(), "pile1_has_doc_1_to_10": f["has"][0, :10].astype(int).tolist(),
           "pile1_docs_content_1_to_5": docs[0, :5].tolist(), "pile1_tagged": int(f["has"][0].sum()), "all_tagged": int(f["has"].sum()),
           "min_docs": int(docs.min()), "mean_found_top": float(pile_mean(a).mean()), "mean_found_liking": float(pile_mean(b).mean())}
    for n in FORM_COUNTS:
        out[f"mean_found_top_{n}"] = float(pile_mean(a, f["n"] == n).mean()); out[f"mean_found_liking_{n}"] = float(pile_mean(b, f["n"] == n).mean())
    return out


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
