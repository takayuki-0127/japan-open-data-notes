"""共通：フォント・保存先・用語のゆれの共通の場（場の種3525）"""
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


# ---------------- 共通の場（場の種3525） ----------------
# 架空の用語1,000個に言い方が4つずつあり、書き手は用語ごとに好きな言い方を1つ持つ。
# 書き手が章を順に受け持って20章の文書を書き、用語ごとに出た言い方の数と、直す所の数を数える。
FIELD_SEED = 3525
DOCS = 200                    # 文書の数（1つの文書ごとに、好みも出る回数も引き直す）
TERMS = 1000                  # 用語の数（出やすい順に0番から）
CHAPTERS = 20                 # 章の数
PER_CHAPTER = 750             # 1章に出る用語の、平均の延べ回数（1用語あたり平均0.75回）
WRITERS = 5                   # 書き手の数（既定）
MAX_WRITERS = 10              # 好みを引いておく書き手の数
FORMS = 4                     # 1つの用語の言い方の数
TOP_LOW, TOP_HIGH = 0.5, 0.95 # いちばん好まれる言い方の割合（用語ごとに、この間で同じ確率）
REST = (0.5, 0.3, 0.2)        # 残りの割合を、ほかの3つの言い方に分ける比

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "doc1_top_share_1_to_5": [0.6088, 0.5913, 0.9207, 0.5833, 0.5428],
    "doc1_term1_uses_ch1_to_5": [110, 85, 104, 107, 103],
    "doc1_term1_to_10_uses": [2027, 998, 695, 522, 395, 349, 271, 250, 227, 198],
    "doc1_favorite_writer1_term1_to_10": [0, 3, 0, 0, 2, 1, 0, 1, 0, 0],
    "doc1_total_uses": 14992,
    "all_total_uses": 2999200,
    "mean_total_uses": 14996.0,
    "mean_terms_used": 962.255,
    "doc1_waver_terms_2": 332,
    "doc1_to_fix_2": 2760,
    "mean_waver_pct_2": 31.309,
    "mean_fix_pct_2": 18.5224,
    "mean_to_fix_2": 2777.58,
    "doc1_waver_terms_5": 490,
    "doc1_to_fix_5": 4297,
    "mean_waver_pct_5": 49.867,
    "mean_fix_pct_5": 24.4214,
    "mean_to_fix_5": 3662.48,
    "doc1_waver_terms_10": 542,
    "doc1_to_fix_10": 4301,
    "mean_waver_pct_10": 56.545,
    "mean_fix_pct_10": 26.0738,
    "mean_to_fix_10": 3910.37,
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
    """文書ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の文書を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def term_weight(skew=1.0):
    """用語の出やすさ：出やすい順の順位の −skew 乗を、合計1にしたもの"""
    w = np.arange(1, TERMS + 1, dtype=float) ** -skew
    return w / w.sum()


def make_share(seed=FIELD_SEED, low=TOP_LOW, high=TOP_HIGH, rest=REST):
    """好まれる割合［文書×用語×言い方］。言い方0番が、いちばん好まれる言い方"""
    q = low + (high - low) * np.random.default_rng([seed, 0]).random((DOCS, TERMS))
    return np.concatenate([q[..., None], (1 - q)[..., None] * np.asarray(rest)], -1)


def make_uses(seed=FIELD_SEED, chapters=CHAPTERS, per=PER_CHAPTER, skew=1.0):
    """用語の出る回数［文書×用語×章］。章ごとに別々に、でたらめに起きる回数の分布から引く"""
    lam = per * term_weight(skew)[None, :, None]
    return np.random.default_rng([seed, 1]).poisson(lam, (DOCS, TERMS, chapters)).astype(np.int32)


def make_favorite(share, seed=FIELD_SEED, habit=0.0):
    """書き手が用語ごとに持つ、好きな言い方［文書×用語×書き手10人］（0〜3番）。
    habit：書き手ごとに決まった1つの番号を、好まれる割合に関係なく選ぶ用語の割合（ふだんは0）"""
    rng = np.random.default_rng([seed, 2])
    u = rng.random((DOCS, TERMS, MAX_WRITERS)); cut = np.cumsum(share, -1)
    fav = np.zeros(u.shape, np.int8)
    for k in range(share.shape[-1] - 1):
        fav += u >= cut[..., k:k + 1]
    if habit:
        own = rng.integers(0, FORMS, (DOCS, 1, MAX_WRITERS)); fav = np.where(rng.random(u.shape) < habit, own, fav).astype(np.int8)
    return fav


def chapter_writer(writers=WRITERS, chapters=CHAPTERS):
    """章ごとの書き手の番号。書き手が順に1章ずつ受け持つ（0, 1, 2, … をくり返す）"""
    return np.arange(chapters) % writers


def make_field(seed=FIELD_SEED, **kw):
    """共通の場：share（好まれる割合）・uses（出る回数）・fav（書き手の好きな言い方）"""
    a = {k: kw[k] for k in ("low", "high", "rest") if k in kw}; b = {k: kw[k] for k in ("chapters", "per", "skew") if k in kw}
    share = make_share(seed, **a)
    return {"share": share, "uses": make_uses(seed, **b), "fav": make_favorite(share, seed, kw.get("habit", 0.0))}


# ---- 書く・数える ----
def written(field, writers=WRITERS):
    """直さずに書いたときの言い方［文書×用語×章］。1つの章の中では、1つの用語の言い方は1つ"""
    return field["fav"][:, :, chapter_writer(writers, field["uses"].shape[2])]


def count_forms(uses, form, forms=FORMS):
    """言い方ごとに出た回数［文書×用語×言い方］"""
    return np.stack([np.where(form == k, uses, 0).sum(-1) for k in range(forms)], -1)


def wavering(cnt):
    """ゆれた用語か（2つ以上の言い方が出たか）［文書×用語］"""
    return (cnt > 0).sum(-1) >= 2


def to_fix(cnt):
    """直す所の数［文書×用語］：出た回数−いちばん多い言い方の回数"""
    return cnt.sum(-1) - cnt.max(-1)


def waver_pct(cnt):
    """文書ごとの、ゆれた用語の割合（%）。割る数は用語1,000個（1回も出なかった用語も入れる）"""
    return 100 * wavering(cnt).mean(1)


def fix_pct(cnt):
    """文書ごとの、いちばん多い言い方でない所の割合（%）。割る数は用語の延べ回数"""
    return 100 * to_fix(cnt).sum(1) / cnt.sum((1, 2))


def common_form(uses, form, forms=FORMS):
    """用語ごとの、いちばん多い言い方。同じ数なら先に出たほう。1回も出なければ −1 ［文書×用語］"""
    cnt = count_forms(uses, form, forms); n = uses.shape[2]
    first = np.stack([np.where((uses > 0) & (form == k), np.arange(n), n).min(-1) for k in range(forms)], -1)
    return np.where(cnt.sum(-1) > 0, (cnt * (n + 1) - first).argmax(-1), -1)


def first_form(uses, form):
    """用語ごとの、最初に出た言い方。1回も出なければ −1 ［文書×用語］"""
    have = uses > 0; c = have.argmax(-1)
    return np.where(have.any(-1), np.take_along_axis(form, c[..., None], -1)[..., 0], -1)


def formula_waver(writers=WRITERS, chapters=CHAPTERS, per=PER_CHAPTER, skew=1.0, low=TOP_LOW, high=TOP_HIGH, rest=REST):
    """ゆれた用語の割合の式の値（%）。書き手ごとに「1回は使う割合」を出し、
    1−（使った人が全員同じ言い方の割合）−（だれも使わない割合）を、用語と好まれる割合で平均する"""
    lam = per * term_weight(skew)[:, None]
    q = low + (high - low) * (np.arange(2000) + 0.5) / 2000
    p = np.stack([q] + [(1 - q) * r for r in rest])
    n = np.bincount(chapter_writer(writers, chapters), minlength=writers)
    none = np.exp(-lam * chapters); out = 1 - none
    for pk in p:
        one = np.ones((TERMS, len(q)))
        for m in n:
            a = 1 - np.exp(-lam * m); one = one * (1 - a + a * pk)
        out = out - (one - none)
    return float(100 * out.mean())


def field_check():
    """共通の場の確かめの値（丸める前）"""
    f = make_field(); u, v, s = f["uses"], f["fav"], f["share"]
    out = {"doc1_top_share_1_to_5": [float(x) for x in s[0, :5, 0]],
           "doc1_term1_uses_ch1_to_5": u[0, 0, :5].tolist(), "doc1_term1_to_10_uses": u[0, :10].sum(1).tolist(),
           "doc1_favorite_writer1_term1_to_10": v[0, :10, 0].tolist(),
           "doc1_total_uses": int(u[0].sum()), "all_total_uses": int(u.sum()),
           "mean_total_uses": float(u.sum((1, 2)).mean()), "mean_terms_used": float((u.sum(2) > 0).sum(1).mean())}
    for w in (2, 5, 10):
        c = count_forms(u, written(f, w))
        out[f"doc1_waver_terms_{w}"] = int(wavering(c)[0].sum()); out[f"doc1_to_fix_{w}"] = int(to_fix(c)[0].sum())
        out[f"mean_waver_pct_{w}"] = float(waver_pct(c).mean()); out[f"mean_fix_pct_{w}"] = float(fix_pct(c).mean())
        out[f"mean_to_fix_{w}"] = float(to_fix(c).sum(1).mean())
    return out


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
