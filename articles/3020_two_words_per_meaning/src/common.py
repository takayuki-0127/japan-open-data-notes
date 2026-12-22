"""共通：フォント・保存先・架空の言葉A・言葉Bの共通の場（場の種3009）"""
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


# ---------------- 共通の場：架空の言葉A・言葉B ----------------
# 語は番号だけの子音（音1〜音12）の並び。語の中身・意味は置かず、意味は1〜200の番号で表す。
FIELD_SEED = 3009
PAIRS = 20_000                 # 2つの言葉の組を作る回数
WORDS = 200                    # 語の一覧（100語のときは前の100語を使う）
CONS = 3                       # 1語の子音（型2のときは前の2つを使う）
SHARE = np.array([20, 16, 14, 12, 9, 7, 6, 5, 4, 3, 2, 2]) / 100   # 音1〜音12の出る割合
FLAT = np.full(12, 1 / 12)     # どの子音も同じ割合と見たとき
KEEP = 0.85                    # 1千年で語が残る割合（15%が別の語に入れかわる）
SHIFT = 0.01                   # 1千年で、残った語の子音1つが近い音へ変わる割合
NEAR = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])   # 近い音の組：音1と2、3と4、…、11と12
LEVEL = 0.05                   # 線：偶然にその数以上になる割合が5%以下になる、いちばん小さい組の数


def draw_sounds(rng, shape, share=SHARE):
    """子音を出る割合どおりに引く（0〜。音1が0）"""
    cum = np.cumsum(share)
    u = rng.random(shape, dtype=np.float32)
    return np.minimum(np.searchsorted(cum, u, side="right"), len(cum) - 1).astype(np.int8)


def make_field(seed=FIELD_SEED, pairs=PAIRS, words=WORDS, share=SHARE):
    """場。乱数は種の並び [種, 0]〜[種, 6] で1つずつ引く。
    a・b：つながりのない言葉A・Bの語（分かれたあとに入れかわった新しい語としても使う）
    root：元の言葉の語、ua・ub：語が残るかを決める値、va・vb：子音が変わるかを決める値"""
    shape = (pairs, words, CONS)
    def g(k):
        return np.random.default_rng([seed, k])
    return {"a": draw_sounds(g(0), shape, share), "b": draw_sounds(g(1), shape, share),
            "root": draw_sounds(g(2), shape, share),
            "ua": g(3).random(shape[:2], dtype=np.float32), "ub": g(4).random(shape[:2], dtype=np.float32),
            "va": g(5).random(shape, dtype=np.float32), "vb": g(6).random(shape, dtype=np.float32)}


def shifted_rate(years, shift=SHIFT):
    """years 千年たったとき、子音が近い音の側にいる割合（行って戻る分を引いた式の値）"""
    return (1 - (1 - 2 * shift) ** years) / 2


def related(f, years, keep=KEEP, shift=SHIFT, words=WORDS):
    """years 千年前に同じ元から分かれた言葉A・B。返り値：A の語、B の語、両方に元の語が残る意味か
    keep は1つの値か、意味ごとの値（長さ words）"""
    s = shifted_rate(years, shift)
    root = f["root"][:, :words]
    ka, kb = f["ua"][:, :words] < np.asarray(keep) ** years, f["ub"][:, :words] < np.asarray(keep) ** years
    # 近い音へ変える：0と1、2と3…を入れかえる
    ra = np.where(f["va"][:, :words] < s, root ^ 1, root)
    rb = np.where(f["vb"][:, :words] < s, root ^ 1, root)
    a = np.where(ka[..., None], ra, f["a"][:, :words])
    b = np.where(kb[..., None], rb, f["b"][:, :words])
    return a, b, ka & kb


def same(a, b, cons=2, near=False):
    """同じ意味どうしで、前から cons 個の子音がすべてそろうか（near なら近い音もそろったと見る）"""
    if near:
        a, b = NEAR[a], NEAR[b]
    return (a[..., :cons] == b[..., :cons]).all(axis=-1)


def chance_one(share_a=SHARE, share_b=None, cons=2, near=False):
    """つながりのない1組の語がそろう割合（式）"""
    share_b = share_a if share_b is None else share_b
    if near:
        share_a, share_b = np.bincount(NEAR, share_a), np.bincount(NEAR, share_b)
    return float((np.asarray(share_a) * np.asarray(share_b)).sum() ** cons)


def tail(n, q, k):
    """n 組が別々に割合 q でそろうとき、k 組以上になる割合（式）"""
    from math import comb
    return float(1 - sum(comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k)))


def line_of(n, q, level=LEVEL):
    """線：偶然に k 組以上になる割合が level 以下になる、いちばん小さい k（式）"""
    k = 0
    while tail(n, q, k) > level:
        k += 1
    return k


def shuffle_lines(a, b, seed, times=1000, cons=2, level=LEVEL):
    """2つの言葉の組ごとに、言葉Bの語の並びを times 回並べ替えて引いた線（組ごとの整数）。並べ替え方は全部の組で同じものを使う"""
    base = 1
    ca, cb = np.zeros(a.shape[:2], np.int16), np.zeros(a.shape[:2], np.int16)
    for c in range(cons):
        ca += a[..., c].astype(np.int16) * base; cb += b[..., c].astype(np.int16) * base
        base *= 12
    rng = np.random.default_rng(seed)
    n = a.shape[1]
    hist = np.zeros((len(a), n + 2), np.int32)
    rows = np.arange(len(a))
    for _ in range(times):
        hist[rows, (ca == cb[:, rng.permutation(n)]).sum(1)] += 1
    over = hist[:, ::-1].cumsum(1)[:, ::-1] / times        # k 組以上になった割合
    return (over > level).sum(1)


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(x):
    """平均と幅（平均±1.96×標準偏差÷√回数）"""
    x = np.asarray(x, dtype=float)
    m, h = x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - h), float(m + h)


def ratio_band(x, y):
    """平均どうしの比（x の平均÷y の平均）と幅。同じ回どうしの組で、比のまわりの振れから出す"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    r = x.mean() / y.mean()
    h = 1.96 * (x - r * y).std(ddof=1) / np.sqrt(len(x)) / y.mean()
    return float(r), float(r - h), float(r + h)


FIELD_EXPECTED = {
    "first_a": [2, 7, 4, 2, 6, 6, 3, 1, 2],
    "first_b": [2, 2, 2, 2, 2, 3, 1, 3, 1],
    "first_root": [5, 2, 7, 1, 5, 3, 3, 6, 8],
    "first_ua": [0.8453, 0.349, 0.6296],
    "first10_unrelated_100": [2, 1, 5, 2, 2, 1, 2, 1, 0, 0],
    "first10_related10_100": [8, 4, 6, 5, 5, 4, 6, 3, 4, 5],
    "share_a_pct": [19.9832, 15.9915, 14.0215, 12.009, 8.9806, 7.0023, 5.9963, 5.0045, 4.0068, 3.0021, 2.001, 2.0012],
    "unrelated_mean_100": 1.4897,
    "unrelated_mean_200": 2.9656,
    "unrelated_zero_pct_100": 22.54,
    "unrelated_over_pct_100": 1.7,
    "unrelated_over_pct_200": 3.3,
    "both_kept_mean_100": 3.8653,
    "related10_mean_100": 4.1271,
    "line_100": 5,
    "line_200": 7,
}


def field_check(f=None):
    """共通の場の確かめの値（丸める前）"""
    f = make_field() if f is None else f
    un = same(f["a"], f["b"])
    n1, n2 = un[:, :100].sum(1), un.sum(1)
    a, b, both = related(f, 10)
    r = same(a, b)
    return {"first_a": [int(v) + 1 for v in f["a"][0, :3].ravel()], "first_b": [int(v) + 1 for v in f["b"][0, :3].ravel()],
            "first_root": [int(v) + 1 for v in f["root"][0, :3].ravel()],
            "first_ua": [float(v) for v in f["ua"][0, :3]], "first10_unrelated_100": [int(v) for v in n1[:10]],
            "first10_related10_100": [int(v) for v in r[:10, :100].sum(1)],
            "share_a_pct": [float(v) for v in np.bincount(f["a"].ravel(), minlength=12) / f["a"].size * 100],
            "unrelated_mean_100": float(n1.mean()), "unrelated_mean_200": float(n2.mean()),
            "unrelated_zero_pct_100": float((n1 == 0).mean() * 100),
            "unrelated_over_pct_100": float((n1 >= line_of(100, chance_one())).mean() * 100),
            "unrelated_over_pct_200": float((n2 >= line_of(200, chance_one())).mean() * 100),
            "both_kept_mean_100": float(both[:, :100].sum(1).mean()), "related10_mean_100": float(r[:, :100].sum(1).mean()),
            "line_100": line_of(100, chance_one()), "line_200": line_of(200, chance_one())}


def rounded(got, nd=4):
    def one(v):
        return v if isinstance(v, int) else round_half_up(v, nd)
    return {k: [one(x) for x in v] if isinstance(v, list) else one(v) for k, v in got.items()}


if __name__ == "__main__":
    import json
    raw = field_check()
    print(json.dumps(raw, ensure_ascii=False)); print(json.dumps(rounded(raw), ensure_ascii=False))
    print("all_equal", rounded(raw) == FIELD_EXPECTED)
