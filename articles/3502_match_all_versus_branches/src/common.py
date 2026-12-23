"""共通：フォント・保存先・図鑑の引き方の共通の場（場の種3501）"""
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


# ---------------- 共通の場（場の種3501） ----------------
# 64種の架空の生き物に「はい・いいえ」の特徴を置いた表を400枚作り、1枚につき250回、
# でたらめに選んだ1種の特徴を答えてもらう。1つの答えごとに、決まった割合で「はい」と「いいえ」を取りちがえる。
# 枝分かれ：項目1から順に6問へ答え、行き着いた種を答えとする。
# 照らす　：12項目の答えを64種の全部とくらべ、違いの数がいちばん少ない種を答えとする（同点ならその中からでたらめに1種）。
FIELD_SEED = 3501
TABLES, ASKS = 400, 250        # 表の枚数、1枚につき引く回数（合わせて100,000回）
KINDS, ITEMS, STEPS = 64, 12, 6   # 種の数、照らす項目の数、枝分かれの段の数
ITEMS_MAX, KINDS_MAX = 24, 200
MISS = 0.05                    # 答え間違いの割合

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "table1_kind1": "001100111000", "table1_kind2": "001101000011", "table1_kind3": "101111110111",
    "table1_who_1_to_5": [38, 24, 12, 4, 38], "table1_branch_1_to_5": [10, 24, 12, 3, 38], "table1_match_1_to_5": [38, 24, 12, 4, 38],
    "wrong_answers_12": 59988, "branch_hits_5": 73420, "match_hits_5": 91164, "branch_hits_10": 53161, "match_hits_10": 75887,
    "mean_gap_true": 0.5999, "mean_gap_nearest": 0.5604,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def band(v, scale=100.0):
    """［表×回］の値の平均（％）と幅。同じ表の回どうしは関係があるので、表1枚の平均を1つの単位にする"""
    m = np.asarray(v, float).reshape(len(v), -1).mean(1) * scale; h = 1.96 * m.std(ddof=1) / np.sqrt(len(m))
    return float(m.mean()), float(m.mean() - h), float(m.mean() + h)


def share_band(a, b, scale=100.0):
    """b に当てはまる回のうち a にも当てはまる割合（％）と幅。単位は表1枚"""
    b = np.asarray(b, float).reshape(len(b), -1); x = (np.asarray(a, float).reshape(b.shape) * b).sum(1); n = b.sum(1)
    r = x.sum() / n.sum(); h = 1.96 * (x - r * n).std(ddof=1) / np.sqrt(len(n)) / n.mean()
    return float(r * scale), float((r - h) * scale), float((r + h) * scale)


# ---- 表を作る ----
def pack(bits):
    """［…×項目］の 0/1 を1つの数にする。項目 j は 2 の j 乗の位"""
    bits = np.asarray(bits); return (bits.astype(np.uint32) << np.arange(bits.shape[-1], dtype=np.uint32)).sum(-1, dtype=np.uint32)


def make_tables(seed=FIELD_SEED, kinds=KINDS, plan="tree", twist=0.1, tables=TABLES, twins=False):
    """表［表×種×24項目］の 0/1 と、枝分かれで聞く段の数［表×種］。
    plan："tree"＝始めの6項目で64種がちょうど1種ずつに分かれ（種の並びはでたらめ）、残りの項目は半々ででたらめ
          "free"＝全部の項目が半々ででたらめ
          "linked"＝3項目ずつ似た動き（組ごとに元の印を半々で決め、項目ごとに twist の割合で逆にする）
    "free"・"linked" では、始めの12項目が全部同じ種が2つあれば、あとの方の印を引き直す（twins=True なら引き直さない）
    16種は4段、200種は8段（うち56種は7段で1種に決まる）。乱数は [種,0]"""
    g = np.random.default_rng([seed, 0]); key = g.random((tables, 256)); u = g.random((tables, KINDS_MAX, ITEMS_MAX))
    out = (u[:, :kinds] < 0.5).astype(np.uint8); depth = np.zeros((tables, kinds), int)
    if plan == "tree":
        full = {16: 4, 64: 6, 200: 8}[kinds]
        if kinds == 200:       # 前の7問の答え128通りのうち、72通りに2種、56通りに1種
            first = np.argsort(key[:, :128], 1); last = (key[:, 128:] < 0.5).astype(int)
            code = np.concatenate([first * 2 + last, first[:, :72] * 2 + 1 - last[:, :72]], 1)
            depth[:] = 8; depth[:, 72:128] = 7
            mix = np.argsort(u[:, :, -1], 1); code = np.take_along_axis(code, mix, 1); depth = np.take_along_axis(depth, mix, 1)
        else:
            code = np.argsort(key[:, :kinds], 1); depth[:] = full
        for j in range(full):
            out[:, :, j] = code >> (full - 1 - j) & 1
    elif plan == "linked":
        base = g.random((tables, KINDS_MAX, ITEMS_MAX // 3))[:, :kinds] < 0.5
        out = (np.repeat(base, 3, 2) ^ (u[:, :kinds] < twist)).astype(np.uint8)
    while plan != "tree" and not twins:
        code = pack(out[:, :, :ITEMS]); same = np.triu(code[:, None, :] == code[:, :, None], 1).any(1); n = int(same.sum())
        if not n:
            break
        v = g.random((n, ITEMS_MAX)); b = np.repeat(g.random((n, ITEMS_MAX // 3)) < 0.5, 3, 1)
        out[same] = v < 0.5 if plan == "free" else b ^ (v < twist)
    return out, depth


def make_field(seed=FIELD_SEED, **kw):
    """場：table［表×種×24］、depth、who［表×回］＝引く種、miss［表×回×24］＝取りちがえに使う乱数、pick［表×回］＝同点から選ぶ乱数。
    miss が割合より小さい項目を取りちがえる。割合を変えても乱数は同じ"""
    t, d = make_tables(seed, **kw); n = len(t)
    who = np.random.default_rng([seed, 1]).random((n, ASKS))
    return {"table": t, "depth": d, "who": (who * t.shape[1]).astype(int), "who_u": who,
            "miss": np.random.default_rng([seed, 2]).random((n, ASKS, ITEMS_MAX)), "pick": np.random.default_rng([seed, 3]).random((n, ASKS))}


def truth(f, who=None):
    """引く種の本当の特徴［表×回×24］"""
    return f["table"][np.arange(len(f["table"]))[:, None], f["who"] if who is None else who]


def answers(f, rate=MISS, true=None, u=None):
    """答え［表×回×24］。rate は1つの割合か、項目ごとの割合［24］"""
    return (truth(f) if true is None else true) ^ ((f["miss"] if u is None else u) < rate)


# ---- 引く ----
def gaps(table, ans, items=ITEMS, use=None):
    """違いの数［表×回×種］。items＝始めの何項目（または項目の番号の列）を照らすか。use［表×回×24］が 0 の項目は数えない"""
    j = np.arange(items) if np.isscalar(items) else np.asarray(items)
    x = pack(ans[..., j])[:, :, None] ^ pack(table[..., j])[:, None, :]
    if use is not None:
        x &= pack(use[..., j])[:, :, None]
    return np.bitwise_count(x)


def nearest(score, pick):
    """score がいちばん小さい種［表×回］。同点なら pick（0〜1）でその中から1つ"""
    tie = score == score.min(-1, keepdims=True); n = tie.sum(-1)
    k = np.minimum((pick * n).astype(int), n - 1) + 1
    return (np.cumsum(tie, -1, dtype=np.int16) == k[..., None]).argmax(-1)


def branch(table, depth, ans):
    """枝分かれで行き着く種［表×回］：その種が聞かれる段まで、答えが全部同じ種"""
    top = int(depth.max()); w = 1 << np.arange(top - 1, -1, -1)
    full = table[..., :top].astype(int) @ w; got = ans[..., :top].astype(int) @ w
    look = np.zeros((len(table), 1 << top), int); r = np.arange(len(table))[:, None]
    look[r, full] = np.arange(table.shape[1]); short = depth < top
    a, b = np.nonzero(short); look[a, full[a, b] ^ 1] = b
    return look[r, got]


def field_check(f=None):
    """共通の場の確かめの値（丸める前）"""
    f = f or make_field(); t = f["table"]; a = answers(f); b = branch(t, f["depth"], a); g = gaps(t, a); m = nearest(g, f["pick"])
    a10 = answers(f, .1); w = f["who"]
    return {"table1_kind1": "".join(map(str, t[0, 0, :12])), "table1_kind2": "".join(map(str, t[0, 1, :12])),
            "table1_kind3": "".join(map(str, t[0, 2, :12])), "table1_who_1_to_5": (w[0, :5] + 1).tolist(),
            "table1_branch_1_to_5": (b[0, :5] + 1).tolist(), "table1_match_1_to_5": (m[0, :5] + 1).tolist(),
            "wrong_answers_12": int((a != truth(f))[..., :12].sum()),
            "branch_hits_5": int((b == w).sum()), "match_hits_5": int((m == w).sum()),
            "branch_hits_10": int((branch(t, f["depth"], a10) == w).sum()), "match_hits_10": int((nearest(gaps(t, a10), f["pick"]) == w).sum()),
            "mean_gap_true": float(np.take_along_axis(g, w[..., None], 2).mean()), "mean_gap_nearest": float(g.min(-1).mean())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}
