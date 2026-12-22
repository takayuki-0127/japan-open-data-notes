"""共通：フォント・保存先・企画175の共通の場（場の種2889）"""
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


# ---------------- 企画175 共通の場（場の種2889） ----------------
# 架空の物語。始まりの場面を1つ読み、選ぶ所で1つ選ぶたびに、次の場面を1つ読む（選ぶ所10回なら、1回遊んで11場面）。
# k回目に選んだあとに読む場面は「それまでに選んだもののうち、話が覚えているもの」だけで決まる。
# 覚えているものの組み合わせの数が、k回目のあとの場面として書く数になる。
FIELD_SEED = 2889
RUNS = 1000                    # 回の数（同じ場を乱数だけ変えてくり返す）
PEOPLE = 1000                  # 1回の遊ぶ人
N_CHOICE = 10                  # 選ぶ所の数
MAX_CHOICE = 12                # 乱数は12回ぶん引き、前から使う
KEYS = (3, 6, 9)               # 「大事な所だけ分かれる」で、ずっと分かれたままになる選ぶ所
LEN_LO, LEN_HI = 500, 1500     # 1場面の話の量（字、整数の一様）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの（企画の詳しい決まりの「共通の場の確かめの値」）
    "tree_scenes": 2047, "tree_last": 1024, "merge_scenes": 31, "merge_last": 4, "key_scenes": 59, "key_last": 16,
    "u_first3": [0.8167, 0.0479, 0.1641],
    "half_person1": "1000001110", "half_option0_share": 0.5, "half_last_unread_run1": 397,
    "half_last_unread_mean": 385.237, "half_all_unread_mean": 462.439,
    "six_person1": "1000001100", "six_option0_share": 0.6001, "six_last_unread_run1": 458,
    "six_last_unread_mean": 453.349, "six_all_unread_mean": 590.76,
    "eight_person1": "1000001000", "eight_option0_share": 0.8, "eight_last_unread_run1": 758,
    "eight_last_unread_mean": 767.066, "eight_all_unread_mean": 1268.409,
    "tree_length_run1": 2051645, "tree_length_mean": 2047253.752, "merge_length_run1": 35948,
    "merge_length_mean": 31014.327, "key_length_run1": 62296, "key_length_mean": 58993.683,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にした引き直し1,000回の幅（2.5〜97.5%、引き直しの種1）"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return float(a.mean() / b.mean()), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 物語の形 ----
def remembered(rule, n=N_CHOICE, every=2, keys=KEYS, at=5):
    """k回目（k＝0〜n）のあとの場面を決める、選ぶ所の番号（1始まり）の並び。
    tree＝分かれたまま、merge＝every回ごとに合流、key＝keys だけ分かれたまま（ほかは次の選ぶ所で合流）、one＝at回目のあとに1回だけ合流"""
    out = [()]
    for k in range(1, n + 1):
        if rule == "tree":
            s = range(1, k + 1)
        elif rule == "merge":
            s = range((k - 1) // every * every + 1, k + 1)
        elif rule == "key":
            s = [j for j in range(1, k + 1) if j in keys or j == k]
        elif rule == "one":
            s = range(1, k + 1) if k <= at else range(at + 1, k + 1)
        out.append(tuple(s))
    return out


def make_story(rule="tree", n=N_CHOICE, opts=2, **kw):
    """物語の形。opts＝1回に選べる数（整数か、選ぶ所ごとの並び）。
    返り値：mem（覚えている選ぶ所）、sizes（k回目のあとの場面の数）、start（通し番号の始まり）、total（書く場面の数）、paths（たどれる道の数）"""
    o = [opts] * n if isinstance(opts, int) else list(opts)
    mem = remembered(rule, n, **kw)
    sizes = [int(np.prod([o[j - 1] for j in s], dtype=np.int64)) if s else 1 for s in mem]
    return {"n": n, "opts": o, "mem": mem, "sizes": sizes, "start": np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64),
            "total": int(sum(sizes)), "paths": int(np.prod(o, dtype=np.int64))}


# ---- 遊ぶ人 ----
def make_u(seed=FIELD_SEED, runs=RUNS, people=PEOPLE):
    """一様乱数［回×人×12］"""
    return np.random.default_rng([seed, 0]).random((runs, people, MAX_CHOICE))


def choose(u, q=0.5, opts=2):
    """選んだもの（0始まり）。2通りなら u＜q で0（よく選ばれる道）。q は数か、選ぶ所ごとの並び。3通り以上は同じ割合"""
    if opts == 2:
        return (u >= np.asarray(q)).astype(np.uint8)
    return np.minimum(np.floor(u * opts), opts - 1).astype(np.uint8)


def scenes_read(st, C):
    """読んだ場面の通し番号［…×(n+1)］。C＝選んだもの［…×n以上］"""
    out = np.zeros(C.shape[:-1] + (st["n"] + 1,), np.int32)
    for k, s in enumerate(st["mem"]):
        a = np.zeros(C.shape[:-1], np.int32)
        for j in s:
            a = a * st["opts"][j - 1] + C[..., j - 1]
        out[..., k] = st["start"][k] + a
    return out


def readers(st, S):
    """場面ごとに読んだ人の数［回×場面］。S＝scenes_read の結果［回×人×(n+1)］"""
    R = S.shape[0]; T = st["total"]
    off = (np.arange(R, dtype=np.int64) * T)[:, None]
    out = np.zeros(R * T, np.int64)
    for k in range(S.shape[2]):
        out += np.bincount((S[:, :, k] + off).ravel(), minlength=R * T)
    return out.reshape(R, T)


def last_part(st, N):
    """場面ごとの表 N［回×場面］から、最後の場面の列だけを取り出す"""
    return N[:, st["start"][-1]:]


def scene_length(st, runs=RUNS, seed=FIELD_SEED):
    """1場面の話の量（字）［回×場面］"""
    return np.random.default_rng([seed, 1]).integers(LEN_LO, LEN_HI + 1, (runs, st["total"]))


def unread_formula(st, people=PEOPLE, q=0.5, last=True):
    """（式）誰にも読まれない場面の割合の期待値。2通りずつ、よく選ばれる道の割合 q（全部の選ぶ所で同じ）"""
    from math import comb
    s = []
    for m in ([st["mem"][-1]] if last else st["mem"]):
        d = len(m); s.append((2 ** d, sum(comb(d, i) * (1 - q ** (d - i) * (1 - q) ** i) ** people for i in range(d + 1))))
    return sum(b for _, b in s) / sum(a for a, _ in s)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    u = make_u(); g = {}
    st = {r: make_story(r) for r in ("tree", "merge", "key")}
    for r in st:
        g[f"{r}_scenes"] = st[r]["total"]; g[f"{r}_last"] = st[r]["sizes"][-1]
    g["u_first3"] = [float(z) for z in u[0, 0, :3]]
    for name, q in (("half", .5), ("six", .6), ("eight", .8)):
        C = choose(u, q)
        g[f"{name}_person1"] = "".join(str(int(z)) for z in C[0, 0, :N_CHOICE])
        g[f"{name}_option0_share"] = float((C[..., :N_CHOICE] == 0).mean())
        N = readers(st["tree"], scenes_read(st["tree"], C)); L = last_part(st["tree"], N)
        g[f"{name}_last_unread_run1"] = int((L[0] == 0).sum())
        g[f"{name}_last_unread_mean"] = float((L == 0).sum(1).mean())
        g[f"{name}_all_unread_mean"] = float((N == 0).sum(1).mean())
    for r in st:
        W = scene_length(st[r]); g[f"{r}_length_run1"] = int(W[0].sum()); g[f"{r}_length_mean"] = float(W.sum(1).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
