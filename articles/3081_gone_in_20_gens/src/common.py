"""共通：フォント・保存先・名の残り方の共通の場（場の種3081）"""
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


# ---------------- 共通の場（場の種3081） ----------------
# 架空の名500種を、1代ごとに伝える。1人が名を伝える数をでたらめに決め、伝わった人だけが次の代の人になる。
# 人の数が0になった名は途絶え、もう戻らない。どの名も、伝える数の決まりは同じ。
FIELD_SEED = 3081
RUNS = 2000                              # くり返し（始めの代からやり直す）
NAMES = 500                              # 始めの名の種類
START = 5                                # 始めの人数（1つの名あたり）。どの名も同じ
GENS = 20                                # 代の数（始めを0代目とする）
MEAN = 1.0                               # 1人が名を伝える数の平均
TOP = 10                                 # 上位の名の数
# 始めの人数がまちまちな場：1番の名が20人、2番が19人、…、10番が11人。残りの490種は10人から1人まで49種ずつ
MIXED = np.concatenate([np.arange(20, 10, -1), np.repeat(np.arange(10, 0, -1), 49)])

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_gen1_first10": [7, 9, 5, 7, 4, 7, 6, 7, 4, 2],
    "run1_gen20_first10": [31, 0, 0, 17, 0, 0, 3, 0, 0, 4],
    "run1_kinds_5_10_20": [397, 285, 179],
    "run1_people_5_10_20": [2482, 2300, 2446],
    "run1_top10_20": 20.5233,
    "kinds_5": 395.2785,
    "top10_5": 8.8564,
    "people_5": 2502.612,
    "kinds_10": 288.767,
    "top10_10": 12.9175,
    "people_10": 2505.2385,
    "kinds_20": 184.1425,
    "top10_20": 19.4703,
    "people_20": 2510.7675,
    "mixed_start_people": 2850,
    "mixed_run1_gen20_first10": [0, 9, 6, 21, 4, 10, 25, 4, 6, 0],
    "mixed_kinds_20": 190.862,
    "mixed_top10_20": 19.0482,
    "order_first3": [0.2133, 0.4215, 0.5592],
    "gone_1_5_20": [0.9124, 0.6324, 0.1599],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=2000):
    """回ごとの値の列 cols の平均から fn で出す値と、回を束にした引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def pass_on(g, n, mean=MEAN, var=None):
    """1代伝える。n は名ごとの人数、mean は1人が伝える数の平均、var はその分散（None なら平均と同じ）。
    同じ名の人の分をまとめて1度に引く（1人ずつ引いて足すのと同じ出方）"""
    if var is None or var == mean:
        return g.poisson(n * mean)
    r = mean ** 2 / (var - mean)                      # 1人ごとの伝えやすさのばらつきの形
    return g.poisson(g.standard_gamma(n * r) * (mean / r))


def make_field(seed=FIELD_SEED, k=0, start=START, gens=GENS, mean=MEAN, var=None, runs=RUNS, names=NAMES):
    """人数の動き［代×回×名］。0番が始めの代。乱数は種の並び [seed, k] から、代の順に引く"""
    g = np.random.default_rng([seed, k]); n = np.broadcast_to(np.asarray(start), (runs, names)).astype(np.int64)
    H = np.empty((gens + 1, runs, names), np.int32); H[0] = n
    for t in range(1, gens + 1):
        n = pass_on(g, n, mean, var); H[t] = n
    return H


def make_mixed(seed=FIELD_SEED, **kw):
    """始めの人数がまちまちな場（乱数は [seed, 1]）"""
    return make_field(seed, 1, start=MIXED, **kw)


def make_order(seed=FIELD_SEED, runs=RUNS, names=NAMES):
    """人数が並んだときの順を決める0〜1の値［回×名］。大きいほうを上にする（乱数は [seed, 2]）"""
    return np.random.default_rng([seed, 2]).random((runs, names))


# ---- 数え方（どれも回ごとの値。n は［回×名］の人数） ----
def count_kinds(n):
    """残る名の数（1人以上いる名）"""
    return (n > 0).sum(-1)


def top_share(n, k=TOP):
    """人数の多い順に k 種の名に集まる人の割合（%）。並んだ名のどれを入れても値は同じ"""
    return 100 * np.partition(n, -k, axis=-1)[..., -k:].sum(-1) / n.sum(-1)


def top_set(n, order, k=TOP):
    """上位 k 種に入る名か［回×名］。人数が並んだら order の大きいほうを入れる"""
    j = np.argpartition(n + order, -k, axis=-1)[..., -k:]
    s = np.zeros(n.shape, bool); np.put_along_axis(s, j, True, -1); return s


def leader_path(H, order):
    """いちばん人の多い名の番号［代×回］。今の1位が人数で抜かれたときだけ入れかえる（並んだだけなら入れかえない）。
    抜いた名が2つ以上並んだら order の大きいほうを1位にする"""
    r = np.arange(H.shape[1]); L = np.empty(H.shape[:2], np.int64); L[0] = (H[0] + order).argmax(1)
    for t in range(1, len(H)):
        beaten = H[t][r, L[t - 1]] < H[t].max(1); L[t] = np.where(beaten, (H[t] + order).argmax(1), L[t - 1])
    return L


# ---- 式 ----
def gone_by(gens=GENS, mean=MEAN, var=None):
    """式：1人で始まった名が t 代目までに途絶えている割合（t＝0〜gens）。始めが a 人ならこの a 乗"""
    q = np.zeros(gens + 1)
    for t in range(1, gens + 1):
        if var is None or var == mean:
            q[t] = np.exp(mean * (q[t - 1] - 1))
        else:
            r = mean ** 2 / (var - mean); q[t] = (1 + mean / r * (1 - q[t - 1])) ** (-r)
    return q


def field_check():
    """共通の場の確かめの値（丸める前）"""
    H, M, o = make_field(), make_mixed(), make_order(); g = {}
    g["run1_gen1_first10"] = [int(x) for x in H[1, 0, :10]]
    g["run1_gen20_first10"] = [int(x) for x in H[20, 0, :10]]
    g["run1_kinds_5_10_20"] = [int(count_kinds(H[t, 0])) for t in (5, 10, 20)]
    g["run1_people_5_10_20"] = [int(H[t, 0].sum()) for t in (5, 10, 20)]
    g["run1_top10_20"] = float(top_share(H[20, 0]))
    for t in (5, 10, 20):
        g["kinds_%d" % t] = float(count_kinds(H[t]).mean()); g["top10_%d" % t] = float(top_share(H[t]).mean())
        g["people_%d" % t] = float(H[t].sum(1).mean())
    g["mixed_start_people"] = int(MIXED.sum())
    g["mixed_run1_gen20_first10"] = [int(x) for x in M[20, 0, :10]]
    g["mixed_kinds_20"] = float(count_kinds(M[20]).mean()); g["mixed_top10_20"] = float(top_share(M[20]).mean())
    g["order_first3"] = [float(x) for x in o[0, :3]]
    g["gone_1_5_20"] = [float(gone_by()[-1] ** a) for a in (1, 5, 20)]
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
