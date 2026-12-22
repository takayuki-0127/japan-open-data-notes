"""共通：フォント・保存先・先祖の数の共通の場（場の種3045）"""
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


# ---------------- 共通の場（場の種3045） ----------------
# 架空の集まり。いまの代を0代前とし、1代さかのぼるごとに、下の代の1人ずつに、上の代から違う2人を親として決める。
# 人は番号だけ。親は「親2人」とだけ呼び、属性を置かない。代は重ならない（親は必ず1つ上の代の人）。
FIELD_SEED = 3045
RUNS = 1000                    # くり返し（系図を作る所から毎回やり直す）
SIZES = (200, 500, 1000)       # 集まりの人数（どの代も同じ）
MAIN = 1000                    # 主に使う人数
FOCUS = 10                     # 1人・2人の先祖を数えるときに見る、いまの代の人の数（番号0〜9。組は0と1、2と3、…の5組）
MAX_GEN = 200                  # さかのぼる代の上限（ここまでに必ず決まることを確かめる）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first3_parents": [129, 959, 994, 327, 459, 577],
    "run1000_last_parents": [264, 342],
    "n200_mean_gen5_8_10": [28.253, 108.7445, 147.2506],
    "n200_run1_first_split": [8, 17],
    "n200_first": 8.012,
    "n200_split": 16.263,
    "n200_at_split": 79.877,
    "n500_mean_gen5_8_10": [30.4028, 168.4704, 312.4417],
    "n500_run1_first_split": [9, 19],
    "n500_first": 9.513,
    "n500_split": 18.788,
    "n500_at_split": 79.7218,
    "n1000_mean_gen5_8_10": [31.1842, 204.1664, 488.7325],
    "n1000_run1_first_split": [10, 23],
    "n1000_first": 10.642,
    "n1000_split": 20.778,
    "n1000_at_split": 79.7001,
    "run1_person0to4_gen10": [499, 480, 461, 503, 487],
    "focus_mean_gen10": 488.6627,
    "focus_paths_gen10": 1024,
    "run1_person0_most": 9,
    "shared_gen10": 353.7572,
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


# ---- 系図を作る ----
def parents(t, n_child, n_par, seed=FIELD_SEED, runs=RUNS, now=None, how="even", x=None, extra=None):
    """(t−1) 代前の n_child 人の親2人の番号（t 代前の n_par 人のうち）［回×子×2］。親2人は必ず違う人
    how  even  だれも同じ割合で選ぶ
         block 上の代を同じ大きさの区切りに分ける。x＝(区切りの数, 決め方)。決め方が小数 m なら、親1人ごとに割合 m でほかの区切りから選ぶ。
               整数 w なら、親1人ごとに、輪に並べた区切りの −w〜+w の1つを同じ割合で選ぶ
         skew  上の代の1人ずつに、選ばれやすさ（平均1、右に長い形、形の値 x。小さいほど偏る）を代ごとに置き、それに比例して選ぶ
         pair  上の代を2人ずつの組に分け、子は1つの組を選んでその2人を親にする
    now は種に入れるいまの人数（既定は n_child）、extra は追加の乱数の種（既定は seed）"""
    now = n_child if now is None else now; u = np.random.default_rng([seed, now, t]).random((runs, n_child, 2))
    h = np.random.default_rng([seed if extra is None else extra, now, t, 1])
    if how == "even":
        a = (u[:, :, 0] * n_par).astype(np.int64); b = (a + 1 + (u[:, :, 1] * (n_par - 1)).astype(np.int64)) % n_par
    elif how == "pair":
        a = (u[:, :, 0] * (n_par // 2)).astype(np.int64) * 2; b = a + 1
    elif how == "block":
        m, rule = x; z = n_par // m; home = (np.arange(n_child) // (n_child // m))[None, :, None]; v = h.random((runs, n_child, 2))
        if isinstance(rule, int):
            block = (home + (v * (2 * rule + 1)).astype(np.int64) - rule) % m
        else:                                       # v が m より小さいとき、ほかの区切りの1つへ
            block = np.where(v < rule, (home + 1 + (v / max(rule, 1e-300) * (m - 1)).astype(np.int64)) % m, home)
        a = (u[:, :, 0] * z).astype(np.int64)
        b = np.where(block[:, :, 0] == block[:, :, 1], (a + 1 + (u[:, :, 1] * (z - 1)).astype(np.int64)) % z, (u[:, :, 1] * z).astype(np.int64))
        a, b = a + z * block[:, :, 0], b + z * block[:, :, 1]
    elif how == "skew":
        c = np.cumsum(h.standard_gamma(x, (runs, n_par)), 1); c /= c[:, -1:]; r = np.arange(runs)[:, None]; f = (c + r).ravel()
        pick = lambda q, i: np.minimum(np.searchsorted(f, q + i, side="right") - i * n_par, n_par - 1)
        a, b = pick(u[:, :, 0], r), pick(u[:, :, 1], r)
        while True:                                 # 同じ人が2回選ばれたら、2人目だけ引き直す
            i, j = np.nonzero(a == b)
            if len(i) == 0:
                break
            b[i, j] = pick(h.random(len(i)), i)
    return np.stack([a, b], 2)


def kept(t, n_child, q, seed, runs=RUNS, now=None, whole=False):
    """親子のつながりの記録が残るか［回×子×2］。どのつながりも別々に割合 q で残る。同じつながりは q を上げても残ったまま
    whole を True にすると、子1人ごとに、親2人とのつながりがそろって残るかそろって失われる"""
    v = np.random.default_rng([seed, n_child if now is None else now, t, 2]).random((runs, n_child, 2))
    return np.repeat(v[:, :, :1], 2, 2) < q if whole else v < q


def size_at(t, n, grow=0.0):
    """t 代前の人数。1代ごとに grow ずつ増えてきて、いま n 人（四捨五入）"""
    return int(np.floor(n / (1 + grow) ** t + 0.5))


# ---- 全員の子孫の表を持ってさかのぼる ----
def trace_all(n=MAIN, seed=FIELD_SEED, runs=RUNS, gens=None, chunk=100, **how):
    """上の代の1人ずつについて「いまのだれの先祖か」の表を作り、代ごとに数える。gens がなければ、全部の回で分かれ切るまでさかのぼる
    mean 1人の先祖の数（いまの n 人の平均）、full 全員の先祖の数、none だれの先祖でもない人の数［代×回］（0番は1代前）
    first 全員に共通の先祖が初めて現れる代、split 全員の先祖かだれの先祖でもないかに分かれ切る代、at_split そのときの全員の先祖の割合%"""
    w = (n + 63) // 64; D = np.zeros((runs, n, w), np.uint64); i = np.arange(n)
    D[:, i, i // 64] = np.left_shift(np.uint64(1), (i % 64).astype(np.uint64)); out = {"mean": [], "full": [], "none": []}; t = 0
    while t < (gens or MAX_GEN):
        t += 1; P = parents(t, n, n, seed, runs, **how); c = np.empty((runs, n), np.int64)
        for s in range(0, runs, chunk):
            q = P[s:s + chunk]; k = len(q); p = (q + n * np.arange(k)[:, None, None]).ravel(); o = np.argsort(p, kind="stable"); p = p[o]
            at = np.flatnonzero(np.r_[True, p[1:] != p[:-1]]); E = np.zeros((k * n, w), np.uint64)
            E[p[at]] = np.bitwise_or.reduceat(D[s:s + chunk].reshape(k * n, w)[o // 2], at, axis=0)
            D[s:s + chunk] = E.reshape(k, n, w); c[s:s + chunk] = np.bitwise_count(D[s:s + chunk]).sum(2, dtype=np.int64)
        out["mean"].append(c.sum(1) / n); out["full"].append((c == n).sum(1)); out["none"].append((c == 0).sum(1))
        if gens is None and (out["full"][-1] + out["none"][-1] == n).all():
            break
    out = {k: np.array(v) for k, v in out.items()}; hit = out["full"] > 0; done = out["full"] + out["none"] == n
    out["first"] = np.where(hit.any(0), hit.argmax(0) + 1, -1); out["split"] = np.where(done.any(0), done.argmax(0) + 1, -1)     # −1 はそこまでに現れない
    out["at_split"] = 100 * out["full"][np.maximum(out["split"], 1) - 1, np.arange(runs)] / n
    return out


# ---- 決めた10人から枝をさかのぼる ----
def trace_focus(n=MAIN, gens=10, seed=FIELD_SEED, runs=RUNS, focus=FOCUS, grow=0.0, q=None, rec_seed=None, whole=False, chunk=100, **how):
    """代ごとに (代, 出てくる回数, 記録でたどれる回数) を返す。どちらも［回×見る人×上の代の人］。0 なら先祖でない（たどれない）
    q は記録が残る割合（None なら記録は全部残り、3つ目は None）"""
    C = np.zeros((runs, focus, n), np.int32); C[:, np.arange(focus), np.arange(focus)] = 1; R = C.copy() if q is not None else None
    for t in range(1, gens + 1):
        a, b = size_at(t - 1, n, grow), size_at(t, n, grow); P = parents(t, a, b, seed, runs, now=n, **how)
        K = kept(t, a, q, rec_seed, runs, n, whole) if q is not None else None

        def up(X, mask):
            Y = np.zeros((runs, focus, b), np.int32)
            for s in range(0, runs, chunk):
                p = P[s:s + chunk]; k = len(p); base = (np.arange(k * focus) * b).reshape(k, focus, 1)
                for j in (0, 1):
                    v = X[s:s + chunk] if mask is None else X[s:s + chunk] * mask[s:s + chunk, None, :, j]; i = np.nonzero(v)
                    Y[s:s + chunk] += np.bincount((base[i[0], i[1], 0] + p[i[0], i[2], j]), v[i], k * focus * b).reshape(k, focus, b).astype(np.int32)
            return Y
        C = up(C, None); R = up(R, K) if q is not None else None
        yield t, C, R


# ---- 数え方 ----
def count_ancestors(C):
    """1人の先祖の数（同じ人は1回だけ数える）［回×見る人］"""
    return (C > 0).sum(2)


def shared(C):
    """2人（0と1、2と3、…）の両方の先祖である人の数［回×組］"""
    return ((C[:, 0::2] > 0) & (C[:, 1::2] > 0)).sum(2)


def first_shared(n=MAIN, gens=30, **kw):
    """2人に共通の先祖が初めて現れる代［回×組］。gens までに現れなければ −1。q を渡すと (本当の代, 記録で見つかる代)"""
    a = b = None
    for t, C, R in trace_focus(n, gens, **kw):
        s = shared(C) > 0; a = np.full(s.shape, -1) if a is None else a; a[(a < 0) & s] = t
        if R is not None:
            s = shared(R) > 0; b = np.full(s.shape, -1) if b is None else b; b[(b < 0) & s] = t
        if (a > 0).all() and (R is None or (b > 0).all()):
            break
    return a if b is None else (a, b)


def expect_ancestors(n, gens, grow=0.0):
    """式（1代ごとの重なりの近似）：上の代の人数 M、下の代の先祖 a 人のとき、M×(1−(1−2÷M)^a)。1〜gens 代前"""
    a, r = 1.0, []
    for t in range(1, gens + 1):
        m = size_at(t, n, grow); a = m * (1 - (1 - 2 / m) ** a); r.append(a)
    return r


def field_check():
    """共通の場の確かめの値（丸める前）"""
    g = {}; P = parents(1, 1000, 1000)
    g["run1_first3_parents"] = [int(z) for z in P[0, :3].ravel()]; g["run1000_last_parents"] = [int(z) for z in P[-1, -1]]
    for n in SIZES:
        r = trace_all(n, gens=None); s = "n%d_" % n
        g[s + "mean_gen5_8_10"] = [float(r["mean"][t - 1].mean()) for t in (5, 8, 10)]
        g[s + "run1_first_split"] = [int(r["first"][0]), int(r["split"][0])]
        g[s + "first"] = float(r["first"].mean()); g[s + "split"] = float(r["split"].mean()); g[s + "at_split"] = float(r["at_split"].mean())
    for t, C, _ in trace_focus():
        pass
    a = count_ancestors(C); g["run1_person0to4_gen10"] = [int(z) for z in a[0, :5]]; g["focus_mean_gen10"] = float(a.mean())
    g["focus_paths_gen10"] = int(C[0, 0].sum()); g["run1_person0_most"] = int(C[0, 0].max()); g["shared_gen10"] = float(shared(C).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
