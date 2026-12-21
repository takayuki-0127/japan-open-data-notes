"""共通：フォント・保存先・企画143の共通の場（場の種2505）"""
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

# ---------------- 企画143 共通の場（場の種2505） ----------------
# 架空の箱庭の生き物。見た目の特徴4つ（色・模様・形・つの）。どの特徴も、親から子へ伝わる2つ組の印で決まる。
# 印は番号で持つ（0 が強く出る印、k−1 がいちばん弱く出る印）。見た目は2つのうち強い方（番号の小さい方）で決まる。
# 珍しい特徴＝いちばん弱く出る印が2つそろったときだけ出る見た目。作成者は1匹ずつの隠れた印の組を持つ。
FIELD_SEED = 2505
RUNS = 10000                   # 遊ぶ人（くり返し）10,000回
TRAITS = ("色", "模様", "形", "つの")
N_TRAITS = 4
P_WEAK = 0.25                  # 野生の生き物で、1つの印が弱く出る印である割合（珍しい特徴は 0.25²＝16匹に1匹）
N_KEEP = 40                    # 手もとに置く数（1代ごとに40匹を20組にして掛け合わせる）
KIDS = 4                       # 1回の掛け合わせで生まれる子
K_MAX = 300                    # 打ち切りの代の数
RULES = ("look", "infer", "random")   # 見た目で選ぶ／子の出方から見抜いて選ぶ／でたらめに組む
RULE_JP = {"look": "見た目で選ぶ", "infer": "見抜いて選ぶ", "random": "でたらめに組む"}

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_143.md の「共通の場の確かめの値」）
    "pool_run1_first3": [[[0, 0], [1, 0], [0, 0], [0, 0]], [[1, 0], [1, 1], [1, 0], [0, 0]], [[0, 0], [1, 0], [1, 0], [1, 0]]],
    "weak_share": 0.25022, "rare_share_by_trait": [0.06243, 0.06296, 0.06263, 0.06297], "start_rare_count_run1": [2, 5, 1, 0],
    "look": {"first5": [5, 2, 5, 0, 4], "reached": 0.9256, "never": 0.0744, "capped": 0.0, "median_all": 5.0, "mean_reached": 5.603, "q90_reached": 8.0},
    "infer": {"first5": [4, 4, 6, 0, 4], "reached": 0.9841, "never": 0.0159, "capped": 0.0, "median_all": 5.0, "mean_reached": 4.745, "q90_reached": 6.0},
    "random": {"first5": [6, 6, 8, 0, 5], "reached": 0.9516, "never": 0.0484, "capped": 0.0, "median_all": 7.0, "mean_reached": 7.494, "q90_reached": 10.0},
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_freqs(p_weak=P_WEAK, k_types=None):
    """特徴ごとの印の割合（野生）。既定は2種（強い 1−p・弱い p）。k_types={特徴の番号: k} の特徴は k 種を等しい割合 1/k"""
    fr = [np.array([1 - p_weak, p_weak]) for _ in range(N_TRAITS)]
    for t, k in (k_types or {}).items():
        fr[t] = np.full(k, 1.0 / k)
    return fr


def wild(u, freqs):
    """一様乱数 u（…, N_TRAITS, 2）から野生の印の組を作る（印の番号＝累積の割合が初めて u を超える種類）"""
    g = np.empty(u.shape, np.int8)
    for t in range(N_TRAITS):
        g[..., t, :] = np.searchsorted(np.cumsum(freqs[t])[:-1], u[..., t, :], side="right")
    return g


def weakest(freqs):
    return np.array([len(f) - 1 for f in freqs], np.int8)


def is_rare(g, freqs):
    """珍しい特徴が出ているか（いちばん弱い印が2つそろう）。g（…, N_TRAITS, 2）→（…, N_TRAITS）"""
    return (g == weakest(freqs)[:, None]).all(-1)


def cross(GA, GB, uk, um=None, mut=0.0, freqs=None, link_r=None):
    """掛け合わせ：子は特徴ごとに、親Aの2つの印から1つ（uk[...,0]<0.5 なら1つ目）、親Bから1つ（uk[...,1]<0.5 なら1つ目）を受け取る。
    link_r を与えると、色（0）と模様（1）が同じ組で伝わる：模様は色と同じ側を受け取り、uk[...,1,j]<link_r のときだけ反対側（入れかわり）。
    mut>0 なら、受け取った印が強い印（0）のとき um<mut でいちばん弱い印に変わる（ゲームの中の突然の変わり）"""
    ca = (uk[..., 0] < 0.5).astype(np.intp)
    cb = (uk[..., 1] < 0.5).astype(np.intp)
    if link_r is not None:
        ca[..., 1] = np.where(uk[..., 1, 0] < link_r, 1 - ca[..., 0], ca[..., 0])
        cb[..., 1] = np.where(uk[..., 1, 1] < link_r, 1 - cb[..., 0], cb[..., 0])
    a1 = np.take_along_axis(GA, (1 - ca)[..., None], -1)[..., 0]   # ca=1 → 1つ目（列0）
    a2 = np.take_along_axis(GB, (1 - cb)[..., None], -1)[..., 0]
    kid = np.stack([a1, a2], -1).astype(np.int8)
    if mut > 0:
        w = weakest(freqs if freqs is not None else make_freqs())[:, None]
        kid = np.where((kid == 0) & (um < mut), w, kid).astype(np.int8)
    return kid


def _score(rule, rare, info, goal, w):
    if rule == "look":
        return (2.0 * rare[..., goal] * w).sum(-1)
    if rule == "infer":
        return (info[..., goal] * w).sum(-1)
    return np.zeros(rare.shape[:-1])


def breed(rule="look", runs=RUNS, seed=FIELD_SEED, goal=(0, 1, 2, 3), n=N_KEEP, kids=KIDS, k_max=K_MAX,
          p_weak=P_WEAK, k_types=None, mut=0.0, start=None, order="both", keep_rule=None, record=False):
    """育てて選ぶゲーム（共通の場）。1代＝手もとの n 匹を n/2 組にして掛け合わせ（1組 kids 匹）、生まれた子から n 匹を残す（親は残らない）。
    乱数（np.random.default_rng(seed)）の引く順番：
      始め：u0（runs, n, 4, 2）→ 野生の印（wild）。start=(runs,n,4,2) の配列を与えても u0 は引く
      1代ごと（まだ終わっていない回が1つでもあれば、全 runs 分を、終わった回の分も引く）：① up（runs, n）組の決め方 ② uk（runs, n/2×kids, 4, 2）受け取る印
        ③ um（同じ形）突然の変わり ④ ue（runs, n/2×kids）残す子の決め方
    組の決め方：「点数＋up×0.001」の大きい順に並べ（同点はでたらめの順になる）、1と2、3と4…を組にする。
      look＝見た目（狙う特徴の珍しい見た目が出ていれば2点）、infer＝見抜き（出ている2点、親のどちらかが出ている1点、
      同じ組のきょうだいに出た子がいる2/3点、ほか0点）、random＝点数0（up だけで決まる＝でたらめ）
    残す子：look・infer は同じ点数の高い順（＋ue×0.001）に n 匹。random は見た目（look）で残す（keep_rule で変えられる）
    order="one_by_one"（狙う特徴2つのとき）：手もとに1つ目の珍しい見た目がまだなければ重み(1,0)、あれば(2,1)
    返り値 dict：gen（狙った特徴が全部珍しい子が初めて生まれた代。始めの n 匹にいれば0。狙う特徴のいちばん弱い印が手もとから
      消えたら inf（そろわない）。k_max まで届かなければ nan）、lost_gen（消えた代）"""
    rng = np.random.default_rng(seed)
    fr = make_freqs(p_weak, k_types)
    goal = list(goal)
    npair = n // 2; nk = npair * kids
    u0 = rng.random((runs, n, N_TRAITS, 2))
    g = wild(u0, fr) if start is None else np.asarray(start, np.int8).copy()
    rare = is_rare(g, fr)
    info = np.where(rare, 2.0, 0.0)
    gen = np.full(runs, np.nan); lost_gen = np.full(runs, np.nan)
    hit0 = rare[:, :, goal].all(-1).any(-1)
    gen[hit0] = 0
    act = np.where(~hit0)[0]; g = g[act]; info = info[act]
    wk = weakest(fr)
    pr = "random" if rule == "random" else rule
    kr = keep_rule or ("look" if rule == "random" else rule)
    rec = []
    for t in range(1, k_max + 1):
        if len(act) == 0:
            break
        UP = rng.random((runs, n)); UK = rng.random((runs, nk, N_TRAITS, 2))
        UM = rng.random((runs, nk, N_TRAITS, 2)); UE = rng.random((runs, nk))
        m = len(act); ar = np.arange(m)[:, None]
        rare = is_rare(g, fr)
        w = np.ones((m, len(goal)))
        if order == "one_by_one":
            have1 = rare[:, :, goal[0]].any(-1)
            w = np.where(have1[:, None], np.array([2.0, 1.0]), np.array([1.0, 0.0]))
        sc = _score(pr, rare, info, goal, w[:, None, :])
        o = np.argsort(-(sc + UP[act] * 1e-3), axis=1, kind="stable")
        pa = np.repeat(o[:, 0::2], kids, 1); pb = np.repeat(o[:, 1::2], kids, 1)
        kid = cross(g[ar, pa], g[ar, pb], UK[act], UM[act], mut, fr)
        kr_ = is_rare(kid, fr)
        hit = kr_[:, :, goal].all(-1).any(-1)
        prare = np.take_along_axis(rare, pa[..., None], 1) | np.take_along_axis(rare, pb[..., None], 1)
        sib = kr_.reshape(m, npair, kids, N_TRAITS).any(2)
        sib = np.repeat(sib, kids, 1)
        kinfo = np.where(kr_, 2.0, np.where(prare, 1.0, np.where(sib, 2.0 / 3.0, 0.0)))
        w2 = w
        if order == "one_by_one":
            have1 = have1 | kr_[:, :, goal[0]].any(-1)
            w2 = np.where(have1[:, None], np.array([2.0, 1.0]), np.array([1.0, 0.0]))
        ks = _score(kr, kr_, kinfo, goal, w2[:, None, :])
        o2 = np.argsort(-(ks + UE[act] * 1e-3), axis=1, kind="stable")[:, :n]
        g = np.take_along_axis(kid, o2[:, :, None, None], 1)
        info = np.take_along_axis(kinfo, o2[:, :, None], 1)
        if record:
            rec.append(dict(gen=t, active=m, kid_rare=kr_[:, :, goal].mean(axis=(0, 1)).tolist()))
        if mut == 0:
            lost = ~(g[:, :, goal, :] == wk[goal][None, None, :, None]).any(axis=(1, 3)).all(-1)
        else:
            lost = np.zeros(m, bool)
        gen[act[hit]] = t
        lg = ~hit & lost
        gen[act[lg]] = np.inf; lost_gen[act[lg]] = t
        keep = ~hit & ~lost
        act = act[keep]; g = g[keep]; info = info[keep]
    out = dict(gen=gen, lost_gen=lost_gen)
    if record:
        out["record"] = rec
    return out


def summarize(gen):
    """代の数のまとめ（inf＝そろわない、nan＝打ち切り）。中央値は inf を含めた全回の q_inv"""
    gen = np.asarray(gen, float)
    ok = np.isfinite(gen)
    return dict(reached=float(ok.mean()), never=float(np.isinf(gen).mean()), capped=float(np.isnan(gen).mean()),
                median_all=float(q_inv(np.where(np.isnan(gen), np.inf, gen), 0.5)),
                mean_reached=float(gen[ok].mean()) if ok.any() else float("nan"),
                median_reached=float(q_inv(gen[ok], 0.5)) if ok.any() else float("nan"),
                q90_reached=float(q_inv(gen[ok], 0.9)) if ok.any() else float("nan"))


def start_pool(seed=FIELD_SEED, runs=RUNS, n=N_KEEP, p_weak=P_WEAK):
    """共通の場の始めの手もと（breed の u0 と同じ乱数で作る）"""
    rng = np.random.default_rng(seed)
    return wild(rng.random((runs, n, N_TRAITS, 2)), make_freqs(p_weak))


# ---------- 式 ----------
def p_at_least_one(p, k):
    """k 匹のうち少なくとも1匹に出る割合 1−(1−p)^k"""
    return 1 - (1 - p) ** k


def p_linked_both(r):
    """色と模様が同じ組で伝わり、両親とも（強・強）／（弱・弱）の組を持つとき、両方珍しい子の割合 ((1−r)/2)²"""
    return ((1 - r) / 2) ** 2


def carrier_given_strong(p):
    """野生で見た目が強い特徴のとき、弱い印を隠し持つ割合 2p(1−p)/(1−p²)"""
    return 2 * p * (1 - p) / (1 - p ** 2)


def posterior_carrier(n, prior=2 / 3, q_strong=0.5):
    """子 n 匹が全部強い見た目だったときに、親が弱い印を隠し持つ見込み。q_strong＝隠し持つときに子が強い見た目になる割合"""
    a = prior * q_strong ** n
    return a / (a + (1 - prior))


def field_check():
    """共通の場の確かめの値（既定：見た目で選ぶ、4つの特徴、40匹・1組4匹、10,000回）"""
    pool = start_pool()
    fr = make_freqs()
    r0 = is_rare(pool, fr)
    got = {
        "pool_run1_first3": [pool[0, i].tolist() for i in range(3)],
        "weak_share": round_half_up((pool == 1).mean(), 5),
        "rare_share_by_trait": [round_half_up(v, 5) for v in r0.mean(axis=(0, 1))],
        "start_rare_count_run1": [int(v) for v in r0[0].sum(0)],
    }
    res = {}
    for rule in RULES:
        gen = breed(rule)["gen"]
        s = summarize(gen)
        res[rule] = gen
        got[rule] = dict(first5=[(int(v) if np.isfinite(v) else str(v)) for v in gen[:5]],
                         reached=round_half_up(s["reached"], 4), never=round_half_up(s["never"], 4),
                         capped=round_half_up(s["capped"], 4), median_all=s["median_all"],
                         mean_reached=round_half_up(s["mean_reached"], 3),
                         q90_reached=s["q90_reached"])
    return got



if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
