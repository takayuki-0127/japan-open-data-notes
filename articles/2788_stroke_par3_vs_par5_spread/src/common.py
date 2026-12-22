"""共通：フォント・保存先・企画166の共通の場（場の種2781）"""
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

# ---------------- 企画166 共通の場（場の種2781） ----------------
# 球を打って穴に入れる架空の競技。18の穴、選手60人（記号 P01〜P60）、1大会4日、1,000大会。
# 長さは架空の単位（m などにしない）。1打ごとに残りの距離を進め、穴に入るまでの打数を数える。
FIELD_SEED = 2781
N_HOLE, N_PLAYER, N_DAY, N_TOUR = 18, 60, 4, 1000
PARS = np.array([4, 4, 3, 5, 4, 4, 3, 4, 5, 4, 3, 4, 5, 4, 4, 3, 4, 5])   # 基準の打数（合計72）
DIST_RANGE = {3: (140, 200), 4: (330, 440), 5: (470, 550)}             # 基準ごとの穴の距離（一様、整数に四捨五入）
GREEN = 20.0        # 残り20以下は「転がす打」
NEAR = 2.0          # 残り2以下は「近く」（入る割合 p で入る）
NEAR_MISS = 0.5     # 近くから外したときの残り
HOLE_R = 0.1        # 転がす打以外の打の残りが0.1以下なら入った
SIG_PUTT = 0.10     # 転がす打の距離のばらつき（距離に対する割合、前後・左右とも）
MAX_STROKE = 15     # 1つの穴の打数がここに届いたら、入っていなくても15で終える（場ではまず起きない）
CAP_ADD = 3         # 上限の決まり：基準＋3まで
SKILL_L = (230.0, 5.0)                # 1打で進む距離 L＝230＋5a
SKILL_SIG = (0.07, -0.005, 0.03, 0.12) # 距離のばらつき σ＝0.07−0.005a（0.03〜0.12 に収める）
SKILL_P = (0.80, 0.02, 0.60, 0.95)     # 近くから入る割合 p＝0.80＋0.02a（0.60〜0.95）
SKILL_W = (0.03, -0.005, 0.005, 0.08)  # 打ちそこない w＝0.03−0.005a（0.005〜0.08）：進まず2打足す（打った1打と、足す1打）
AM_GROUP = np.arange(N_PLAYER) < 30    # 朝の組 P01〜P30、昼の組 P31〜P60（4日とも同じ。場面7 で使う）



def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def players_from(a):
    """腕前 a（並び）から選手の値を作る。返り値 dict：a・L・sig・p・w（どれも長さ＝人数）"""
    a = np.asarray(a, dtype=float)
    return {"a": a,
            "L": SKILL_L[0] + SKILL_L[1] * a,
            "sig": np.clip(SKILL_SIG[0] + SKILL_SIG[1] * a, SKILL_SIG[2], SKILL_SIG[3]),
            "p": np.clip(SKILL_P[0] + SKILL_P[1] * a, SKILL_P[2], SKILL_P[3]),
            "w": np.clip(SKILL_W[0] + SKILL_W[1] * a, SKILL_W[2], SKILL_W[3])}


def make_field(seed=FIELD_SEED):
    """場の穴と選手を作る。乱数の順：①穴1〜18の距離（一様、基準ごとの幅）②腕前 a を60人分（標準正規）。
    返り値 (holes dict：par・dist, players dict, rng)。rng はこのあと play() の打の乱数に使う"""
    rng = np.random.default_rng(seed)
    u = rng.random(N_HOLE)
    lo = np.array([DIST_RANGE[p][0] for p in PARS]); hi = np.array([DIST_RANGE[p][1] for p in PARS])
    dist = np.floor(lo + (hi - lo) * u + 0.5)
    a = rng.standard_normal(N_PLAYER)
    return {"par": PARS.copy(), "dist": dist}, players_from(a), rng


def play(holes, pl, n_tour, rng, days=N_DAY, sig_mul=1.0, p_mul=None):
    """打数を数える。返り値 int16 の配列（大会, 日, 選手, 穴）。上限なしの打数。
    1回の「打の段」ごとに、全部の（大会・日・選手・穴）について z1・z2（標準正規）・u（一様0〜1）を
    この順に引く（入り終わった所の分も引いて捨てる）。段は全部入るまでくり返す。
    残り r の打：
      r＞20（遠くの打）：u＜w なら打ちそこない（進まず2打足す）。そうでなければ狙い c＝min(r, L)、
         前後のずれ c×σ×z1・左右のずれ c×σ×z2、残り＝√((r−c−c σ z1)²＋(c σ z2)²)。残り≤0.1 なら入った。
      2＜r≤20（転がす打）：u＜p×(2/r)^1.5 なら入った。そうでなければ残り＝√((r σp z1)²＋(r σp z2)²)（σp＝0.10）。
      r≤2（近く）：u＜p なら入った。外したら残り0.5。
    sig_mul：σ に掛ける倍率。p_mul：p に掛ける倍率（スカラーか (日, 選手) の配列）"""
    P = len(pl["a"])
    shape = (n_tour, days, P, N_HOLE)
    r = np.broadcast_to(holes["dist"].astype(float), shape).copy()
    L = np.broadcast_to(pl["L"][None, None, :, None], shape)
    sig = np.broadcast_to((pl["sig"] * sig_mul)[None, None, :, None], shape)
    w = np.broadcast_to(pl["w"][None, None, :, None], shape)
    pm = np.ones((days, P)) if p_mul is None else np.broadcast_to(np.asarray(p_mul, dtype=float), (days, P))
    p = np.broadcast_to((pl["p"][None, :] * pm)[None, :, :, None], shape)
    strokes = np.zeros(shape, dtype=np.int16)
    done = np.zeros(shape, dtype=bool)
    while not done.all():
        z1 = rng.standard_normal(shape); z2 = rng.standard_normal(shape); u = rng.random(shape)
        act = ~done
        far = act & (r > GREEN); grn = act & (r > NEAR) & (r <= GREEN); near = act & (r <= NEAR)
        # 遠くの打
        miss = far & (u < w)
        hit = far & ~miss
        c = np.minimum(r, L)
        rf = np.sqrt((r - c - c * sig * z1) ** 2 + (c * sig * z2) ** 2)
        strokes[miss] += 2
        strokes[hit] += 1
        r = np.where(hit, rf, r)
        done |= hit & (rf <= HOLE_R)
        # 転がす打
        pin = grn & (u < p * (NEAR / np.where(grn, r, 1.0)) ** 1.5)
        rg = np.sqrt((r * SIG_PUTT * z1) ** 2 + (r * SIG_PUTT * z2) ** 2)
        strokes[grn] += 1
        r = np.where(grn & ~pin, rg, r)
        done |= pin
        # 近く
        nin = near & (u < p)
        strokes[near] += 1
        r = np.where(near & ~nin, NEAR_MISS, r)
        done |= nin
        # 打数の止め
        stop = ~done & (strokes >= MAX_STROKE)
        strokes[stop] = MAX_STROKE
        done |= stop
    return strokes


def cap(strokes, holes, add=CAP_ADD):
    """上限の決まり：1つの穴は基準＋add まで（超えたら基準＋add と記録）"""
    return np.minimum(strokes, (holes["par"] + add).astype(np.int16))


def simulate_field(seed=FIELD_SEED, n_tour=N_TOUR, sig_mul=1.0, p_mul=None):
    """共通の場：make_field のあと、同じ rng で play（1,000大会×4日×60人×18穴）。返り値 (holes, players, strokes)"""
    holes, pl, rng = make_field(seed)
    S = play(holes, pl, n_tour, rng, sig_mul=sig_mul, p_mul=p_mul)
    return holes, pl, S


def totals(S, days=None):
    """合計の打数（大会, 選手）。days：足す日の並び（0始まり）。None なら4日"""
    d = slice(None) if days is None else list(days)
    return S[:, d].sum(axis=(1, 3))


def rank_min(tot):
    """同じ合計は同じ順位（いちばん上の順位を分け合う。例：2人が3位なら次は5位）。tot：(大会, 選手)、小さいほど上"""
    tot = np.asarray(tot)
    return (tot[:, None, :] < tot[:, :, None]).sum(axis=2) + 1


def winner_countback(S, order):
    """1位の決め方。4日の合計がいちばん少ない選手のうち、order の区切りの打数の合計を順に比べて少ない方を上にする。
    order：(日, 穴の slice) の並び。全部同じなら記号の若い方。返り値：大会ごとの1位の選手番号（0始まり）"""
    tot = S.sum(axis=(1, 3)).astype(np.int64)
    key = [tot]
    for d, hs in order:
        key.append(S[:, d, :, hs].sum(axis=-1).astype(np.int64))
    n_t, P = tot.shape
    alive = tot == tot.min(axis=1, keepdims=True)
    for k in key[1:]:
        kk = np.where(alive, k, np.iinfo(np.int64).max)
        alive &= kk == kk.min(axis=1, keepdims=True)
    return alive.argmax(axis=1)


ORDER_LASTDAY = [(3, slice(None)), (2, slice(None)), (1, slice(None)), (0, slice(None))]   # 最後の日→3日目→2日目→1日目
ORDER_LAST9 = [(3, slice(9, 18)), (3, slice(12, 18)), (3, slice(15, 18)), (3, slice(17, 18))]  # 最後の日の後ろ9・6・3・1つの穴


def field_check():
    """共通の場の確かめの値（1,000大会、上限なし・上限ありの両方）"""
    holes, pl, S = simulate_field()
    C = cap(S, holes)
    par = holes["par"]
    over = S - par
    tot = S.sum(axis=(1, 3)); totc = C.sum(axis=(1, 3))
    rk = rank_min(tot); rkc = rank_min(totc)
    w9 = winner_countback(S, ORDER_LAST9)
    got = {
        "hole_dist": [int(x) for x in holes["dist"]],
        "skill_first3": [round_half_up(x, 4) for x in pl["a"][:3]],
        "skill_mean": round_half_up(pl["a"].mean(), 4),
        "t1_d1_p01_strokes": [int(x) for x in S[0, 0, 0]],
        "t1_d1_p01_total": int(S[0, 0, 0].sum()),
        "mean_round": round_half_up(S.sum(axis=3).mean(), 4),
        "sd_round": round_half_up(S.sum(axis=3).std(), 4),
        "mean_over_par_hole": round_half_up(over.mean(), 4),
        "share_under_par_pct": round_half_up((over < 0).mean() * 100, 4),
        "share_par_pct": round_half_up((over == 0).mean() * 100, 4),
        "share_over3_pct": round_half_up((over > CAP_ADD).mean() * 100, 4),
        "max_hole_strokes": int(S.max()),
        "mean_total4": round_half_up(tot.mean(), 4),
        "mean_total4_capped": round_half_up(totc.mean(), 4),
        "mean_winning_total": round_half_up(tot.min(axis=1).mean(), 4),
        "share_tied_first_pct": round_half_up(((rk == 1).sum(axis=1) > 1).mean() * 100, 4),
        "mean_rank_changed_by_cap": round_half_up((rk != rkc).sum(axis=1).mean(), 4),
        "winner_t1_to_t5_last9": [f"P{int(x) + 1:02d}" for x in w9[:5]],
    }
    return got


FIELD_EXPECTED = {              # field_check() の値（企画の詳しい決まり の「共通の場の確かめの値」）
    "hole_dist": [421, 431, 195, 520, 346, 431, 158, 351, 535, 354, 152, 364, 503, 399, 391, 156, 362, 541],
    "skill_first3": [-0.3707, 0.5158, -1.2741], "skill_mean": 0.2564,
    "t1_d1_p01_strokes": [5, 5, 3, 8, 4, 3, 4, 4, 6, 4, 4, 4, 4, 4, 5, 4, 4, 5], "t1_d1_p01_total": 80,
    "mean_round": 76.7272, "sd_round": 4.2288, "mean_over_par_hole": 0.2626, "share_under_par_pct": 14.2276,
    "share_par_pct": 58.0642, "share_over3_pct": 0.7018, "max_hole_strokes": 15, "mean_total4": 306.9087,
    "mean_total4_capped": 306.2362, "mean_winning_total": 283.336, "share_tied_first_pct": 10.3,
    "mean_rank_changed_by_cap": 35.766, "winner_t1_to_t5_last9": ["P32", "P32", "P41", "P41", "P46"],
}


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
