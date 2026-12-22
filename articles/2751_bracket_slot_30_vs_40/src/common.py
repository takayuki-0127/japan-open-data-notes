"""共通：フォント・保存先・企画163の共通の場（場の種2745）"""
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


# ---------------- 企画163 共通の場（場の種2745） ----------------
# 架空の盤のゲームの大会。参加者は記号（P001〜）、台（コート）に1試合ずつ載せる。時間は分、大会の始まりを0分とする。
# 1試合の長さ＝平均25分の右に長い分布（ふつうの試合は山の形、5%の長引く試合はふつうの2倍）。
FIELD_SEED = 2745
N_TOUR = 1000                   # 大会 1,000回
WIDTH = 256                     # 1大会ごとに z・u を256ずつ引く（64人の勝ち抜きは最初の63、128人の予選は最初の192を使う）
MEAN_MIN = 25.0                 # 1試合の平均 25分
SIGMA = 0.25                    # ふつうの試合の長さの対数の振れ
LONG_P, LONG_K = 0.05, 2.0      # 長引く試合 5%、長さはふつうの2倍
N_PLAYERS, BOARDS = 64, 8       # 既定：64人の勝ち抜き・台8つ
MODES = ("round", "free", "slot")   # 回ごとにそろえる／空いた台から／時刻を決めて呼ぶ

FIELD_EXPECTED = {             # field_check() の値（企画の詳しい決まり の「共通の場の確かめの値」）
    "z_t1_first3": [-0.2677, -0.8583, 1.7933], "u_t1_first3": [0.6747, 0.624, 0.482],
    "dur_t1_first5": [21.5832, 18.6206, 36.1317, 26.0542, 16.1913], "long_n_63x1000": 3302,
    "dur_mean_63x1000": 25.0748, "dur_sd_63x1000": 8.4732, "dur_sd_formula": 8.305, "dur_median_63x1000": 23.4798,
    "dur_max_63x1000": 106.0383, "t1_finish": 352.1691,
    "t1_round_ends": [172.316, 250.9389, 277.9255, 305.9783, 332.1114, 352.1691],
    "finish_mean": 310.8821, "finish_sd": 25.7086, "finish_q10_q90": [279.735, 344.5637],
    "round_len_mean": [117.4232, 66.5524, 39.0133, 33.7402, 29.2453, 24.9077],
    "idle_share_mean_pct": 36.211, "waves_64_8": 10,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 場：乱数と1試合の長さ ----
def make_field(seed=FIELD_SEED, n=N_TOUR, width=WIDTH):
    """乱数を引く順番：① z＝標準正規 n×width（大会1の試合1〜256、大会2の…の順）、② u＝一様0〜1 n×width。この2つだけ。"""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, width))
    U = rng.random((n, width))
    return {"Z": Z, "U": U}


def durations(F, sigma=SIGMA, long_p=LONG_P, long_k=LONG_K, mean=MEAN_MIN, cols=None):
    """1試合の長さ（分）＝ mean × exp(σz − σ²/2) × M ÷ (1−p＋p×K)。M＝K（u＜p のとき、長引く試合）、ほかは1。
    exp(σz−σ²/2) の平均は1、M÷(1−p＋pK) の平均も1 なので、長さの平均は mean（作りどおり）。"""
    Z, U = F["Z"], F["U"]
    if cols is not None:
        Z, U = Z[:, :cols], U[:, :cols]
    m = np.where(U < long_p, long_k, 1.0) / (1 - long_p + long_p * long_k)
    return mean * np.exp(sigma * Z - sigma ** 2 / 2) * m


def dur_sd(sigma=SIGMA, long_p=LONG_P, long_k=LONG_K, mean=MEAN_MIN):
    """長さの標準偏差（式どおり）：mean×√(exp(σ²)×E[M²]−1)"""
    em2 = (1 - long_p + long_p * long_k ** 2) / (1 - long_p + long_p * long_k) ** 2
    return mean * np.sqrt(np.exp(sigma ** 2) * em2 - 1)


def sigma_for_sd(factor, sigma=SIGMA, long_p=LONG_P, long_k=LONG_K):
    """平均を変えずに長さの標準偏差を factor 倍にする σ（長引く試合の割合・倍率は変えない。式で解く）"""
    em2 = (1 - long_p + long_p * long_k ** 2) / (1 - long_p + long_p * long_k) ** 2
    var = np.exp(sigma ** 2) * em2 - 1
    return float(np.sqrt(np.log((factor ** 2 * var + 1) / em2)))


# ---- 勝ち抜きの形 ----
def ko_structure(n_players=N_PLAYERS):
    """勝ち抜き（n は2の累乗）の試合の番号・回・前の試合。1回戦は試合0〜n/2−1（試合 j は P(2j+1) と P(2j+2)）、
    2回戦はその次の番号…。回 r の試合 k の前の試合は、回 r−1 の試合 2k と 2k+1。勝った人は記号の小さい側とする（時刻だけ数えるので誰が勝つかは使わない）。"""
    rounds, feed, rnd = [], [], []
    start, n, r = 0, n_players // 2, 0
    prev = None
    while n >= 1:
        ids = list(range(start, start + n))
        rounds.append(ids)
        for k, m in enumerate(ids):
            rnd.append(r)
            feed.append((-1, -1) if prev is None else (prev[2 * k], prev[2 * k + 1]))
        prev = ids; start += n; n //= 2; r += 1
    return {"rounds": rounds, "feed": np.array(feed), "rnd": np.array(rnd), "M": start}


def waves(n_players=N_PLAYERS, boards=BOARDS):
    """回ごとの「波」の数の合計：Σ ceil(回の試合の数÷台の数)（64人・台8つなら 4＋2＋1＋1＋1＋1＝10）"""
    st = ko_structure(n_players)
    return int(sum(-(-len(r) // boards) for r in st["rounds"]))


def run_ko(D, boards=BOARDS, mode="round", turnover=0.0, rest=0.0, slot=None, static_r1=False, n_players=N_PLAYERS):
    """勝ち抜きの進行。D：大会×試合の長さ（列は試合の番号、最初の n−1 列を使う）。
    mode="round"：回ごとにそろえる。回 r の試合は、回 r−1 の全部が終わった時刻（回の境）から、空いた台に試合の番号順に載せる。
    mode="free"：空いた台から次を始める。いちばん早く空く台（同じなら台の番号の小さい方）に、始められる試合のうち
        始められる時刻（前の2試合の終わり＋rest）のいちばん早いもの（同じなら試合の番号の小さい方）を載せる。
    mode="slot"：時刻を決めて呼ぶ。回 r の試合 k は、枠 (回 r の最初の枠)＋k÷台 の時刻（枠の番号×slot 分）に、台 k%台 で呼ぶ。
        始まり＝max(呼ぶ時刻, その台の前の試合の終わり, 前の2試合の終わり＋rest)。
    turnover：台の片付けと呼び出し（分）。台が空き、試合を始められるようになってから turnover 分後に始める（どの試合も、1回戦の最初も）。
    rest：同じ人が続けて出ない休み（分）。前の試合の終わりから rest 分たつまで次の試合を始めない。
    static_r1：1回戦だけ、台 b に試合 b, b+台, b+2台, …を初めから割り当てて順に流す（2回戦以降は mode のとおり）。
    返り値 dict：start・end・board（大会×試合）、st（勝ち抜きの形）、sched（slot のときの呼ぶ時刻）"""
    st = ko_structure(n_players)
    M = st["M"]; feed = st["feed"]; rnd = st["rnd"]
    D = np.asarray(D)[:, :M]
    T = D.shape[0]
    S = np.zeros((T, M)); E = np.zeros((T, M)); B = np.zeros((T, M), dtype=np.int64)
    sched = None
    if mode == "slot":
        sched = np.zeros(M); bd = np.zeros(M, dtype=np.int64); base = 0
        for ids in st["rounds"]:
            for k, m in enumerate(ids):
                sched[m] = (base + k // boards) * slot; bd[m] = k % boards
            base += -(-len(ids) // boards)
        order = np.lexsort((bd, sched))
        for t in range(T):
            free = np.zeros(boards); d = D[t]
            for m in order:
                f1, f2 = feed[m]
                ready = 0.0 if f1 < 0 else max(E[t, f1], E[t, f2]) + rest
                s = max(sched[m], free[bd[m]], ready) + turnover
                S[t, m] = s; E[t, m] = s + d[m]; B[t, m] = bd[m]; free[bd[m]] = E[t, m]
        return {"start": S, "end": E, "board": B, "st": st, "sched": sched}
    r1 = st["rounds"][0]
    for t in range(T):
        d = D[t]
        free = np.zeros(boards)
        done_round_end = 0.0
        scheduled = np.zeros(M, dtype=bool)
        if static_r1:
            for b in range(boards):
                tb = 0.0
                for m in r1[b::boards]:
                    s = tb + turnover; S[t, m] = s; E[t, m] = s + d[m]; B[t, m] = b; tb = E[t, m]
                    scheduled[m] = True
                free[b] = tb
        n_left = M - int(scheduled.sum())
        cur_round = 1 if static_r1 else 0
        while n_left > 0:
            b = int(np.argmin(free)); tb = free[b]
            # 始められる試合（前の2試合が載っている）と、その始められる時刻
            best, best_ready = -1, np.inf
            if mode == "round":
                ids = st["rounds"][cur_round]
                if all(scheduled[i] for i in ids):
                    cur_round += 1; continue
                barrier = 0.0 if cur_round == 0 else E[t, st["rounds"][cur_round - 1]].max()
                for m in ids:
                    if scheduled[m]:
                        continue
                    f1, f2 = feed[m]
                    ready = barrier if f1 < 0 else max(barrier, E[t, f1] + rest, E[t, f2] + rest)
                    if ready < best_ready - 1e-12:
                        best, best_ready = m, ready
            else:
                for m in range(M):
                    if scheduled[m]:
                        continue
                    f1, f2 = feed[m]
                    if f1 >= 0 and not (scheduled[f1] and scheduled[f2]):
                        continue
                    ready = 0.0 if f1 < 0 else max(E[t, f1], E[t, f2]) + rest
                    if ready < best_ready - 1e-12:
                        best, best_ready = m, ready
            m = best
            s = max(tb, best_ready) + turnover
            S[t, m] = s; E[t, m] = s + d[m]; B[t, m] = b; free[b] = E[t, m]
            scheduled[m] = True; n_left -= 1
    return {"start": S, "end": E, "board": B, "st": st, "sched": sched}


def finish(R):
    """大会が終わる時刻（大会ごと）＝いちばん遅い試合の終わり"""
    return R["end"].max(axis=1)


def round_ends(R):
    """回ごとの終わる時刻（大会×回）"""
    return np.stack([R["end"][:, ids].max(axis=1) for ids in R["st"]["rounds"]], axis=1)


def idle_share(R, D, boards=BOARDS):
    """台が空いて待っている時間の割合（大会ごと）＝1−試合の長さの合計÷(台の数×終わる時刻)"""
    M = R["st"]["M"]
    return 1 - np.asarray(D)[:, :M].sum(axis=1) / (boards * finish(R))


# ---- 4人ずつの組の総当たり（予選） ----
GROUP_PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))   # 組の6試合の順（2試合ずつが同じ「組の回」）


def run_groups(D, n_players=128, group_size=4, boards=16, per_group=1, turnover=0.0):
    """予選：n 人を4人ずつの組（組 g は P(4g+1)〜P(4g+4)）に分け、組の6試合を流す。D の列 6g〜6g+5 が組 g の6試合（上の順）。
    per_group=1：台1つが組を1つずつ受け持ち、6試合を上の順に続けて流す。組が終わったら次の組（組の番号順）を受け持つ。
    per_group=2：台2つを1組にし（台0と1、2と3、…）、組の回ごとに2試合を同時に始め、2試合とも終わったら次の組の回へ。
    台（または台の組）は、いちばん早く空いたもの（同じなら番号の小さい方）が次の組を受け持つ。
    返り値：予選の終わる時刻（大会ごと）、組ごとの終わる時刻（大会×組）"""
    G = n_players // group_size
    D = np.asarray(D)[:, :6 * G]
    T = D.shape[0]
    units = boards // per_group
    gend = np.zeros((T, G))
    for t in range(T):
        free = np.zeros(units)
        for g in range(G):
            u = int(np.argmin(free)); tt = free[u]
            d = D[t, 6 * g:6 * g + 6]
            if per_group == 1:
                tt = tt + (d + turnover).sum()
            else:
                for k in range(3):
                    tt = tt + turnover + max(d[2 * k], d[2 * k + 1])
            free[u] = tt; gend[t, g] = tt
    return gend.max(axis=1), gend


def field_check(F=None):
    """共通の場の確かめの値（64人の勝ち抜き・台8つ・回ごとにそろえる、1,000大会）"""
    F = make_field() if F is None else F
    D = durations(F)
    D63 = D[:, :63]
    R = run_ko(D, mode="round")
    fin = finish(R)
    re = round_ends(R)
    got = {
        "z_t1_first3": [round_half_up(x, 4) for x in F["Z"][0, :3]],
        "u_t1_first3": [round_half_up(x, 4) for x in F["U"][0, :3]],
        "dur_t1_first5": [round_half_up(x, 4) for x in D[0, :5]],
        "long_n_63x1000": int((F["U"][:, :63] < LONG_P).sum()),
        "dur_mean_63x1000": round_half_up(D63.mean(), 4),
        "dur_sd_63x1000": round_half_up(D63.std(), 4),
        "dur_sd_formula": round_half_up(dur_sd(), 4),
        "dur_median_63x1000": round_half_up(np.median(D63), 4),
        "dur_max_63x1000": round_half_up(D63.max(), 4),
        "t1_finish": round_half_up(fin[0], 4),
        "t1_round_ends": [round_half_up(x, 4) for x in re[0]],
        "finish_mean": round_half_up(fin.mean(), 4),
        "finish_sd": round_half_up(fin.std(), 4),
        "finish_q10_q90": [round_half_up(q_inv(fin, 0.1), 4), round_half_up(q_inv(fin, 0.9), 4)],
        "round_len_mean": [round_half_up(x, 4) for x in np.diff(np.concatenate([np.zeros((len(fin), 1)), re], axis=1), axis=1).mean(axis=0)],
        "idle_share_mean_pct": round_half_up(idle_share(R, D).mean() * 100, 4),
        "waves_64_8": waves(),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
