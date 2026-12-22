"""共通：フォント・保存先・企画156の共通の場（場の種2661）"""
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

# ---------------- 企画156 共通の場（場の種2661） ----------------
# 架空の機械9台（M1〜M9）が同じ記録を持つ。n 台で組むときは先頭の n 台（M1〜Mn）を使い、
# 「動いている台が過半数（n//2＋1 台以上）なら全体が動く」決まりを作成者が置く。
# 1台は「動く→止まる→直す→動く」をくり返す。動いている時間は、でたらめに止まる（長さは指数の形、
# 平均 MTBF）。直すまでの時間は右に長い形（対数正規、平均120分・ばらつき係数1）。時刻は1分刻み（整数の分）。
# 1年＝365日＝525,600分。1年を10,000回（それぞれ独立に、最初から止まる割合どおりの状態で始める）。
FIELD_SEED = 2661
YEARS = 10_000                 # 1年を10,000回
N_MAX = 9                      # 台数 1〜9（場は9台作り、先頭の n 台を使う）
T_YEAR = 365 * 24 * 60         # 525,600分
P_DOWN = 0.01                  # 1台が止まっている割合 1%
REPAIR_MEAN = 120.0            # 直すまでの時間の平均（分）
REPAIR_CV = 1.0                # 直すまでの時間のばらつき係数（標準偏差÷平均）。0 なら全部120分ちょうど

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_156.md の「共通の場の確かめの値」）
    "K": 117, "m1_y1_first3_start": [20291, 35083, 75711], "m1_y1_first3_len": [198, 180, 77], "m1_y1_stops": 46,
    "down_frac_m1_m3_pct": [1.0008, 1.0014, 1.0012], "down_frac_all9_pct": 1.0007, "stops_per_year_mean": 43.8102,
    "sys3_minutes_mean": 156.3361, "sys3_frac_pct": 0.029744, "sys3_formula_pct": 0.0298, "sys3_count_mean": 2.6063,
    "sys3_ep_len_mean": 59.9839, "sys3_zero_years_pct": 7.61, "sys3_year1_5_minutes": [231, 166, 49, 13, 65],
    "sys5_minutes_mean": 5.4061,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rnd(x):
    """四捨五入して整数の分にする（floor(x＋0.5)）"""
    return np.floor(np.asarray(x) + 0.5)


def need_alive(n):
    """過半数：動いている台が n//2＋1 台以上なら全体が動く"""
    return n // 2 + 1


def down_thr(n, m=None):
    """止まっている台がこの数以上なら全体が止まる（m＝動くのに要る台数、既定は過半数）"""
    m = need_alive(n) if m is None else m
    return n - m + 1


def formula_down(n, p, m=None):
    """式：台が独立に割合 p で止まっているとき、動いている台が m 台未満の割合（二項の和）"""
    from math import comb
    k0 = down_thr(n, m)
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(k0, n + 1))


def repair_params(mean=REPAIR_MEAN, cv=REPAIR_CV):
    """対数正規の mu・s（平均 mean、ばらつき係数 cv）"""
    s = float(np.sqrt(np.log1p(cv ** 2)))
    return float(np.log(mean) - s * s / 2), s


def n_cycles(p, mean, T):
    """1年に引いておく「止まり」の数 K（足りなければ make_field が止める）"""
    lam = T * p / mean
    return int(np.ceil(lam + 8 * np.sqrt(lam) + 20))


def make_field(seed=FIELD_SEED, years=YEARS, n=N_MAX, p=P_DOWN, mean=REPAIR_MEAN, cv=REPAIR_CV, T=T_YEAR):
    """台ごとの止まっている区間を作る。乱数を引く順番（この順、形に関係なく全部引く）：
    ① 始めの状態 u0：一様0〜1（years×n）。u0＜p なら止まった状態で始める
    ② 始めに止まっている台の残りの直す時間：z0 標準正規（years×n）と u1 一様0〜1（years×n）。
       残り＝exp(mu＋s²＋s・z0)×u1（長い直しほど出会いやすい分を入れた形。cv=0 なら mean×u1）
    ③ 動いている時間：指数の形、平均 MTBF＝mean×(1−p)÷p（years×n×K）
    ④ 直す時間：z 標準正規（years×n×K）、直す時間＝exp(mu＋s・z)（cv=0 なら mean）
    長さはどれも四捨五入で整数の分にし、1分未満は1分（始めに動いている台の残りの直しは0）。
    動いている状態で始める台は、③の1つ目をそのまま最初の動いている時間にする（でたらめに止まる形なので）。
    返り値 dict：start・end（years×n×(K+1)、止まっている区間 [start, end)、0〜T に切る、int64）、
    p・mean・cv・T・K・mtbf"""
    rng = np.random.default_rng(seed)
    mu, s = repair_params(mean, cv)
    mtbf = mean * (1 - p) / p
    K = n_cycles(p, mean, T)
    u0 = rng.random((years, n))
    z0 = rng.standard_normal((years, n))
    u1 = rng.random((years, n))
    r0 = np.exp(mu + s * s + s * z0) * u1 if cv > 0 else mean * u1
    R0 = np.where(u0 < p, np.maximum(1, rnd(r0)), 0).astype(np.int64)
    A = np.maximum(1, rnd(rng.exponential(mtbf, (years, n, K)))).astype(np.int32)
    z = rng.standard_normal((years, n, K))
    if cv > 0:
        z *= s; z += mu; np.exp(z, out=z)
    else:
        z[:] = mean
    z += 0.5; np.floor(z, out=z); np.maximum(z, 1, out=z)
    D = z.astype(np.int32); del z
    # 並び：R0, A0, D0, A1, D1, ... 止まっている区間 k は [A までの和, D までの和)
    end = np.empty((years, n, K + 1), dtype=np.int64)
    end[:, :, 0] = R0
    A += D
    np.cumsum(A, axis=2, out=end[:, :, 1:])
    del A
    end[:, :, 1:] += R0[:, :, None]
    start = end.copy()
    start[:, :, 0] -= R0
    start[:, :, 1:] -= D
    del D
    if (end[:, :, -1] < T).any():
        raise RuntimeError("K が足りない")
    np.minimum(start, T, out=start); np.minimum(end, T, out=end)
    return {"start": start, "end": end, "p": p, "mean": mean, "cv": cv, "T": T, "K": K, "mtbf": mtbf}


def take(F, idx):
    """場の一部の台（例 take(F, range(3)) で M1〜M3）"""
    idx = list(idx)
    return {**F, "start": F["start"][:, idx, :], "end": F["end"][:, idx, :]}


def ent_list(F):
    """場の台ごとの区間を [(start, end), ...]（それぞれ years×K）にする"""
    return [(F["start"][:, i, :], F["end"][:, i, :]) for i in range(F["start"].shape[1])]


def sweep(ents, T=T_YEAR, years=None):
    """区間の組 ents＝[(start, end), ...]（各 years×m、[start, end)）を、時刻の区切りごとの状態にまとめる。
    返り値：year（区切りの年）、t0（始まりの分）、length（分）、state（区切り数×組の数 の bool）。
    1年の中の区切りの長さを足すと、どの年も T になる"""
    years = ents[0][0].shape[0] if years is None else years
    yoff = np.arange(years, dtype=np.int64) * (T + 1)
    keys = [yoff, yoff + T]
    sk = []
    for st, en in ents:
        ok = en > st
        ks = np.sort((st + yoff[:, None])[ok])
        ke = np.sort((en + yoff[:, None])[ok])
        keys += [ks, ke]
        sk.append((ks, ke))
    U = np.unique(np.concatenate(keys))
    del keys
    yr = U // (T + 1)
    seg = np.nonzero(yr[1:] == yr[:-1])[0]
    length = U[seg + 1] - U[seg]
    Useg = U[seg]
    del U
    state = np.zeros((len(seg), len(ents)), dtype=bool)
    for j, (ks, ke) in enumerate(sk):
        state[:, j] = (np.searchsorted(ks, Useg, "right") - np.searchsorted(ke, Useg, "right")) > 0
    return {"year": yr[seg], "t0": Useg - yr[seg] * (T + 1), "length": length, "state": state,
            "years": years, "T": T}


def count_sweep(F):
    """台の区間だけから、区切りごとの「止まっている台の数」cnt を出す（部屋・点検のない場面の速い道）。
    返り値：year・t0・length・cnt（sweep と同じ区切り。cnt は int）"""
    st, en, T = F["start"], F["end"], F["T"]
    years = st.shape[0]
    yoff = (np.arange(years, dtype=np.int64) * (T + 1))[:, None, None]
    ok = en > st
    # 鍵×2＋（始まりなら1）。同じ時刻では終わり（−1）を先に数えるが、同じ時刻の分はまとめるので結果は同じ
    ks = ((st + yoff)[ok]) * 2 + 1
    ke = ((en + yoff)[ok]) * 2
    yb = np.arange(years, dtype=np.int64) * (T + 1)
    keys = np.concatenate([ks, ke, yb * 2, (yb + T) * 2])
    del ks, ke, ok
    keys.sort()
    delta = np.where(keys & 1, 1, -1).astype(np.int8)
    delta[np.searchsorted(keys, yb * 2)] = 0          # 年の始まりの印（数えない）
    delta[np.searchsorted(keys, (yb + T) * 2)] = 0    # 年の終わりの印（数えない。同じ鍵の先頭に1つ置いた分）
    cs = np.cumsum(delta, dtype=np.int16)
    K2 = keys >> 1
    del keys, delta
    last = np.nonzero(np.r_[K2[1:] != K2[:-1], True])[0]
    U = K2[last]; c = cs[last]
    del K2, cs
    yr = U // (T + 1)
    seg = np.nonzero(yr[1:] == yr[:-1])[0]
    return {"year": yr[seg], "t0": U[seg] - yr[seg] * (T + 1), "length": U[seg + 1] - U[seg],
            "cnt": c[seg].astype(np.int64), "years": years, "T": T}


def machine_down(F, groups=None, extra=None):
    """台ごとの「止まっている」（自分の止まり、または属する組（部屋・点検など）の止まり）を区切りごとに出す。
    groups＝[((start, end), [台の番号...]), ...]（組の区間と、その組が止めると止まる台）。
    extra＝[(start, end), ...]（状態だけ欲しい区間。返り値 S["extra"] に入る）
    返り値：sweep の dict に down（区切り数×n の bool）を足したもの"""
    me = ent_list(F)
    n = len(me)
    groups = groups or []
    extra = extra or []
    S = sweep(me + [g[0] for g in groups] + list(extra), F["T"], F["start"].shape[0])
    st = S["state"]
    down = st[:, :n].copy()
    for j, (_, members) in enumerate(groups):
        for i in members:
            down[:, i] |= st[:, n + j]
    S["down"] = down
    S["extra"] = st[:, n + len(groups):]
    return S


def system_stats(S, thr, down=None):
    """止まっている台が thr 台以上の区切りを「全体が止まっている」とし（down は区切り×台の bool か、台の数）、
    年ごとの分（minutes、years 個）、年ごとの回数（count）、1回ごとの長さ（ep_len）と年（ep_year）を出す。
    続いて止まっている区切りは1回にまとめる（年をまたぐ所は年で切る）"""
    if down is None:
        down = S["cnt"] if "cnt" in S else S["down"].sum(1)
    elif down.ndim == 2:
        down = down.sum(1)
    sd = down >= thr
    yrs = S["years"]
    minutes = np.bincount(S["year"], weights=S["length"] * sd, minlength=yrs)
    prev = np.r_[False, sd[:-1]] & np.r_[False, S["year"][1:] == S["year"][:-1]]
    first = sd & ~prev
    idx = np.nonzero(sd)[0]
    grp = np.cumsum(first)[idx] - 1
    ep_len = np.bincount(grp, weights=S["length"][idx]) if len(idx) else np.zeros(0)
    ep_year = S["year"][first]
    count = np.bincount(ep_year, minlength=yrs)
    return {"minutes": minutes, "count": count, "ep_len": ep_len, "ep_year": ep_year,
            "frac": minutes.sum() / (yrs * S["T"])}


def iter_chunks(F, groups=None, extra=None, chunk=2500):
    """年を chunk 年ずつに切って machine_down を流す（メモリを抑える）。(最初の年, S) を順に返す。
    groups・extra の区間（years×m）も同じ年で切る"""
    years = F["start"].shape[0]
    for y0 in range(0, years, chunk):
        sl = slice(y0, min(years, y0 + chunk))
        Fc = {**F, "start": F["start"][sl], "end": F["end"][sl]}
        gc = [((g[0][0][sl], g[0][1][sl]), g[1]) for g in (groups or [])]
        ec = [(e[0][sl], e[1][sl]) for e in (extra or [])]
        yield y0, machine_down(Fc, groups=gc, extra=ec)


def system_stats_all(F, thr, groups=None, chunk=2500):
    """部屋・点検などの組があるときの system_stats を、年を切って流してまとめる（結果は切らずに流したときと同じ）"""
    mins, cnts, lens, eys = [], [], [], []
    for y0, S in iter_chunks(F, groups, None, chunk):
        r = system_stats(S, thr)
        mins.append(r["minutes"]); cnts.append(r["count"]); lens.append(r["ep_len"]); eys.append(r["ep_year"] + y0)
    minutes = np.concatenate(mins)
    return {"minutes": minutes, "count": np.concatenate(cnts), "ep_len": np.concatenate(lens),
            "ep_year": np.concatenate(eys), "frac": minutes.sum() / (len(minutes) * F["T"])}


def down_frac(F):
    """台ごとの止まっている割合（全部の年の合計の分÷（年×T））"""
    return (F["end"] - F["start"]).sum(axis=(0, 2)) / (F["start"].shape[0] * F["T"])


# ---- 直す人が1人（場面8） ----
def sim_one_repairer(seed, years=YEARS, n=3, p=P_DOWN, mean=REPAIR_MEAN, cv=REPAIR_CV, T=T_YEAR):
    """直す人が1人だけで、止まった台は止まった順に直す（直している間に止まった台は順番を待つ）。
    乱数を引く順番：③ 動いている時間（指数の形、平均 MTBF＝mean×(1−p)÷p、years×n×K）、
    ④ 直す時間の z（標準正規、years×n×K）。台ごとに k 番目の止まりで k 番目の値を使う。
    どの年も全部の台が動いている状態から始める（年の始めの数時間は止まりが少し少ない。推測で影響は小さい）。
    長さは四捨五入で整数の分、1分未満は1分。返り値：make_field と同じ形の dict（start・end）"""
    import heapq
    rng = np.random.default_rng(seed)
    mu, s = repair_params(mean, cv)
    mtbf = mean * (1 - p) / p
    K = n_cycles(p, mean, T)
    A = np.maximum(1, rnd(rng.exponential(mtbf, (years, n, K)))).astype(np.int64).tolist()
    z = rng.standard_normal((years, n, K))
    D = np.maximum(1, rnd(np.exp(mu + s * z) if cv > 0 else np.full_like(z, mean))).astype(np.int64).tolist()
    start = np.full((years, n, K + 1), T, dtype=np.int64)
    end = np.full((years, n, K + 1), T, dtype=np.int64)
    for y in range(years):
        Ay, Dy = A[y], D[y]
        kk = [0] * n
        ev = [(Ay[i][0], i) for i in range(n)]       # 止まる時刻
        heapq.heapify(ev)
        free_at = 0
        while ev:
            t, i = heapq.heappop(ev)
            if t >= T:
                break
            k = kk[i]
            b = max(t, free_at)                       # 直し始め（直す人が空くまで待つ）
            e = b + Dy[i][k]
            free_at = e
            start[y, i, k] = t; end[y, i, k] = min(e, T)
            kk[i] = k + 1
            if kk[i] >= K:
                raise RuntimeError("K が足りない")
            heapq.heappush(ev, (e + Ay[i][k + 1], i))
    return {"start": start, "end": end, "p": p, "mean": mean, "cv": cv, "T": T, "K": K, "mtbf": mtbf}


# ---- 書く返事の時間（場面12） ----
REPLY_MEDIAN_MS = 4.0          # 1台の返事の時間の中央値（ms）
REPLY_SIGMA = 0.6              # 対数正規の s（右に長い）
WRITES = 200_000               # 書く回数


def reply_ms(seed, n=5, writes=WRITES, median=REPLY_MEDIAN_MS, sigma=REPLY_SIGMA):
    """書くたびの n 台の返事の時間（ms、小数）。乱数：z 標準正規（writes×n）、返事＝median×exp(sigma・z)"""
    rng = np.random.default_rng(seed)
    return median * np.exp(sigma * rng.standard_normal((writes, n)))


def field_check(field=None):
    """共通の場の確かめの値（9台・1%・平均120分・1年を10,000回、主に先頭3台の過半数）"""
    F = make_field() if field is None else field
    fr = down_frac(F)
    F3 = take(F, range(3))
    r3 = system_stats(count_sweep(F3), down_thr(3))
    r5 = system_stats(count_sweep(take(F, range(5))), down_thr(5))
    fails_y1 = int(((F["end"][0, 0] > F["start"][0, 0]) & (F["start"][0, 0] > 0)).sum())
    ok0 = F["end"][0, 0] > F["start"][0, 0]
    got = {
        "K": int(F["K"]),
        "m1_y1_first3_start": [int(x) for x in F["start"][0, 0][ok0][:3]],
        "m1_y1_first3_len": [int(x) for x in (F["end"][0, 0] - F["start"][0, 0])[ok0][:3]],
        "m1_y1_stops": fails_y1,
        "down_frac_m1_m3_pct": [round_half_up(x * 100, 4) for x in fr[:3]],
        "down_frac_all9_pct": round_half_up(fr.mean() * 100, 4),
        "stops_per_year_mean": round_half_up(((F["end"] > F["start"]) & (F["start"] > 0)).sum() / (F["start"].shape[0] * F["start"].shape[1]), 4),
        "sys3_minutes_mean": round_half_up(r3["minutes"].mean(), 4),
        "sys3_frac_pct": round_half_up(r3["frac"] * 100, 6),
        "sys3_formula_pct": round_half_up(formula_down(3, P_DOWN) * 100, 6),
        "sys3_count_mean": round_half_up(r3["count"].mean(), 4),
        "sys3_ep_len_mean": round_half_up(r3["ep_len"].mean(), 4),
        "sys3_zero_years_pct": round_half_up((r3["minutes"] == 0).mean() * 100, 2),
        "sys3_year1_5_minutes": [int(x) for x in r3["minutes"][:5]],
        "sys5_minutes_mean": round_half_up(r5["minutes"].mean(), 4),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
