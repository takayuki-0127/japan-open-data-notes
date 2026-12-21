"""共通：フォント・保存先・企画145の共通の場（場の種2529）"""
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


# ---------------- 企画145 共通の場（場の種2529） ----------------
# 架空の地域（200km×200km）。出す所（工場・倉庫）20か所、届け先20か所、全部で400の組。荷は1個ずつ数え、1便（荷台）の上限は40個。
# 時刻は「1日目の0時」からの時間（h）。荷は毎日8時〜18時に出す所でできる。便は道のり÷時速50kmで走る（まっすぐの距離のまま）。
# 決まった時刻の便：出す所を毎日18時に出る（その日にできた荷を全部積み、要るだけ台数を出す）。中継の拠点からは毎日3時（翌日の27時）に出る。
# 満杯で出る便：40個そろった時に出る（時刻を問わない）。90日の終わりまでにそろわない荷は出ない（nan）。
FIELD_SEED = 2529
N_ORIG, N_DEST, N_DAYS = 20, 20, 90
CAP = 40                       # 1便に積める荷の数
SPEED = 50.0                   # km/h
PROD_HOURS = (8.0, 18.0)       # 荷ができる時刻（一様）
DEP_ORIG = 18.0                # 出す所を出る決まった時刻
DEP_HUB = 27.0                 # 中継の拠点を出る決まった時刻（翌日3時）
TRANSFER = 4.0                 # 中継の拠点で積みかえる時間（h）
LAM_MEDIAN, LAM_SIGMA = 3.0, 1.0   # 組ごとの1日の量の見込み：対数正規（中央値3個、対数のばらつき1.0）
DAY_SIGMA = 0.2                # 日ごとの振れ（全部の組に共通の倍率、対数正規、平均1）
SMALL = 0.1 * CAP              # 「量の少ない組」＝90日の1日平均が上限の1割（4個）に満たない組

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_145.md の「共通の場の確かめの値」）
    "orig_first2": [[66.81, 121.981], [80.604, 174.449]], "dest_first2": [[28.14, 136.451], [61.106, 185.972]],
    "lam_first5": [10.7524, 15.3951, 2.6686, 5.7476, 1.3935], "g_first3": [0.8515, 1.1532, 1.1433],
    "n_items": 169484, "t_first3": [11.0194, 14.5936, 17.0619], "items_per_day": 1883.156, "small_pairs": 247,
    "hub": [78.921, 103.492], "direct_trips_per_day": 337.522, "direct_load": 0.1395, "direct_median": 7.003,
    "relay_trips_per_day": 113.467, "relay_load": 0.8298, "relay_median": 15.463,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    x = np.asarray(x, dtype=float)
    return np.quantile(x[~np.isnan(x)], q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, n_orig=N_ORIG, n_dest=N_DEST, days=N_DAYS, lam_median=LAM_MEDIAN,
               lam_sigma=LAM_SIGMA, day_sigma=DAY_SIGMA):
    """共通の場を作る。乱数を引く順番（np.random.default_rng(seed)、この順）：
    ① 出す所の x：一様 0〜100km（n_orig 個）   ② 出す所の y：一様 0〜200km
    ③ 届け先の x：一様 0〜200km（n_dest 個）   ④ 届け先の y：一様 0〜200km
    ⑤ 組ごとの1日の量の見込み lam：対数正規（log の平均 log(3)、ばらつき 1.0）、n_orig×n_dest 個（出す所の順に、その中で届け先の順）
    ⑥ 日ごとの倍率 g：対数正規（log の平均 −0.02、ばらつき 0.2。平均1）、days 個
    ⑦ 日ごと・組ごとの荷の数：でたらめに起きる回数（平均 g[日]×lam[組]）、形 (days, 組)、日の順に
    ⑧ 荷ができる時刻：一様 8〜18時、荷1個ずつ（日→組→その組の中の順）
    返り値 dict：orig (n_orig,2)・dest (n_dest,2)・lam (組)・g (日)・n (日,組)・
                荷ごとの day・pair・o・d・t（できた時刻、1日目0時からの h）"""
    rng = np.random.default_rng(seed)
    ox = rng.uniform(0, 100, n_orig); oy = rng.uniform(0, 200, n_orig)
    dx = rng.uniform(0, 200, n_dest); dy = rng.uniform(0, 200, n_dest)
    npair = n_orig * n_dest
    lam = rng.lognormal(np.log(lam_median), lam_sigma, npair)
    g = rng.lognormal(-day_sigma ** 2 / 2, day_sigma, days)
    n = rng.poisson(g[:, None] * lam[None, :])
    day = np.repeat(np.repeat(np.arange(days), npair), n.ravel())
    pair = np.repeat(np.tile(np.arange(npair), days), n.ravel())
    t = day * 24.0 + rng.uniform(*PROD_HOURS, day.size)
    return dict(orig=np.c_[ox, oy], dest=np.c_[dx, dy], lam=lam, g=g, n=n, day=day, pair=pair,
                o=pair // n_dest, d=pair % n_dest, t=t, n_orig=n_orig, n_dest=n_dest, days=days)


def centers(F):
    """出す所の真ん中・届け先の真ん中・既定の中継の拠点（2つの真ん中のまん中）。どれも座標の単純な平均"""
    co, cd = F["orig"].mean(0), F["dest"].mean(0)
    return co, cd, (co + cd) / 2


def hubs_two(F, dy=50.0):
    """中継の拠点2か所：既定の拠点から南北に dy km ずつ"""
    h = centers(F)[2]
    return np.array([[h[0], h[1] - dy], [h[0], h[1] + dy]])


def _dist(a, b):
    return np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1])


def pair_mean(F):
    """組ごとの90日の1日平均（実際に出た荷の数で）"""
    return F["n"].mean(0)


def run_leg(leg, ready, dist, rule="fixed", dep=DEP_ORIG, every=1, trucks=None, cap=CAP, t_end=None):
    """1つの区間（leg ごとに別の便）を走らせる。
    leg：荷ごとの区間の番号、ready：荷が積める時刻、dist：区間ごとの道のり（km）
    rule="fixed"：決まった時刻（dep＋24·k）に出る。every=2 なら2日に1回（dep＋24＋48·k）＝1日ためてから出す。
                  trucks=None なら待っている荷を全部、要るだけの台数で積む。trucks=区間ごとの台数なら、上限 台数×cap を来た順に積み、残りは次の便へ
    rule="full"：来た順に cap 個そろった時に出る。t_end までにそろわない荷は出ない（nan）
    返り値：荷ごとの出た時刻 depart、届いた時刻 arrive、便ごとの (区間, 積んだ数) の配列 loads・legs"""
    leg = np.asarray(leg); ready = np.asarray(ready, dtype=float)
    depart = np.full(ready.size, np.nan)
    order = np.lexsort((ready, leg))
    lg, rd = leg[order], ready[order]
    if rule == "fixed":
        phase = 24.0 * (every - 1); per = 24.0 * every
        slot = np.ceil((rd - dep - phase) / per - 1e-12).astype(int)
        slot = np.maximum(slot, 0)
        if trucks is None:
            dp = dep + phase + per * slot
            key = lg.astype(np.int64) * 100000 + slot
            uk, cnt = np.unique(key, return_counts=True)
            nt = np.ceil(cnt / cap).astype(int)
            legs = np.repeat(uk // 100000, nt)
            full = np.repeat(cnt, nt); idx = np.concatenate([np.arange(k) for k in nt]) if nt.size else np.array([], int)
            loads = np.minimum(cap, full - idx * cap)
        else:
            dp = np.empty(rd.size); legs_l, loads_l = [], []
            starts = np.r_[0, np.flatnonzero(np.diff(lg)) + 1, lg.size]
            for a, b in zip(starts[:-1], starts[1:]):
                L = lg[a]; c = int(trucks[L]) * cap
                s = slot[a:b]
                m = s.max() + 1
                arr = np.bincount(s, minlength=m)
                shipped, back, k = [], 0, 0
                while k < m or back > 0:
                    back += arr[k] if k < m else 0
                    sh = min(back, c); shipped.append(sh); back -= sh; k += 1
                shipped = np.array(shipped)
                cum = np.cumsum(shipped)
                r = np.arange(b - a)
                ks = np.searchsorted(cum, r, side="right")
                dp[a:b] = dep + phase + per * ks
                for sh in shipped[shipped > 0]:
                    nt = int(np.ceil(sh / cap)); legs_l += [L] * nt
                    loads_l += [min(cap, sh - i * cap) for i in range(nt)]
            legs, loads = np.array(legs_l, int), np.array(loads_l, int)
    else:
        dp = np.full(rd.size, np.nan)
        starts = np.r_[0, np.flatnonzero(np.diff(lg)) + 1, lg.size]
        legs_l = []
        for a, b in zip(starts[:-1], starts[1:]):
            m = b - a; nfull = m // cap
            if nfull == 0:
                continue
            last = rd[a:b][np.arange(1, nfull + 1) * cap - 1]
            if t_end is not None:
                last = last[last <= t_end]
            k = last.size
            dp[a:a + k * cap] = np.repeat(last, cap)
            legs_l += [lg[a]] * k
        legs = np.array(legs_l, int); loads = np.full(legs.size, cap)
    depart[order] = dp
    arrive = depart + dist[leg] / SPEED
    return depart, arrive, loads, legs


def simulate(F, mode="direct", rule="fixed", hubs=None, transfer=TRANSFER, direct_mask=None, every=1,
             trucks="needed", dep_hub=DEP_HUB):
    """荷を全部送る。mode="direct"（全部の組で直接）／"relay"（中継の拠点を通す）。
    hubs：拠点の座標 (k,2)（既定は centers() の拠点1か所）。届け先は近い拠点に決まり、出す所はその拠点へ送る。
    direct_mask：組ごとの真偽（真の組は直接、偽の組は中継。mode="relay" のとき使う）
    every：直接の便を何日に1回出すか（2＝1日ためてから出す）。
    trucks="mean"：便の台数を区間ごと（直接は組ごと、中継は出す所→拠点・拠点→届け先ごと）に max(1, ceil(90日の1日平均÷40)) に固定
    返り値 dict：lead（荷ごとの届くまでの時間 h、届かない荷は nan）、trips（便の数の合計）、load（1便に積む割合の平均＝積んだ数の合計÷(便の数×40)）、
               truck_km（便が走る道のりの合計、片道）、item_km（荷が走る道のりの合計）、late（中継で決まった時刻の便に乗り遅れた荷の割合）、
               carry（台数の上限で、乗れるはずの便に乗れず次の便に回った荷の割合。決まった時刻の便だけ）、direct（荷ごとに直接か）"""
    no, nd = F["n_orig"], F["n_dest"]
    o, d, t = F["o"], F["d"], F["t"]
    t_end = F["days"] * 24.0
    arrive = np.full(t.size, np.nan); trips = 0; loads_all = []; tkm = 0.0; ikm = 0.0
    if mode == "direct":
        dm = np.ones(no * nd, bool)
    else:
        dm = np.zeros(no * nd, bool) if direct_mask is None else np.asarray(direct_mask, bool)
    isdir = dm[F["pair"]]
    late = np.nan; carry = np.nan
    D_od = _dist(F["orig"][:, None, :], F["dest"][None, :, :]).ravel()
    if isdir.any():
        sel = np.flatnonzero(isdir)
        tr = None
        if trucks == "mean":
            tr = np.maximum(1, np.ceil(pair_mean(F) / CAP)).astype(int)
        dp, ar, ld, lg = run_leg(F["pair"][sel], t[sel], D_od, rule, DEP_ORIG, every, tr, t_end=t_end)
        arrive[sel] = ar; trips += ld.size; loads_all.append(ld); tkm += D_od[lg].sum()
        ikm += np.where(np.isnan(ar), 0, D_od[F["pair"][sel]]).sum()
        if rule == "fixed":
            due = DEP_ORIG + 24.0 * every * np.ceil((t[sel] - DEP_ORIG - 24.0 * (every - 1)) / (24.0 * every) - 1e-12) + 24.0 * (every - 1)
            carry = float((dp > due + 1e-9).mean())
    if (~isdir).any():
        H = centers(F)[2][None, :] if hubs is None else np.asarray(hubs, float)
        nh = H.shape[0]
        hub_of_d = np.argmin(_dist(F["dest"][:, None, :], H[None, :, :]), axis=1)
        sel = np.flatnonzero(~isdir)
        h = hub_of_d[d[sel]]
        D1 = _dist(F["orig"][:, None, :], H[None, :, :]).ravel()          # 区間 o*nh+h
        D2 = _dist(H[:, None, :], F["dest"][None, :, :]).ravel()          # 区間 h*nd+d
        l1 = o[sel] * nh + h
        l2 = h * nd + d[sel]
        tr1 = tr2 = None
        if trucks == "mean":
            tr1 = np.maximum(1, np.ceil(np.bincount(l1, minlength=no * nh) / F["days"] / CAP)).astype(int)
            tr2 = np.maximum(1, np.ceil(np.bincount(l2, minlength=nh * nd) / F["days"] / CAP)).astype(int)
        dp1, ar1, ld1, lg1 = run_leg(l1, t[sel], D1, rule, DEP_ORIG, 1, tr1, t_end=t_end)
        ready2 = ar1 + transfer
        ok = ~np.isnan(ready2)
        ar2 = np.full(sel.size, np.nan); dp2 = np.full(sel.size, np.nan)
        d2, a2, ld2, lg2 = run_leg(l2[ok], ready2[ok], D2, rule, dep_hub, 1, tr2, t_end=t_end)
        ar2[ok] = a2; dp2[ok] = d2
        arrive[sel] = ar2
        trips += ld1.size + ld2.size; loads_all += [ld1, ld2]
        tkm += D1[lg1].sum() + D2[lg2].sum()
        ikm += np.where(np.isnan(ar2), 0, D1[l1] + D2[l2]).sum()
        if rule == "fixed":
            first = dep_hub + 24.0 * np.ceil((ar1 - dep_hub) / 24.0 - 1e-12)   # 積みかえ0なら乗れる便
            late = float((dp2 > first + 1e-9).mean())
            due1 = DEP_ORIG + 24.0 * np.ceil((t[sel] - DEP_ORIG) / 24.0 - 1e-12)
            due2 = dep_hub + 24.0 * np.ceil((ready2 - dep_hub) / 24.0 - 1e-12)
            c_rel = (dp1 > due1 + 1e-9) | (dp2 > due2 + 1e-9)
            carry = float(c_rel.mean()) if np.isnan(carry) else float((carry * isdir.sum() + c_rel.sum()) / t.size)
    loads = np.concatenate(loads_all) if loads_all else np.array([])
    return dict(lead=arrive - t, trips=int(trips), load=float(loads.sum() / (loads.size * CAP)) if loads.size else np.nan,
                truck_km=float(tkm), item_km=float(ikm), late=late, carry=carry, direct=isdir, n_loads=loads)


def field_check(field=None):
    """共通の場の確かめの値（既定：直接・中継1か所とも決まった時刻の便、積みかえ4時間）"""
    F = make_field() if field is None else field
    pm = pair_mean(F)
    a = simulate(F, "direct"); b = simulate(F, "relay")
    co, cd, h = centers(F)
    got = {
        "orig_first2": [[round_half_up(v, 3) for v in F["orig"][i]] for i in range(2)],
        "dest_first2": [[round_half_up(v, 3) for v in F["dest"][i]] for i in range(2)],
        "lam_first5": [round_half_up(v, 4) for v in F["lam"][:5]],
        "g_first3": [round_half_up(v, 4) for v in F["g"][:3]],
        "n_items": int(F["t"].size),
        "t_first3": [round_half_up(v, 4) for v in F["t"][:3]],
        "items_per_day": round_half_up(F["t"].size / F["days"], 3),
        "small_pairs": int((pm < SMALL).sum()),
        "hub": [round_half_up(v, 3) for v in h],
        "direct_trips_per_day": round_half_up(a["trips"] / F["days"], 3),
        "direct_load": round_half_up(a["load"], 4),
        "direct_median": round_half_up(q_inv(a["lead"], 0.5), 3),
        "relay_trips_per_day": round_half_up(b["trips"] / F["days"], 3),
        "relay_load": round_half_up(b["load"], 4),
        "relay_median": round_half_up(q_inv(b["lead"], 0.5), 3),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
