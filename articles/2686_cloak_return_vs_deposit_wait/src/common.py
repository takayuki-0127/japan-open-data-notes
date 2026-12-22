"""共通：フォント・保存先・企画158の共通の場（場の種2685）"""
from pathlib import Path
import heapq, logging, warnings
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

# ---------------- 企画158 共通の場（場の種2685） ----------------
# 架空の催しの会場の荷物の預かり。時刻は開場からの秒。開場0秒〜2時間（7,200秒）に人が入り、
# 催しは2時間後（7,200秒）から3時間、終わり END＝18,000秒。終わってから0〜30分の間に受け取りに来る。
# 実在の会場・催しの名前は出さない。人は記号で、属性で分けない。
FIELD_SEED = 2685
DAYS = 100                     # 100日（日ごとに独立に引く）
POOL = 10_000                  # 1日ごとに乱数を10,000人分引く（来る人 n 人のときは先頭 n 行を使う）
N_VISIT = 5_000                # 来る人（既定）
DEP_P = 0.30                   # 預ける割合（u_dep < 0.30 の人が預ける）
ENTRY_S = 7_200                # 入る2時間（一様）
EVENT_S = 10_800               # 催し3時間
END_S = ENTRY_S + EVENT_S      # 終わり（18,000秒）
OUT_TRI = (0.0, 300.0, 1800.0) # 終わってから受け取りに来るまで：0〜30分、5分が山の三角の形（秒）
COUNTERS = 4                   # 窓口4つ（預けるときも返すときも同じ4つ。1列に並び、空いた窓口へ）
DEP_BASE = 5.0                 # 預かる1件の手の時間（秒、×h）
RET_BASE = 8.0                 # 返す1件の手の時間（秒、×h）
H_RANGE = (0.8, 1.2)           # 手の時間のばらつき h（一様、掛ける）
LOOK_S = 5.0                   # 空いた近い棚に置く置き方だけ：返すとき控えで棚を見る時間（秒）
SLOT_PER_DAN, DAN_PER_TANA, TANA_PER_ROW = 4, 5, 10   # 1段4個・1棚5段（20個）・1列10棚（200個）
ROW0_M, ROW_M, WALK_MPS = 1.0, 1.0, 1.25              # 1列目は窓口から1m、列の間1m、歩く速さ1.25m/秒（往復）
PREP_SLOTS = 2_400             # 番号札の順の置き方で用意する場所（120棚）。窓口 k は k 番目の600個の束を使う
DAY_P_RANGE = (0.2, 0.4)       # 場面8 の日ごとの預ける割合（一様）
WAIT_EPS = 0.0                 # 「待った」＝窓口に着くまでの待ちが0秒より長い

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_158.md の「共通の場の確かめの値」）
    "day1_u_dep_first3": [0.800283, 0.94171, 0.059379], "day1_u_in_first3": [0.421441, 0.353883, 0.315385], "day1_r_day": 0.376391,
    "day1_n_dep": 1459, "day1_dep_wait_mean_s": 2.4836, "day1_ret_wait_mean_min": 48.5673,
    "day1_clear_min": 120.3094, "n_dep_mean": 1504.9, "dep_wait_mean_s": 3.4531,
    "ret_wait_mean_min": 50.9224, "clear_mean_min": 125.1096, "clear_min_max_min": [117.7869, 133.533],
    "dep_svc_mean_s": 11.8435, "ret_svc_mean_s": 19.8451, "dist_mean_m": 4.2774,
    "dep_line_max_mean": 12.37, "ret_line_max_mean": 1168.63,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def iter_field(seed=FIELD_SEED, days=DAYS, pool=POOL):
    """場：1日ずつ dict を返す（この順で引く。使わない値も全部引く）
    ① u_dep  一様0〜1（pool）  預けるか（u_dep < 預ける割合）
    ② u_in   一様0〜1（pool）  入る時刻のもと
    ③ u_out  一様0〜1（pool）  受け取りに来る時刻のもと（三角の形の逆関数に通す）
    ④ h_in   一様0.8〜1.2（pool） 預かる手の時間のばらつき
    ⑤ h_out  一様0.8〜1.2（pool） 返す手の時間のばらつき
    ⑥ u_items 一様0〜1（pool） 荷物の数のもと（場面9：floor(3u)+1 で1〜3個）
    ⑦ u_early 一様0〜1（pool） 途中で帰るか（場面7：u_early < 割合）
    ⑧ u_etime 一様0〜1（pool） 途中で帰る時刻のもと（催しの3時間に一様）
    ⑨ r_day  一様0.2〜0.4（1個） 日ごとの預ける割合（場面8）"""
    rng = np.random.default_rng(seed)
    for _ in range(days):
        d = {}
        d["u_dep"] = rng.random(pool)
        d["u_in"] = rng.random(pool)
        d["u_out"] = rng.random(pool)
        d["h_in"] = rng.uniform(*H_RANGE, pool)
        d["h_out"] = rng.uniform(*H_RANGE, pool)
        d["u_items"] = rng.random(pool)
        d["u_early"] = rng.random(pool)
        d["u_etime"] = rng.random(pool)
        d["r_day"] = float(rng.uniform(*DAY_P_RANGE))
        yield d


def entry_time(u, first30_share=None):
    """入る時刻（秒）。既定は2時間に一様。first30_share を置くと、最初の30分にその割合、残りを90分に一様"""
    if first30_share is None:
        return ENTRY_S * u
    s = first30_share
    return np.where(u < s, 1800.0 * u / s, 1800.0 + (ENTRY_S - 1800.0) * (u - s) / (1 - s))


def tri_inv(u, a=OUT_TRI[0], m=OUT_TRI[1], b=OUT_TRI[2]):
    """三角の形（a〜b、山 m）の逆関数"""
    fc = (m - a) / (b - a)
    return np.where(u < fc, a + np.sqrt(u * (b - a) * (m - a)), b - np.sqrt((1 - u) * (b - a) * (b - m)))


def slot_dist(slot):
    """場所の番号（0始まり）→ 窓口からの片道の距離（m）。200個ごとに1列、1列目1m、列の間1m"""
    row = np.asarray(slot) // (SLOT_PER_DAN * DAN_PER_TANA * TANA_PER_ROW)
    return ROW0_M + ROW_M * row


def walk_s(slot):
    """棚までの往復の時間（秒）"""
    return 2.0 * slot_dist(slot) / WALK_MPS


def fifo(arr, svc, c):
    """1列に並び、空いた窓口（同時なら番号の小さい窓口）へ。arr は着いた順に並べてあること。
    返り値：窓口に着いた時刻 start、終わる時刻 end、窓口の番号"""
    n = len(arr)
    start = np.empty(n); end = np.empty(n); who = np.empty(n, dtype=np.int64)
    heap = [(0.0, k) for k in range(c)]
    heapq.heapify(heap)
    for i in range(n):
        f, k = heapq.heappop(heap)
        s = arr[i] if arr[i] > f else f
        e = s + svc[i]
        start[i] = s; end[i] = e; who[i] = k
        heapq.heappush(heap, (e, k))
    return start, end, who


def fifo_numbered(arr, h, c, prep=PREP_SLOTS):
    """番号札の順の置き方の預かり：窓口 k は k 番目の束（prep//c 個）の番号を若い順に使い、その番号の場所に置く。
    束を使い切ったら prep 番目から先の場所に置く。返り値 start, end, who, slot"""
    n = len(arr); B = prep // c
    start = np.empty(n); end = np.empty(n); who = np.empty(n, dtype=np.int64); slot = np.empty(n, dtype=np.int64)
    cnt = [0] * c; over = 0
    heap = [(0.0, k) for k in range(c)]
    heapq.heapify(heap)
    for i in range(n):
        f, k = heapq.heappop(heap)
        s = arr[i] if arr[i] > f else f
        if cnt[k] < B:
            sl = k * B + cnt[k]; cnt[k] += 1
        else:
            sl = prep + over; over += 1
        e = s + DEP_BASE * h[i] + float(walk_s(sl))
        start[i] = s; end[i] = e; who[i] = k; slot[i] = sl
        heapq.heappush(heap, (e, k))
    return start, end, who, slot


def fifo_batch(arr, hand, look, dist, c, batch):
    """返すとき、窓口が空いたら列の前の batch 人（その時に着いている人、少なくとも1人）の札を読み、
    1回の往復（いちばん遠い場所まで）でまとめて出してから順に渡す。
    1回の時間＝見る時間の合計＋往復（いちばん遠い距離×2÷速さ）＋手の時間の合計。
    返り値：列を離れた時刻 start（その回の始まり）、受け取り終わる時刻 end"""
    n = len(arr)
    start = np.empty(n); end = np.empty(n)
    heap = [(0.0, k) for k in range(c)]
    heapq.heapify(heap)
    i = 0
    while i < n:
        f, k = heapq.heappop(heap)
        s = arr[i] if arr[i] > f else f
        j = i + 1
        while j < n and j - i < batch and arr[j] <= s:
            j += 1
        t = s + float(look[i:j].sum()) + 2.0 * float(dist[i:j].max()) / WALK_MPS
        for m in range(i, j):
            t += hand[m]
            start[m] = s; end[m] = t
        heapq.heappush(heap, (t, k))
        i = j
    return start, end


def line_max(arr, start):
    """列（着いて、まだ窓口に着いていない人）のいちばん長いときの人数。arr は昇順"""
    st = np.sort(start)
    return int(((np.arange(len(arr)) + 1) - np.searchsorted(st, arr, side="right")).max()) if len(arr) else 0


def build_day(D, n_visit=N_VISIT, p=DEP_P, c_in=COUNTERS, c_out=COUNTERS, policy="near", first30_share=None,
              early_q=0.0, order="indep", batch=1, look=LOOK_S, prep=PREP_SLOTS):
    """1日を作る。
    policy："near"＝空いた近い棚に置く（預ける順＝着いた順に、近い場所から詰める。返すとき look 秒足す）
            "numbered"＝番号札の順（窓口ごとの束。返すとき足さない）
    order："indep"＝受け取りに来る時刻は入った時刻と関係なし（既定）
           "reverse"＝後に入った人ほど先に受け取りに来る（同じ時刻の組を入る順の逆に並べかえる。場面5）
    early_q：途中で帰る割合（u_early < early_q の人は催しの3時間の一様の時刻に受け取る。場面7）
    batch：返すとき列の前の何人をまとめて出すか（場面10。1が既定）"""
    idx = np.flatnonzero(D["u_dep"][:n_visit] < p)        # 預ける人（行の番号の順）
    t_in = entry_time(D["u_in"][idx], first30_share)
    o = np.argsort(t_in, kind="stable"); idx = idx[o]; t_in = t_in[o]   # 着いた順
    n = len(idx)
    h_in = D["h_in"][idx]; h_out = D["h_out"][idx]
    if policy == "near":
        slot = np.arange(n)
        d_svc = DEP_BASE * h_in + walk_s(slot)
        d_start, d_end, d_who = fifo(t_in, d_svc, c_in)
        lk = look
    else:
        d_start, d_end, d_who, slot = fifo_numbered(t_in, h_in, c_in, prep)
        lk = 0.0
    off = tri_inv(D["u_out"][idx])
    if order == "reverse":
        off = np.sort(off)[::-1].copy()          # 着いた順の1番目にいちばん遅い時刻
    t_out = END_S + off
    early = D["u_early"][idx] < early_q
    t_out = np.where(early, ENTRY_S + EVENT_S * D["u_etime"][idx], t_out)
    dist = slot_dist(slot).astype(float)
    hand = RET_BASE * h_out
    lookv = np.full(n, lk)
    r = np.argsort(t_out, kind="stable")
    if batch <= 1:
        r_svc = hand[r] + lookv[r] + 2.0 * dist[r] / WALK_MPS
        s_, e_, _ = fifo(t_out[r], r_svc, c_out)
    else:
        s_, e_ = fifo_batch(t_out[r], hand[r], lookv[r], dist[r], c_out, batch)
    r_start = np.empty(n); r_end = np.empty(n)
    r_start[r] = s_; r_end[r] = e_
    r_wait = r_start - t_out
    waited = r_wait > WAIT_EPS
    clear = (r_end[waited].max() - END_S) if waited.any() else 0.0
    return {"n": n, "idx": idx, "t_in": t_in, "dep_wait": d_start - t_in, "dep_svc": d_end - d_start,
            "dep_who": d_who, "slot": slot, "dist": dist, "t_out": t_out, "early": early,
            "ret_wait": r_wait, "ret_svc": r_end - r_start if batch <= 1 else None, "ret_end": r_end,
            "ret_start": r_start, "clear_s": max(clear, 0.0),
            "dep_line_max": line_max(t_in, d_start), "ret_line_max": line_max(t_out[r], s_)}


def field_check(days=DAYS):
    """共通の場の確かめの値（来る人5,000・預ける3割・窓口4つ・空いた近い棚・100日）"""
    nd, dw, rw, clr, dsv, rsv, dl, rl, ds = [], [], [], [], [], [], [], [], []
    first = None
    for k, D in enumerate(iter_field(days=days)):
        if k == 0:
            first = {"day1_u_dep_first3": [round_half_up(x, 6) for x in D["u_dep"][:3]],
                     "day1_u_in_first3": [round_half_up(x, 6) for x in D["u_in"][:3]],
                     "day1_r_day": round_half_up(D["r_day"], 6)}
        B = build_day(D)
        nd.append(B["n"]); dw.append(B["dep_wait"].mean()); rw.append(B["ret_wait"].mean())
        clr.append(B["clear_s"] / 60); dsv.append(B["dep_svc"].mean()); rsv.append(B["ret_svc"].mean())
        dl.append(B["dep_line_max"]); rl.append(B["ret_line_max"]); ds.append(B["dist"].mean())
        if k == 0:
            first.update({"day1_n_dep": int(B["n"]), "day1_dep_wait_mean_s": round_half_up(B["dep_wait"].mean(), 4),
                          "day1_ret_wait_mean_min": round_half_up(B["ret_wait"].mean() / 60, 4),
                          "day1_clear_min": round_half_up(B["clear_s"] / 60, 4)})
    got = dict(first)
    got.update({
        "n_dep_mean": round_half_up(np.mean(nd), 4),
        "dep_wait_mean_s": round_half_up(np.mean(dw), 4),
        "ret_wait_mean_min": round_half_up(np.mean(rw) / 60, 4),
        "clear_mean_min": round_half_up(np.mean(clr), 4),
        "clear_min_max_min": [round_half_up(np.min(clr), 4), round_half_up(np.max(clr), 4)],
        "dep_svc_mean_s": round_half_up(np.mean(dsv), 4),
        "ret_svc_mean_s": round_half_up(np.mean(rsv), 4),
        "dist_mean_m": round_half_up(np.mean(ds), 4),
        "dep_line_max_mean": round_half_up(np.mean(dl), 4),
        "ret_line_max_mean": round_half_up(np.mean(rl), 4),
    })
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
