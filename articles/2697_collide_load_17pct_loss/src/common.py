"""共通：フォント・保存先・企画159の共通の場（場の種2697）"""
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

# ---------------- 企画159 共通の場（場の種2697） ----------------
# 架空の「たくさんの機器が1つの通り道へ短い知らせを送る」場。知らせの長さは1枠＝10ms。
# 2つ以上の知らせが少しでも重なると（送り始めの差が10ms未満）、重なった知らせは全部消える。
# 時刻は ms の小数（float64）。1回＝1時間（3,600,000ms）。回どうしはつながず、1時間の端の外は数えない。
FIELD_SEED = 2697
RUNS = 20                      # 1時間を20回（20時間ぶん）
N_DEV = 1000                   # 機器1,000台
RATE_PER_MIN = 1.0             # 1台が1分に送る回数の平均（でたらめに起きる回数：1時間の個数は平均60の、間隔が記憶のない形）
MSG_MS = 10.0                  # 1つの知らせの長さ＝1枠＝10ms
HOUR_MS = 3_600_000.0
CLOCK_MIN_MS = 5000.0          # 分の時計のずれ：台ごとに一様 −5,000〜+5,000ms（場面7）
CLOCK_SLOT_MS = 5.0            # 枠の時計のずれ：台ごとに一様 −5〜+5ms（場面8）
JITTER_MS = 1.0                # 「すぐ送り直す」ときの準備の時間：一様0〜1ms（場面4）
RAND_WAIT_MS = 100.0           # でたらめに待つ：一様0〜100ms（場面5・12）
DOUBLE_FIRST_MS = 10.0         # 2倍にする決まり：k回目の失敗のあと一様0〜min(10×2^(k−1), 1280)ms
DOUBLE_CAP_MS = 1280.0

FIELD_EXPECTED = {            # field_check() の値（KBRIEF_159.md の「共通の場の確かめの値」）
    "run1_n": 60233, "run1_first3_ms": [9.1866, 15.6928, 88.1164], "run1_first3_dev": [387, 346, 336],
    "run1_cmin_first3": [2426.0348, -75.4097, 284.4577], "run1_cslot_first3": [1.1883, 1.0264, 3.9599],
    "n_total": 1199080, "n_mean": 59954.0, "use_pct_mean": 16.6539, "lost_pure_pct": 28.3663, "lost_slot_pct": 15.3857,
    "lost_pure_run_mean": 28.366, "clusters_total": 155866, "lost_in_clusters": 340135,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_run(rng, n_dev=N_DEV, rate=RATE_PER_MIN, hour_ms=HOUR_MS):
    """1時間ぶんを引く（この順）：①台ごとの個数 poisson(rate×60)（n_dev個）②送りたくなる時刻 一様[0,hour_ms)（合計個数）
    ③分の時計のずれ 一様±5,000ms（n_dev個）④枠の時計のずれ 一様±5ms（n_dev個）。
    rate は数でも、台ごとの配列でもよい。返り値の t・dev は時刻の順に並べたもの"""
    lam = np.broadcast_to(np.asarray(rate, dtype=float) * hour_ms / 60000.0, (n_dev,))
    cnt = rng.poisson(lam)
    t = rng.random(int(cnt.sum())) * hour_ms
    dev = np.repeat(np.arange(n_dev), cnt)
    cmin = rng.uniform(-CLOCK_MIN_MS, CLOCK_MIN_MS, n_dev)
    cslot = rng.uniform(-CLOCK_SLOT_MS, CLOCK_SLOT_MS, n_dev)
    o = np.argsort(t, kind="stable")
    return {"t": t[o], "dev": dev[o], "cnt": cnt, "cmin": cmin, "cslot": cslot}


def make_field(seed=FIELD_SEED, runs=RUNS, n_dev=N_DEV, rate=RATE_PER_MIN, hour_ms=HOUR_MS):
    """共通の場：runs 回ぶんの make_run（1つの乱数の流れから順に引く）"""
    rng = np.random.default_rng(seed)
    return [make_run(rng, n_dev, rate, hour_ms) for _ in range(runs)]


def collide(start, msg=MSG_MS):
    """送り始めの時刻（どの順でもよい）→ ぶつかったか（bool、同じ並び）。前か後ろの知らせとの差が msg 未満ならぶつかり"""
    s = np.asarray(start, dtype=float)
    o = np.argsort(s, kind="stable"); x = s[o]
    g = np.diff(x) < msg
    hit = np.zeros(len(x), bool)
    hit[1:] |= g; hit[:-1] |= g
    out = np.empty(len(x), bool); out[o] = hit
    return out


def clusters(start, msg=MSG_MS):
    """重なりのつながった塊：2つ以上の塊ごとの知らせの数（ぶつかりの回数＝塊の数、消えた知らせ＝合計）"""
    x = np.sort(np.asarray(start, dtype=float))
    brk = np.r_[True, np.diff(x) >= msg]
    sizes = np.diff(np.r_[np.flatnonzero(brk), len(x)])
    return sizes[sizes >= 2]


def slot_start(t, msg=MSG_MS):
    """枠の初めにそろえる：送りたくなった時刻のあとの最初の枠の初め（ちょうど枠の初めならその枠）"""
    return np.ceil(np.asarray(t) / msg) * msg


def slot_collide(t, msg=MSG_MS):
    """枠にそろえたときのぶつかり：同じ枠に2つ以上"""
    k = np.ceil(np.asarray(t) / msg).astype(np.int64)
    u, inv, c = np.unique(k, return_inverse=True, return_counts=True)
    return c[inv] >= 2


def sim_retry(t0, rng, wait="rand", max_retry=None, msg=MSG_MS, jitter=JITTER_MS, rand_ms=RAND_WAIT_MS,
              dbl_first=DOUBLE_FIRST_MS, dbl_cap=DOUBLE_CAP_MS, t_end=None):
    """送り直しのある場（好きな時に送る、時刻の順に1つずつ進める）。
    t0：知らせの最初の送り始め（時刻の順）。失敗した知らせは、自分の送り終わり（始め＋10ms）から待ってから送り直す。
    wait="now"：一様0〜jitter ms、"rand"：一様0〜rand_ms、"double"：k回目の失敗のあと一様0〜min(dbl_first×2^(k−1), dbl_cap)。
    待ちの乱数は失敗が決まった順に rng.random() を1つずつ引く。max_retry：送り直しの上限回数（None は上限なし）。
    t_end：この時刻以降に始まる送り直しは送らない（None は上限なし）。
    返り値：msg ごとの done（届いた時刻の送り終わり、届かなければ nan）、tries（送った回数）、
    全送信の start・ok・msg_id・k（何回目か、0が最初）"""
    import heapq
    from collections import deque
    n = len(t0)
    done = np.full(n, np.nan); tries = np.zeros(n, np.int64)
    S, OK, MID, K = [], [], [], []
    heap = []                      # (start, msg_id, k) の送り直し
    i = 0
    open_tx = deque()              # まだ結果の決まっていない送信の番号（S の添え字）
    last_start = -1e18; last_idx = -1
    def finalize(upto):
        # 送り終わり（start+msg）が upto 以下の送信の結果を決め、失敗なら送り直しを入れる
        while open_tx and S[open_tx[0]] + msg <= upto:
            j = open_tx.popleft()
            m = MID[j]; k = K[j]
            if OK[j]:
                done[m] = S[j] + msg
            else:
                if max_retry is not None and k >= max_retry:
                    continue
                if wait == "now":
                    w = rng.random() * jitter
                elif wait == "rand":
                    w = rng.random() * rand_ms
                else:
                    w = rng.random() * min(dbl_first * 2.0 ** min(k, 30), dbl_cap)
                ns = S[j] + msg + w
                if t_end is None or ns < t_end:
                    heapq.heappush(heap, (ns, m, k + 1))
    t0 = np.asarray(t0, dtype=float).tolist()
    while True:
        cand_new = t0[i] if i < n else np.inf
        cand_re = heap[0][0] if heap else np.inf
        s = min(cand_new, cand_re)
        if s == np.inf:
            finalize(np.inf)
            if not heap:
                break
            continue
        if open_tx and S[open_tx[0]] + msg <= s:
            finalize(s)
            continue
        if cand_re <= cand_new:
            s, m, k = heapq.heappop(heap)
        else:
            s, m, k = t0[i], i, 0; i += 1
        j = len(S)
        S.append(s); OK.append(True); MID.append(m); K.append(k); tries[m] += 1
        if s - last_start < msg:
            OK[j] = False
            for q in open_tx:
                if s - S[q] < msg:
                    OK[q] = False
        last_start = s
        open_tx.append(j)
    return {"done": done, "tries": tries, "start": np.array(S), "ok": np.array(OK), "msg_id": np.array(MID),
            "k": np.array(K)}


def sim_backlog(n_dev, rng, t_end, msg=MSG_MS, ready_ms=DOUBLE_FIRST_MS, dbl_first=DOUBLE_FIRST_MS, dbl_cap=DOUBLE_CAP_MS):
    """送るものが常にたまっている n_dev 台（場面6）。待つ時間を2倍にする決まり、送り直しの上限なし。
    どの台も、前の知らせが届いた時刻（送り終わり）から一様0〜ready_ms 待って次の知らせを送る（最初の知らせも0から同じ）。
    k回目の失敗のあとは送り終わりから一様0〜min(dbl_first×2^(k−1), dbl_cap) 待つ。届いたら失敗の数を0に戻す。
    乱数は、最初に台の順に n_dev 個、そのあと結果が決まった順に1つずつ引く。
    返り値：届いた知らせの (台, 届いた時刻, その知らせの失敗の回数) の配列と、全送信の数"""
    import heapq
    from collections import deque
    heap = [(rng.random() * ready_ms, d) for d in range(n_dev)]
    heapq.heapify(heap)
    fails = [0] * n_dev
    S, D, OK = [], [], []
    open_tx = deque(); last = -1e18
    dev_out, t_out, f_out = [], [], []
    while True:
        s = heap[0][0] if heap else np.inf
        if open_tx and S[open_tx[0]] + msg <= s:
            j = open_tx.popleft(); d = D[j]; e = S[j] + msg
            if OK[j]:
                dev_out.append(d); t_out.append(e); f_out.append(fails[d]); fails[d] = 0
                w = rng.random() * ready_ms
            else:
                fails[d] += 1
                w = rng.random() * min(dbl_first * 2.0 ** min(fails[d] - 1, 30), dbl_cap)
            if e + w < t_end:
                heapq.heappush(heap, (e + w, d))
            continue
        if s == np.inf:
            break
        s, d = heapq.heappop(heap)
        j = len(S); S.append(s); D.append(d); OK.append(True)
        if s - last < msg:
            OK[j] = False
            for q in open_tx:
                if s - S[q] < msg:
                    OK[q] = False
        last = s
        open_tx.append(j)
    return {"dev": np.array(dev_out), "t": np.array(t_out), "fails": np.array(f_out), "sends": len(S)}


def pair_walk(rng, n_pair, jit=JITTER_MS, max_round=200000):
    """2台だけがぶつかったあと、どちらも送り終わりから一様0〜jit ms 待って送り直す（場面4）。
    乱数：最初に2台目のずれ d＝一様0〜10ms を n_pair 個、そのあと回ごとに、まだぶつかっている組の数だけ 1台目・2台目の順に引く。
    返り値：ぶつかった回数（最初の1回を含む）、1台目・2台目の待ち（最初の送り始めから届いた送り終わりまで、ms）、上限まで残った組の数"""
    d = rng.random(n_pair) * MSG_MS            # 2台目の送り始め − 1台目（ぶつかった最初の送り）
    rounds = np.ones(n_pair, np.int64)          # ぶつかった回数（最初の1回を含む）
    tA = np.zeros(n_pair); tB = d.copy()        # 今の送り始め
    act = np.arange(n_pair)
    for _ in range(max_round):
        if len(act) == 0: break
        uA = rng.random(len(act)) * jit; uB = rng.random(len(act)) * jit
        tA[act] += MSG_MS + uA; tB[act] += MSG_MS + uB
        hit = np.abs(tB[act] - tA[act]) < MSG_MS
        rounds[act[hit]] += 1
        act = act[hit]
    return rounds, tA + MSG_MS, tB + MSG_MS - d, len(act)


def make_swing(seed, runs=RUNS, n_dev=N_DEV, hi=1.5, lo=0.5, seg_min=10):
    """送る量が seg_min 分ごとに平均の hi 倍と lo 倍を行き来する場（場面11、0分から hi 倍で始める）。
    乱数：回ごとに ①台×区間の個数 poisson(1×倍率×seg_min)（台の順、区間の順）②区間の中の位置 一様。返り値：回ごとの送り始めの時刻（並べたもの）"""
    rng = np.random.default_rng(seed); res = []
    nseg = int(60 // seg_min); seg_ms = seg_min * 60000.0
    mult = np.array([hi if k % 2 == 0 else lo for k in range(nseg)])
    for _ in range(runs):
        cnt = rng.poisson(RATE_PER_MIN * mult * seg_min, (n_dev, nseg))        # 台×区間の個数
        seg = np.tile(np.arange(nseg), n_dev).reshape(n_dev, nseg)
        sg = np.repeat(seg.ravel(), cnt.ravel())
        t = sg * seg_ms + rng.random(len(sg)) * seg_ms
        res.append(np.sort(t))
    return res


def field_check(field=None):
    """共通の場の確かめの値（好きな時に送る・枠にそろえる、送り直しなし）"""
    F = make_field() if field is None else field
    r0 = F[0]
    n = np.array([len(r["t"]) for r in F])
    use = n * MSG_MS / HOUR_MS * 100
    lost_p = np.array([collide(r["t"]).mean() for r in F]) * 100
    lost_s = np.array([slot_collide(r["t"]).mean() for r in F]) * 100
    allc = np.concatenate([clusters(r["t"]) for r in F])
    tot = n.sum()
    lp = sum(collide(r["t"]).sum() for r in F); ls = sum(slot_collide(r["t"]).sum() for r in F)
    return {
        "run1_n": int(n[0]), "run1_first3_ms": [round_half_up(x, 4) for x in r0["t"][:3]],
        "run1_first3_dev": [int(x) for x in r0["dev"][:3]],
        "run1_cmin_first3": [round_half_up(x, 4) for x in r0["cmin"][:3]],
        "run1_cslot_first3": [round_half_up(x, 4) for x in r0["cslot"][:3]],
        "n_total": int(tot), "n_mean": round_half_up(n.mean(), 4),
        "use_pct_mean": round_half_up(use.mean(), 4),
        "lost_pure_pct": round_half_up(lp / tot * 100, 4),
        "lost_slot_pct": round_half_up(ls / tot * 100, 4),
        "lost_pure_run_mean": round_half_up(lost_p.mean(), 4),
        "clusters_total": int(len(allc)), "lost_in_clusters": int(allc.sum()),
    }


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
