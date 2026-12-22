"""共通：フォント・保存先・企画167の共通の場（場の種2793）"""
from pathlib import Path
import logging, warnings
import heapq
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

# ---------------- 企画167 共通の場（場の種2793） ----------------
# 架空の処理の流れ：相手（客）ごとの架空の注文・メッセージが来る。同じ相手の件は来た順に、
# 別の相手どうしは並べて流す。時間は ms の小数（刻みを置かない連続の時刻）。お金の取引・残高の例にしない。
FIELD_SEED = 2793
T_SEC = 3600                   # 1回＝1時間
RATE = 600                     # 1秒の件数（既定）
N_KEYS = 1000                  # 相手の数（既定）
TOP_SHARE = 0.20               # いちばん多い相手に件数の2割
TAIL_S = 0.8                   # 2番目以下の相手の重み ∝ k^(-0.8)（k＝2〜相手の数、合わせて8割）
ID_SPACE = 1_000_000           # 相手の印は 0〜999,999 の整数（重ならない）
S_MEAN = 5.0                   # 1件の時間の平均 5ms
S_SIG = 1.0                    # 右に長い山（対数をとると左右対称の山。その幅1.0）
S_MU = float(np.log(S_MEAN) - S_SIG ** 2 / 2)
LANES = 16                     # 流す列の数（既定）
ORDER_SIZE = 5                 # 場面7：1つの注文＝同じ相手の続いた5件
FAIL_P = 0.01                  # 場面8：失敗する件の割合（④＜0.01）


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _rng(k, seed=FIELD_SEED):
    return np.random.default_rng([seed, k])


def popularity(n_keys=N_KEYS, top=TOP_SHARE, s=TAIL_S):
    """多い順（0始まり）の相手ごとの件数の割合 p（合計1）。0番目＝top、1番目以下は (1−top) を k^(−s)（k＝2〜n）で分ける。
    top=None なら全部を k^(−s)（k＝1〜n）で分ける（確かめ用）。s=0・top=None で偏りなし"""
    if top is None:
        w = np.arange(1, n_keys + 1, dtype=float) ** (-s)
        return w / w.sum()
    w = np.arange(2, n_keys + 1, dtype=float) ** (-s)
    return np.concatenate(([top], (1 - top) * w / w.sum()))


def key_ids(n_keys=N_KEYS, seed=FIELD_SEED):
    """多い順 r の相手の印（乱数⓪：0〜999,999 の並べ替えの最初の n 個）。相手の数を変えても、上から r 番目の印は同じ"""
    return _rng(0, seed).permutation(ID_SPACE)[:n_keys].astype(np.int64)


def S_draw(z, mean=S_MEAN, sig=S_SIG):
    """1件の時間（ms）＝exp(ln(平均)−幅²÷2＋幅×z)"""
    return np.exp(np.log(mean) - sig ** 2 / 2 + sig * np.asarray(z))


def order_ids(key, seed=FIELD_SEED, size=ORDER_SIZE):
    """場面7：注文の印。同じ相手の件を来た順に size 件ずつ1つの注文にまとめ、(相手の印, 何番目の注文) から
    決まった混ぜ方で 0〜2^31−1 の整数を作る（乱数は使わない）"""
    key = np.asarray(key, dtype=np.int64)
    o = np.argsort(key, kind="stable")
    ks = key[o]
    first = np.r_[True, ks[1:] != ks[:-1]]
    grp_start = np.maximum.accumulate(np.where(first, np.arange(len(ks)), 0))
    pos = np.empty(len(key), dtype=np.int64)
    pos[o] = np.arange(len(ks)) - grp_start                # 同じ相手の中で何件目か（0始まり）
    x = (key.astype(np.uint64) * np.uint64(1_000_003) + (pos // size).astype(np.uint64) + np.uint64(seed))
    with np.errstate(over="ignore"):                         # 決まった混ぜ方（64bit の掛け算と桁送り）
        x ^= x >> np.uint64(33); x *= np.uint64(0xff51afd7ed558ccd)
        x ^= x >> np.uint64(33); x *= np.uint64(0xc4ceb9fe1a85ec53)
        x ^= x >> np.uint64(33)
    return (x & np.uint64(0x7fffffff)).astype(np.int64)


def make_field(rate=RATE, seconds=T_SEC, n_keys=N_KEYS, seed=FIELD_SEED, top=TOP_SHARE, s=TAIL_S):
    """処理の流れを作る。乱数は配列ごとに別の流れ（np.random.default_rng([seed, k])）から引く：
    ⓪ 相手の印：permutation(1,000,000) の最初の n_keys 個（多い順に当てる）
    ① 来る間隔のもと：standard_exponential。i 件目の来る時刻＝(①の1〜i 番目の和)÷rate×1000 ms
    ② 1件の時間のもと z：standard_normal。1件の時間＝exp(ln5−0.5＋1.0×z) ms（平均5ms）
    ③ 相手のもと：random(件数)。多い順の累積の割合で searchsorted(side='right') → 多い順 r → ⓪で印
    ④ 失敗のもと：random(件数)（場面8。④＜0.01 なら失敗する件）
    どの流れも、件数が変わっても i 件目の値は同じ（1秒の件数を変えても i 件目の時間・相手の多い順は同じ）。
    返り値 dict：t（来る時刻 ms）、S（1件の時間 ms）、rank（相手の多い順 0始まり）、key（相手の印）、u（④）、
    ids（多い順の印）、p（多い順の割合）、rate、seconds、n_keys"""
    T = seconds * 1000.0
    m = int(rate * seconds + 10 * np.sqrt(rate * seconds) + 50)
    t = np.cumsum(_rng(1, seed).standard_exponential(m)) / rate * 1000.0
    n = int(np.searchsorted(t, T, side="left"))          # 来る時刻が1時間より前の件
    t = t[:n]
    S = S_draw(_rng(2, seed).standard_normal(n))
    p = popularity(n_keys, top, s)
    cdf = np.cumsum(p)
    rank = np.minimum(np.searchsorted(cdf, _rng(3, seed).random(n), side="right"), n_keys - 1).astype(np.int32)
    ids = key_ids(n_keys, seed)
    u = _rng(4, seed).random(n)
    return {"t": t, "S": S, "rank": rank, "key": ids[rank], "u": u, "ids": ids, "p": p,
            "rate": rate, "seconds": seconds, "n_keys": n_keys}


def lane_of(key, L=LANES):
    """印を列の数で割った余りで列を決める"""
    return np.asarray(key, dtype=np.int64) % L


def fifo_lanes(t, S, lane=None, ready=None, free0=None):
    """列ごとに、入った順に1件ずつ流す（来た順に並んで待つ）。
    lane：列の番号（None なら全件が1つの列。相手の印を渡せば「相手ごとに1列」＝ほかの相手を待たない）。
    ready：列に入れる時刻（None なら来た時刻 t）。列の中の順は ready の早い順（同じなら来た順）。
    free0：dict {列の番号: その列が空く時刻}（場面6 の切りかえ用。なければ0）。
    1件の始め＝max(列に入れる時刻, 同じ列の前の件の終わり)、終わり＝始め＋時間。
    返り値 dict：wait（来た時刻から始めまで ms）、start、end"""
    t = np.asarray(t, float); S = np.asarray(S, float)
    A = t if ready is None else np.asarray(ready, float)
    n = len(t)
    if lane is None:
        lane = np.zeros(n, dtype=np.int64)
    lane = np.asarray(lane)
    o = np.lexsort((np.arange(n), A, lane))
    ls = lane[o]
    cut = np.flatnonzero(ls[1:] != ls[:-1]) + 1
    start = np.empty(n); end = np.empty(n)
    for idx in np.split(o, cut):
        a = A[idx]; s = S[idx]
        C = np.cumsum(s)
        M = np.maximum.accumulate(a - (C - s))
        f0 = 0.0 if free0 is None else float(free0.get(int(lane[idx[0]]), 0.0))
        D = C + np.maximum(M, f0)
        st = np.maximum(a, np.r_[f0, D[:-1]])            # 始め＝max(入れる時刻, 前の件の終わり)（待たない件の待ちをちょうど0にする）
        start[idx] = st
        end[idx] = st + s
    return {"wait": start - t, "start": start, "end": end}


def sim_pool(t, S, C=LANES, key=None):
    """C 本の流し手が、空いたらすぐ次の件を取る形（共有の待ち行列）。
    key=None：件ごとに空いた流し手へ回す（来た順。相手の順番は守らない）。
    key あり：同じ相手の件は1件ずつ来た順に（その相手の前の件が終わるまで次を始めない）。空いた流し手は、
    始められる件のうち来た時刻のいちばん早い件を取る。
    返り値 dict：wait、start、end、busy_max（同時に動いていた流し手の最大）"""
    t = np.asarray(t, float); S = np.asarray(S, float)
    n = len(t)
    start = np.empty(n)
    tl = t.tolist(); Sl = S.tolist()
    if key is None:
        free = [0.0] * C
        heapq.heapify(free)
        st = [0.0] * n
        for i in range(n):
            f = heapq.heappop(free)
            s0 = tl[i] if tl[i] > f else f
            st[i] = s0
            heapq.heappush(free, s0 + Sl[i])
        start[:] = st
        end = start + S
        return {"wait": start - t, "start": start, "end": end, "busy_max": None}
    kl = np.asarray(key).tolist()
    st = [0.0] * n
    done = []                  # (終わる時刻, 件)
    ready = []                 # (来た時刻, 件)：始められる相手の先頭の件
    waitq = {}                 # 相手 → 待っている件の並び（先頭から）
    busy = set()
    nfree = C
    busy_max = 0
    i = 0
    INF = float("inf")
    while i < n or done:
        ta = tl[i] if i < n else INF
        td = done[0][0] if done else INF
        if td <= ta:           # 終わりを先に（同じ時刻なら終わりが先）
            tau, j = heapq.heappop(done)
            k = kl[j]
            busy.discard(k); nfree += 1
            q = waitq.get(k)
            if q:
                heapq.heappush(ready, (tl[q[0]], q[0]))
            while nfree and ready:
                _, j2 = heapq.heappop(ready)
                k2 = kl[j2]
                waitq[k2].pop(0)
                st[j2] = tau
                busy.add(k2); nfree -= 1
                heapq.heappush(done, (tau + Sl[j2], j2))
        else:
            k = kl[i]
            if k in busy:
                waitq.setdefault(k, []).append(i)
            elif nfree:
                st[i] = ta
                busy.add(k); nfree -= 1
                heapq.heappush(done, (ta + Sl[i], i))
            else:
                q = waitq.setdefault(k, [])
                q.append(i)
                if len(q) == 1:
                    heapq.heappush(ready, (ta, i))
            i += 1
        if C - nfree > busy_max:
            busy_max = C - nfree
    start[:] = st
    end = start + S
    return {"wait": start - t, "start": start, "end": end, "busy_max": busy_max}


def sim_retry_requeue(t, S, lane, fail, n_retry=3, gap=10.0):
    """場面8：失敗する件（fail＝True）は、1回目と続く n_retry−1 回のやり直しで失敗し、n_retry 回目のやり直しで済む
    （全部で n_retry＋1 回試す。どの回も同じ時間 S）。失敗した回の終わりから gap ms 後に、同じ列の後ろへ入れ直す
    （止めずに後ろへ回す）。列の中は入れた時刻の早い順（同じなら入れた順）。
    返り値 dict：wait（来た時刻から1回目の始めまで）、end（最後に済んだ時刻）、tries（試した回数）"""
    t = np.asarray(t, float); S = np.asarray(S, float); lane = np.asarray(lane); fail = np.asarray(fail, bool)
    n = len(t)
    first = np.empty(n); end = np.empty(n)
    o = np.lexsort((np.arange(n), t, lane))
    ls = lane[o]
    cut = np.flatnonzero(ls[1:] != ls[:-1]) + 1
    for idx in np.split(o, cut):
        h = [(t[j], c, j, 0) for c, j in enumerate(idx.tolist())]
        heapq.heapify(h)
        seq = len(h)
        f = 0.0
        while h:
            r, _, j, k = heapq.heappop(h)
            s0 = r if r > f else f
            if k == 0:
                first[j] = s0
            f = s0 + S[j]
            if fail[j] and k < n_retry:
                heapq.heappush(h, (f + gap, seq, j, k + 1)); seq += 1
            else:
                end[j] = f
    return {"wait": first - t, "end": end, "tries": np.where(fail, n_retry + 1, 1)}


def inversions(t, end, key):
    """同じ相手で、先に来た件より後に来た件が先に済んだ組の数（来た順と済んだ順の入れかわり）。
    相手ごとに来た順に並べ、後の件の終わりより遅く終わる前の件を数える"""
    t = np.asarray(t); end = np.asarray(end); key = np.asarray(key)
    o = np.lexsort((t, key))
    ks = key[o]; es = end[o]
    cut = np.flatnonzero(ks[1:] != ks[:-1]) + 1
    tot = 0
    for g in np.split(np.arange(len(o)), cut):
        e = es[g]
        if len(e) < 2:
            continue
        pm = np.maximum.accumulate(np.r_[-np.inf, e[:-1]])
        cand = np.flatnonzero(pm > e)
        for i in cand.tolist():
            tot += int((e[:i] > e[i]).sum())
    return tot


def field_check(raw=False):
    """共通の場（1秒600件・1時間・相手1,000・列16）を作って確かめの値を出す。raw=True なら丸める前の値"""
    F = make_field()
    t, S, key, rank = F["t"], F["S"], F["key"], F["rank"]
    R = (lambda x: float(x)) if raw else (lambda x: round_half_up(x, 4))
    ln = lane_of(key)
    hot = int(lane_of(F["ids"][0]))
    lf = fifo_lanes(t, S, ln)
    pk = fifo_lanes(t, S, key)
    cnt = np.bincount(ln, minlength=LANES)
    got = {
        "n": int(len(t)),
        "t_first3": [R(v) for v in t[:3]],
        "S_first3": [R(v) for v in S[:3]],
        "rank_first3": [int(v) for v in rank[:3]],
        "key_first3": [int(v) for v in key[:3]],
        "ids_top3": [int(v) for v in F["ids"][:3]],
        "hot_lane": hot,
        "top_share_pct": R(100 * np.mean(rank == 0)),
        "S_mean": R(S.mean()), "S_median": R(np.median(S)),
        "hot_lane_share_pct": R(100 * cnt[hot] / len(t)),
        "keys_in_hot_lane": int((lane_of(F["ids"]) == hot).sum()),
        "lane16_wait_mean": R(lf["wait"].mean()),
        "lane16_wait_hot_lane": R(lf["wait"][ln == hot].mean()),
        "lane16_wait_gt0_pct": R(100 * np.mean(lf["wait"] > 0)),
        "lane16_wait_p99": R(q_inv(lf["wait"], 0.99)),
        "perkey_wait_mean": R(pk["wait"].mean()),
        "order_first3": [int(v) for v in order_ids(key)[:3]],
        "fail_n": int((F["u"] < FAIL_P).sum()),
    }
    return got


FIELD_EXPECTED = {"n": 2159914, "t_first3": [0.1895, 1.8349, 2.0916], "S_first3": [0.7948, 0.9972, 3.7763], "rank_first3": [305, 493, 9], "key_first3": [579208, 706075, 869828], "ids_top3": [887438, 879153, 485629], "hot_lane": 14, "top_share_pct": 19.9902, "S_mean": 5.0024, "S_median": 3.0334, "hot_lane_share_pct": 22.9154, "keys_in_hot_lane": 57, "lane16_wait_mean": 4.4668, "lane16_wait_hot_lane": 14.7788, "lane16_wait_gt0_pct": 28.6833, "lane16_wait_p99": 67.5306, "perkey_wait_mean": 2.1181, "order_first3": [1367375269, 533825958, 2007997757], "fail_n": 21730}   # field_check() の値（企画の詳しい決まり の表と同じ）

if __name__ == "__main__":
    import json, time
    t0 = time.time()
    g1 = field_check(); t1 = time.time()
    g2 = field_check(); t2 = time.time()
    print(json.dumps(g1, ensure_ascii=False))
    print(json.dumps(field_check(raw=True), ensure_ascii=False))
    print("same_twice", g1 == g2, "expected_equal", (g1 == FIELD_EXPECTED) if FIELD_EXPECTED else None,
          f"{t1 - t0:.1f}s {t2 - t1:.1f}s")
