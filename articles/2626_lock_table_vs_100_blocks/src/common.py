"""共通：フォント・保存先・企画153の共通の場（場の種2625）"""
from pathlib import Path
import logging, warnings
import heapq
from collections import deque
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

# ---------------- 企画153 共通の場（場の種2625） ----------------
# 架空の「在庫の数・予約の記録」を持つ表（データ10,000件）に、架空の処理が来る。
# 1件の処理は表のデータを1〜5件触り、触るデータにロック（使用中の印）をかけて、仕事が終わるまで持つ。
# 時間は ms の小数（刻みを置かない連続の時刻）。お金の取引・残高の例にしない。
FIELD_SEED = 2625
T_SEC = 3600                   # 1回＝1時間
N_ITEMS = 10_000               # 表のデータ 10,000件（番号0〜9,999）
ZIPF_S = 0.9                   # よく触る順の k 番目のデータを触る重み ∝ k^(-0.9)
K_MAX = 5                      # 1件の処理が触るデータの数の上限（5回分を引いておく）
HOLD_MEAN = 2.0                # ロックを持つ時間（1件の仕事の時間）の平均 2ms
HOLD_SIG = 0.75                # 右に長い山（対数をとると左右対称の山。その幅 0.75）
HOLD_MU = float(np.log(HOLD_MEAN) - HOLD_SIG ** 2 / 2)
BLOCK = 100                    # データの塊：番号を100件ずつ（塊100個）
RATE = 400                     # 既定の1秒の件数



def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _rng(k, seed=FIELD_SEED):
    return np.random.default_rng([seed, k])


def popularity(s=ZIPF_S, n=N_ITEMS):
    """よく触る順（0始まり）ごとの触る割合 p（合計1）"""
    w = np.arange(1, n + 1, dtype=float) ** (-s)
    return w / w.sum()


def rank_to_item(seed=FIELD_SEED, n=N_ITEMS):
    """よく触る順 r のデータの番号（乱数①：番号の並べ替え）。よく触るデータは番号の上でばらばらに散る"""
    return _rng(0, seed).permutation(n)


def make_field(rate=RATE, seconds=T_SEC, seed=FIELD_SEED, s=ZIPF_S):
    """処理を作る。乱数は配列ごとに別の流れ（np.random.default_rng([seed, k])）から引く：
    ⓪ 番号の並べ替え（よく触る順→データの番号） permutation(10,000)
    ① 来る間隔のもと：standard_exponential。i 件目の来る時刻＝(①の1〜i 番目の和)÷rate×1000 ms
    ② 持つ時間のもと z：standard_normal。持つ時間＝exp(HOLD_MU＋0.75×z) ms（平均2ms）
    ③ 触るデータのもと：random((件数, 5))。よく触る順の累積の割合で searchsorted(side='right') → 順 → ⓪で番号
    ④ 読むだけかのもと：random(件数)（場面9。u＜読む割合 なら読むだけ）
    どの流れも、件数が変わっても i 件目の値は同じ（1秒の件数を変えても、i 件目の持つ時間・触るデータは同じ）。
    返り値 dict：t（来る時刻 ms）、S（持つ時間 ms）、item（件数×5、番号）、rank（件数×5、よく触る順 0始まり）、u_read、rate、seconds"""
    T = seconds * 1000.0
    m = int(rate * seconds + 10 * np.sqrt(rate * seconds) + 50)
    g = _rng(1, seed).standard_exponential(m)
    t = np.cumsum(g) / rate * 1000.0
    n = int(np.searchsorted(t, T, side="left"))          # 来る時刻が1時間より前の件
    t = t[:n]
    z = _rng(2, seed).standard_normal(n)
    S = np.exp(HOLD_MU + HOLD_SIG * z)
    cdf = np.cumsum(popularity(s))
    r3 = _rng(3, seed)
    rank = np.empty((n, K_MAX), dtype=np.int32)
    for a in range(0, n, 400_000):                    # メモリを抑えるため40万件ずつ引く（引く順は1度に引くのと同じ）
        b = min(n, a + 400_000)
        rank[a:b] = np.minimum(np.searchsorted(cdf, r3.random((b - a, K_MAX)), side="right"), N_ITEMS - 1)
    item = rank_to_item(seed).astype(np.int32)[rank]
    u_read = _rng(4, seed).random(n)
    return {"t": t, "S": S, "item": item, "rank": rank, "u_read": u_read, "rate": rate, "seconds": seconds}


def locksets(item, K, order="drawn"):
    """1件の処理がロックをかけるデータの並び（件数×K の整数の表、使わない所は −1）。③の最初の K 回分から同じ番号を除き
    （初めの1回を残し、−1 は右へ寄せる）、order='drawn' は引いた順（取る順がばらばら）、'sorted' は番号の小さい順にそろえる"""
    a = np.array(item[:, :K], dtype=np.int32)
    if order == "sorted":
        a = np.sort(a, axis=1)
    dup = np.zeros(a.shape, dtype=bool)
    for j in range(1, K):
        dup[:, j] = (a[:, :j] == a[:, j:j + 1]).any(axis=1)
    rows = np.flatnonzero(dup.any(axis=1))
    for i in rows.tolist():
        keep = a[i][~dup[i]]
        a[i] = -1
        a[i, :len(keep)] = keep
    return a


def lock_count(L):
    """1件がロックをかけるデータの数"""
    return (np.asarray(L) >= 0).sum(axis=1)


def fifo_single(t, S, key=None):
    """1件が1つのロックだけを取るとき（表全体に1つ／塊ごと／1件ずつで K=1）の、来た順に並んで待つ決まりの待ち。
    key：ロックの番号（None なら全件が1つのロック）。ロックごとに 始め＝max(来た時刻, 前の件の終わり)、終わり＝始め＋持つ時間。
    返り値：wait（待ち ms）、end（終わる時刻 ms）"""
    t = np.asarray(t, float); S = np.asarray(S, float)
    n = len(t)
    wait = np.zeros(n); end = np.zeros(n)
    if key is None:
        groups = [np.arange(n)]
    else:
        key = np.asarray(key)
        o = np.argsort(key, kind="stable")
        ks = key[o]
        cut = np.flatnonzero(np.diff(ks)) + 1
        groups = np.split(o, cut)
    for idx in groups:
        A = t[idx]; s = S[idx]
        C = np.cumsum(s)
        M = np.maximum.accumulate(A - (C - s))
        D = C + M
        prevD = np.concatenate(([-np.inf], D[:-1]))
        w = np.maximum(0.0, prevD - A)
        wait[idx] = w
        end[idx] = A + w + s
    return {"wait": wait, "end": end}


def sim_locks(S, locks, t=None, C=None, T_end=None, overhead=0.0, extra=None, deadlock=True, retry_delay=0.0):
    """ロックを1件ずつ（データごと）に持つ決まりの出来事の進め方（来た順に並んで待つ、書くロックだけ）。
    locks：locksets() の表（件数×K、−1 は使わない）。1件の処理は、その行の順に1つずつロックを取る。
    1つ取ったら 仕事の時間÷(ロックの数) 進めて次を取り、最後のロックを取ったあと残りの仕事を済ませて、全部のロックを一度に外す。
    仕事の時間＝S[i]＋overhead×2×(ロックの数)（取る・外す手間）＋extra[i]（ロックを持ったまま済ませる別の処理）。
    t を渡すと来る時刻どおり（開いた形）。C を渡すと C 件を同時に進め、1件終わるとすぐ次の件を始める（閉じた形、T_end ms まで）。
    互いに待ち合う（取りたいロックの持ち主をたどると自分に戻る）と、取りにいった側をやり直す（持っているロックを外し、
    retry_delay ms 後に1つ目から取り直す。仕事はやり直しの分だけ足される）。deadlock=False なら確かめない（そろえた順で使う）。
    返り値 dict：start（初めて始めた時刻）、end（終わった時刻、終わらなければ nan）、wait（ロックを待った時間の合計。
    やり直す前の回の待ちも含む）、waited（1回でも待ったか）、aborts（やり直した回数）、lost（やり直した回の、取り始めから
    やり直しまでの時間の合計）、deadlocks（待ち合いの回数）、n_done（終わった件数）。
    メモリを抑えるため、進んでいる件の状態だけを持つ"""
    n = len(S)
    Ls = np.asarray(locks)
    Sl = np.asarray(S, float)
    ex = None if extra is None else np.asarray(extra, float)
    start = np.full(n, np.nan); end = np.full(n, np.nan)
    wait_a = np.zeros(n); waited_a = np.zeros(n, dtype=bool)
    aborts_a = np.zeros(n, dtype=np.int32); lost_a = np.zeros(n)
    act = {}            # i -> [locks, k, pos, seg, wait, wstart, waited, aborts, lost, astart, start]
    waiting_for = {}
    holder = {}
    queue = {}
    heap = []
    seq = 0
    deadlocks = 0
    done = 0

    def begin(i, now):
        lk = tuple(x for x in Ls[i].tolist() if x >= 0)
        k = len(lk)
        w = float(Sl[i]) + overhead * 2 * k + (0.0 if ex is None else float(ex[i]))
        act[i] = [lk, k, 0, w / k, 0.0, 0.0, False, 0, 0.0, now, now]
        request(i, now)

    def schedule(time, kind, i):
        nonlocal seq
        heapq.heappush(heap, (time, seq, kind, i)); seq += 1

    def grant_next(it, now):
        q = queue.get(it)
        if q:
            j = q.popleft()
            holder[it] = j
            del waiting_for[j]
            st = act[j]
            st[4] += now - st[5]
            st[2] += 1
            schedule(now + st[3], 0 if st[2] < st[1] else 1, j)
        else:
            holder.pop(it, None)

    def request(i, now):
        nonlocal deadlocks
        st = act[i]
        if st[2] == 0:
            st[9] = now
        it = st[0][st[2]]
        h = holder.get(it)
        if h is None:
            holder[it] = i
            st[2] += 1
            schedule(now + st[3], 0 if st[2] < st[1] else 1, i)
            return
        if deadlock:
            x = h
            while x != i:
                w = waiting_for.get(x)
                if w is None:
                    break
                x = holder.get(w, -1)
                if x == -1:
                    break
            if x == i:                       # 互いに待ち合う → 取りにいった側をやり直す
                deadlocks += 1
                st[7] += 1
                held = st[0][:st[2]]
                st[2] = 0
                st[8] += now - st[9]
                for it2 in held:
                    grant_next(it2, now)
                schedule(now + retry_delay, 0, i)
                return
        waiting_for[i] = it
        st[5] = now
        st[6] = True
        queue.setdefault(it, deque()).append(i)

    def finish(i, now):
        nonlocal done
        st = act.pop(i)
        end[i] = now; start[i] = st[10]; wait_a[i] = st[4]; waited_a[i] = st[6]
        aborts_a[i] = st[7]; lost_a[i] = st[8]
        done += 1
        for it in st[0]:
            grant_next(it, now)

    if t is not None:
        tt = np.asarray(t, float)
        ia = 0
        INF = float("inf")
        ta = float(tt[0]) if n else INF
        while ia < n or heap:
            if heap and heap[0][0] <= ta:
                now, _, kind, i = heapq.heappop(heap)
                if kind == 0:
                    request(i, now)
                else:
                    finish(i, now)
            else:
                begin(ia, ta); ia += 1
                ta = float(tt[ia]) if ia < n else INF
    else:
        nxt = 0
        for _ in range(C):
            if nxt < n:
                begin(nxt, 0.0); nxt += 1
        while heap:
            now, _, kind, i = heapq.heappop(heap)
            if now > T_end:
                break
            if kind == 0:
                request(i, now)
            else:
                finish(i, now)
                if nxt < n:
                    begin(nxt, now); nxt += 1
        for i, st in act.items():         # 終わらなかった件（閉じた形の終わり）
            start[i] = st[10]; wait_a[i] = st[4]; waited_a[i] = st[6]; aborts_a[i] = st[7]; lost_a[i] = st[8]
    return {"start": start, "end": end, "wait": wait_a, "waited": waited_a,
            "aborts": aborts_a, "lost": lost_a, "deadlocks": deadlocks, "n_done": done}


def sim_rw(t, S, is_read, key=None, policy="reader"):
    """読むロック（同時に何件でも）と書くロック（1件だけ）。1件の処理は1つのロックだけを取る。
    policy='reader'：読む処理は、書く処理が持っていなければすぐ入る（書く処理が待っていても入る）。
                     書く処理は、誰も持っていなければ入る。外れたとき、書く処理が外したなら待っている読む処理を全部、
                     いなければ次の書く処理を入れる。読む処理が全部外れたら次の書く処理を入れる。
    policy='fifo'  ：来た順。先頭が入れるなら入れ、続く読む処理もまとめて入れる。後ろの処理は先を越さない。
    返り値：wait、end"""
    n = len(t)
    key = np.zeros(n, dtype=np.int64) if key is None else np.asarray(key)
    tt = t.tolist(); SS = S.tolist(); rd = np.asarray(is_read).tolist(); kk = key.tolist()
    wait = [0.0] * n; end = [0.0] * n
    readers = {}; writer = {}; wq = {}; rq = {}; fq = {}
    heap = []
    seq = 0

    def run(i, now):
        nonlocal seq
        wait[i] = now - tt[i]
        e = now + SS[i]
        end[i] = e
        heapq.heappush(heap, (e, seq, i)); seq += 1

    def fifo_pump(L, now):
        q = fq.get(L)
        while q:
            j = q[0]
            if rd[j]:
                if writer.get(L, False):
                    break
                q.popleft(); readers[L] = readers.get(L, 0) + 1; run(j, now)
            else:
                if writer.get(L, False) or readers.get(L, 0) > 0:
                    break
                q.popleft(); writer[L] = True; run(j, now)
                break

    ia = 0
    INF = float("inf")
    while ia < n or heap:
        ta = tt[ia] if ia < n else INF
        if heap and heap[0][0] <= ta:
            now, _, i = heapq.heappop(heap)
            L = kk[i]
            if rd[i]:
                readers[L] -= 1
            else:
                writer[L] = False
            if policy == "reader":
                if not rd[i]:
                    q = rq.get(L)
                    if q:
                        while q:
                            j = q.popleft(); readers[L] = readers.get(L, 0) + 1; run(j, now)
                    elif wq.get(L):
                        j = wq[L].popleft(); writer[L] = True; run(j, now)
                elif readers[L] == 0 and wq.get(L):
                    j = wq[L].popleft(); writer[L] = True; run(j, now)
            else:
                fifo_pump(L, now)
        else:
            i = ia; ia += 1; now = ta; L = kk[i]
            if policy == "reader":
                if rd[i]:
                    if not writer.get(L, False):
                        readers[L] = readers.get(L, 0) + 1; run(i, now)
                    else:
                        rq.setdefault(L, deque()).append(i)
                else:
                    if not writer.get(L, False) and readers.get(L, 0) == 0:
                        writer[L] = True; run(i, now)
                    else:
                        wq.setdefault(L, deque()).append(i)
            else:
                fq.setdefault(L, deque()).append(i)
                fifo_pump(L, now)
    return {"wait": np.array(wait), "end": np.array(end)}


def sim_poll(t, S, key=None, retry=1.0):
    """並んで待たず、空いていなければ retry ms 後に試し直す決まり（1件が1つのロックだけを取る）。
    試したとき空いていれば取る（同じ時刻に試した件は来た順の番号の小さい方から）。返り値：wait、end、tries（試した回数）"""
    n = len(t)
    key = np.zeros(n, dtype=np.int64) if key is None else np.asarray(key)
    tt = t.tolist(); SS = S.tolist(); kk = key.tolist()
    wait = [0.0] * n; end = [0.0] * n; tries = [0] * n
    busy = {}
    heap = []          # (時刻, 種類 0=外す 1=試す, 番号)
    ia = 0
    INF = float("inf")
    while ia < n or heap:
        ta = tt[ia] if ia < n else INF
        if heap and (heap[0][0], heap[0][1], heap[0][2]) <= (ta, 1, ia):
            now, kind, i = heapq.heappop(heap)
        else:
            now, kind, i = ta, 1, ia; ia += 1
        L = kk[i]
        if kind == 0:
            busy[L] = False
            continue
        tries[i] += 1
        if busy.get(L, False):
            heapq.heappush(heap, (now + retry, 1, i))
        else:
            busy[L] = True
            wait[i] = now - tt[i]
            end[i] = now + SS[i]
            heapq.heappush(heap, (end[i], 0, i))
    return {"wait": np.array(wait), "end": np.array(end), "tries": np.array(tries)}


def field_check(raw=False):
    """共通の場（1秒400件・1時間・触るデータ1件）を作って確かめの値を出す。raw=True なら丸める前の値"""
    F = make_field()
    p = popularity()
    r2i = rank_to_item()
    t, S = F["t"], F["S"]
    it1 = F["item"][:, 0]
    one = fifo_single(t, S, key=None)                 # 表全体に1つ
    blk = fifo_single(t, S, key=it1 // BLOCK)         # 塊100個
    row = fifo_single(t, S, key=it1)                  # 1件ずつ
    G = make_field(400, 60)                           # 出来事の進め方の確かめ：最初の60秒、触るデータ5件（番号の順）
    g5 = sim_locks(G["S"], locksets(G["item"], 5, "sorted"), t=G["t"], deadlock=False)
    H = make_field(1000, 60)                          # 1秒1,000件の最初の60秒、2件を引いた順に取る
    h2 = sim_locks(H["S"], locksets(H["item"], 2), t=H["t"])
    v = {
        "n_tx": int(len(t)),
        "t_first3": [float(x) for x in t[:3]],
        "S_first3": [float(x) for x in S[:3]],
        "item_first3": [int(x) for x in it1[:3]],
        "rank_first3": [int(x) for x in F["rank"][:3, 0]],
        "item_row1": [int(x) for x in F["item"][0]],
        "top3_items": [int(x) for x in r2i[:3]],
        "top1_share_pct": float(p[0] * 100),
        "top10_share_pct": float(p[:10].sum() * 100),
        "top1pct_share_pct": float(p[:100].sum() * 100),
        "S_mean": float(S.mean()),
        "S_median": float(np.median(S)),
        "busy_share_pct": float(S.sum() / (T_SEC * 1000) * 100),
        "top10_drawn_pct": float(np.isin(F["rank"][:, 0], np.arange(10)).mean() * 100),
        "table_wait_mean": float(one["wait"].mean()),
        "table_waited_pct": float((one["wait"] > 0).mean() * 100),
        "block_waited_pct": float((blk["wait"] > 0).mean() * 100),
        "row_waited_pct": float((row["wait"] > 0).mean() * 100),
        "row_wait_mean": float(row["wait"].mean()),
        "sim60_k5_waited_pct": float(g5["waited"].mean() * 100),
        "sim60_k5_wait_mean": float(g5["wait"].mean()),
        "sim60_1000_k2_deadlocks": int(h2["deadlocks"]),
    }
    if raw:
        return v
    r = lambda x: [round_half_up(y, 4) for y in x] if isinstance(x, list) and x and isinstance(x[0], float) else (
        round_half_up(x, 4) if isinstance(x, float) else x)
    return {k: r(x) for k, x in v.items()}


FIELD_EXPECTED = {
    "n_tx": 1440659, "t_first3": [9.973, 10.5049, 11.4104], "S_first3": [2.1143, 2.324, 1.4271],
    "item_first3": [1366, 4727, 5029], "rank_first3": [357, 31, 1], "item_row1": [1366, 8885, 7800, 3407, 4872],
    "top3_items": [5372, 5029, 3290], "top1_share_pct": 6.3739, "top10_share_pct": 20.5314, "top1pct_share_pct": 40.9636,
    "S_mean": 1.9984, "S_median": 1.507, "busy_share_pct": 79.9717, "top10_drawn_pct": 20.5511,
    "table_wait_mean": 7.0565, "table_waited_pct": 79.9861, "block_waited_pct": 1.3524,
    "row_waited_pct": 0.6056, "row_wait_mean": 0.011,
    "sim60_k5_waited_pct": 7.7405, "sim60_k5_wait_mean": 0.1113, "sim60_1000_k2_deadlocks": 1,
}


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    eq = got == FIELD_EXPECTED
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", eq, f"{time.time() - t0:.1f}s")
