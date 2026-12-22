"""2906 品ごとの列に分けると、2つの品を欲しい人が、2つ目の列に着いたときに売り切れに当たる割合は何%なのか？（物販の個数制限）

共通の場（乱数の種 2901）の500回の催しを使う。上限は1つの品につき1人3個。
品ごとに列と会計を1つずつ置く。初めに全員が、いちばん欲しい品の列へ番号の順に並び、買ったら次に欲しい品の列のいちばん後ろへ行く。
会計は1人10秒、歩く時間は0。売り切れた品の列はなくなり、並んでいた人は次に欲しい品の列へ行く。
数えるのは、欲しい品がちょうど2つの人。2つ目の列に着いたときの売り切れと、着いてから並んでいる間の売り切れを分ける。
作りの確かめに、手で追える小さい例（5人・2品）と、1人ずつ状態を持って10秒ごとに進める別の作りを使う。場面の乱数は使わない。
"""
import heapq
import json
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, buy, got_any, mean_band, ratio_band, q_inv, round_half_up, field_check, rounded, FIELD_EXPECTED,
                    STOCK, ITEMS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空の催しの物販（乱数の種 2901、催し{}回）"
SUB = 100                                                # 置き方を変えた確かめの回数
NOT, ARRIVE, WAIT, BOUGHT = 0, 1, 2, 3                   # 行かない・着いたとき売り切れ・並んでいる間に売り切れ・買えた


def plans(want, rank, by="rank"):
    """1人ずつの、回る品の順。by="short" なら数の少ない品から"""
    od = np.argsort(rank, axis=1, kind="stable"); kn = (want > 0).sum(1)
    p = [od[n, :kn[n]].tolist() for n in range(len(want))]
    return [sorted(x) for x in p] if by == "short" else p


def item_lines(want, plan, limit, stock=STOCK, sec=10, tie="start"):
    """1回の催しを品ごとの列で進める。返り値：人×何番目の品か の状態、全部終わった時刻（秒）。
    同じ時刻に会計が終わった人は、会計を始めた順に進める（tie="item"・"item_rev" は品の並びの順・その逆）"""
    N, M = want.shape; w = want.tolist(); left = [int(x) for x in stock]; q = [deque() for _ in range(M)]; busy = [False] * M
    st = [[NOT] * 5 for _ in range(N)]; step = [0] * N; h = []; seq = 0; t = 0

    def start(n, i, t):
        nonlocal seq
        seq += 1; busy[i] = True
        heapq.heappush(h, (t + sec, seq if tie == "start" else i if tie == "item" else -i, i, n))

    def join(n, t):
        while step[n] < len(plan[n]):
            i = plan[n][step[n]]
            if left[i] == 0:
                st[n][step[n]] = ARRIVE; step[n] += 1; continue
            if busy[i]:
                q[i].append(n)
            else:
                start(n, i, t)
            return

    for n in range(N):
        join(n, 0)
    while h:
        t, _, i, n = heapq.heappop(h)
        left[i] -= min(w[n][i], limit, left[i]); st[n][step[n]] = BOUGHT; step[n] += 1; busy[i] = False
        if left[i] == 0:
            waiting = list(q[i]); q[i].clear(); join(n, t)
            for m in waiting:
                st[m][step[m]] = WAIT; step[m] += 1; join(m, t)
        else:
            if q[i]:
                start(q[i].popleft(), i, t)
            join(n, t)
    return np.array(st, np.uint8), t


def person_by_person(want, plan, limit, stock=STOCK):
    """別の作り：列を持たず、1人ずつ「どの品に並んでいるか」と「並んだ順の番号」だけを持ち、会計1回ぶんずつ時計を進める。
    次の客は、その品に並んでいる人を全員見て、並んだ順の番号がいちばん小さい人を選ぶ"""
    N = len(want); at = np.full(N, -1); stamp = np.zeros(N, int); left = np.array(stock, int); clerk = {}; log = [[] for _ in range(N)]
    counter = 0; now = []; clock = 0

    def go(n):
        nonlocal counter
        at[n] = -1
        while len(log[n]) < len(plan[n]) and left[plan[n][len(log[n])]] == 0:
            log[n].append(ARRIVE)
        if len(log[n]) == len(plan[n]):
            return
        i = plan[n][len(log[n])]
        if i in clerk:
            counter += 1; at[n] = i; stamp[n] = counter
        else:
            clerk[i] = n; now.append((n, i))

    for n in range(N):
        go(n)
    while now:
        clock += 1; ending, now[:] = list(now), []
        for n, i in ending:
            left[i] -= min(int(want[n, i]), limit, int(left[i])); log[n].append(BOUGHT); del clerk[i]
            line = np.flatnonzero(at == i); line = line[np.argsort(stamp[line])]
            if left[i] == 0:
                go(n)
                for m in line:
                    log[m].append(WAIT); go(m)
            else:
                if len(line):
                    m = int(line[0]); at[m] = -1; clerk[i] = m; now.append((m, i))
                go(n)
    return np.array([x + [NOT] * (5 - len(x)) for x in log], np.uint8), clock


def hand_example():
    """5人・2品（あ3個・い5個）、1人3個まで。手で追った答え（hand）と、2つの作りの答えが同じか"""
    want = np.array([[2, 1], [1, 1], [1, 2], [1, 3], [1, 1]], np.uint8)
    plan = [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]]
    hand = [[BOUGHT, BOUGHT], [BOUGHT, WAIT], [BOUGHT, WAIT], [BOUGHT, ARRIVE], [WAIT, WAIT]]
    a, ta = item_lines(want, plan, 3, (3, 5)); b, tb = person_by_person(want, plan, 3, (3, 5))
    one = buy(want[None], 3, np.array([3, 5]))[0]
    return {"hand": hand, "code": a[:, :2].tolist(), "code_person": b[:, :2].tolist(), "end_sec_hand": 30, "end_sec_code": int(ta), "end_sec_person": 10 * tb,
            "one_line_bought": one.tolist(), "all_equal": a[:, :2].tolist() == hand == b[:, :2].tolist() and ta == 30 == 10 * tb}


def band(v, k=100.0):
    m, lo, hi = mean_band(v); return {"mean": k * m, "lo": k * lo, "hi": k * hi}


def hu(v, nd=2):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "hand_example": hand_example()}
    F = make_field(); W, K, kinds = F["want"], F["rank"], F["kinds"]; R = len(W)
    P = [plans(W[r], K[r]) for r in range(R)]

    def go(limit, m, by="rank", tie="start", keep=None):
        o = []
        for r in range(m):
            st, t = item_lines(W[r], P[r] if by == "rank" else plans(W[r], K[r], by), limit, tie=tie)
            two = kinds[r] == 2; s = st[two]; b1 = s[:, 0] == BOUGHT
            o.append([(s[:, 1] == ARRIVE).mean(), (s[:, 1] == WAIT).mean(), (s[:, 1] == BOUGHT).mean(), (~b1).mean(), (st == BOUGHT).any(1).mean(),
                      t / 60, (s[b1, 1] == ARRIVE).mean(), (s[b1, 1] == WAIT).mean(), two.sum()])
            if keep is not None:
                keep.append((np.flatnonzero(two), np.array([P[r][n][1] for n in np.flatnonzero(two)]), s[:, 1]))
        return np.array(o)

    def one_line(limit, m):
        g = buy(W[:m], limit); second = np.argsort(K[:m], 2, kind="stable")[:, :, 1:2]; two = kinds[:m] == 2
        miss = np.take_along_axis(g, second, 2)[:, :, 0] == 0
        return (miss & two).sum(1) / two.sum(1), got_any(g).mean(1), miss & two

    def pack(a, b):
        return {"arrive_pct": band(a[:, 0]), "wait_pct": band(a[:, 1]), "bought_pct": band(a[:, 2]), "miss_pct": band(a[:, 0] + a[:, 1]),
                "one_line_miss_pct": band(b[0]), "miss_minus_one_line_points": band(a[:, 0] + a[:, 1] - b[0]),
                "any_lines_pct": band(a[:, 4]), "any_one_line_pct": band(b[1]), "first_miss_pct": band(a[:, 3])}

    # ---- 主な値（500回） ----
    kept = []; a = go(3, R, keep=kept); b = one_line(3, R)
    out["main"] = {**pack(a, b), "arrive_if_first_bought_pct": band(a[:, 6]), "wait_if_first_bought_pct": band(a[:, 7]),
                   "arrive_one_event_q10_q90_pct": [100 * float(x) for x in q_inv(a[:, 0], [.1, .9])], "two_kinds_people": band(a[:, 8], 1), "end_minutes": band(a[:, 5], 1)}
    # 2つ目の品ごと・列の番号ごと（500回をまとめた数）
    def share(num, den):                                 # 500回をまとめた割合（%）と、催しを束にした引き直しの幅
        return dict(zip(("mean", "lo", "hi"), (100 * x for x in ratio_band(num, den))))
    def split(key, names, col, extra=None):
        rows = []
        for j, nm in enumerate(names):
            n = np.array([(key(k) == j).sum() for k in kept]); c = {s: np.array([((key(k) == j) & (k[2] == s)).sum() for k in kept]) for s in (ARRIVE, WAIT, BOUGHT)}
            v = {"arrive_pct": share(c[ARRIVE], n), "wait_pct": share(c[WAIT], n), "miss_pct": share(c[ARRIVE] + c[WAIT], n), "bought_pct": share(c[BOUGHT], n)}
            if extra is not None:
                v["one_line_miss_pct"] = share(extra[:, j], n); v["miss_minus_one_line_points"] = share(c[ARRIVE] + c[WAIT] - extra[:, j], n)
            rows.append({col: nm, "people": int(n.sum()), **{k if e == "mean" else f"{k}_{e}": v[k][e] for k in v for e in v[k]}})
        return rows
    by_item = split(lambda k: k[1], ITEMS, "second_item")
    by_no = split(lambda k: k[0] // 500, [f"{500 * j + 1}-{500 * j + 500}" for j in range(6)], "first_number", b[2].reshape(R, 6, 500).sum(2))
    out["by_second_item"], out["by_first_number"] = by_item, by_no

    # ---- 別の作りとの照らし合わせ（最初の5回） ----
    same = []
    for r in range(5):
        x, y = item_lines(W[r], P[r], 3), person_by_person(W[r], P[r], 3); same.append(bool((x[0] == y[0]).all() and x[1] == 10 * y[1]))
    out["person_by_person_check"] = {"events": 5, "people_each": int(W.shape[1]), "all_equal": all(same)}

    # ---- 置き方を変える（100回） ----
    var = [{"variant": "上限3個（主な置き方）", **pack(go(3, SUB), one_line(3, SUB))}]
    for nm, L in (("上限なし", 99), ("上限5個", 5), ("上限1個", 1)):
        var.append({"variant": nm, **pack(go(L, SUB), one_line(L, SUB))})
    var.append({"variant": "上限3個・数の少ない品の列から並ぶ", **pack(go(3, SUB, by="short"), one_line(3, SUB))})
    for nm, tie in (("上限3個・同じ時刻は品Aの列から進める", "item"), ("上限3個・同じ時刻は品Jの列から進める", "item_rev")):
        var.append({"variant": nm, **pack(go(3, SUB, tie=tie), one_line(3, SUB))})
    out["variants_100runs"] = var

    # ---- 書き出し ----
    json.dump(out, open(RES / "a2906_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0]); f.write(",".join(ks) + "\n")
            for x in rows: f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", [{"variant": v["variant"], **{f"{k}_{e}" if e != "mean" else k: v[k][e] for k in ("arrive_pct", "wait_pct", "bought_pct", "one_line_miss_pct", "miss_minus_one_line_points", "any_lines_pct", "any_one_line_pct") for e in ("mean", "lo", "hi")}} for v in var])
    wcsv(RES / "by_second_item.csv", by_item); wcsv(RES / "by_first_number.csv", by_no)
    wcsv(DATA / "runs_second_item.csv", [{"run": r + 1, "two_kinds_people": int(a[r, 8]), "arrive_pct": 100 * float(a[r, 0]), "wait_pct": 100 * float(a[r, 1]), "bought_pct": 100 * float(a[r, 2]),
                                          "one_line_miss_pct": 100 * float(b[0][r]), "any_lines_pct": 100 * float(a[r, 4]), "any_one_line_pct": 100 * float(b[1][r])} for r in range(R)])

    # ---- 図1：2つ目の品の行方と、何か1つでも買えた人 ----
    m = out["main"]; fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ar, wa = m["arrive_pct"]["mean"], m["wait_pct"]["mean"]; o1 = m["one_line_miss_pct"]["mean"]
    ax[0].bar([0], [ar], color=ORANGE, width=.5, label="着いたとき、もう売り切れ"); ax[0].bar([0], [wa], bottom=[ar], color="#f5b89d", width=.5, label="着いてから並ぶ間に売り切れ")
    ax[0].bar([1], [o1], color=GRAY, width=.5, label="順番が来たら売り切れ（1列）")
    ax[0].text(0, ar / 2, f"{hu(ar)}%", ha="center", va="center"); ax[0].text(0, ar + wa / 2, f"{hu(wa)}%", ha="center", va="center")
    ax[0].text(0, ar + wa + 1, f"合わせて{hu(ar + wa)}%", ha="center"); ax[0].text(1, o1 + 1, f"{hu(o1)}%", ha="center")
    ax[0].set_ylim(0, 64); ax[0].set_xlim(-.5, 1.5); ax[0].set_ylabel("2つ目の品が買えなかった人の割合（%）"); ax[0].legend(frameon=False, fontsize=9, loc="upper right"); ax[0].set_title("欲しい品が2つの人の、2つ目の品", fontsize=12)
    v = [m["any_lines_pct"]["mean"], m["any_one_line_pct"]["mean"]]; ax[1].bar([0, 1], v, color=[BLUE, GRAY], width=.5)
    for i, y in enumerate(v): ax[1].text(i, y + 1.2, f"{hu(y)}%", ha="center")
    ax[1].set_ylim(0, 112); ax[1].set_xlim(-.5, 1.5); ax[1].set_ylabel("何か1つでも買えた人の割合（%）"); ax[1].set_title("並んだ3,000人の全員", fontsize=12)
    for x in ax: x.set_xticks([0, 1]); x.set_xticklabels(["品ごとの列", "1列"])
    fig.tight_layout(); save(fig, "a2906_second_item.png", SRC.format(500) + "。上限3個（1つの品につき1人の個数）")

    # ---- 図2：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); vs = [var[1], var[2], var[0], var[3], var[4]]; y = np.arange(5)[::-1]; base = np.zeros(5)
    for k, c, l in (("arrive_pct", ORANGE, "着いたとき、もう売り切れ"), ("wait_pct", "#f5b89d", "並ぶ間に売り切れ"), ("bought_pct", LIGHT, "買えた")):
        z = np.array([q[k]["mean"] for q in vs]); ax.barh(y, z, left=base, color=c, height=.6, label=l)
        for yy, b0, zz in zip(y, base, z):
            if zz > 4: ax.text(b0 + zz / 2, yy, f"{hu(zz, 1)}%", ha="center", va="center", fontsize=9.5)
        base += z
    ax.set_yticks(y); ax.set_yticklabels(["上限なし", "上限5個", "上限3個", "上限1個", "上限3個・数の少ない\n品の列から並ぶ"]); ax.set_xlim(0, 100)
    ax.set_xlabel("欲しい品が2つの人のうちの割合（%）"); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.15), fontsize=9.5); ax.set_title("2つ目の品がどうなったか")
    save(fig, "a2906_by_setting.png", SRC.format(SUB) + "。品ごとの列。上限は1つの品につき1人の個数", y=-.1)

    # ---- 図3：2つ目の品ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.5)); x = np.arange(10); p, q = (np.array([z[k] for z in by_item]) for k in ("arrive_pct", "wait_pct"))
    ax.bar(x, p, color=ORANGE, width=.65, label="着いたとき、もう売り切れ"); ax.bar(x, q, bottom=p, color="#f5b89d", width=.65, label="並ぶ間に売り切れ")
    for i in range(10):
        ax.text(i, p[i] + q[i] + 1.2, f"{hu(p[i] + q[i], 1)}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"品{c}\n{s:,}個" for c, s in zip(ITEMS, STOCK)]); ax.set_ylim(0, 112); ax.set_ylabel("2つ目の品が買えなかった人の割合（%）")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("2つ目の品が何かで、買えない割合は大きく違う")
    save(fig, "a2906_by_item.png", SRC.format(500) + "。上限3個（1つの品につき1人の個数）、品ごとの列。500回の人をまとめた割合", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
