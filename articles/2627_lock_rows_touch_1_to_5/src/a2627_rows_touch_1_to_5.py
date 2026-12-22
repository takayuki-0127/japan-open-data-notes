"""2627 1件が触るデータを1件から5件に増やすと（1件ずつのロック）、待つ件の割合は5倍で済むのか、何倍になるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。1秒400件・1時間、1件ずつ（データごと）のロック、来た順に並んで待つ決まり。
触るデータ K＝1〜5 件（③の最初の K 回分、同じ番号の重なりは初めの1回だけ）を番号の小さい順に1つずつ取り、
1つ取ったら仕事の時間÷(ロックの数) 進めて次を取り、最後を取ったあと残りの仕事を済ませて全部を一度に外す。
持つ時間（1件の仕事の時間）は K によらず同じ。番号の順なので互いに待ち合うことはない（作りどおり）。
確かめ：K＝1 が「来た順に並ぶ1つのロック」の速い数え方と同じ値になること、1秒200件、引いた順（互いに待ち合ったらやり直す。
最初の10分）、全部のロックを最初に取ってから仕事をする置き方（最初の10分）。
"""
import json
import time
import heapq
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, fifo_single, sim_locks, locksets, lock_count, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2627
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画153の共通の場、乱数 seed 2625）"


def sim_upfront(S, locks, t):
    """確かめ用：K 件のロックを番号の順に、仕事を始める前に全部取り（取るのに時間はかからない）、
    仕事の時間 S を全部のロックを持ったまま済ませて、全部を一度に外す（来た順に並んで待つ。番号の順なので互いに待ち合わない）。
    返り値：wait（待った時間の合計）、waited、end"""
    n = len(S)
    Ls = np.asarray(locks)
    tt = np.asarray(t, float).tolist(); SS = np.asarray(S, float).tolist()
    wait = np.zeros(n); waited = np.zeros(n, dtype=bool); end = np.zeros(n)
    holder = {}; queue = {}; act = {}
    heap = []; seq = 0

    def push(time_, kind, i):
        nonlocal seq
        heapq.heappush(heap, (time_, seq, kind, i)); seq += 1

    def advance(i, now):
        st = act[i]
        while st[1] < len(st[0]):
            it = st[0][st[1]]
            h = holder.get(it)
            if h is None:
                holder[it] = i; st[1] += 1
                continue
            st[3] = now; waited[i] = True
            queue.setdefault(it, deque()).append(i)
            return
        end[i] = now + SS[i]
        push(end[i], 1, i)

    def release(i, now):
        st = act.pop(i)
        wait[i] = st[2]
        for it in st[0]:
            q = queue.get(it)
            if q:
                j = q.popleft()
                holder[it] = j
                sj = act[j]; sj[2] += now - sj[3]; sj[1] += 1
                advance(j, now)
            else:
                holder.pop(it, None)

    ia = 0
    INF = float("inf")
    while ia < n or heap:
        ta = tt[ia] if ia < n else INF
        if heap and heap[0][0] <= ta:
            now, _, kind, i = heapq.heappop(heap)
            release(i, now)
        else:
            i = ia; ia += 1
            act[i] = [tuple(x for x in Ls[i].tolist() if x >= 0), 0, 0.0, 0.0]
            advance(i, ta)
    return {"wait": wait, "waited": waited, "end": end}


def summ(r, t, L):
    w = r["wait"]
    return {"waited_pct": float(r["waited"].mean() * 100), "wait_mean": float(w.mean()),
            "wait_q99": float(q_inv(w, 0.99)), "wait_mean_waited": float(w[r["waited"]].mean()),
            "resp_mean": float((r["end"] - t).mean()), "locks_mean": float(lock_count(L).mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値：K＝1〜5（1秒400件・1時間、番号の順） ----
    F = make_field(400)
    t, S = F["t"], F["S"]
    byk = []
    cnt5 = None
    for K in (1, 2, 3, 4, 5):
        L = locksets(F["item"], K, "sorted")
        r = sim_locks(S, L, t=t, deadlock=False)
        row = {"K": K, **summ(r, t, L)}
        if K == 1:
            q = fifo_single(t, S, key=F["item"][:, 0])
            row["single_queue_wait_max_abs_diff"] = float(np.max(np.abs(q["wait"] - r["wait"])))
            row["single_queue_waited_pct"] = float((q["wait"] > 0).mean() * 100)
            row["single_queue_end_max_abs_diff"] = float(np.max(np.abs(q["end"] - r["end"])))
        if K == 5:
            lc = lock_count(L)
            cnt5 = [{"locks": int(c), "tx_pct": float((lc == c).mean() * 100),
                     "waited_pct": float(r["waited"][lc == c].mean() * 100)} for c in range(1, 6) if (lc == c).any()]
        byk.append(row)
        del L, r
        print("K", K, round(time.time() - t0, 1))
    k1 = byk[0]
    for row in byk:
        row["ratio_waited_vs_K1"] = row["waited_pct"] / k1["waited_pct"]
        row["naive_K_times_pct"] = k1["waited_pct"] * row["K"]
        row["ratio_wait_mean_vs_K1"] = row["wait_mean"] / k1["wait_mean"]
    main_ = {"K1": byk[0], "K5": byk[4], "ratio_waited_5_1": byk[4]["ratio_waited_vs_K1"],
             "ratio_waited_5_1_per_lock": byk[4]["ratio_waited_vs_K1"] / byk[4]["locks_mean"],
             "ratio_wait_mean_5_1": byk[4]["ratio_wait_mean_vs_K1"],
             "ratio_resp_5_1": byk[4]["resp_mean"] / byk[0]["resp_mean"], "K5_by_lock_count": cnt5}
    out["main"] = main_
    out["by_K"] = byk
    del F
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    # 1秒200件（1時間、番号の順）
    G = make_field(200)
    for K in (1, 5):
        L = locksets(G["item"], K, "sorted")
        r = sim_locks(G["S"], L, t=G["t"], deadlock=False)
        rob.append({"variant": f"1秒200件・1時間・番号の順", "K": K, **summ(r, G["t"], L), "deadlocks": 0, "aborts_tx_pct": 0.0})
        del L, r
    del G
    print("rate200", round(time.time() - t0, 1))
    # 最初の10分：番号の順・引いた順（やり直しあり）・全部を最初に取る
    H = make_field(400, 600)
    for K in (1, 5):
        Ls = locksets(H["item"], K, "sorted")
        r = sim_locks(H["S"], Ls, t=H["t"], deadlock=False)
        rob.append({"variant": "1秒400件・最初の10分・番号の順", "K": K, **summ(r, H["t"], Ls), "deadlocks": 0, "aborts_tx_pct": 0.0})
        Ld = locksets(H["item"], K, "drawn")
        r = sim_locks(H["S"], Ld, t=H["t"], deadlock=True)
        rob.append({"variant": "1秒400件・最初の10分・引いた順（互いに待ち合ったらやり直す）", "K": K, **summ(r, H["t"], Ld),
                    "deadlocks": int(r["deadlocks"]), "aborts_tx_pct": float((r["aborts"] > 0).mean() * 100)})
        r = sim_upfront(H["S"], Ls, H["t"])
        rob.append({"variant": "1秒400件・最初の10分・全部を最初に取る（番号の順）", "K": K, **summ(r, H["t"], Ls),
                    "deadlocks": 0, "aborts_tx_pct": 0.0})
        print("10min K", K, round(time.time() - t0, 1))
    for row in rob:
        base = next(x for x in rob if x["variant"] == row["variant"] and x["K"] == 1)
        row["ratio_waited_vs_K1"] = row["waited_pct"] / base["waited_pct"]
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        ks = list(rows[0].keys())
        for x in rows:
            for k in x:
                if k not in ks:
                    ks.append(k)
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join("" if k not in x else (f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "by_K.csv", byk)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "k5_by_lock_count.csv", "w", encoding="utf-8") as f:
        f.write("locks,tx_pct,waited_pct\n")
        for x in cnt5:
            f.write(f"{x['locks']},{x['tx_pct']:.6f},{x['waited_pct']:.6f}\n")

    # ---- 図1：待つ件の割合と「K倍」 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    Ks = [r["K"] for r in byk]
    ax.bar(Ks, [r["waited_pct"] for r in byk], color=[BLUE] + [LIGHT] * 3 + [ORANGE], width=0.6, label="この場の1時間")
    ax.plot(Ks, [r["naive_K_times_pct"] for r in byk], "o--", color=GRAY, ms=5, label="1件のときの K 倍")
    for r in byk:
        ax.text(r["K"], r["waited_pct"] + 0.15, f"{r['waited_pct']:.3f}%\n（{r['ratio_waited_vs_K1']:.2f}倍）",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(Ks); ax.set_xticklabels([f"{k}件" for k in Ks])
    ax.set_xlabel("1件の処理が触るデータの数 K"); ax.set_ylabel("待つ件の割合（%）")
    ax.set_ylim(0, byk[4]["waited_pct"] * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("触るデータを5件にすると、待つ件は5倍でなく12倍ほど")
    save(fig, f"a{NO}_waited_by_K.png", SRC + "。1秒400件・1時間、1件ずつのロック、番号の小さい順に取る")

    # ---- 図2：平均の待ちと1件が終わるまでの時間 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    axes[0].bar(Ks, [r["wait_mean"] for r in byk], color=ORANGE, width=0.6)
    for r in byk:
        axes[0].text(r["K"], r["wait_mean"] * 1.02, f"{r['wait_mean']:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylabel("1件の平均の待ち（ms）"); axes[0].set_ylim(0, byk[4]["wait_mean"] * 1.2)
    axes[0].set_title("平均の待ち", fontsize=12)
    axes[1].bar(Ks, [r["resp_mean"] for r in byk], color=GREEN, width=0.6)
    for r in byk:
        axes[1].text(r["K"], r["resp_mean"] * 1.01, f"{r['resp_mean']:.3f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylabel("1件が終わるまでの時間の平均（ms）"); axes[1].set_ylim(0, byk[4]["resp_mean"] * 1.15)
    axes[1].set_title("1件が終わるまでの時間", fontsize=12)
    for ax in axes:
        ax.set_xticks(Ks); ax.set_xticklabels([f"{k}件" for k in Ks]); ax.set_xlabel("触るデータの数 K")
    fig.suptitle("待ちは10倍近くに増えても、終わるまでの時間は5%ほどしか延びない", y=1.02)
    save(fig, f"a{NO}_wait_resp.png", SRC + "。1秒400件・1時間")

    # ---- 図3：置き方を変えた確かめ（K＝5 が K＝1 の何倍か） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    rows5 = [("1秒400件・1時間・番号の順（主な値）", byk[4]["ratio_waited_vs_K1"], ORANGE)]
    nm = {"1秒200件・1時間・番号の順": "1秒200件・1時間・番号の順",
          "1秒400件・最初の10分・番号の順": "最初の10分・番号の順",
          "1秒400件・最初の10分・引いた順（互いに待ち合ったらやり直す）": "最初の10分・引いた順（やり直しあり）",
          "1秒400件・最初の10分・全部を最初に取る（番号の順）": "最初の10分・全部を最初に取る"}
    for r in rob:
        if r["K"] == 5:
            rows5.append((nm[r["variant"]], r["ratio_waited_vs_K1"], LIGHT))
    y = np.arange(len(rows5))[::-1]
    ax.barh(y, [v for _, v, _ in rows5], color=[c for _, _, c in rows5], height=0.6)
    for yi, (_, v, _) in zip(y, rows5):
        ax.text(v + 0.3, yi, f"{v:.2f}倍", va="center", fontsize=9)
    ax.axvline(5, color=INK, lw=0.8, ls="--"); ax.text(5, len(rows5) - 0.45, "5倍", ha="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([a for a, _, _ in rows5], fontsize=9)
    ax.set_xlim(0, max(v for _, v, _ in rows5) * 1.2)
    ax.set_xlabel("待つ件の割合：触るデータ5件は1件の何倍か")
    ax.set_title("どの置き方でも5倍を大きく超える")
    save(fig, f"a{NO}_robust.png", SRC + "。最初の10分は同じ場の来る時刻が600秒より前の処理")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
