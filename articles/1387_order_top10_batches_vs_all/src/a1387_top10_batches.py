"""1387 たまった仕事を上から10件ずつ取って短い順に並べると、全部を見て並べたときの良さにどれだけ近づくのか？（架空のデータ）

作成者が置いた架空のB印刷所の受付。朝の時点で仕事の札が40件、来た順に箱に積まれている。
1か所で1件ずつ、途中で止めずにこなす。札の作業の時間は本当の時間と同じ（見込みの外れはない）と置く。
作業の時間：中央値30分・対数をとると標準偏差0.8の正規分布から引き、1分単位に丸める。
来た順は作業の時間と関係がないので、でたらめな並びとして作る。
並べ方：
 ①来た順
 ②10件ずつまとめて：上から10件を取り、その10件を短い順にこなしてから、次の10件を取る
 ③手元に10件：上から10件を手元に置き、その中でいちばん短いものをこなし、1件終えるたびに箱から1件足す
 ④全部を見て短い順
物差し：1件あたりの平均の終わる時刻。④の縮み（①−④）のうち、②・③がどれだけ取れたか（近づいた割合）。
式：②の近づいた割合の見込みは、同じまとまりに入る2件の組の数÷全部の2件の組の数（40件・10件ずつなら 9/39）。
  どの2件の組でも、短いほうを先にすると縮む分の見込みは同じなので、作業の時間の分布によらない（式どおり）。
確かめ：件数3通り×取る件数4通り×作業の時間のばらつき3通り（36通り）。
"""
import heapq
import json
import time
from math import comb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1387
SRC = "架空のB印刷所の仕事の札（作成者が置いた分布からの乱数、seed 1387）"
MED, SIG, N, K = 30.0, 0.8, 40, 10
DAYS = 20_000
NAMES = {"arrival": "来た順", "batch": "10件ずつまとめて", "window": "手元に10件", "full": "全部を見て短い順"}


def draw(rng, days, n, sig):
    return np.maximum(1, np.round(MED * np.exp(sig * rng.standard_normal((days, n)))))


def batch_order(p, k):
    out = p.copy()
    n = p.shape[1]
    for s in range(0, n, k):
        out[:, s:s + k] = np.sort(p[:, s:s + k], axis=1)
    return out


def window_order(p, k):
    out = np.empty_like(p)
    for d in range(p.shape[0]):
        row = p[d].tolist()
        heap = [(row[i], i) for i in range(min(k, len(row)))]
        heapq.heapify(heap)
        nxt, pos = min(k, len(row)), 0
        while heap:
            v, _ = heapq.heappop(heap)
            out[d, pos] = v
            pos += 1
            if nxt < len(row):
                heapq.heappush(heap, (row[nxt], nxt))
                nxt += 1
    return out


def mean_finish(seq):
    return np.cumsum(seq, axis=1).mean(axis=1)


def formula_share(n, k):
    sizes = [min(k, n - s) for s in range(0, n, k)]
    return sum(comb(m, 2) for m in sizes) / comb(n, 2)


def evaluate(rng, n, k, sig, days):
    p = draw(rng, days, n, sig)
    seqs = {"arrival": p, "batch": batch_order(p, k), "window": window_order(p, k), "full": np.sort(p, axis=1)}
    mf = {m: mean_finish(s) for m, s in seqs.items()}
    gap = mf["arrival"] - mf["full"]
    row = dict(jobs=n, take=k, log_sd=sig, days=days)
    for m in seqs:
        row[f"mean_finish_{m}_min"] = round(float(mf[m].mean()), 1)
    for m in ["batch", "window"]:
        row[f"share_{m}_pct"] = round(100 * float((mf["arrival"] - mf[m]).mean() / gap.mean()), 2)
    row["share_batch_formula_pct"] = round(100 * formula_share(n, k), 2)
    ok = gap > 0
    row["share_window_day_p10_pct"] = round(100 * float(np.percentile(((mf["arrival"] - mf["window"]) / np.where(ok, gap, 1))[ok], 10)), 2)
    row["share_window_day_p90_pct"] = round(100 * float(np.percentile(((mf["arrival"] - mf["window"]) / np.where(ok, gap, 1))[ok], 90)), 2)
    # いちばん長い仕事が終わる時刻（1日の中でいちばん長い札）
    for m, s in seqs.items():
        if m == "arrival":
            idx = np.argmax(p, axis=1)
            fin = np.take_along_axis(np.cumsum(p, axis=1), idx[:, None], 1)[:, 0]
        else:
            # 並べた列の中でいちばん長い札の位置（同じ長さが2つあれば後ろ）
            rev = s[:, ::-1]
            idx = s.shape[1] - 1 - np.argmax(rev, axis=1)
            fin = np.take_along_axis(np.cumsum(s, axis=1), idx[:, None], 1)[:, 0]
        row[f"longest_job_finish_{m}_min"] = round(float(fin.mean()), 1)
    row["total_work_min"] = round(float(p.sum(axis=1).mean()), 1)
    return row, p, seqs


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"setting": dict(jobs=N, take=K, median_min=MED, log_sd=SIG, days=DAYS)}

    base, p, seqs = evaluate(rng, N, K, SIG, DAYS)
    out["base"] = base
    out["pairs"] = dict(pairs_total=comb(N, 2), pairs_same_batch=sum(comb(min(K, N - s), 2) for s in range(0, N, K)),
                        seen_share_pct=round(100 * K / N, 2))
    pd.DataFrame(p[:200].astype(int), columns=[f"job{i + 1}" for i in range(N)]).assign(day=np.arange(1, 201)) \
        .set_index("day").to_csv(DATA / "piles_200days.csv")
    # data からの数え直し（最初の200日）
    p200 = p[:200]
    a200, b200, f200 = mean_finish(p200), mean_finish(batch_order(p200, K)), mean_finish(np.sort(p200, axis=1))
    out["data_check_200days_share_batch_pct"] = round(100 * float((a200 - b200).mean() / (a200 - f200).mean()), 2)
    # 位置ごとの終わる時刻（平均）
    pos = pd.DataFrame({"position": np.arange(1, N + 1)})
    for m, s in seqs.items():
        pos[f"finish_{m}_min"] = np.round(np.cumsum(s, axis=1).mean(axis=0), 1)
    pos.to_csv(RES / "finish_by_position.csv", index=False)

    # 取る件数ごと（40件・ばらつき0.8）
    by_k = []
    for k in [1, 2, 3, 5, 10, 20, 40]:
        r, _, _ = evaluate(rng, N, k, SIG, 5000)
        by_k.append(r)
    by_k = pd.DataFrame(by_k)
    by_k.to_csv(RES / "by_take.csv", index=False)
    out["by_take"] = by_k[["take", "share_batch_pct", "share_batch_formula_pct", "share_window_pct"]].to_dict("records")

    # 確かめ：36通り
    grid = []
    for n in [20, 40, 80]:
        for k in [3, 5, 10, 20]:
            for sig in [0.4, 0.8, 1.2]:
                r, _, _ = evaluate(rng, n, k, sig, 3000)
                grid.append(r)
    grid = pd.DataFrame(grid)
    grid["batch_minus_formula_pt"] = (grid.share_batch_pct - grid.share_batch_formula_pct).round(2)
    grid.to_csv(RES / "grid.csv", index=False)
    g10 = grid[grid["take"] == 10]
    out["grid"] = dict(
        cases=len(grid),
        batch_minus_formula_pt_range=[float(grid.batch_minus_formula_pt.min()), float(grid.batch_minus_formula_pt.max())],
        window_share_pct_range=[float(grid.share_window_pct.min()), float(grid.share_window_pct.max())],
        take10_batch_pct=g10[["jobs", "log_sd", "share_batch_pct", "share_batch_formula_pct"]].to_dict("records"),
        take10_window_pct=g10[["jobs", "log_sd", "share_window_pct"]].to_dict("records"),
        window_minus_batch_pt_range=[float((grid.share_window_pct - grid.share_batch_pct).min()),
                                     float((grid.share_window_pct - grid.share_batch_pct).max())])
    (RES / "a1387_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    cols = {"arrival": GRAY, "batch": ORANGE, "window": GREEN, "full": BLUE}
    # 図1：平均の終わる時刻
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ms = list(NAMES)
    vals = [base[f"mean_finish_{m}_min"] for m in ms]
    bars = ax.bar([NAMES[m] for m in ms], vals, color=[cols[m] for m in ms])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}分", ha="center", va="bottom")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("1件あたりの平均の終わる時刻（分）")
    ax.set_title(f"40件・10件ずつまとめると、全部を見たときの縮みの{base['share_batch_pct']}%")
    save(fig, "a1387_mean_finish.png", "出典：" + SRC)

    # 図2：取る件数ごとの近づいた割合
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(by_k["take"], by_k.share_batch_pct, "o-", color=ORANGE, label="まとめて（乱数）")
    ax.plot(by_k["take"], by_k.share_batch_formula_pct, "--", color=INK, lw=1, label="まとめて（式）")
    ax.plot(by_k["take"], by_k.share_window_pct, "s-", color=GREEN, label="手元に置いて1件ずつ足す")
    ax.set_xscale("log")
    ax.set_xticks(by_k["take"], [str(k) for k in by_k["take"]])
    ax.set_ylim(0, 105)
    ax.set_xlabel("一度に見る件数（40件のうち）")
    ax.set_ylabel("全部を見たときの縮みに近づいた割合（%）")
    ax.legend(frameon=False)
    ax.set_title("同じ10件でも、まとめるか1件ずつ足すかで近づき方が違った")
    save(fig, "a1387_share_by_take.png", "出典：" + SRC)

    # 図3：並べた位置ごとの終わる時刻
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ms:
        ax.plot(pos.position, pos[f"finish_{m}_min"], color=cols[m], label=NAMES[m])
    ax.set_xlabel("何件目にこなしたか")
    ax.set_ylabel("終わる時刻の平均（分）")
    ax.set_ylim(0, None)
    ax.legend(frameon=False)
    ax.set_title("全部が終わる時刻はどれも同じ。違うのは途中の進み方")
    save(fig, "a1387_finish_by_position.png", "出典：" + SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
