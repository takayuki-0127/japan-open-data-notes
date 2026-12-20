"""2490 往復を増やすと、1時間に運べる量はどこで頭打ちになり、そのとき1回の待ち時間は何秒なのか？（狭い通路）

企画141の共通の場（場の種2481）：120m の通路・すれ違える場所なし・先に待ち始めた方が先・30日。
来る量を1時間20〜60往復（1往復ずつ）と70・80往復にし、同じ場の乱数を伸び縮みさせて使う。
1時間に運べる量＝8時間のうちに奥を出た行き（荷あり）の台数÷8 の30日の平均。
頭打ち＝運べる量が来る量の95%を初めて下回る往復。そのときの1回あたりの待ち時間の平均を数える。
確かめ：95%の線を90%・98%に、すれ違える場所1・2か所、同じ向きの間3・8秒、1日を4時間・12時間に、
場の種を変える（make_field(seed=249001〜249005)）。この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, simulate_day, arrivals_from, field_check, FIELD_EXPECTED, DAYS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2490）。架空の倉庫の通路、企画141の共通の場（乱数 seed 2481）"
GRID = list(range(20, 61)) + [70, 80]


def run_hours(field, per_h, hours=8, **kw):
    """1日の長さを hours 時間にして30日を数える（来る車は hours 時間のうちに来た車、全部通り抜けるまで数える）。
    返り値：(運べる量＝hours 時間のうちに奥を出た行きの台数÷hours の30日の平均, 1回あたりの待ち時間の平均)"""
    if hours == 8:
        r = run(field, per_h, **kw)
        return float(r["done_go_in_day"].mean() / 8), float(r["wait"].mean())
    E_go, E_back = field
    day_sec = int(hours * 3600)
    done, waits = [], []
    for d in range(E_go.shape[0]):
        g = arrivals_from(E_go[d], per_h, day_sec); b = arrivals_from(E_back[d], per_h, day_sec)
        r = simulate_day(g, b, **kw)
        done.append(int(((r["dir"] == 1) & (r["exit"] <= day_sec)).sum())); waits.append(r["wait"])
    return float(np.mean(done) / hours), float(np.concatenate(waits).mean())


def find_cap(field, line=0.95, start=20, step=6, hours=8, **kw):
    """運べる量が来る量の line 倍を初めて下回る往復を、step 往復ずつ粗く探し、境目の間を1往復ずつ数えて決める"""
    seen = {}

    def ev(l):
        if l not in seen:
            seen[l] = run_hours(field, l, hours, **kw)
        return seen[l]
    l = start
    while ev(l)[0] >= line * l:
        l += step
    lo = max(start, l - step + 1)
    for m in range(lo, l + 1):
        if ev(m)[0] < line * m:
            return m, seen
    return l, seen


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    grid = []
    for l in GRID:
        r = run(F, l)
        tp = float(r["done_go_in_day"].mean() / 8)
        w = r["wait"]
        arr_go = float((r["dir"] == 1).sum() / DAYS / 8)
        grid.append({"trips": l, "throughput": tp, "share_of_demand": tp / l, "arrived_go_per_h": arr_go,
                     "share_of_arrived": tp / arr_go, "mean_wait": float(w.mean()),
                     "mean_wait_go": float(w[r["dir"] == 1].mean()), "mean_wait_back": float(w[r["dir"] == -1].mean()),
                     "p90_wait": int(np.quantile(w, 0.9, method="inverted_cdf")),
                     "n_cars": int(len(w))})
        print(l, round(tp, 2), round(time.time() - t0, 1))
    G = {g["trips"]: g for g in grid}
    max_tp = max(g["throughput"] for g in grid)
    lines, lines_arr = {}, {}
    for line in (0.90, 0.95, 0.98):
        for dst, key in ((lines, "share_of_demand"), (lines_arr, "share_of_arrived")):
            l = min(g["trips"] for g in grid if g[key] < line)
            p = G.get(l - 1)
            dst[f"{line:.2f}"] = {"first_below": l, "throughput": G[l]["throughput"], "share": G[l][key],
                                  "mean_wait": G[l]["mean_wait"], "prev_trips": l - 1 if p else None,
                                  "prev_share": p[key] if p else None, "prev_mean_wait": p["mean_wait"] if p else None}
    reach95_of_max = min(g["trips"] for g in grid if g["throughput"] >= 0.95 * max_tp)
    out["main"] = {"max_throughput": max_tp, "max_at_trips": max(grid, key=lambda g: g["throughput"])["trips"],
                   "cap_lines": lines, "cap_lines_of_arrived": lines_arr, "first_reach_95pct_of_max": reach95_of_max,
                   "pick": {str(l): G[l] for l in (20, 40, 44, 46, 47, 48, 49, 50, 60, 70, 80)}}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：置き方を変えて、95%を下回る往復を探す ----
    rob = []
    variants = [("共通の場（すれ違える場所なし・間5秒・8時間）", F, {}, 8),
                ("すれ違える場所1か所（60m）", F, {"bays": [60]}, 8),
                ("すれ違える場所2か所（40・80m）", F, {"bays": [40, 80]}, 8),
                ("同じ向きの間3秒", F, {"headway": 3}, 8),
                ("同じ向きの間8秒", F, {"headway": 8}, 8),
                ("1日4時間", F, {}, 4),
                ("1日12時間", F, {}, 12)]
    variants += [(f"場の種 {2490 * 100 + k}", make_field(2490 * 100 + k), {}, 8) for k in range(1, 6)]
    for name, fld, kw, hours in variants:
        start = 40 if kw.get("bays") else 30
        cap, seen = find_cap(fld, 0.95, start=start, step=6, hours=hours, **kw)
        tp, w = seen[cap]
        tpp, wp = seen.get(cap - 1, (float("nan"), float("nan")))
        rob.append({"variant": name, "hours": hours, "first_below95": cap, "throughput": tp, "share": tp / cap,
                    "mean_wait": w, "prev_share": tpp / (cap - 1), "prev_mean_wait": wp,
                    "n_trips_counted": len(seen)})
        print(name, cap, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 確かめ：1日の長さで、頭打ちの前後の待ちがどれだけ変わるか ----
    dl = []
    for l in (40, 44, 48, 60):
        row = {"trips": l}
        for h in (4, 8, 12):
            tp, w = (G[l]["throughput"], G[l]["mean_wait"]) if h == 8 else run_hours(F, l, h)
            row[f"wait_{h}h"] = w; row[f"throughput_{h}h"] = tp
        dl.append(row)
        print("day", l, round(time.time() - t0, 1))
    out["day_length"] = dl

    # ---- 書き出し ----
    with open(RES / "a2490_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "grid.csv", grid)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "day_length.csv", dl)
    wcsv(DATA / "throughput_wait_by_trips.csv",
         [{"trips": g["trips"], "throughput": g["throughput"], "mean_wait": g["mean_wait"]} for g in grid])

    cap = lines["0.95"]["first_below"]
    T = np.array([g["trips"] for g in grid]); TP = np.array([g["throughput"] for g in grid])
    W = np.array([g["mean_wait"] for g in grid])
    # ---- 図1：来る量と運べる量 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot([0, 82], [0, 82], color=GRAY, lw=1, ls=":", label="来る量と同じ")
    ax.plot([0, 82], [0, 0.95 * 82], color=GREEN, lw=1, ls="--", label="来る量の95%")
    ax.plot(T, TP, "o-", color=BLUE, ms=3.5, lw=1.4, label="1時間に運べる量（30日の平均）")
    ax.plot([cap], [G[cap]["throughput"]], "o", color=ORANGE, ms=9, zorder=5)
    ax.annotate(f"{cap}往復で来る量の95%を下回る\n（運べる量 {G[cap]['throughput']:.2f}台/時）",
                xy=(cap, G[cap]["throughput"]), xytext=(52, 30), fontsize=9, color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.axhline(max_tp, color=INK, lw=0.8, ls="-.")
    ax.text(21, max_tp + 1.2, f"いちばん多い運べる量 {max_tp:.2f}台/時", fontsize=8.5, color=INK)
    ax.set_xlim(18, 82); ax.set_ylim(0, 82)
    ax.set_xlabel("来る量（1時間の往復）"); ax.set_ylabel("1時間に奥を出た行きの台数")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("来る量を増やしても、運べる量は47台/時ほどで頭打ちになる")
    save(fig, "a2490_throughput.png", SRC + "。すれ違える場所なし、8時間のうちに奥を出た行きを数えた")

    # ---- 図2：来る量と1回あたりの待ち時間 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(T, W, "o-", color=BLUE, ms=3.5, lw=1.4)
    ax.set_yscale("log")
    for l, c in ((20, GRAY), (40, GRAY), (cap, ORANGE)):
        ax.plot([l], [G[l]["mean_wait"]], "o", color=c, ms=8, zorder=5)
        ax.text(l + 1 if l == 20 else l - 1, G[l]["mean_wait"] * 1.5, f"{l}往復\n{G[l]['mean_wait']:.1f}秒", fontsize=8.5,
                color=ORANGE if l == cap else INK, ha="left" if l == 20 else "right")
    ax.axvline(cap, color=ORANGE, lw=1, ls="--")
    ax.set_xlim(18, 82)
    ax.set_xlabel("来る量（1時間の往復）"); ax.set_ylabel("1回あたりの待ち時間の平均（秒、目盛りは10倍ごと）")
    ax.set_title("頭打ちの近くで、待ち時間は急に伸びる")
    save(fig, "a2490_wait.png", SRC + "。待ち時間は1日8時間に来た車を全部通り抜けるまで数えた")

    # ---- 図3：置き方を変えたときの、95%を下回る往復 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(rob))[::-1]
    vals = [x["first_below95"] for x in rob]
    ax.barh(y, vals, color=[ORANGE] + [LIGHT] * (len(rob) - 1), height=0.6)
    for yi, x in zip(y, rob):
        ax.text(x["first_below95"] + 1, yi, f"{x['first_below95']}往復（待ち {x['mean_wait']:.1f}秒）", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([x["variant"] for x in rob], fontsize=9)
    ax.set_xlim(0, max(vals) * 1.4)
    ax.set_xlabel("運べる量が来る量の95%を初めて下回る往復（1時間）")
    ax.set_title("頭打ちの位置は、すれ違える場所の数で大きく動く")
    save(fig, "a2490_robust.png", SRC + "。場の種を変えた5通りは場を作り直した。括弧はその往復の1回あたりの待ち時間の平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
