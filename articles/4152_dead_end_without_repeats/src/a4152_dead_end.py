"""4152 同じ並びを2度使わずにでたらめに進むとき、残った行き先の数を見て、次の行の行き止まりに気づけるか"""
import csv, json
from common import *

NO = 4152
SRC = "出典：作成者が置いた架空の鐘の並び（記事4152。乱数の種 4152）"
r = round_half_up
R4 = lambda x: r(x, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def watch(rng, runs, n, rule="all"):
    """共通の場の「使わない進み方」と同じ引き方で進み、並びごとに、まだ使っていない行き先の数も残す。
    返り値：鳴らした並びの数、left[回, k]＝k番目に鳴らした並びでの行き先の数（進み終わった後は -1）"""
    T = field(n)[2][:, move_set(n, rule)]; m = len(T); used = np.zeros((runs, m), bool); used[:, 0] = True
    x = np.zeros(runs, int); al = np.arange(runs); cnt = np.ones(runs, int); left = np.full((runs, m + 2), -1, np.int8); k = 0
    while len(al):
        k += 1; y = T[x[al]]; free = ~used[al[:, None], y]; s = free.sum(1); left[al, k] = s
        go = s > 0; al, y, free = al[go], y[go], free[go]
        if not len(al):
            break
        key = rng.random(free.shape); key[~free] = -np.inf; nx = y[np.arange(len(al)), key.argmax(1)]
        x[al] = nx; used[al, nx] = True; cnt[al] += 1
    return cnt, left


def share(d, a):
    """回ごとの数から、合わせた割合（%）と、回を1まとまりとした ±1.96×標準誤差"""
    d, a = d.astype(float), a.astype(float); p = d.sum() / a.sum()
    return 100 * p, 196 * (d - p * a).std(ddof=1) / math.sqrt(len(a)) / a.mean()


def signs(c, left, n):
    """行き先の数は、次の行の行き止まりの知らせになるか。全部を鳴らし切って終わった回は、行き止まりに数えない"""
    m = math.factorial(n); I = np.arange(len(c)); dead = c < m; now, nxt = left[:, 1:-1], left[:, 2:]
    stop = (nxt == 0) & dead[:, None]; on = now > 0; out = {}
    one = now == 1; a, d = one.sum(1), (one & stop).sum(1); p, h = share(d, a)
    out["next_dead_after_one_pct"], out["next_dead_half"] = R4(p), R4(h); w = a > 0
    out["same_mean_of_runs_pct"] = R4(100 * (d[w] / a[w]).mean()); out["one_rows_per_run"] = R4(a.mean()); out["runs_without_one_pct"] = R4(100 * (~w).mean())
    col = np.arange(1, now.shape[1] + 1)[None, :]; out["within_3_rows_after_one_pct"] = R4(share((one & dead[:, None] & (c[:, None] - col <= 3)).sum(1), a)[0])
    out["next_dead_any_row_pct"] = R4(share((on & stop).sum(1), on.sum(1))[0])
    for g in (1, 2, 3, 5, 10, 20):
        ok = dead & (c - g >= 1); v = left[I[ok], c[ok] - g]; out[f"exits_{g}_before"] = R4(v.mean())
        if g in (1, 3):
            out[f"exits_{g}_before_half"] = R4(half_width(v))
    v = left[I[dead], c[dead] - 1]; out["one_exit_1_before_pct"] = R4(100 * (v == 1).mean()); out["exits_all_rows"] = R4(now[on].mean())
    f = one.argmax(1) + 1; out["first_one_at_pct"] = R4(100 * np.median(f[w]) / m); out["rows_after_first_one_p50"] = R4(np.median(c[w] - f[w]))
    for k, z in (("first_half", col * 2 <= m), ("second_half", col * 2 > m)):
        q = one & z; out[f"one_{k}_pct"] = R4(share((q & stop).sum(1), q.sum(1))[0]) if q.any() else None
    return out


def by_exits(c, left, n):
    dead = c < math.factorial(n); now, nxt = left[:, 1:-1], left[:, 2:]; stop = (nxt == 0) & dead[:, None]; on = now > 0; rows = []
    for k in range(1, len(field(n)[1])):
        a, b = now == k, on & (now <= k); pick = lambda q: (q & stop).sum()
        rows.append({"bells": n, "exits": k, "rows_per_run": R4(a.sum() / len(c)), "next_dead_pct": R4(100 * pick(a) / a.sum()), "share_of_stops_pct": R4(100 * pick(a) / dead.sum()),
                     "up_to_rows_per_run": R4(b.sum() / len(c)), "up_to_next_dead_pct": R4(100 * pick(b) / b.sum()), "up_to_share_of_stops_pct": R4(100 * pick(b) / dead.sum())})
    return rows


def look(c, n):
    a = c / math.factorial(n) * 100
    return {"mean_pct": R4(a.mean()), "half": R4(half_width(a)), "p10_pct": R4(np.percentile(a, 10)), "p50_pct": R4(np.percentile(a, 50)), "p90_pct": R4(np.percentile(a, 90)), "min_pct": R4(a.min()), "max_pct": R4(a.max()),
            "stopped_before_half_pct": R4(100 * (a < 50).mean()), "all_rung_runs": int((c == math.factorial(n)).sum()), "mean_orders": R4(c.mean())}


def other_way(n, runs):
    """別の作り：並びを文字の組で持ち、1行ずつ作る"""
    rng = np.random.default_rng([NO, 9, n]); kinds = [()]
    for i in range(n - 1):
        kinds += [k + (i,) for k in kinds if not k or k[-1] < i - 1]
    kinds = [k for k in kinds if k]; near = {}

    def nexts(s):
        if s not in near:
            o = []
            for k in kinds:
                t = list(s)
                for i in k:
                    t[i], t[i + 1] = t[i + 1], t[i]
                o.append("".join(t))
            near[s] = o
        return near[s]
    a, ones, hit, b1, b3 = [], [], [], [], []
    for _ in range(runs):
        s = "".join(map(str, range(1, n + 1))); seen = {s}; e = []
        while True:
            o = [t for t in nexts(s) if t not in seen]; e.append(len(o))
            if not o:
                break
            s = o[int(rng.integers(len(o)))]; seen.add(s)
        a.append(100 * len(seen) / math.factorial(n)); ones.append(e.count(1)); hit.append(int(e[-2] == 1)); b1.append(e[-2])
        if len(e) > 3:
            b3.append(e[-4])
    a = np.array(a); p, h = share(np.array(hit), np.array(ones))
    return {"bells": n, "runs": runs, "mean_pct": R4(a.mean()), "half": R4(half_width(a)), "next_dead_after_one_pct": R4(p), "next_dead_half": R4(h), "exits_1_before": R4(np.mean(b1)), "exits_3_before": R4(np.mean(b3))}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    six, pool, table = {5: [], 6: []}, {5: [], 6: []}, []
    for s in [NO] + [NO * 100 + i for i in range(1, 6)]:
        rng = np.random.default_rng([s, 1])
        for n, N in ((5, 20000), (6, 4000)):
            c, left = watch(rng, N, n); pool[n].append((c, left))
            six[n].append({"bells": n, "run": "主な値" if s == NO else f"作り直し{s - NO * 100}", "runs": N, **signs(c, left, n), **look(c, n)})
            if s == NO:
                table += by_exits(c, left, n)
    wcsv(RES / "six_runs.csv", six[5] + six[6]); wcsv(RES / "by_exits.csv", table); out["by_exits"] = table
    for n in (5, 6):
        z = six[n][1:]; c = np.concatenate([x[0] for x in pool[n]]); left = np.concatenate([x[1] for x in pool[n]])
        out[f"bells_{n}"] = {"main": six[n][0], "remake": {k: [min(x[k] for x in z), max(x[k] for x in z)] for k in six[n][0] if k not in ("bells", "run", "runs")}, "pooled": {"runs": len(c), **signs(c, left, n), **look(c, n)}}
    # 鐘の数・決まりを変える
    rng = np.random.default_rng([NO, 2]); rows = []
    for n, rule, N in ((4, "all", 20000), (7, "all", 300), (5, "two", 20000), (6, "two", 4000), (5, "one", 20000), (6, "one", 4000)):
        c, left = watch(rng, N, n, rule); can = int((rows_between(n, rule) >= 0).sum())
        rows.append({"bells": n, "rule": {"all": "全部の動き", "two": "2組以上だけ", "one": "1組だけ"}[rule], "runs": N, **signs(c, left, n), **look(c, n), "orders_can_reach": can})
    wcsv(RES / "by_rule.csv", rows); out["rules"] = rows
    before = [{"bells": n, "rows_before": g, "exits_mean": out[f"bells_{n}"]["main"][f"exits_{g}_before"]} for n in (5, 6) for g in (1, 2, 3, 5, 10, 20)]
    wcsv(DATA / "exits_before_stop.csv", before)
    out["other_way"] = [other_way(5, 5000), other_way(6, 1000)]
    with open(RES / "a4152_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    for ax, n in zip(axes, (5, 6)):
        z = [x for x in table if x["bells"] == n and x["exits"] <= 6]; v = [x["next_dead_pct"] for x in z]; ax.bar(range(1, 7), v, .62, color=BLUE)
        for x in z:
            ax.text(x["exits"], x["next_dead_pct"] + .3, f"{r(x['next_dead_pct'], 1)}%", ha="center")
        ax.set_title(f"{n}つの鐘", fontsize=12); ax.set_xticks(range(1, 7)); ax.set_xlabel("いまの行で残っている行き先（通り）")
    axes[0].set_ylabel("次の行で行き止まりになる割合（%）"); axes[0].set_ylim(0, 18)
    fig.suptitle("行き先が1通りになっても、次の行で行き止まりになるのは1割前後", fontsize=13); fig.tight_layout(); save(fig, "a4152_next_is_stop.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); pos = {20: 0, 10: 1, 5: 2, 3: 3, 2: 4, 1: 5}
    for n, st, dy in ((5, "o--", -.62), (6, "o-", .28)):
        z = sorted((x for x in before if x["bells"] == n), key=lambda x: pos[x["rows_before"]]); q = [x["exits_mean"] for x in z]
        ax.plot(range(6), q, st, color=BLUE, mfc="white" if n == 5 else BLUE, label=f"{n}つの鐘（始めは{len(field(n)[1])}通り）")
        for x, h in enumerate(q):
            ax.text(x, h + dy, f"{r(h, 1)}", ha="center", fontsize=10)
    ax.plot([6], [0], "s", color=INK, ms=7); ax.text(6, .28, "0", ha="center"); ax.set_xticks(range(7)); ax.set_xticklabels(["20行前", "10行前", "5行前", "3行前", "2行前", "1行前", "行き止まり"])
    ax.set_ylim(0, 8); ax.set_ylabel("残っている行き先の平均（通り）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("行き止まりの1行前でも、行き先は平均2通り以上残っている"); save(fig, "a4152_rows_before.png", SRC + "。横軸の行の間隔は等しくない")
    # 図3
    cell = {(x["bells"], x["rule"]): x["next_dead_after_one_pct"] for x in rows}
    for n in (5, 6):
        cell[n, "全部の動き"] = out[f"bells_{n}"]["main"]["next_dead_after_one_pct"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True, gridspec_kw={"width_ratios": [1, 1.25]})
    v = [cell[n, "全部の動き"] for n in (4, 5, 6, 7)]; axes[0].bar(range(4), v, .6, color=BLUE)
    for x, h in enumerate(v):
        axes[0].text(x, h + .35, f"{r(h, 1)}%", ha="center")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["4つ", "5つ", "6つ", "7つ"]); axes[0].set_title("鐘の数（全部の動き）", fontsize=12); axes[0].set_ylabel("次の行で行き止まりになる割合（%）")
    for dx, rule, col in ((-.27, "全部の動き", BLUE), (0, "2組以上だけ", GREEN), (.27, "1組だけ", PURPLE)):
        h = [cell[n, rule] for n in (5, 6)]; axes[1].bar(np.arange(2) + dx, h, .25, color=col, label=rule)
        for x, q in enumerate(h):
            axes[1].text(x + dx, q + .35, f"{r(q, 1)}%", ha="center", fontsize=10)
    axes[1].set_xticks(range(2)); axes[1].set_xticklabels(["5つ", "6つ"]); axes[1].set_title("使ってよい動き", fontsize=12); axes[1].legend(frameon=False, ncol=3, loc="upper center", fontsize=10); axes[0].set_ylim(0, 20)
    fig.suptitle("行き先が1通りになった行のうち、次の行で行き止まりになる割合", fontsize=13); fig.tight_layout(); save(fig, "a4152_bells_and_rules.png", SRC)


main()
