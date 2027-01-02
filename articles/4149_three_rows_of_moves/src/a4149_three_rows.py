"""4149 動きを3行つないだ選び方の全部は、何通りずつの違う並びに着くか（数え上げ。乱数は場の確かめだけ）"""
import csv, json
from common import *

NO = 4149
SRC = "出典：作成者が置いた架空の鐘の並び（記事4149。動きの選び方の数え上げ）"
r = round_half_up


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def ways(n, rule="all", rows=3):
    """始めの並びから、動きを rows 回選ぶ選び方の数を、着く並びごとに数える"""
    T = field(n)[2][:, move_set(n, rule)]
    w = np.zeros(len(T), dtype=np.int64); w[0] = 1
    for _ in range(rows):
        w = w[T].sum(1)                  # どの動きも、2回続けると元に戻る
    return w


def other_way(n):
    """別の作り：並びを文字の組で持ち、3行ぶんを1つずつたどる"""
    kinds = [()]
    for i in range(n - 1):
        kinds += [k + (i,) for k in kinds if not k or k[-1] < i - 1]
    kinds = [k for k in kinds if k]

    def move(s, k):
        s = list(s)
        for i in k:
            s[i], s[i + 1] = s[i + 1], s[i]
        return "".join(s)
    first = "".join(map(str, range(1, n + 1))); ends = {}
    for a in kinds:
        x = move(first, a)
        for b in kinds:
            y = move(x, b)
            for c in kinds:
                z = move(y, c); ends[z] = ends.get(z, 0) + 1
    return {"kinds": len(kinds), "choices": sum(ends.values()), "orders": len(ends), "back_to_start": ends[first], "most_ways": max(ends.values()), "one_way_orders": sum(v == 1 for v in ends.values())}


def name(m):
    return "と".join(f"{a + 1}・{a + 2}" for a in m)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    # 鐘の数ごと
    main_rows, rule_rows = [], []
    for rule, tag in (("all", "全部の動き"), ("two", "2組以上だけ"), ("one", "1組だけ")):
        for n in (4, 5, 6, 7, 8):
            if rule != "all" and n not in (5, 6, 7):
                continue
            C, J = field(n)[1], move_set(n, rule); w = ways(n, rule); K = len(J); k = int((w > 0).sum())
            row = {"rule": tag, "bells": n, "kinds": K, "moving_bells_mean": r(np.mean([2 * len(C[j]) for j in J]), 2), "choices": K ** 3, "orders_reached": k,
                   "share_of_choices_pct": r(100 * k / K ** 3, 2), "choices_per_order": r(K ** 3 / k, 2), "all_orders": math.factorial(n), "share_of_all_orders_pct": r(100 * k / math.factorial(n), 2),
                   "back_to_start_choices": int(w[0]), "most_ways": int(w.max()), "one_way_orders": int((w == 1).sum())}
            assert w.sum() == K ** 3
            (main_rows if rule == "all" else rule_rows).append(row)
    wcsv(RES / "by_bells.csv", main_rows); wcsv(RES / "by_rule.csv", rule_rows)
    out["main"] = {str(x["bells"]): x for x in main_rows}; out["rules"] = rule_rows
    a, b = out["main"]["5"], out["main"]["7"]
    out["times_5_to_7"] = {k: r(b[k] / a[k], 2) for k in ("kinds", "choices", "orders_reached")}
    # 行ごと
    by_row = []
    for n in (5, 6, 7, 8):
        K = len(field(n)[1]); d = rows_between(n); now = {0}; T = field(n)[2]; cur = np.array([0])
        for k in range(1, n + 1):
            cur = np.unique(T[cur])
            by_row.append({"bells": n, "row": k, "choices": K ** k, "orders_reached": len(cur), "share_of_choices_pct": float(f"{100 * len(cur) / K ** k:.4g}"), "share_of_all_orders_pct": r(100 * len(cur) / len(T), 2), "orders_within_row": int((d <= k).sum())})
    wcsv(RES / "by_row.csv", by_row); out["by_row_6"] = [x for x in by_row if x["bells"] == 6]
    # 6つの鐘：何通りの選び方で着くか
    w = ways(6); v, c = np.unique(w[w > 0], return_counts=True)
    wcsv(DATA / "ways_6_bells.csv", [{"ways": int(x), "orders": int(y), "choices": int(x * y)} for x, y in zip(v, c)])
    top = np.sort(w)[::-1]; cs = np.cumsum(top)
    out["ways_6"] = {"ten_or_more_orders": int((w >= 10).sum()), "ten_or_more_choices_pct": r(100 * w[w >= 10].sum() / 1728, 2), "median_ways": float(np.median(w[w > 0])), "orders_covering_half_of_choices": int(np.argmax(cs >= 864) + 1),
                      "orders_reached_by_more_ways_than_start": int((w > w[0]).sum()), "most_way_orders": ["".join(str(i + 1) for i in field(6)[0][k]) for k in np.flatnonzero(w == w.max())]}
    # 同じ動きを続ける選び方を除く
    P, C, T = field(6); K = 12; keep = []; drop = []
    for i in range(K):
        for j in range(K):
            for k in range(K):
                (drop if i == j or j == k else keep).append(int(T[T[T[0, i], j], k]))
    out["no_same_move_in_a_row"] = {"removed_choices": len(drop), "removed_reach": len(set(drop)), "kept_choices": len(keep), "kept_reach": len(set(keep)), "kept_share_pct": r(100 * len(set(keep)) / len(keep), 2)}
    out["other_way"] = {str(n): other_way(n) for n in (5, 6, 7)}
    out["other_way_equal"] = all(out["other_way"][str(n)][k] == out["main"][str(n)][k2] for n in (5, 6, 7) for k, k2 in (("kinds", "kinds"), ("choices", "choices"), ("orders", "orders_reached"), ("back_to_start", "back_to_start_choices"), ("most_ways", "most_ways"), ("one_way_orders", "one_way_orders")))
    # 図3に使う、同じ並びに着く3つの選び方（着く並びが4・5・6番目まで動くもののうち、選び方が3通りの始めの並び）
    target = next(k for k in np.flatnonzero(w == 3) if (P[k] != np.arange(6)).all())
    sel = [(i, j, k) for i in range(K) for j in range(K) for k in range(K) if T[T[T[0, i], j], k] == target]
    out["figure_example"] = {"order": [int(x) + 1 for x in P[target]], "choices": [[name(C[i]) for i in s] for s in sel]}
    with open(RES / "a4149_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1
    X = np.arange(5); ch = [x["choices"] for x in main_rows]; od = [x["orders_reached"] for x in main_rows]; sh = [x["share_of_choices_pct"] for x in main_rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    axes[0].plot(X, ch, "o-", color=GRAY); axes[0].plot(X, od, "o-", color=BLUE); axes[0].set_yscale("log"); axes[0].set_ylim(8, 100000)
    for x, p, q in zip(X, ch, od):
        axes[0].text(x, p * 1.45, f"{p:,}", ha="center", color="#6b6a65", fontsize=10); axes[0].text(x, q / 1.95, f"{q:,}", ha="center", color=BLUE, fontsize=10)
    axes[0].text(1.55, 9000, "3行の選び方", color="#6b6a65", ha="right"); axes[0].text(3.05, 75, "着く並び", color=BLUE)
    axes[0].set_ylabel("通り（1目もりで10倍）"); axes[0].set_title("選び方の数と、着く並びの数", fontsize=12)
    axes[1].bar(X, sh, .6, color=BLUE)
    for x, p in zip(X, sh):
        axes[1].text(x, p + .7, f"{r(p, 2):.2f}%", ha="center")
    axes[1].set_ylim(0, 38); axes[1].set_ylabel("着く並び÷選び方（%）"); axes[1].set_title("鐘が多いほど、重なりは増える", fontsize=12)
    for ax in axes:
        ax.set_xticks(X); ax.set_xticklabels([f"{n}つ" for n in (4, 5, 6, 7, 8)]); ax.set_xlabel("鐘の数")
    fig.tight_layout(); save(fig, "a4149_by_bells.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); z = out["by_row_6"]; X = np.arange(1, 7); h = [x["orders_reached"] for x in z]
    ax.bar(X, h, .62, color=BLUE); ax.axhline(720, color=INK, ls=":", lw=1.2); ax.text(.55, 735, "全部の並び 720通り", fontsize=10)
    for x, q in zip(X, z):
        ax.text(x, q["orders_reached"] + 12 if x < 6 else 650, f"{q['orders_reached']}通り", ha="center", color=INK if x < 6 else "white")
    ax.set_xticks(X); ax.set_xticklabels([f"{x}行目\n（{q['choices']:,}）" for x, q in zip(X, z)], fontsize=10); ax.set_xlabel("何行目か（かっこは選び方の数）"); ax.set_ylim(0, 800); ax.set_ylabel("ちょうどその行で着ける並び（通り）")
    ax.set_title("6つの鐘：選び方は1行ごとに12倍、着ける並びは720通りで止まる"); save(fig, "a4149_by_row.png", SRC, y=-0.09)
    # 図3
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.2))
    for ax, s, t in zip(axes, sel, "①②③"):
        x = 0
        for row in range(4):
            for p in range(6):
                ax.scatter(p, -row, s=330, facecolor="white", edgecolor=GRAY, lw=1.4, zorder=3); ax.text(p, -row - .015, str(P[x][p] + 1), ha="center", va="center", zorder=4)
            ax.text(-.75, -row, f"{row}行目", ha="right", va="center", fontsize=9.5)
            if row < 3:
                for q in C[s[row]]:
                    ax.plot([q, q + 1], [-row - .28, -row - .72], color=INK, lw=1.6); ax.plot([q + 1, q], [-row - .28, -row - .72], color=INK, lw=1.6)
                x = T[x, s[row]]
        ax.set_xlim(-2.1, 5.5); ax.set_ylim(-3.45, .45); ax.axis("off"); ax.set_title(f"選び方{t}", fontsize=12)
    fig.suptitle("同じ並びに着く、3行の選び方（この並びに着くのは、この3通りだけ）", y=1.0, fontsize=13)
    save(fig, "a4149_same_end.png", SRC + "。0行目は始めの並び、×は入れかえる組")


main()
