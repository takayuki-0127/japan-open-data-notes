"""記事4156：同じ鐘が3行続けて同じ場所で鳴る所は、動きの決まりでどれだけ減るか"""
import csv, json
import numpy as np
from common import *

r4 = lambda v: round_half_up(float(v), 4)
pct = lambda v: r4(100 * float(np.mean(v)))
g1 = lambda v, d=1: f"{round_half_up(v, d):.{d}f}"


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:            # 読み直して、列の数がそろっているか確かめる
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def dump(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def name_of(m):
    """動きの名前。場所は1から数える"""
    return "と".join(f"{a + 1}・{a + 2}" for a in m)


def draw_row(ax, y, row, follow=(), x0=0, color=BLUE, size=230):
    """1つの行を、番号の入った丸で横に並べる。follow の鐘だけ色を付ける（鐘は0から数える）"""
    for i, b in enumerate(row):
        on = b in follow
        ax.scatter(x0 + i + 1, y, s=size, facecolor=color if on else "white", edgecolor=color if on else GRAY, lw=1.3, zorder=3)
        ax.text(x0 + i + 1, y, str(b + 1), ha="center", va="center", fontsize=9, color="white" if on else INK, zorder=4)


SEED, N, ROWS = 4156, 10000, 60


def same_three(W, n=BELLS):
    """0〜rows 行の並びの番号から、続く3行の区切りごとに、どこか1か所でも同じ鐘が3行いるか。1回ごとの割合（%）・場所ごと・次の行も同じ鐘の割合"""
    q = field(n)[0][W]; s = q[:, 1:] == q[:, :-1]; z = s[:, 1:] & s[:, :-1]
    return z.any(2).mean(1) * 100, z.mean((0, 1)) * 100, s.mean((0, 1)) * 100, int(z[:, :, [1, n - 2]].sum()), s.any(2).mean() * 100


def look(W, n=BELLS):
    a, place3, place2, second, two = same_three(W, n)
    return {"pct": r4(a.mean()), "half_width": r4(half_width(a)), "three_rows_by_place_pct": [r4(v) for v in place3], "two_rows_by_place_pct": [r4(v) for v in place2], "three_rows_at_2_or_5": second, "two_rows_anywhere_pct": r4(two), "runs": len(W)}


def unused(rng, runs, n=BELLS, rule="all", rows=ROWS):
    """同じ並びを2度使わない決まり。rows 行まで行けた回だけを見る"""
    c, W = unused_walk(rng, runs, n, rule, rows=rows); ok = c == rows + 1
    return W[ok], r4(100 * ok.mean())


def not_twice(rng, runs, rule="all", rows=ROWS):
    """直前の行と同じ動きを選ばない決まり"""
    T, J = field()[2], move_set(BELLS, rule); W = np.zeros((runs, rows + 1), dtype=np.int64); j = rng.integers(len(J), size=runs); W[:, 1] = T[0, J[j]]
    for r in range(2, rows + 1):
        j = (j + 1 + rng.integers(len(J) - 1, size=runs)) % len(J); W[:, r] = T[W[:, r - 1], J[j]]
    return W


def by_pairs(n, rule):
    """式どおりの値：続く2回の動きの組を全部並べ、どちらでも動かない場所がある組を数える"""
    C = [moves_of(n)[j] for j in move_set(n, rule)]; K = len(C)
    stay = np.array([[all(a not in (b, b + 1) for b in m) for a in range(n)] for m in C])
    two = (stay[:, None] & stay[None]).any(2); off = ~np.eye(K, dtype=bool)
    return {"pairs": K * K, "pairs_with_same_place": int(two.sum()), "pct": r4(100 * two.mean()), "not_twice_pairs": K * (K - 1), "not_twice_with_same_place": int(two[off].sum()), "not_twice_pct": r4(100 * two[off].mean()),
            "two_rows_by_place_pct": [r4(v) for v in 100 * stay.mean(0)], "two_rows_anywhere_pct": r4(100 * stay.any(1).mean())}


def another_method(rule, unused_rule, runs, seed):
    """別の作り：並びを文字の組で持ち、1回ずつ60行まで進める"""
    rng = np.random.default_rng(seed); C = [moves_of(BELLS)[j] for j in move_set(BELLS, rule)]; share = []
    for _ in range(runs):
        row = tuple(range(BELLS)); rows = [row]
        while len(rows) <= ROWS:
            nexts = []
            for m in C:
                q = list(row)
                for a in m:
                    q[a], q[a + 1] = q[a + 1], q[a]
                if not unused_rule or tuple(q) not in rows:
                    nexts.append(tuple(q))
            if not nexts:
                break
            row = nexts[int(rng.integers(len(nexts)))]; rows.append(row)
        if len(rows) == ROWS + 1:
            share.append(100 * np.mean([any(a == b == c for a, b, c in zip(*rows[r:r + 3])) for r in range(ROWS - 1)]))
    return {"pct": r4(np.mean(share)), "half_width": r4(half_width(share)), "runs": len(share)}


formula = {"all": by_pairs(6, "all"), "two": by_pairs(6, "two"), "one": by_pairs(6, "one"), "bells_5_two": by_pairs(5, "two"), "bells_7_two": by_pairs(7, "two"), "bells_5_all": by_pairs(5, "all"), "bells_7_all": by_pairs(7, "all")}
runs, show = [], {}
for s in [SEED] + [SEED * 100 + i for i in range(1, 6)]:
    rng = np.random.default_rng([s, 1]); W0 = walk(rng, N, ROWS); W1, ok1 = unused(rng, N)
    rng = np.random.default_rng([s, 1, 9]); W3, ok3 = unused(rng, N, rule="two"); W2 = walk(rng, N, ROWS, rule="two")
    runs.append({"seed": s, "all": look(W0), "all_unused": look(W1) | {"reached_60_pct": ok1}, "two": look(W2), "two_unused": look(W3) | {"reached_60_pct": ok3}})
    if s == SEED:
        show = {"all": W0, "two_unused": W3}
main = runs[0]
rng = np.random.default_rng([SEED, 2]); varied = []
W, ok = unused(rng, N, rule="two"); walk(rng, N, ROWS, rule="two"); varied.append({"setting": "2組以上・続けない", **{k: v for k, v in look(not_twice(rng, N, "two")).items() if k in ("pct", "half_width")}})
W, ok = unused(rng, N, rule="one"); varied.append({"setting": "1組だけ・使わない", **{k: v for k, v in look(W).items() if k in ("pct", "half_width")}}); walk(rng, N, ROWS, rule="one"); not_twice(rng, N, "one")
varied.append({"setting": "全部・続けない", **{k: v for k, v in look(not_twice(rng, N)).items() if k in ("pct", "half_width")}})
lengths = []
for R in (20, 120, 300):
    W, ok = unused(rng, 4000, rows=R); a = look(walk(rng, 4000, R)); b = look(W); lengths.append({"rows": R, "all_pct": a["pct"], "all_half_width": a["half_width"], "all_unused_pct": b["pct"], "all_unused_half_width": b["half_width"], "reached_pct": ok})
bells = []
for n, rows, m in ((5, 20, N), (7, 60, 1500)):
    r2 = np.random.default_rng([SEED, 9, n]); W, ok = unused(r2, m, n, "two", rows); b = look(W, n); bells.append({"bells": n, "rows": rows, "two_formula_pct": formula[f"bells_{n}_two"]["pct"], "two_not_twice_formula_pct": formula[f"bells_{n}_two"]["not_twice_pct"], "two_unused_pct": b["pct"], "two_unused_half_width": b["half_width"], "runs": m, "reached_pct": ok})
another = {"all": another_method("all", False, 400, [SEED, 7]), "all_unused": another_method("all", True, 400, [SEED, 8]), "two": another_method("two", False, 400, [SEED, 10]), "two_unused": another_method("two", True, 400, [SEED, 11])}

keys = ["all", "all_unused", "two", "two_unused"]
dump(RES / "a4156_main.json", {"field_check": check(), "formula": formula, "main": main, "remakes": [{"seed": r["seed"], **{k: {"pct": r[k]["pct"], "half_width": r[k]["half_width"]} for k in keys}} for r in runs[1:]],
                               "remake_range": {k: [min(r[k]["pct"] for r in runs[1:]), max(r[k]["pct"] for r in runs[1:])] for k in keys}, "varied": varied, "by_rows": lengths, "by_bells": bells, "another_method_400": another})
write_csv(RES / "remakes.csv", ["seed"] + [f"{k}_{h}" for k in keys for h in ("pct", "half_width")], [[r["seed"]] + [r[k][h] for k in keys for h in ("pct", "half_width")] for r in runs])
write_csv(RES / "by_place.csv", ["place"] + [f"{k}_three_rows_pct" for k in keys] + ["all_two_rows_formula_pct", "two_two_rows_formula_pct"],
          [[p + 1] + [main[k]["three_rows_by_place_pct"][p] for k in keys] + [formula["all"]["two_rows_by_place_pct"][p], formula["two"]["two_rows_by_place_pct"][p]] for p in range(6)])
write_csv(RES / "by_rows.csv", list(lengths[0]), [list(r.values()) for r in lengths])
write_csv(RES / "by_bells.csv", list(bells[0]), [list(r.values()) for r in bells])
each = {k: same_three(show[k])[0] for k in show}
count = {k: np.bincount((v * (ROWS - 1) / 100).round().astype(int), minlength=ROWS) for k, v in each.items()}
write_csv(DATA / "windows_per_run.csv", ["windows_with_same_place", "all_runs", "two_unused_runs"], [[i, int(count["all"][i]), int(count["two_unused"][i])] for i in range(ROWS)])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の6つの鐘（60行。決まりごとに1万回。乱数の種 4156。記事4156）"
fig, ax = plt.subplots(figsize=(8.4, 4.4))
bars = ((0, formula["all"]["pct"], BLUE, None, "決まりなし"), (1, main["all_unused"]["pct"], BLUE, "//", "同じ並びを使わない"), (2.5, formula["two"]["pct"], GREEN, None, "決まりなし"), (3.5, main["two_unused"]["pct"], GREEN, "//", "同じ並びを使わない"))
for x, v, c, hatch, lab in bars:
    ax.bar(x, v, width=.72, color="white" if hatch else c, edgecolor=c, hatch=hatch, lw=1.6); ax.text(x, v + 1.5, g1(v) + "%", ha="center", fontsize=11)
ax.set_xticks([b[0] for b in bars]); ax.set_xticklabels([b[4] for b in bars]); ax.set_ylim(0, 84); ax.set_ylabel("同じ鐘が3行続けて同じ場所の所（%）")
ax.text(.5, -13.5, "12種類の動きの全部", ha="center", color=BLUE, fontsize=11.5); ax.text(3, -13.5, "2組以上を入れかえる7種類", ha="center", color=GREEN, fontsize=11.5)
ax.set_title("「使わない」決まりで減るのは、全部の動きで約1、2組以上で約6ポイント")
save(fig, "a4156_by_rule.png", SRC.replace("決まりごとに1万回", "決まりなしは式の値、使わないは1万回"), y=-.08)

fig, ax = plt.subplots(figsize=(8.4, 4.3)); p = np.arange(6)
for i, (k, c, hatch, lab) in enumerate((("all", BLUE, None, "全部の動き・決まりなし"), ("all_unused", BLUE, "//", "全部の動き・使わない"), ("two", GREEN, None, "2組以上・決まりなし"), ("two_unused", GREEN, "//", "2組以上・使わない"))):
    ax.bar(p + (i - 1.5) * .2, main[k]["three_rows_by_place_pct"], width=.18, color="white" if hatch else c, edgecolor=c, hatch=hatch, lw=1.2, label=lab)
ax.set_xticks(p); ax.set_xticklabels(["先頭"] + [f"{a}番目" for a in range(2, 6)] + ["末尾"]); ax.set_ylim(0, 44); ax.set_ylabel("その場所で3行続く所（%）"); ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=10)
ax.set_title("3行続く所は、先頭と末尾に多い")
save(fig, "a4156_by_place.png", SRC, y=-.02)

P = field()[0]; L = 15                                          # 平均に近く、始めの15行もその割合に近い回
fig, axs = plt.subplots(1, 2, figsize=(9.4, 7.2), gridspec_kw={"wspace": .1})
for ax, k, c, t in zip(axs, ("all", "two_unused"), (BLUE, GREEN), ("全部の動き・決まりなし", "2組以上・同じ並びを使わない")):
    W = show[k][:, :L + 1]; head = same_three(W)[0]; gap = np.abs(each[k] - each[k].mean()) + np.abs(head - each[k].mean()); e = int(gap.argmin()); q = P[W[e]]
    hit = np.zeros(q.shape, dtype=bool); z = (q[2:] == q[1:-1]) & (q[1:-1] == q[:-2])
    for d in range(3):
        hit[d:L - 1 + d] |= z
    for r in range(L + 1):
        for a in range(6):
            ax.scatter(a + 1, r, s=190, facecolor=c if hit[r, a] else "white", edgecolor=c if hit[r, a] else GRAY, lw=1.2); ax.text(a + 1, r, str(q[r, a] + 1), ha="center", va="center", fontsize=8.5, color="white" if hit[r, a] else INK)
        ax.text(.3, r, f"{r}行目", ha="right", va="center", fontsize=9)
    ax.set_xlim(-.6, 6.6); ax.set_ylim(L + .6, -.7); ax.axis("off"); ax.set_title(f"{t}\n（3行続く所：始めの{L - 1}か所のうち{int(z.any(1).sum())}か所）", fontsize=11)
fig.text(.5, .08, "色の丸は、同じ鐘が3行以上続けて同じ場所にいる所。60行の割合も始めの15行の割合も平均に近い回を選んだ", ha="center", fontsize=9.5)
save(fig, "a4156_example.png", SRC, y=.05)
