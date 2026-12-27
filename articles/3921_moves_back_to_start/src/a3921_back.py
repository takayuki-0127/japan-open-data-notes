"""3921 組みひもの並びが始めに戻る手数と、でたらめに同じ回数越させて始めの並びになっている割合（組みひも）

決まりどおり：左右の端の糸を交互に真ん中へ移し、始めの並びに戻る手数を数える。
でたらめ：並びの全部を持って割合を足し進め、決まりどおりの1回りと同じ回数だけ越したところの割合を出す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import (carry, goal, back_to_start, rule_lines, draw_spots, weave, AllLines, field_check, rounded, places,
                    round_half_up, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE)

SRC = "出典：作成者が置いた架空のデータ（記事3921）"
SIZES = (3, 5, 7, 9)


def f(v, nd=4):
    return round_half_up(float(v), nd)


def ci(x):
    x = np.asarray(x, float) * 100
    e = 1.96 * x.std(ddof=1) / len(x) ** .5
    return [f(x.mean()), f(x.mean() - e), f(x.mean() + e)]


def back_any(n, a, b):
    """左端の糸を場所 a へ、右端の糸を場所 b へ、を交互にくり返して、始めの並びに戻る手数"""
    pair = carry(n, 0, a)[carry(n, 1, b)]
    line = np.arange(n)
    for k in range(1, 10_000):
        line = line[pair]
        if (line == np.arange(n)).all():
            return 2 * k
    raise RuntimeError("戻らない")


def back_by_list(n):
    """別の作り：リストの出し入れだけで、始めの並びに戻る手数を数える"""
    line, k = list(range(n)), 0
    while True:
        x = line.pop(0); line.insert(n // 2, x)
        x = line.pop(); line.insert((n - 1) // 2, x)
        k += 2
        if line == list(range(n)):
            return k


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as h:
        assert len({len(r) for r in csv.reader(h)}) == 1


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED

    # ---- 決まりどおり（式どおり） ----
    rule = [{"strands": n, "moves_rule": back_to_start(n), "moves_one_further": back_to_start(n, 1),
             "crossings_rule": back_to_start(n) * (n // 2)} for n in range(3, 16)]
    out["rule"] = rule
    out["rule_same_by_other_way"] = all(back_by_list(r["strands"]) == r["moves_rule"] for r in rule)
    wcsv(RES / "rule_moves.csv", rule)
    dest = []
    for n in (3, 5, 7, 9, 11):
        v = [(back_any(n, a, b), a, n - 1 - b) for a in range(1, n) for b in range(n - 1) if b <= a]
        k = [x[0] for x in v]
        dest.append({"strands": n, "ways": len(v), "least": min(k), "most": max(k), "ways_at_most": k.count(max(k)),
                     "formula_mismatch": sum(x != 2 * (2 * n - 1 - p - q) for x, p, q in v)})
    out["all_destinations"] = dest
    wcsv(RES / "all_destinations.csv", dest)

    # ---- でたらめに同じ回数越させる ----
    rand, curve = [], {}
    for n in SIZES:
        a = AllLines(n); K = back_to_start(n) * (n // 2)
        c, half = [], None
        for t, p in enumerate(a.spread(2 * K)):
            c.append(100 * p[0])
            if t == K // 2:
                half = p.copy()
        curve[n] = c
        r = {"strands": n, "crossings": K, "start_pct": f(c[K]), "half_crossings_pct": f(c[K // 2]), "double_crossings_pct": f(c[2 * K]),
             "limit_even_pct": f(200 / len(a.lines), 6), "sum_of_squares_pct": f(100 * float(half @ half)),
             "one_in": int(round(100 / c[K]))}
        # くり返しで確かめる（9本は10万本ずつ10回）
        hit = []
        for part in range(1 if n < 9 else 10):
            rng = np.random.default_rng([3921, n, 1] + ([part] if n == 9 else []))
            hit.append((weave(draw_spots(rng, n, 100_000, K), n)[:, -1] == np.arange(n)).all(axis=1))
        hit = np.concatenate(hit); m = ci(hit)
        r.update(check_runs=len(hit), check_hits=int(hit.sum()), check_pct=m[0], check_low=m[1], check_high=m[2])
        if n < 9:
            hit = np.concatenate([(weave(draw_spots(np.random.default_rng([3921, n, 2, k]), n, 20_000, K, True), n)[:, -1]
                                   == np.arange(n)).all(axis=1) for k in range(5)]); m = ci(hit)
            r.update(no_repeat_pct=m[0], no_repeat_low=m[1], no_repeat_high=m[2])
        else:
            r.update(no_repeat_pct="", no_repeat_low="", no_repeat_high="")
        rand.append(r); print(r, flush=True)
    out["random_same_crossings"] = rand
    wcsv(RES / "random_same_crossings.csv", rand)
    wcsv(DATA / "start_pct_by_crossings.csv", [{"strands": n, "crossings": t, "start_pct": f(v, 6)} for n in SIZES for t, v in enumerate(curve[n])])
    (RES / "a3921_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：7本の糸の道 ----
    w = places(rule_lines(7, 14)).astype(int)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for s in range(7):
        ax.plot(w[:, s], range(15), color=INK if s == 0 else LIGHT, lw=3 if s == 0 else 2, zorder=3 if s == 0 else 1)
    ax.set_ylim(14.4, -0.4); ax.set_yticks(range(15)); ax.set_xticks(range(7))
    ax.set_xlabel("場所（左から）"); ax.set_ylabel("手数"); ax.set_title("7本を決まりどおりに組むと、14手で始めの並びに戻る")
    ax.legend(handles=[Line2D([], [], color=INK, lw=3, label="始めに左端にいた糸0"), Line2D([], [], color=LIGHT, lw=2, label="ほかの6本")],
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save(fig, "a3921_paths.png", SRC + "。どの線も、始めと同じ場所で終わる", y=-0.04)

    # ---- 図2：本数ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3)); x = np.arange(4)
    pick = {r["strands"]: r for r in rule}
    for off, key, col, lab in ((-.2, "moves_rule", ORANGE, "真ん中へ移す（決まりどおり）"), (.2, "moves_one_further", PURPLE, "1つ先へ移す")):
        v = [pick[n][key] for n in SIZES]; axes[0].bar(x + off, v, .38, color=col, label=lab)
        for i, k in zip(x, v):
            axes[0].text(i + off, k + .3, f"{k}手", ha="center", fontsize=9)
    axes[0].set_ylim(0, 23); axes[0].set_ylabel("始めの並びに戻る手数"); axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_title("戻る手数（式どおり）")
    axes[1].plot(x, [r["start_pct"] for r in rand], "o-", color=BLUE, label="でたらめ")
    axes[1].plot(x, [r["limit_even_pct"] for r in rand], "--", color=INK, lw=1, label="手数を増やした先（式どおり、偶数回）")
    for i, r in zip(x, rand):
        axes[1].text(i + .07, r["start_pct"] * 1.35, f"{r['start_pct']}%", fontsize=9)
    axes[1].set_yscale("log"); axes[1].set_ylim(2e-4, 300); axes[1].set_xlim(-.3, 3.7)
    axes[1].set_yticks([.001, .01, .1, 1, 10, 100]); axes[1].set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100"])
    axes[1].set_ylabel("始めの並びのひも（%、10倍ごと）"); axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    axes[1].set_title("でたらめに同じ回数だけ越させたとき")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"{n}本" for n in SIZES])
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"{r['strands']}本\n越す{r['crossings']}回" for r in rand])
    fig.tight_layout(); save(fig, "a3921_moves_and_random.png", SRC)

    # ---- 図3：越す回数を増やす ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for ax, n in zip(axes, (5, 7)):
        c = curve[n]; K = back_to_start(n) * (n // 2); t = np.arange(4, 2 * K + 1, 2)
        ax.plot(t, [c[k] for k in t], "o-", ms=3.5, color=BLUE, label="でたらめ（偶数回だけ）")
        lim = 200 / np.prod(np.arange(1, n + 1)); ax.axhline(lim, color=INK, ls="--", lw=1, label=f"手数を増やした先 {f(lim)}%")
        ax.plot([K], [c[K]], "o", ms=9, mfc="none", mec=ORANGE, mew=2, label=f"決まりどおりなら戻る{K}回：{f(c[K])}%")
        ax.set_ylim(0); ax.set_xlabel("越した回数"); ax.set_ylabel("始めの並びになっているひも（%）"); ax.set_title(f"{n}本"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3921_by_crossings.png", SRC + "。奇数回では、必ず0%（作りどおり）。左右で縦の目盛りが違う")


if __name__ == "__main__":
    main()
