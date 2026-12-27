"""記事3895：36個の点の四角・三角・六角の網目から線を1割消し、描くのに要る画数の変わり方を数える。"""
import csv, json
from math import comb
from common import *

SRC = "作成者が置いた架空の網目（記事3895。乱数の種 3895）"
KINDS = [("四角", "square"), ("三角", "triangle"), ("六角", "hexagon")]
N = 4000


def r4(x):
    return round_half_up(x, 4)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1      # 読み直して、全行の列の数が同じかを見る


def check_field():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def full_strokes(b):
    d = np.bincount(b.lines.ravel(), minlength=b.n); return max(1, int((d % 2).sum()) // 2)


def table_strokes(b, on):
    """つながった図の最少の画数"""
    return np.maximum(1, (table_degrees(b, on) % 2).sum(axis=1) // 2)


def formula(b, drop):
    """つながりの条件を入れない式：点ごとに、消える線が奇数本になる割合から、奇数の点になる割合を出し、足して2で割る"""
    M = b.size; p = lambda d: sum(comb(d, j) * comb(M - d, drop - j) for j in range(1, min(d, drop) + 1, 2)) / comb(M, drop)
    return sum((1 - p(int(d))) if d % 2 else p(int(d)) for d in np.bincount(b.lines.ravel(), minlength=b.n)) / 2


def ratio(mask):
    p = 100 * mask.mean(); h = 1.96 * np.sqrt(p * (100 - p) / len(mask)); return {"pct": r4(p), "low": r4(p - h), "high": r4(p + h)}


def summary(w, full, tried, have):
    return {"strokes_mean": r4(w.mean()), "strokes_plus_minus": r4(1.96 * w.std(ddof=1) / np.sqrt(len(w))), "strokes_p10": int(q_inv(w, .1)), "strokes_p90": int(q_inv(w, .9)),
            "fewer": ratio(w < full), "same": ratio(w == full), "more": ratio(w > full), "connected_pct": r4(100 * have / tried)}


def any_figures(b, drop, rng):
    """つながらない図も入れて N 枚引く。離れたかたまりごとに画数を出して足す（線のない点は数えない）"""
    pick = np.argsort(rng.random((N, b.size)), axis=1, kind="stable")[:, :b.size - drop]
    on = np.zeros((N, b.size), dtype=bool); np.put_along_axis(on, pick, True, axis=1); x, y = b.lines.T
    mark = np.tile(np.arange(b.n), (N, 1))
    while True:
        old = mark.copy()
        for i in range(b.size):
            low = np.minimum(mark[:, x[i]], mark[:, y[i]]); k = on[:, i]; mark[k, x[i]] = low[k]; mark[k, y[i]] = low[k]
        if (mark == old).all():
            break
    deg = table_degrees(b, on); odd = np.zeros((N, b.n), int); has = np.zeros((N, b.n), int); row = np.repeat(np.arange(N), b.n)
    np.add.at(odd, (row, mark.ravel()), (deg % 2).ravel()); np.add.at(has, (row, mark.ravel()), (deg > 0).ravel().astype(int))
    return np.where(has > 0, np.maximum(1, odd // 2), 0).sum(axis=1), (mark == 0).all(axis=1)


def one_line(b):
    """線を1本だけ消す消し方を全部試す"""
    on = ~np.eye(b.size, dtype=bool); f = full_strokes(b); mark = []
    near = [[] for _ in range(b.n)]
    for i, (x, y) in enumerate(b.lines):
        near[x].append((i, y)); near[y].append((i, x))
    for i in range(b.size):
        seen, todo = {0}, [0]
        while todo:
            for j, w in near[todo.pop()]:
                if j != i and w not in seen:
                    seen.add(w); todo.append(w)
        mark.append(len(seen) == b.n)
    w = table_strokes(b, on[mark]); return {"ways_connected": len(w), "ways_all": b.size, "fewer": int((w < f).sum()), "same": int((w == f).sum()), "more": int((w > f).sum())}


def main():
    out = {"field_check": check_field(), "main": {}}; per, cuts, pics, hist = [], [], {}, {}
    for name, kind in KINDS:
        b = grid_board(6, 6, kind); full = full_strokes(b); drop = int(.1 * b.size + .5)
        on, tried, have = draw_tables(b, b.size - drop, N, np.random.default_rng([3895, 10, b.size])); w = table_strokes(b, on); hist[name] = (w, full)
        rm = []
        for q in range(1, 6):
            o, tr, ha = draw_tables(b, b.size - drop, N, np.random.default_rng([389500 + q, 10, b.size])); rm.append(summary(table_strokes(b, o), full, tr, ha))
        span = lambda f: [min(map(f, rm)), max(map(f, rm))]
        any_w, joined = any_figures(b, drop, np.random.default_rng([3895, 12, b.size]))
        out["main"][name] = {"lines": b.size, "erased": drop, "strokes_before": full, "formula": r4(formula(b, drop)), **summary(w, full, tried, have), "drawn": tried,
                             "remake_strokes": span(lambda r: r["strokes_mean"]), "remake_fewer_pct": span(lambda r: r["fewer"]["pct"]),
                             "change_min": int((w - full).min()), "change_max": int((w - full).max()), "one_line_erased": one_line(b),
                             "with_separated_figures": {"connected_pct": r4(100 * joined.mean()), "strokes_mean": r4(any_w.mean()), "strokes_plus_minus": r4(1.96 * any_w.std(ddof=1) / np.sqrt(N)), "fewer": ratio(any_w < full)}}
        for v, c in zip(*np.unique(w, return_counts=True)):
            per.append({"net": name, "strokes_before": full, "strokes_after": int(v), "figures": int(c)})
        # 見本の図：消したあとの画数が、平均を四捨五入した画数と同じになる、はじめの図
        pics[name] = (b, on[int(np.argmax(w == int(w.mean() + .5)))], full, int(w.mean() + .5))
        for cut in (2, 5, 10, 20, 30):
            if name == "六角" and cut > 10:
                continue
            m = int(cut / 100 * b.size + .5); o, tr, ha = (on, tried, have) if cut == 10 else draw_tables(b, b.size - m, N, np.random.default_rng([3895, cut, b.size]))
            s = summary(table_strokes(b, o), full, tr, ha)
            cuts.append({"net": name, "cut_pct": cut, "erased": m, "strokes_before": full, "strokes_mean": s["strokes_mean"], "strokes_plus_minus": s["strokes_plus_minus"], "formula": r4(formula(b, m)),
                         "fewer_pct": s["fewer"]["pct"], "fewer_low": s["fewer"]["low"], "fewer_high": s["fewer"]["high"], "more_pct": s["more"]["pct"], "connected_pct": s["connected_pct"]})
        print(name, out["main"][name], flush=True)
    wide = []
    for name, kind in KINDS:
        b = grid_board(4, 9, kind); full = full_strokes(b); drop = int(.1 * b.size + .5); on, tr, ha = draw_tables(b, b.size - drop, N, np.random.default_rng([3895, 11, 4, b.size])); s = summary(table_strokes(b, on), full, tr, ha)
        wide.append({"net": name, "lines": b.size, "erased": drop, "strokes_before": full, "strokes_mean": s["strokes_mean"], "strokes_plus_minus": s["strokes_plus_minus"], "formula": r4(formula(b, drop)),
                     "fewer_pct": s["fewer"]["pct"], "fewer_low": s["fewer"]["low"], "fewer_high": s["fewer"]["high"], "connected_pct": s["connected_pct"]})
    out["cut_share"], out["rows4_cols9"] = cuts, wide
    write_csv(DATA / "strokes_after.csv", per); write_csv(RES / "cut_share.csv", cuts); write_csv(RES / "rows4_cols9.csv", wide)
    json.dump(out, open(RES / "a3895_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 図1：見本 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, (name, _) in zip(axes, KINDS):
        b, on, full, after = pics[name]; odd = table_degrees(b, on[None])[0] % 2
        for i, (x, y) in enumerate(b.lines):
            ax.plot(*zip(b.xy[x], b.xy[y]), color=INK if on[i] else ORANGE, lw=1.6 if on[i] else 2.2, ls="-" if on[i] else (0, (2, 2)), zorder=1)
        for v, (x, y) in enumerate(b.xy):
            ax.scatter(x, y, s=75 if odd[v] else 12, color=INK, zorder=2)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"{name}の網目：{b.size}本から{b.size - on.sum()}本を消す\n{full}画 → {after}画", fontsize=11.5)
    fig.suptitle("線を1割消した図の例（橙の点線＝消した線、大きい丸＝線が奇数本集まる点）", y=1.02); fig.tight_layout()
    save(fig, "a3895_erased_nets.png", SRC + "。消したあとの画数が、平均を四捨五入した画数と同じになる、はじめの図を選んだ")
    # ---- 図2：もとの画数と、消したあと ----
    M = [out["main"][n] for n, _ in KINDS]; x = np.arange(3); fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4)); ax = axes[0]
    ax.bar(x - .2, [m["strokes_before"] for m in M], .38, color=BLUE, label="消す前"); ax.bar(x + .2, [m["strokes_mean"] for m in M], .38, color=ORANGE, label="1割消したあと（4,000枚の平均）")
    for i, m in enumerate(M):
        ax.text(i - .2, m["strokes_before"] + .2, f"{m['strokes_before']}", ha="center", fontsize=10); ax.text(i + .2, max(m["strokes_mean"], m["formula"]) + .3, f"{round_half_up(m['strokes_mean'], 1):.1f}", ha="center", fontsize=10)
        ax.plot([i + .01, i + .39], [m["formula"]] * 2, color=INK, ls=":", lw=2, label="式の値" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in KINDS]); ax.set_ylim(0, 15.5); ax.set_ylabel("描くのに要る画数"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("平均は、ほぼ式どおり", fontsize=12)
    ax = axes[1]
    for name, m, ls in (("四角", "o", "-"), ("三角", "^", ":"), ("六角", "s", "--")):
        c = [r for r in cuts if r["net"] == name]; ax.plot([r["cut_pct"] for r in c], [r["fewer_pct"] for r in c], ls, marker=m, color=ORANGE, label=name)
    ax.set_ylim(0, 100); ax.set_xticks((2, 5, 10, 20, 30)); ax.set_xlabel("消す線の割合（%）"); ax.set_ylabel("画数が減る図（%）"); ax.legend(frameon=False, loc="upper right", handlelength=3); ax.set_title("画数がかえって減る図の割合", fontsize=12)
    fig.tight_layout(); save(fig, "a3895_before_after.png", SRC + "。六角は、20%以上消すとつながる図が少ないので数えていない")
    # ---- 図3：画数の分布 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, (name, _) in zip(axes, KINDS):
        w, full = hist[name]; v, c = np.unique(w, return_counts=True); p = 100 * c / N
        ax.bar(v[v >= full], p[v >= full], .8, color=LIGHT, label="減らない図")
        if (w < full).any():
            ax.bar(v[v < full], p[v < full], .8, color=BLUE, label=f"減る図 {round_half_up(100 * (w < full).mean(), 1):.1f}%")
        ax.axvline(full, color=INK, ls="--", lw=1.4, label=f"消す前 {full}画"); ax.set_xlim(0, 16); ax.set_ylim(0, 48); ax.set_xticks(range(0, 17, 2)); ax.set_xlabel("消したあとの画数"); ax.set_title(f"{name}の網目", fontsize=12); ax.legend(frameon=False, fontsize=8.5, loc="upper right" if name != "六角" else "upper left")
    axes[0].set_ylabel("4,000枚のうち（%）"); fig.tight_layout(); save(fig, "a3895_strokes_distribution.png", SRC)


if __name__ == "__main__":
    main()
