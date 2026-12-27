"""3906 枠の真ん中の線をまたぐ板は、4×4・6×6・6×8の敷き方で平均何枚ずつで、1枚もまたがず上下に分けられる敷き方は何%ずつあるのか？（板の敷き詰め方）

線の上と下を別々に数え、線から下へ出る縦の板の形ごとに掛け合わせて、またぐ枚数の分かれ方を正確に出す。
4×4・6×6・6×8は全部の敷き方を並べて照らし、順に置いて埋まった枠・でたらめに置いて埋まった枠とも比べる。
"""
import csv, json
from common import *

R4 = lambda x: round_half_up(x, 4)


def gen(*a):
    return np.random.default_rng(list(a))


def wmean(x, W=None):
    return float(np.average(np.asarray(x, float), weights=W))


def band(x):
    m, a, b = mean_band(x)
    return {"mean": R4(m), "low95": R4(a), "high95": R4(b), "n": len(x)}


def filled(K):
    return K[left_over(K) == 0]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        w.writerows([r.values() for r in rows])


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

NO, SRC = 3906, "出典：作成者が置いた架空のデータ（記事3906）。"
FRAMES = ((4, 4), (6, 6), (6, 8), (8, 8), (10, 10), (12, 12), (8, 6), (4, 6), (6, 4), (8, 10), (10, 8), (4, 12), (6, 12))


def summary(h, w, row=None):
    c = over_middle(h, w, row); t = sum(c); assert t == count(h, w)
    row = h // 2 if row is None else row
    assert not any(c[1::2]) and c[0] == count(row, w) * count(h - row, w)
    m = sum(k * v for k, v in enumerate(c)) / t
    return {"frame": f"{h}x{w}", "rows_above": row, "ways": t, "mean_boards": R4(m), "per_width_pct": R4(m / w * 100), "ways_not_crossed": c[0], "not_crossed_pct": R4(c[0] / t * 100),
            "above_ways": count(row, w), "below_ways": count(h - row, w)}, [R4(v / t * 100) for v in c]


def cross(K):
    return (K[:, K.shape[1] // 2 - 1] == TOP).sum(1)


def main():
    out = {"field_check": checked(), "frames": {}, "share_by_boards_pct": {}, "line_place": {}, "by_rule": {}}
    for h, w in FRAMES:
        s, d = summary(h, w); out["frames"][s["frame"]] = s; out["share_by_boards_pct"][s["frame"]] = d
    write_csv(RES / "frames.csv", list(out["frames"].values()))
    lines = [summary(h, w, r)[0] for h, w in ((4, 4), (6, 6), (6, 8), (8, 8), (10, 10)) for r in range(1, h)]
    for s in lines:
        out["line_place"].setdefault(s["frame"], {})[str(s["rows_above"])] = [s["mean_boards"], s["not_crossed_pct"]]
    write_csv(DATA / "line_place.csv", lines); rules = []; ex = None
    for h, w in ((4, 4), (6, 6), (6, 8)):
        A = all_ways(h, w); x = cross(A); nm = f"{h}x{w}"; W = order_weight(A); y = cross(filled(at_random(h, w, 200000, gen(NO, h, w, 2))))
        assert [R4(v) for v in np.bincount(x, minlength=w + 1) / len(A) * 100] == out["share_by_boards_pct"][nm]
        r = {"all": [R4(x.mean()), R4((x == 0).mean() * 100)]}
        for k, p in (("order_half", .5), ("order_flat30", .3), ("order_flat70", .7)):
            q = order_weight(A, p); r[k] = [R4(wmean(x, q)), R4(wmean(x == 0, q) * 100)]
        r["random_filled"] = {"boards": band(y), "not_crossed_pct": band((y == 0) * 100)}
        out["by_rule"][nm] = r; rules += [{"frame": nm, "rule": k, "mean_boards": v[0], "not_crossed_pct": v[1]} for k, v in r.items() if k != "random_filled"] + [{"frame": nm, "rule": "random_filled", "mean_boards": r["random_filled"]["boards"]["mean"], "not_crossed_pct": r["random_filled"]["not_crossed_pct"]["mean"]}]
        if nm == "6x6":
            ex = [(k, 1000 + int(np.nonzero(x[1000:] == k)[0][0])) for k in (0, 2, 4, 6)]; ex = [(k, i, A[i]) for k, i in ex]
    write_csv(RES / "by_rule.csv", rules)
    v = []
    for s in [NO] + [NO * 100 + i for i in range(1, 6)]:
        y = cross(filled(in_order(6, 6, 20000, gen(s, 6, 6, 1)))); v.append({"boards": band(y), "not_crossed_pct": band((y == 0) * 100)})
    out["order_really_placed_6x6"] = {"runs": 20000, "main": v[0], "remake": v[1:], "remake_boards": [min(q["boards"]["mean"] for q in v[1:]), max(q["boards"]["mean"] for q in v[1:])],
                                      "remake_not_crossed_pct": [min(q["not_crossed_pct"]["mean"] for q in v[1:]), max(q["not_crossed_pct"]["mean"] for q in v[1:])]}
    out["example_way_numbers"] = {str(k): i + 1 for k, i, _ in ex}
    dump(out, "a3906_main.json")

    # 図1：絵
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.2)); P = out["share_by_boards_pct"]["6x6"]
    for q, (k, i, K) in zip(ax, ex):
        draw_ways(q, K, {(2, c) for c in range(6) if K[2, c] == TOP}); q.plot([-.3, 6.3], [3, 3], color=INK, lw=2, ls=":", zorder=4, clip_on=False); q.set_title(f"{k}枚またぐ（全体の{P[k]:.1f}%）\n{i + 1:,}通り目", fontsize=11)
    fig.suptitle("6×6の真ん中の線（点線）をまたぐ板", y=1.12)
    save(fig, "a3906_examples.png", SRC + "紫の縁＝線をまたぐ板。全部の敷き方を並べた順の1,001通り目から後で、初めて出てくるもの", y=.04)
    # 図2：枠の大きさ
    nm = ["4x4", "6x6", "6x8", "8x8", "10x10", "12x12"]; F = out["frames"]; fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for q, key, yl, top in ((ax[0], "mean_boards", "またぐ板（平均、枚）", 3.7), (ax[1], "not_crossed_pct", "1枚もまたがない敷き方（%）", 80)):
        z = [F[n][key] for n in nm]; q.bar(range(6), z, .6, color=BLUE)
        for i, t in enumerate(z):
            q.text(i, t + top * .01, f"{t:.2f}", ha="center", va="bottom", fontsize=10)
        q.set_xticks(range(6)); q.set_xticklabels([f"{n.replace('x', '×')}\n上に{F[n]['rows_above']}行" for n in nm]); q.set_ylabel(yl); q.set_ylim(0, top)
    fig.suptitle("真ん中の線をまたぐ板は、枠を大きくしても順には動かない（全部の敷き方）")
    save(fig, "a3906_by_frame.png", SRC + "枠は 行×列。線は横向きで、上と下の行の数が同じ所")
    # 図3：線の場所
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.1), sharey=True)
    for q, n in zip(ax, ("6x6", "6x8", "8x8")):
        L = out["line_place"][n]; z = [L[k][0] for k in L]; b = q.bar(range(len(z)), z, .65, color=BLUE)
        for i, t in enumerate(z):
            q.text(i, t + .04, f"{t:.2f}", ha="center", va="bottom", fontsize=9)
        mid = len(z) // 2; b[mid].set_edgecolor(PURPLE); b[mid].set_linewidth(2.5)
        q.set_xticks(range(len(z))); q.set_xticklabels(list(L)); q.set_xlabel("線の上にある行の数"); q.set_title(n.replace("x", "×")); q.set_ylim(0, 3.7)
    ax[0].set_ylabel("線をまたぐ板（平均、枚）"); fig.suptitle("線の上の行の数が奇数だと多く、偶数だと少ない（全部の敷き方）", y=1.03)
    save(fig, "a3906_line_place.png", SRC + "紫の縁＝真ん中の線")
    # 図4：置き方
    fig, ax = plt.subplots(figsize=(10.5, 4.3)); ks = [("all", "全部の敷き方", BLUE, None), ("random_filled", "でたらめに置いて埋まった", GREEN, None), ("order_half", "順に置いて埋まった（半々）", ORANGE, None), ("order_flat30", "順：横を3割", GRAY, None), ("order_flat70", "順：横を7割", GRAY, "//")]
    for j, (k, t, c, hh) in enumerate(ks):
        z = [(out["by_rule"][n][k]["boards"]["mean"] if k == "random_filled" else out["by_rule"][n][k][0]) for n in ("4x4", "6x6", "6x8")]
        ax.bar(np.arange(3) + (j - 2) * .17, z, .16, color=c, label=t, hatch=hh, edgecolor="white" if hh else c)
        for i, v0 in enumerate(z):
            ax.text(i + (j - 2) * .17, v0 + .04, f"{v0:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["4×4", "6×6", "6×8"]); ax.set_ylabel("真ん中の線をまたぐ板（平均、枚）"); ax.set_ylim(0, 4.6); ax.legend(fontsize=9, frameon=False, loc="upper left"); ax.set_title("置き方で変わる、真ん中の線をまたぐ板の数")
    save(fig, "a3906_by_rule.png", SRC + "順に置いた枠は、できる確率の重みで正確に出した値")


if __name__ == "__main__":
    main()
