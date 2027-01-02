"""4137 同じ型をずらして重ねると、いちばんよい・わるいずらし方で何拍ずつ埋まるか"""
import csv, itertools, json, time
from common import *

NO = 4137
SRC = "出典：作成者が置いた架空の型（記事4137）。"
R4 = lambda x: round_half_up(x, 4)


def pct(x):
    """割合（%）"""
    return R4(float(np.mean(x)) * 100)


def pm(x, scale=1.0):
    """平均の幅（±1.96×標準誤差）"""
    return R4(half_width(x) * scale)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def row(ax, y, x, color, both=0):
    """1つの型を1段に描く。both に入る拍は同時の色にする"""
    for i in range(BEATS):
        if x >> i & 1:
            ax.plot(i + 1, y, "o", ms=13, color=BROWN if both >> i & 1 else color)
        else:
            ax.plot(i + 1, y, "o", ms=3, color=GRAY)


def fill_table(tab, shifts):
    """1周の拍の数がちがう確かめ用：打つ拍の表を自分とずらして重ねた、埋まる拍"""
    return np.stack([(tab | np.roll(tab, s, 1)).sum(1) for s in shifts], 1)


def main():
    t0 = time.time()
    out = {"field_check": check_field()}

    # ---- 打の数ごと（数え上げ） ----
    rows = []
    for k in (4, 5, 6, 8, 10):
        f = shifted_fill(types(k)); hi, lo = f.max(1), f.min(1)
        rows.append({"hits": k, "types": len(f), "best": R4(hi.mean()), "worst": R4(lo.mean()), "gap": R4((hi - lo).mean()),
                     "mean_all_shifts": R4(f.mean()), "formula_mean": R4(2 * k - k * (k - 1) / 15),
                     "best_percent_of_lap": R4(hi.mean() / 16 * 100), "worst_percent_of_lap": R4(lo.mean() / 16 * 100),
                     "gap_min": int((hi - lo).min()), "gap_max": int((hi - lo).max())})
    out["by_hits"] = rows
    wcsv(RES / "by_hits.csv", rows)

    x = types(8); f = shifted_fill(x); hi, lo = f.max(1), f.min(1)
    spread = [{"filled_beats": v, "best_types": int((hi == v).sum()), "best_percent": pct(hi == v),
               "worst_types": int((lo == v).sum()), "worst_percent": pct(lo == v)} for v in range(8, 17)]
    out["spread_8"] = spread
    out["gap_8_percent"] = {int(v): pct(hi - lo == v) for v in np.unique(hi - lo)}
    wcsv(DATA / "spread_8.csv", spread)

    # ---- どのずらし方がよいか（同点は全部数える） ----
    top, low = f == hi[:, None], f == lo[:, None]
    by = [{"shift": s, "best_percent": pct(top[:, s - 1]), "worst_percent": pct(low[:, s - 1]), "mean_filled": R4(f[:, s - 1].mean())} for s in range(1, 16)]
    wcsv(DATA / "by_shift.csv", by)
    out["by_shift_8"] = by
    out["ways_to_best_mean"] = R4(top.sum(1).mean())
    out["one_way_only_percent"] = pct(top.sum(1) == 1)

    # ---- ずらしてよい拍を限る ----
    lim = []
    for k in (6, 8):
        g = shifted_fill(types(k))
        for n in (1, 2, 4, 8, 15):
            lim.append({"hits": k, "shift_up_to": n, "best": R4(g[:, :n].max(1).mean()), "worst": R4(g[:, :n].min(1).mean()),
                        "gap": R4((g[:, :n].max(1) - g[:, :n].min(1)).mean())})
    out["limited_shift"] = lim
    wcsv(RES / "limited_shift.csv", lim)
    y = x[~repeats(x)]; g = shifted_fill(y)
    out["without_repeating_types"] = {"types": len(y), "best": R4(g.max(1).mean()), "worst": R4(g.min(1).mean())}

    # ---- べつの8拍の型とずらす（引いて数える） ----
    def other(seed):
        rng = np.random.default_rng(seed); a, b = draw(rng, 8, 20000), draw(rng, 8, 20000)
        return shifted_fill(a, b, range(16))
    o = other([NO, 1]); re = [other([NO * 100 + i, 1]) for i in range(1, 6)]
    out["other_type"] = {"pairs": len(o), "best": R4(o.max(1).mean()), "best_pm": pm(o.max(1)), "worst": R4(o.min(1).mean()), "worst_pm": pm(o.min(1)),
                         "remake_best": [R4(v.max(1).mean()) for v in re], "remake_worst": [R4(v.min(1).mean()) for v in re],
                         "without_shift_0": {"best": R4(o[:, 1:].max(1).mean()), "worst": R4(o[:, 1:].min(1).mean()), "worst_pm": pm(o[:, 1:].min(1))},
                         "remake_worst_without_shift_0": [R4(v[:, 1:].min(1).mean()) for v in re]}

    # ---- 拍の細かさ（半分を打つ） ----
    fine = []
    for beats in (8, 12, 16, 24, 32):
        if beats == 16:
            g, n = f, len(f)
        else:
            rng = np.random.default_rng([NO, 2]); n = 20000
            g = fill_table((rng.random((n, beats)).argsort(1) < beats // 2).astype(np.int8), range(1, beats))
        fine.append({"beats": beats, "types_used": n, "how": "all" if beats == 16 else "drawn", "best_percent": R4(g.max(1).mean() / beats * 100), "worst_percent": R4(g.min(1).mean() / beats * 100)})
    out["beats_in_lap"] = fine
    wcsv(RES / "beats_in_lap.csv", fine)

    # ---- 別の作り：打つ拍を集合で持つ ----
    a = b = n = 0
    for c in itertools.combinations(range(16), 8):
        s = set(c); v = [len(s | {(i + d) % 16 for i in c}) for d in range(1, 16)]; a += max(v); b += min(v); n += 1
    out["by_sets"] = {"types": n, "best_sum": a, "worst_sum": b, "same": a == int(hi.sum()) and b == int(lo.sum())}

    # ---- 図1：1つの型の、よい・わるいずらし方 ----
    near = np.flatnonzero((hi == 14) & (lo == 11)); e = int(x[near[0]]); g = f[near[0]]
    sb, sw = int(g.argmax()) + 1, int(g.argmin()) + 1
    out["example"] = {"type": show(e), "best_shift": sb, "best": int(g.max()), "worst_shift": sw, "worst": int(g.min())}
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for ax, s, name in ((axes[0], sb, "いちばんよい"), (axes[1], sw, "いちばんわるい")):
        t = int(turn(e, s)); u = e | t
        row(ax, 2, e, BLUE); row(ax, 1, t, ORANGE)
        for i in range(BEATS):
            if u >> i & 1:
                ax.plot(i + 1, 0, "o", ms=13, color=BROWN if e & t & 1 << i else BLUE if e >> i & 1 else ORANGE)
            else:
                ax.plot(i + 1, 0, "o", ms=3, color=GRAY)
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["1組目", f"2組目（{s}拍ずらす）", "重ねる"]); ax.set_ylim(-.6, 2.6)
        ax.set_title(f"{name}ずらし方：埋まるのは{int(COUNT[u])}拍", fontsize=12, loc="left"); ax.tick_params(length=0)
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    axes[1].set_xticks(range(1, 17)); axes[1].set_xlabel("拍（茶色は2組が同時に打つ拍、小さい点は打たない拍）")
    fig.tight_layout()
    save(fig, f"a{NO}_one_type.png", SRC + "最良14拍・最悪11拍になる型のうち、番号がいちばん小さいもの。同点ならずらす拍が少ない方")

    # ---- 図2：打の数ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); p = np.arange(5)
    for d, key, c, lab in ((-.19, "best", LIGHT, "いちばんよいずらし方"), (.19, "worst", BLUE, "いちばんわるいずらし方")):
        v = [r[key] for r in rows]; ax.bar(p + d, v, .36, color=c, label=lab)
        for q, z in zip(p, v):
            ax.text(q + d, z + .2, f"{round_half_up(z, 1):.1f}", ha="center", fontsize=9)
    for q, r in zip(p, rows):
        ax.plot([q - .4, q + .4], [r["formula_mean"]] * 2, ":", color=INK, lw=1.6, label="15通りの平均（式）" if q == 0 else None)
    ax.set_xticks(p); ax.set_xticklabels([f"{r['hits']}拍" for r in rows]); ax.set_xlabel("1組が1周に打つ拍の数"); ax.set_ylabel("埋まる拍（16拍のうち）")
    ax.set_ylim(0, 19); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("同じ型を重ねても、ずらし方で2〜3拍ほど開く")
    save(fig, f"a{NO}_by_hits.png", SRC + "1〜15拍のずらし方を全部比べ、型で平均した")

    # ---- 図3：ずらす拍ごとに、最良になる割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = [r["best_percent"] for r in by]
    ax.bar(range(1, 16), v, .65, color=LIGHT)
    for s, z in zip(range(1, 16), v):
        ax.text(s, z + .6, f"{round_half_up(z, 1):.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(1, 16)); ax.set_xlabel("2組目をずらす拍の数"); ax.set_ylabel("そのずらし方が最良になる型（%）"); ax.set_ylim(0, 36)
    ax.set_title("どの型にも効く「よいずらし方」はない（8拍の型）")
    save(fig, f"a{NO}_by_shift.png", SRC + "同点の最良は全部数えたので、合計は100%を超える")
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
