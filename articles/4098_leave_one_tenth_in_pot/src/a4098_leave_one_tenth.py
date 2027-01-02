"""4098 急須の1割を注がずに残すと、色の量では全体の何%を残し、2回くり返しで注いだ杯の濃さの開きは何%縮むのか？（注ぎ分けの濃さ）

残すと決めたら、どの杯も72mlをねらい、残り40mlの所で止める。
縮み＝1−（残したときの開き−1）÷（残さないときの開き−1）。開きは20,000回の平均どうしで出す。
"""
import csv, json
from common import *

NO = 4098
SRC = "出典：作成者が置いた架空のデータ（記事4098）。急須400ml、杯5つ、出終わりの濃さは出始めの2.33倍"
R, T = repeat_order, turn_order


def gaps(z, keep=0.0, order=None, **kw):
    return gap(*pour(z, R(2) if order is None else order, keep=keep, **kw))


def shrink(g0, g1):
    """1を引いた開きが何%縮んだか（マイナスは開いた）"""
    return float(100 * (1 - (g1 - 1) / (g0 - 1)))


def spread(z, keep=0.0, **kw):
    """別の物差し：（いちばん濃い杯−いちばん薄い杯）÷5杯の平均"""
    a, c = pour(z, R(2), keep=keep, **kw); d = c / a
    return float(((d.max(1) - d.min(1)) / d.mean(1)).mean())


def drops(z, keep, shape, err=.1, n=20000):
    """別の作り：0.02mlの滴に分け、1滴ずつ杯に足し、残す量に来たら止める"""
    amt, col = [0.0] * 5, [0.0] * 5; j = 0; one = (1 - keep) / 10; left = one * max(1 + err * z[0], 0)
    ds = dark((np.arange(n) + 0.5) / n, shape); stop = round((1 - keep) * n)
    for i in range(stop):
        while left <= 0 and j < 9:
            j += 1; left += one * max(1 + err * z[j], 0)
        amt[j % 5] += 1 / n; col[j % 5] += ds[i] / n; left -= 1 / n
    d = [c / a for a, c in zip(amt, col)]
    return max(d) / min(d), float(100 * ds[stop:].sum() / n)


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = draw(np.random.default_rng([NO, 1])); again = [draw(np.random.default_rng([NO * 100 + q, 1])) for q in range(1, 6)]
    left = lambda keep, s, **kw: float(100 * (1 - flow(1 - keep, s, **kw)))
    rows = []
    for s in SHAPES:
        g0, g1 = gaps(z, shape=s), gaps(z, .1, shape=s); p0, p1 = [float(gaps(NO_ERR, k, err=0., shape=s)[0]) for k in (0., .1)]
        rng = np.random.default_rng([NO, 2]); b0 = b1 = 0.0; n = 0
        for _ in range(10):
            w = draw(rng); b0 += float(gaps(w, shape=s).mean()) / 10; b1 += float(gaps(w, .1, shape=s).mean()) / 10
        rem = [(float(gaps(w, shape=s).mean()), float(gaps(w, .1, shape=s).mean())) for w in again]
        sh = [shrink(*r) for r in rem]; s0, s1 = spread(z, shape=s), spread(z, .1, shape=s)
        rows.append({"shape": SHAPE_NAMES[s], "color_left_pct": left(.1, s), "gap_all": float(g0.mean()), "gap_all_hw": float(half_width(g0)),
                     "gap_left": float(g1.mean()), "gap_left_hw": float(half_width(g1)), "shrink_pct": shrink(g0.mean(), g1.mean()),
                     "shrink_remake_low": min(sh), "shrink_remake_high": max(sh), "gap_all_remake_low": min(r[0] for r in rem), "gap_all_remake_high": max(r[0] for r in rem),
                     "gap_left_remake_low": min(r[1] for r in rem), "gap_left_remake_high": max(r[1] for r in rem), "shrink_200k": shrink(b0, b1), "gap_all_200k": b0, "gap_left_200k": b1,
                     "plain_gap_all": p0, "plain_gap_left": p1, "plain_shrink_pct": shrink(p0, p1), "spread_shrink_pct": 100 * (1 - s1 / s0),
                     "mean_dark_drop_pct": float(100 * (1 - (1 - left(.1, s) / 100) / .9)), "runs_wider_pct": float((g1 > g0).mean() * 100)})
    out["main"] = rows
    # 曲がりの強さ
    out["by_bend"] = [{"shape": SHAPE_NAMES[s], "bend": b, "color_left_pct": left(.1, s, bend=b), "gap_all": float(gaps(z, shape=s, bend=b).mean()), "gap_left": float(gaps(z, .1, shape=s, bend=b).mean()),
                       "shrink_pct": shrink(gaps(z, shape=s, bend=b).mean(), gaps(z, .1, shape=s, bend=b).mean()),
                       "plain_shrink_pct": shrink(*[gaps(NO_ERR, k, err=0., shape=s, bend=b)[0] for k in (0., .1)]),
                       "remake_low": min(shrink(gaps(w, shape=s, bend=b).mean(), gaps(w, .1, shape=s, bend=b).mean()) for w in again),
                       "remake_high": max(shrink(gaps(w, shape=s, bend=b).mean(), gaps(w, .1, shape=s, bend=b).mean()) for w in again),
                       "runs_wider_pct": float((gaps(z, .1, shape=s, bend=b) > gaps(z, shape=s, bend=b)).mean() * 100)}
                      for s in ("early", "late") for b in (1.1, 2.2, 3.0, 4.4, 6.0)]
    # 残す量を1%ずつ
    ks = [i / 100 for i in range(0, 81)]; curve = {s: [float(gaps(z, k, shape=s).mean()) for k in ks] for s in SHAPES}
    out["by_keep"] = [{"shape": SHAPE_NAMES[s], "keep_pct": q, "color_left_pct": left(q / 100, s), "gap": curve[s][q], "shrink_pct": shrink(curve[s][0], curve[s][q])}
                      for s in SHAPES for q in (0, 5, 10, 20, 30, 40, 50, 60, 70, 80)]
    # 分ける回数・順と比べる
    cmp_ = []
    for n, o in (("くり返し3回", R(3)), ("くり返し4回", R(4)), ("折り返し2回", T(2))):
        for s in SHAPES:
            t = float(gaps(z, order=o, shape=s).mean()); hit = next((q for q in range(81) if curve[s][q] <= t), None); hits = []
            if hit is not None:
                for w in again:
                    u = float(gaps(w, order=o, shape=s).mean()); hits.append(next((q for q in range(max(hit - 6, 0), 81) if float(gaps(w, q / 100, shape=s).mean()) <= u), None))
            p = gaps(NO_ERR, order=o, err=0., shape=s)[0]; ph = next((q for q in range(81) if gaps(NO_ERR, q / 100, err=0., shape=s)[0] <= p + 1e-9), None)
            cmp_.append({"way": n, "shape": SHAPE_NAMES[s], "gap": t, "shrink_pct": shrink(curve[s][0], t), "keep_pct_to_match": hit, "plain_keep_pct_to_match": ph, "keep_pct_remakes": hits})
    out["compare_with_ways"] = cmp_
    out["robust"] = [{"variant": n, "gap_all": float(gaps(z, **k).mean()), "gap_left": float(gaps(z, .1, **k).mean()), "shrink_pct": shrink(gaps(z, **k).mean(), gaps(z, .1, **k).mean()), "color_left_pct": left(.1, "line", **{a: b for a, b in k.items() if a in ("low", "high")})}
                     for n, k in [("主な場", {}), ("ぶれなし（式）", dict(err=0.)), ("ぶれ2割", dict(err=.2)), ("出始め0.8・出終わり1.2", dict(low=.8, high=1.2)), ("出始め0.4・出終わり1.6", dict(low=.4, high=1.6)),
                                  ("終わりを見込みの量で止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch")), ("くり返し1回", dict(order=R(1))), ("くり返し4回", dict(order=R(4)))]]
    dif = []
    for i in range(4):
        for s in SHAPES:
            for k in (0., .1):
                g, c = drops(z[i], k, s); dif.append((abs(g - float(gaps(z[i:i + 1], k, shape=s)[0])), abs(c - (left(k, s) if k else 0.))))
    out["drop_by_drop_check"] = {"cases": len(dif), "max_gap_difference": max(d[0] for d in dif), "max_color_left_difference_points": max(d[1] for d in dif)}
    (RES / "a4098_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for f, k in (("main.csv", "main"), ("by_bend.csv", "by_bend")):
        h = list(out[k][0]); write_csv(RES / f, h, [[r[c] for c in h] for r in out[k]])
    write_csv(DATA / "gap_by_keep.csv", ["keep_pct"] + ["%s_%s" % (a, s) for a in ("gap", "color_left_pct") for s in SHAPES],
              [[q] + [curve[s][q] for s in SHAPES] + [left(q / 100, s) for s in SHAPES] for q in range(81)])

    # 図1：残した1割と、開き
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6)); k = np.arange(3); names = [r["shape"] for r in rows]
    v = [r["color_left_pct"] for r in rows]; ax[0].bar(k, v, .5, color=BROWN); ax[0].axhline(10, color=INK, ls=":", lw=1); ax[0].text(2, 9.75, "量なら10%", ha="center", va="top", fontsize=10, color="white")
    for i, u in enumerate(v): ax[0].text(i, u + .3, "%.1f%%" % round_half_up(u, 1), ha="center")
    ax[0].set_xticks(k); ax[0].set_xticklabels(names); ax[0].set_ylabel("急須に残る色（全体に対する%）"); ax[0].set_ylim(0, 18); ax[0].set_title("残る色の割合（式どおり）")
    for off, key, col, lab in ((-.2, "gap_all", LIGHT, "残さない"), (.2, "gap_left", BLUE, "1割残す")):
        v = [r[key] for r in rows]; ax[1].plot(k + off, v, "o", ms=11, color=col, label=lab)
        for i, u in enumerate(v): ax[1].text(i + off, u + .009, "%.4f" % round_half_up(u, 4), ha="center", fontsize=9.5)
    for i, r in enumerate(rows): ax[1].text(i, 1.268, "%.1f%%縮む" % round_half_up(r["shrink_pct"], 1), ha="center", fontsize=11)
    ax[1].set_xticks(k); ax[1].set_xticklabels(names); ax[1].set_xlim(-.5, 2.5); ax[1].set_ylim(1.25, 1.48); ax[1].set_ylabel("濃さの開き（倍、縦軸は1.25倍から）"); ax[1].legend(frameon=False, loc="upper right"); ax[1].set_title("5杯の濃さの開き（ぶれ1割）")
    fig.tight_layout(); save(fig, "a4098_left_and_gap.png", SRC)
    # 図2：曲がりの強さと縮み
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); e = [r for r in out["by_bend"] if r["shape"] == SHAPE_NAMES["early"]][::-1]; l = [r for r in out["by_bend"] if r["shape"] == SHAPE_NAMES["late"]]
    xs = [-r["bend"] for r in e] + [0] + [r["bend"] for r in l]; ys = [r["shrink_pct"] for r in e] + [rows[0]["shrink_pct"]] + [r["shrink_pct"] for r in l]
    ax.plot(xs, ys, color=GRAY, lw=1.5); ax.axhline(0, color=INK, ls=":", lw=1)
    for a, b in zip(xs, ys):
        main_ = a in (-2.2, 0, 2.2); ax.plot(a, b, "o", ms=10 if main_ else 6, color=BLUE if main_ else GRAY); ax.annotate(("%.1f" % round_half_up(b, 1)).replace("-", "−"), (a, b), (0, 10 if b > 0 else -17), textcoords="offset points", ha="center", fontsize=9.5)
    ax.set_xticks(xs); ax.set_xticklabels(["%g" % abs(a) if a else "まっすぐ" for a in xs], fontsize=9.5); ax.set_xlabel("← 始めが急な形の曲がりの強さ　　　　　　終わりほど急な形の曲がりの強さ →")
    ax.set_ylabel("開きの縮み（%。0より下は開く）"); ax.set_ylim(-8, 50); ax.set_title("始めの曲がりが強いと、1割残した方が開く（大きい点は主な3つの形）"); fig.tight_layout(); save(fig, "a4098_bend.png", SRC)
    # 図3：残す量と、分ける回数・順
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.4), sharey=True)
    for i, s in enumerate(SHAPES):
        ax[i].plot(range(81), curve[s], color=BLUE, lw=2.2, label="残す量を変える（くり返し2回）"); ax[i].plot(10, curve[s][10], "o", color=BLUE, ms=8)
        for n, col, ls in (("くり返し3回", BLUE, "--"), ("折り返し2回", ORANGE, "--")):
            ax[i].axhline(next(r["gap"] for r in cmp_ if r["way"] == n and r["shape"] == SHAPE_NAMES[s]), color=col, ls=ls, lw=1.6, label=n + "・残さない")
        ax[i].set_title(SHAPE_NAMES[s], fontsize=12); ax[i].set_xlabel("急須に残すお茶（%）"); ax[i].set_ylim(1, 1.48)
    ax[0].set_ylabel("濃さの開き（倍）"); h, lab = ax[0].get_legend_handles_labels(); fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.05), fontsize=10)
    fig.suptitle("1割残すより、残さず3回に分ける方が開きは小さい（丸：1割残す）", fontsize=13); fig.tight_layout(); save(fig, "a4098_keep_curve.png", SRC, y=-.06)


if __name__ == "__main__":
    main()
