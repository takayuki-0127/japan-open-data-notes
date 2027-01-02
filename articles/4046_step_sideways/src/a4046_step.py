"""4046 横へ1km・3km・5km動いた所から見ると、前に見えていた頂のうち、まだ見えるのは何%ずつなのか？（山並みの見え方）

同じ原で、立つ所だけを横へ動かし、頂を「まだ見える」「見えなくなる」「新しく見える」に分ける。
となりの頂（反時計まわりに次の頂）が替わった頂は、間の頂の出入りによる分と、順の入れかわりの分に分ける。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, look, stand, move_to, field_check, rounded, FIELD_EXPECTED, RES, DATA, save, BLUE, GRAY, INK, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空の場（記事4046、乱数の種 4041）"
FARS = (1, 3, 5)
BANDS = ((5, 15), (15, 25), (25, 35), (35, 50))


def ci(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def next_of(idx, x, o):
    """idx の頂を o から見える向きの順に並べ、反時計まわりに次の頂を返す"""
    p = idx[np.argsort(np.arctan2(x[idx, 1] - o[1], x[idx, 0] - o[0]))]
    return dict(zip(p.tolist(), np.roll(p, -1).tolist()))


def walk(K, fars=FARS, **k):
    """1つの原・1つの距離につき1行。動けない原は行を作らない"""
    sh = k.get("shape", "round"); C = {f: [] for f in fars}; none = {f: 0 for f in fars}; keep = {f: [] for f in fars}
    for r in range(K):
        x, h, w, _ = make_field(r, **k); s, a, D, b = look((0, 0), stand(x, h, w, shape=sh), x, h, w, sh); vs = np.flatnonzero(s); n1 = next_of(vs, x, (0., 0.))
        for f in fars:
            o = move_to(x, h, w, f * 1e3, sh)
            if o is None:
                none[f] += 1; continue
            t = look(o, stand(x, h, w, o, shape=sh), x, h, w, sh)[0]; vt = np.flatnonzero(t); both = np.flatnonzero(s & t); n2 = next_of(vt, x, o)
            c1, c2 = next_of(both, x, (0., 0.)), next_of(both, x, o)
            C[f].append((r, int(o[0]), int(o[1]), len(vs), len(vt), len(both), sum(n1[i] != n2[i] for i in both.tolist()), sum(c1[i] != c2[i] for i in both.tolist())))
            keep[f].append((D, s, t))
    return {f: np.array(v) for f, v in C.items()}, none, keep


def summary(c, none):
    q = {"moved_fields": int(len(c)), "cannot_move": int(none), "not_east": int((c[:, 1] <= 0).sum()),
         "still_pct": ci(100 * c[:, 5] / c[:, 3]), "still_pct_pooled": float(100 * c[:, 5].sum() / c[:, 3].sum()),
         "still_q10_q90": [float(np.quantile(100 * c[:, 5] / c[:, 3], p, method="inverted_cdf")) for p in (.1, .9)],
         "seen_before": float(c[:, 3].mean()), "seen_after": ci(c[:, 4]), "count_change": ci(c[:, 4] - c[:, 3]), "still": float(c[:, 5].mean()),
         "lost": ci(c[:, 3] - c[:, 5]), "new": ci(c[:, 4] - c[:, 5]), "neighbour_changed_pct": ci(100 * c[:, 6] / c[:, 5]),
         "neighbour_changed_pct_pooled": float(100 * c[:, 6].sum() / c[:, 5].sum()), "order_changed_pct": ci(100 * c[:, 7] / c[:, 5])}
    return q


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    C, none, keep = walk(1000, fars=(1, 3, 5, 10)); out["main"] = {str(f): summary(C[f], none[f]) for f in C}
    n_same = {str(f): int((C[f][:, 5] == C[f][:, 3]).sum()) for f in C}; out["fields_all_still_seen"] = n_same
    band = []
    for lo, hi in BANDS:
        row = {"band_km": f"{lo}〜{hi}"}
        for f in FARS:
            a = b = c = 0
            for D, s, t in keep[f]:
                m = (D >= lo * 1e3) & (D < hi * 1e3); a += (m & s).sum(); b += (m & s & t).sum(); c += (m & ~s & t).sum()
            row[f"still_pct_{f}km"] = float(100 * b / a); row[f"new_{f}km"] = float(c / len(keep[f]))
        row["seen_before"] = float(a / len(keep[5])); band.append(row)
    out["by_distance"] = band; print("main", round(time.time() - t0, 1), flush=True)
    redo = []
    for q in range(1, 6):
        c, no, _ = walk(500, seed=404600 + q); s = {f: summary(c[f], no[f]) for f in FARS}
        redo.append({"seed": 404600 + q, **{f"still_pct_{f}km": s[f]["still_pct"]["mean"] for f in FARS}, **{f"new_{f}km": s[f]["new"]["mean"] for f in FARS},
                     **{f"neighbour_changed_pct_{f}km": s[f]["neighbour_changed_pct"]["mean"] for f in FARS}, "cannot_move": sum(no.values())})
    out["redo"] = redo; print("redo", round(time.time() - t0, 1), flush=True)
    var = []
    todo = [(f"広がり{w}倍・真ん中の値{m}m", dict(wide=w, mid=float(m))) for m in (400, 700, 1000) for w in (2.0, 2.5, 3.5)]
    todo += [("高さのばらつき0.25", dict(sd=.25)), ("高さのばらつき0.6", dict(sd=.6)), ("頂がとがり裾が長い山", dict(shape="point")), ("山30", dict(n=30)), ("山120", dict(n=120))]
    for name, k in todo:
        c, no = ({f: C[f][C[f][:, 0] < 400] for f in FARS}, {f: 0 for f in FARS}) if k == dict(wide=2.5, mid=700.) else walk(400, **k)[:2]
        s = {f: summary(c[f], no[f]) for f in FARS}
        var.append({"variant": name, "runs": 400, **{f"still_pct_{f}km": s[f]["still_pct"]["mean"] for f in FARS}, "ci_5km": s[5]["still_pct"]["ci"], "seen_before": s[5]["seen_before"], "new_5km": s[5]["new"]["mean"],
                    "neighbour_changed_pct_5km": s[5]["neighbour_changed_pct"]["mean"], "cannot_move": sum(no.values())}); print(name, round(time.time() - t0, 1), flush=True)
    out["variants"] = var
    wcsv(RES / "variants.csv", var); wcsv(RES / "redo.csv", redo); wcsv(RES / "by_distance.csv", band)
    wcsv(DATA / "moves_by_field.csv", [dict(move_km=f, **dict(zip(("field", "to_x_m", "to_y_m", "seen_before", "seen_after", "still_seen", "neighbour_changed", "order_changed"), map(int, v)))) for f in C for v in C[f]])

    # 図1：平均に近い原を上から見る
    c = C[5]; e = c[c[:, 1] > 0]; g = np.abs(100 * e[:, 5] / e[:, 3] - out["main"]["5"]["still_pct"]["mean"]) / 2 + np.abs(e[:, 3] - 28.8) + np.abs(e[:, 4] - 28.8) + np.abs(e[:, 4] - e[:, 5] - 5)
    row = e[int(np.argmin(g))]; r = int(row[0]); D, s, t = next(v for v, u in zip(keep[5], c) if u[0] == r); x, h, w, _ = make_field(r); b = look((0, 0), stand(x, h, w), x, h, w)[3]; X = x / 1e3
    out["figure1"] = {"field": r, "seen_before": int(row[3]), "seen_after": int(row[4]), "still": int(row[5])}
    fig, ax = plt.subplots(figsize=(7.6, 7.0))
    for m, kw, lab in ((s & t, dict(color=BLUE), "まだ見える"), (s & ~t, dict(color=GRAY), "見えなくなる"), (~s & t, dict(facecolor="white", edgecolor=BLUE, linewidth=1.8), "新しく見える"), (~s & ~t & ~b, dict(color=GRAY, s=12, marker="x"), "どちらでも見えない"), (b, dict(color=BROWN, s=12, marker="x"), "埋もれた山")):
        kw = {"s": 75, "marker": "^", **kw}; ax.scatter(X[m, 0], X[m, 1], label=f"{lab}（{int(m.sum())}）", zorder=3, **kw)
    ax.annotate("", (5, 0), (0, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6)); ax.plot(0, 0, "o", color=INK, ms=5); ax.text(0, -3.6, "ここから東へ5km", ha="center", fontsize=9)
    th = np.linspace(0, 2 * np.pi, 200)
    for q in (5, 50):
        ax.plot(q * np.cos(th), q * np.sin(th), color=LIGHT, lw=1, zorder=1)
    ax.set_aspect("equal"); ax.set_xlabel("東西（km）"); ax.set_ylabel("南北（km）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("5km動く前と後で、見える頂の中身", fontsize=12)
    save(fig, "a4046_map.png", SRC + f"。残る割合と頂の数が平均に近い原（番号{r}）", y=.02)

    # 図2：動いた距離と残る割合
    fig, ax = plt.subplots(figsize=(8, 4.4)); xs = [0] + list(C); y = [100] + [out["main"][str(f)]["still_pct"]["mean"] for f in C]
    q1 = [100] + [out["main"][str(f)]["still_q10_q90"][0] for f in C]; q9 = [100] + [out["main"][str(f)]["still_q10_q90"][1] for f in C]
    ax.fill_between(xs, q1, q9, color=LIGHT, alpha=.55, lw=0, label="原ごとの10%点〜90%点"); ax.plot(xs, y, "o-", color=BLUE, label="まだ見える割合（原ごとの平均）")
    for a, v in zip(xs[1:], y[1:]):
        ax.text(a + .12, v + 1.5, f"{v:.1f}%", fontsize=9.5)
    nb = [0] + [out["main"][str(f)]["neighbour_changed_pct"]["mean"] for f in C]; ax.plot(xs, nb, "s--", color=INK, mfc="white", label="両方で見える頂のうち、となりの頂が替わる割合")
    for a, v in zip(xs[1:], nb[1:]):
        ax.text(a + .12, v - 6.5, f"{v:.1f}%", fontsize=9.5)
    ax.set_xticks(xs); ax.set_xlim(0, 11); ax.set_ylim(0, 105); ax.set_xlabel("横へ動いた距離（km）"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -.16)); ax.set_title(f"動くほど、見える頂の中身が替わる（1,000の原。10kmは動けた{len(C[10])}の原）", fontsize=12)
    save(fig, "a4046_by_distance.png", SRC, y=-.2)

    # 図3：数は同じ、中身は替わる
    fig, ax = plt.subplots(figsize=(8, 4.4)); M = out["main"]; xx = np.arange(4); st = np.array([M["1"]["seen_before"]] + [M[str(f)]["still"] for f in FARS]); nw = np.array([0] + [M[str(f)]["new"]["mean"] for f in FARS])
    ax.bar(xx, st, color=BLUE, width=.6, label="動く前から見えていた頂"); ax.bar(xx[1:], nw[1:], bottom=st[1:], facecolor="white", edgecolor=BLUE, hatch="///", width=.6, label="新しく見えた頂")
    for a, p, q in zip(xx, st, nw):
        ax.text(a, p / 2, f"{p:.1f}", ha="center", color="white", fontsize=10); ax.text(a, p + q + .5, f"合わせて{p + q:.1f}" if q else f"{p:.1f}", ha="center", fontsize=10)
        if q > 2:
            ax.text(a, p + q / 2, f"{q:.1f}", ha="center", va="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=1))
        elif q:
            ax.text(a + .33, p + q / 2, f"{q:.1f}", ha="left", va="center", fontsize=9.5)
    ax.set_xticks(xx); ax.set_xticklabels(["動く前", "1km", "3km", "5km"]); ax.set_xlabel("横へ動いた距離"); ax.set_ylabel("見える頂の数（60の山のうち）"); ax.set_ylim(0, 34); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title("頂の数はほぼ同じでも、中身は替わっている（1,000の原の平均）", fontsize=12); save(fig, "a4046_same_number.png", SRC, y=-.04)
    with open(RES / "a4046_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
