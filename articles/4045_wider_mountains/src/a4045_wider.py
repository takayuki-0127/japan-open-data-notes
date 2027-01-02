"""4045 山の広がりが高さの2倍・2.5倍・3.5倍と裾の長い形になると、同じ60の山のうち見える頂はいくつずつになるのか？（山並みの見え方）

場所・高さ・幅の乱数を同じにして、広がりだけを替える。立つ所の地面150mの条件は、いちばん広い3.5倍で見る。
目を高さごと止めた数え方を並べて、減る向きが決まりどおりになることを確かめ、減った頂を「埋もれた」「隠れた」に分ける。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, look, stand, ground, fall, tilt, field_check, rounded, FIELD_EXPECTED, STAND_MAX, STEP, ROUND_R,
                    RES, DATA, save, BLUE, GRAY, INK, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空の場（記事4045、乱数の種 4041）"
WIDES = (2.0, 2.5, 3.5)
BANDS = ((5, 15), (15, 25), (25, 35), (35, 50))


def ci(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def same_mountains(K, hold=False, **k):
    """同じ山で広がりだけを替えて見る。hold=True なら、3.5倍の山を、2.0倍のときの目の高さから見た値も数える"""
    S, B, D0, E, held = [], [], [], [], []
    for r in range(K):
        s1, b1, e1 = [], [], []
        for wd in WIDES:
            x, h, w, _ = make_field(r, wide=wd, check_wide=max(WIDES), **k)
            eye = stand(x, h, w); s, a, D, b = look((0, 0), eye, x, h, w); s1.append(s); b1.append(b); e1.append(eye)
        S.append(s1); B.append(b1); E.append(e1); D0.append(D)
        if hold:
            held.append(look((0, 0), e1[0], x, h, w)[0])
    return np.array(S), np.array(B), np.array(E), np.array(D0), np.array(held)


def counts(S, B):
    n = S.sum(2); o = (~B).sum(2)
    return {"seen": [ci(n[:, j]) for j in range(3)], "open": [ci(o[:, j]) for j in range(3)],
            "drop_20_35": ci(n[:, 0] - n[:, 2]), "runs": int(len(n))}


def flow(S, B, i, j):
    """広がり i → j で、見えていた頂がどうなったか（原ごとの平均）"""
    a, b, bj = S[:, i], S[:, j], B[:, j]
    return {"from": WIDES[i], "to": WIDES[j], "lost_buried": ci((a & bj).sum(1)), "lost_hidden": ci((a & ~b & ~bj).sum(1)),
            "newly_seen": ci((~a & b).sum(1)), "net_drop": ci(a.sum(1) - b.sum(1)), "more_buried_all": ci(bj.sum(1) - B[:, i].sum(1))}


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S, B, E, D, H = same_mountains(1000, hold=True); n = S.sum(2)
    m = counts(S, B)
    m["strict_down_runs"] = int(((n[:, 0] > n[:, 1]) & (n[:, 1] > n[:, 2])).sum())
    m["tie_runs"] = int((((n[:, 0] == n[:, 1]) | (n[:, 1] == n[:, 2])) & (n[:, 0] >= n[:, 1]) & (n[:, 1] >= n[:, 2])).sum())
    m["up_somewhere_runs"] = int(((n[:, 1] > n[:, 0]) | (n[:, 2] > n[:, 1])).sum())
    m["wide35_not_less_than_20_runs"] = int((n[:, 2] >= n[:, 0]).sum())
    m["ratio_35_over_20"] = float(n[:, 2].mean() / n[:, 0].mean()); m["ratio_25_over_20"] = float(n[:, 1].mean() / n[:, 0].mean())
    m["seen_share_of_60_pct"] = [float(100 * n[:, j].mean() / 60) for j in range(3)]
    m["drop_q10_q50_q90"] = [float(np.quantile(n[:, 0] - n[:, 2], q, method="inverted_cdf")) for q in (.1, .5, .9)]
    m["drop_min_max"] = [int((n[:, 0] - n[:, 2]).min()), int((n[:, 0] - n[:, 2]).max())]
    m["eye_mean_m"] = [float(v) for v in E.mean(0)]
    m["flows"] = [flow(S, B, 0, 1), flow(S, B, 1, 2), flow(S, B, 0, 2)]
    # 決まりどおりの分：目を2.0倍のときの高さに止めると、新しく見える頂は出ない
    m["held_eye"] = {"seen_35": ci(H.sum(1)), "newly_seen_total": int((~S[:, 0] & H).sum()), "drop": ci(n[:, 0] - H.sum(1)),
                     "gain_by_raised_eye": ci(n[:, 2] - H.sum(1)), "newly_seen_total_own_eye": int((~S[:, 0] & S[:, 2]).sum())}
    bands = []
    for lo, hi in BANDS:
        f = (D >= lo * 1e3) & (D < hi * 1e3)
        bands.append({"band_km": f"{lo}〜{hi}", "mountains": float(f.sum(1).mean()), **{f"seen_{w}": float((S[:, j] & f).sum(1).mean()) for j, w in enumerate(WIDES)},
                      "ratio_35_over_20": float((S[:, 2] & f).sum() / (S[:, 0] & f).sum())})
    m["by_distance"] = bands; out["main"] = m; print("main", round(time.time() - t0, 1), flush=True)
    redo = []
    for q in range(1, 6):
        s, b, *_ = same_mountains(500, seed=404500 + q); c = counts(s, b); f = flow(s, b, 0, 2)
        redo.append({"seed": 404500 + q, **{f"seen_{w}": c["seen"][j]["mean"] for j, w in enumerate(WIDES)}, "drop_20_35": c["drop_20_35"]["mean"],
                     "lost_buried": f["lost_buried"]["mean"], "lost_hidden": f["lost_hidden"]["mean"], "newly_seen": f["newly_seen"]["mean"]})
    s, b, *_ = same_mountains(2000, seed=404591); c = counts(s, b); out["more_runs"] = {"seed": 404591, **c, "flow_20_35": flow(s, b, 0, 2)}
    out["redo"] = redo; print("redo", round(time.time() - t0, 1), flush=True)
    grid = []
    for name, k in (("高さの真ん中の値400m", dict(mid=400.)), ("高さの真ん中の値700m（主な場）", {}), ("高さの真ん中の値1000m", dict(mid=1000.)),
                    ("高さのばらつき0.25", dict(sd=.25)), ("高さのばらつき0.6", dict(sd=.6)), ("山30", dict(n=30)), ("山120", dict(n=120))):
        s, b = (S[:400], B[:400]) if not k else same_mountains(400, **k)[:2]; c = counts(s, b)
        grid.append({"variant": name, "runs": 400, **{f"seen_{w}": c["seen"][j]["mean"] for j, w in enumerate(WIDES)}, **{f"ci_{w}": c["seen"][j]["ci"] for j, w in enumerate(WIDES)},
                     "drop_20_35": c["drop_20_35"]["mean"], "ratio_35_over_20": c["seen"][2]["mean"] / c["seen"][0]["mean"]})
    out["variants"] = grid; print("grid", round(time.time() - t0, 1), flush=True)
    # 同じ山で、山の形だけを替える（立つ所の条件は、裾がとても長い形で見る）
    names = {"round": "丸い山（主な場）", "cone": "まっすぐな斜面", "point": "頂がとがり裾が長い", "tail": "頂は丸く裾がとても長い"}; sh = {k: [] for k in names}; op = {k: [] for k in names}
    for r in range(400):
        x, h, w, _ = make_field(r, shape="tail")
        for k in names:
            s, a, d, b = look((0, 0), stand(x, h, w, shape=k), x, h, w, k); sh[k].append(s.sum()); op[k].append((~b).sum())
    out["shapes_same_mountains"] = [{"shape": names[k], "seen": ci(sh[k]), "open": ci(op[k]), "minus_round": ci(np.array(sh[k]) - np.array(sh["round"]))} for k in names]
    red = []
    for k in ("round", "point", "tail"):
        c, again = [], 0
        for r in range(400):
            x, h, w, g = make_field(r, shape=k); again += g; c.append(look((0, 0), stand(x, h, w, shape=k), x, h, w, k)[0].sum())
        red.append({"shape": names[k], "seen": ci(c), "redrawn_total": int(again)})
    out["shapes_redrawn"] = red
    # 広がりごとに原を引き直した値（場所をそろえない）
    red = []
    for wd in WIDES:
        c = []
        for r in range(400):
            x, h, w, _ = make_field(r, wide=wd); c.append(look((0, 0), stand(x, h, w), x, h, w)[0].sum())
        red.append({"wide": wd, "seen": ci(c)})
    out["redrawn_each_wide"] = red; print("shape", round(time.time() - t0, 1), flush=True)

    with open(RES / "a4045_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "variants.csv", grid); wcsv(RES / "redo.csv", redo); wcsv(RES / "by_distance.csv", bands)
    wcsv(DATA / "seen_by_field.csv", [{"field": r, **{f"seen_{w}": int(n[r, j]) for j, w in enumerate(WIDES)}, **{f"buried_{w}": int(B[r, j].sum()) for j, w in enumerate(WIDES)},
                                       "lost_buried": int((S[r, 0] & B[r, 2]).sum()), "lost_hidden": int((S[r, 0] & ~S[r, 2] & ~B[r, 2]).sum()), "newly_seen": int((~S[r, 0] & S[r, 2]).sum())} for r in range(1000)])

    # 図1：同じ山を2.0倍・3.5倍にした断面。平均に近い原から、手前の山が裾を広げて隠した頂を選ぶ
    gap = np.abs(n - n.mean(0)).sum(1); pick = None
    for r in np.argsort(gap, kind="stable"):
        x, h, w, _ = make_field(int(r), wide=2., check_wide=3.5); w35 = w * 3.5 / 2; e = stand(x, h, w); e35 = stand(x, h, w35)
        for i in np.flatnonzero(S[r, 0] & ~S[r, 2] & ~B[r, 2]):
            if not 15e3 < D[r, i] < 35e3:
                continue
            u = x[i] / D[r, i]; g = np.arange(STEP, D[r, i] - 1, STEP); P = g[:, None] * u; m1 = np.arange(60) != i
            z = [ground(P, x[m1], h[m1], q[m1]) for q in (w, w35)]; a = tilt(z[1], g, e35); j = int(a.argmax())
            if g[j] < .8 * D[r, i] and a[j] - tilt(h[i], D[r, i], e35) > .1 and z[1][j] - z[0][j] > 40:
                pick = (int(r), int(i), u, e, e35, x, h, w, w35, g[j]); break
        if pick:
            break
    r, i, u, e, e35, x, h, w, w35, gj = pick; d = D[r, i]; g = np.arange(0, d + 6000, 50.); sink = g ** 2 / (2 * ROUND_R)
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True, sharey=True)
    for ax, ww, ey, t, ok in ((axes[0], w, e, "広がり2倍：頂が見える", True), (axes[1], w35, e35, "広がり3.5倍：手前の裾が広がり、同じ頂が隠れる", False)):
        z = ground(g[:, None] * u, x, h, ww) - sink
        ax.fill_between(g / 1e3, -140, z, color=LIGHT, lw=0); ax.plot([0, d / 1e3], [ey, h[i] - d * d / (2 * ROUND_R)], color=INK, lw=1.2)
        ax.plot(0, ey, "o", color=INK, ms=5); ax.plot(d / 1e3, h[i] - d * d / (2 * ROUND_R), "^", color=BLUE if ok else GRAY, ms=11)
        ax.set_title(t, fontsize=12, loc="left"); ax.set_ylabel("高さ（m）")
    top = max(h[i] * 1.15, float((ground(g[:, None] * u, x, h, w35) - sink).max()) * 1.1)
    axes[0].set_ylim(-140, top); axes[0].set_xlim(-.5, g[-1] / 1e3); axes[0].text(.3, e + top * .06, "目", fontsize=10); axes[1].set_xlabel("目からの距離（km）")
    axes[0].annotate("この頂", (d / 1e3, h[i] - d * d / (2 * ROUND_R)), xytext=(8, 4), textcoords="offset points", fontsize=10)
    ratio = (g[-1] / 9.5) / ((top + 140) / 2.6)
    fig.tight_layout(); save(fig, "a4045_cross_section.png", SRC + f"。見える頂の数が平均に近い原（番号{r}）の1つの頂。縦は約{round(ratio)}倍に引きのばした。遠い所ほど、丸みの分だけ下げて描いた")
    out_pick = {"field": r, "mountain": i, "distance_km": float(d / 1e3), "seen": [int(v) for v in n[r]]}

    # 図2：60の山の中身
    fig, ax = plt.subplots(figsize=(8, 4.4)); xx = np.arange(3); o = (~B).sum(2).mean(0); v = n.mean(0)
    parts = ((v, BLUE, "見える頂", "white"), (o - v, GRAY, "ほかの山に隠れる", INK), (60 - o, BROWN, "ほかの山の斜面に埋もれる", "white")); base = np.zeros(3)
    for val, c, lab, tc in parts:
        ax.bar(xx, val, bottom=base, color=c, width=.6, label=lab)
        for a, b0, q in zip(xx, base, val):
            ax.text(a, b0 + q / 2, f"{q:.1f}", ha="center", va="center", fontsize=10, color=tc)
        base += val
    ax.set_xticks(xx); ax.set_xticklabels(["高さの2倍", "高さの2.5倍", "高さの3.5倍"]); ax.set_xlabel("山の広がり（半値の幅）"); ax.set_ylabel("山の数（1つの原の60のうち）"); ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("同じ60の山を広げると、見える頂はいくつになるか（1,000の原の平均）", fontsize=12)
    save(fig, "a4045_what_happens.png", SRC, y=-.04)

    # 図3：高さの真ん中の値と広がりの両方を変える
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for q, mk, ls in zip(grid[:3], ("o", "s", "^"), (":", "-", "--")):
        y = [q[f"seen_{w}"] for w in WIDES]; ax.plot(WIDES, y, mk + ls, color=BLUE, ms=8, mfc=BLUE if "主な" in q["variant"] else "white")
        ax.text(3.56, y[2], q["variant"].replace("高さの真ん中の値", "真ん中の値").replace("1000m", "1,000m"), va="center", fontsize=9.5)
        for a, b0 in zip(WIDES, y):
            ax.text(a, b0 + 1.4, f"{b0:.1f}", ha="center", fontsize=9)
    ax.set_xlim(1.85, 4.25); ax.set_xticks(WIDES); ax.set_xticklabels(["2倍", "2.5倍", "3.5倍"]); ax.set_ylim(0, 50); ax.set_xlabel("山の広がり（半値の幅÷高さ）"); ax.set_ylabel("見える頂の数（60の山のうち）")
    ax.set_title("広がりだけでなく山の高さでも、見える頂の数は大きく動く（400の原の平均）", fontsize=12); save(fig, "a4045_height_and_width.png", SRC, y=-.04)
    out["figure1"] = out_pick
    with open(RES / "a4045_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
