"""4048 空との境の線の出っぱりを頂の数と読むと、見えている頂よりいくつ少なく出て、そのうち、ほかの山を背にして空との境に出ない頂はいくつあるのか？（山並みの見え方）

空との境の線を向き0.25度おきに引き、となりとの間が決めた角度以上くぼむ出っぱりだけを別々に数える。
空を背にしない頂は、目と頂を結ぶ線を頂の向こうの65kmまで延ばし、頂より高く見える地面があるもの。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, look, stand, skyline, bumps, by_direction, field_check, rounded, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, GRAY, INK, LIGHT, PURPLE)

SRC = "出典：作成者が置いた架空の場（記事4048、乱数の種 4041）"
DIPS = (0, .05, .1, .2, .5)


def ci(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def run(K, turn=.25, pairs=None, peak=None, **k):
    """1つの原につき1行：見える頂、空を背にしない頂、くぼみの線ごとの出っぱり。pairs を渡すと、空を背にするとなりどうしの組を足す"""
    sh = k.get("shape", "round"); C = []
    for r in range(K):
        x, h, w, _ = make_field(r, **k); eye = stand(x, h, w, shape=sh); t, top, who = skyline(eye, x, h, w, turn, shape=sh); s, a, D, b, sky = look((0, 0), eye, x, h, w, sh, back=True)
        C.append([s.sum(), (s & ~sky).sum()] + [bumps(top, who, d) for d in DIPS])
        if peak is not None:
            peak.append(top.max())
        if pairs is not None:
            q = by_direction(x, s & sky); az = np.rad2deg(np.arctan2(x[:, 1], x[:, 0])) % 360
            for i, j in zip(q, np.roll(q, -1)):
                gap = (az[j] - az[i]) % 360; m = (t - az[i]) % 360 < gap; low = top[m].min() if m.any() else min(a[i], a[j])
                pairs.append((r, max(0., min(a[i], a[j]) - low), np.hypot(*(x[i] - x[j])) / 1e3, gap, abs(D[i] - D[j]) / 1e3))
    return np.array(C, float)


def summary(C, turn):
    out = {"runs": int(len(C)), "turn_deg": turn, "seen": ci(C[:, 0]), "not_on_sky": ci(C[:, 1]), "not_on_sky_pct_pooled": float(100 * C[:, 1].sum() / C[:, 0].sum()), "not_on_sky_pct_by_field": ci(100 * C[:, 1] / C[:, 0]), "on_sky": float((C[:, 0] - C[:, 1]).mean())}
    for j, d in enumerate(DIPS):
        f = C[:, 0] - C[:, 2 + j]; out[f"dip{d}"] = {"bumps": ci(C[:, 2 + j]), "fewer": ci(f), "fewer_pct_pooled": float(100 * f.sum() / C[:, 0].sum()), "fewer_pct_by_field": float((100 * f / C[:, 0]).mean()), "rest_shallow": float((f - C[:, 1]).mean()), "fields_not_fewer": int((f <= 0).sum()), "fewer_q10_q90": [float(np.quantile(f, p, method="inverted_cdf")) for p in (.1, .9)]}
    return out


def flat(name, s, **more):
    return {"variant": name, "runs": s["runs"], "turn_deg": s["turn_deg"], "seen": s["seen"]["mean"], "bumps_dip0.1": s["dip0.1"]["bumps"]["mean"], "fewer_dip0.1": s["dip0.1"]["fewer"]["mean"], "fewer_ci": s["dip0.1"]["fewer"]["ci"], "fewer_pct": s["dip0.1"]["fewer_pct_pooled"],
            "not_on_sky": s["not_on_sky"]["mean"], "not_on_sky_ci": s["not_on_sky"]["ci"], "not_on_sky_pct": s["not_on_sky_pct_pooled"], "fields_not_fewer": s["dip0.1"]["fields_not_fewer"], **more}


def back_only(K, seed):
    c = []
    for r in range(K):
        x, h, w, _ = make_field(r, seed=seed); s, a, D, b, sky = look((0, 0), stand(x, h, w), x, h, w, back=True); c.append((s.sum(), (s & ~sky).sum()))
    c = np.array(c, float); return {"seed": seed, "runs": K, "seen": ci(c[:, 0]), "not_on_sky": ci(c[:, 1]), "pct_pooled": float(100 * c[:, 1].sum() / c[:, 0].sum()), "pct_by_field": ci(100 * c[:, 1] / c[:, 0])}


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    pairs, peak = [], []; C = run(400, pairs=pairs, peak=peak); out["main"] = M = summary(C, .25); print("main", round(time.time() - t0, 1), flush=True)
    P = np.array(pairs); sh = P[:, 1] < .1; med = lambda v: float(np.quantile(v, .5, method="inverted_cdf"))
    out["pairs"] = {n: {"pairs_per_field": float(m.sum() / 400), "apart_km_median": med(P[m, 2]), "gap_deg_median": med(P[m, 3]), "distance_difference_km_median": med(P[m, 4]), "apart_over_10km_pct": float(100 * (P[m, 2] > 10).mean())} for n, m in (("shallow", sh), ("deep", ~sh), ("all", sh | ~sh))}
    half = run(400, .5); base = summary(half, .5); out["main_half_degree"] = base; print("0.5", round(time.time() - t0, 1), flush=True)
    redo = []
    for q in range(1, 6):
        redo.append(flat(f"種 {404800 + q}", summary(run(200, .5, seed=404800 + q), .5)))
    out["redo"] = redo; print("redo", round(time.time() - t0, 1), flush=True)
    out["back_only"] = [back_only(2000, 4041), back_only(2000, 404891)]; print("back", round(time.time() - t0, 1), flush=True)
    steps = []
    for tu in (.5, .25, .125, .0625):
        s = summary(run(40, tu), tu); steps.append({"turn_deg": tu, "runs": 40, "seen": s["seen"]["mean"], "on_sky": s["on_sky"], **{f"bumps_dip{d}": s[f"dip{d}"]["bumps"]["mean"] for d in DIPS}})
    out["steps"] = steps; print("steps", round(time.time() - t0, 1), flush=True)
    var = []; todo = [(f"広がり{w}倍・真ん中の値{m}m", dict(wide=w, mid=float(m))) for m in (400, 700, 1000) for w in (2.0, 2.5, 3.5)] + [("高さのばらつき0.25", dict(sd=.25)), ("高さのばらつき0.6", dict(sd=.6)), ("頂がとがり裾が長い山", dict(shape="point"))]
    for name, k in todo:
        var.append(flat(name, summary(half[:150] if k == dict(wide=2.5, mid=700.) else run(150, .5, **k), .5)))
    out["variants"] = var; print("variants", round(time.time() - t0, 1), flush=True)
    dips = [{"dip_deg": d, "bumps": M[f"dip{d}"]["bumps"]["mean"], "bumps_ci": M[f"dip{d}"]["bumps"]["ci"], "fewer": M[f"dip{d}"]["fewer"]["mean"], "fewer_ci": M[f"dip{d}"]["fewer"]["ci"], "fewer_pct": M[f"dip{d}"]["fewer_pct_pooled"], "not_on_sky": M["not_on_sky"]["mean"], "rest_shallow": M[f"dip{d}"]["rest_shallow"]} for d in DIPS]
    wcsv(RES / "dip_line.csv", dips); wcsv(RES / "variants.csv", var); wcsv(RES / "redo.csv", redo); wcsv(RES / "steps.csv", steps)
    wcsv(DATA / "bumps_by_field.csv", [{"field": r, "seen": int(v[0]), "not_on_sky": int(v[1]), **{f"bumps_dip{d}": int(v[2 + j]) for j, d in enumerate(DIPS)}} for r, v in enumerate(C)])

    # 図1：平均に近い原の、空との境の線
    r = int(np.argmin(np.abs(C[:, 0] - C[:, 0].mean()) + np.abs(C[:, 1] - C[:, 1].mean()) + np.abs(C[:, 4] - C[:, 4].mean()) + 100 * (np.array(peak) > 4))); x, h, w, _ = make_field(r); eye = stand(x, h, w); t, top, who = skyline(eye, x, h, w, .25); s, a, D, b, sky = look((0, 0), eye, x, h, w, back=True)
    az = np.rad2deg(np.arctan2(x[:, 1], x[:, 0])) % 360; out["figure1"] = {"field": r, "seen": int(C[r, 0]), "bumps": int(C[r, 4]), "not_on_sky": int(C[r, 1])}
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), sharey=True); lo = min(top.min(), a[s].min()) - .3
    for ax, st in zip(axes, (0, 180)):
        ax.fill_between(np.append(t, 360), lo, np.append(top, top[0]), color=LIGHT, alpha=.6, lw=0); ax.plot(np.append(t, 360), np.append(top, top[0]), color=INK, lw=.9)
        for m, c, lab in ((s & sky, BLUE, f"空を背にする頂（{int((s & sky).sum())}）"), (s & ~sky, PURPLE, f"ほかの山を背にする頂（{int((s & ~sky).sum())}）")):
            ax.plot(az[m], a[m], "^", color=c, ms=8, label=lab)
        ax.set_xlim(st, st + 180); ax.set_xticks(range(st, st + 181, 30)); ax.set_ylim(lo, top.max() + .35); ax.set_ylabel("見上げる角度（度）")
    axes[1].set_xlabel("見る向き（度。1周を2段に分けた）"); axes[0].legend(frameon=False, fontsize=9.5, ncol=2, loc="lower right", bbox_to_anchor=(1, 1)); axes[0].set_title(f"見える頂{int(C[r, 0])}、線の出っぱり{int(C[r, 4])}", fontsize=12, loc="left")
    fig.tight_layout(); save(fig, "a4048_skyline.png", SRC + f"。線がどこも4度より低い原のうち、3つの数が平均にいちばん近いもの（番号{r}）。出っぱりは、間が0.1度以上くぼむものだけを別々に数えた")

    # 図2：くぼみの線ごとの内わけ
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); xx = np.arange(5); v1 = [d["bumps"] for d in dips]; v2 = [d["rest_shallow"] for d in dips]; v3 = [d["not_on_sky"] for d in dips]
    ax.bar(xx, v1, color=BLUE, width=.62, label="出っぱりとして数えた数"); ax.bar(xx, v2, bottom=v1, color=LIGHT, width=.62, label="空を背にするが、くぼみが浅くて\n1つに見える分（引き算）"); ax.bar(xx, v3, bottom=np.add(v1, v2), color=PURPLE, width=.62, label="ほかの山を背にする頂")
    for a0, p, q, z in zip(xx, v1, v2, v3):
        ax.text(a0, p / 2, f"{p:.1f}", ha="center", color="white", fontsize=10); ax.text(a0, p + q / 2, f"{q:.1f}", ha="center", va="center", fontsize=9.5 if q > 1 else 7.5); ax.text(a0, p + q + z / 2, f"{z:.1f}", ha="center", va="center", color="white", fontsize=9.5)
    ax.set_xticks(xx); ax.set_xticklabels(["決まりなし", "0.05度", "0.1度\n（主な場）", "0.2度", "0.5度"]); ax.set_xlabel("間が何度くぼめば、別々の出っぱりと数えるか"); ax.set_ylabel("見える頂の数（400の原の平均）"); ax.set_ylim(0, 31); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("数え方の線を変えると、出っぱりの数は大きく動く", fontsize=12); save(fig, "a4048_dip_line.png", SRC, y=-.08)

    # 図3：高さと広がり
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, key, c, ti in ((axes[0], "fewer_dip0.1", BLUE, "出っぱりが見える頂より少ない数"), (axes[1], "not_on_sky", PURPLE, "そのうち、ほかの山を背にする頂の数")):
        for j, (m, mk, ls) in enumerate(((400, "o", ":"), (700, "s", "-"), (1000, "^", "--"))):
            ax.errorbar((2, 2.5, 3.5), [p[key] for p in var[3 * j:3 * j + 3]], yerr=[p["fewer_ci" if ax is axes[0] else "not_on_sky_ci"] for p in var[3 * j:3 * j + 3]], fmt=mk + ls, color=c, mfc=c if m == 700 else "white", ms=8, lw=1.3, capsize=3, label=f"真ん中の値{m:,}m")
        ax.set_xticks((2, 2.5, 3.5)); ax.set_xticklabels(["2倍", "2.5倍", "3.5倍"]); ax.set_xlabel("山の広がり（半値の幅÷高さ）"); ax.set_ylabel("数（1つの原あたり）"); ax.set_ylim(0, None); ax.set_title(ti, fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout(); save(fig, "a4048_height_and_width.png", SRC + "。向き0.5度おき、150の原ずつ。縦の線は平均の誤差の幅（95%）")
    with open(RES / "a4048_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
