"""4044 同じ場所のまま目の高さだけを変え、見える頂の数が何倍になるかを数える。"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stand, look, field_check, rounded, round_half_up, q_inv, ground, FIELD_EXPECTED, FIELD_SEED, EYE, STEP, N, ROUND_R, save, DATA, RES,
                    BLUE, GRAY, INK, LIGHT)

ART = 4044
SEEDS = [ART * 100 + j for j in range(1, 6)]
UPS = (20.0, 50.0, 100.0, 200.0, 300.0, 600.0, 1000.0)
THREE = (100.0, 300.0, 1000.0)
BANDS = ((5, 15), (15, 25), (25, 35), (35, 50))
SRC = "出典：作成者が置いた架空の原と山（記事4044、乱数の種 4041）"

MIDS, WIDES = (400.0, 700.0, 1000.0), (2.0, 2.5, 3.5)        # 高さの真ん中の値と、広がり（どちらも変えて並べる）
OTHERS = (("高さのばらつき0.25", dict(sd=0.25)), ("高さのばらつき0.6", dict(sd=0.6)), ("山30", dict(n=30)), ("山120", dict(n=120)),
          ("まっすぐな斜面", dict(shape="cone")), ("頂がとがり裾が長い", dict(shape="point")), ("頂は丸く裾がとても長い", dict(shape="tail")),
          ("遠い所の沈みなし", dict(sink=False)))


def r4(v):
    return round_half_up(v, 4)


def clean(x):
    """小数を四捨五入で4桁にそろえる"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return r4(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([clean(r) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        n = {len(r) for r in csv.reader(f)}
    assert len(n) == 1, path


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def mean_ci(v):
    """平均と、その幅（1.96×標準誤差。原を1つの単位にする）"""
    v = np.asarray(v, float)
    return {"value": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def ratio(a, b, k=100.0):
    """全部の原を合わせた割合（和÷和、k倍）と、その幅、原ごとの割合の平均"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    q = a.sum() / b.sum()
    e, ok = a - q * b, b > 0
    return {"value": float(k * q), "ci": float(k * 1.96 * np.sqrt((e ** 2).sum()) / b.sum()),
            "mean_by_field": float(k * (a[ok] / b[ok]).mean())}


def see(r, seed=FIELD_SEED, up=EYE, sink=True, step=STEP, **k):
    """r 番目の原を作り、真ん中から見る。場所・高さ・見える・見上げる角度・距離・埋もれている"""
    sh = k.get("shape", "round")
    x, h, w, _ = make_field(r, seed=seed, **k)
    return (x, h) + look((0, 0), stand(x, h, w, up=up, shape=sh), x, h, w, sh, step, sink)


def climb(runs, ups=THREE, detail=False, sink=True, step=STEP, **k):
    """原ごとに、目の高さごとの見える頂の数と、埋もれない山の数。detail=True なら、
    距離の帯ごとの見える頂の数と、低い目で見えていたのに高い目で見えない頂の数も返す"""
    sh = k.get("shape", "round")
    C, O, B, lost = np.empty((runs, len(ups))), np.empty(runs), np.zeros((len(ups) + 1, len(BANDS))), 0
    for r in range(runs):
        x, h, w, _ = make_field(r, **k)
        g = stand(x, h, w, up=0.0, shape=sh)
        S = [look((0, 0), g + u, x, h, w, sh, step, sink) for u in ups]
        C[r], bur, D = [s[0].sum() for s in S], S[0][3], S[0][2]
        O[r] = (~bur).sum()
        if detail:
            lost += sum(int((a[0] & ~b[0]).sum()) for a, b in zip(S, S[1:]))
            for j, (lo, hi) in enumerate(BANDS):
                m = (D >= lo * 1e3) & (D < hi * 1e3)
                B[:-1, j] += [(s[0] & m).sum() for s in S]
                B[-1, j] += (m & ~bur).sum()
    return (C, O, B / runs, lost) if detail else (C, O)


def times(C, j, base):
    """平均どうしの比（幅つき）と、原ごとの比の平均"""
    return ratio(C[:, j], C[:, base], 1.0)


def line_up(runs, **k):
    C, O = climb(runs, **k)
    a, b = times(C, 1, 0), times(C, 2, 0)
    return {"seen100": C[:, 0].mean(), "seen300": C[:, 1].mean(), "seen1000": C[:, 2].mean(), "times300": a["value"], "times300_ci": a["ci"],
            "times1000": b["value"], "times1000_ci": b["ci"], "limit_times": O.mean() / C[:, 0].mean()}


def main():
    out = {"field_check": checked()}
    C, O, B, lost = climb(1000, UPS, True)
    base = UPS.index(EYE)
    redo = [climb(500, seed=s)[0] for s in SEEDS]
    rows = []
    for j, u in enumerate(UPS):
        a, t = mean_ci(C[:, j]), times(C, j, base)
        q = {"eye_m": int(u), "seen_peaks": a["value"], "seen_ci": a["ci"], "more_than_100m": (C[:, j] - C[:, base]).mean(), "more_ci": mean_ci(C[:, j] - C[:, base])["ci"],
             "times": t["value"], "times_ci": t["ci"], "times_mean_by_field": t["mean_by_field"], "redo_low": None, "redo_high": None,
             "of_open_pct": 100 * C[:, j].sum() / O.sum()}
        if u in THREE[1:]:
            v = [times(c, THREE.index(u), 0)["value"] for c in redo]
            q["redo_low"], q["redo_high"] = min(v), max(v)
        rows.append(q)
    write_csv(RES / "seen_by_eye.csv", rows)
    out["main"] = rows
    J, K = UPS.index(300.0), UPS.index(1000.0)
    by = lambda j: C[:, j] / C[:, base]
    out["rule_part"] = {"fields": 1000, "peaks_lost_when_raised": lost, "open_mountains": mean_ci(O), "limit_times": O.mean() / C[:, base].mean(), "hidden_at_100m": (O - C[:, base]).mean()}
    out["hidden_that_appear_pct"] = {f"{int(UPS[j])}m": ratio(C[:, j] - C[:, base], O - C[:, base]) for j in (J, K)}
    out["spread_by_field"] = {f"{int(UPS[j])}m": {"times_q10": q_inv(by(j), 0.1), "times_q50": q_inv(by(j), 0.5), "times_q90": q_inv(by(j), 0.9), "times_max": by(j).max(),
                                                  "fields_no_gain_pct": 100 * (C[:, j] == C[:, base]).mean(), "fields_double_pct": 100 * (by(j) >= 2).mean()} for j in (J, K)}
    band = [{"distance_km": f"{lo}-{hi}", "open_mountains": B[-1, i], **{f"seen_{int(u)}m": B[j, i] for j, u in enumerate(UPS) if u in THREE},
             **{f"seen_pct_{int(u)}m": 100 * B[j, i] / B[-1, i] for j, u in enumerate(UPS) if u in THREE}, "times300": B[J, i] / B[base, i], "times1000": B[K, i] / B[base, i]} for i, (lo, hi) in enumerate(BANDS)]
    write_csv(RES / "by_distance.csv", band)
    out["by_distance"] = band

    var = [{"rule": f"真ん中{int(m)}m・広がり{w}倍", "mid_m": m, "wide": w, **line_up(400, mid=m, wide=w)} for m in MIDS for w in WIDES]
    oth = [{"rule": n, **line_up(400, **k)} for n, k in OTHERS]
    write_csv(RES / "height_and_width.csv", var)
    write_csv(RES / "other_rules.csv", oth)
    out["height_and_width"], out["other_rules"] = var, oth
    out["steps"] = {f"{s}m": [float(v) for v in climb(200, step=s)[0].mean(0)] for s in (300.0, 150.0, 75.0)}
    write_csv(DATA / "seen_by_field.csv", [{"field": r, "open_mountains": int(O[r]), **{f"seen_{int(u)}m": int(C[r, j]) for j, u in enumerate(UPS)}} for r in range(1000)])

    # ---- 図1：100mでは隠れ、300mでも隠れ、1,000mで見える頂を1つ選び、横から見る ----
    r0 = int(np.abs(C[:200] / C[:200, [base]] - np.array([q["times"] for q in rows])).sum(1).argmin())
    x, h, w, _ = make_field(r0)
    g0 = stand(x, h, w, up=0.0)
    S = [look((0, 0), g0 + u, x, h, w) for u in THREE]
    D = S[0][2]
    ok = np.flatnonzero(~S[0][0] & ~S[1][0] & S[2][0] & ~S[0][3])
    i = int(ok[np.argmin(np.abs(D[ok] - 30e3))])
    v = x[i] / D[i]
    s = np.arange(0, D[i] * 1.12, 50.0)
    z = ground(s[:, None] * v, x, h, w)
    drop = s ** 2 / (2 * ROUND_R)
    out["picture_field"] = {"field": r0, "seen": {f"{int(u)}m": int(q[0].sum()) for u, q in zip(THREE, S)}, "peak_distance_km": D[i] / 1e3, "peak_height_m": h[i]}
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.fill_between(s / 1e3, -drop, z - drop, color=LIGHT, lw=0)
    ax.plot(s / 1e3, z - drop, color=GRAY, lw=0.8)
    pk = h[i] - D[i] ** 2 / (2 * ROUND_R)
    for u, q in zip(THREE, S):
        e = g0 + u
        y = e + (pk - e) * s / D[i]
        blocked = np.flatnonzero((z - drop > y) & (s > 0) & (s < D[i] - 1) & (np.abs(s - D[i]) > 2 * w[i]))
        end = s[blocked[0]] if len(blocked) and not q[0][i] else D[i]
        ax.plot([0, end / 1e3], [e, e + (pk - e) * end / D[i]], color=BLUE if q[0][i] else INK, lw=1.8 if q[0][i] else 1.1, ls="-" if q[0][i] else "--")
        ax.plot(0, e, "o", color=INK, ms=6)
        ax.text(-0.5, e, f"{int(u):,}m", ha="right", va="center", fontsize=9.5)
        if not q[0][i]:
            ax.plot(end / 1e3, e + (pk - e) * end / D[i], "x", color=INK, ms=8)
    ax.plot(D[i] / 1e3, pk, "^", color=BLUE, ms=11)
    top = max((z - drop).max(), g0 + 1000)
    ax.text(D[i] / 1e3, pk + top * 0.05, "見たい頂", ha="center", fontsize=10)
    ax.set(xlim=(-4.4, s[-1] / 1e3), ylim=(-drop.max(), top * 1.15), xlabel="人からの距離（km）", ylabel="高さ（m、足もとの水平から）")
    pos = ax.get_position()
    x_in = 9.2 * pos.width / ((s[-1] / 1e3 + 4.4) * 1e3)            # 図の上での、横1mの長さ（インチ）
    sc = 4.4 * pos.height / (top * 1.15 + drop.max()) / x_in
    out["picture_field"]["vertical_stretch"] = int(round_half_up(sc, 0))
    ax.set_title(f"目を高くすると、手前の山の上を線が通り、隠れていた頂が見える\n（番号{r0}の原の1つの頂。縦は横の約{int(round_half_up(sc, 0))}倍に引きのばした）", loc="left", fontsize=11.5)
    save(fig, "a4044_side_view.png", SRC + "。青い線は届く線、×はさえぎられた所")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(UPS, [q["seen_peaks"] for q in rows], "o-", color=BLUE, lw=2, ms=7)
    for q in rows:
        if q["eye_m"] in (100, 300, 600, 1000):
            ax.text(q["eye_m"] + 12, q["seen_peaks"] - 3.4, f"{round_half_up(q['seen_peaks'], 1)}\n（{round_half_up(q['times'], 2)}倍）", fontsize=9.5, ha="center", va="center")
    ax.axhline(O.mean(), color=INK, lw=1, ls="--")
    ax.text(1040, O.mean() + 1, f"埋もれない山 {round_half_up(O.mean(), 1)}（これより多くは見えない）", fontsize=9.5, ha="right")
    ax.set(xlim=(0, 1060), ylim=(0, 62), xlabel="目の高さ（立つ所の地面から、m）", ylabel="見える頂の数（1つの原の平均）")
    ax.set_title("目を高くするほど見える頂は増えるが、10倍の高さで約1.5倍（1,000の原）", loc="left")
    save(fig, "a4044_curve.png", SRC)

    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for k, (u, hat) in enumerate(zip(THREE, ("", "//", ".."))):
        y = [q[f"seen_{int(u)}m"] for q in band]
        ax.bar(np.arange(4) + (k - 1) * 0.26, y, 0.24, color=(BLUE if k == 0 else "white"), edgecolor=BLUE, hatch=hat, label=f"目の高さ{int(u):,}m")
        for i_, v_ in enumerate(y):
            ax.text(i_ + (k - 1) * 0.26, 0.5, f"{round_half_up(v_, 1)}", ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=0.8))
    for i_, q in enumerate(band):
        ax.plot([i_ - 0.4, i_ + 0.4], [q["open_mountains"]] * 2, color=INK, lw=1, ls="--", label="埋もれない山の数" if i_ == 0 else None)
    ax.set(xticks=range(4), xticklabels=["5〜15km", "15〜25km", "25〜35km", "35〜50km"], ylim=(0, 32), xlabel="人からの距離", ylabel="見える頂の数（1つの原の平均）")
    ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax.set_title("増えた頂の多くは、遠くの山のもの（1,000の原）", loc="left")
    save(fig, "a4044_by_distance.png", SRC)
    with open(RES / "a4044_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
