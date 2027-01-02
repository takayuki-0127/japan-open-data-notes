"""4041 人からの距離ごとに、頂が見える山の割合を数える。

割る数は、頂がほかの山の斜面に埋もれていない山。割合は全部の原を合わせて出す（和÷和）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stand, look, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED, EYE, STEP, N, NEAR, FAR, save, DATA, RES,
                    BLUE, GRAY, INK, LIGHT, BROWN)

ART = 4041
SEEDS = [ART * 100 + j for j in range(1, 6)]
BANDS = ((5, 15), (15, 25), (25, 35), (35, 50))
FINE = tuple((a, a + 5) for a in range(5, 50, 5))
SRC = "出典：作成者が置いた架空の原と山（記事4041、乱数の種 4041）"

MIDS, WIDES = (400.0, 700.0, 1000.0), (2.0, 2.5, 3.5)        # 高さの真ん中の値と、広がり（どちらも変えて並べる）
OTHERS = (("高さのばらつき0.25", dict(sd=0.25)), ("高さのばらつき0.6", dict(sd=0.6)), ("山30", dict(n=30)), ("山120", dict(n=120)),
          ("まっすぐな斜面", dict(shape="cone")), ("頂がとがり裾が長い", dict(shape="point")), ("頂は丸く裾がとても長い", dict(shape="tail")),
          ("遠い所の沈みなし", dict(sink=False)), ("目の高さ20m", dict(up=20.0)), ("目の高さ300m", dict(up=300.0)))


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


def gather(runs, **k):
    """原ごとの（高さ、見える、距離、埋もれている）"""
    out = []
    for r in range(runs):
        x, h, seen, ang, D, bur = see(r, **k)
        out.append((h, seen, D, bur))
    return out


def table(runs, bands=BANDS, low=0.0, high=np.inf, **k):
    """原×帯の（見える頂の数、埋もれない山の数、埋もれた山も入れた数、見える頂の高さの和、埋もれない山の高さの和）。
    runs には、原の数か、gather で集めた原を渡す"""
    F = gather(runs, **k) if isinstance(runs, int) else runs
    out = np.zeros((len(F), len(bands), 5))
    for r, (h, seen, D, bur) in enumerate(F):
        for b, (lo, hi) in enumerate(bands):
            m = (D >= lo * 1e3) & (D < hi * 1e3) & (h >= low) & (h < high)
            s, o = m & seen, m & ~bur
            out[r, b] = s.sum(), o.sum(), m.sum(), h[s].sum(), h[o].sum()
    return out


def shares(T):
    return [ratio(T[:, b, 0], T[:, b, 1]) for b in range(T.shape[1])]


def key(b):
    return f"{b[0]}to{b[1]}km"


def main():
    out = {"field_check": checked()}
    fields = gather(2000)
    fine = table(fields, FINE)                                     # 5kmごと。まとめると主な帯になる
    group = lambda T, lo, hi: T[:, [i for i, f in enumerate(FINE) if lo <= f[0] < hi]].sum(1)
    main_t = np.stack([group(fine, *b) for b in BANDS], 1)
    redo = [shares(table(1000, seed=s)) for s in SEEDS]
    big = shares(table(5000, seed=ART * 100 + 11))
    area = [(b[1] ** 2 - b[0] ** 2) * 1e6 / (FAR ** 2 - NEAR ** 2) for b in BANDS]

    rows = []
    for i, (b, s) in enumerate(zip(BANDS, shares(main_t))):
        v = [q[i]["value"] for q in redo]
        rows.append({"distance_km": f"{b[0]}-{b[1]}", "seen_pct": s["value"], "seen_ci": s["ci"], "seen_pct_mean_by_field": s["mean_by_field"],
                     "redo_low": min(v), "redo_high": max(v), "main_outside_redo": bool(not min(v) <= s["value"] <= max(v)),
                     "fields5000_pct": big[i]["value"], "fields5000_ci": big[i]["ci"],
                     "mountains_by_rule": N * area[i], "mountains": main_t[:, i, 2].mean(), "open_mountains": main_t[:, i, 1].mean(),
                     "seen_peaks": main_t[:, i, 0].mean(), "share_of_seen_peaks_pct": 100 * main_t[:, i, 0].sum() / main_t[:, :, 0].sum(),
                     "height_seen_over_open": (main_t[:, i, 3].sum() / main_t[:, i, 0].sum()) / (main_t[:, i, 4].sum() / main_t[:, i, 1].sum())})
    write_csv(RES / "seen_by_distance.csv", rows)
    out["main"] = rows
    t = main_t.sum(1)
    out["all_distances"] = {"seen_peaks": mean_ci(t[:, 0]), "open_mountains": mean_ci(t[:, 1]), "seen_pct": ratio(t[:, 0], t[:, 1]),
                            "height_seen_over_open": (t[:, 3].sum() / t[:, 0].sum()) / (t[:, 4].sum() / t[:, 1].sum())}
    low = main_t[:, 0, 0] * main_t[:, 3, 1] < main_t[:, 3, 0] * main_t[:, 0, 1]
    ok = (main_t[:, 0, 1] > 0) & (main_t[:, 3, 1] > 0)
    out["fields_far_seen_more_pct"] = {"fields": int(ok.sum()), "far_higher": 100 * low[ok].mean()}

    # ---- 高さの真ん中の値と広がり、ほかの決まりを変える（400の原ずつ） ----
    var = [{"rule": f"真ん中{int(m)}m・広がり{w}倍", "mid_m": m, "wide": w, **{key(b): s["value"] for b, s in zip(BANDS, shares(table(400, mid=m, wide=w)))}}
           for m in MIDS for w in WIDES]
    write_csv(RES / "height_and_width.csv", var)
    oth = [{"rule": n, **{key(b): s["value"] for b, s in zip(BANDS, shares(table(400, **k)))}} for n, k in OTHERS]
    write_csv(RES / "other_rules.csv", oth)
    out["height_and_width"], out["other_rules"] = var, oth
    out["steps"] = {f"{s}m": [q["value"] for q in shares(table(200, step=s))] for s in (300.0, 150.0, 75.0)}

    # ---- 同じ高さの山だけで比べる ----
    same = []
    for lo, hi in ((0, 500), (500, 600), (600, 800), (800, 1100), (1100, 1e9)):
        T = table(fields, low=lo, high=hi)
        same.append({"height_m": f"{lo}-{hi}" if hi < 1e9 else f"{lo}-", **{key(b): s["value"] for b, s in zip(BANDS, shares(T))},
                     **{"ci_" + key(b): s["ci"] for b, s in zip(BANDS, shares(T))}, **{"mountains_" + key(b): int(T[:, i, 1].sum()) for i, b in enumerate(BANDS)}})
    write_csv(RES / "same_height.csv", same)
    out["same_height"] = same
    f5 = [{"from_km": f[0], "to_km": f[1], "seen_pct": s["value"], "seen_ci": s["ci"], "seen_peaks": fine[:, i, 0].mean(), "open_mountains": fine[:, i, 1].mean()}
          for i, (f, s) in enumerate(zip(FINE, shares(fine)))]
    write_csv(DATA / "seen_by_5km.csv", f5)

    # ---- 図1：始めの200の原のうち、4つの帯の割合が全体の値にいちばん近い原 ----
    p = np.where(main_t[:200, :, 1] > 0, 100 * main_t[:200, :, 0] / np.maximum(main_t[:200, :, 1], 1), 999.0)
    r = int(np.abs(p - np.array([q["seen_pct"] for q in rows])).sum(1).argmin())
    x, h, seen, ang, D, bur = see(r)
    out["picture_field"] = {"field": r, "seen": [int(v) for v in main_t[r, :, 0]], "open": [int(v) for v in main_t[r, :, 1]], "buried": int(bur.sum())}
    write_csv(DATA / "picture_field.csv", [{"east_km": x[i, 0] / 1e3, "north_km": x[i, 1] / 1e3, "height_m": h[i], "distance_km": D[i] / 1e3,
                                            "state": "埋もれた" if bur[i] else "見える" if seen[i] else "隠れた"} for i in range(N)])
    fig, ax = plt.subplots(figsize=(7.6, 7.4))
    for q in (5, 15, 25, 35, 50):
        ax.add_patch(plt.Circle((0, 0), q, fill=False, color=GRAY, lw=0.8, ls="-" if q in (5, 50) else "--"))
        ax.text(0, -q + 0.4, f"{q}km", fontsize=8, color=INK, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.6))
    X = x / 1e3
    for i in np.flatnonzero(seen):
        ax.plot([0, X[i, 0]], [0, X[i, 1]], color=LIGHT, lw=0.8, zorder=1)
    for m, c, mk, n in ((seen, BLUE, "^", "見える頂"), (~seen & ~bur, GRAY, "^", "隠れた頂"), (bur, BROWN, "x", "埋もれた山")):
        ax.scatter(X[m, 0], X[m, 1], s=h[m] / 9, color=c, marker=mk, label=f"{n}（{int(m.sum())}）", zorder=3)
    ax.plot(0, 0, "o", color=INK, ms=7, zorder=4)
    ax.text(1.2, 1.2, "人", fontsize=11, color=INK, zorder=5, bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set(xlim=(-52, 52), ylim=(-52, 52), aspect="equal", xlabel="東西（km）", ylabel="南北（km）")
    ax.set_title(f"上から見た1つの原：近い山はほとんど見え、遠い山は多くが隠れる\n（番号{r}の原。始めの200のうち、距離ごとの割合が全体の値にいちばん近い）", loc="left", fontsize=11)
    L = ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9, frameon=False)
    for q in L.legend_handles:
        q.set_sizes([60])
    save(fig, "a4041_map.png", SRC + "。三角の大きさは山の高さ")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    c = [f["from_km"] + 2.5 for f in f5]
    ax.bar(c, [f["seen_pct"] for f in f5], width=4.4, color=BLUE, yerr=[f["seen_ci"] for f in f5], ecolor=INK, capsize=2)
    for u, f in zip(c, f5):
        ax.text(u, f["seen_pct"] + 3, f"{round_half_up(f['seen_pct'], 1)}", ha="center", fontsize=9)
    ax.set(ylim=(0, 105), xlabel="人からの距離（km）", ylabel="頂が見える山（%）", xticks=range(5, 55, 5))
    ax.set_title("遠いほど、頂が見える割合は下がる（2,000の原、割る数は埋もれない山）", loc="left")
    save(fig, "a4041_by_5km.png", SRC + "。縦の線は1.96×標準誤差")

    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.3), sharey=True)
    for ax, m in zip(axs, MIDS):
        for w, st, fc in zip(WIDES, ("o", "s", "^"), (BLUE, BLUE, BLUE)):
            v = next(q for q in var if q["mid_m"] == m and q["wide"] == w)
            y = [v[key(b)] for b in BANDS]
            ax.plot(range(4), y, st + "-", color=BLUE, mfc=BLUE if (w == 2.5 and m == 700) else "white", lw=2.2 if (w == 2.5 and m == 700) else 1, ms=7, label=f"広がり{w}倍")
        ax.set(xticks=range(4), xticklabels=["5〜15", "15〜25", "25〜35", "35〜50"], ylim=(0, 100), xlabel="人からの距離（km）")
        ax.set_title(f"高さの真ん中の値{int(m):,}m", fontsize=11, loc="left")
        ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    axs[0].set_ylabel("頂が見える山（%）")
    fig.suptitle("どの置き方でも遠いほど見えにくいが、35〜50kmの割合は大きく動く（400の原ずつ）", x=0.06, ha="left", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a4041_height_and_width.png", SRC + "。塗った印が主な場の置き方")
    with open(RES / "a4041_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
