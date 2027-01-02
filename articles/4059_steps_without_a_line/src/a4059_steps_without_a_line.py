"""4059 波の平均の高さが20cm・40cm・80cmの浜で、いちばん上の線といちばん下の線の間を10cmの段に分けたとき、線が1本もない段の割合（波の跡の線）"""
import csv, json, time
from common import *
NO = 4059
r4 = lambda v: v if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)}


def many(fn, runs=RUNS, seed=(NO, 1), waves=900, keep=0.0, **kw):
    """同じ乱数の種の始めから1,000回ずつ引き直し、回ごとの値を縦に並べる"""
    rng = np.random.default_rng(list(seed)); out = []
    for left in range(runs, 0, -1000):
        out.append(fn(base_waves(rng, min(left, 1000), waves, keep), **kw))
    return np.concatenate(out)


def remakes(one):
    """種を変えた作り直し5通りの、いちばん小さい値といちばん大きい値"""
    a = np.array([one((NO * 100 + q, 1)) for q in range(1, 6)], dtype=float)
    return [r4(v) for v in a.min(0)], [r4(v) for v in a.max(0)], a


def beach(ax, z, per_hour=WAVES_PER_HOUR, color=BLUE, size=5):
    """横軸を時刻、縦軸を高さにして、波の先の点と、最後まで残る線を描く"""
    t = np.arange(1, len(z) + 1) / per_hour * 60; k = np.flatnonzero(remains(z))
    ax.scatter(t, z, s=size, color=LIGHT, lw=0, label="波の先（消された線）")
    for n, i in enumerate(k):
        ax.plot([t[i], t[-1]], [z[i], z[i]], color=color, lw=1.4, label="残っている線" if n == 0 else None)
    ax.scatter(t[k], z[k], s=16, color=color, zorder=3)
    ax.set_xlabel("見始めてからの時間（分）"); return t, k


def finish(out, t0):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("秒", round(time.time() - t0, 1))


SRC = "出典：作成者が置いた架空の砂の浜（場の乱数の種4053、くり返しの種4059。記事4059）"
MEANS = (20, 40, 80)
COLS = ("empty_pct", "steps", "empty_steps", "lines", "empty_never_reached", "waves_per_empty_step", "longest_empty_cm", "between_pct")


def steps(e, band=10.0, fixed=False, **k):
    """回ごとに COLS の値。段はいちばん上の線から下へ band cm ずつ（fixed なら、見始めの水面から測った決まった高さで切る）"""
    z = reached(e, **k); K = remains(z); r = np.full((len(z), len(COLS)), np.nan)
    for i in range(len(z)):
        h = z[i, K[i]]; q = z[i][z[i] >= h[-1]]
        place = (lambda v: (np.floor(h[0] / band) - np.floor(v / band)).astype(int)) if fixed else (lambda v: ((h[0] - v) // band).astype(int))
        n = int(place(h[-1:])[0]) + 1; line = np.bincount(place(h), minlength=n); came = np.bincount(place(q), minlength=n); no = line == 0
        edge = np.flatnonzero(~no); longest = (np.diff(edge) - 1).max() * band if len(edge) > 1 else 0.0
        r[i] = [100 * no.mean(), n, no.sum(), len(h), (no & (came == 0)).sum(), came[no].mean() if no.any() else np.nan, longest, 100 * no.sum() / (n - 2) if n > 2 else np.nan]
    return r


def one_by_one(z, band=10.0):
    """別の作り：波を1つずつ来させて線の一覧を作り、段を上から1つずつ見て、線のない段を数える"""
    left = []
    for h in z: left = [g for g in left if g > h] + [h]
    top, low = max(left), min(left); n = empty = 0
    while top - n * band >= low:
        empty += not any(top - (n + 1) * band < g <= top - n * band for g in left); n += 1
    return n, empty


def main():
    t0 = time.time(); out = {"main": {}}; runs = {}
    for m in MEANS:
        a = runs[m] = many(steps, fall=25.0, mean=float(m)); lo, hi, _ = remakes(lambda s: [many(steps, seed=s, fall=25.0, mean=float(m))[:, 0].mean()])
        big = many(steps, runs=20000, seed=(NO, 2), fall=25.0, mean=float(m))
        d = {c: r4(float(np.nanmean(a[:, j]))) for j, c in enumerate(COLS)}
        d.update(half_width=r4(half_width(a[:, 0])), remake_low=lo[0], remake_high=hi[0], pooled_pct=r4(100 * a[:, 2].sum() / a[:, 1].sum()), empty_reached_pct=r4(100 * (1 - a[:, 4].sum() / a[:, 2].sum())),
                 more_runs={"runs": 20000, "empty_pct": r4(big[:, 0].mean()), "half_width": r4(half_width(big[:, 0])), "pooled_pct": r4(100 * big[:, 2].sum() / big[:, 1].sum())},
                 longest_empty_q10_q50_q90_cm=[r4(float(np.quantile(a[:, 6], p, method="inverted_cdf"))) for p in (.1, .5, .9)])
        out["main"][str(m)] = d
    look = lambda **k: {str(m): (lambda a: {"empty_pct": r4(a[:, 0].mean()), "empty_steps": r4(a[:, 2].mean()), "empty_never_reached": r4(a[:, 4].mean())})(many(steps, mean=float(m), **{"fall": 25.0, **k})) for m in MEANS}
    out["shapes"] = {s: look(shape=s) for s in SHAPES}
    out["others"] = {n: look(**k) for n, k in (("かたまって来る波（似る強さ0.9）", dict(keep=0.9)), ("止まった潮", dict(fall=0.0)), ("1時間に10cm下がる潮", dict(fall=10.0)), ("1時間に50cm下がる潮", dict(fall=50.0)),
                     ("段の幅5cm", dict(band=5.0)), ("段の幅20cm", dict(band=20.0)), ("決まった高さで段を切る", dict(fixed=True)), ("4時間見る", dict(waves=1800)), ("4秒に1つの波", dict(per_hour=900, waves=1800)), ("16秒に1つの波", dict(per_hour=225, waves=450)))}
    bad = 0
    for m in MEANS:
        e = base_waves(np.random.default_rng([NO, 4]), 200, 900); a = steps(e, fall=25.0, mean=float(m)); z = reached(e, 25.0, mean=float(m))
        for i in range(200): bad += one_by_one(z[i]) != (int(a[i, 1]), int(a[i, 2]))
    out["check_one_by_one"] = {"runs": 600, "different": int(bad)}
    write(RES / "main.csv", ["波の平均（cm）", "線のない段（%）", "作り直しの最小（%）", "作り直しの最大（%）", "合わせた割合（%）", "段の数", "線のない段の数", "うち波の先が1つも来ていない段の数", "線の数", "線のない段1つに来た波の先の数", "線のない段が続く幅の最長（cm）"],
          [[m] + [d[c] for c in ("empty_pct", "remake_low", "remake_high", "pooled_pct", "steps", "empty_steps", "empty_never_reached", "lines", "waves_per_empty_step", "longest_empty_cm")] for m, d in out["main"].items()])
    write(RES / "settings.csv", ["置き方", "波の平均20cm（%）", "波の平均40cm（%）", "波の平均80cm（%）"], [[n] + [d[str(m)]["empty_pct"] for m in MEANS] for n, d in [(SHAPE_NAMES[s], out["shapes"][s]) for s in SHAPES] + list(out["others"].items())])

    # ---- 図1：1回の浜（波の平均40cm）と段 ----
    a = runs[40][:1000]; m = runs[40].mean(0); i = int((np.abs(a[:, 0] / m[0] - 1) + np.abs(a[:, 1] / m[1] - 1)).argmin()); z = reached(base_waves(np.random.default_rng([NO, 1]), 1000, 900), 25.0)[i]
    fig, ax = plt.subplots(figsize=(8.8, 5.2)); t, k = beach(ax, z, color=ORANGE, size=6); n = int(a[i, 1]); top = z[k[0]]; rows = []; first = True
    for s in range(n):
        up, dn = top - 10 * s, top - 10 * (s + 1); c = int(((z[k] <= up) & (z[k] > dn)).sum()); w = int(((z <= up) & (z > dn) & (z >= z[k[-1]])).sum()); rows.append([s + 1, r4(up), r4(dn), c, w])
        ax.plot([0, 126], [dn, dn], color=GRAY, lw=.5, zorder=0)
        if c == 0: ax.axhspan(dn, up, color=BROWN, alpha=.16, lw=0, zorder=0, label="線が1本もない段" if first else None); first = False
        ax.text(127, (up + dn) / 2, f"{c}本／{w}", va="center", fontsize=8, color=INK)
    ax.text(127, top + 4, "線／来た波の先", fontsize=8); ax.set_xlim(0, 126); ax.set_ylim(top - 10 * n - 34, top + 14); ax.set_ylabel("波の先の高さ（cm）")
    ax.set_title(f"波の平均40cm、1時間に25cm下がる潮の2時間：線のない段は{n}段のうち{int(a[i, 2])}段", fontsize=11.5); ax.legend(fontsize=8.5, loc="lower left", framealpha=.95)
    save(fig, f"a{NO}_one_beach.png", SRC + "。段の数と線のない段の割合が平均に近い回"); write(DATA / "one_beach_steps.csv", ["上からの段", "段の上の高さ（cm）", "段の下の高さ（cm）", "残っている線の数", "来た波の先の数"], rows)

    # ---- 図2：波の平均 × 3つの形 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(3)
    for j, (m, al) in enumerate(zip(MEANS, (.4, .7, 1.0))):
        y = [out["shapes"][s][str(m)]["empty_pct"] for s in SHAPES]; ax.bar(x + (j - 1) * .27, y, .25, color=ORANGE, alpha=al, label=f"波の平均{m}cm")
        for q, w in enumerate(y): ax.text(q + (j - 1) * .27, w + 1.3, f"{round_half_up(w, 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([SHAPE_NAMES[s] for s in SHAPES]); ax.set_ylabel("線が1本もない段（%）"); ax.set_ylim(0, 105); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("1時間に25cm下がる潮：10cmの段のうち、線のない段"); save(fig, f"a{NO}_shapes.png", SRC + "。4,000回")

    # ---- 図3：段の幅 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for j, (n, lab, al) in enumerate((("段の幅5cm", "5cmの段", 1.0), (None, "10cmの段", .7), ("段の幅20cm", "20cmの段", .4))):
        y = [(out["others"][n][str(m)] if n else out["main"][str(m)])["empty_pct"] for m in MEANS]; ax.bar(x + (j - 1) * .27, y, .25, color=ORANGE, alpha=al, label=lab)
        for q, w in enumerate(y): ax.text(q + (j - 1) * .27, w + 1.2, f"{round_half_up(w, 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"波の平均{m}cm" for m in MEANS]); ax.set_ylabel("線が1本もない段（%）"); ax.set_ylim(0, 95); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("段を狭く切るほど、線のない段の割合は高かった（右に長い形）"); save(fig, f"a{NO}_step_width.png", SRC + "。4,000回、1時間に25cm下がる潮")
    finish(out, t0)


if __name__ == "__main__":
    main()
