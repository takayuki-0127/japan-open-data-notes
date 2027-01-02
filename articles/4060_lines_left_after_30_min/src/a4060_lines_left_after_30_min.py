"""4060 今ある線のうち、30分後にもまだ残っている線の割合を、止まった潮・下がる潮・上がる潮で数える（波の跡の線）"""
import csv, json, time
from common import *
NO = 4060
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


SRC = "出典：作成者が置いた架空の砂の浜（場の乱数の種4053、くり返しの種4060。記事4060）"
TIDES = (("still", "止まった潮", 0.0, BLUE), ("fall25", "1時間に25cm下がる潮", 25.0, ORANGE), ("rise25", "1時間に25cm上がる潮", -25.0, PURPLE))


def later(e, look=675, after=225, **k):
    """回ごとに：今ある線の数、そのうち after 波あとにも残る数、上から1〜5番目の線が残ったか、いちばん下の線が残ったか"""
    z = reached(e[:, :look + after], **k); now = remains(z[:, :look]); keep = remains(z)[:, :look]; r = np.full((len(z), 8), np.nan)
    r[:, 0], r[:, 1] = now.sum(1), keep.sum(1); r[:, 7] = keep[:, -1]; place = now.cumsum(1)
    for q in range(1, 6):
        ok = r[:, 0] >= q; r[ok, 1 + q] = (keep & now & (place == q)).any(1)[ok]
    return r


def pooled(a):
    """全部の回の線を合わせた割合（%）と、その±1.96×標準誤差"""
    p = a[:, 1].sum() / a[:, 0].sum()
    return float(100 * p), float(100 * 1.96 * np.std(a[:, 1] - p * a[:, 0], ddof=1) / math.sqrt(len(a)) / a[:, 0].mean())


def one_by_one(z, look):
    """別の作り：波を1つずつ来させ、look 波のときの線の一覧と、終わりの一覧の両方にある線を数える"""
    left = []; now = None
    for i, h in enumerate(z):
        left = [(g, j) for g, j in left if g > h] + [(h, i)]
        if i == look - 1: now = {j for _, j in left}
    return len(now), len(now & {j for _, j in left})


def main():
    t0 = time.time(); F = line_count_by_formula; out = {"formula_still_pct": r4(100 * (F(900) - F(225)) / F(675)), "formula_still_top_pct": r4(100 * 675 / 900), "formula_still_bottom_pct": r4(100 / 226), "main": {}}; runs = {}
    for key, name, fall, _ in TIDES:
        a = runs[key] = many(later, fall=fall); p, w = pooled(a); big = many(later, runs=40000, seed=(NO, 2), fall=fall); bp, bw = pooled(big)
        lo, hi, _x = remakes(lambda s: (lambda b: [pooled(b)[0], 100 * np.nanmean(b[:, 2])])(many(later, seed=s, fall=fall)))
        out["main"][key] = {"pooled_pct": r4(p), "half_width": r4(w), "remake_low": lo[0], "remake_high": hi[0], "more_runs_40000": [r4(bp), r4(bw)], "mean_of_run_pct": r4(float((100 * a[:, 1] / a[:, 0]).mean())),
                            "lines_now": r4(a[:, 0].mean()), "lines_kept": r4(a[:, 1].mean()), "none_kept_pct": r4(100 * float((a[:, 1] == 0).mean())),
                            "kept_by_place_from_top_pct": [r4(100 * float(np.nanmean(a[:, 1 + q]))) for q in range(1, 6)], "top_remake_pct": [lo[1], hi[1]], "bottom_kept_pct": r4(100 * float(a[:, 7].mean())),
                            "kept_by_place_40000_pct": [r4(100 * float(np.nanmean(big[:, 1 + q]))) for q in range(1, 6)], "bottom_kept_40000_pct": r4(100 * float(big[:, 7].mean()))}
    row = lambda **k: {key: r4(pooled(many(later, **k, **({"fall": fall})))[0]) for key, _, fall, _c in TIDES}
    out["shapes"] = {s: row(shape=s) for s in SHAPES}
    out["others"] = {n: row(**k) for n, k in (("かたまって来る波（似る強さ0.9）", dict(keep=0.9)), ("10分後", dict(after=75, waves=750)), ("60分後", dict(after=450, waves=1125)), ("30分だけ見た線", dict(look=225, waves=450)), ("3時間見た線", dict(look=1350, waves=1575)),
                     ("波の平均20cm", dict(mean=20.0)), ("波の平均80cm", dict(mean=80.0)), ("4秒に1つの波", dict(per_hour=900, look=1350, after=450, waves=1800)), ("16秒に1つの波", dict(per_hour=225, look=337, after=113, waves=450)))}
    out["tide_speed"] = {str(int(v)): r4(pooled(many(later, fall=v))[0]) for v in (-50.0, -25.0, -10.0, 0.0, 10.0, 25.0, 50.0)}
    bad = 0
    for _, _n, fall, _c in TIDES:
        e = base_waves(np.random.default_rng([NO, 4]), 200, 900); a = later(e, fall=fall); z = reached(e, fall)
        for i in range(200): bad += one_by_one(z[i], 675) != (int(a[i, 0]), int(a[i, 1]))
    out["check_one_by_one"] = {"runs": 600, "different": int(bad)}
    names = {k: n for k, n, _, _c in TIDES}
    write(RES / "settings.csv", ["置き方", "止まった潮（%）", "1時間に25cm下がる潮（%）", "1時間に25cm上がる潮（%）"], [[n, d["still"], d["fall25"], d["rise25"]] for n, d in [(SHAPE_NAMES[s], out["shapes"][s]) for s in SHAPES] + list(out["others"].items())])
    write(RES / "by_place.csv", ["潮", "上から1番目（%）", "2番目（%）", "3番目（%）", "4番目（%）", "5番目（%）", "いちばん下（%）"], [[names[k]] + d["kept_by_place_from_top_pct"] + [d["bottom_kept_pct"]] for k, d in out["main"].items()])
    write(DATA / "runs_lines.csv", ["回"] + [names[k] + q for k in names for q in ("・今ある線", "・30分後にも残る線")], [[i + 1] + [int(v) for k in names for v in runs[k][i, :2]] for i in range(RUNS)])

    # ---- 図1：3つの潮の1回の浜 ----
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8), sharey=True); e = base_waves(np.random.default_rng([NO, 1]), 1000, 900)
    for ax, (key, name, fall, c) in zip(axes, TIDES):
        a = runs[key]; m = a.mean(0); far = np.abs(a[:1000, 0] - m[0]) + np.abs(a[:1000, 1] - m[1]); i = int(far.argmin()); z = reached(e, fall)[i]; t = np.arange(1, 901) * 8 / 60
        now = np.flatnonzero(remains(z[:675])); keep = remains(z); ax.scatter(t, z, s=4, color=LIGHT, lw=0, label="波の先")
        gone = [w for w in now if not keep[w]]; stay = [w for w in now if keep[w]]
        for n, w in enumerate(gone):
            end = 675 + int((z[675:] >= z[w]).argmax()); ax.plot([t[w], t[end]], [z[w], z[w]], color=GRAY, lw=1.4, label="30分のうちに消えた線" if n == 0 else None); ax.scatter(t[w], z[w], s=12, color=GRAY, zorder=3)
        for n, w in enumerate(stay): ax.plot([t[w], 120], [z[w], z[w]], color=c, lw=2, label="30分後にも残る線" if n == 0 else None); ax.scatter(t[w], z[w], s=18, color=c, zorder=4)
        ax.axvline(90, color=INK, lw=1, ls=":"); ax.text(89, 172, "今", ha="right", va="top", fontsize=9); ax.set_title(f"{name}\n今{len(now)}本 → 30分後にも{len(stay)}本", fontsize=11.5); ax.set_xlabel("見始めてからの時間（分）"); ax.set_ylim(-75, 175); ax.legend(fontsize=8, loc="lower left", framealpha=.95)
    axes[0].set_ylabel("波の先の高さ（cm）"); fig.suptitle("今ある線の数と残る数が、どちらも平均にいちばん近い回を選んだ", y=1.0, fontsize=11); fig.tight_layout(); save(fig, f"a{NO}_now_and_later.png", SRC)

    # ---- 図2：3つの形 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(3)
    for j, (key, name, _, c) in enumerate(TIDES):
        y = [out["shapes"][s][key] for s in SHAPES]; ax.bar(x + (j - 1) * .27, y, .25, color=c, label=name)
        for i, w in enumerate(y): ax.text(i + (j - 1) * .27, w + 1, f"{round_half_up(w, 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([SHAPE_NAMES[s] for s in SHAPES]); ax.set_ylabel("今ある線のうち、30分後にも残る線（%）"); ax.set_ylim(0, 74); ax.legend(fontsize=9, loc="upper right")
    ax.set_title("30分後にも残る線：波の高さの3つの形"); save(fig, f"a{NO}_shapes.png", SRC + "。4,000回の線を合わせた割合")

    # ---- 図3：上から何番目の線か ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(6)
    for j, (key, name, _, c) in enumerate(TIDES):
        d = out["main"][key]; y = d["kept_by_place_from_top_pct"] + [d["bottom_kept_pct"]]; ax.bar(x + (j - 1) * .27, y, .25, color=c, label=name)
        for i, w in enumerate(y): ax.text(i + (j - 1) * .27, w + 1.2, f"{round_half_up(w, 1)}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"上から{q}番目" for q in range(1, 6)] + ["いちばん下"]); ax.set_ylabel("30分後にも残る回（%）"); ax.set_ylim(0, 112); ax.legend(fontsize=9, loc="upper right")
    ax.set_title("30分後にも残るか：上から何番目の線かで分ける（右に長い形）"); save(fig, f"a{NO}_by_place.png", SRC + "。4,000回")
    finish(out, t0)


if __name__ == "__main__":
    main()
