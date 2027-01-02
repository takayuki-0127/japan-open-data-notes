"""3984 7日・10日おきに林へ行く人が、5割以上開いた日を1回も見ずに終わる年は何%ずつか"""
import csv, json
from common import *

r4 = lambda v: round_half_up(v, 4)
R = lambda *k: np.random.default_rng(list(k) if len(k) > 1 else k[0])
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"


def band(x, k=1.0):
    """平均と、±1.96×標準誤差"""
    x = np.asarray(x, float) * k
    return [r4(x.mean()), r4(1.96 * x.std(ddof=1) / len(x) ** 0.5)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def dump(no, obj):
    got = rounded(field_check())
    obj = {"no": no, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{no}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


def redo(f):
    """種を変えた5通りの、いちばん小さい値といちばん大きい値"""
    v = np.array([f(R(NO * 100 + i, 1)) for i in range(1, 6)])
    return {"low": [r4(x) for x in v.min(0)], "high": [r4(x) for x in v.max(0)]}


NO, GAPS = 3984, (7, 10)
SRC = f"作成者が置いた架空の林（記事{NO}、乱数の種 {NO}）"


def curves(rng, years, life=LIFE, step=STEP, **k):
    """年ごとの、開いた割合の動き（年, 時刻）"""
    return np.array([open_share(one_year(rng, **k), life, step) for _ in range(years)])


def miss(c, gap, line=GOOD, step=STEP, skip=0., rng=None, days=1):
    """gap 日おきに行く人が、見ごろを1回も見ない割合（年ごと）。始めに行く時刻は、間隔の中を刻みごとに全部試す"""
    g = c >= line; q = int(round(1 / step)); w = int(round(gap / step)); out = []
    for s in range(w):
        h = np.zeros(len(g), bool)
        for d in range(days):
            v = g[:, s + d * q::w]
            if skip: v = v & (rng.random(v.shape) >= skip)
            h |= v.any(1)
        out.append(~h)
    return np.mean(out, 0)


def share(v):
    return band(v, 100)


def walk(c, gap, rng, tries):
    """別の作り：年と始まりの時刻をでたらめに選び、行く日を1回ずつたどる"""
    lost = 0
    for _ in range(tries):
        s = c[rng.integers(len(c))]; i = rng.integers(int(gap / STEP)); seen = False
        while i < len(s):
            if s[i] >= GOOD: seen = True; break
            i += int(gap / STEP)
        lost += not seen
    return 100 * lost / tries


def main():
    c = curves(R(NO), 600); D = (c >= .5).sum(1) * STEP
    line = {}
    for l in (.4, .45, .5, .55, .6, .65):
        d = (c >= l).sum(1) * STEP; line[l] = {"days": band(d), "no_season_years_pct": r4(100 * (d == 0).mean()), **{f"every_{g}": {"missed_pct": share(miss(c, g, l)), "by_length_pct": r4(100 * np.maximum(1 - d / g, 0).mean())} for g in (5, 7, 10, 14)}}
    rd = redo(lambda r: [100 * miss(x, g).mean() for x in [curves(r, 600)] for g in GAPS])
    B = curves(R(398301, 9), 2000); big = {g: share(miss(B, g)) for g in GAPS}
    pieces = (np.diff(np.pad((c >= .5).astype(int), ((0, 0), (1, 0))), axis=1) == 1).sum(1)
    main_ = {g: {"missed_pct": share(miss(c, g)), "redo_low": rd["low"][j], "redo_high": rd["high"][j], "years_2000": big[g], "same_as_length_every_year": bool(np.allclose(miss(c, g), np.maximum(1 - D / g, 0)))} for j, g in enumerate(GAPS)}
    # 行き方を変える
    r = R(NO, 2); way = {}
    way["決まった日に必ず行く"] = [r4(100 * miss(c, g).mean()) for g in GAPS]
    q1 = [r4(100 * miss(c, g, skip=.1, rng=r).mean()) for g in (5, 7, 10)]; q3 = [r4(100 * miss(c, g, skip=.3, rng=r).mean()) for g in (5, 7, 10)]
    way["2日続けて行く"] = [r4(100 * miss(c, g, days=2).mean()) for g in GAPS]
    way["1割の回は行けない"], way["3割の回は行けない"] = q1[1:], q3[1:]
    r = R(NO, 5); e = c[np.repeat(np.arange(600), 40)][:, ::4]
    way["日を決めず1日ごとにでたらめ"] = [r4(100 * (~((e >= .5) & (r.random(e.shape) < 1 / g)).any(1)).mean()) for g in GAPS]
    # 見ごろの日数だけから計算で見込む値（行ける見込みが回ごとに別々なら、見ごろの中の回が全部だめな割合）
    m0 = np.maximum(1 - D / np.array(GAPS)[:, None], 0); whole = (e >= .5).sum(1)
    calc = {"決まった日に必ず行く": [r4(100 * v.mean()) for v in m0], "2日続けて行く": [r4(100 * np.maximum(1 - (D + 1) / g, 0).mean()) for g in GAPS],
            "1割の回は行けない": [r4(100 * (v + (1 - v) * .1).mean()) for v in m0], "3割の回は行けない": [r4(100 * (v + (1 - v) * .3).mean()) for v in m0],
            "日を決めず1日ごとにでたらめ": [r4(100 * ((1 - 1 / g) ** whole).mean()) for g in GAPS]}
    assert D.max() < min(GAPS)   # どの年も、見ごろの中に行く回は多くて1回
    same = {"7日おき（1回ずつ）": r4(100 * miss(c, 7).mean()), "14日おきに2日続けて": r4(100 * miss(c, 14, days=2).mean()), "10日おき（1回ずつ）": r4(100 * miss(c, 10).mean()), "20日おきに2日続けて": r4(100 * miss(c, 20, days=2).mean())}
    r = R(NO, 6); other = {}
    for l in (.55, .6): other[l] = {"いつもどおり": [r4(100 * miss(c, g, l).mean()) for g in GAPS], "2日続けて行く": [r4(100 * miss(c, g, l, days=2).mean()) for g in GAPS], "3割の回は行けない": [r4(100 * miss(c, g, l, skip=.3, rng=r).mean()) for g in GAPS]}
    # 置き方を変える
    var = {}
    for nm, k in (("木のずれ2日", dict(tree_sd=2.)), ("木のずれ4日", dict(tree_sd=4.)), ("木のずれ5日", dict(tree_sd=5.)), ("もつ日数6日", dict(life=6)), ("もつ日数8日", dict(life=8))):
        x = curves(R(NO, 3), 300, **k); has = (x >= .5).any(1); m = [miss(x, g) for g in GAPS]
        var[nm] = {"missed_pct": [r4(100 * v.mean()) for v in m], "no_season_years_pct": r4(100 * (~has).mean()), "missed_among_years_with_season_pct": [r4(100 * v[has].mean()) for v in m]}
    st = {s: [r4(100 * miss(x, g, step=s).mean()) for x in [curves(R(NO, 4), 300, step=s)] for g in GAPS] for s in (.5, .25, .125)}
    c20 = c[:20]; chk = {"walk_20000_pct": r4(walk(c20, 7, R(NO, 7), 20000)), "all_starts_pct": r4(100 * miss(c20, 7).mean())}
    dump(NO, {"main": main_, "days": {**dict(zip(("mean", "half_width"), band(D))), "min": r4(D.min()), "max": r4(D.max()), "sd": r4(D.std()), "years_in_one_piece_pct": r4(100 * (pieces == 1).mean())}, "by_line": line, "ways": way, "ways_from_days_only": calc, "skip_every_5": {"1割": q1[0], "3割": q3[0]}, "same_number_of_visits": same, "ways_other_lines": other, "variants": var, "time_step": st, "check": chk})
    write_csv(RES / "by_line.csv", ["線（%）", "見ごろの日数", "見ごろのない年（%）"] + [f"{g}日おきで見ない年（%）" for g in (5, 7, 10, 14)], [[round(100 * l), v["days"][0], v["no_season_years_pct"]] + [v[f"every_{g}"]["missed_pct"][0] for g in (5, 7, 10, 14)] for l, v in line.items()])
    write_csv(RES / "by_way.csv", ["線（%）", "行き方", "7日おき（%）", "10日おき（%）", "日数だけから、7日おき（%）", "日数だけから、10日おき（%）"], [[50, k, *v, *calc[k]] for k, v in way.items()] + [[round(100 * l), k, *v, "", ""] for l, o in other.items() for k, v in o.items()])
    write_csv(RES / "variants.csv", ["変えた決まり", "7日おきで見ない年（%）", "10日おきで見ない年（%）", "見ごろのない年（%）", "見ごろのある年だけ、7日おき（%）", "見ごろのある年だけ、10日おき（%）"], [[k, *v["missed_pct"], v["no_season_years_pct"], *v["missed_among_years_with_season_pct"]] for k, v in var.items()])
    write_csv(DATA / "days_and_missed_by_year.csv", ["年", "見ごろの日数", "7日おきで見ない割合（%）", "10日おきで見ない割合（%）"], [[y + 1, r4(D[y]), r4(100 * a), r4(100 * b)] for y, (a, b) in enumerate(zip(miss(c, 7), miss(c, 10)))])

    # 図1：1つの年に、行く日を重ねる
    t = times(); y = int(np.argmin(np.abs(D - np.median(D)) + np.abs(c.max(1) - c.max(1).mean()))); g = c[y] >= .5; on = t[g]
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, gap, ls in zip(axs, GAPS, ("-", "--")):
        ax.plot(t, 100 * c[y], color=BLUE, lw=2.6, ls=ls); ax.axhline(50, color=GRAY, ls=":"); ax.axvspan(on[0] - .125, on[-1] + .125, color=GREEN, alpha=.25, lw=0)
        a = on[0] - .25; v = np.arange(a - 5 * gap, 40, gap); v = v[(v > -16) & (v < 24)]; ax.vlines(v, 0, 86, color=INK, lw=1.4)
        b = on[0] + 2; u = np.arange(b - 5 * gap, 40, gap); u = u[(u > -16) & (u < 24)]; ax.plot(u, [93] * len(u), "v", color=INK, ms=8)
        ax.set_title(f"{gap}日おき：{'間隔が見ごろ' + t1(len(on) * STEP, 2) + '日よりわずかに長いだけ' if gap == 7 else '見ごろの前と後に行き、間がまるごと抜けやすい'}", fontsize=12); ax.set_ylim(0, 100); ax.set_xlim(-16, 24); ax.set_ylabel("開いている花（%）")
    axs[1].set_xlabel("その年の日から数えた日"); h = [plt.Line2D([], [], color=INK, lw=1.4), plt.Line2D([], [], color=INK, marker="v", ls=""), plt.Rectangle((0, 0), 1, 1, color=GREEN, alpha=.25)]
    axs[1].legend(h, ["1回も見ない人が行く日", "見られる人が行く日", "見ごろ（5割以上）"], frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.2)); fig.tight_layout()
    save(fig, f"a{NO}_visits_on_curve.png", SRC + f"。見ごろの日数が真ん中の年（{y + 1}年目）", y=-.05)

    # 図2：線を動かす
    xs = np.arange(40, 66); fig, ax = plt.subplots(figsize=(8.6, 4.7))
    for gap, ls in ((7, "-"), (10, "--")):
        v = [100 * miss(c, gap, p / 100).mean() for p in xs]; ax.plot(xs, v, color=BLUE, ls=ls, lw=2.6, label=f"{gap}日おき")
        for p, dx, dy in ((50, -.4, 4), (60, -.4, 4)): u = v[p - 40]; ax.plot(p, u, "o", color=BLUE, ms=7); ax.text(p + dx, u + dy, f"{t1(u)}%", ha="right", fontsize=11)
    ax.axvline(50, color=GRAY, ls=":"); ax.set_xlim(40, 65); ax.set_ylim(0, 100); ax.set_xlabel("見ごろと決める線（開いている花の%）"); ax.set_ylabel("見ごろを1回も見ない年（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("線を5割から6割に上げると、見ない年が大きく増える"); save(fig, f"a{NO}_missed_by_line.png", SRC + "。600年と、始めに行く時刻の全部の平均")

    # 図3：行き方
    fig, ax = plt.subplots(figsize=(9.4, 4.8)); ks = list(way); x = np.arange(len(ks))
    for i, (gap, st_) in enumerate(((7, dict(color=BLUE)), (10, dict(color="white", edgecolor=BLUE, hatch="//")))):
        v = [way[k][i] for k in ks]; ax.bar(x + (i - .5) * .38, v, .36, label=f"{gap}日おき", **st_)
        for k, u in enumerate(v): ax.text(k + (i - .5) * .38, u + 1, t1(u) if u >= .05 else f"{u:g}", ha="center", fontsize=10.5)
    ax.set_xticks(x); ax.set_xticklabels(["決まった日に\n必ず行く", "2日続けて\n行く", "1割の回は\n行けない", "3割の回は\n行けない", "日を決めず\nでたらめに行く"]); ax.set_ylim(0, 65); ax.set_ylabel("見ごろを1回も見ない年（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("同じ「7日おき」「10日おき」でも、行き方で見ない年は違う"); save(fig, f"a{NO}_ways.png", SRC + "。見ごろの線は5割。右端は1日ごとに7分の1・10分の1で行く")


if __name__ == "__main__":
    main()
