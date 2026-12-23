"""3563 1日1回同じ時刻の記録で、3.7日と見分けがつかなくなる周期と、それぞれが選ばれる割合（周期探し）

前半（見分けのつかない相手）は式で決まる。後半（前後10分の40回の記録で何%ずつ選ばれるか）は、共通の場（場の種3561）で数える。
この場面の乱数は引かない。
"""
import csv, json, time
from common import *

REMAKE = [356101, 356102, 356103, 356104, 356105]    # 場を作り直す5通りの種
LONG, FINE = trial_freq(329), trial_freq(1599, .001)    # 試す周期を1.5日からに絞る／刻みを半分にする


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def naive(t, y, found, runs=20):
    """別の作り：始めの20のまとまりを、周期1つずつ最小二乗の関数で当てはめ、選んだ周期が同じかを見る"""
    f, same = trial_freq(), 0
    for r in range(runs):
        left = [np.linalg.lstsq(np.stack([np.ones(t.shape[1]), np.cos(2 * np.pi * g * t[r]), np.sin(2 * np.pi * g * t[r])], 1), y[r], rcond=None)[1][0] for g in f]
        same += bool(abs(1 / f[int(np.argmin(left))] - found[r]) < 1e-9)
    return {"runs": runs, "same_period": int(same)}


def pc(v, nd=1):
    return f"{round_half_up(v, nd):.{nd}f}%"


def bars(ax, x, v, width=.6, up=1.5, nd=1, size=10, **kw):
    """幅の線と数字を付けた棒"""
    ax.bar(x, [i[0] for i in v], width, **kw)
    ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in zip(x, v):
        ax.text(i, t[2] + up, pc(t[0], nd), ha="center", fontsize=size)

SRC = "出典：作成者が置いた架空の記録（乱数の種 3561）"


def nightly(d, n=RECORDS, minutes=NIGHT_MIN, every=1):
    """every 日おきの記録。ずれは、おく日数にかかわらず前後 minutes 分"""
    return every * times_nightly(d, n, 0) + (2 * d["shift"][:, :n] - 1) * minutes / 1440


def share(d, t, period=PERIOD, amp=AMP, freq=None, every=1):
    """本当の周期・見分けのつかない相手・ほかが、選ばれた割合"""
    p = search(t, values(t, d, period, amp), freq)[0]; group = [period] + look_alikes(period, every); hit = [near(p, q) for q in group]
    return {"periods": group, "share": [pct_band(h) for h in hit], "other": pct_band(~np.any(hit, 0))}


def order(d, t, period=PERIOD):
    """本当の周期の合い具合が、2つの相手とくらべて まん中・いちばん大きい・いちばん小さい になった割合と、開き"""
    f = trial_freq(); grid = [f[np.abs(f - 1 / q).argmin()] for q in [period] + look_alikes(period)]    # いちばん近い、試す周期
    y = values(t, d, period); o, a, b = (scan(t, y, np.array([g]))[0] for g in grid); lo, hi = np.minimum(a, b), np.maximum(a, b)
    return {"middle": pct_band((o > lo) & (o < hi)), "largest": pct_band(o > hi), "smallest": pct_band(o < lo),
            "gap_of_two_median": float(np.median(hi - lo)), "off_from_mean_median": float(np.median(np.abs(o - (a + b) / 2)))}


def main():
    t0 = time.time(); out = {"field_check": check()}; d = draws(); t = nightly(d); tr = times_random(d)
    assert np.allclose(t, times_nightly(d), atol=1e-12)
    out["formula"] = {str(p): look_alikes(p) for p in (3.7, 1.9, 2.3, 7.3, 12.7)}; out["formula_every_2_nights"] = look_alikes(PERIOD, 2.0)
    out["main"] = share(d, times_nightly(d)); out["random"] = share(d, tr); out["one_minute"] = share(d, nightly(d, minutes=1))
    m = out["main"]["share"]; p0 = search(times_nightly(d), values(times_nightly(d), d))[0]; al = look_alikes()
    out["two_partners"] = {"diff_0p79_minus_1p37": diff_band(near(p0, al[1]), near(p0, al[0])), "sum": pct_band(near(p0, al[0]) | near(p0, al[1]))}
    t_ex = times_nightly(d, minutes=0); g_ex = 1 / search(t_ex, values(t_ex, d))[0]; f = trial_freq(); away = lambda x: np.abs(x - np.round(x))
    tie = np.abs(away(f)[None] - away(g_ex)[:, None]) < 1e-7    # いちばん合う周期と同点になる周期。この中からでたらめに選ぶ見込みを出す
    ex = [(tie * near(1 / f, q)).sum(1) / tie.sum(1) for q in [PERIOD] + al]
    fits = np.stack([scan(t_ex, values(t_ex, d), np.array([1 / q]))[0] for q in [PERIOD] + al], 1)
    out["exact"] = {"share": [pct_band(v) for v in ex], "other": pct_band(1 - sum(ex)), "largest_gap_of_three_fits": float(np.ptp(fits, 1).max())}
    out["order"] = {"10": order(d, t), "1": order(d, nightly(d, minutes=1))}
    out["records"] = [dict(records=n, **share(d, times_nightly(d, n))) for n in (20, 40, 60, 100)]
    out["periods"] = [dict(period=p, **share(d, t, period=p)) for p in (1.9, 2.3, 7.3, 12.7)]
    out["every_2_nights"] = share(d, nightly(d, every=2), every=2.0)
    out["cases"] = [dict(name="振れ0.7", **share(d, t, amp=.7)), dict(name="振れ1.5", **share(d, t, amp=1.5)), dict(name="試す周期の刻みを半分", **share(d, t, freq=FINE)), dict(name="前後1分", **out["one_minute"])]
    rows = []
    for s in REMAKE:
        e = draws(s); te = times_nightly(e); r = share(e, te); o = order(e, te)
        rows.append(dict(seed=s, true=r["share"][0][0], p1p37=r["share"][1][0], p0p79=r["share"][2][0], other=r["other"][0], middle=o["middle"][0]))
    out["remake"] = rows; out["remake_span"] = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}
    out["naive_night"] = naive(t, values(t, d), p0)

    # 1つ目の記録の合い具合を、試す周期ごとに
    y1, yr = values(t[:1], d_one(d))[0], values(tr[:1], d_one(d))[0]
    curve = np.stack([[scan(a[:1], b[None], np.array([g]))[0][0] for g in f] for a, b in ((t, y1), (tr, yr))]); out["run1"] = {"found_night": float(1 / f[curve[0].argmax()]), "found_random": float(1 / f[curve[1].argmax()]),
        "fit_night": [float(scan(t[:1], y1[None], np.array([1 / q]))[0][0]) for q in [PERIOD] + al], "fit_random": [float(scan(tr[:1], yr[None], np.array([1 / q]))[0][0]) for q in [PERIOD] + al]}
    dump(RES / "a3563_main.json", out)

    long = lambda name, r: [dict(name=name, period=round_half_up(q, 4), share=v[0], low=v[1], high=v[2]) for q, v in zip(r["periods"], r["share"])] + [dict(name=name, period="ほか", share=r["other"][0], low=r["other"][1], high=r["other"][2])]
    write_csv(RES / "shares.csv", long("主な置き方（毎晩40回・前後10分）", out["main"]) + long("ばらばら40回", out["random"]) + long("毎晩40回・ちょうど同じ時刻（同点からでたらめに選ぶ）", dict(out["exact"], periods=out["main"]["periods"])) + sum([long(f"毎晩{r['records']}回", r) for r in out["records"]], [])
              + sum([long(f"本当の周期{r['period']}日", r) for r in out["periods"]], []) + long("1晩おき（200日）", out["every_2_nights"]) + sum([long(r["name"], r) for r in out["cases"]], []))
    write_csv(RES / "remake.csv", rows)
    write_csv(DATA / "run1_fit.csv", [dict(times_per_day=float(g), period=float(1 / g), fit_night=float(a), fit_random=float(b)) for g, a, b in zip(f, curve[0], curve[1])])

    # 図1：1つ目の記録の合い具合
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True, sharey=True); mark = [1 / PERIOD] + [1 / q for q in al]
    for ax, c, v, lab in ((axes[0], ORANGE, curve[0], "毎晩同じ時刻（前後10分）の40回"), (axes[1], BLUE, curve[1], "ばらばらの時刻の40回")):
        ax.plot(f, v, color=c, lw=1.3, label=lab)
        for i, g in enumerate(mark):
            ax.axvline(g, color=INK, ls=":", lw=1.2, label="3.7日と、見分けのつかない相手" if i == 0 else None)
            ax.text(g + .008, .655, f"{round_half_up(1 / g, 4 if i else 1)}日", fontsize=9.5)
        j = int(v.argmax()); ax.plot(f[j], v[j], "v", color=c, mec=INK, ms=9, label=f"いちばん合った周期（{round_half_up(1 / f[j], 2)}日）"); ax.set_ylabel("合い具合"); ax.set_ylim(0, .72); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(.995, 1))
    axes[1].set_xlabel("試す周期の、1日あたりのくり返しの回数（右ほど短い周期）"); fig.suptitle("毎晩の記録では、同じ形の山が3か所に並ぶ（1つ目のまとまり、1回だけの例）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3563_run1_fit.png", SRC)

    # 図2：何が選ばれたか
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); x = np.arange(4); lab = ["3.7日\n（本当の周期）", f"{round_half_up(al[0], 4)}日", f"{round_half_up(al[1], 4)}日", "ほか"]
    bars(ax, x - .2, out["main"]["share"] + [out["main"]["other"]], .38, color=ORANGE, label="毎晩同じ時刻（前後10分）"); bars(ax, x + .2, out["random"]["share"] + [out["random"]["other"]], .38, color=BLUE, label="ばらばらの時刻")
    for i, v in enumerate(out["exact"]["share"] + [out["exact"]["other"]]):
        ax.hlines(v[0], i - .42, i + .02, color=INK, ls=":", lw=1.6, label="毎晩ちょうど同じ時刻で、同点からでたらめに選ぶとき" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 100); ax.set_ylabel("選ばれた割合（%）"); ax.set_xlabel("選ばれた周期（2%以内）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("前後10分の毎晩の記録で選ばれるのは、3.7日ではなく相手の2つ（40回）", fontsize=12); save(fig, "a3563_shares.png", SRC + "。4,000通り。細い線は幅", y=-.06)

    # 図3：回数
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); hat = ["", "//", "..", "xx"]
    for k, r in enumerate(out["records"]):
        v = [i[0] for i in r["share"]] + [r["other"][0]]; ax.bar(x + (k - 1.5) * .2, v, .19, color="white" if k != 1 else ORANGE, edgecolor=ORANGE, hatch=hat[k] if k != 1 else "", label=f"{r['records']}回")
        for i, z in zip(x, v):
            ax.text(i + (k - 1.5) * .2, z + 1, f"{round_half_up(z, 1)}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 62); ax.set_ylabel("選ばれた割合（%）"); ax.set_xlabel("選ばれた周期（2%以内）"); ax.legend(frameon=False, fontsize=9.5, title="毎晩の記録の回数", loc="upper left", ncol=2)
    ax.set_title("回数を増やすと「ほか」は消えるが、3.7日は1割に届かない（毎晩、前後10分）", fontsize=12); save(fig, "a3563_by_records.png", SRC + "。4,000通り", y=-.06)

    # 図4：本当の周期を変える・1晩おき
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True); P = {r["period"]: r for r in out["periods"]}
    for ax, r, name in zip(axes, (P[2.3], P[7.3], out["every_2_nights"]), ("本当の周期2.3日、毎晩", "本当の周期7.3日、毎晩", "本当の周期3.7日、1晩おき（200日）")):
        o = np.argsort(r["periods"])[::-1]; q = [r["periods"][i] for i in o]; v = [r["share"][i] for i in o]; xx = np.arange(len(q))
        bars(ax, xx, v, .62, up=1.2, size=9, color=ORANGE, label="毎晩同じ時刻（前後10分）"); ax.set_xticks(xx); ax.set_xticklabels([f"{round_half_up(i, 2):g}" + ("\n（本当）" if j == 0 else "") for i, j in zip(q, o)], fontsize=8.5)
        ax.set_title(name, fontsize=11); ax.set_xlabel("選ばれた周期（日）"); ax.set_ylim(0, 60)
    axes[0].set_ylabel("選ばれた割合（%）"); axes[1].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("ほかの置き方でも、本当の周期はあまり選ばれない（40回、「ほか」は省いた）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3563_other_periods.png", SRC + "。4,000通り。細い線は幅")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), out["naive_night"])


def d_one(d):
    """1つ目のまとまりだけの乱数"""
    return {k: v[:1] for k, v in d.items()}


if __name__ == "__main__":
    main()
