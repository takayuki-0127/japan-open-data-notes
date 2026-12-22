"""2872 求められたらヒントを出す決まりと、10分詰まったら出す決まりとで、1組が使うヒントの回数の平均と全部解ける割合はどれだけ違うのか？

共通の場（場の種2865）。求めるまでの時間は組ごとに1つ、8×exp(0.5g) 分。g は記事の番号の乱数 [2872, 4]。
"""
import csv
import json
from common import *

R6 = lambda v: [round_half_up(x, 6) for x in v]
PC = lambda x: R6(100 * z for z in mean_band(per_run(x)))                       # 割合（%）と幅
MB = lambda x: R6(mean_band(per_run(x)))                                        # 平均と幅
DF = lambda a, b: R6(100 * z for z in mean_band(per_run(a) - per_run(b)))       # 割合の差（ポイント）と幅
DM = lambda a, b: R6(mean_band(per_run(a) - per_run(b)))                        # 平均の差と幅
REMAKE = (286501, 286502, 286503, 286504, 286505)                               # 場を作り直す種（5通り）


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def fmt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def check_field():
    got = field_check()
    assert got == FIELD_EXPECTED, got
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2872）。1,000組×500回、謎8つ・平均6分・9割・60分、ヒントの後は平均3分"
MEDS, SDS, CAPS = (6., 8., 10., 12.), (0., .25, .5, .8), (1, 2, 3, 4, 5, None)


def result(T, S, H, at, cap):
    r = play(T, S, H, at, cap); return r["hinted"].sum(1), all_done(r), r["short"]


def compare(a, b):
    return {"ask_hints": MB(a[0]), "ask_all": PC(a[1]), "timer_hints": MB(b[0]), "timer_all": PC(b[1]), "diff_hints": DM(a[0], b[0]), "diff_all": DF(a[1], b[1]),
            "ask_short": PC(a[2]), "timer_short": PC(b[2])}


def main():
    out = {"field_check": check_field()}
    F = make_field(); T, S, H = own_time(F), can_solve(F), hint_time(F); del F
    g = np.random.default_rng([2872, 4]).standard_normal(len(T)); wait = lambda med, sd: med * np.exp(sd * g)
    timer = {c: result(T, S, H, HINT_AT, c) for c in CAPS}
    W = wait(8., .5); a, b = result(T, S, H, W, 3), timer[3]; out["main"] = compare(a, b)
    dh, da = per_run(a[0]) - per_run(b[0]), 100 * (per_run(a[1]) - per_run(b[1]))
    out["one_run_10_90"] = {"diff_hints": R6(q_inv(dh, z) for z in (.1, .9)), "diff_all": R6(q_inv(da, z) for z in (.1, .9)), "runs_ask_higher": int((da > 0).sum()), "runs_same": int((da == 0).sum())}
    c = [float(q_inv(W, z)) for z in (.25, .5, .75)]; k = np.searchsorted(c, W, side="left"); out["wait"] = {"quartiles": R6(c), "mean": R6([W.mean()])[0], "over_10min_pct": R6([100 * (W > 10).mean()])[0]}
    qs = [{"quarter": i + 1, "teams": int((k == i).sum()), "ask_hints": float(a[0][k == i].mean()), "ask_all_pct": 100 * float(a[1][k == i].mean()), "ask_short_pct": 100 * float(a[2][k == i].mean()),
           "timer_all_pct": 100 * float(b[1][k == i].mean())} for i in range(4)]
    out["by_wait_quarter"] = [{x: R6([y])[0] if isinstance(y, float) else y for x, y in r.items()} for r in qs]; wcsv(RES / "by_wait_quarter.csv", qs)
    wcsv(DATA / "runs_compare.csv", [{"run": i + 1, "ask_hints": int(x), "timer_hints": int(y), "ask_all": int(z), "timer_all": int(v)} for i, (x, y, z, v) in enumerate(zip(*[np.rint(per_run(q) * TEAMS) for q in (a[0], b[0], a[1], b[1])]))])
    out["by_cap"] = [{"cap": "なし" if c is None else c, **compare(result(T, S, H, W, c), timer[c])} for c in CAPS]
    out["grid"] = [{"cap": "なし" if c is None else c, "median_min": m, "spread": s, **compare(result(T, S, H, wait(m, s), c), timer[c])} for c in (3, None) for m in MEDS for s in SDS]
    same = [r for r in out["grid"] if r["median_min"] == 10 and r["spread"] == 0]; assert all(r["diff_all"] == [0, 0, 0] and r["diff_hints"] == [0, 0, 0] for r in same)
    flat = lambda r, ks: {**{k: r[k] for k in ks}, **{f"{k}_{e}": x for k in ("ask_hints", "ask_all", "timer_hints", "timer_all", "diff_hints", "diff_all") for e, x in zip(("mean", "low", "high"), r[k])}}
    wcsv(RES / "grid.csv", [flat(r, ("cap", "median_min", "spread")) for r in out["grid"]]); wcsv(RES / "by_cap.csv", [flat(r, ("cap",)) for r in out["by_cap"]])
    del T, S, H, W, a, b, timer
    out["remake"] = {}
    for sd in REMAKE:
        G = make_field(sd); T, S, H = own_time(G), can_solve(G), hint_time(G); del G; z = np.random.default_rng([sd, 4]).standard_normal(len(T)); o = {}
        for name, s, c in (("main", .5, 3), ("spread_0.25", .25, 3), ("no_cap", .5, None)):
            r = compare(result(T, S, H, 8 * np.exp(s * z), c), result(T, S, H, HINT_AT, c)); o[name] = {k: r[k] for k in ("diff_hints", "diff_all")}
        out["remake"][str(sd)] = o
    finish("a2872_main.json", out); m = out["main"]

    # 図1：主な比べ
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, v, yl, tt, u, top in ((axes[0], [m["ask_hints"][0], m["timer_hints"][0]], "1組が使ったヒントの回数の平均", "使う回数は多い", "回", 2.3), (axes[1], [m["ask_all"][0], m["timer_all"][0]], "全部解けた組の割合（%）", "全部解ける割合は低い", "%", 90)):
        ax.bar([0, 1], v, color=[ORANGE, BLUE], width=.55); ax.set_xticks([0, 1]); ax.set_xticklabels(["求められたら出す", "10分詰まったら出す"]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt)
        for i, z in enumerate(v): ax.text(i, z + top * .02, fmt(z) + u, ha="center")
    fig.suptitle("上限3つ・求めるまでの時間の真ん中8分・ばらつき0.5の場合", fontsize=12); fig.tight_layout(); save(fig, "a2872_main.png", SRC)

    # 図2：上限とばらつきで向きが逆になる
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); cs = (GREEN, BLUE, ORANGE, GRAY)
    for ax, c, tt in zip(axes, (3, "なし"), ("上限3つ", "上限なし")):
        for i, s in enumerate(SDS):
            ax.plot(MEDS, [r["diff_all"][0] for r in out["grid"] if r["cap"] == c and r["spread"] == s], marker="os^D"[i], color=cs[i], label=f"ばらつき{s:g}")
        ax.axhline(0, color=INK, lw=.8); ax.set_xticks(MEDS); ax.set_xlabel("求めるまでの時間の真ん中（分）"); ax.set_title(tt)
    axes[0].set_ylabel("全部解ける割合の差（ポイント）\n上：求められたらの方が高い", linespacing=1.5); axes[1].legend(frameon=False, fontsize=9); fig.tight_layout(); save(fig, "a2872_direction.png", SRC)

    # 図3：求める早さで4つに分ける
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2)); q = out["by_wait_quarter"]; c = out["wait"]["quartiles"]; lab = [f"{fmt(c[0], 1)}分以下", f"〜{fmt(c[1], 1)}分", f"〜{fmt(c[2], 1)}分", f"{fmt(c[2], 1)}分より後"]
    for ax, k, yl, top, u in ((axes[0], "ask_hints", "1組が使ったヒントの回数の平均", 3.4, ""), (axes[1], "ask_all_pct", "全部解けた組の割合（%）", 100, "%")):
        v = [r[k] for r in q]; ax.bar(range(4), v, color=ORANGE, width=.6); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_xlabel("その組が求めるまでの時間")
        for i, z in enumerate(v): ax.text(i, z / 2, fmt(z) + u, ha="center", va="center", color="white", fontsize=11)
    axes[1].axhline(m["timer_all"][0], color=BLUE, ls="--", lw=1.2); axes[1].text(3.45, m["timer_all"][0] + 8, "点線：10分で出す " + fmt(m["timer_all"][0]) + "%", ha="right", color=BLUE, fontsize=9)
    fig.suptitle("求めるのが早い組はヒントを多く使い、遅い組は少ししか使わない（上限3つ）", fontsize=12); fig.tight_layout(); save(fig, "a2872_by_wait.png", SRC)


if __name__ == "__main__":
    main()
