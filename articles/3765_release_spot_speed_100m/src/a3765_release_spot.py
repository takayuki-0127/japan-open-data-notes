"""3765 100m先まで葉を流すとき、放す所（真ん中・岸から30cm・でたらめ）で、葉の速さは川の表の速さの平均の何%になるか

共通の場（場の種3765）の、3つの放し方の葉をそのまま使う。場面だけの乱数は引かない。
葉の速さは「100m÷着くまでの時間の平均」。1枚ごとの速さの平均・時間の真ん中の値から出した速さも並べる。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, FIELD_EXPECTED, RELEASES, MARKS, LEAVES, speed_pct, mean_flow, band, follow,
                    starts, flow, by_length, long_run, round_half_up, RES, DATA, FIELD_SEED, WIDTH, EDGE,
                    save, BLUE, ORANGE, GREEN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の小川と葉（乱数の種 3765）"
NAME = {"center": "真ん中", "bank": "岸から30cm", "random": "でたらめな所"}
COL = {"center": BLUE, "bank": ORANGE, "random": GREEN}
LAB = {"center": "真ん中から放す", "bank": "岸から30cmで放す", "random": "でたらめな所から放す"}
I100 = MARKS.index(100)


# ---- 決まりを変えた場・作り直し・刻み ----
RULES = [("ゆれ半分", dict(sway=0.045)), ("ゆれ2倍", dict(sway=0.18)), ("真ん中が平らな流れ", dict(shape=4)),
         ("止まる割合2倍", dict(catch=0.04)), ("止まる時間2倍", dict(rest=120.0)), ("止まらない", dict(catch=0.0))]


def b4(stat, n):
    """値と、散らばりの幅（下・上）。小数4桁に四捨五入"""
    return [round_half_up(v, 4) for v in band(stat, n)]


def r4(v):
    return round_half_up(v, 4)


def d1(v, nd=1):
    """図の数字：四捨五入して書く"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as fh:
        assert {len(r) for r in csv.reader(fh)} == {len(head)}, path


def check(got):
    g = rounded(got)
    out = {"expected": FIELD_EXPECTED, "got": g, "all_equal": g == FIELD_EXPECTED}
    assert out["all_equal"]
    return out


def err(ax, x, v, **kw):
    """幅の細い線（INK）"""
    ax.errorbar(x, v[0], yerr=[[max(v[0] - v[1], 0)], [max(v[2] - v[0], 0)]], color=INK, lw=0.9, capsize=2.5, fmt="none", zorder=5, **kw)


def three_ways(t, shape, length=100):
    """速さの3つの読み方（川の表の速さの平均の%）"""
    mu = mean_flow(shape)
    return [b4(lambda s: speed_pct(t[s], length, shape), LEAVES),
            b4(lambda s: 100 * (length / t[s]).mean() / mu, LEAVES),
            b4(lambda s: 100 * length / np.median(t[s]) / mu, LEAVES)]


def calc(kind, length, **kw):
    """乱数を使わない別の計算の、葉の速さ（%）"""
    return r4(speed_pct(by_length(kind, [length], **kw)[0]["time"], length, kw.get("shape", 2)))


def one(seed=FIELD_SEED, **kw):
    f = field(seed, **kw)
    return f, {k: three_ways(f[k]["time"][I100], kw.get("shape", 2)) for k in RELEASES}


def main():
    t0 = time.time()
    f, m = one()
    out = {"field_check": check(field_check(f)),
           "main": {k: {"speed_pct": m[k][0], "leaf_by_leaf_pct": m[k][1], "median_time_pct": m[k][2], "calc_pct": calc(k, 100)}
                    for k in RELEASES},
           "long_run_limit_pct": r4(100 * long_run())}
    tm = {}
    for k in RELEASES:
        t = f[k]["time"][I100]
        tm[k] = {"mean": r4(t.mean()), "median": r4(np.median(t)), "p10": r4(np.quantile(t, 0.1, method="inverted_cdf")),
                 "p90": r4(np.quantile(t, 0.9, method="inverted_cdf")), "caught_pct": r4(100 * f[k]["caught"][I100].mean()),
                 "slower_than_mean_flow_pct": r4(100 * (t > 100 / mean_flow()).mean())}
    out["time_100m_sec"] = tm
    by_len = [[NAME[k], L, *b4(lambda s: speed_pct(f[k]["time"][i, s], L), LEAVES), calc(k, L)]
              for k in RELEASES for i, L in enumerate(MARKS)]
    write_csv(RES / "by_length.csv", ["release", "length_m", "speed_pct", "band_low", "band_high", "calc_pct"], by_len)
    write_csv(RES / "by_length_three_ways.csv", ["release", "length_m", "speed_pct", "leaf_by_leaf_pct", "median_time_pct"],
              [[NAME[k], L, *(v[0] for v in three_ways(f[k]["time"][i], 2, L))] for k in RELEASES for i, L in enumerate(MARKS)])
    spots = [[d, r4(100 * flow(-2 + d) / mean_flow()), calc(-2 + d, 100)] for d in (0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0)]
    write_csv(RES / "by_distance_from_bank.csv", ["from_bank_m", "flow_there_pct", "calc_speed_pct"], spots)
    print("main", round(time.time() - t0, 1), flush=True)

    rows = [["主な場", NAME[k], *m[k][0], out["main"][k]["calc_pct"], m[k][1][0], m[k][2][0]] for k in RELEASES]
    lim = {"主な場": r4(100 * long_run())}
    for nm, kw in RULES + [("刻み0.5秒", dict(dt=0.5)), ("刻み0.125秒", dict(dt=0.125))]:
        _, r = one(**kw)
        ck = {a: b for a, b in kw.items() if a != "dt"}
        rows += [[nm, NAME[k], *r[k][0], calc(k, 100, **ck), r[k][1][0], r[k][2][0]] for k in RELEASES]
        lim[nm] = r4(100 * long_run(**{a: b for a, b in ck.items() if a != "sway"}))
        print(nm, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "rules.csv", ["rule", "release", "speed_pct", "band_low", "band_high", "calc_pct", "leaf_by_leaf_pct", "median_time_pct"], rows)
    out["long_run_limit_by_rule_pct"] = lim
    re = []
    for i in range(1, 6):
        _, r = one(376500 + i)
        re += [[376500 + i, NAME[k], *(r[k][w][0] for w in range(3))] for k in RELEASES]
        print("remake", i, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "remake.csv", ["seed", "release", "speed_pct", "leaf_by_leaf_pct", "median_time_pct"], re)
    out["remake_range"] = {k: {w: [min(x[c] for x in re if x[1] == NAME[k]), max(x[c] for x in re if x[1] == NAME[k])]
                               for c, w in ((2, "speed_pct"), (3, "leaf_by_leaf_pct"), (4, "median_time_pct"))} for k in RELEASES}

    # ---- 図1：3つの読み方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for j, k in enumerate(RELEASES):
        x = np.arange(3) + (j - 1) * 0.27
        ax.bar(x, [v[0] for v in m[k]], 0.25, color=COL[k], label=LAB[k])
        for xi, v in zip(x, m[k]):
            err(ax, xi, v); ax.text(xi, v[2] + 2, f"{d1(v[0])}", ha="center", fontsize=9, zorder=6,
                                        bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axhline(100, color=INK, ls=":", lw=1.2, zorder=1, label="川の表の速さの平均（毎秒0.4333m）")
    ax.set_xticks(range(3)); ax.set_xticklabels(["100m÷時間の平均\n（葉の速さ）", "1枚ごとの速さの平均", "100m÷時間の真ん中の値"])
    ax.set_ylim(0, 165); ax.set_ylabel("川の表の速さの平均に対する割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_title("100m先までの速さは、放す所と読み方で変わる")
    save(fig, "a3765_three_ways.png", SRC + "。放し方ごとに2万枚。細い線は散らばりの幅")

    # ---- 図2：始めの3枚の道すじ ----
    paths, prow = {}, []
    for j, k in enumerate(RELEASES, 1):
        x, y, h = follow(starts(k), [FIELD_SEED, j], 480, 2)
        paths[k] = (x[:, :3].copy(), y[:, :3].copy(), h[:, :3].copy())
        prow += [[NAME[k], w + 1, 2 * s, r4(x[s, w]), r4(y[s, w]), int(h[s, w])] for w in range(3) for s in range(len(x)) if x[s, w] <= 101]
        del x, y, h
    write_csv(DATA / "first_three_leaves.csv", ["release", "leaf", "second", "forward_m", "side_m", "held"], prow)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.4), sharex=True)
    for ax, k in zip(axes, RELEASES):
        yy = np.linspace(-2, 2, 81)
        ax.fill_betweenx(yy, 0, 18 * flow(yy) / 0.6, color=LIGHT, alpha=0.55, lw=0, label="流れの速さの形")
        for s in (-1, 1):
            ax.fill_between([0, 100], s * 2, s * (2 - EDGE), facecolor="none", edgecolor=GRAY, hatch="////", lw=0,
                            label="止まることのある帯" if s > 0 else None)
        for w, ls in enumerate(("-", "--", ":")):
            x, y, h = (q[:, w] for q in paths[k])
            ax.plot(x, y, color=COL[k], ls=ls, lw=1.4, label=f"{w + 1}枚目 {f[k]['time'][I100, w]:.0f}秒")
            st = np.nonzero(h & ~np.r_[False, h[:-1]])[0]
            ax.plot(x[st], y[st], "o", color=INK, ms=4, zorder=6)
        ax.set_xlim(0, 100); ax.set_ylim(-2, 2); ax.set_ylabel("横の所（m）")
        ax.set_title(f"{LAB[k]}（2万枚の平均は{d1(f[k]['time'][I100].mean(), 0)}秒）", fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    axes[-1].set_xlabel("進んだ長さ（m）")
    save(fig, "a3765_paths.png", SRC + "。番号の始めの3枚ずつ（よく見える葉を選んでいない）。黒い点は止まった所、秒は100mに着くまで", y=0.03)

    # ---- 図3：決まりを変える ----
    labs = ["主な場"] + [n for n, _ in RULES] + ["刻み0.5秒", "刻み0.125秒"]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    for k in RELEASES:
        v = [r for r in rows if r[1] == NAME[k]]
        ax.plot(range(len(labs)), [r[2] for r in v], "o", color=COL[k], ms=5, label=LAB[k])
        ax.plot([0], [v[0][2]], "o", color=COL[k], ms=10)
        for i, r in enumerate(v):
            ax.text(i + 0.12, r[2], f"{d1(r[2])}", fontsize=8, va="center")
    ax.axhline(100, color=INK, ls=":", lw=1.2, label="川の表の速さの平均")
    ax.set_xlim(-0.4, len(labs) - 0.3); ax.set_ylim(0, 160)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels([s.replace("真ん中が平らな流れ", "真ん中が\n平らな流れ").replace("止まる割合", "止まる割合\n").replace("止まる時間", "止まる時間\n").replace("刻み", "刻み\n") for s in labs], fontsize=9)
    ax.set_ylabel("100m÷時間の平均で読んだ速さ（%）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_title("100m÷時間の平均では、ゆれ2倍だと真ん中から放した葉も川の平均より遅い")
    save(fig, "a3765_rules.png", SRC + "。大きい点が主な場。1か所だけ決まりを変えた")

    (RES / "a3765_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
