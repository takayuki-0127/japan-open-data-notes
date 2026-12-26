"""3766 真ん中から放した葉と岸の近くから放した葉の速さの差は、25m・100m・400mで何倍か

共通の場（場の種3765）の、真ん中・岸から30cm の葉をそのまま使う。場面だけの乱数は引かない。
何倍か＝真ん中の葉の速さ÷岸の近くの葉の速さ（同じ長さなので、着くまでの時間の平均の逆向きの比と同じ）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, FIELD_EXPECTED, MARKS, LEAVES, speed_pct, band, flow, by_length, long_run,
                    round_half_up, RES, DATA, FIELD_SEED, save, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の小川と葉（乱数の種 3765）"
CALC_AT = (5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200)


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


def ratios(f):
    """長さごとの、真ん中÷岸の近く（倍）・着く時間の平均の差（秒）・1枚ごとの速さの平均の比（倍）・時間の真ん中の値で割った速さの比（倍）"""
    c, b = f["center"]["time"], f["bank"]["time"]
    return ([b4(lambda s: b[i, s].mean() / c[i, s].mean(), LEAVES) for i in range(len(MARKS))],
            [b4(lambda s: b[i, s].mean() - c[i, s].mean(), LEAVES) for i in range(len(MARKS))],
            [b4(lambda s: (1 / c[i, s]).mean() / (1 / b[i, s]).mean(), LEAVES) for i in range(len(MARKS))],
            [b4(lambda s: np.median(b[i, s]) / np.median(c[i, s]), LEAVES) for i in range(len(MARKS))])


def calc(lengths, **kw):
    """乱数を使わない別の計算：着く時間の平均（真ん中・岸の近く）"""
    c, b = (np.array([r["time"] for r in by_length(k, lengths, **kw)]) for k in ("center", "bank"))
    return c, b


def main():
    t0 = time.time()
    f = field()
    ra, gap, lf, md = ratios(f)
    c, b = f["center"]["time"], f["bank"]["time"]
    cc, cb = calc(MARKS)
    rows = []
    for i, L in enumerate(MARKS):
        sc, sb = (b4(lambda s: speed_pct(t[i, s], L), LEAVES) for t in (c, b))
        rows.append([L, *ra[i], r4(cb[i] / cc[i]), *sc, *sb, r4(c[i].mean()), r4(b[i].mean()), *gap[i], *lf[i], *md[i], r4(np.median(b[i]) - np.median(c[i])),
                     r4(100 * f["center"]["caught"][i].mean()), r4(100 * f["bank"]["caught"][i].mean())])
    head = ["length_m", "ratio", "ratio_low", "ratio_high", "calc_ratio", "center_speed_pct", "center_low", "center_high",
            "bank_speed_pct", "bank_low", "bank_high", "center_mean_sec", "bank_mean_sec", "gap_sec", "gap_low", "gap_high",
            "leaf_by_leaf_ratio", "leaf_by_leaf_low", "leaf_by_leaf_high", "median_time_ratio", "median_time_low", "median_time_high",
            "median_gap_sec", "center_caught_pct", "bank_caught_pct"]
    write_csv(RES / "by_length.csv", head, rows)
    lc, lb = calc(CALC_AT)
    curve = [[L, r4(lb[i] / lc[i]), r4(speed_pct(lc[i], L)), r4(speed_pct(lb[i], L)), r4(lb[i] - lc[i])] for i, L in enumerate(CALC_AT)]
    write_csv(DATA / "calc_curve.csv", ["length_m", "calc_ratio", "calc_center_pct", "calc_bank_pct", "calc_gap_sec"], curve)
    out = {"field_check": check(field_check(f)), "main": {f"{r[0]}m": dict(zip(head[1:], r[1:])) for r in rows},
           "flow_only_ratio": r4(flow(0.0) / flow(-1.7)), "flow_center": r4(flow(0.0)), "flow_30cm": round_half_up(flow(-1.7), 5),
           "long_run_limit_pct": r4(100 * long_run()),
           "scaled": {"sway_x2_25m": r4(np.divide(*calc([25], sway=0.18)[::-1])[0]), "normal_100m": r4(cb[2] / cc[2])}}
    print("main", round(time.time() - t0, 1), flush=True)

    var = [["主な場", L, *ra[i], r4(cb[i] / cc[i]), gap[i][0], lf[i][0], md[i][0]] for i, L in enumerate(MARKS)]
    for nm, kw in RULES + [("刻み0.5秒", dict(dt=0.5)), ("刻み0.125秒", dict(dt=0.125))]:
        q, g, a1, a2 = ratios(field(which=("center", "bank"), **kw))
        x, y = calc(MARKS, **{a: v for a, v in kw.items() if a != "dt"})
        var += [[nm, L, *q[i], r4(y[i] / x[i]), g[i][0], a1[i][0], a2[i][0]] for i, L in enumerate(MARKS)]
        print(nm, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "rules.csv", ["rule", "length_m", "ratio", "ratio_low", "ratio_high", "calc_ratio", "gap_sec", "leaf_by_leaf_ratio", "median_time_ratio"], var)
    re = []
    for i in range(1, 6):
        q, g, a1, a2 = ratios(field(376500 + i, which=("center", "bank")))
        re += [[376500 + i, L, q[j][0], g[j][0], a1[j][0], a2[j][0]] for j, L in enumerate(MARKS)]
        print("remake", i, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "remake.csv", ["seed", "length_m", "ratio", "gap_sec", "leaf_by_leaf_ratio", "median_time_ratio"], re)
    out["remake_range"] = {f"{L}m": {"ratio": [min(r[2] for r in re if r[1] == L), max(r[2] for r in re if r[1] == L)],
                                     "gap_sec": [min(r[3] for r in re if r[1] == L), max(r[3] for r in re if r[1] == L)]} for L in MARKS}

    # ---- 図1：何倍か ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    ax.plot([r[0] for r in curve], [r[1] for r in curve], ":", color=INK, lw=1.3, label="同じ値の、乱数を使わない計算")
    ax.plot(MARKS, [v[0] for v in ra], "o", color=INK, ms=6, label="長さ÷時間の平均（主な読み方）")
    ax.plot(MARKS, [v[0] for v in lf], "s", mfc="white", mec=INK, ms=5.5, label="1枚ごとの速さの平均")
    ax.plot(MARKS, [v[0] for v in md], "^", mfc="white", mec=INK, ms=6, label="長さ÷時間の真ん中の値")
    for L, v in zip(MARKS, ra):
        err(ax, L, v); ax.text(L * 1.08, v[0] + 0.05, f"{d1(v[0], 2)}倍", fontsize=9)
    ax.axhline(1, color=GRAY, lw=0.8)
    ax.set_xscale("log"); ax.set_xlim(20, 600); ax.set_xticks(MARKS); ax.set_xticklabels(MARKS); ax.minorticks_off()
    ax.set_ylim(0, 3.4); ax.set_xlabel("流す長さ（m、倍ごとの目盛り）"); ax.set_ylabel("真ん中の葉の速さ÷岸の近くの葉の速さ（倍）")
    ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("倍で見ると、どの読み方でも縮む", fontsize=12)
    ax = axes[1]
    for i, v in enumerate(gap):
        ax.bar(i, v[0], 0.6, color="white", edgecolor=INK, hatch="..", label="着く時間の平均の差" if i == 0 else None); err(ax, i, v)
        ax.text(i, v[2] + 4, f"{d1(v[0])}秒", ha="center", fontsize=9)
    ax.set_xticks(range(len(MARKS))); ax.set_xticklabels([f"{L}m" for L in MARKS]); ax.set_ylim(0, 190)
    ax.set_xlabel("流す長さ"); ax.set_ylabel("岸の近く−真ん中（秒）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("秒で見ると広がり、200mからはほぼ同じ", fontsize=12)
    fig.tight_layout()
    save(fig, "a3766_ratio_and_seconds.png", SRC + "。放し方ごとに2万枚。細い線は散らばりの幅")

    # ---- 図2：両方が同じ値へ寄る ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, col, nm, j, cj in (("center", BLUE, "真ん中から放す", 5, 2), ("bank", ORANGE, "岸から30cmで放す", 8, 3)):
        ax.plot([r[0] for r in curve], [r[cj] for r in curve], ":", color=INK, lw=1.2, label="乱数を使わない計算" if k == "center" else None)
        ax.plot(MARKS, [r[j] for r in rows], "o", color=col, ms=7, label=nm)
        for r in rows:
            err(ax, r[0], r[j:j + 3]); ax.text(r[0] * 1.06, r[j] + (4 if k == "center" else -6), f"{d1(r[j])}", fontsize=9)
    ax.axhline(100 * long_run(), color=INK, ls="--", lw=0.9, label="とても長く流したときの値 89.2857%（式）")
    ax.set_xscale("log"); ax.set_xlim(4.5, 3600); t = [5, 25, 50, 100, 200, 400, 800, 3200]; ax.set_xticks(t); ax.set_xticklabels(t); ax.minorticks_off()
    ax.set_ylim(0, 160); ax.set_xlabel("流す長さ（m、倍ごとの目盛り）"); ax.set_ylabel("川の表の速さの平均に対する割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("真ん中の葉は遅くなり、岸の近くの葉は速くなって近づく")
    save(fig, "a3766_two_speeds.png", SRC + "。葉の速さ＝長さ÷着く時間の平均")

    # ---- 図3：決まりを変える ----
    labs = ["主な場"] + [n for n, _ in RULES]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
    for ax, L in zip(axes, (25, 100, 400)):
        v = {r[0]: r for r in var if r[1] == L}
        y = np.arange(len(labs))[::-1]
        for yi, nm in zip(y, labs):
            ax.plot(v[nm][2], yi, "o", color=INK, ms=9 if nm == "主な場" else 5)
            ax.plot(v[nm][3:5], [yi, yi], color=INK, lw=0.9); ax.text(v[nm][2] + 0.12, yi + 0.18, f"{d1(v[nm][2], 2)}", fontsize=8.5)
        ax.axvline(1, color=GRAY, lw=0.8); ax.set_xlim(0, 4.2); ax.set_ylim(-0.4, len(labs) - 0.4); ax.set_title(f"{L}m", fontsize=12); ax.set_xlabel("真ん中÷岸の近く（倍）")
    axes[0].set_yticks(y); axes[0].set_yticklabels(labs)
    fig.suptitle("この7通りの決まりでは、長く流すほど倍は縮む（長さ÷時間の平均。大きい点が主な場）", y=1.0, fontsize=13)
    fig.tight_layout()
    save(fig, "a3766_rules.png", SRC + "。1か所だけ決まりを変えた。散らばりの幅は点より狭いので、ほとんど見えない")

    (RES / "a3766_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
