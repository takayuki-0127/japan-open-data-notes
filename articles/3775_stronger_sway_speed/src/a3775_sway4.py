"""3775 左右のゆれを4倍に強くすると、真ん中から放した葉とでたらめな所から放した葉の50m先での速さは、それぞれ速くなるのか遅くなるのか？（流れる葉）

1秒後の横のずれの標準偏差を0.09mから0.36mにし、50m先での速さを3通りの読み方で出し、川の表の速さの平均の何%かを比べる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, drift, starts, band, by_length, speed_pct, mean_flow, long_run, field_check, rounded, FIELD_EXPECTED, LEAVES, DT, SWAY,
                    RES, DATA, save, BLUE, GREEN, GRAY, INK)

SCENE = 3775
SRC = "出典：作成者が置いた架空のデータ（記事3775）。架空の小川の葉20,000枚ずつ、乱数の種 3775"
GOAL, KINDS = 50, {"center": "真ん中から", "random": "でたらめな所から"}
COLOR = {"center": BLUE, "random": GREEN}
RULES = {"主な場": {}, "①ゆれ半分": dict(sway=.045), "②ゆれ2倍": dict(sway=.18), "③真ん中が平らな流れ": dict(shape=4),
         "④止まる割合2倍": dict(catch=.04), "⑤止まる時間2倍": dict(rest=120.), "⑥止まらない": dict(catch=0.)}


def note(b):
    """値・幅の下・幅の上をまとめて持つ"""
    return [float(v) for v in b]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def f1(x):
    """図の文字：四捨五入で小数1桁"""
    return f"{round_half_up(round(float(x), 9), 1):.1f}"


def remake(k):
    """作り直し k（1〜5）の種。0 は主な値の種"""
    return SCENE * 100 + k if k else SCENE


def times(kind, mult, k=0, dt=DT, sway=SWAY, goal=GOAL, **kw):
    s = remake(k)
    return drift(starts(kind, LEAVES, s), [s, list(KINDS).index(kind), mult], (goal,), dt=dt, sway=sway * mult, **kw)["time"][0]


def ways(t, shape=2):
    """速さの読み方3通り（川の表の速さの平均の何%か）：時間の平均で割る・1枚ごとの速さの平均・時間の真ん中の値で割る"""
    mu = mean_flow(shape)
    return {"by_mean_time": lambda s: speed_pct(t[s], GOAL, shape), "mean_of_each": lambda s: 100 * (GOAL / t[s]).mean() / mu,
            "by_median_time": lambda s: 100 * GOAL / np.median(t[s]) / mu}


def calc(kind, mult, goal=GOAL, sway=SWAY, **kw):
    return float(speed_pct(by_length(kind, [goal], sway=sway * mult, **kw)[0]["time"], goal, kw.get("shape", 2)))


def signed(x):
    return ("+" if x > 0 else "−") + f1(abs(x))


def main():
    out = {"field_check": checked(), "long_run_pct": 100 * long_run(), "main": {}, "ways": {}}; n = LEAVES; T = {}
    for kind in KINDS:
        T[kind] = {m: times(kind, m) for m in (1, 2, 4)}; f = {m: ways(t) for m, t in T[kind].items()}
        out["ways"][kind] = {w: {**{str(m): note(band(f[m][w], n)) for m in f}, "diff4-1": note(band(lambda s: f[4][w](s) - f[1][w](s), n))} for w in f[1]}
        out["main"][kind] = {**out["ways"][kind]["by_mean_time"], "mean_time_s": {str(m): float(t.mean()) for m, t in T[kind].items()},
                             "calc": {str(m): calc(kind, m) for m in (.5, 1, 2, 3, 4, 8)}}
    out["lengths_calc"] = {k: {str(L): {str(m): calc(k, m, L) for m in (1, 4)} for L in (25, 50, 100, 200, 400)} for k in KINDS}
    # ---- 放す所を真ん中から岸へずらす（計算） ----
    ys = [round(.1 * i, 1) for i in range(20)]
    out["by_spot_calc"] = {str(y): {str(m): calc(y, m) for m in (1, 4)} for y in ys}
    lo, hi = 0., 1.9
    for _ in range(30):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if calc(mid, 4) < calc(mid, 1) else (lo, mid)
    out["turn_spot_m"] = lo
    # ---- 作り直し・刻み・決まり ----
    def pair(kind, **kw):
        sh = kw.get("shape", 2); f = {m: ways(times(kind, m, **kw), sh) for m in (1, 4)}; a = slice(0, n)
        return {w: {"1": float(f[1][w](a)), "4": float(f[4][w](a)), "diff": float(f[4][w](a) - f[1][w](a)),
                    "diff_band": note(band(lambda s: f[4][w](s) - f[1][w](s), n))[1:]} for w in f[1]}
    out["remake"] = {str(k): {q: pair(q, k=k) for q in KINDS} for k in range(1, 6)}
    out["step"] = {str(h): {q: pair(q, dt=h) for q in KINDS} for h in (.5, .25, .125)}
    out["rules"] = {name: {q: pair(q, **kw) for q in KINDS} for name, kw in RULES.items()}
    dump(out, "a3775_main.json")
    wcsv(RES / "by_way.csv", [{"release": KINDS[k], "way": w, "sway1_pct": v["1"][0], "sway4_pct": v["4"][0], "diff_points": v["diff4-1"][0], "diff_band_low": v["diff4-1"][1],
                               "diff_band_high": v["diff4-1"][2]} for k in KINDS for w, v in out["ways"][k].items()])
    wcsv(RES / "places.csv", [{"rule": name, **{f"{q}_{c}": v[q]["by_mean_time"][c] for q in KINDS for c in ("1", "4", "diff")}, "random_each_leaf_diff": v["random"]["mean_of_each"]["diff"]}
                              for name, v in list(out["rules"].items()) + [("作り直し" + k, v) for k, v in out["remake"].items()] + [(f"刻み{k}秒", v) for k, v in out["step"].items()]])
    wcsv(RES / "by_spot_calc.csv", [{"from_center_m": y, "sway1_pct": out["by_spot_calc"][str(y)]["1"], "sway4_pct": out["by_spot_calc"][str(y)]["4"]} for y in ys])
    b = n // 20
    wcsv(DATA / "by_group.csv", [{"group": i + 1, **{f"{k}_sway{m}_mean_time_s": float(T[k][m][i * b:(i + 1) * b].mean()) for k in KINDS for m in (1, 2, 4)}} for i in range(20)])
    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    three = {"by_mean_time": "50m÷時間の平均", "mean_of_each": "1枚ごとの\n速さの平均", "by_median_time": "50m÷時間の\n真ん中の値"}
    for ax, k in zip(axes, KINDS):
        for i, w in enumerate(three):
            for d, m, kw in ((-.2, "1", dict(color="white", edgecolor=COLOR[k], lw=1.8)), (.2, "4", dict(color=COLOR[k], edgecolor=COLOR[k], lw=1.8))):
                q = out["ways"][k][w][m]; ax.bar(i + d, q[0], width=.34, label={"1": "ふつうのゆれ（1秒に0.09m）", "4": "4倍のゆれ（1秒に0.36m）"}[m] if i == 0 else None, **kw)
                ax.errorbar(i + d, q[0], yerr=err(q), color=INK, lw=1.2, capsize=4); ax.text(i + d, q[2] + 2, f"{f1(q[0])}", ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=.5), zorder=5)
            up = out["ways"][k][w]["diff4-1"][0] > 0; ax.text(i, 147, "速くなる" if up else "遅くなる", ha="center", fontsize=11)
        ax.axhline(100, color=INK, ls=":", lw=1, zorder=1, label="川の表の速さの平均（100%）")
        ax.set_xticks(range(3)); ax.set_xticklabels(three.values()); ax.set_ylim(0, 190); ax.set_xlim(-.6, 2.6)
        ax.set_title(f"{KINDS[k]}放した葉"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=1)
    axes[0].set_ylabel("川の表の速さの平均に対する割合（%）"); fig.suptitle("ゆれを4倍にしたときの向きは、でたらめな所からの葉では速さの読み方で変わる（この場）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3775_two_releases.png", SRC + "。50m先まで。細い縦線は平均の幅")
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6)); ax = axes[0]; ms = (.5, 1, 2, 3, 4, 8)
    for k in KINDS:
        ax.plot(range(6), [out["main"][k]["calc"][str(m)] for m in ms], ":", color=COLOR[k], lw=2, label=KINDS[k] + "（計算）")
        ax.plot([1, 2, 4], [out["main"][k][str(m)][0] for m in (1, 2, 4)], "o", color=COLOR[k], ms=8, label=KINDS[k] + "（葉を流して数えた）")
    ax.axhline(out["long_run_pct"], color=INK, ls=":", lw=1); ax.text(0, out["long_run_pct"] + 1.2, "とても長く流した値 89.3%（式）", fontsize=9)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{m:g}倍" for m in ms]); ax.set_xlabel("ゆれの強さ（間は等間隔ではない）"); ax.set_ylabel("葉の速さ（%）"); ax.set_ylim(60, 145); ax.legend(frameon=False, fontsize=9.5); ax.set_title("強くゆれるほど同じ値に寄る（50m÷時間の平均）")
    ax = axes[1]
    ax.plot(ys, [out["by_spot_calc"][str(y)]["1"] for y in ys], "-", color=INK, lw=1.4, label="ふつうのゆれ（計算）"); ax.plot(ys, [out["by_spot_calc"][str(y)]["4"] for y in ys], "--", color=INK, lw=1.4, label="4倍のゆれ（計算）")
    ax.plot(0, out["main"]["center"]["1"][0], "o", color=BLUE, ms=8); ax.plot(0, out["main"]["center"]["4"][0], "o", color=BLUE, ms=8, label="真ん中から（葉を流して数えた）")
    ax.axvline(lo, color=GRAY, lw=1); ax.text(lo - .03, 60, f"向きの変わる所\n真ん中から約{lo:.2f}m", fontsize=9, ha="right")
    ax.set_xlabel("放す所（真ん中からの距離、m）"); ax.set_ylim(40, 145); ax.legend(frameon=False, fontsize=9.5); ax.set_title("放す所を真ん中から岸へずらす")
    fig.tight_layout(); save(fig, "a3775_by_sway_and_spot.png", SRC)
    # ---- 図3 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.35]}); ax = axes[0]; W = {"by_mean_time": "50m÷時間の平均\n（葉の速さ）", "mean_of_each": "1枚ごとの\n速さの平均", "by_median_time": "50m÷時間の\n真ん中の値"}
    for j, k in enumerate(KINDS):
        for i, w in enumerate(W):
            q = out["ways"][k][w]["diff4-1"]; ax.bar(i + (j - .5) * .38, q[0], width=.34, color=COLOR[k], label=KINDS[k] if i == 0 else None); ax.errorbar(i + (j - .5) * .38, q[0], yerr=err(q), color=INK, lw=1, capsize=3)
            ax.text(i + (j - .5) * .38, q[0] + (1.6 if q[0] > 0 else -1.6), signed(q[0]), ha="center", va="bottom" if q[0] > 0 else "top", fontsize=9.5)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(3)); ax.set_xticklabels(W.values(), fontsize=9.5); ax.set_ylim(-52, 24); ax.set_ylabel("4倍にしたときの変わり方（ポイント）"); ax.set_title("速さの読み方を変える"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax = axes[1]; names = list(RULES)
    for i, r in enumerate(names):
        for k in KINDS:
            v = out["rules"][r][k]["by_mean_time"]["diff"]; ax.plot(v, i, "o", color=COLOR[k], ms=9 if i == 0 else 6); ax.text(v, i - .28, signed(v), ha="center", fontsize=9)
    for v in out["remake"].values():
        for k in KINDS:
            ax.plot(v[k]["by_mean_time"]["diff"], len(names), "o", color=COLOR[k], ms=4)
    ax.axvline(0, color=INK, lw=.9); ax.set_yticks(range(len(names) + 1)); ax.set_yticklabels(names + ["作り直し5通り"]); ax.set_ylim(len(names) + .5, -.7); ax.set_xlim(-42, 18); ax.set_xlabel("4倍にしたときの変わり方（ポイント）"); ax.set_title("決まりを1つ変える（50m÷時間の平均）")
    fig.tight_layout(); save(fig, "a3775_ways_and_places.png", SRC + "。①②は、もとのゆれを半分・2倍にしてから4倍にする")


if __name__ == "__main__":
    main()
