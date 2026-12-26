"""3747 半径3mmで流れる窓と6mmで流れる窓とでは、流れる回数と残る水は何倍違うか（窓のしずく）

流れる場で、流れ始める半径だけを3・4・5・6mm に変える。3mm と6mm は360分まで進める。
"""
import csv, json, time
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3747）。場の乱数の種 3741"
REMAKE = [374101, 374102, 374103, 374104, 374105]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for q in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in q])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(q) for q in csv.reader(f)}) == 1


def pct(t):
    return [100 * v for v in t]


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def say(*a):
    print(f"{time.process_time():7.1f}秒", *a, flush=True)


def run(line, runs, minutes, seed=FIELD_SEED, rate=NEW_RATE, **kw):
    a, b = [], []
    for k in range(runs):
        o, f = grow_window(*first_drops(k, seed), minutes, lambda t, x, y, r, j: water(r), np.arange(1, minutes + 1),
                           later=later_drops(k, minutes, seed, rate), run_off=float(line), **kw)
        a.append(o); b.append(np.array(f).reshape(-1, 7))
    return np.array(a), b


def count(f, end, start=0): return np.array([((q[:, 0] > start) & (q[:, 0] <= end)).sum() for q in f], float)
def fell(f, end, start=0): return np.array([q[(q[:, 0] > start) & (q[:, 0] <= end)][:, 2:4].sum() for q in f])


def compare(s, l, lo=90, hi=180, end=180, start=0):
    """s：3mm の窓、l：6mm の窓。回数は3mm÷6mm、水は6mm÷3mm"""
    return {"runs_3_over_6": list(ratio_band(count(s[1], end, start), count(l[1], end, start))), "left_6_over_3": list(ratio_band(l[0][:, lo - 1:hi].mean(1), s[0][:, lo - 1:hi].mean(1))),
            "fell_6_over_3": list(ratio_band(fell(l[1], end, start), fell(s[1], end, start))),
            "runs_3": float(count(s[1], end, start).mean()), "runs_6": float(count(l[1], end, start).mean()), "left_3": float(s[0][:, lo - 1:hi].mean()), "left_6": float(l[0][:, lo - 1:hi].mean()),
            "first_3": float(np.mean([q[0, 0] for q in s[1]])), "first_6": float(np.mean([q[0, 0] for q in l[1]]))}


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    w = {l: run(l, RUNS_FLOW, 360 if l in (3, 6) else 180) for l in (3, 4, 5, 6)}; say("主")
    out["main"] = {}
    for l, (a, f) in w.items():
        A = np.concatenate([q[q[:, 0] <= 180] for q in f]); c, g = count(f, 180), fell(f, 180)
        out["main"][str(l)] = {"runs": list(mean_band(c)), "left": list(mean_band(a[:, 89:180].mean(1))), "fell": list(mean_band(g)), "first_minute": list(mean_band([q[0, 0] for q in f])),
                               "water_per_run": list(ratio_band(g, c)), "eaten_per_run": float(A[:, 4].mean()), "own_per_run": float(A[:, 2].mean()), "one_drop_at_line": float(WATER * l ** 3)}
    s, l = w[3], w[6]
    out["ratio"] = compare(s, l); out["ratio"]["water_per_run_6_over_3"] = out["main"]["6"]["water_per_run"][0] / out["main"]["3"]["water_per_run"][0]
    out["ratio"]["own_per_run_6_over_3"] = out["main"]["6"]["own_per_run"] / out["main"]["3"]["own_per_run"]
    out["ratio"]["windows_more_runs_at_3_pct"] = float(100 * (count(s[1], 180) > count(l[1], 180)).mean())
    out["ratio"]["windows_more_left_at_6_pct"] = float(100 * (l[0][:, 89:180].mean(1) > s[0][:, 89:180].mean(1)).mean())
    out["later"] = {"180〜360分": compare(s, l, 180, 360, 360, 180), "90〜360分": compare(s, l, 90, 360, 360, 90), "始めから360分": compare(s, l, 90, 360, 360, 0)}
    ms, ml = s[0].mean(0), l[0].mean(0); q = ml / ms
    out["by_minute_ratio"] = {str(t): list(ratio_band(l[0][:, t - 1], s[0][:, t - 1])) for t in range(20, 361, 20)}
    out["ratio_range"] = {n: {"min": [int(i + q[i - 1:j].argmin()), float(q[i - 1:j].min())], "max": [int(i + q[i - 1:j].argmax()), float(q[i - 1:j].max())]} for n, (i, j) in {"90〜180分": (90, 180), "180〜360分": (180, 360)}.items()}
    out["minutes_6_not_more_after_60"] = [int(t) for t in range(60, 361) if ml[t - 1] <= ms[t - 1]]
    out["minutes_6_less_in_one_window_pct_90_360"] = float(100 * (l[0][:, 89:] < s[0][:, 89:]).mean())
    out["remake"] = {}
    for i, z in enumerate(REMAKE):
        m = 360 if i < 3 else 180; a, b = run(3, 30, m, z), run(6, 30, m, z)
        out["remake"][str(z)] = compare(a, b) | ({"left_6_over_3_180_360": compare(a, b, 180, 360, 360, 180)["left_6_over_3"]} if m == 360 else {})
    say("作り直し")
    rules = {"同時にふれたら大きいしずくの組から合わせる": dict(first="largest"), "合わさる場所を大きい方の場所にする": dict(place="larger"),
             "流れが飲み込んだ側へ横にずれる": dict(run_x="middle"), "新しいしずくを3分の1に": dict(rate=NEW_RATE / 3), "新しいしずくを3倍に": dict(rate=NEW_RATE * 3), "時間を0.25分ずつ刻む": dict(step=.25)}
    out["rules"] = {"主な場（始めの25枚）": compare(*[(w[i][0][:25], w[i][1][:25]) for i in (3, 6)])}
    for n, kw in rules.items():
        r = 25 if "3倍" not in n else 15; out["rules"][n] = compare(run(3, r, 180, **kw), run(6, r, 180, **kw)) | {"windows": r}
    say("決まりを変える")
    kw = dict(law="square", grow=SQUARE_GROW); a, b = run(3, 15, 540, **kw), run(6, 15, 540, **kw)
    out["square"] = {"windows": 15, "始めから180分": compare(a, b), "270〜540分": compare(a, b, 270, 540, 540, 270)}; say("育ち方")

    R = out["ratio"]
    write_csv(RES / "by_line.csv", ["run_off_radius_mm", *[f"{n}{e}" for n in ("runs", "left_mm3", "fell_mm3", "first_minute", "water_per_run_mm3") for e in ("", "_low", "_high")], "eaten_per_run"],
              [[k, *q["runs"], *q["left"], *q["fell"], *q["first_minute"], *q["water_per_run"], q["eaten_per_run"]] for k, q in out["main"].items()])
    rows = [["主な場", "回数は180分まで、水は90〜180分", R]] + [["主な場", n, q] for n, q in out["later"].items()] + [[f"場の作り直し{n}", "回数は180分まで、水は90〜180分", q] for n, q in out["remake"].items()]
    rows += [[n, "回数は180分まで、水は90〜180分", q] for n, q in out["rules"].items()] + [["半径の2乗が同じ速さで増える育ち方", n, out["square"][n]] for n in ("始めから180分", "270〜540分")]
    write_csv(RES / "variants.csv", ["variant", "minutes", *[f"{n}{e}" for n in ("runs_3_over_6", "left_6_over_3", "fell_6_over_3") for e in ("", "_low", "_high")]],
              [[n, t, *q["runs_3_over_6"], *q["left_6_over_3"], *q["fell_6_over_3"]] for n, t, q in rows])
    write_csv(RES / "by_minute.csv", ["minute", "water_3mm_mm3", "water_6mm_mm3", "water_6_over_3"], [[t, float(ms[t - 1]), float(ml[t - 1]), float(q[t - 1])] for t in range(1, 361)])
    write_csv(DATA / "per_window.csv", ["window", *[f"{n}_{i}mm" for i in (3, 4, 5, 6) for n in ("runs_180min", "left_90_180_mm3")]],
              [[k + 1, *[v for i in (3, 4, 5, 6) for v in (int(count(w[i][1], 180)[k]), float(w[i][0][k, 89:180].mean()))]] for k in range(RUNS_FLOW)])

    L = (3, 4, 5, 6); color = [GREEN, BLUE, "white", ORANGE]; edge = [GREEN, BLUE, BLUE, ORANGE]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    for x, key, title, unit, d, z in ((ax[0], "runs", "180分に流れる回数", "回", 1, 1), (ax[1], "left", "残る水（90〜180分の平均）", "立方mm", 0, 1), (ax[2], "water_per_run", "1回に落ちる水", "立方mm", 0, 1)):
        v = np.array([out["main"][str(i)][key] for i in L]); x.bar(range(4), v[:, 0], color=color, edgecolor=edge, lw=1.5, width=.62)
        x.errorbar(range(4), v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1.2)
        for i in range(4): x.text(i, v[i, 2] + v[:, 0].max() * .02, f"{round_half_up(v[i, 0], d):,.{d}f}", ha="center", fontsize=9.5)
        x.set_xticks(range(4)); x.set_xticklabels([f"{i}mm" for i in L]); x.set_xlabel("流れ始める半径"); x.set_ylabel(unit); x.set_ylim(0, v[:, 2].max() * 1.12); x.set_title(title, fontsize=12)
    fig.suptitle("この場では、流れ始める半径が大きいほど、回数は少なく、残る水は多い", y=1.0); fig.tight_layout()
    save(fig, "a3747_by_line.png", SRC + "。100枚の平均。黒い線は平均の幅")

    fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}); t = np.arange(1, 361)
    ax[0].plot(t, ms, color=GREEN, lw=2.2, label="3mm で流れる窓"); ax[0].plot(t, ml, color=ORANGE, lw=2.2, label="6mm で流れる窓"); ax[0].set_ylabel("窓の水（立方mm）"); ax[0].legend(frameon=False, loc="upper right"); ax[0].set_ylim(bottom=0)
    ax[1].plot(t, q, color=INK, lw=1.8); ax[1].axhline(1, color=GRAY, ls=":", lw=1.5); ax[1].set_ylim(0, 10.5); ax[1].set_ylabel("6mm÷3mm（倍）"); ax[1].set_xlabel("始めからの時間（分）"); ax[1].set_xticks(range(0, 361, 30)); ax[1].set_xlim(0, 362)
    ax[1].text(204, 1.1, "点線：同じ量（1倍）", fontsize=9, color=INK, va="bottom")
    ax[1].text(62, 8.8, f"↑\n{int(q.argmax()) + 1}分に\n{round_half_up(q.max(), 0):.0f}倍", fontsize=9, color=INK, va="center", ha="center")
    less = out["minutes_6_not_more_after_60"]
    for x in ax: x.axvspan(less[0] - .5, less[-1] + .5, color=LIGHT, alpha=.45, lw=0)
    ax[0].text(less[0], ml.max() * .62, "この間は3mm の窓の\nほうが水が多い", fontsize=9, color=INK, ha="left")
    ax[0].set_title("何倍かは、どの時刻を見るかで大きく動く（この場の100枚の平均）"); save(fig, "a3747_by_minute.png", SRC)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True); u = out["rules"]
    rows = [("主な場", R, BLUE), *[(f"場の作り直し{i + 1}", q, GRAY) for i, q in enumerate(out["remake"].values())], *[(n, u[n], GRAY) for n in list(u)[1:]], ("半径の2乗が同じ速さ（270〜540分）", out["square"]["270〜540分"], GRAY)]
    for x, key, title in ((ax[0], "runs_3_over_6", "回数：3mm の窓は6mm の窓の何倍か"), (ax[1], "left_6_over_3", "残る水：6mm の窓は3mm の窓の何倍か")):
        for y, (n, z, c) in enumerate(rows[::-1]):
            v = z[key]; x.plot(v[1:], [y, y], color=c, lw=2); x.plot(v[0], y, "o", color=c, ms=7)
        x.axvline(R[key][0], color=LIGHT, lw=1, zorder=0); x.set_xlim(0, 8.6); x.axvline(1, color=GRAY, ls=":", lw=1.2); x.axvline(8, color=INK, ls=":", lw=1.2); x.set_title(title, fontsize=12); x.set_xlabel("倍（点線は1倍と8倍）")
    ax[0].set_yticks(range(len(rows))); ax[0].set_yticklabels([z[0] for z in rows[::-1]], fontsize=9); fig.tight_layout()
    save(fig, "a3747_variants.png", SRC + "。横の線は平均の幅。書いていないものは、回数が180分まで、残る水が90〜180分")
    json.dump(out, open(RES / "a3747_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); say("終わり")


if __name__ == "__main__":
    main()
