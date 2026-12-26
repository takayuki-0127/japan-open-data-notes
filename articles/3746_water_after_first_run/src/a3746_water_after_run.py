"""3746 しずくが流れ始めたあとの窓の水の量は、初めて流れる直前の何%から何%の間を上下するか（窓のしずく）

流れる場（100枚）を360分まで進める。始めの180分は、180分で止めた場と同じ値になる。
"""
import csv, json, time
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3746）。場の乱数の種 3741"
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

PARTS = {"90〜180分": (90, 180), "180〜270分": (180, 270), "270〜360分": (270, 360), "180〜360分": (180, 360)}


def run(runs, minutes, seed=FIELD_SEED, rate=NEW_RATE, **kw):
    """返り値：水[窓, 分]（1分ごと。1分から）と、初めて流れた時刻・その直前の水"""
    a, first = [], []
    for k in range(runs):
        o, f = grow_window(*first_drops(k, seed), minutes, lambda t, x, y, r, j: water(r), np.arange(1, minutes + 1),
                           later=later_drops(k, minutes, seed, rate), run_off=RUN_OFF, **kw)
        a.append(o); first.append((f[0][0], f[0][6]))
    return np.array(a), np.array(first)


def part(a, first, lo, hi):
    """lo〜hi 分（1分ごと、両端を含む）の、直前の水に対する割合（%）"""
    w = a[:, lo - 1:hi]; p = first[:, 1]; o = 100 * w / p[:, None]
    return {"mean_pct": pct(ratio_band(w.mean(1), p)), "window_min_pct": list(mean_band(o.min(1))), "window_max_pct": list(mean_band(o.max(1))),
            "q10_pct": float(np.mean([q_inv(v, .1) for v in o])), "q90_pct": float(np.mean([q_inv(v, .9) for v in o])),
            "lowest_window_min_pct": float(o.min()), "highest_window_max_pct": float(o.max()), "water": float(w.mean())}


def peaks(w, reach):
    """山：前後 reach 分のどの分より水が多い分（初めて流れる前の山は除くため、70分から見る）"""
    m = len(w)
    return [t for t in range(max(70, reach + 1), m - reach + 1) if w[t - 1] == w[t - 1 - reach:t + reach].max()]


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    a, first = run(RUNS_FLOW, 360); say("主")
    mean = 100 * a.mean(0) / first[:, 1].mean()
    out["main"] = {"windows": RUNS_FLOW, "first_minute": list(mean_band(first[:, 0])), "first_minute_min_max": [float(first[:, 0].min()), float(first[:, 0].max())],
                   "water_before_first": list(mean_band(first[:, 1])), **{n: part(a, first, *q) for n, q in PARTS.items()},
                   "mean_curve_pct": {str(t): float(mean[t - 1]) for t in range(10, 361, 10)}}
    gap = {}
    for reach in (20, 30, 40):
        p = [peaks(w, reach) for w in a]; d = np.concatenate([np.diff(q) for q in p])
        gap[str(reach)] = {"peaks_per_window": float(np.mean([len(q) for q in p])), "gaps": len(d), "mean": float(d.mean()),
                           "q10": float(q_inv(d, .1)), "median": float(q_inv(d, .5)), "q90": float(q_inv(d, .9))}
        if reach == 30: P, D = p, d
    out["peaks"] = gap; out["mean_curve_peaks"] = [[int(t), float(mean[t - 1])] for t in peaks(mean, 30)]
    low = peaks(-mean, 30); out["mean_curve_lows"] = [[int(t), float(mean[t - 1])] for t in low]
    out["first_peak"] = {"mean": float(np.mean([q[0] for q in P])), "q10": float(q_inv([q[0] for q in P], .1)), "q90": float(q_inv([q[0] for q in P], .9))}
    out["remake"] = {}
    for q in REMAKE:
        b, f = run(40, 180, q); out["remake"][str(q)] = part(b, f, 90, 180)
    say("作り直し")
    rules = {"同時にふれたら大きいしずくの組から合わせる": dict(first="largest"), "合わさる場所を大きい方の場所にする": dict(place="larger"),
             "流れが飲み込んだ側へ横にずれる": dict(run_x="middle"), "新しいしずくを3分の1に": dict(rate=NEW_RATE / 3), "新しいしずくを3倍に": dict(rate=NEW_RATE * 3),
             "時間を0.5分ずつ刻む": dict(step=.5), "時間を0.25分ずつ刻む": dict(step=.25)}
    out["rules"] = {"主な場（始めの40枚）": part(a[:40], first[:40], 90, 180)}
    for n, kw in rules.items():
        b, f = run(40 if "3倍" not in n else 25, 180, **kw); out["rules"][n] = {**part(b, f, 90, 180), "first_minute": float(f[:, 0].mean())}
    say("決まりを変える")
    b, f = run(20, 360, law="square", grow=SQUARE_GROW)
    out["square"] = {"windows": 20, "first_minute": float(f[:, 0].mean()), **{n: part(b, f, *q) for n, q in PARTS.items()}}; say("育ち方")

    m = out["main"]
    write_csv(RES / "by_minute.csv", ["minute", "mean_water_mm3", "pct_of_before_first", "window_q10_mm3", "window_q90_mm3"],
              [[t, float(a[:, t - 1].mean()), float(mean[t - 1]), float(q_inv(a[:, t - 1], .1)), float(q_inv(a[:, t - 1], .9))] for t in range(1, 361)])
    head = ["mean_pct", "mean_low", "mean_high", "window_min_pct", "window_max_pct"]
    line = lambda n, s, q: [n, s, *q["mean_pct"], q["window_min_pct"][0], q["window_max_pct"][0]]
    rows = [line("主な場", n, m[n]) for n in PARTS] + [line(f"場の作り直し{n}", "90〜180分", q) for n, q in out["remake"].items()]
    rows += [line(n, "90〜180分", q) for n, q in out["rules"].items()] + [line("半径の2乗が同じ速さで増える育ち方", n, out["square"][n]) for n in PARTS]
    write_csv(RES / "variants.csv", ["variant", "minutes", *head], rows)
    o = 100 * a / first[:, 1][:, None]
    write_csv(DATA / "per_window.csv", ["window", "first_run_minute", "water_before_first_mm3", *[f"{n}_pct_90_180" for n in ("mean", "min", "max")]],
              [[k + 1, float(first[k, 0]), float(first[k, 1]), float(o[k, 89:180].mean()), float(o[k, 89:180].min()), float(o[k, 89:180].max())] for k in range(len(a))])

    fig, ax = plt.subplots(figsize=(10.5, 4.8)); t = np.arange(1, 361)
    for k in range(8): ax.plot(t, o[k], color=LIGHT, lw=.8, label="窓1枚ずつ（1〜8枚目）" if k == 0 else None)
    ax.plot(t, mean, color=BLUE, lw=2.6, label="100枚の平均")
    v = m["90〜180分"]["mean_pct"][0]; ax.plot([90, 180], [v, v], color=INK, ls="--", lw=1.8, label=f"90〜180分の平均 {round_half_up(v, 1)}%")
    ax.set_xlim(0, 362); ax.set_ylim(0, 128); ax.set_xticks(range(0, 361, 30)); ax.set_xlabel("始めからの時間（分）"); ax.set_ylabel("初めて流れる直前の水に対する割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("この場の水は、平均のまわりに落ち着かず、波を打つ")
    save(fig, "a3746_water_wave.png", SRC)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4)); s = np.argsort(o[:, 89:180].mean(1), kind="stable"); i = np.arange(1, 101)
    lo, hi, me = o[s, 89:180].min(1), o[s, 89:180].max(1), o[s, 89:180].mean(1)
    ax[0].vlines(i, lo, hi, color=LIGHT, lw=2, label="いちばん少ない分〜多い分"); ax[0].plot(i, me, "o", color=BLUE, ms=3.5, label="90〜180分の平均")
    ax[0].set_ylim(0, hi.max() * 1.22); ax[0].set_xlabel("窓（平均の小さい順に100枚）"); ax[0].set_ylabel("直前の水に対する割合（%）"); ax[0].legend(frameon=False, fontsize=9, loc="upper left"); ax[0].set_title("窓ごとの上下の幅（90〜180分）", fontsize=12)
    ax[1].hist(D, bins=np.arange(30, 161, 10), color=LIGHT, edgecolor="white"); g = gap["30"]
    ax[1].axvline(g["median"], color=INK, ls="--", lw=1.5, label=f"真ん中の値 {g['median']:.0f}分"); ax[1].set_xlabel("山から次の山までの時間（分）"); ax[1].set_ylabel(f"回数（全部で{len(D)}回）"); ax[1].legend(frameon=False, fontsize=9.5)
    ax[1].set_xticks(range(30, 161, 20)); ax[1].set_title("窓ごとの山の間（360分まで）", fontsize=12); fig.tight_layout()
    save(fig, "a3746_per_window.png", SRC + "。右の山＝前後30分のどの分よりも水が多い分（だから間は31分以上になる）")

    fig, ax = plt.subplots(figsize=(9.5, 5.2)); r = out["rules"]; n = list(r)
    rows = [("主な場", m["90〜180分"], BLUE), *[(f"場の作り直し{i + 1}", q, GRAY) for i, q in enumerate(out["remake"].values())],
            *[(k, r[k], GRAY) for k in n[1:6]], ("半径の2乗が同じ速さ（90〜180分）", out["square"]["90〜180分"], GRAY), ("半径の2乗が同じ速さ（180〜360分）", out["square"]["180〜360分"], GRAY)]
    for y, (k, q, c) in enumerate(rows[::-1]):
        ax.plot([q["window_min_pct"][0], q["window_max_pct"][0]], [y, y], color=c, lw=2, alpha=.55); ax.plot(q["mean_pct"][0], y, "o", color=c, ms=7)
        ax.text(q["window_max_pct"][0] + 1, y, f"{round_half_up(q['mean_pct'][0], 1)}%", va="center", fontsize=9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([q[0] for q in rows[::-1]], fontsize=9); ax.set_xlim(0, 90); ax.set_xlabel("初めて流れる直前の水に対する割合（%）")
    ax.set_title("90〜180分の平均（点と数字）と、窓ごとの最小・最大の平均（線の左右の端）")
    save(fig, "a3746_variants.png", SRC + "。「180〜360分」と書いた行だけは、その時間の値")
    json.dump(out, open(RES / "a3746_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); say("終わり")


if __name__ == "__main__":
    main()
