"""3564 周期のない40回の記録で800通りの周期を試すとき、偽の周期を20回に1回に抑えるには、1通りだけ試すときの線を何倍に上げるか（周期探し）

共通の場（場の種3561）の、周期のない記録（ばらつきだけの値）を使う。この場面の乱数は引かない。
線は、周期のない4,000通りの、いちばん大きい合い具合の95%の点。1通りだけ試すときの線は式で決まる。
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
SPAN = STEP * (TRIALS - 1)    # 試す範囲の広さ（1日あたりのくり返しの回数）


def form(n=RECORDS):
    """1通りだけ試すときの線（式）"""
    return 1 - .05 ** (2 / (n - 3))


def best(d, n=RECORDS, night=False, amp=0., freq=None):
    t = times_nightly(d, n) if night else times_random(d, n)
    return scan(t, values(t, d, amp=amp), freq)[0]


def line(b, n=RECORDS):
    """95%の点・その幅（小さい順の番号で±1.96×標準誤差）・1通りの線（式）の何倍か"""
    s = np.sort(b); h = 1.96 * np.sqrt(RUNS * .95 * .05); v = [float(q_inv(b, .95)), float(s[int(.95 * RUNS - h)]), float(s[int(.95 * RUNS + h)])]
    return {"line": v, "times": [x / form(n) for x in v]}


def main():
    t0 = time.time(); out = {"field_check": check()}; d = draws(); one = np.array([1 / PERIOD])
    keep = {n: best(d, n) for n in (20, 40, 100)}; L = line(keep[40])["line"][0]
    out["main"] = {"one_formula": form(), "one_counted": float(q_inv(best(d, freq=one), .95)), **line(keep[40]), "over_one_line_pct": pct_band(keep[40] > form()), "smallest_best": float(keep[40].min()), "median_best": float(q_inv(keep[40], .5))}
    out["records"] = [dict(records=n, one_formula=form(n), one_counted=float(q_inv(best(d, n, freq=one), .95)), **line(keep[n], n), over_one_line_pct=pct_band(keep[n] > form(n))) for n in (20, 40, 100)]
    fine = {k: line(best(d, freq=trial_freq(k, SPAN / (k - 1)))) if k != TRIALS else line(keep[40]) for k in (10, 50, 100, 200, 400, 800, 1600, 3200)}
    out["same_range"] = [dict(trials=k, **v) for k, v in fine.items()]
    out["wider_range"] = [dict(trials=k, shortest=float(1 / trial_freq(k)[-1]), **(line(best(d, freq=trial_freq(k))) if k != TRIALS else line(keep[40]))) for k in (163, 800, 2000, 4000)]
    out["night"] = line(best(d, night=True))

    found = []
    for name, night, amp in (("振れ1", False, 1.), ("振れ0.7", False, .7), ("振れ1.5", False, 1.5)):
        t = times_random(d); f, b = search(t, values(t, d, amp=amp)); ok, over = near(f), b > L
        found.append(dict(name=name, amp=amp, over=pct_band(over), over_right=pct_band(over & ok), over_wrong=pct_band(over & ~ok), right_any=pct_band(ok), right_but_under=pct_band(ok & ~over)))
        if amp == 1.:
            with_cycle = b
    out["with_cycle"] = found
    rows = []
    for s in REMAKE:
        e = draws(s); b = best(e); r = line(b); rows.append(dict(seed=s, line=r["line"][0], times=r["times"][0], over_main_line_pct=pct_band(b > L)[0], times20=line(best(e, 20), 20)["times"][0], times100=line(best(e, 100), 100)["times"][0]))
    out["remake"] = rows; out["remake_span"] = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}
    t = times_random(d); y = values(t, d, amp=0); out["naive_no_cycle"] = naive(t, y, search(t, y)[0])
    dump(RES / "a3564_main.json", out)

    flat = lambda name, n, r: dict(name=name, trials=n, line=r["line"][0], line_low=r["line"][1], line_high=r["line"][2], times=r["times"][0], times_low=r["times"][1], times_high=r["times"][2])
    write_csv(RES / "lines.csv", [flat(f"{r['records']}回の記録", TRIALS, r) for r in out["records"]] + [flat("同じ範囲で刻みを変える", r["trials"], r) for r in out["same_range"]]
              + [flat(f"刻みは同じで約{round_half_up(r['shortest'], 3):g}日まで試す", r["trials"], r) for r in out["wider_range"]] + [flat("毎晩同じ時刻の記録", TRIALS, out["night"])])
    write_csv(RES / "remake.csv", rows)
    write_csv(DATA / "best_fit_by_run.csv", [dict(run=i + 1, no_cycle=float(a), with_cycle=float(b)) for i, (a, b) in enumerate(zip(keep[40], with_cycle))])

    # 図1：いちばん大きい合い具合の散らばりと線
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.8, 4.8)); e = np.arange(0, .9001, .02)
    ax.hist(keep[40], e, weights=np.full(RUNS, 100 / RUNS), color=PURPLE, alpha=.85, label="周期のない記録"); ax.hist(with_cycle, e, weights=np.full(RUNS, 100 / RUNS), histtype="step", color=BLUE, lw=2, label="3.7日の周期がある記録")
    top = 21; ax.set_ylim(0, top); ax.axvline(m["one_formula"], color=INK, ls=":", lw=1.6, label=f"1通りだけ試すときの線（式）{round_half_up(m['one_formula'], 4)}"); ax.axvline(L, color=INK, lw=1.6, label=f"800通り試すときの線 {round_half_up(L, 4)}")
    ax.annotate("", (L, 18.6), (m["one_formula"], 18.6), arrowprops=dict(arrowstyle="->", color=INK)); ax.text((L + m["one_formula"]) / 2, 18.9, f"{round_half_up(m['times'][0], 2)}倍", ha="center")
    ax.set_xlim(0, .8); ax.set_xlabel("800通りの中で、いちばん大きい合い具合"); ax.set_ylabel("記録の割合（%、0.02きざみ）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("周期がなくても、ほぼ全部が1通りだけの線を超える（ばらばらの時刻の40回）", fontsize=12); save(fig, "a3564_lines.png", SRC + "。4,000通り")

    # 図2：試す数と倍率
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); a, w = out["same_range"], out["wider_range"]
    err = lambda v: [[r["times"][0] - r["times"][1] for r in v], [r["times"][2] - r["times"][0] for r in v]]
    ax.errorbar([r["trials"] for r in a], [r["times"][0] for r in a], err(a), color=PURPLE, marker="o", lw=2, capsize=3, label="範囲は同じ（約0.62〜100日）で、刻みだけを細かくする")
    ax.errorbar([r["trials"] for r in w], [r["times"][0] for r in w], err(w), color=BROWN, marker="D", mfc="white", lw=1.8, ls="--", capsize=3, label="刻みは同じで、短い周期まで範囲を広げる")
    for r in a:
        ax.text(r["trials"], r["times"][0] + (.09 if r["trials"] < TRIALS else -.19), f"{round_half_up(r['times'][0], 2):.2f}", ha="center", fontsize=9)
    for r in w:
        if r["trials"] != TRIALS:
            k = r["trials"]; ax.text(k * (.93 if k == 2000 else 1), r["times"][0] + (.09 if k > TRIALS else -.36), f"{round_half_up(r['times'][0], 2):.2f}\n（約{round_half_up(r['shortest'], 3 if r['shortest'] < 1 else 0):g}日まで）", ha="right" if k == 2000 else "center", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks([10, 50, 100, 200, 400, 800, 1600, 4000]); ax.set_xticklabels(["10", "50", "100", "200", "400", "800", "1,600", "4,000"]); ax.minorticks_off(); ax.set_ylim(0, 3.7); ax.set_xlim(8, 6200)
    ax.set_xlabel("試す周期の数（目もりは倍ごとに同じ幅）"); ax.set_ylabel("1通りだけの線の何倍か"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("刻みを細かくしても線は頭打ち、範囲を広げるとまだ上がる（周期のない40回）", fontsize=12)
    save(fig, "a3564_number_of_trials.png", SRC + "。4,000通り。細い線は幅")

    # 図3：線を上げた代わり
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(3); o = [found[1], found[0], found[2]]
    bars(ax, x - .2, [r["right_any"] for r in o], .38, color="white", edgecolor=BLUE, label="正しい周期を選んだ"); bars(ax, x + .2, [r["over_right"] for r in o], .38, color=BLUE, label="正しい周期を選び、上げた線も超えた")
    ax.set_xticks(x); ax.set_xticklabels([r["name"] + ("（主な場）" if r["amp"] == 1 else "") for r in o]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("記録の割合（%）"); ax.set_xlabel("周期のある記録の、波の振れ（ばらつきは1）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("線を上げると、本当に周期のある記録も線を超えにくくなる（40回）", fontsize=12); save(fig, "a3564_with_cycle.png", SRC + "。4,000通り。細い線は幅")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), out["naive_no_cycle"])


if __name__ == "__main__":
    main()
