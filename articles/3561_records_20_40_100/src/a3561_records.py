"""3561 ばらばらの時刻の記録が20回・40回・100回と増えると、本当の3.7日の周期を選べる割合は何%ずつになるか（周期探し）

共通の場（場の種3561）の記録の、使う回数だけを変えて数える。この場面の乱数は引かない。
外れたときに、どのくらいの長さの周期を選んでいるかも数える。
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
MAIN, CURVE = (20, 40, 100), (10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100)
CASES = [("周期2.3日", dict(period=2.3)), ("周期7.3日", dict(period=7.3)), ("振れ0.7", dict(amp=.7)), ("振れ1.5", dict(amp=1.5)),
         ("正しいとみなす幅1%", dict(tol=.01)), ("正しいとみなす幅5%", dict(tol=.05)), ("試す周期を1.5日から", dict(freq=LONG)), ("試す周期の刻みを半分", dict(freq=FINE))]
EDGES = [(0, 1), (1, 2), (2, 5), (5, 20), (20, 101)]    # 外れた周期を分ける境（日）


def pick(d, n, period=PERIOD, amp=AMP, freq=None, night=False):
    t = times_nightly(d, n) if night else times_random(d, n)
    return search(t, values(t, d, period, amp), freq)[0]


def right(d, n, period=PERIOD, tol=TOL, **kw):
    return near(pick(d, n, period, **kw), period, tol)


def main():
    t0 = time.time(); out = {"field_check": check()}; d = draws()
    found = {n: pick(d, n) for n in CURVE}; ok = {n: near(found[n]) for n in CURVE}
    out["main"] = {str(n): pct_band(ok[n]) for n in MAIN}
    out["gain"] = {"40-20": diff_band(ok[40], ok[20]), "100-40": diff_band(ok[100], ok[40])}
    out["curve"] = [dict(records=n, right=pct_band(ok[n])) for n in CURVE]
    out["night"] = [dict(records=n, right=pct_band(right(d, n, night=True))) for n in (20, 40, 60, 100)]
    out["curve_amp07"] = [dict(records=n, right=pct_band(right(d, n, amp=.7))) for n in (20, 30, 40, 60, 80, 100)]
    out["cases"] = [dict(name=k, **{str(n): pct_band(right(d, n, **kw)) for n in MAIN}) for k, kw in CASES]

    # 外れたときに選んだ周期
    trial = 1 / trial_freq(); wrong = {}
    for n in (20, 40):
        p = found[n][~ok[n]]; al = [100 * float(near(p, a).mean()) for a in look_alikes()]
        wrong[str(n)] = {"runs": len(p), "kinds": int(len(np.unique(np.round(1 / p, 6)))), "q10_50_90": [float(q_inv(p, q)) for q in (.1, .5, .9)],
                         "share_by_length": [100 * float(((p >= a) & (p < b)).mean()) for a, b in EDGES], "share_near_1p37_0p79": al,
                         "most_chosen_share": 100 * float(np.unique(np.round(1 / p, 6), return_counts=True)[1].max() / len(p))}
    wrong["trial_share_by_length"] = [100 * float(((trial >= a) & (trial < b)).mean()) for a, b in EDGES]
    out["wrong"] = wrong

    rows = []
    for s in REMAKE:
        e = draws(s); rows.append(dict(seed=s, **{str(n): pct_band(right(e, n))[0] for n in MAIN}))
    out["remake"] = rows; out["remake_span"] = {str(n): [min(r[str(n)] for r in rows), max(r[str(n)] for r in rows)] for n in MAIN}
    t = times_random(d); y = values(t, d); out["naive"] = naive(t, y, found[40])
    out["run1"] = {"found40": float(found[40][0]), "found100": float(found[100][0]), "found20": float(found[20][0])}
    dump(RES / "a3561_main.json", out)

    def flat(name, r):
        return dict(name=name, **{f"right{n}{s}": r[str(n)][i] for n in MAIN for i, s in enumerate(("", "_low", "_high"))})
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(r["name"], r) for r in out["cases"]])
    write_csv(RES / "by_records.csv", [dict(times=k, records=r["records"], right=r["right"][0], low=r["right"][1], high=r["right"][2])
              for k, v in (("ばらばら", out["curve"]), ("毎晩同じ時刻", out["night"]), ("ばらばら・振れ0.7", out["curve_amp07"])) for r in v])
    write_csv(DATA / "found_periods.csv", [dict(run=i + 1, **{f"found{n}": float(found[n][i]) for n in MAIN}) for i in range(RUNS)])
    write_csv(DATA / "run1_records.csv", [dict(day=float(a), value=float(b)) for a, b in sorted(zip(t[0], y[0]))])

    # 図1：20・40・100回
    fig, ax = plt.subplots(figsize=(7.6, 4.5)); x = np.arange(3)
    bars(ax, x, [out["main"][str(n)] for n in MAIN], color=BLUE, label="正しい周期（3.7日の2%以内）を選んだ割合", up=2)
    for i, n in enumerate(MAIN):
        ax.scatter([i + .37] * 5, [r[str(n)] for r in rows], color=GRAY, s=16, label="作り直し5通り" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}回" for n in MAIN]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("正しい周期を選んだ割合（%）"); ax.set_xlabel("100日の中の、ばらばらの時刻の記録の回数")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("記録20・40・100回で、当たる割合はどう変わるか（振れとばらつきが1：1）", fontsize=12)
    save(fig, "a3561_three_counts.png", SRC + "。4,000通り。細い線は幅")

    # 図2：回数と割合、逆の例
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    xy = lambda v: ([r["records"] for r in v], [r["right"][0] for r in v])
    ax.plot(*xy(out["curve"]), color=BLUE, marker="o", lw=2, label="ばらばらの時刻（振れ1）"); ax.plot(*xy(out["curve_amp07"]), color=BLUE, marker="o", mfc="white", ls="--", lw=1.6, label="ばらばらの時刻（振れ0.7）")
    ax.plot(*xy(out["night"]), color=ORANGE, marker="s", lw=2, label="毎晩同じ時刻（前後10分、振れ1）")
    for a, b in zip(*xy(out["curve"])):
        if a in (10, 20, 30, 40, 60, 100):
            ax.text(a - 1.2, b + 3, f"{round_half_up(b, 1)}", ha="right" if a > 10 else "center", fontsize=9)
    for a, b in zip(*xy(out["night"])):
        ax.text(a, b + 3, f"{round_half_up(b, 1)}", ha="center", fontsize=9)
    ax.set_xlim(5, 105); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("記録の回数（100日の中）"); ax.set_ylabel("正しい周期を選んだ割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="center right", bbox_to_anchor=(1, .3)); ax.set_title("ばらばらの時刻なら回数で上がるが、毎晩同じ時刻では100回でも低いまま", fontsize=12)
    save(fig, "a3561_by_records.png", SRC + "。4,000通り")

    # 図3：外れたときに選んだ周期の長さ
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); x = np.arange(len(EDGES)); lab = ["1日未満", "1〜2日", "2〜5日", "5〜20日", "20日以上"]
    for dx, v, kw in ((-.27, wrong["20"]["share_by_length"], dict(color=LIGHT, edgecolor=BLUE, label=f"20回で外れた{wrong['20']['runs']:,}通り")),
                      (0, wrong["40"]["share_by_length"], dict(color=BLUE, edgecolor=BLUE, label=f"40回で外れた{wrong['40']['runs']:,}通り")),
                      (.27, wrong["trial_share_by_length"], dict(color=GRAY, edgecolor=GRAY, label="試した800通りの内わけ"))):
        ax.bar(x + dx, v, .25, **kw)
        for i, t_ in zip(x + dx, v):
            ax.text(i, t_ + .8, f"{round_half_up(t_, 1)}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("割合（%）"); ax.set_xlabel("選んだ周期の長さ"); ax.set_ylim(0, 50); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("外れたときの周期は、1つの長さに集まらず散らばる（ばらばらの時刻）", fontsize=12); save(fig, "a3561_wrong_lengths.png", SRC + "。正しい周期を選んだ記録は除いた")

    # 図4：1つ目の記録（1回だけの例）
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True); p1 = float(found[40][0])
    axes[0].plot(t[0], y[0], "o", color=LIGHT, mec=BLUE, ms=5, label="記録1回"); axes[0].set_xlabel("日"); axes[0].set_title("記録したまま", fontsize=11)
    for ax, p, name in ((axes[1], p1, f"選んだ{round_half_up(p1, 1)}日で重ねる（外れ）"), (axes[2], PERIOD, "本当の3.7日で重ねる")):
        ph = t[0] / p % 1; ax.plot(np.r_[ph, ph + 1], np.r_[y[0], y[0]], "o", color=LIGHT, mec=BLUE, ms=5)
        a = 2 * np.pi * t[0] / p; c = np.linalg.lstsq(np.stack([np.ones(RECORDS), np.cos(a), np.sin(a)], 1), y[0], rcond=None)[0]; g = np.linspace(0, 2, 200)
        ax.plot(g, c[0] + c[1] * np.cos(2 * np.pi * g) + c[2] * np.sin(2 * np.pi * g), color=INK, lw=1.4, label="当てはめた波"); ax.set_xlabel("くり返しの中の位置（2周分）"); ax.set_title(name, fontsize=11)
    axes[0].set_ylabel("値"); axes[0].legend(frameon=False, fontsize=9, loc="upper left"); axes[2].legend(frameon=False, fontsize=9, loc="upper left"); lo, hi = y[0].min(), y[0].max(); axes[0].set_ylim(lo - .4, hi + 1.1)
    fig.suptitle("40回の記録の1回だけの例（1つ目のまとまり）：外れた周期でも波に見える", fontsize=12.5); fig.tight_layout()
    save(fig, "a3561_run1.png", SRC + "。どちらも同じ40回の記録")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), out["naive"])


if __name__ == "__main__":
    main()
