"""3562 毎晩同じ時刻（前後10分）の40回と、ばらばらの時刻の40回とで、正しい周期を選べる割合は何ポイント違うか（周期探し）

共通の場（場の種3561）の2つの時刻の取り方を、同じ番号のまとまりどうしで組にして比べる。この場面の乱数は引かない。
ちょうど同じ時刻（ずれなし）の記録では合い具合が同点になる周期があるので、同点の中からでたらめに選ぶときの割合を出す。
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
CASES = [("周期2.3日", dict(period=2.3)), ("周期7.3日", dict(period=7.3)), ("周期28.3日（幅10%）", dict(period=28.3, tol=.1)), ("振れ0.7", dict(amp=.7)), ("振れ1.5", dict(amp=1.5)),
         ("正しいとみなす幅1%", dict(tol=.01)), ("正しいとみなす幅5%", dict(tol=.05)), ("試す周期の刻みを半分", dict(freq=FINE)),
         ("試す周期を1.5日から", dict(freq=LONG)), ("試す周期を1.5日から・周期4.6日", dict(freq=LONG, period=4.6))]


def right(d, night, n=RECORDS, period=PERIOD, amp=AMP, tol=TOL, freq=None):
    t = times_nightly(d, n) if night else times_random(d, n)
    return near(search(t, values(t, d, period, amp), freq)[0], period, tol)


def exact(d, freq=None):
    """ちょうど同じ時刻の40回の記録。いちばん合う周期と同点になる周期（1日あたりのくり返しの回数を1つ分足し引きしたもの）を並べ、
    その中からでたらめに選ぶときに正しくなる見込み（まとまりごと）。同点の中のどれが計算機の端数で先に選ばれても、この値は変わらない"""
    f = trial_freq() if freq is None else freq; t = times_nightly(d, minutes=0); g = 1 / search(t, values(t, d), freq)[0]
    away = lambda x: np.abs(x - np.round(x))
    tie = np.abs(away(f)[None] - away(g)[:, None]) < 1e-7
    return (tie * near(1 / f)).sum(1) / tie.sum(1)


def pair(d, **kw):
    a, b = right(d, False, **kw), right(d, True, **kw)
    return {"random": pct_band(a), "night": pct_band(b), "diff": diff_band(a, b)}


def main():
    t0 = time.time(); out = {"field_check": check()}; d = draws()
    a, b = right(d, False), right(d, True); g = exact(d); al, bl = right(d, False, freq=LONG), right(d, True, freq=LONG); gl = exact(d, LONG)
    out["main"] = {"random": pct_band(a), "night": pct_band(b), "diff": diff_band(a, b), "ratio": float(a.mean() / b.mean())}
    out["exact"] = {"right": pct_band(g), "diff": diff_band(a, g), "right_is_in_the_tie": pct_band(g > 0), "chance_when_in_the_tie": float(g.max())}
    out["from_1p5_days"] = {"random": pct_band(al), "night": pct_band(bl), "night_minus_random": diff_band(bl, al), "exact_night": pct_band(gl)}
    out["records"] = [dict(records=n, **(pair(d, n=n) if n != 40 else {"random": pct_band(a), "night": pct_band(b), "diff": diff_band(a, b)})) for n in (10, 20, 40, 60, 80, 100)]
    out["records_from_1p5_days"] = [dict(records=n, **pair(d, n=n, freq=LONG)) for n in (20, 40, 60, 100)]
    out["cases"] = [dict(name=c, **pair(d, **kw)) for c, kw in CASES]
    out["night_right_runs"] = {"both": int((a & b).sum()), "random_only": int((a & ~b).sum()), "night_only": int((~a & b).sum()), "neither": int((~a & ~b).sum())}
    rows = []
    for s in REMAKE:
        e = draws(s); r, n = right(e, False), right(e, True); h = exact(e); x, y = right(e, False, freq=LONG), right(e, True, freq=LONG)
        rows.append(dict(seed=s, random=pct_band(r)[0], night=pct_band(n)[0], diff=diff_band(r, n)[0], exact=pct_band(h)[0], exact_diff=diff_band(r, h)[0],
                         long_random=pct_band(x)[0], long_night=pct_band(y)[0], long_night_minus_random=diff_band(y, x)[0]))
    out["remake"] = rows; out["remake_span"] = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}
    t = times_nightly(d); y = values(t, d); out["naive_night"] = naive(t, y, search(t, y)[0])
    dump(RES / "a3562_main.json", out)

    flat = lambda name, r: dict(name=name, **{f"{k}{s}": r[k][i] for k in ("random", "night", "diff") for i, s in enumerate(("", "_low", "_high"))})
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(r["name"], r) for r in out["cases"]])
    write_csv(RES / "by_records.csv", [flat(f"{r['records']}回", r) for r in out["records"]] + [flat(f"{r['records']}回・1.5日から", r) for r in out["records_from_1p5_days"]])
    write_csv(RES / "remake.csv", rows)
    write_csv(DATA / "right_by_run.csv", [dict(run=i + 1, random=int(a[i]), night=int(b[i]), random_from_1p5=int(al[i]), night_from_1p5=int(bl[i]), exact_chance=float(g[i])) for i in range(RUNS)])

    # 図1：2つの取り方と、試す範囲
    m, e, l = out["main"], out["exact"], out["from_1p5_days"]; fig, ax = plt.subplots(figsize=(8.8, 4.9)); w = .26
    bars(ax, [0, 1.15], [m["random"], l["random"]], w, color=BLUE, label="ばらばらの時刻"); bars(ax, [.29, 1.44], [m["night"], l["night"]], w, color=ORANGE, label="毎晩同じ時刻（前後10分）")
    bars(ax, [.58, 1.73], [e["right"], l["exact_night"]], w, color="white", edgecolor=ORANGE, hatch="//", label="毎晩ちょうど同じ時刻（同点からでたらめに選ぶ）")
    ax.set_xticks([.29, 1.44]); ax.set_xticklabels(["約0.62〜100日の周期を試す（主な場）", "約1.5〜100日の周期だけを試す"]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("正しい周期を選んだ割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("短い周期も試すと毎晩の記録は当たらず、1.5日からに絞ると逆になる（40回）", fontsize=12)
    save(fig, "a3562_two_ranges.png", SRC + "。4,000通り。細い線は幅")

    # 図2：回数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, v, name in zip(axes, (out["records"], out["records_from_1p5_days"]), ("約0.62〜100日の周期を試す", "約1.5〜100日の周期だけを試す")):
        x = [r["records"] for r in v]
        for k_, c, mk, lab, dy in (("random", BLUE, "o", "ばらばらの時刻", 0), ("night", ORANGE, "s", "毎晩同じ時刻（前後10分）", 0)):
            z = [r[k_][0] for r in v]; ax.plot(x, z, color=c, marker=mk, lw=2, label=lab); other = [r["night" if k_ == "random" else "random"][0] for r in v]
            for i, j, o in zip(x, z, other):
                if j >= o:
                    ax.text(i - 1, j + 2.5, f"{round_half_up(j, 1)}", ha="right", fontsize=9)
                elif j < 10 and i > 10:
                    ax.text(i, j + 3, f"{round_half_up(j, 1)}", ha="center", fontsize=9)
                elif i > 10:
                    ax.text(i + 1.5, j - 6, f"{round_half_up(j, 1)}", ha="left", fontsize=9)
        ax.set_title(name, fontsize=11.5); ax.set_xlabel("記録の回数"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlim(0, 113)
    axes[0].set_ylabel("正しい周期を選んだ割合（%）"); axes[1].legend(frameon=False, fontsize=9.5, loc="lower right"); fig.suptitle("回数を増やしても、短い周期も試すかぎり毎晩の記録は低いまま", fontsize=12.5); fig.tight_layout()
    save(fig, "a3562_by_records.png", SRC + "。4,000通り")

    # 図3：置き方を変えた差
    v = [("主な置き方", m["diff"])] + [(r["name"], r["diff"]) for r in out["cases"]]; v.insert(1, ("毎晩がちょうど同じ時刻", e["diff"])); fig, ax = plt.subplots(figsize=(8.6, 5.2)); yy = np.arange(len(v))[::-1]
    for i, (name, r) in zip(yy, v):
        c = BLUE if name == "主な置き方" else BROWN if r[0] < 0 else GRAY
        ax.barh(i, r[0], .62, color=c); ax.plot(r[1:], [i, i], color=INK, lw=1); ax.text(r[2] + 1.2 if r[0] > 0 else r[1] - 1.2, i, f"{round_half_up(r[0], 1):.1f}".replace("-", "−"), va="center", ha="left" if r[0] > 0 else "right", fontsize=9.5)
    ax.set_yticks(yy); ax.set_yticklabels([n for n, _ in v], fontsize=9.5); ax.axvline(0, color=INK, lw=1); ax.set_xlim(-18, 103); ax.set_xlabel("ばらばら − 毎晩（ポイント。0より左は毎晩のほうが高い）")
    for c, lab in ((BLUE, "主な置き方"), (GRAY, "置き方を変えた確かめ"), (BROWN, "逆になる例")):
        ax.barh([0], [0], color=c, label=lab)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("差は置き方で大きく動き、試す範囲を絞ると向きが変わる（40回）", fontsize=12)
    save(fig, "a3562_cases.png", SRC + "。4,000通り。細い線は幅")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), out["naive_night"])


if __name__ == "__main__":
    main()
