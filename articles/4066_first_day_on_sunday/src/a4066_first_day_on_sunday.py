"""4066 月の1日が日曜になる月が1年に1回・2回・3回ある年は、400年のうち何%ずつなのか？（暦の合わせ方）

架空の暦（年1の始まりは月曜、閏日は400年に97回）を400年分並べ、1日が日曜になる月を年ごとに数える。乱数は使わない。
"""
import csv
import json
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
from common import (BLUE, BROWN, DATA, FIELD_EXPECTED, GRAY, INK, LEAP_RULES, LIGHT, MONTH_DAYS, RES, WEEK,
                    field_check, leap_97, month_table, rounded, save, weekday)

SRC = "出典：作成者が置いた架空の暦（記事4066）"
SUN = 6
CYCLE = {"4年ごと": 28, "400年に97回": 400, "33年に8回": 231, "128年に31回": 896}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def per_year(start, w=SUN):
    return (weekday(start) == w).sum(1)


def share(n):
    n = np.asarray(n).ravel()
    return {f"times_{k}": 100.0 * int((n == k).sum()) / n.size for k in range(5)}


def by_hand(years=400):
    """別の作り：1日ずつ曜日を進め、月の1日だけを見る"""
    w, out = 0, []
    for y in range(1, years + 1):
        leap = y % 400 == 0 or (y % 4 == 0 and y % 100 != 0)
        c = 0
        for m, d in enumerate(MONTH_DAYS):
            for i in range(d + (1 if m == 1 and leap else 0)):
                if i == 0 and w == SUN:
                    c += 1
                w = (w + 1) % 7
        out.append(c)
    return np.array(out)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    start, days = month_table()
    n = per_year(start)
    out["main"] = {**share(n), **{f"years_{k}": int((n == k).sum()) for k in range(4)}}
    out["by_hand_differences"] = int((by_hand() != n).sum())

    # ---- 7つの曜日 ----
    week = [{"weekday": WEEK[w], **share(per_year(start, w))} for w in range(7)]
    write_csv(RES / "by_weekday.csv", week)
    out["weekdays"] = {f"times_{k}": {"min": min(r[f"times_{k}"] for r in week), "max": max(r[f"times_{k}"] for r in week),
                                      "mean": float(np.mean([r[f"times_{k}"] for r in week]))} for k in range(5)}

    # ---- 年の形14通り ----
    first, leap = weekday(start[:, 0]), leap_97(np.arange(1, 401))
    shapes = []
    for lp in (False, True):
        for w in range(7):
            i = np.flatnonzero((first == w) & (leap == lp))
            m = np.flatnonzero(weekday(start[i[0]]) == SUN) + 1
            shapes.append({"kind": "閏年" if lp else "平年", "year_starts_on": WEEK[w], "years_in_400": len(i), "times": len(m),
                           "months": "・".join(str(v) for v in m)})
    write_csv(RES / "fourteen_shapes.csv", shapes)
    out["shapes"] = shapes

    # ---- 決まりを変える ----
    var = [{"variant": "もと（400年に97回）", "years": 400, **share(n)}]
    for name, r in LEAP_RULES.items():
        if name != "400年に97回":
            s, d = month_table(CYCLE[name], r)
            assert int(d.sum()) % 7 == 0
            var.append({"variant": f"閏日の決まりが{name}", "years": CYCLE[name], **share(per_year(s))})
    for name, md, add in (("31日と30日を交互（2月29日・閏年30日）", (31, 29, 31, 30, 31, 30, 31, 30, 31, 30, 31, 30), 1),
                          ("30日の月を先に集める（30日7か月・31日5か月）", (30,) * 7 + (31,) * 5, 11),
                          ("31日の月を先に集める（31日5か月・30日7か月）", (31,) * 5 + (30,) * 7, 11)):
        s, d = month_table(400, leap_97, md, add)
        var.append({"variant": name, "years": 400, **share(per_year(s))})
        var.append({"variant": name + "・7つの曜日の平均", "years": 400, **share([per_year(s, w) for w in range(7)])})
    write_csv(RES / "variants.csv", var)
    out["variants"] = var

    # ---- 何月から1年を数えるか ----
    flat = weekday(start.ravel()) == SUN
    from_month = []
    for m in range(12):
        years = 400 if m == 0 else 399
        from_month.append({"year_from_month": m + 1, "years": years, **share(flat[m:m + years * 12].reshape(years, 12).sum(1))})
    write_csv(RES / "year_from_month.csv", from_month)
    out["from_month"] = from_month

    # ---- 短い間だけ見る ----
    win = []
    for y in (10, 28, 50, 100, 200):
        p = [share(n[a:a + y]) for a in range(400 - y + 1)]
        t = [int(n[a:a + y].sum()) for a in range(400 - y + 1)]
        win.append({"years_seen": y, "starts": len(t),
                    **{f"times_{k}_{q}": f(v[f"times_{k}"] for v in p) for k in (1, 2, 3) for q, f in (("min", min), ("max", max))},
                    "total_min": min(t), "total_max": max(t), "total_mean": float(np.mean(t))})
    write_csv(RES / "short_windows.csv", win)
    out["windows"] = win
    ten = Counter(int(n[a:a + 10].sum()) for a in range(391))
    out["ten_year_totals"] = {str(k): ten[k] for k in sorted(ten)}

    # ---- 次の「1日が日曜の月」まで ----
    at = np.flatnonzero(flat)
    gap = np.diff(np.append(at, at[0] + 4800))        # 400年のあとは同じ並びがくり返す
    g = Counter(gap.tolist())
    out["gaps_months"] = {str(k): 100.0 * g[k] / len(gap) for k in sorted(g)}
    out["sunday_months"] = {"count": int(len(at)), "share": 100.0 * len(at) / 4800}

    with open(RES / "a4066_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(DATA / "times_by_year.csv", [{"year": y + 1, "leap": int(leap[y]), "year_starts_on": WEEK[first[y]], "times_sunday": int(n[y])}
                                          for y in range(400)])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, k in enumerate((1, 2, 3)):
        v = out["main"][f"times_{k}"]
        ax.bar(i, v, color=BLUE, width=0.55, label="日曜" if i == 0 else None)
        ax.text(i, v + 2.4, f"{v:.2f}%\n（{out['main'][f'years_{k}']}年）", ha="center", va="bottom", fontsize=11)
        ax.scatter(i + 0.36 + np.arange(6) * 0.022, [r[f"times_{k}"] for r in week[:6]], color=GRAY, s=18, label="ほかの6つの曜日" if i == 0 else None)
        ax.plot([i - 0.3, i + 0.5], [(300 / 7, 300 / 7, 100 / 7)[i]] * 2, color=INK, ls=":", lw=1.4, label="年の形14通りが同じ年数ずつなら（式）" if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1回の年", "2回の年", "3回の年"]); ax.set_ylim(0, 60); ax.set_ylabel("400年のうちの割合（%）")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5); ax.set_title("1日が日曜になる月は、1年に何回あるか（1月から数える）")
    save(fig, "a4066_times_per_year.png", SRC)

    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, kind, c in zip(axes, ("平年", "閏年"), (LIGHT, BROWN)):
        r = [s for s in shapes if s["kind"] == kind]
        ax.bar(range(7), [s["years_in_400"] for s in r], color=c, width=0.65)
        for i, s in enumerate(r):
            ax.text(i, s["years_in_400"] + (0.6 if kind == "平年" else 0.2), f"{s['years_in_400']}年", ha="center", fontsize=10)
        ax.set_xticks(range(7)); ax.set_xticklabels([f"{s['year_starts_on']}\n{s['times']}回" for s in r])
        ax.set_title(kind); ax.set_ylim(0, 52 if kind == "平年" else 17.5); ax.set_ylabel("400年のうちの年数")
        ax.set_xlabel("年の始まりの曜日と、1日が日曜になる月の回数")
    fig.suptitle("年の形は14通り。来る年数は少しずつ違う", y=1.0); fig.tight_layout()
    save(fig, "a4066_fourteen_shapes.png", SRC + "。2つの図で縦軸の目盛りは違う")

    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    bottom = np.zeros(12)
    for k, c, h in ((0, INK, None), (1, "#cfe2f8", None), (2, "#7fb0ea", None), (3, BLUE, None)):
        v = np.array([r[f"times_{k}"] for r in from_month])
        ax.bar(range(12), v, bottom=bottom, color=c, width=0.72, label=f"{k}回の年", edgecolor="white", lw=0.6)
        for i in range(12):
            if v[i] > 6 or (k == 0 and v[i] > 0):
                ax.text(i, bottom[i] + v[i] / 2 - (0.2 if k == 0 else 0), f"{v[i]:.1f}", ha="center", va="center", fontsize=8.5 if v[i] > 6 else 6.5, color=INK if k else "white")
        bottom += v
    ax.set_xticks(range(12)); ax.set_xticklabels([f"{m}月" for m in range(1, 13)]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100); ax.set_ylabel("割合（%）"); ax.set_xlabel("1年を何月から数えるか")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title("1年の数え始めを替えると、1回もない年が出る月がある")
    save(fig, "a4066_year_from_month.png", SRC + "。6%以下の割合は、0回の年だけ数字を書いた", y=-0.12)


if __name__ == "__main__":
    main()
