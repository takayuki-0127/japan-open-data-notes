"""記事4072：満月が2回ある月と、1年に2度そうなる年を、100年ずつ数える"""
import csv, json, time
from collections import Counter
from common import *

NO = 4072
SRC = f"出典：作成者が置いた架空の暦（記事{NO}）。月の動きは近い式の値"
HOURS = [h / 24 for h in range(24)]
GATHER = (30,) * 7 + (31,) * 5
TURN = (31, 29, 31, 30, 31, 30, 31, 30, 31, 30, 31, 30)
ORDERS = (("もとの並び", MONTH_DAYS, 1), ("30日の月を先に集める", GATHER, 11), ("31日と30日を交互", TURN, 1))
r4 = lambda v: round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def fulls(shift=SHIFT, a=0, n=100, rule=leap_97, md=MONTH_DAYS, add=1, when=lambda k: moon_time(k, full=True)):
    """年a＋1 から n 年の、月ごとの満月の回数（n×12）"""
    s, _ = month_table(a + n + 1, rule, md, add); x = day_of(when(moon_numbers(a + n + 2)), shift); at = np.searchsorted(s.ravel(), x, side="right") - 1
    return np.bincount(at[at >= 0], minlength=s.size)[a * 12:(a + n) * 12].reshape(n, 12)


def tell(c):
    two = (c == 2).sum(1)
    return {"months_with_2": int((c == 2).sum()), "years_with_2_such": int((two == 2).sum()), "years_with_3_such": int((two > 2).sum()), "months_with_0": int((c == 0).sum()), "full_moons": int(c.sum())}


def spread(cs):
    t = [tell(c) for c in cs]; out = {"ways": len(t)}
    for q in ("months_with_2", "years_with_2_such", "years_with_3_such", "months_with_0"):
        v = [x[q] for x in t]; out[q] = {"min": min(v), "max": max(v), "mean": r4(np.mean(v)), "ways": {str(a): b for a, b in sorted(Counter(v).items())}}
    return out


def day_by_day(years):
    """別の作り：暦を1日ずつめくり、その日の間に満月の時刻があれば、その月に1を足す"""
    t = moon_time(moon_numbers(years), full=True).tolist(); j = next(i for i, v in enumerate(t) if v + SHIFT >= 0); day, out = 0, []
    for y in range(1, years + 1):
        leap = y % 400 == 0 or (y % 4 == 0 and y % 100 != 0); row = []
        for m, n in enumerate(MONTH_DAYS):
            got = 0
            for _ in range(n + (leap and m == 1)):
                if day <= t[j] + SHIFT < day + 1: got += 1; j += 1
                day += 1
            row.append(got)
        out.append(row)
    return np.array(out)


def main():
    t0 = time.time(); fc = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}}
    c, c4 = fulls(), fulls(n=400); out["main_years_1_100"] = tell(c); out["main_years_1_100"]["years_with_2"] = (np.flatnonzero((c == 2).sum(1) == 2) + 1).tolist(); out["years_1_400"] = tell(c4)
    out["formula"] = {"extra_full_moons_100_years": r4(100 * (365.2425 / MONTH - 12)), "average_month_days": r4(365.2425 / 12)}
    # 区切り24通り × 100年ずつ4つ
    rows = []
    for a in (0, 100, 200, 300):
        for h, sh in enumerate(HOURS): t = tell(fulls(sh, a)); rows.append([a + 1, a + 100, h, t["months_with_2"], t["years_with_2_such"], t["months_with_0"]])
    out["years_1_100_24_hours"] = spread([fulls(sh) for sh in HOURS]); out["orders"] = {}
    for n0, md, add in ORDERS: out["orders"][n0] = {"main": tell(fulls(md=md, add=add)), "ways_96": spread([fulls(sh, a, md=md, add=add) for a in (0, 100, 200, 300) for sh in HOURS])}
    out["ways_96"] = out["orders"]["もとの並び"]["ways_96"]
    allc = [fulls(sh, n=400) for sh in HOURS]; out["years_1_400_24_hours"] = spread(allc)
    out["next_400_years"] = {str(a + 1): tell(fulls(a=a, n=400)) for a in (0, 400, 800, 1200, 1600)}
    out["changed_1_100"] = {"平均の長さの満月": tell(fulls(when=lambda k: moon_mean(np.asarray(k) + .5))), "項を増やした式": tell(fulls(when=lambda k: moon_time_fine(k, full=True))), **{"閏日の決まり：" + n0: tell(fulls(rule=r)) for n0, r in LEAP_RULES.items()}}
    # 続く100年を1年ずつずらす（区切り9時間だけと、24通りの全部）
    slide = lambda q: np.array([[int(v[i:i + 100].sum()), int((v[i:i + 100] == 2).sum())] for v in [(q == 2).sum(1)] for i in range(301)]); out["any_100_years_in_400"] = {}
    for n0, qs in (("main_hour", [c4]), ("24_hours", allc)):
        v = np.concatenate([slide(q) for q in qs]); w2 = Counter(v[:, 1].tolist()); out["any_100_years_in_400"][n0] = {"ways": len(v), "months_with_2": [int(v[:, 0].min()), int(v[:, 0].max())], "years_with_2_such": [int(v[:, 1].min()), int(v[:, 1].max())], "years_with_2_such_ways": {str(a): b for a, b in sorted(w2.items())}, "outside_40_45_pct": r4(100 * ((v[:, 0] < 40) | (v[:, 0] > 45)).mean()), "outside_3_7_pct": r4(100 * ((v[:, 1] < 3) | (v[:, 1] > 7)).mean())}
    two = (c4 == 2).sum(1)
    # 1年に2度あるのは、いつか
    y2 = two == 2; feb0 = c4[:, 1] == 0; out["years_with_2_in_400"] = {"years": (np.flatnonzero(y2) + 1).tolist(), "feb_without": (np.flatnonzero(feb0) + 1).tolist(), "months_without_other_than_feb": int((np.delete(c4, 1, 1) == 0).sum()), "pairs": {"・".join(str(m + 1) + "月" for m in np.flatnonzero(c4[y] == 2)): 0 for y in np.flatnonzero(y2)}}
    for y in np.flatnonzero(y2): out["years_with_2_in_400"]["pairs"]["・".join(str(m + 1) + "月" for m in np.flatnonzero(c4[y] == 2))] += 1
    n13 = c4.sum(1); out["full_moons_in_a_year_400"] = {str(q): int((n13 == q).sum()) for q in sorted(set(n13.tolist()))}; out["feb_without_but_not_two"] = {str(y + 1): int(n13[y]) for y in np.flatnonzero(feb0 & ~y2)}; out["full_moons_in_years_with_2"] = sorted({int(n13[y]) for y in np.flatnonzero(y2)})
    z, pairs = Counter(), Counter()
    for q in allc:
        a, b = (q == 2).sum(1) == 2, q[:, 1] == 0; z["both"] += int((a & b).sum()); z["two_but_feb_has"] += int((a & ~b).sum()); z["feb_none_but_not_two"] += int((~a & b).sum())
        for y in np.flatnonzero(a): pairs["・".join(str(m + 1) + "月" for m in np.flatnonzero(q[y] == 2))] += 1
    out["years_with_2_24_hours_400_years"] = {**dict(z), "pairs": dict(sorted(pairs.items(), key=lambda v: -v[1])), "months_without_other_than_feb": int(sum((np.delete(q, 1, 1) == 0).sum() for q in allc))}
    out["by_month_400"] = [int(v) for v in (c4 == 2).sum(0)]; g = np.diff(np.flatnonzero((c4 == 2).ravel())); out["gap_months_400"] = {str(q): n for q, n in sorted(Counter(g.tolist()).items())}
    g = np.diff(np.flatnonzero((c == 2).ravel())); out["gap_months_100"] = {str(q): n for q, n in sorted(Counter(g.tolist()).items())}
    # 1年を何月から数えるか（年1〜400から399年）
    fl = c4.ravel(); out["year_from_month"] = {str(m + 1): int(((fl[m:m + 4788].reshape(399, 12) == 2).sum(1) == 2).sum()) for m in range(12)}
    ft = moon_time(moon_numbers(400), full=True); g = np.diff(ft); out["full_to_full_days"] = [r4(g.min()), r4(g.max())]; out["shortest_13_rounds_days"] = r4((ft[13:] - ft[:-13]).min())
    alt = day_by_day(400); out["check_day_by_day"] = {"months": 4800, "different": int((alt != c4).sum())}
    write(RES / "settings_96.csv", ["始めの年", "終わりの年", "区切り（時間）", "満月が2回の月（回）", "1年に2度ある年（年）", "満月のない月（回）"], rows)
    write(RES / "changed.csv", ["決まり（年1〜100、区切り9時間）", "満月が2回の月（回）", "1年に2度ある年（年）", "満月のない月（回）"], [[n0, t["months_with_2"], t["years_with_2_such"], t["months_with_0"]] for n0, t in [(n0, v["main"]) for n0, v in out["orders"].items()] + list(out["changed_1_100"].items())])
    write(DATA / "full_moons_by_month.csv", ["年"] + [f"{m}月の満月（回）" for m in range(1, 13)], [[y + 1] + [int(v) for v in c4[y]] for y in range(400)])

    # 図1：100年×12か月
    fig, ax = plt.subplots(figsize=(12, 3.9)); 
    for y in range(100):
        for m in range(12):
            v = c[y, m]; ax.add_patch(plt.Rectangle((y + .56, m + .56), .88, .88, facecolor=BROWN if v == 2 else LIGHT if v == 0 else "#f0efec", edgecolor="none"))
    for y in out["main_years_1_100"]["years_with_2"]: ax.annotate(f"年{y}", (y, .45), (y, -.75), ha="center", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=1))
    ax.set_xlim(.4, 100.6); ax.set_ylim(12.6, -1.1); ax.set_yticks(range(1, 13)); ax.set_yticklabels([f"{m}月" for m in range(1, 13)], fontsize=9); ax.set_xticks([1] + list(range(10, 101, 10))); ax.set_xlabel("年"); ax.spines[["left", "bottom"]].set_visible(False); ax.tick_params(length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BROWN, label="満月が2回"), Patch(color="#f0efec", label="1回"), Patch(color=LIGHT, label="満月なし")], ncol=3, loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=9.5, frameon=False); ax.set_title("年1〜100の1,200か月。上に年を書いた5年は、満月が2回ある月が1年に2度ある", fontsize=12); save(fig, f"a{NO}_100_years.png", SRC, y=-.1)

    # 図2：96通り
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3)); w = out["ways_96"]
    for ax, q, t, main_v, xl in ((axes[0], "months_with_2", "満月が2回ある月（100年の回数）", 43, "回"), (axes[1], "years_with_2_such", "1年に2度ある年（100年の年数）", 5, "年")):
        d = w[q]["ways"]; xs = range(w[q]["min"] - 1, w[q]["max"] + 2); ax.bar(xs, [d.get(str(v), 0) for v in xs], .7, color=GRAY); ax.bar([main_v], [d[str(main_v)]], .7, color=BROWN)
        for v in xs:
            if d.get(str(v)): ax.text(v, d[str(v)] + .7, str(d[str(v)]), ha="center", fontsize=10)
        ax.set_xticks(list(xs)); ax.set_xticklabels([f"{v}{xl}" for v in xs]); ax.set_ylabel("96通りのうちの数"); ax.set_ylim(0, 41); ax.set_title(t, fontsize=12)
    fig.suptitle("区切り24通り×100年ずつ4つ。茶色は年1〜100・区切り9時間の値が入る棒", fontsize=11, y=.98); fig.tight_layout(); save(fig, f"a{NO}_96_ways.png", SRC)

    # 図3：月の日数の並べ方
    fig, axes = plt.subplots(1, 3, figsize=(12, 4)); names = ["もとの\n並び", "30日の月を\n先に集める", "31日と30日を\n交互"]
    for ax, q, t, col in ((axes[0], "months_with_2", "満月が2回ある月（回）", BROWN), (axes[1], "years_with_2_such", "1年に2度ある年（年）", BROWN), (axes[2], "months_with_0", "満月のない月（回）", LIGHT)):
        for i, (n0, _, _) in enumerate(ORDERS):
            v = out["orders"][n0]["ways_96"][q]; ax.bar(i, v["mean"], .55, color=col if i == 0 else GRAY); ax.vlines(i, v["min"], v["max"], color=INK, lw=1.6); lab = f"{v['min']}〜{v['max']}" if v["min"] != v["max"] else str(v["min"]); ax.text(i, v["max"] * 1.02 + ax.get_ylim()[1] * .01, lab, ha="center", va="bottom", fontsize=10.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=9.5); ax.set_title(t, fontsize=12); ax.set_ylim(0, {"months_with_2": 52, "years_with_2_such": 8.4, "months_with_0": 9.4}[q])
    fig.suptitle("月の日数の並べ方を替えた100年の値（棒は96通りの平均、線と数字は幅）", fontsize=12, y=1.0); fig.tight_layout(); save(fig, f"a{NO}_orders.png", SRC)
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({q: v for q, v in out.items() if q != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"], "%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
