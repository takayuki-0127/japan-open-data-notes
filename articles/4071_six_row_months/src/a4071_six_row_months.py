"""記事4071：1週間を1段に書く月の表で、6段要る月と、6段の月が1年に4回ある年を数える"""
import csv, json, time
from collections import Counter
from common import *

NO = 4071
SRC = f"出典：作成者が置いた架空の暦（記事{NO}）"
GATHER = (30,) * 7 + (31,) * 5
GATHER_31 = (31,) * 5 + (30,) * 7
TURN = (31, 29, 31, 30, 31, 30, 31, 30, 31, 30, 31, 30)
CYCLE = {"4年ごと": 28, "400年に97回": 400, "33年に8回": 231, "128年に31回": 896}
r4 = lambda v: round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def rows_needed(start, days, first_day):
    """月の表の段の数。first_day は週の始まりの曜日（0＝月曜 … 6＝日曜）"""
    return -(-((weekday(start) - first_day) % 7 + days) // 7)


def table(r):
    """r：年×12 の段の数"""
    n = len(r); c = Counter((r == 6).sum(1).tolist())
    return {"years": n, "six_row_months": int((r == 6).sum()), "six_row_pct": r4(100 * (r == 6).mean()), "four_row_months": int((r == 4).sum()), "four_row_pct": r4(100 * (r == 4).mean()), "years_by_count": {str(q): c.get(q, 0) for q in range(5)}, "years_pct": {str(q): r4(100 * c.get(q, 0) / n) for q in range(5)}}


def written(start, days, first_day):
    """別の作り：1日ずつ、左の端の曜日が来たら次の段に移って書き、使った段を数える"""
    line = 1
    for q in range(1, days):
        if (start + q) % 7 == first_day: line += 1
    return line


def main():
    t0 = time.time(); fc = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}}
    start, days = month_table(); r = rows_needed(start, days, 6); six = r == 6; y = np.arange(1, YEARS + 1); lp = leap_97(y); f = weekday(start[:, 0])
    out["formula"] = {"month_31_pct": r4(200 / 7), "month_30_pct": r4(100 / 7), "all_months_pct": r4(100 * (7 * 2 / 7 + 4 / 7) / 12)}
    out["main_sunday_first"] = table(r)
    out["by_first_day"] = {WEEK[w]: table(rows_needed(start, days, w)) for w in (6, 0, 1, 2, 3, 4, 5)}
    # 年の形14通り
    shapes = []
    for leap in (False, True):
        for w in (6, 0, 1, 2, 3, 4, 5):
            at = np.flatnonzero((f == w) & (lp == leap)); shapes.append(["閏年" if leap else "平年", WEEK[w], len(at), int(six[at[0]].sum()), "・".join(str(m + 1) for m in np.flatnonzero(six[at[0]])), int((r[at[0]] == 4).sum())]); assert (r[at] == r[at[0]]).all()
    out["year_shapes"] = [dict(zip(("kind", "first_day", "years", "six_row_months", "which", "four_row_months"), s)) for s in shapes]
    four = np.flatnonzero(six.sum(1) == 4); out["years_with_4"] = {"years": (four + 1).tolist(), "months": (np.flatnonzero(six[four[0]]) + 1).tolist(), "gaps": dict(sorted(Counter(np.diff(np.append(four, four[0] + 400)).tolist()).items()))}
    both = np.concatenate([six, six]).sum(1) == 4; roll = [int(both[a:a + 100].sum()) for a in range(400)]; out["years_with_4_in_100"] = [min(roll), max(roll)]
    out["by_month_six_pct"] = [r4(v) for v in 100 * six.mean(0)]
    six2 = np.concatenate([six.ravel(), six.ravel()]); g = np.diff(np.flatnonzero(six2))[:int(six.sum())]; n = len(g); out["gap_to_next_six"] = {str(q): [c, r4(100 * c / n)] for q, c in sorted(Counter(g.tolist()).items())}
    r42 = np.concatenate([r.ravel(), r.ravel()]) == 4; g = np.diff(np.flatnonzero(r42))[:int((r == 4).sum())]; out["gap_to_next_four_row_years"] = {str(q // 12): c for q, c in sorted(Counter(g.tolist()).items())}; assert (g % 12 == 0).all()
    # 400年のあとは同じ並びがくり返す
    s8, d8 = month_table(800); out["next_400_years_same"] = bool((rows_needed(s8, d8, 6)[400:] == r).all())
    # 決まりを変える
    ch = out["changed"] = {}
    for n0, rule in LEAP_RULES.items(): s, d = month_table(CYCLE[n0], rule); assert year_starts(CYCLE[n0], rule)[-1] % 7 == 0; ch["閏日の決まり：" + n0] = table(rows_needed(s, d, 6))
    for n0, md, add in (("30日の月を先に集める", GATHER, 11), ("31日の月を先に集める", GATHER_31, 11), ("31日と30日を交互", TURN, 1)):
        s, d = month_table(400, leap_97, md, add); ch[n0] = table(rows_needed(s, d, 6)); v = [table(rows_needed(s, d, w)) for w in range(7)]
        ch[n0]["range_7_first_days"] = {"six_row_pct": [min(q["six_row_pct"] for q in v), max(q["six_row_pct"] for q in v)], "years_4_pct": [min(q["years_pct"]["4"] for q in v), max(q["years_pct"]["4"] for q in v)], "years_3_pct": [min(q["years_pct"]["3"] for q in v), max(q["years_pct"]["3"] for q in v)]}
    # 1年を何月から数えるか（399年分）
    flat = r.ravel(); out["year_from_month"] = {str(m + 1): table(flat[m:m + 399 * 12].reshape(399, 12)) for m in range(12)}
    # 31日の月7つ・30日の月4つ・28日の2月の、全部の並べ方（7つの曜日・平年と閏年の14の形で）
    from itertools import combinations
    share = Counter(); none4 = 0; kinds = 0; pcts = []
    weight = {(bool(l), int(w)): int(((f == w) & (lp == l)).sum()) for l in (False, True) for w in range(7)}
    for c in combinations([0] + list(range(2, 12)), 7):
        md = [30] * 12; md[1] = 28
        for q in c: md[q] = 31
        n4 = n6 = 0
        for l in (False, True):
            dd = np.array(md); dd[1] += l; st = np.concatenate([[0], np.cumsum(dd)[:-1]])
            for w in range(7):
                z = (-(-((w + st - 6) % 7 + dd) // 7) == 6).sum(); n4 += weight[(l, w)] * (z >= 4); n6 += weight[(l, w)] * int(z)
        kinds += 1; none4 += n4 == 0; share[r4(n4 / 4)] += 1; pcts.append(n6 / 48)
    out["all_orders_of_31_day_months"] = {"orders": kinds, "orders_with_no_4_year": int(none4), "years_4_or_more_pct_min_max": [min(share), max(share)], "years_4_or_more_pct_orders": {str(k): v for k, v in sorted(share.items())}, "six_row_pct_min_max": [r4(min(pcts)), r4(max(pcts))]}
    bad = sum(written(int(start[a, m]), int(days[a, m]), w) != int(rows_needed(start[a, m], days[a, m], w)) for a in range(400) for m in range(12) for w in (6, 0)); bad = int(bad); out["check_written_day_by_day"] = {"months": 9600, "different": bad}
    write(RES / "changed.csv", ["決まり", "見た年数", "6段の月（%）"] + [f"6段の月が{q}回の年（%）" for q in range(5)], [[n0, t["years"], t["six_row_pct"]] + [t["years_pct"][str(q)] for q in range(5)] for n0, t in [(w + "曜始まり", t) for w, t in out["by_first_day"].items()] + list(ch.items()) + [(f"1年を{m}月から数える", t) for m, t in out["year_from_month"].items()]])
    write(RES / "year_shapes.csv", ["平年か閏年か", "年の始まりの曜日", "400年の中の年の数", "6段の月（回）", "6段の月", "4段の月（回）"], shapes)
    write(DATA / "months.csv", ["年", "月", "1日の曜日", "日数", "段の数（日曜始まり）"], [[a + 1, m + 1, WEEK[weekday(start[a, m])], int(days[a, m]), int(r[a, m])] for a in range(400) for m in range(12)])

    # 図1：4段・5段・6段の月の表
    pick = [np.argwhere(r == q)[0] for q in (4, 5)] + [np.argwhere(six & (days == 31))[0], np.argwhere(six & (days == 30))[0]]; fig, axes = plt.subplots(1, 4, figsize=(13, 3.9))
    for ax, (a, m) in zip(axes, pick):
        lead = int((weekday(start[a, m]) - 6) % 7); n = int(r[a, m])
        for q in range(int(days[a, m])):
            row, col = divmod(lead + q, 7); ax.add_patch(plt.Rectangle((col, -row - 1), .92, .88, facecolor=BLUE if row == 5 else LIGHT, edgecolor="none")); ax.text(col + .46, -row - .56, str(q + 1), ha="center", va="center", fontsize=9.5, color="white" if row == 5 else INK)
        for c, w in enumerate("日月火水木金土"): ax.text(c + .46, .15, w, ha="center", fontsize=10)
        ax.set_xlim(-.1, 7.1); ax.set_ylim(-6.1, .7); ax.axis("off"); ax.set_title(f"年{a + 1}の{m + 1}月（{days[a, m]}日）：{n}段", fontsize=12)
    save(fig, f"a{NO}_examples.png", SRC + "。濃い青が6段目。どれも、年1から見て始めに出る月")

    # 図2：1年に何回あるか、始まりの曜日ごと
    fig, ax = plt.subplots(figsize=(9.6, 4.6)); x = np.arange(7); nm = [s[1] for s in shapes[:7]]
    for j, (lab, col) in enumerate((("平年", LIGHT), ("閏年", BROWN))):
        t = shapes[7 * j:7 * j + 7]; ax.bar(x + (j - .5) * .4, [s[3] for s in t], .38, color=col, label=lab)
        for a, s in zip(x, t): ax.text(a + (j - .5) * .4, s[3] + .06, f"{s[3]}回\n（{s[2]}年）", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([w + "曜" for w in nm]); ax.set_xlabel("年の始まりの曜日"); ax.set_ylabel("6段の月（1年の回数）"); ax.set_yticks(range(5)); ax.set_ylim(0, 5.3); ax.legend(loc="upper left", ncol=2); ax.set_title("6段の月が4回あるのは、土曜で始まる閏年だけ（日曜始まりの表、1年は1月から）"); save(fig, f"a{NO}_year_shapes.png", SRC + "。（ ）の中は400年のうちの年の数")

    # 図3：31日の月の並べ方を替える
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1, 2]}); T = [("もとの並び", out["main_sunday_first"], BLUE), ("30日の月を\n先に集める", ch["30日の月を先に集める"], GRAY), ("31日と30日を\n交互", ch["31日と30日を交互"], "#d3d2cc")]
    for i, (n0, t, col) in enumerate(T): ax[0].bar(i, t["six_row_pct"], .6, color=col); ax[0].text(i, t["six_row_pct"] + .5, f"{round_half_up(t['six_row_pct'], 1)}%", ha="center")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([t[0] for t in T], fontsize=9.5); ax[0].set_ylim(0, 27); ax[0].set_ylabel("6段の月（%）"); ax[0].set_title("6段の月の割合の差は、1ポイントほど")
    for i, (n0, t, col) in enumerate(T):
        v = [t["years_pct"][str(q)] for q in range(1, 5)]; p = np.arange(1, 5) + (i - 1) * .28; ax[1].bar(p, v, .26, color=col, label=n0.replace("\n", ""))
        for a, w in zip(p, v): ax[1].text(a, w + 1, f"{round_half_up(w, 1)}", ha="center", fontsize=9)
    ax[1].set_xticks(range(1, 5)); ax[1].set_xticklabels([f"{q}回" for q in range(1, 5)]); ax[1].set_xlabel("1年のうちの6段の月の回数"); ax[1].set_ylabel("年の割合（%）"); ax[1].set_ylim(0, 72); ax[1].legend(loc="upper right", fontsize=9.5); ax[1].set_title("1年に何回あるかは、並べ方で大きく動く")
    fig.tight_layout(); save(fig, f"a{NO}_orders.png", SRC + "。日曜始まりの表、400年")
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({q: v for q, v in out.items() if q != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"], "%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
