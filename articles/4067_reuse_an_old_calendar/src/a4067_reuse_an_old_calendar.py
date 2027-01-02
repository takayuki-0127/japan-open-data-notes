"""4067 使い終わった暦を、日付も曜日もそのまま使える次の年は、平年の暦と閏年の暦で何年後なのか、いちばん多い年数は何%を占めるのか？（暦の合わせ方）

始まりの曜日と、平年か閏年かが両方同じ、いちばん近い次の年をさがす。暦の並びはひと回りごとにくり返すので、
ひと回りの終わりの年は、次の回りの始めへ続けて数える。乱数は使わない。
"""
import csv
import json
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
from common import (BLUE, BROWN, DATA, FIELD_EXPECTED, INK, LEAP_RULES, LIGHT, MONTH_DAYS, RES, WEEK,
                    field_check, leap_97, rounded, save, weekday, year_starts)

SRC = "出典：作成者が置いた架空の暦（記事4067）"
CYCLE = {"400年に97回": 400, "4年ごと": 28, "33年に8回": 231, "128年に31回": 896}
KIND = {False: "平年の暦", True: "閏年の暦"}


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n", restval="0")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def shape(rule, cycle, part="1年全部"):
    """年ごとの、暦の形（同じ値なら同じ暦が使える）と、閏年かどうか"""
    s = year_starts(cycle, rule)
    assert int(s[-1]) % 7 == 0
    leap = np.asarray(rule(np.arange(1, cycle + 1))).astype(bool)
    first = weekday(s[:-1])
    if part == "1年全部":
        return first + 7 * leap, leap
    return (first if part == "1〜2月だけ" else (first + leap) % 7), leap


def waits(key):
    """次に同じ形が来るまでの年数（ひと回りの先へ続ける）"""
    n = len(key)
    return np.array([next(j for j in range(1, n + 1) if key[(i + j) % n] == key[i]) for i in range(n)])


def by_hand():
    """別の作り：月の1日と12月の終わりの日の曜日を全部書き出し、13個とも同じ次の年をさがす"""
    day, pages = 0, []
    for y in range(1, 801):
        leap = y % 400 == 0 or (y % 4 == 0 and y % 100 != 0)
        p = []
        for m, d in enumerate(MONTH_DAYS):
            p.append(day % 7)
            day += d + (1 if m == 1 and leap else 0)
        pages.append(tuple(p + [(day - 1) % 7]))
    return np.array([next(j for j in range(1, 401) if pages[i + j] == pages[i]) for i in range(400)])


def share(w):
    c = Counter(w.tolist())
    return {k: 100.0 * c[k] / len(w) for k in sorted(c)}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    key, leap = shape(leap_97, 400)
    w = waits(key)
    out["by_hand_differences"] = int((by_hand() != w).sum())
    out["main"] = {KIND[lp]: {"calendars": int((leap == lp).sum()), "share": {str(k): v for k, v in share(w[leap == lp]).items()},
                              "years": {str(k): int(v) for k, v in sorted(Counter(w[leap == lp].tolist()).items())},
                              "mean_wait": float(w[leap == lp].mean())} for lp in (False, True)}
    out["both_together"] = {str(k): v for k, v in share(w).items()}

    # ---- 閏日の決まりを変える ----
    rules, by_rule = [], {}
    for name, cyc in CYCLE.items():
        k, lp_ = shape(LEAP_RULES[name], cyc)
        v = waits(k)
        for lp in (False, True):
            s = by_rule[name, lp] = share(v[lp_ == lp])
            rules.append({"rule": name, "cycle_years": cyc, "kind": KIND[lp], "calendars": int((lp_ == lp).sum()),
                          "mean_wait": float(v[lp_ == lp].mean()), "top_wait": max(s, key=s.get), "top_share": max(s.values()),
                          **{f"after_{a}": b for a, b in s.items()}})
    write_csv(RES / "by_leap_rule.csv", rules)
    out["rules"] = rules

    # ---- 1年の一部だけ ----
    part = []
    for p in ("1年全部", "1〜2月だけ", "3〜12月だけ"):
        k, _ = shape(leap_97, 400, p)
        v = waits(k)
        for lp in (False, True):
            part.append({"part": p, "kind": KIND[lp], "mean_wait": float(v[leap == lp].mean()), **{f"after_{a}": b for a, b in share(v[leap == lp]).items()}})
    write_csv(RES / "part_of_year.csv", part)
    out["parts"] = part

    # ---- 「ちょうどg年後にも使えるか」 ----
    usable = [{"years_later": g, **{KIND[lp]: float(100.0 * (np.roll(key, -g) == key)[leap == lp].mean()) for lp in (False, True)}}
              for g in (5, 6, 11, 12, 17, 28, 40, 400)]
    write_csv(RES / "usable_after.csv", usable)
    out["usable_after"] = usable

    # ---- 100年ごと・始まりの曜日ごと ----
    cen = []
    for a in range(0, 400, 100):
        for lp in (False, True):
            m = leap[a:a + 100] == lp
            cen.append({"years": f"年{a + 1}〜{a + 100}", "kind": KIND[lp], "calendars": int(m.sum()), **{f"after_{k}": v for k, v in share(w[a:a + 100][m]).items()}})
    write_csv(RES / "by_century.csv", cen)
    out["by_century"] = cen
    first3 = w[:300][leap[:300]]
    out["leap_calendars_year_1_to_300"] = {"calendars": len(first3), "share": {str(k): v for k, v in share(first3).items()}}
    # 28年の間に、4で割り切れるのに閏日を入れない年（100・200・300）がまたがるか
    y = np.arange(1, 401)
    skip = np.array([any((a < s <= a + 28) for s in (100, 200, 300, 500, 600, 700)) for a in y])
    lw = w[leap]
    out["skip_inside_28_years"] = {"leap_with_skip": int((leap & skip).sum()), "leap_without_skip": int((leap & ~skip).sum()),
                                   "wait_28_without_skip": int(((w == 28) & leap & ~skip).sum()), "wait_28_with_skip": int(((w == 28) & leap & skip).sum())}
    assert len(lw) == 97

    # ---- 数え足し：使い終わった暦をためておく ----
    long = np.concatenate([key, key])
    done, done7, new28 = [], [], []
    for a in range(400):
        seen, n28 = set(), 0
        t14 = t7 = None
        for j in range(400):
            v = int(long[a + j])
            if v not in seen:
                seen.add(v)
                if j < 28:
                    n28 += 1
                if t7 is None and sum(x < 7 for x in seen) == 7:
                    t7 = j + 1
                if len(seen) == 14:
                    t14 = j + 1
                    break
        done.append(t14); done7.append(t7); new28.append(n28)
    done, done7, new28 = map(np.array, (done, done7, new28))
    out["stock"] = {"from_year_1": {"all_14_by_year": int(done[0]), "all_7_common_by_year": int(done7[0])},
                    "all_14_by_year": {"min": int(done.min()), "median": float(np.median(done)), "mean": float(done.mean()), "max": int(done.max())},
                    "all_7_common_by_year": {"min": int(done7.min()), "median": float(np.median(done7)), "mean": float(done7.mean()), "max": int(done7.max())},
                    "all_14_within_28_years_percent": float(100 * (done <= 28).mean()),
                    "new_shapes_in_28_years": {str(k): int(v) for k, v in sorted(Counter(new28.tolist()).items())}}
    write_csv(DATA / "stock_by_start_year.csv", [{"start_year": a + 1, "all_7_common_by_year": int(done7[a]), "all_14_by_year": int(done[a]), "new_shapes_in_28_years": int(new28[a])} for a in range(400)])
    write_csv(DATA / "wait_by_year.csv", [{"year": a + 1, "kind": KIND[bool(leap[a])], "year_starts_on": WEEK[key[a] % 7], "years_until_reuse": int(w[a])} for a in range(400)])

    with open(RES / "a4067_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, lp, c in zip(axes, (False, True), (LIGHT, BROWN)):
        s = by_rule["400年に97回", lp]
        ax.bar(range(len(s)), s.values(), color=c, width=0.58)
        for i, v in enumerate(s.values()):
            ax.text(i, v + 1.4, f"{v:.1f}%", ha="center", fontsize=11)
        ax.set_xticks(range(len(s))); ax.set_xticklabels([f"{k}年後" for k in s]); ax.set_ylim(0, 90)
        ax.set_title(f"{KIND[lp]}（{int((leap == lp).sum())}年）")
    axes[0].set_ylabel("割合（%）"); fig.suptitle("同じ暦がそのまま使える、いちばん近い次の年", y=1.0); fig.tight_layout()
    save(fig, "a4067_next_same_calendar.png", SRC + "。閏日は400年に97回")

    # ---- 図2 ----
    fig, axes = plt.subplots(4, 1, figsize=(8.6, 8), sharex=True)
    for ax, name in zip(axes, ("400年に97回", "4年ごと", "33年に8回", "128年に31回")):
        s = by_rule[name, True]
        ax.bar(list(s), list(s.values()), color=BROWN, width=1.3)
        for k, v in s.items():
            ax.text(k, v + 4, f"{k}年後 {v:.1f}%", ha="center", fontsize=9.5)
        ax.set_ylim(0, 125); ax.set_yticks([0, 50, 100]); ax.set_title(f"閏日が{name}", loc="left", fontsize=11.5); ax.set_ylabel("割合（%）")
    axes[-1].set_xlim(0, 50); axes[-1].set_xlabel("閏年の暦が、次にそのまま使えるまでの年数")
    fig.suptitle("閏年の暦の「28年後」は、閏日の決まりで変わる", y=0.985); fig.tight_layout()
    save(fig, "a4067_leap_calendars_by_rule.png", SRC)

    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(1, 401)
    ax.plot(x, done, color=BROWN, lw=1.8, label="14種類が全部そろう年数")
    ax.plot(x, done7, color=BLUE, lw=1.8, label="平年の7種類がそろう年数")
    ax.axhline(28, color=INK, ls=":", lw=1.1); ax.text(402, 28, "28年", va="center", fontsize=9.5)
    ax.set_ylim(0, 60); ax.set_xlim(0, 400); ax.set_xlabel("ため始める年（年1からの番号）"); ax.set_ylabel("ため始めてからの年数")
    ax.legend(frameon=False, loc="upper left", ncol=2); ax.set_title("毎年の暦をためると、何年目で新しい暦がいらなくなるか")
    save(fig, "a4067_stock_of_calendars.png", SRC + "。閏日は400年に97回")


if __name__ == "__main__":
    main()
