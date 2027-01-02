"""4076 新しい月の始まりを1日目として、満月になる日が何日目かを数える（暦の合わせ方）"""
import csv, json, time
from common import *
NO = 4076
SRC = "出典：作成者が置いた架空の暦（記事4076）"
PLACES = (13, 14, 15, 16, 17, 18)
r4 = lambda v: int(v) if isinstance(v, (int, np.integer)) else round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)}


def months(shift=SHIFT, base=0, years=YEARS, f=moon_time):
    """base 年目のあとから years 年の間に1日目が来る月：回の番号、1日目の日の番号、満月が何日目か、月の日数"""
    lo, hi = year_starts(base + years)[[base, base + years]]
    k = moon_numbers(base + years); d = day_of(f(k), shift); ok = (d >= lo) & (d < hi); k, d = k[ok], d[ok]
    return k, d, day_of(f(k, full=True), shift) - d + 1, day_of(f(k + 1), shift) - d


def split(n):
    return {str(p): r4(100.0 * float((n == p).mean())) for p in PLACES if (n == p).any()}


def low_high(many):
    return {str(p): [min(v.get(str(p), 0.0) for v in many), max(v.get(str(p), 0.0) for v in many)] for p in PLACES if any(str(p) in v for v in many)}


def formula(x):
    """新月の時刻が1日のどこにも同じように来るとしたときの割合（%）。x は新月から満月までの長さ（日）"""
    up = lambda n: float(np.clip(n - x, 0, 1).mean())       # 満月が n 日目までに入る割合
    return {str(p): r4(100 * (up(p) - up(p - 1))) for p in (14, 15, 16, 17)}


def by_page(shift=SHIFT):
    """別の作り：1日ずつ暦をめくり、新月の日と満月の日の印を見て数える"""
    k = moon_numbers(YEARS); last = int(year_starts()[-1]); news, fulls = set(), set()
    for v in k:
        news.add(math.floor(float(moon_time(v)) + shift)); fulls.add(math.floor(float(moon_time(v, True)) + shift))
    n, seen, got = 0, False, []
    for day in range(last + 40):
        if day in news:
            if day >= last: break
            n, seen = 0, True
        if seen:
            n += 1
            if day in fulls: got.append(n)
    return np.array(got)


def main():
    t0 = time.time(); k, d, n, size = months(); x = moon_time(k, True) - moon_time(k); out = {"months": len(k)}
    out["main_pct"], out["main_count"] = split(n), {str(p): int((n == p).sum()) for p in PLACES if (n == p).any()}
    out["formula_uniform_pct"] = formula(x); out["new_to_full_days"] = {"min": r4(x.min()), "mean": r4(x.mean()), "max": r4(x.max()), "sd": r4(x.std())}
    out["cuts24"] = low_high([split(months(h / 24)[2]) for h in range(24)])
    out["blocks400x5"] = low_high([split(months(base=b)[2]) for b in range(0, 2000, 400)])
    out["blocks100x4"] = low_high([split(months(base=b, years=100)[2]) for b in range(0, 400, 100)])
    out["more_waves"] = split(months(f=moon_time_fine)[2])
    mean = lambda v, full=False: moon_mean(np.asarray(v, dtype=float) + (.5 if full else 0))
    out["mean_moon_pct"] = split(months(f=mean)[2])
    dm = day_of(moon_mean(k)); out["mean_table_true_full_pct"] = split(day_of(moon_time(k, True)) - dm + 1)
    out["first_day_is_next_day_pct"] = split(n - 1)
    # 足した波の数
    out["by_waves"] = [{"waves": w, **{a: split(months(f=lambda v, full=False, w=w: moon_time(v, full, w))[2]).get(a, 0.0) for a in ("14", "15", "16", "17")}} for w in range(7)]
    # 月の日数
    out["by_length"] = {str(L): {"months": int((size == L).sum()), **split(n[size == L])} for L in (29, 30)}
    # 新月の時刻（1日を区切りから4つに分ける）
    u = (moon_time(k) + SHIFT) % 1; rows = []
    for a, b, nm in ((0, .5, "午前"), (.5, 1, "午後"), (0, .25, "0〜6時"), (.25, .5, "6〜12時"), (.5, .75, "12〜18時"), (.75, 1, "18〜24時")):
        s = (u >= a) & (u < b); v = split(n[s]); rows.append([nm, int(s.sum())] + [v.get(p, 0.0) for p in ("14", "15", "16", "17")])
    head = ["new_moon_time", "months", "day14_pct", "day15_pct", "day16_pct", "day17_pct"]; write(RES / "by_new_moon_time.csv", head, rows); out["by_new_moon_time"] = [dict(zip(head, r)) for r in rows]
    # 短い間だけ見る
    yr = np.searchsorted(year_starts(), d, side="right") - 1; rows = []
    c15, c16, c17 = (np.concatenate([[0], np.cumsum(np.bincount(yr[n == p], minlength=YEARS))]) for p in (15, 16, 17)); ca = np.concatenate([[0], np.cumsum(np.bincount(yr, minlength=YEARS))])
    for w in (1, 3, 5, 10, 20, 50, 100):
        a, b, c, m = ((z[w:] - z[:-w]) for z in (c15, c16, c17, ca)); s = 100.0 * a / m
        rows.append([w, len(a), r4(100.0 * float((b > np.maximum(a, c)).mean())), r4(100.0 * float((a > np.maximum(b, c)).mean())), r4(100.0 * float((np.maximum(a, c) >= b).mean() - (a > np.maximum(b, c)).mean() - (c > np.maximum(a, b)).mean())), r4(100.0 * float((c > np.maximum(a, b)).mean())), r4(s.min()), r4(s.max())])
    head = ["years", "windows", "day16_most_pct", "day15_most_pct", "tie_pct", "day17_most_pct", "day15_share_min", "day15_share_max"]; write(RES / "short_windows.csv", head, rows); out["short_windows"] = [dict(zip(head, r)) for r in rows]
    g = by_page(); out["another_way"] = {"months": len(g), "mismatches": int((g != n).sum()) if len(g) == len(n) else -1}
    write(DATA / "months.csv", ["month", "first_day", "days", "full_moon_place", "new_to_full_days"], [[i + 1, int(d[i]), int(size[i]), int(n[i]), r4(x[i])] for i in range(len(k))])

    # ---- 図1 ----
    ps = [14, 15, 16, 17]; X = np.arange(4); label = [f"{p}日目" for p in ps]
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for j, (v, c, nm) in enumerate(((out["main_pct"], BLUE, "速さの変わり方まで入れる（主）"), (out["mean_moon_pct"], ORANGE, "新月も満月も平均の長さで決める"))):
        z = [v.get(str(p), 0) for p in ps]; ax.bar(X + (j - .5) * .4, z, width=.38, color=c, label=nm)
        for i, q in enumerate(z): ax.text(X[i] + (j - .5) * .4, q + 1.2, f"{round_half_up(q, 1):.1f}%", ha="center", fontsize=10)
    ax.set_xticks(X); ax.set_xticklabels(label); ax.set_ylim(0, 88); ax.set_ylabel("満月がその日に来る月の割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("新月の日を1日目とすると、満月は16日目がいちばん多い")
    save(fig, "a4076_day_shares.png", SRC)
    # ---- 図2 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True); t = {r["new_moon_time"]: r for r in out["by_new_moon_time"]}
    for ax, sets, ttl in ((axs[0], ((out["by_length"]["29"], LIGHT, "29日の月"), (out["by_length"]["30"], BLUE, "30日の月")), "月の日数で分ける"),
                          (axs[1], (({str(p): t["午前"][f"day{p}_pct"] for p in ps}, LIGHT, "新月が午前"), ({str(p): t["午後"][f"day{p}_pct"] for p in ps}, BLUE, "新月が午後")), "新月の時刻で分ける")):
        for j, (v, c, nm) in enumerate(sets):
            z = [v.get(str(p), 0) for p in ps]; ax.bar(X + (j - .5) * .42, z, width=.4, color=c, label=nm)
            for i, q in enumerate(z): ax.text(X[i] + (j - .5) * .42, q + 1, f"{round_half_up(q, 1):.1f}", ha="center", fontsize=9)
        ax.set_xticks(X); ax.set_xticklabels(label); ax.set_title(ttl); ax.legend(frameon=False, loc="upper left")
    axs[0].set_ylim(0, 90); axs[0].set_ylabel("それぞれの中での割合（%）"); fig.tight_layout(); save(fig, "a4076_length_and_time.png", SRC)
    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); q = out["short_windows"]; X = np.arange(len(q)); b = np.zeros(len(q))
    for key, c, nm in (("day16_most_pct", BLUE, "16日目がいちばん多い"), ("tie_pct", GRAY, "いちばん多い日が並ぶ"), ("day15_most_pct", LIGHT, "15日目がいちばん多い")):
        z = np.array([r[key] for r in q]); ax.bar(X, z, bottom=b, color=c, width=.7, label=nm); b += z
    ax.set_xticks(X); ax.set_xticklabels([f"{r['years']}年" for r in q]); ax.set_xlabel("続けて見る年数"); ax.set_ylabel("始める年を替えたうちの割合（%）"); ax.set_ylim(0, 100); ax.set_title("1年だけ見ると、15日目がいちばん多い年もある")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.16)); save(fig, "a4076_short_windows.png", SRC, y=-.14)
    finish(out, t0)


def finish(out, t0):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
