"""記事4069：30日の月が3か月以上続く所を、400年の架空の暦で数える"""
import csv, json, re, time
from collections import Counter
from common import *

NO = 4069
SRC = f"出典：作成者が置いた架空の暦（記事{NO}）。日と月と太陽の動きは近い式の値"
HOURS = [h / 24 for h in range(24)]
BASES = (0, 400, 800, 1200, 1600)
r4 = lambda v: round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def months(shift=SHIFT, base=0, years=YEARS):
    """base 年あとから years 年のうちに始まる月の回の番号（終わりに次の月を1つ足す）"""
    a = int(round(base * 365.2425)); k = moon_numbers(base + years); d = day_of(moon_time(k), shift)
    k = k[(d >= a) & (d < a + years * 365.2425)]
    return np.append(k, k[-1] + 1)


def count(days, target=30):
    """target 日の月の続きを、長さごとに数える"""
    c = Counter(runs_of(np.diff(days).tolist(), target))
    return {int(n): int(c[n]) for n in sorted(c)}


three = lambda c: sum(v for n, v in c.items() if n >= 3)


def run_starts(length):
    """30日の月の続きの（始めの月の番号、長さ）"""
    out, n = [], 0
    for i, v in enumerate(list(length) + [0]):
        if v == 30: n += 1
        else:
            if n: out.append((i - n, n))
            n = 0
    return out


def main():
    t0 = time.time(); fc = rounded(field_check()); k = months(); tm = moon_time(k); d = day_of(tm); dm = day_of(moon_mean(k)); ln = np.diff(d); lm = np.diff(dm)
    a, b, f = count(d), count(dm), count(day_of(moon_time_fine(k)))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED},
           "main": {"months": int(len(ln)), "true_runs30": a, "true_3_or_more": three(a), "true_runs29": count(d, 29), "mean_runs30": b, "mean_longest30": max(b), "mean_runs29": count(dm, 29),
                    "share30_true_pct": r4(100 * (ln == 30).mean()), "share30_mean_pct": r4(100 * (lm == 30).mean()), "share30_formula_pct": r4(100 * (MONTH - 29)), "finer_formula_runs30": f, "finer_3_or_more": three(f),
                    "windows_of_3": int(sum(v * max(n - 2, 0) for n, v in a.items())), "shortest_and_longest_round_days": [r4(np.diff(tm).min()), r4(np.diff(tm).max())]}}
    # 1日の区切り24通り × 400年ずつ5つ
    rows, by_base = [], {}
    for base in BASES:
        q = []
        for h, sh in enumerate(HOURS):
            kk = months(sh, base); c = count(day_of(moon_time(kk), sh)); m = count(day_of(moon_mean(kk), sh))
            q.append((c.get(3, 0), c.get(4, 0), sum(v for n, v in c.items() if n > 4), three(c), max(m), max(count(day_of(moon_time(kk), sh), 29)))); rows.append([base + 1, base + 400, h, *q[-1]])
        z = np.array(q); by_base[str(base + 1)] = {n: [int(z[:, j].min()), int(z[:, j].max())] for j, n in enumerate(("run3", "run4", "run5_or_more", "three_or_more", "mean_longest30", "true_longest29"))}
    z = np.array([r[3:] for r in rows]); out["by_400_years_24_hours"] = by_base
    out["all_120"] = {n: [int(z[:, j].min()), int(z[:, j].max())] for j, n in enumerate(("run3", "run4", "run5_or_more", "three_or_more", "mean_longest30", "true_longest29"))}
    out["all_120"]["three_or_more_mean"] = r4(z[:, 3].mean())
    out["at_main_hour_by_400_years"] = [r[6] for r in rows if r[2] == 9]
    # 波の数
    out["waves"] = {str(t): {"run3": (c := count(day_of(moon_time(k, terms=t)))).get(3, 0), "run4": c.get(4, 0), "three_or_more": three(c)} for t in range(7)}
    # 続くのに要る長さ：n か月続くには、n 回りの合計が 30n−1 日より長くないといけない
    long_k = np.arange(12, 12 + int(20000 * 365.2425 / MONTH)); lt = moon_time(long_k)
    out["longest_sum_of_rounds"] = {str(n): {"needed_over": 30 * n - 1, "mean_length": r4(n * MONTH), "longest_400_years": r4((tm[n:] - tm[:-n]).max()), "longest_20000_years": r4((lt[n:] - lt[:-n]).max())} for n in (2, 3, 4, 5)}
    one, t1 = moon_time(long_k, terms=1), moon_time(k, terms=1); out["one_wave_longest_sum_of_4"] = {"needed_over": 119, "longest_400_years": r4((t1[4:] - t1[:-4]).max()), "longest_20000_years": r4((one[4:] - one[:-4]).max())}
    big = [count(day_of(lt, sh)) for sh in HOURS]; out["years_20000_24_hours"] = {"longest30": max(max(c) for c in big), "per_400_years_3_or_more": [r4(min(three(c) for c in big) / 50), r4(max(three(c) for c in big) / 50)]}
    # いつ来るか
    rs = run_starts(ln); s3 = [(i, n) for i, n in rs if n >= 3]; g = np.diff(d[[i for i, _ in s3]]) / 365.2425
    mo = np.diff([i for i, _ in s3])
    per = np.histogram(d[[i for i, _ in s3]] / 365.2425, bins=np.arange(0, 401, 10))[0]
    out["gaps_between_starts"] = {"shortest_years": r4(g.min()), "middle_years": r4(np.median(g)), "longest_years": r4(g.max()), "months_top5": [[int(m), int(c)] for m, c in Counter(mo.tolist()).most_common(5)], "per_10_years_min_max": [int(per.min()), int(per.max())]}
    out["four_in_a_row_years"] = [int(np.searchsorted(year_starts(), d[i], side="right")) for i, n in s3 if n == 4]
    # 季節：続きの真ん中の時刻の、太陽の向き（2,000年分）
    names = ("冬の節目から春の節目", "春の節目から夏の節目", "夏の節目から秋の節目", "秋の節目から冬の節目"); kk = months(years=2000); tt = moon_time(kk); dd = day_of(tt)
    part = lambda t: (np.floor((sun_angle(t) - 270) / 90).astype(int) % 4); r2 = [(i, n) for i, n in run_starts(np.diff(dd)) if n >= 3]
    def seasons(rs, dd): p = np.bincount(part(np.array([(dd[i] + dd[i + n]) / 2 - SHIFT for i, n in rs])), minlength=4); return [int(v) for v in p]
    out["season_of_middle"] = {"names": names, "count_400": seasons(s3, d), "count_2000": seasons(r2, dd), "all_months_2000": [int(v) for v in np.bincount(part((dd[1:] + dd[:-1]) / 2 - SHIFT), minlength=4)]}
    # 別の作り：1日ずつ進み、その日に新月が入るかを見て、文字の並びから続きを取り出す
    word, last, j = "", None, 0
    for day in range(int(d[-1]) + 1):
        if j < len(tm) and day - SHIFT <= tm[j] < day + 1 - SHIFT:
            if last is not None: word += "L" if day - last == 30 else "S" if day - last == 29 else "?"
            last, j = day, j + 1
    alt = Counter(len(w) for w in re.findall("L+", word)); out["check_day_by_day"] = {"runs30": {int(n): int(alt[n]) for n in sorted(alt)}, "same": dict(alt) == a}
    write(RES / "settings_120.csv", ["始めの年", "終わりの年", "区切り（時間）", "本当の始まり・3か月続き（回）", "本当の始まり・4か月続き（回）", "本当の始まり・5か月以上（回）", "本当の始まり・3か月以上（回）", "平均の表・30日の月の最長（か月）", "本当の始まり・29日の月の最長（か月）"], rows)
    write(RES / "waves.csv", ["足した波の数", "3か月続き（回）", "4か月続き（回）"], [[t, v["run3"], v["run4"]] for t, v in out["waves"].items()])
    ys = year_starts(); write(DATA / "months.csv", ["月の番号", "始まる年", "本当の始まり（日の番号）", "本当の始まりの月の日数", "平均の表の始まり（日の番号）", "平均の表の月の日数"], [[i + 1, int(np.searchsorted(ys, d[i], side="right")), int(d[i]), int(ln[i]), int(dm[i]), int(lm[i])] for i in range(len(ln))])

    # 図1：4か月続きのまわりの36か月
    i4 = next(i for i, n in s3 if n == 4); s = i4 - 16; fig, ax = plt.subplots(figsize=(11, 3.4))
    for y, (v, c, nm) in enumerate(((lm, ORANGE, "平均の表"), (ln, BLUE, "本当の始まり"))):
        for j in range(36):
            long = v[s + j] == 30; ax.add_patch(plt.Rectangle((j + .05, y + .12), .9, .72, facecolor=c if long else "white", edgecolor=c, lw=1.2)); ax.text(j + .5, y + .48, str(v[s + j]), ha="center", va="center", fontsize=9, color="white" if long else INK)
        r = run_starts(v[s:s + 36])
        for i, n in r:
            if n >= 3: ax.plot([i + .08, i + n - .08], [y + .95, y + .95], color=INK, lw=2); ax.text(i + n / 2, y + 1.0, f"{n}か月続き", ha="center", va="bottom", fontsize=9.5)
    ax.set_xlim(0, 36); ax.set_ylim(0, 2.3); ax.set_yticks([.48, 1.48]); ax.set_yticklabels(["平均の表", "本当の始まり"]); ax.set_xticks([.5, 11.5, 23.5, 35.5]); ax.set_xticklabels(["1か月目", "12か月目", "24か月目", "36か月目"]); ax.spines[["left", "bottom"]].set_visible(False); ax.tick_params(length=0)
    ax.set_title(f"始めの4か月続き（年{out['four_in_a_row_years'][0]}）のまわりの36か月。塗った箱が30日の月、白い箱が29日の月", fontsize=12); save(fig, f"a{NO}_36_months.png", SRC)

    # 図2：続きの長さ
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(1, 6)
    for j, (c, col, nm) in enumerate(((a, BLUE, "本当の始まり"), (b, ORANGE, "平均の表"))):
        y = [c.get(int(n), 0) for n in x]; ax.bar(x + (j - .5) * .38, y, .36, color=col, label=nm)
        for i, w in zip(x, y): ax.text(i + (j - .5) * .38, w + 25, f"{w:,}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}か月" for n in x]); ax.set_xlabel("30日の月が続く長さ"); ax.set_ylabel("400年の間の回数"); ax.set_ylim(0, 2250); ax.legend(); ax.set_title("30日の月の続き：3か月以上は、速さの変わり方を入れたときだけ出る"); save(fig, f"a{NO}_run_lengths.png", SRC)

    # 図3：120通りと、波の数
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5)); 
    for i, base in enumerate(BASES):
        v = Counter(r[6] for r in rows if r[0] == base + 1)
        for w, n in v.items(): ax[0].scatter(i + (np.arange(n) - (n - 1) / 2) * .11, [w] * n, s=20, color=GRAY, lw=0, label="区切り24通り" if i == 0 and w == min(v) else None)
        ax[0].plot([i - .35, i + .35], [out["at_main_hour_by_400_years"][i]] * 2, color=BLUE, lw=2.2, label="区切り9時間（主）" if i == 0 else None)
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels([f"年{b0 + 1}\n〜{b0 + 400}" for b0 in BASES]); ax[0].set_ylim(0, 185); ax[0].set_ylabel("30日の月が3か月以上続く所（400年の回数）"); ax[0].legend(loc="lower right"); ax[0].set_title("区切りの時刻と400年の取り方")
    v3, v4 = [out["waves"][str(t)]["run3"] for t in range(7)], [out["waves"][str(t)]["run4"] for t in range(7)]
    ax[1].bar(range(7), v3, .62, color=[ORANGE] + [GRAY] * 5 + [BLUE]); ax[1].bar(range(7), v4, .62, bottom=v3, color="white", edgecolor=INK, lw=1, hatch="///", label="うち4か月続き")
    for i, (p, q) in enumerate(zip(v3, v4)): ax[1].text(i, p + q + 3, str(p + q), ha="center", fontsize=10)
    ax[1].set_ylim(0, 185); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(["0\n（平均の表）", "1", "2", "3", "4", "5", "6\n（主）"]); ax[1].set_xlabel("平均の時刻に足した波の数（大きい順）"); ax[1].legend(loc="upper left"); ax[1].set_title("速さの変わり方を、波をいくつ足して表すか（年1〜400）")
    fig.tight_layout(); save(fig, f"a{NO}_settings.png", SRC)
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({q: v for q, v in out.items() if q != "field_check"}, ensure_ascii=False, indent=0)); print("field", out["field_check"]["all_equal"], "%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
