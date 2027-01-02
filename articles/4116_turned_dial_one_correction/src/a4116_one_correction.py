"""4116 真北から3度回して置いた影の時計を、1回だけ太陽の時刻と比べ、その差をいつも足して直すときの残りと、かえって悪くなる読み"""
import csv, json, time
from common import *

SEED = 4116
SRC = "作成者が置いた架空の庭（北緯35度・影の時計。乱数の種 4116）"
SRC0 = "作成者が置いた架空の庭（北緯35度・影の時計。乱数は使っていない）"
R4 = lambda x: round_half_up(x, 4)
SEASONS = (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))


def dial(kind="turn", deg=3.0, phi=PHI, step=5.0, stick=0.0):
    """日、南中からの角度、読みの外れ（分。正は進み）。
    turn＝丸ごと東へ回す（stick を書けば棒の傾きもずらす）、stick＝棒の傾きだけ、north・east＝丸ごとその側が下がるように傾ける"""
    d, h, _, v = day_grid(step_min=step, phi=phi)
    if kind == "turn":
        e = dial_error(turned(v, deg), h, stick_up=phi + stick, phi=phi)
    elif kind == "stick":
        e = dial_error(v, h, stick_up=phi + deg, phi=phi)
    else:
        e = dial_error(tilted(v, deg, 0.0 if kind == "north" else 90.0), h, phi=phi)
    return d, h, e


def left_after(e, c):
    """直し c（調べた1回の外れ）を全部の読みから引いたときの、差の大きさの平均。c は配列"""
    s = np.sort(e); cum = np.r_[0, np.cumsum(s)]; n = len(s)
    k = np.searchsorted(s, c)
    return (c * k - cum[k] + (cum[n] - cum[k]) - c * (n - k)) / n


def worse_after(e, c):
    """直し c を引くと、かえって大きくずれる読みの割合（%）。c が負なら e＞c÷2、正なら e＜c÷2 の読みが悪くなる"""
    s = np.sort(e); n = len(s); c = np.asarray(c, float)
    return np.where(c < 0, n - np.searchsorted(s, c / 2, "right"), np.where(c > 0, np.searchsorted(s, c / 2, "left"), 0)) / n * 100


def all_pairs(e):
    """調べる1回×使う1回の、全部の組。残りの平均と、悪くなる読みの割合"""
    return float(left_after(e, e).mean()), float(worse_after(e, e).mean())


def drawn(e, seed, n=200000):
    """調べる1回と使う1回を別々にでたらめに引く"""
    i, j = np.random.default_rng(seed).integers(0, len(e), (2, n))
    r = np.abs(e[j] - e[i])
    return {"after_mean": R4(r.mean()), "after_half_width": R4(half_width(r)), "worse_pct": R4((r > np.abs(e[j])).mean() * 100)}


def summary(name, e, seed=(SEED, 1)):
    a, b = all_pairs(e)
    return {"case": name, "before_mean": R4(np.abs(e).mean()), "before_min": R4(e.min()), "before_max": R4(e.max())} | drawn(e, list(seed)) | {
        "all_pairs_after_mean": R4(a), "all_pairs_worse_pct": R4(b), "best_constant_mean": R4(np.abs(e - np.median(e)).mean())}


def crosscheck(e, n=20000):
    """別の作り：始めの2万組を1組ずつ引き算して数える"""
    i, j = np.random.default_rng([SEED, 1]).integers(0, len(e), (2, 200000)); tot = bad = 0
    for a, b in zip(e[i[:n]].tolist(), e[j[:n]].tolist()):
        fixed = b - a; tot += abs(fixed); bad += abs(fixed) > abs(b)
    r = np.abs(e[j[:n]] - e[i[:n]])
    return {"pairs": n, "after_mean": R4(tot / n), "worse_pct": R4(bad / n * 100), "main_after_mean": R4(r.mean()), "main_worse_pct": R4((r > np.abs(e[j[:n]])).mean() * 100)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    d, h, e = dial()
    out["main"] = summary("丸ごと東へ3度", e)
    out["main"]["ratio_after_over_before"] = R4(out["main"]["after_mean"] / out["main"]["before_mean"])
    out["remake"] = [drawn(e, [411600 + i, 1]) for i in range(1, 6)]
    out["formula_noon_spring_min"] = R4(3 * math.sin(PHI * RAD) * 4)
    rows = [out["main"] | {}]; rows[0].pop("ratio_after_over_before")
    rows += [summary("棒の傾きだけ3度", dial("stick")[2]), summary("丸ごと北へ3度傾く", dial("north")[2]), summary("丸ごと東へ3度傾く", dial("east")[2])]
    rows += [summary(f"丸ごと東へ{g:g}度", dial(deg=g)[2]) for g in (1.0, 5.0)] + [summary("丸ごと西へ3度", dial(deg=-3.0)[2])]
    rows += [summary(f"北緯{p:g}度・丸ごと東へ3度", dial(phi=p)[2]) for p in (26.0, 43.0)] + [summary("2.5分おきの表", dial(step=2.5)[2])]
    rows += [summary(f"丸ごと東へ3度・棒の傾き{g:g}度", dial(stick=g)[2]) for g in (1.0, 2.0, 3.0, 5.0)]
    wcsv(RES / "by_fault.csv", rows)

    # いつ調べるか（その時の全部の点で直した残りの平均）
    left, bad = left_after(e, e), worse_after(e, e); am = np.abs(h) * 4; noon = h == 0; when = []
    def add(name, m):
        when.append({"check_time": name, "points": int(m.sum()), "after_mean": R4(left[m].mean()), "after_min": R4(left[m].min()), "after_max": R4(left[m].max()), "worse_pct": R4(bad[m].mean())})
    add("南中（1年の平均）", noon)
    for n, q in SEASONS: add(f"{n}の南中", noon & (d == q))
    for n, lo, hi in (("南中から1時間以内", 0, 60), ("1〜3時間", 60, 180), ("3〜5時間", 180, 300), ("5時間より後", 300, 999)):
        add(n, (am >= lo) & (am < hi))
    for n, q in SEASONS: add(f"{n}の1日の、いつか", d == q)
    wcsv(RES / "by_check_time.csv", when)
    out["left_after_range"] = {"min": R4(left.min()), "max": R4(left.max())}
    tb = []
    for n, q in SEASONS:
        tb.append({"season": n} | {f"{int(x / 15):+d}h": R4(e[(d == q) & (h == x)][0]) for x in (-60, -30, 0, 30, 60)})
    out["error_by_hour"] = tb

    # 2回以上調べて、差の平均で直す
    many = []
    for kind, x in (("丸ごと東へ3度", e), ("棒の傾きだけ3度", dial("stick")[2])):
        for k in (1, 2, 3, 5, 10):
            rng = np.random.default_rng([SEED, 2]); c = x[rng.integers(0, len(x), (200000, k))].mean(1); y = x[rng.integers(0, len(x), 200000)]; r = np.abs(y - c)
            many.append({"case": kind, "checks": k, "after_mean": R4(r.mean()), "worse_pct": R4((r > np.abs(y)).mean() * 100)})
    wcsv(RES / "more_checks.csv", many)
    out["crosscheck"] = crosscheck(e)
    json.dump(out, open(RES / "a4116_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(DATA / "by_day.csv", [{"day": int(q), "noon_error_min": R4(e[noon & (d == q)][0]), "mean_abs_error_min": R4(np.abs(e[d == q]).mean()), "left_if_checked_at_noon_min": R4(left[noon & (d == q)][0])} for q in DAYS])

    # 図1：直す前と後（何がずれているか）
    fig, ax = plt.subplots(figsize=(9, 4.5))
    show = [("丸ごと東へ3度\n回っている", rows[0], BROWN), ("棒の傾きだけ\n3度違う", rows[1], PURPLE), ("丸ごと北へ3度\n傾いている", rows[2], PURPLE)]
    for i, (lab, r, c) in enumerate(show):
        for x, y, col in ((i - .19, r["before_mean"], c), (i + .19, r["after_mean"], LIGHT)):
            ax.bar(x, y, width=.35, color=col); ax.text(x, y + .12, f"{round_half_up(y, 1)}分", ha="center", fontsize=10.5)
        ax.text(i, 9.0, f"悪くなる読み {round_half_up(r['worse_pct'], 1)}%", ha="center", fontsize=10.5)
    ax.set_xticks(range(3), [s[0] for s in show]); ax.set_ylim(0, 9.8); ax.set_ylabel("ずれの大きさの平均（分）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BROWN, PURPLE, LIGHT)], labels=["直す前（東西方向のずれ）", "直す前（南北方向のずれ）", "1回比べて直した後"], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=10)
    ax.set_title("1回で直すと減る時計と、かえって増える時計"); save(fig, "a4116_before_after.png", SRC + "。20万組", y=-.09)

    # 図2：時刻ごとの外れ
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True); es = dial("stick")[2]
    for ax, (n, q) in zip(axes, SEASONS):
        k = d == q; ax.axhline(0, color=INK, lw=.7); ax.plot(h[k] / 15, e[k], color=BROWN, lw=2.2, label="丸ごと東へ3度"); ax.plot(h[k] / 15, es[k], color=PURPLE, lw=2.2, label="棒の傾きだけ3度")
        ax.set_title(f"{n}（{q}日目）", fontsize=12); ax.set_xlabel("南中からの時間"); ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xlim(-7.2, 7.2)
    axes[0].set_ylabel("直す前の外れ（分。正は進み）"); axes[1].legend(frameon=False, fontsize=9, loc="upper center"); axes[0].set_ylim(-14, 17)
    fig.suptitle("回した時計はいつも遅れ、傾きの違う棒は午前と午後で向きが変わる", y=1.02, fontsize=12.5)
    fig.tight_layout(); save(fig, "a4116_error_by_hour.png", SRC0)

    # 図3：いつ調べるか
    fig, ax = plt.subplots(figsize=(9, 4.6)); w = when[1:8]
    ax.barh(range(7), [r["after_mean"] for r in w], color=LIGHT)
    for i, r in enumerate(w): ax.text(r["after_mean"] + .06, i, f"{round_half_up(r['after_mean'], 1)}分", va="center")
    ax.axvline(out["main"]["before_mean"], color=BROWN, lw=2); ax.text(out["main"]["before_mean"] - .08, 6.2, "直さないとき 6.8分", color=BROWN, ha="right", va="center")
    ax.axvline(out["main"]["best_constant_mean"], color=INK, ls=":"); ax.set_xlim(0, 7.4)
    ax.set_yticks(range(7), [r["check_time"] for r in w]); ax.invert_yaxis(); ax.set_xlabel("直した後の、ずれの大きさの平均（分）。点線は、一定の直しでいちばん小さくできる値")
    ax.set_title("3度回した時計：いつ調べて直すかで、残りが変わる"); save(fig, "a4116_when_to_check.png", SRC0)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
