"""4166 放す時刻が0.1秒ばらつく列と、長さが1mmばらつく列とを比べると、長さの列の方がそろわない組は、60秒と300秒で何%ずつか"""
import csv, json, math, random
from common import *
from near_formula import near_worse_pct

R4 = lambda x: round_half_up(x, 4)
BASE = lengths_for()
pct = lambda v: 100 * float(np.mean(v))
over = lambda v: pct(v >= LINE)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def rms(cycles):
    """式：進み具合のばらつき（周）から、ちょうどの時刻のそろい具合の二乗平均の平方根"""
    w = np.exp(-(2 * np.pi * np.asarray(cycles, float)) ** 2 / 2); n = len(w)
    return R4(math.sqrt((n + w.sum() ** 2 - (w ** 2).sum()) / n ** 2))


def one_by_one(freq, center, half, step, start=None):
    """別の作り：振り子を1つずつ足して、いちばんよいそろい具合を返す"""
    start = start or [0] * len(freq); m = round(half / step); best = 0
    for i in range(-m, m + 1):
        t = center + step * i; x = y = 0
        for f, s in zip(freq, start):
            a = 2 * math.pi * (t - s) * f; x += math.cos(a); y += math.sin(a)
        best = max(best, math.hypot(x, y) / len(freq))
    return best


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


NO, N = 4166, 10000
WHEN = (60, 120, 180, 240, 300)
SRC = "出典：作成者が置いた架空の振り子の列（記事4166。乱数の種 4166）"


def draw(rng, n=N):
    """放す時刻の表を全部引いてから、長さの表を引く"""
    return rng.standard_normal((n, 12)), rng.standard_normal((n, 12))


def pair(zs, zl, sec, mm, c, **k):
    """c 秒の前後の、放す時刻がばらつく列の値と、長さがばらつく列の値"""
    return best_sync(period(BASE), float(c), start=sec * zs, **k)[0], best_sync(period(BASE + mm / 1000 * zl), float(c), **k)[0]


def worse(a, b):
    return pct(b < a)


def main():
    out = {"field_check": checked()}
    Z = [draw(scene_rng(NO, r)) for r in range(6)]; zs, zl = Z[0]
    M = {c: pair(zs, zl, .1, 1, c) for c in WHEN}; A = {c: [worse(*pair(*q, .1, 1, c)) for q in Z[1:]] for c in WHEN}
    rows = []
    for c in WHEN:
        a, b = M[c]; p = float((b < a).mean())
        rows.append({"sec": c, "release_mean": R4(a.mean()), "length_mean": R4(b.mean()), "length_worse_pct": R4(100 * p), "half_width_pct": R4(100 * half_range(p, N)),
                     "remake5_low_pct": R4(min(A[c])), "remake5_high_pct": R4(max(A[c])), "release_worse_count": int((a < b).sum()),
                     "release_over_pct": R4(over(a)), "length_over_pct": R4(over(b)),
                     "release_formula_rms": rms(.1 / period(BASE)), "length_formula_rms": rms(COUNTS * c / 60 * .001 / 2 / BASE),
                     "gap_p10": R4(np.quantile(a - b, .1)), "gap_p50": R4(np.quantile(a - b, .5)), "gap_p90": R4(np.quantile(a - b, .9))})
    wcsv(RES / "by_time.csv", rows); out["main"] = {str(r["sec"]): r for r in rows}
    f60, f300 = M[60][1] < M[60][0], M[300][1] < M[300][0]
    out["release_worse_at_60_but_length_worse_at_300_pct"] = R4(pct(~f60 & f300)); out["of_release_worse_at_60_flipped_pct"] = R4(pct(f300[~f60]))
    g = np.random.default_rng([NO, 9]); q = np.zeros(3)
    for _ in range(10):
        a, b = pair(*draw(g, 20000), .1, 1, 60); q += [a.mean(), b.mean(), worse(a, b)]
    g = np.random.default_rng([NO, 9]); w3 = np.mean([worse(*pair(*draw(g, 20000), .1, 1, 300)) for _ in range(10)])
    out["more_pairs"] = {"pairs": 200000, "release_mean_60": R4(q[0] / 10), "length_mean_60": R4(q[1] / 10), "length_worse_60_pct": R4(q[2] / 10), "length_worse_300_pct": R4(w3)}
    # 決まりを変える
    rule, line = [], {}
    for sec, mm in ((.1, 1), (.05, 1), (.2, 1), (.1, .5), (.1, 2), (.2, 2)):
        line[sec, mm] = [worse(*pair(zs, zl, sec, mm, c)) for c in WHEN]
        rule.append({"case": f"放す{sec}秒・長さ{mm}mm", **{f"at_{c}s_pct": R4(x) for c, x in zip(WHEN, line[sec, mm])}})
    for k, s in ((4000, .02), (4000, .01)):
        rule.append({"case": f"主な決まりで始めの{k}組、刻み{s}秒", **{f"at_{c}s_pct": R4(worse(*pair(zs[:k], zl[:k], .1, 1, c, step=s))) for c in WHEN}})
    wcsv(RES / "by_rule.csv", rule)
    # 近い式の見込み：長さの列の方がそろわない組
    wcsv(RES / "near_formula.csv", [{"release_sd_s": sec, "length_sd_mm": mm, "sec": c, "near_pct": R4(near_worse_pct(COUNTS * c / 60 * mm / 1000 / 2 / BASE, COUNTS / 60 * sec, COUNTS)), "counted_pct": R4(x)}
                                    for (sec, mm), v in line.items() for c, x in zip(WHEN, v)])
    again = {}
    for sec, mm in ((.2, 1), (.1, .5)):
        for c in (60, 120, 300):
            x = [worse(*pair(*q, sec, mm, c)) for q in Z[1:]]; again[f"release{sec}_length{mm}_{c}s"] = [R4(min(x)), R4(max(x))]
    out["remake5_reversed"] = again
    sweep = []
    for sec in (.05, .08, .09, .1, .11, .12, .15, .2, .25, .3):
        sweep.append({"release_sd_s": sec, **{f"at_{c}s_pct": R4(worse(*pair(zs, zl, sec, 1, c))) for c in (60, 120, 300)}})
    wcsv(DATA / "by_release_sd.csv", sweep)
    both = {}
    for c in (60, 300):
        v = best_sync(period(BASE + .001 * zl), float(c), start=.1 * zs)[0]; both[f"{c}s"] = {"mean": R4(v.mean()), "over_pct": R4(over(v))}
    out["both_spread"] = both
    # 端から順に遅らせて放す（計算1回で決まる）
    turn = []
    for d in (.02, .05, .1):
        for nm, st in (("長い方から", d * np.arange(12)), ("短い方から", d * np.arange(12)[::-1])):
            x = [best_sync(period(BASE), float(c), h, start=st[None]) for c, h in ((60, 1.5), (300, 1.5), (60, 4.))]
            turn.append({"case": f"{nm}{d}秒ずつ遅らせる", "value_60s": R4(x[0][0][0]), "best_time_60s": R4(x[0][1][0]), "value_300s": R4(x[1][0][0]), "value_60s_within_4s": R4(x[2][0][0]), "best_time_within_4s": R4(x[2][1][0]), "start_sd_s": R4(st.std())})
    wcsv(RES / "in_turn.csv", turn)
    r = random.Random(NO); ow = {}
    for c in (60, 120, 300):
        k = 0
        for _ in range(500):
            a = one_by_one([1 / (2 * math.pi * math.sqrt(L / G)) for L in BASE], c, 1.5, .05, [r.gauss(0, .1) for _ in BASE])
            b = one_by_one([1 / (2 * math.pi * math.sqrt((L + r.gauss(0, .001)) / G)) for L in BASE], c, 1.5, .05); k += b < a
        ow[f"{c}s_pct"] = R4(k / 5)
    out["other_way_500_pairs"] = ow
    dump(out)

    # 図1 長さの列の方がそろわない組の割合
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for key, c, st, lab in (((.1, 1), BLUE, "o-", "放す0.1秒・長さ1mm（主）"), ((.2, 1), ORANGE, "s--", "放す0.2秒・長さ1mm"), ((.1, .5), LIGHT, "^-.", "放す0.1秒・長さ0.5mm")):
        ax.plot(WHEN, line[key], st, color=c, lw=2.2, ms=7, label=lab)
    ax.axhline(50, color=GRAY, lw=1); ax.text(302, 51.5, "半々", ha="right", fontsize=10)
    ax.set_xticks(WHEN); ax.set_ylim(0, 104); ax.set_xlabel("放してからの時間（秒）"); ax.set_ylabel("長さの列の方がそろわない組（%）")
    ax.set_title("60秒の勝ち負けは置いたぶれで逆になり、先へ行くほど長さの列が負ける"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .08))
    save(fig, "a4166_share.png", SRC)
    # 図2 平均
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.plot(WHEN, [r["release_mean"] for r in rows], "s-", color=ORANGE, lw=2.2, label="放す時刻が0.1秒ばらつく列")
    ax.plot(WHEN, [r["length_mean"] for r in rows], "o-", color=BLUE, lw=2.2, label="長さが1mmばらつく列")
    for r in rows:
        ax.text(r["sec"], r["release_mean"] + .03, f"{round_half_up(r['release_mean'], 2):.2f}", ha="center"); ax.text(r["sec"], r["length_mean"] - .07, f"{round_half_up(r['length_mean'], 2):.2f}", ha="center")
    ax.set_xticks(WHEN); ax.set_ylim(0, 1.02); ax.set_xlabel("放してからの時間（秒）"); ax.set_ylabel("そろい具合の平均"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("放す時刻のばらつきは同じだけ残り、長さのばらつきは時間とともに広がる")
    save(fig, "a4166_mean.png", SRC)
    # 図3 組ごとの値
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), sharex=True, sharey=True)
    for ax, c in zip(axes, (60, 300)):
        a, b = M[c]; ax.scatter(a[:1000], b[:1000], s=7, color=BLUE, alpha=.45, lw=0); ax.plot([0, 1], [0, 1], color=INK, lw=1)
        ax.set_title(f"{c}秒：線より下が{round_half_up(worse(a[:1000], b[:1000]), 1)}%", fontsize=12); ax.set_xlabel("放す時刻がばらつく列のそろい具合"); ax.set_aspect("equal")
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1); axes[0].set_ylabel("長さがばらつく列のそろい具合")
    fig.suptitle("線より下の組は、長さの列の方がそろっていない（始めの1,000組）", fontsize=13)
    save(fig, "a4166_pairs.png", SRC)
    wcsv(DATA / "pairs_first1000.csv", [{"pair": i + 1, **{f"{w}_{c}s": R4(M[c][j][i]) for c in (60, 300) for j, w in enumerate(("release", "length"))}} for i in range(1000)])


if __name__ == "__main__":
    main()
