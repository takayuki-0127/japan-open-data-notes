"""3959 縞が1枚も残らずに続けて抜ける年は、1,000年の中でいちばん長い所で何年か（地層の縞）

共通の場（場の種3957、2,000か所×1,000年）で、縞の残らない年が続く年数のうち、いちばん長いものを場所ごとに数える。
続きの中身（つもった年と削れた年）、抜ける年を同じ数のままでたらめに並べかえた場、見る年の数を変えた場も並べる。
"""
import csv
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3959、場の乱数の種 3957）"
LENGTHS = (500, 1000, 2000, 4000)
RNG = np.random.default_rng
KINDS = (("とがった山", "sharp", 10), ("まれに大きく削れる", "rare", 11), ("前の年に似る", "follow", 12))
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}
NAME = {s: f"{s:g}mm" for s in SPREADS}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[round_half_up(v, 6) if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def lo_hi(v):
    return [float(min(v)), float(max(v))]


def f2(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def naive_kept(x):
    """別の作りの確かめ：縞を1枚ずつ積み、削れた年は上から取りのぞく。1か所分の、年ごとに残った厚さ"""
    left = [0] * len(x); pile = []
    for t, d in enumerate(int(v) for v in x):
        if d > 0:
            left[t] = d; pile.append(t)
        while d < 0 and pile:
            cut = min(-d, left[pile[-1]]); left[pile[-1]] -= cut; d += cut
            if left[pile[-1]] == 0:
                pile.pop()
    return left


def naive_check(z, sites=100):
    """上の作りと、共通の場の作りの、年ごとの厚さの食い違いの数"""
    bad = 0
    for s in SPREADS:
        x = changes(z[:sites], MEAN, s); t = kept(heights(x))
        bad += sum(int((np.array(naive_kept(x[i])) != t[i]).sum()) for i in range(sites))
    return {"sites": sites, "different_years": bad}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def runs(k):
    """縞の残らない年の続きの全部。場所・始めの年（0始まり）・長さ"""
    e = np.zeros((k.shape[0], k.shape[1] + 2), dtype=np.int8); e[:, 1:-1] = ~k; d = np.diff(e, axis=1)
    i, a = np.nonzero(d == 1); _, b = np.nonzero(d == -1)
    return i, a, b - a


def gap_stats(k, x=None):
    i, a, n = runs(k); g = longest_gap(k); size = k.size
    out = {"longest": mean_ci(g), "median": float(np.median(g)), "q10": int(q_inv(g, .1)), "q90": int(q_inv(g, .9)), "max": int(g.max()), "min": int(g.min()),
           "over100_pct": float(100 * (g >= 100).mean()), "runs_per_site": len(n) / len(k), "run_mean": float(n.mean()), "run_median": float(np.median(n)), "run_q90": int(q_inv(n, .9)),
           "one_year_runs_pct": float(100 * (n == 1).mean()), "years_in_20plus_pct": float(100 * n[n >= 20].sum() / size), "missing_years_mean": float((~k).sum() / len(k))}
    if x is not None:
        c = np.zeros((x.shape[0], x.shape[1] + 1), dtype=np.int32); np.cumsum(x > 0, axis=1, out=c[:, 1:])
        S = heights(x); order = np.lexsort((a, -n, i)); first = np.unique(i[order], return_index=True)[1]; q = order[first]      # 場所ごとに、いちばん長い続き（同じ長さなら古い方）
        up = c[i[q], a[q] + n[q]] - c[i[q], a[q]]; drop = S[i[q], a[q]] - S[i[q], a[q] + n[q]]
        assert (n[q] == g[i[q]]).all()
        out |= {"up_years_in_longest_pct": float(100 * up.sum() / n[q].sum()), "up_years_in_longest_mean": float(up.mean()), "down_years_in_longest_mean": float((n[q] - up).mean()),
                "height_loss_over_longest_mm": float(drop.mean() / 1000), "touches_start_pct": float(100 * (a[q] == 0).mean()), "touches_end_pct": float(100 * (a[q] + n[q] == k.shape[1]).mean()),
                "up_years_missing_pct": float(100 * ((x > 0) & ~k).sum() / (~k).sum())}
    return out


def left(z, s):
    x = changes(z, MEAN, s); return x, kept(heights(x)) > 0


def main():
    out = {"field_check": check_field()}
    z = make_field(); out["naive_check"] = naive_check(z); K, G, main_, shuf = {}, {}, {}, {}
    for s in SPREADS:
        x, k = left(z, s); K[s] = k; G[s] = longest_gap(k); main_[NAME[s]] = gap_stats(k, x)
        main_[NAME[s]]["naive_longest_same"] = bool(all(max(len(r) for r in "".join("0" if v else "1" for v in k[i]).split("0")) == G[s][i] for i in range(200)))
        shuf[NAME[s]] = gap_stats(RNG([3959, 40, int(10 * s)]).permuted(k, axis=1))
    out["main"], out["shuffled"] = main_, shuf

    redo, big = {}, {}
    for i in [*range(1, 6), *range(101, 111)]:
        q = draw_z(RNG([3959, i]))
        for s in SPREADS:
            (redo if i < 100 else big).setdefault(NAME[s], []).append(longest_gap(left(q, s)[1]))
    out["redo"] = {n: {"each": [float(g.mean()) for g in v], "low_high": lo_hi([g.mean() for g in v])} for n, v in redo.items()}
    out["big_20000"] = {n: {"longest": mean_ci(np.concatenate(v)), "over100_pct": float(100 * (np.concatenate(v) >= 100).mean()), "max": int(np.concatenate(v).max())} for n, v in big.items()}

    out["shape"] = {}
    for name, kind, j in KINDS:
        q = draw_z(RNG([3959, j]), kind=kind)
        out["shape"][name] = {NAME[s]: gap_stats(left(q, s)[1]) for s in SPREADS}
    out["split"] = {}
    for c in (1, 2, 4, 12):
        q = draw_z(RNG([3959, 20, c]), 500, YEARS * c)
        out["split"][str(c)] = {NAME[s]: mean_ci(longest_gap(by_year(kept(heights(changes(q, MEAN / c, s / np.sqrt(c)))), c) > 0)) for s in SPREADS}
    out["length"] = {}
    for y in LENGTHS:
        q = z if y == YEARS else draw_z(RNG([3959, 30, y]), SITES, y)
        out["length"][str(y)] = {NAME[s]: {"longest": mean_ci(g), "first500sites": float(g[:500].mean())} for s in SPREADS for g in [longest_gap(left(q, s)[1])]}

    # 図1：1か所の1,000年（3つのばらつきとも、縞の数と最長の抜けが平均に近い所）
    score = sum(np.abs(K[s].sum(1) - K[s].sum(1).mean()) / K[s].sum(1).std() + np.abs(G[s] - G[s].mean()) / G[s].std() for s in SPREADS); i = int(np.argmin(score))
    out["figure1"] = {"site": i + 1} | {NAME[s]: {"stripes": int(K[s][i].sum()), "longest_gap": int(G[s][i])} for s in SPREADS}
    fig, ax = plt.subplots(3, 1, figsize=(10, 4.8), sharex=True)
    for q, s in zip(ax, SPREADS):
        yr = np.flatnonzero(K[s][i]) + 1; q.bar(yr, 1, width=1, color=COLOR[s], lw=0)
        _, a, n = runs(K[s][i:i + 1]); j = int(np.argmax(n)); q.plot([a[j] + .5, a[j] + n[j] + .5], [1.12, 1.12], color=INK, lw=2.5, clip_on=False)
        q.text(min(max(a[j] + n[j] / 2, 60), 940), 1.2, f"{n[j]}年", ha="center", va="bottom", fontsize=10)
        q.set_ylim(0, 1); q.set_yticks([]); q.set_xlim(.5, YEARS + .5); q.set_ylabel(f"ばらつき\n{NAME[s]}", rotation=0, ha="right", va="center"); q.spines["left"].set_visible(False)
    ax[-1].set_xlabel("年（塗った所＝縞が残った年、白い所＝抜けた年）"); fig.suptitle("1か所の1,000年。黒い線がいちばん長い抜け", y=1.0, fontsize=13); fig.subplots_adjust(hspace=.55)
    save(fig, "a3959_one_site.png", SRC + "。縞の数といちばん長い抜けが、3つのばらつきとも2,000か所の平均に近い所")
    dump(out, "a3959_main.json")

    write_csv(RES / "longest_gap.csv", ["setting", "sites", "years", "spread_mm", "longest_mean_years", "mean_ci_low", "mean_ci_high"],
              [["主な場", SITES, YEARS, s, *main_[NAME[s]]["longest"]] for s in SPREADS] + [["別の種", 20000, YEARS, s, *out["big_20000"][NAME[s]]["longest"]] for s in SPREADS]
              + [["抜けた年をでたらめに並べかえ", SITES, YEARS, s, *shuf[NAME[s]]["longest"]] for s in SPREADS] + [[n, SITES, YEARS, s, *d[NAME[s]]["longest"]] for n, d in out["shape"].items() for s in SPREADS]
              + [[f"1年を{c}回に分ける", 500, YEARS, s, *d[NAME[s]]] for c, d in out["split"].items() for s in SPREADS]
              + [["見る年の数", SITES, int(y), s, *d[NAME[s]]["longest"]] for y, d in out["length"].items() for s in SPREADS])
    write_csv(DATA / "longest_gap_by_site.csv", ["site", *[f"longest_gap_years_{NAME[s]}" for s in SPREADS]], [[j + 1, *[int(G[s][j]) for s in SPREADS]] for j in range(SITES)])

    # 図2：場所ごとのいちばん長い抜け
    fig, ax = plt.subplots(3, 1, figsize=(8.4, 6), sharex=True); edges = np.append(np.arange(0, 301, 10), 1e9)
    for q, s in zip(ax, SPREADS):
        h = np.histogram(G[s], edges)[0] * 100 / SITES; q.bar(np.arange(len(h)) * 10 + 5, h, width=9.4, color=COLOR[s])
        m = main_[NAME[s]]["longest"][0]; q.axvline(m, color=INK, lw=1.3); q.text(m + (18 if s == 1.5 else 4), h.max() * .86, f"平均{f2(m, 1)}年", fontsize=10); q.set_ylabel("場所（%）"); q.set_ylim(0, None)
        q.text(.99, .82, f"ばらつき{NAME[s]}", transform=q.transAxes, ha="right", fontsize=11)
    ax[-1].set_xticks([0, 50, 100, 150, 200, 250, 305]); ax[-1].set_xticklabels(["0", "50", "100", "150", "200", "250", "300以上"]); ax[-1].set_xlabel("1,000年の中でいちばん長い抜け（年）")
    ax[0].set_xlim(0, 320); ax[0].set_title("場所ごとの、いちばん長い抜け"); save(fig, "a3959_by_site.png", SRC + "。2,000か所")

    # 図3：見る年の数
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for s in SPREADS:
        v = [out["length"][str(y)][NAME[s]]["longest"] for y in LENGTHS]
        ax.plot(LENGTHS, [q[0] for q in v], "o-", color=COLOR[s], label=f"ばらつき{NAME[s]}"); ax.vlines(LENGTHS, [q[1] for q in v], [q[2] for q in v], color=INK, lw=1.2)
        for y, q in zip(LENGTHS, v):
            ax.text(y, q[0] + 6, f2(q[0], 1), ha="center", fontsize=9.5)
    ax.set_xlim(0, 4200); ax.set_ylim(0, 215); ax.set_xticks([0, *LENGTHS]); ax.set_xticklabels(["0", "500", "1,000", "2,000", "4,000"]); ax.set_xlabel("見る年の数"); ax.set_ylabel("いちばん長い抜けの平均（年）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("見る年が増えると、いちばん長い抜けも伸びる")
    save(fig, "a3959_by_years_read.png", SRC[:-1] + "、500・2,000・4,000年は別の乱数）。どれも2,000か所。短い縦線は平均±1.96×標準誤差")


if __name__ == "__main__":
    main()
