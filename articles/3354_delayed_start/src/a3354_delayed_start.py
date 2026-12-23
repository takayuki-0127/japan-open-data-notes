"""3354 行き先をでたらめに決めた16人で、歩いている2人が0.5より近づかないように出る時を遅らせる決まりにすると、全員が着く時刻は何倍に延びるのか？（隊形の移り変わり）

共通の場（場の種3345）のでたらめ→でたらめ。全員が速さ1で歩き、長く歩く人から順に、先に決めた人と近づかないいちばん早い出る時を0.1刻みで決める。
別の決まり（道が近い人が先に決まっていたら、その人が着いてから出る）も並べる。
"""
import json
import numpy as np
from common import (make_field, circle, grid, two_rows, spread, table, placed, shortest_sum, shortest_longest, seg_min, closest, wait_times, mean_band, ratio_band, q_inv,
                    round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, NEAR, RES, DATA, save, plt, ORANGE, BLUE, GREEN, INK)

SRC = "出典：作成者が置いた架空の場（記事3354。乱数の種 3345）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def length(S, E):
    return np.sqrt(((E - S) ** 2).sum(-1))


def brief(w, d, ok=None):
    a, b = (w + d).max(1), d.max(1); r = ratio_band(a, b)
    o = {"moves": len(d), "together": float(b.mean()), "finish": float(a.mean()), "times": r[0], "times_low": r[1], "times_high": r[2], "late_people_pct": 100 * float((w > 0).mean()),
         "mean_wait": float(w.mean()), "not_longer_pct": 100 * float((a <= b + 1e-9).mean())}
    if ok is not None:
        o["all_decided_pct"] = 100 * float(ok.mean())
    return o


def late(S, E, how="long", near=NEAR, step=.1, stand=False):
    """0.1刻みで出る時を決める決まり"""
    d = length(S, E); o = np.argsort({"long": -d, "short": d, "number": np.broadcast_to(np.arange(d.shape[1]), d.shape)}[how], 1, kind="stable")
    w, ok = wait_times(S, E, o, near, step, stand); return w, d, ok


def way_gap(S, E):
    """まっすぐの道と道の、いちばん近い距離［移り変わり×組］（歩く時刻は見ない）"""
    i, j = np.triu_indices(S.shape[1], 1); p, q, r, s = S[:, i], E[:, i], S[:, j], E[:, j]
    c = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    x = (c(q - p, r - p) * c(q - p, s - p) < 0) & (c(s - r, p - r) * c(s - r, q - r) < 0)
    m = np.min([seg_min(p - r, p - s), seg_min(q - r, q - s), seg_min(r - p, r - q), seg_min(s - p, s - q)], 0)
    return np.where(x, 0, m)


def after_done(S, E, sign=-1):
    """道が NEAR より近い人が先に決まっていたら、その人たちが着いてから出る決まり。出る時と、道の近い組の数"""
    N, n = S.shape[:2]; d = length(S, E); o = np.argsort(sign * d, 1, kind="stable"); i, j = np.triu_indices(n, 1)
    M = np.zeros((N, n, n), bool); M[:, i, j] = M[:, j, i] = way_gap(S, E) < NEAR; end = np.zeros((N, n)); w = np.zeros((N, n)); r = np.arange(N)
    for k in range(n):
        q = o[:, k]; w[r, q] = (M[r, q] * end).max(1); end[r, q] = w[r, q] + d[r, q]
    return w, d, M.sum((1, 2)) / 2


def closest_left(S, E, w, d):
    """決まった出る時で歩いたとき、2人とも歩いている間のいちばん近い距離"""
    i, j = np.triu_indices(S.shape[1], 1); lo, hi = np.maximum(w[:, i], w[:, j]), np.minimum((w + d)[:, i], (w + d)[:, j])
    f = lambda q, t: S[:, q] + (E - S)[:, q] * np.clip((t - w[:, q]) / d[:, q], 0, 1)[..., None]
    return np.where(hi > lo, seg_min(f(i, lo) - f(j, lo), f(i, hi) - f(j, hi)), 9.)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S, G, mx = make_field(); E = placed(G, mx); w, d, _ = late(S, E); w2, _, gap = after_done(S, E); per = (w + d).max(1) / d.max(1)
    out["main"] = brief(w, d); out["main"].update({"per_move_times_q10_50_90": [float(q_inv(per, q)) for q in (.1, .5, .9)], "per_move_times_most": float(per.max()),
                  "late_people_wait_mean": float(w[w > 0].mean()), "together_near_pairs": float((closest(S, E, "speed") < NEAR).sum(1).mean())})
    out["after_done"] = brief(w2, d); out["after_done"]["near_way_pairs"] = float(gap.mean())
    out["after_done_short_first"] = brief(after_done(S, E, 1)[0], d)
    m = np.concatenate([closest_left(S[k:k + 2000], E[k:k + 2000], w[k:k + 2000], d[k:k + 2000]) for k in range(0, 10000, 2000)])
    m2 = np.concatenate([closest_left(S[k:k + 2000], E[k:k + 2000], w2[k:k + 2000], d[k:k + 2000]) for k in range(0, 10000, 2000)])
    out["check_left"] = {"closest": float(m.min()), "near_pairs": int((m < NEAR).sum()), "after_done_closest": float(m2.min()), "after_done_near_pairs": int((m2 < NEAR).sum())}
    re = []
    for s in range(FIELD_SEED * 100 + 1, FIELD_SEED * 100 + 6):
        A, B, q = make_field(s); B = placed(B, q); x, y, _ = late(A, B); re.append({"seed": s, "times": brief(x, y)["times"], "after_done_times": brief(after_done(A, B)[0], y)["times"]})
    out["remake"] = re; out["remake_range"] = {k: [min(r[k] for r in re), max(r[k] for r in re)] for k in ("times", "after_done_times")}
    cs = []

    def add(nm, A, B, **kw):
        x, y, ok = late(A, B, **kw); cs.append({"case": nm, **brief(x, y, ok)})
    add("決める順：番号順", S, E, how="number"); add("決める順：短く歩く人から", S, E, how="short")
    add("線0.3", S, E, near=.3); add("線1", S, E, near=1.); add("刻み0.05", S, E, step=.05); add("刻み0.5", S, E, step=.5)
    for n in (8, 32):
        A, B, q = make_field(n=n); add(f"{n}人", A[:4000], placed(B, q)[:4000])
    add("でたらめ→円", S, placed(spread(circle()), mx)); add("でたらめ→格子", S, placed(spread(grid()), mx)); add("でたらめ→2列", S, placed(spread(two_rows()), mx))
    C = table(S, G); add("行き先：合計を短く", S, placed(G, shortest_sum(C))); add("行き先：最長を短く", S, placed(G, shortest_longest(C)))
    out["cases"] = cs; wcsv(RES / "cases.csv", cs)
    ok = late(S[:2000], E[:2000], stand=True)[2]; out["standing_too"] = {"moves": 2000, "all_decided_pct": [100 * v for v in mean_band(ok)]}
    wcsv(DATA / "first_move.csv", [{"person": k + 1, "distance": float(d[0, k]), "leave": float(w[0, k]), "leave_after_done": float(w2[0, k])} for k in range(16)])
    edge = np.arange(1, 2.6, .1); wcsv(DATA / "per_move_times.csv", [{"times_from": round(float(a), 1), "moves": int(((per >= a - 1e-9) & (per < a + .1 - 1e-9)).sum())} for a in edge])
    with open(RES / "a3354_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：1通り目の、出る時と着く時 ----
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 4.9), sharey=True, sharex=True); o = np.argsort(-d[0], kind="stable")
    for ax, v, t, st in ((axs[0], w[0] * 0, "全員が同時に出る", {"fc": "white", "ec": ORANGE}), (axs[1], w[0], "0.1刻みで遅らせる", {"fc": ORANGE, "ec": ORANGE}), (axs[2], w2[0], "近い道の人が着いてから出る", {"fc": "white", "ec": ORANGE, "hatch": "////"})):
        ax.barh(range(16), d[0][o], left=v[o], height=.66, **st); x = (v + d[0]).max(); ax.axvline(x, color=INK, ls=":", lw=1.2); ax.set_title(f"{t}\n全員が着く時刻 {lab(x)}", fontsize=11.5); ax.set_xlabel("時刻（速さ1で歩く）")
    axs[0].invert_yaxis(); axs[0].set_yticks(range(16)); axs[0].set_yticklabels([f"{k + 1}番" for k in o], fontsize=8.5); axs[0].set_ylabel("人（上ほど長く歩く。上から順に決める）")
    save(fig, "a3354_first_move.png", SRC + "。でたらめ→でたらめの1通り目。棒は歩いている間、点線は全員が着く時刻")

    # ---- 図2：2つの決まり ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); M, Q = out["main"], out["after_done"]
    for i, (v, r, st) in enumerate(((M["together"], None, {"fc": "white", "ec": ORANGE}), (M["finish"], M, {"fc": ORANGE, "ec": ORANGE}), (Q["finish"], Q, {"fc": "white", "ec": ORANGE, "hatch": "////"}))):
        ax.bar(i, v, .6, lw=1.4, **st); ax.text(i, v + 1, lab(v) + (f"（{lab(r['times'])}倍）" if r else "（もと）"), ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(["全員が同時に出る\n（近づく組は残る）", "0.1刻みで、近づかない\nいちばん早い時に出る", "道が0.5より近い人が\n着いてから出る"]); ax.set_ylim(0, 56); ax.set_ylabel("全員が着く時刻の平均（速さ1）")
    ax.set_title("延び方は、遅らせる決まりで大きく変わる（でたらめ→でたらめ）"); save(fig, "a3354_two_rules.png", SRC + "。10,000通りの平均。歩いている2人だけを見る")

    # ---- 図3：置き方を変える ----
    z = [("主な置き方（長い人から・線0.5・刻み0.1）", M)] + [(r["case"], r) for r in cs]; fig, ax = plt.subplots(figsize=(8.8, 6))
    for i, (n, r) in enumerate(z):
        ax.barh(i, r["times"], .62, color=BLUE if "合計" in n else GREEN if "最長" in n else ORANGE); ax.plot([r["times_low"], r["times_high"]], [i, i], color=INK, lw=1.4); ax.text(r["times_high"] + .02, i, f"{lab(r['times'], 3)}倍", va="center", fontsize=10)
    ax.axvline(1, color=INK, ls=":", lw=1.1); ax.set_yticks(range(len(z))); ax.set_yticklabels([n for n, _ in z]); ax.invert_yaxis(); ax.set_xlim(0, 1.8); ax.set_xlabel("全員が着く時刻は、同時に出るときの何倍か（点線は1倍）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=t) for c, t in ((ORANGE, "行き先はでたらめ"), (BLUE, "合計を短く決める"), (GREEN, "最長を短く決める"))], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.4, -.1))
    ax.set_title("0.1刻みの決まりでも、線・人数・決める順で動く"); save(fig, "a3354_cases.png", SRC + "。8人・32人は4,000通り、ほかは10,000通り。黒い線は幅", y=-.05)


if __name__ == "__main__":
    main()
