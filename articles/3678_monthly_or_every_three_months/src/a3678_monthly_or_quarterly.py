"""3678 毎月25人が新しく来る会で、残った人の3割が次の会に来なくなるとき、毎月開くのと3か月に1回まとめて開くのとで、2人どうしで取りかえられる人の割合は何ポイント違い、月がたつごとに3割が来なくなるときは向きがどうなるのか？（ほしい物の交換会）

72か月の続きを200通り。来なくなる決まりを「会のたび」と「月ごと」の2通りで動かし、開く間（1・3・6か月）どうしを同じ乱数で比べる。
"""
import json
from common import *

ART = 3678
SRC = "出典：作成者が置いた架空の交換会（乱数の種 3678）"
REMAKE = [366901, 366902, 366903, 366904, 366905]


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def err(band):
    """棒や点に付ける幅の線"""
    b = np.atleast_2d(np.array(band, float)); return [b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]]


def r2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"

from common import _pack

MONTHS, NEW, LIKE, DROP, GAPS = 72, 25, .05, .3, (1, 3, 6)
FROM, TO = 13, 60             # 数えるのは、この月の間に新しく来た人


def pair_people(M):
    """互いにほしい（M とその裏返し）2人の組を、いちばん多くの人が入るように選び、組に入った人の番号"""
    e = np.argwhere(np.triu(M & M.T, 1)); got = _pack(tuple(sorted((1 << int(i)) | (1 << int(j)) for i, j in e)), {})[1]
    return [k for s in got for k in range(len(M)) if s >> k & 1]


def one_run(W, U, arr, gap, drop, by_month):
    """1通りの続き。返り値：組めた月（0は組めず）、最後の月にまだ待っている人、会に来た人の数"""
    here, done, came = np.zeros(len(arr), bool), np.zeros(len(arr), int), []
    for t in range(1, MONTHS + 1):
        if by_month and t > 1: here &= U[:, t] >= drop          # 月が1つ進むたびに来なくなる（会のない月も）
        here |= arr == t
        if t % gap == 0:
            ids = np.flatnonzero(here)
            if FROM <= t <= TO: came.append(len(ids))
            k = ids[pair_people(W[np.ix_(ids, ids)])] if len(ids) else ids
            done[k] = t; here[k] = False
            if not by_month: here &= U[:, t] >= drop             # 会で組めなかった人の一部が次から来ない
    return done, here, came


def scene(redo=0, runs=200, new=NEW, like=LIKE, drop=DROP, rules=(False, True)):
    N = new * MONTHS; arr = np.repeat(np.arange(1, MONTHS + 1), new); c = (arr >= FROM) & (arr <= TO)
    R = {r: {g: {"pct": [], "wait": [], "came": [], "left": []} for g in GAPS} for r in rules}
    for i in range(runs):
        rng = np.random.default_rng([ART, redo, i]); W = rng.random((N, N)) < like; U = rng.random((N, MONTHS + 1)); np.fill_diagonal(W, False)
        for r in rules:
            for g in GAPS:
                done, here, came = one_run(W, U, arr, g, drop, r); z = R[r][g]; got = c & (done > 0)
                z["pct"].append(100 * got.sum() / c.sum()); z["wait"].append((done - arr)[got].mean()); z["came"].append(np.mean(came)); z["left"].append(100 * (here & c).sum() / c.sum())
    out = {}
    for r in rules:
        z = R[r]; o = {str(g): {"swapped_pct": mean_band(z[g]["pct"]), "wait_months": mean_band(z[g]["wait"]), "people_at_fair": mean_band(z[g]["came"]), "still_waiting_pct": float(np.mean(z[g]["left"]))} for g in GAPS}
        d = np.array(z[3]["pct"]) - z[1]["pct"]; o["three_minus_one"] = mean_band(d); o["six_minus_one"] = mean_band(np.array(z[6]["pct"]) - z[1]["pct"]); o["runs_three_higher"] = int((d > 0).sum()); o["runs"] = runs
        out["by_month" if r else "by_fair"] = o
    return out


def check_pairs(runs=300, n=12):
    """別の作り：12人の小さな会で、組の選び方を全部たどった答えと人数が合う数"""
    def best(left, ok):
        if len(left) < 2: return 0
        a, rest = left[0], left[1:]
        return max([best(rest, ok)] + [2 + best([x for x in rest if x != b], ok) for b in rest if ok[a, b]])
    rng = np.random.default_rng([ART, 900]); same = 0
    for _ in range(runs):
        M = rng.random((n, n)) < .35; np.fill_diagonal(M, False); got = pair_people(M); same += len(got) == len(set(got)) == best(list(range(n)), M & M.T)
    return {"runs": runs, "same": same}


KINDS = {"drop10": ("来なくなる割合1割", dict(drop=.1)), "drop50": ("来なくなる割合5割", dict(drop=.5)), "like2": ("ほしいと思う割合2%", dict(like=.02)), "like10": ("ほしいと思う割合10%", dict(like=.1)), "new10": ("毎月10人が新しく来る", dict(new=10))}
RULES = {"by_fair": ("会のたびに3割", BLUE), "by_month": ("月ごとに3割", BROWN)}


def main():
    out = {"field_check": field_result(), "pair_check": check_pairs()}; o = out["main"] = scene()
    out["remake"] = {str(101 + k): scene(101 + k, 100) for k in range(5)}; out["kinds"] = {k: scene(0, 60 if k == "like10" else 100, **a) for k, (_, a) in KINDS.items()}
    write_json(out)
    H = ["changed", "value", "rule", "runs", "months_between", "swapped_pct", "low", "high", "wait_months", "people_at_fair", "still_waiting_pct", "minus_monthly", "minus_monthly_low", "minus_monthly_high"]
    rows = [[n, k, r, z[r]["runs"], g, *z[r][str(g)]["swapped_pct"], z[r][str(g)]["wait_months"][0], z[r][str(g)]["people_at_fair"][0], z[r][str(g)]["still_waiting_pct"], *([0., 0., 0.] if g == 1 else z[r]["three_minus_one" if g == 3 else "six_minus_one"])]
            for n, grp in (("main", {"base": o}), ("remake", out["remake"]), ("kinds", out["kinds"])) for k, z in grp.items() for r in RULES for g in GAPS]
    write_csv(RES / "settings.csv", H, rows); write_csv(DATA / "by_gap.csv", H[2:], [r[2:] for r in rows if r[0] == "main"])
    tick = ["毎月", "3か月に1回", "半年に1回"]

    # ---- 図1：開く間と割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for r, (nm, c) in RULES.items():
        b = np.array([o[r][str(g)]["swapped_pct"] for g in GAPS]); ax.errorbar(GAPS, b[:, 0], yerr=err(b), color=c, ecolor=INK, elinewidth=1, capsize=3, marker="o" if r == "by_fair" else "s", ms=8, lw=2, label=nm + "が来なくなる")
        for g, v in zip(GAPS, b[:, 0]):
            up = r == "by_fair"; ax.text(g + (.12 if up else 0), v + (-5 if up else -6), f"{r2(v, 1)}%", color=c, fontsize=10.5, ha="left" if up else "center") if g > 1 else None
    ax.text(.88, o["by_fair"]["1"]["swapped_pct"][0] + 3.2, "どちらも\n約25%", fontsize=10, ha="center"); ax.set_xticks(GAPS); ax.set_xticklabels(tick); ax.set_xlim(.5, 6.6); ax.set_ylim(0, 75); ax.set_ylabel("取りかえられた人の割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("いつ来なくなるかで、まとめて開くときの向きが逆になる")
    save(fig, "a3678_by_gap.png", SRC + "。黒い線は幅（点より短い）")

    # ---- 図2：待つ月と、会に来る人 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3)); x = np.arange(3)
    for ax, key, lab, ttl in ((axes[0], "wait_months", "月", "来てから組めるまでの月（組めた人）"), (axes[1], "people_at_fair", "人", "1回の会に来る人")):
        for j, (r, (nm, c)) in enumerate(RULES.items()):
            b = np.array([o[r][str(g)][key] for g in GAPS]); ax.bar(x + (j - .5) * .38, b[:, 0], width=.36, color=c, yerr=err(b), ecolor=INK, capsize=3, label=nm)
            for i, v in enumerate(b): ax.text(i + (j - .5) * .38, v[2] + (.09 if key == "wait_months" else 4), r2(v[0], 1), ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels(tick); ax.set_ylabel(lab); ax.set_title(ttl, fontsize=12)
    axes[0].set_ylim(0, 7.2); axes[1].set_ylim(0, 300); axes[0].legend(frameon=False, loc="upper left"); fig.tight_layout(w_pad=2); save(fig, "a3678_wait_and_people.png", SRC + "。黒い線は幅")

    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True); Z = [("主な置き方", o)] + [(KINDS[k][0], out["kinds"][k]) for k in KINDS]; y = np.arange(len(Z))
    for ax, (r, (nm, c)) in zip(axes, RULES.items()):
        b = np.array([z[r]["three_minus_one"] for _, z in Z]); ax.barh(y, b[:, 0], height=.6, color=c, xerr=err(b), ecolor=INK, capsize=3, label="会のたびに来なくなる" if r == "by_fair" else "月ごとに来なくなる"); ax.axvline(0, color=INK, lw=.8); ax.set_xlim(-20, 28); ax.set_xlabel("3か月に1回 − 毎月（ポイント）")
        ax.scatter([out["remake"][k][r]["three_minus_one"][0] for k in out["remake"]], np.full(5, -.45), s=16, color=GRAY, label="作り直し5通り", zorder=3); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
    axes[0].set_yticks(y); axes[0].set_yticklabels([n for n, _ in Z]); axes[0].set_ylim(len(Z) - .5, -.8); fig.suptitle("調べた置き方では、向きは来なくなる時で分かれる", fontsize=13); fig.tight_layout(w_pad=2)
    save(fig, "a3678_settings.png", SRC + "。黒い線は幅。0より右なら、まとめて開くほうが多い", y=-.05)


if __name__ == "__main__":
    main()
