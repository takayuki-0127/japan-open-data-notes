"""3717 左半分だけ色の付いた粘土を、4〜6割の所で折り重ねていくと、100区画のむらが5%を切るのは平均何回目で、
早い回と遅い回とで何回違うのか？（粘土のこね混ぜ）

横1・縦1の断面を、横にのばして折り重ね、もとの四角に戻す。200個の粘土で、むらが初めて5%を下回る回数を数える。
場の乱数だけを使い、この記事の番号の種は使わない。
"""
import csv, json, time
from common import *

BASE = dict(seed=FIELD_SEED, runs=RUNS, grains=GRAINS, low=LOW, high=HIGH, style="fold", side=SIDE, sides=False)
KNEAD_WAYS = [("切って重ねる", dict(style="cut")), ("折る場所3〜7割", dict(low=0.3, high=0.7)), ("折る場所4.5〜5.5割", dict(low=0.45, high=0.55)),
              ("折る側でたらめ", dict(sides=True)), ("64区画", dict(side=8)), ("144区画", dict(side=12))]
REMAKES = [FIELD_SEED * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空の粘土の断面（乱数の種 3717）"


def follow(folds, line=None, area=LEFT_HALF, places=None, **kw):
    """粘土ごとにこね、むら［粘土×（始め・1回・…）］を返す。line を置くと、下回った所で止めて残りは空のまま。
    area は色の付いた所（粘土ごとに変えるときは関数）、places は折る場所［粘土×回目］"""
    o = dict(BASE, **kw)
    c = draw_places(o["seed"], o["runs"], o["low"], o["high"]) if places is None else places
    side_flip = draw_sides(o["seed"], o["runs"]) if o["sides"] else None
    out = np.full((o["runs"], folds + 1), np.nan)
    for r in range(o["runs"]):
        x, y = draw_grains(r, o["seed"], o["grains"], area(r) if callable(area) else area)
        out[r, 0] = unevenness(counts(x, y, o["side"]))
        for k in range(folds):
            if side_flip is not None and side_flip[r, k]:
                x = 1 - x
            x, y = fold(x, y, c[r, k], o["style"])
            out[r, k + 1] = unevenness(counts(x, y, o["side"]))
            if line is not None and out[r, k + 1] < line:
                break
    return out


def times(u, line=MIXED):
    """線を初めて下回った回数。下回らない粘土があれば止める"""
    n = first_below(u, line)
    if (n < 0).any():
        raise RuntimeError("線を下回らない粘土がある")
    return n


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6) if np.isfinite(v) else None
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[clean(t) for t in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        if len({len(r) for r in csv.reader(f)}) != 1:
            raise RuntimeError("列の数がそろわない")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


T0 = time.process_time()


def say(*a):
    print(f"[{time.process_time() - T0:.0f}s]", *a, flush=True)


def spread(n):
    s = np.sort(n)
    return {"mean": mean_band(n), "p10": q_inv(n, .1), "p90": q_inv(n, .9), "earliest": s[0], "latest": s[-1], "gap": s[-1] - s[0],
            "dist": {int(a): int(b) for a, b in zip(*np.unique(n, return_counts=True))}}


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    folds = 18
    u = follow(folds); n = times(u)
    out["main"] = spread(n)
    out["main"]["back_over_line"] = sum((u[i, n[i]:] >= MIXED).any() for i in range(RUNS))
    out["by_fold"] = [{"fold": k, "mean": mean_band(u[:, k]), "p10": q_inv(u[:, k], .1), "p50": q_inv(u[:, k], .5), "p90": q_inv(u[:, k], .9),
                       "below_line": (n <= k).sum()} for k in range(13)]
    out["mean_curve_first_below"] = first_below(u.mean(0))[0]
    out["lines"] = {f"{int(l * 100)}%": spread(times(u, l)) for l in (.10, .05, .03)}
    say("主な値", clean(out["main"]))

    # 粒を使わず、層の足し算で出した回数
    c = draw_places()
    lay = np.array([[layer_unevenness(c[r, :k]) for k in range(13)] for r in range(RUNS)]); nl = times(lay)
    out["layers"] = {"mean": mean_band(nl), "same_as_grains": (nl == n).mean() * 100, "largest_difference": np.abs(nl - n).max(),
                     "mean_by_fold": lay.mean(0)}
    say("層の足し算", clean(out["layers"]))

    starts = [("真ん中の半分", (.25, .75, 0, 1)), ("下半分", (0, 1, 0, .5))]
    out["starts"] = {"左半分": spread(n), **{t: spread(times(follow(folds, MIXED, area=a))) for t, a in starts}}
    out["ways"] = {}
    for t, o in KNEAD_WAYS:
        w = times(follow(folds, MIXED, **o)); out["ways"][t] = {**spread(w), "minus_main": mean_band(w - n)}   # 同じ番号の粘土どうしの差
    say("置き方", clean(out["ways"]))
    rem = [times(follow(folds, MIXED, seed=s)) for s in REMAKES]
    out["remakes"] = {s: spread(m) for s, m in zip(REMAKES, rem)}
    out["remake_range"] = {"mean": [min(m.mean() for m in rem), max(m.mean() for m in rem)],
                           "gap": [min(int(m.max() - m.min()) for m in rem), max(int(m.max() - m.min()) for m in rem)]}
    out["all_1200"] = spread(np.concatenate([n] + rem)); say("作り直し", clean(out["remake_range"]), clean(out["all_1200"]))
    out["grains"] = {str(g): spread(n if g == GRAINS else times(follow(folds, MIXED, grains=g))) for g in (25_000, 50_000, 100_000, 200_000, 400_000)}
    say("粒の数", {k: v["mean"][0] for k, v in out["grains"].items()})

    json.dump(clean(out), open(RES / "a3717_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "unevenness_by_fold.csv", ["折った回数", "むらの平均", "平均の幅の下", "平均の幅の上", "10%点", "真ん中", "90%点", "そこまでに混ざった粘土の数", "層の足し算の平均"],
              [[d["fold"], *d["mean"], d["p10"], d["p50"], d["p90"], d["below_line"], lay.mean(0)[d["fold"]]] for d in out["by_fold"]])
    row = lambda kind, t, d: [kind, t, *d["mean"], d["p10"], d["p90"], d["earliest"], d["latest"]]
    write_csv(RES / "variants.csv", ["種類", "置き方", "回数の平均", "平均の幅の下", "平均の幅の上", "10%点", "90%点", "いちばん早い", "いちばん遅い"],
              [row("主な場", "場のまま", out["main"])] + [row("線", t, d) for t, d in out["lines"].items()] + [row("始めの色の場所", t, d) for t, d in out["starts"].items()]
              + [row("こね方・区画", t, d) for t, d in out["ways"].items()] + [row("作り直し", str(t), d) for t, d in out["remakes"].items()]
              + [row("粒の数", t, d) for t, d in out["grains"].items()])
    write_csv(DATA / "folds_per_clay.csv", ["粘土の番号", "混ざるまでの回数", "層の足し算での回数"] + [f"{k}回目のむら" for k in range(4, 11)],
              [[r + 1, n[r], nl[r], *u[r, 4:11]] for r in range(RUNS)])

    # 図1：断面。混ざるまでの回数が平均に近い9回の粘土のうち、番号の若いもの
    pick = int(np.flatnonzero(n == 9)[0]); x, y = draw_grains(pick); x, y = x[:20000], y[:20000]
    out_pick = [0, 1, 2, 3, 4, 5, 7, 9]; fig, ax = plt.subplots(2, 4, figsize=(11, 6.3)); a = ax.ravel(); j = 0
    for k in range(10):
        if k: x, y = fold(x, y, c[pick, k - 1])
        if k in out_pick:
            a[j].scatter(x, y, s=.35, color=INK, linewidths=0); a[j].set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")
            a[j].set_title(f"{k}回　むら{round_half_up(u[pick, k] * 100, 1)}%" if k else f"始め　むら{round_half_up(u[pick, 0] * 100, 1)}%", fontsize=11)
            for s in a[j].spines.values(): s.set_visible(True)
            j += 1
    fig.suptitle(f"折るほど層が細かくなる：{pick + 1}番の粘土の断面（黒い点が色の付いた所）", fontsize=13)
    fig.tight_layout()
    save(fig, "a3717_sections.png", SRC + "。9回で5%を切った粘土のうち番号のいちばん若いもの。初めの2万粒だけを描いた")

    # 図2：回数とむら
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); k = np.arange(13)
    for r in range(RUNS): ax.plot(k, u[r, :13] * 100, color=LIGHT, lw=.6, alpha=.6, label="粘土1個ずつ" if r == 0 else None)
    ax.plot(k, u[:, :13].mean(0) * 100, color=BLUE, lw=2.4, marker="o", label="200個の平均")
    ax.axhline(5, color=INK, ls=":", lw=1.3, label="5%の線")
    ax.set(xlabel="折った回数（回）", ylabel="100区画のむら（%）", ylim=(0, 104), xlim=(-.2, 12.2), xticks=k)
    ax.set_title("初めの3回はほとんど減らず、4〜6回目で大きく減る（この場）"); ax.legend(frameon=False)
    save(fig, "a3717_unevenness_by_fold.png", SRC)

    # 図3：回数の散らばりと、置き方
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    d = out["main"]["dist"]; ks = range(6, 12); b = ax[0].bar(ks, [d.get(i, 0) for i in ks], color=BLUE, width=.75, label="主な場の粘土")
    ax[0].bar_label(b, [str(d[i]) if i in d else "" for i in ks]); ax[0].axvline(out["main"]["mean"][0], color=INK, ls="--", lw=1.2, label="平均8.755回" if clean(out["main"]["mean"][0]) == 8.755 else "平均")
    ax[0].set(xlabel="5%を切った回数（回）", ylabel="粘土の数（個）", ylim=(0, 158)); ax[0].set_title("早い7回と遅い10回"); ax[0].legend(frameon=False, loc="upper left", fontsize=9.5)
    L = [("主な場", out["main"], BLUE)] + [("色を真ん中の半分に", out["starts"]["真ん中の半分"], GRAY), ("色を下半分に", out["starts"]["下半分"], GRAY)] \
        + [(t, v, BROWN if t == "切って重ねる" else GRAY) for t, v in out["ways"].items()] + [("線を10%に", out["lines"]["10%"], GRAY), ("線を3%に", out["lines"]["3%"], GRAY)]
    for i, (t, v, col) in enumerate(L):
        m = v["mean"]; ax[1].plot(m[1:], [i, i], color=INK, lw=1.2); ax[1].plot(m[0], i, "o", color=col, ms=8); ax[1].text(m[2] + .1, i, f"{round_half_up(m[0], 3):g}", va="center", fontsize=9.5)
    ax[1].set_yticks(range(len(L)), [t for t, *_ in L]); ax[1].invert_yaxis(); ax[1].set(xlabel="5%（または決めた線）を切るまでの平均の回数（回）", xlim=(6, 10.4))
    ax[1].set_title("始めの色の場所と線の置き方で動く"); ax[1].grid(axis="x", color="#e6e6e2", lw=.7); ax[1].set_axisbelow(True)
    fig.tight_layout(); save(fig, "a3717_counts_and_variants.png", SRC + "。右の横線は平均の幅（粘土1個を1つの単位にした±1.96×標準誤差）")
    say("終わり")


if __name__ == "__main__":
    main()
