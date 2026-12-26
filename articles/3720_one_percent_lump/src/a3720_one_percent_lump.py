"""3720 全体の1%だけの色のかたまりをでたらめな場所に入れると、色が半分のときより、割合で同じ10%のむらになるまで何回多く折るのか？（粘土のこね混ぜ）

一辺0.1の正方形のかたまりを、はみ出さない範囲のでたらめな場所に置いて折り重ねる。かたまりの場所の乱数は [3720, 0]。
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


LINE = .10


def lump_area(seed=FIELD_SEED, size=.1):
    """粘土ごとの、かたまりの左・右・下・上"""
    s = 3720 if seed == FIELD_SEED else 372000 + seed % 100
    at = np.random.default_rng([s, 0]).random((RUNS, 2)) * (1 - size)
    return lambda r: (at[r, 0], at[r, 0] + size, at[r, 1], at[r, 1] + size)


def compare(half, lump):
    d = lump - half
    return {"half": mean_band(half), "lump": mean_band(lump), "more": mean_band(d), "more_min": d.min(), "more_max": d.max(), "not_more": (d <= 0).sum(),
            "dist": {int(i): int(j) for i, j in zip(*np.unique(d, return_counts=True))}}


def pair(line=LINE, size=.1, **kw):
    s = kw.get("seed", FIELD_SEED)
    return compare(times(follow(24, line, **kw), line), times(follow(24, line, area=lump_area(s, size), **kw), line))


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    folds = 18; half, lump = follow(folds), follow(folds, area=lump_area())
    nh, nl = times(half, LINE), times(lump, LINE); out["main"] = compare(nh, nl); say("主な値", clean(out["main"]))
    out["by_fold"] = {"half": half.mean(0), "lump": lump.mean(0)}
    out["start_range"] = [lump[:, 0].min(), lump[:, 0].max()]
    out["lines"] = {t: compare(times(half, v), times(lump, v)) for t, v in (("20%", .2), ("10%", .1), ("5%", .05))}
    # 色の割合のポイントで同じ線を引いたとき（むら×狙いの割合）
    out["same_points"] = {f"{p}ポイント": compare(times(half * 50, p), times(lump, p / 1.0)) for p in (5, 2, 1)}
    say("線", {k: v["more"] for k, v in clean(out["lines"]).items()}, "ポイント", clean(out["same_points"]))
    out["sizes"] = {}
    for t, s in (("0.25%", .05), ("0.5%", .005 ** .5), ("1%", .1), ("2%", .02 ** .5), ("4%", .2)):
        out["sizes"][t] = out["main"] if t == "1%" else compare(nh, times(follow(24, LINE, area=lump_area(size=s)), LINE))
    say("大きさ", {k: v["more"][0] for k, v in out["sizes"].items()})
    out["ways"] = {t: pair(**o) for t, o in KNEAD_WAYS}; say("置き方", {k: (v["more"][0], v["more_min"], v["more_max"]) for k, v in clean(out["ways"]).items()})
    out["remakes"] = {s: pair(seed=s) for s in REMAKES}
    out["remake_range"] = {k: [f(v[k][0] for v in out["remakes"].values()) for f in (min, max)] for k in ("half", "lump", "more")}
    out["remake_not_more"] = sum(v["not_more"] for v in out["remakes"].values()); say("作り直し", clean(out["remake_range"]), out["remake_not_more"])
    out["grains"] = {str(g): out["main"] if g == GRAINS else pair(grains=g) for g in (50_000, 100_000, 200_000)}; say("粒の数", {k: v["more"][0] for k, v in out["grains"].items()})

    json.dump(clean(out), open(RES / "a3720_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = [[kind, str(t), *v["half"], *v["lump"], *v["more"], v["more_min"], v["more_max"]] for kind, g in
            [("主な場", {"線10%": out["main"]}), ("むらの線", out["lines"]), ("ポイントの線", out["same_points"]), ("かたまりの大きさ", out["sizes"]), ("こね方・区画", out["ways"]), ("作り直し", out["remakes"]), ("粒の数", out["grains"])] for t, v in g.items()]
    write_csv(RES / "variants.csv", ["種類", "置き方"] + [f"{s}{e}" for s in ("半分の回数", "かたまりの回数", "差") for e in ("", "（幅の下）", "（幅の上）")] + ["差のいちばん小さい粘土", "差のいちばん大きい粘土"], rows)
    write_csv(RES / "unevenness_by_fold.csv", ["折った回数", "色が半分のむらの平均", "1%のかたまりのむらの平均"], [[k, half[:, k].mean(), lump[:, k].mean()] for k in range(folds + 1)])
    area = lump_area()
    write_csv(DATA / "folds_per_clay.csv", ["粘土の番号", "かたまりの左の端", "かたまりの下の端", "色が半分の回数", "かたまりの回数"], [[r + 1, area(r)[0], area(r)[2], nh[r], nl[r]] for r in range(RUNS)])

    # 図1：かたまりの断面。差が平均に近い3回で、かたまりが11回の粘土のうち、番号の若いもの
    c = draw_places(); pick = int(np.flatnonzero((nl == 11) & (nh == 8))[0]); fig, ax = plt.subplots(2, 4, figsize=(11, 6.3))
    for i, (ar, u, t) in enumerate([(LEFT_HALF, half, "半分"), (area(pick), lump, "1%")]):
        x, y = draw_grains(pick, area=ar); x, y = x[:20000], y[:20000]; j = 0
        for k in range(12):
            if k: x, y = fold(x, y, c[pick, k - 1])
            if k in (0, 4, 8, 11):
                p = ax[i, j]; p.scatter(x, y, s=.35, color=INK, linewidths=0); p.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal"); [s.set_visible(True) for s in p.spines.values()]
                p.set_title(f"{t}・{f'{k}回' if k else '始め'}　むら{round_half_up(u[pick, k] * 100, 1)}%", fontsize=11); j += 1
    fig.suptitle(f"色が半分（上）と、1%のかたまり（下）の断面：{pick + 1}番の粘土"); fig.tight_layout()
    save(fig, "a3720_sections.png", SRC + "、かたまりの場所は3720。10%を切るのが半分8回・かたまり11回の粘土のうち番号の若いもの。初めの2万粒だけを描いた（1%は同じ粒数を狭い所に置くので黒く見える）")

    # 図2：回数とむら
    fig, ax = plt.subplots(figsize=(8.8, 5)); k = np.arange(13)
    ax.plot(k, half[:, :13].mean(0) * 100, color=BLUE, lw=2.3, marker="o", label="色が半分（左半分）"); ax.plot(k, lump[:, :13].mean(0) * 100, color=PURPLE, lw=2.3, marker="s", label="1%のかたまり")
    ax.axhline(10, color=INK, ls=":", lw=1.3, label="10%の線"); ax.set_yscale("log"); ax.set_yticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1000"]); ax.minorticks_off()
    ax.set(xlabel="折った回数（回）", ylabel="100区画のむら（平均に対する%、目盛りは対数）", ylim=(.4, 1000), xticks=k); ax.set_title("1%のかたまりは、高い所から減り始めて遅れて10%に届く（この場）"); ax.legend(frameon=False)
    save(fig, "a3720_unevenness_by_fold.png", SRC + "、かたまりの場所は3720。200個の平均")

    # 図3：かたまりの大きさと、差の散らばり
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.7)); L = list(out["sizes"].items())
    for i, (t, v) in enumerate(L):
        m = v["lump"]; ax[0].bar(i, m[0], color=PURPLE, width=.66, label="かたまり" if i == 0 else None); ax[0].plot([i, i], m[1:], color=INK, lw=1.4); ax[0].text(i, m[0] + .25, f"{round_half_up(m[0], 3):g}回", ha="center")
    ax[0].bar(len(L), out["main"]["half"][0], color=BLUE, width=.66, label="左半分"); ax[0].plot([len(L)] * 2, out["main"]["half"][1:], color=INK, lw=1.4); ax[0].text(len(L), out["main"]["half"][0] + .25, f"{round_half_up(out['main']['half'][0], 3):g}回", ha="center")
    ax[0].set_xticks(range(len(L) + 1), [t for t, _ in L] + ["50%"]); ax[0].set(xlabel="色の広さ（断面全体に対する割合）", ylabel="むらが10%を切るまでの回数（回）", ylim=(0, 15)); ax[0].set_title("かたまりが小さいほど、多く折る（この場）"); ax[0].legend(frameon=False, loc="upper right", ncol=2)
    d = out["main"]["dist"]; ks = range(min(0, min(d)), max(d) + 2); b = ax[1].bar(ks, [d.get(i, 0) for i in ks], color=LIGHT, width=.75, label="粘土の数"); ax[1].bar_label(b, [str(d[i]) if i in d else "" for i in ks])
    ax[1].axvline(out["main"]["more"][0], ymax=.82, color=INK, ls="--", lw=1.2, label=f"平均{round_half_up(out['main']['more'][0], 3):g}回"); ax[1].set(xlabel="1%のかたまりが、色が半分のときより多く折った回数（回）", ylabel="粘土の数（個）", ylim=(0, max(d.values()) * 1.2)); ax[1].set_xticks(list(ks))
    ax[1].set_title("同じ粘土どうしの差は、1個ずつ大きく違う"); ax[1].legend(frameon=False); fig.tight_layout()
    save(fig, "a3720_sizes_and_differences.png", SRC + "、かたまりの場所は3720。黒い縦線は平均の幅")
    say("終わり")


if __name__ == "__main__":
    main()
