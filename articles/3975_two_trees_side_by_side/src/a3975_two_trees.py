"""3975 2本の木がならぶとき、香る時間は1本ずつの時間の足し算の何倍か"""
import csv, json
from common import *

NO = 3975
SRC = f"出典：作成者が置いた架空の場（記事{NO}、乱数の種 {NO}）"
GAPS = (2, 3, 5, 7.5, 10, 15)
ASK = (2, 5, 10)
KEYS = ("one_first", "one_second", "sum_of_two", "with_both", "either_alone", "both_alone", "only_when_added")
r2 = lambda v: round_half_up(v, 2)
r3 = lambda v: round_half_up(v, 3)
r4 = lambda v: round_half_up(v, 4)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def two(air, gaps=GAPS, along=False, **kw):
    """木1と木2だけの濃さ（通り×刻み×間）。横に並べるときは木が (0,∓間÷2)、縦に並べるときは (∓間÷2,0)。立つ所は (15,0)"""
    at = lambda s: [(15 + s * g / 2, 0.) if along else (15., s * g / 2) for g in gaps]
    return smell(air, at(1), which=0, **kw), smell(air, at(-1), which=1, **kw)


def count(c, line=LINE, gaps=GAPS):
    """間ごとの、時間の分け方（%）と、足し算に対する倍率"""
    a, b, s = c[0] > line, c[1] > line, c[0] + c[1] > line; out = {}
    for k, g in enumerate(gaps):
        x, y, t = a[:, :, k], b[:, :, k], s[:, :, k]
        o = dict(zip(KEYS, map(pct, (x, y, 0., t, x | y, x & y, t & ~(x | y))))); o["sum_of_two"] = o["one_first"] + o["one_second"]
        o = {q: r4(v) for q, v in o.items()} | {"times": r4(pct(t) / (pct(x) + pct(y))), "times_either_alone": r4(pct(x | y) / (pct(x) + pct(y)))}
        i = np.random.default_rng(1).integers(0, len(t), (1000, len(t))); m = t.mean(1)[i].mean(1) / (x.mean(1) + y.mean(1))[i].mean(1)
        o["times_low"], o["times_high"] = r4(np.quantile(m, .025)), r4(np.quantile(m, .975)); out[f"{g:g}"] = o
    return out


def main():
    got = rounded(field_check()); air = make_air(NO, trees=2); base = two(air); res = {"もと": count(base)}
    many = [count(two(make_air(NO * 100 + i, trees=2))) for i in range(1, 6)]
    remake = {g: {"low": min(m[g]["times"] for m in many), "high": max(m[g]["times"] for m in many),
                  "mean_1000": r4(sum(m[g]["with_both"] for m in many) / sum(m[g]["sum_of_two"] for m in many)), "with_both_mean": r4(np.mean([m[g]["with_both"] for m in many]))} for g in many[0]}
    for line, name in ((.01, "香ると書く線0.01（花の量2倍と同じ）"), (.04, "線0.04（花の量半分と同じ）")): res[name] = count(base, line)
    for name, kw in (("向きのゆれ10度", {"turn": 10.}), ("向きのゆれ35度", {"turn": 35.}), ("1mごとの広がり0.08m", {"spread": .08}), ("1mごとの広がり0.16m", {"spread": .16}), ("風の速さのゆれ0.5", {"swing": .5})):
        res[name] = count(two(air, **kw))
    for dt in (.5, .25): res[f"刻み{dt}秒"] = count(two(make_air(NO, trees=2, dt=dt)))
    L = (4, 10, 20); along = count(two(air, L, along=True), gaps=L)
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "runs": RUNS, "minutes": MINUTES,
               "side_by_side": res, "remake_times": remake, "in_line": along}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["置き方", "木の間（m）", "木1だけの香る時間%", "木2だけの香る時間%", "足し算%", "2本で香る時間%", "どちらか1本だけで線を超える時間%", "どちらも1本だけで線を超える時間%", "足して初めて線を超える時間%", "足し算の何倍か", "何倍かの幅の下", "何倍かの幅の上"],
              [[n, g, *(o[k] for k in KEYS), o["times"], o["times_low"], o["times_high"]] for n, w in [*res.items(), ("縦に並べる（真ん中が15m）", along)] for g, o in w.items()])
    write_csv(DATA / "times_by_gap.csv", ["木の間（m）", *res], [[g, *(w[g]["times"] for w in res.values())] for g in res["もと"]])

    # 図1：足し算と、2本で香る時間
    o = res["もと"]; X = np.arange(len(GAPS)); fig, ax = plt.subplots(figsize=(9, 4.8)); G = [f"{g:g}" for g in GAPS]
    ax.bar(X - .2, [o[g]["sum_of_two"] for g in G], .38, color=GRAY, label="1本ずつの時間の足し算"); ax.bar(X + .2, [o[g]["with_both"] for g in G], .38, color=ORANGE, label="2本で香る時間")
    for i, g in enumerate(G):
        ax.text(i - .2, o[g]["sum_of_two"] + 1.5, f"{r2(o[g]['sum_of_two']):.2f}", ha="center", fontsize=8.5); ax.text(i + .2, o[g]["with_both"] + 1.5, f"{r2(o[g]['with_both']):.2f}", ha="center", fontsize=8.5)
        ax.text(i, -19, f"{r2(o[g]['times']):.2f}倍", ha="center", fontsize=11, color=INK)
    ax.set_xticks(X); ax.set_xticklabels([f"{g}m" for g in G]); ax.set_ylim(0, 140); ax.set_ylabel("20分のうちの%"); ax.set_xlabel("2本の木の間（下の段は、足し算の何倍か）", labelpad=24); ax.legend(frameon=False)
    ax.set_title("間が狭いと足し算よりずっと短く、10mではわずかに超える（風下15m）"); save(fig, f"a{NO}_sum_and_both.png", SRC + "。木1本あたりの花の量は同じ。200通りの平均", y=-.08)

    # 図2：減る分と増える分
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); V = [float(g) for g in GAPS]
    ax.plot(V, [o[g]["both_alone"] for g in G], color=GRAY, marker="s", lw=2, label="どちらも1本だけで香る秒（足し算で2回数える分）"); ax.plot(V, [o[g]["only_when_added"] for g in G], color=ORANGE, marker="o", lw=2, label="足して初めて線を超える秒（足し算にない分）")
    for g, v in zip(G, V):
        for w, c, up in (("both_alone", INK, 1), ("only_when_added", ORANGE, -1)):
            e = o[g][w]; hi = e >= o[g]["both_alone" if w != "both_alone" else "only_when_added"]; ax.annotate(f"{r2(e):.2f}", (v, e), xytext=(6, 4) if w == "both_alone" and hi else (0, 7 if hi else -15), textcoords="offset points", ha="left" if w == "both_alone" and hi else "center", fontsize=8.5, color=c)
    ax.set_xticks(V); ax.set_xticklabels([f"{g}" for g in G]); ax.set_ylim(-6, 56); ax.set_xlabel("2本の木の間（m）"); ax.set_ylabel("20分のうちの%"); ax.legend(frameon=False)
    ax.set_title("増える分が減る分を上回ると、足し算を超える"); save(fig, f"a{NO}_lost_and_gained.png", SRC + "。200通りの平均", y=-0.04)

    # 図3：置き方を変えると
    fig, ax = plt.subplots(figsize=(9, 5)); mk = iter("sv^DPX"); ls = iter(["--", ":", "-.", "--", ":", "-."])
    short = {"香ると書く線0.01（花の量2倍と同じ）": "花の量2倍", "線0.04（花の量半分と同じ）": "花の量半分", "1mごとの広がり0.08m": "広がり0.08m", "1mごとの広がり0.16m": "広がり0.16m", "風の速さのゆれ0.5": "速さのゆれ0.5", "向きのゆれ35度": "向きのゆれ35度"}
    for n, s in short.items(): ax.plot(V, [res[n][g]["times"] for g in G], color=GRAY, ls=next(ls), marker=next(mk), ms=6, lw=1.6, label=s)
    ax.plot(V, [o[g]["times"] for g in G], color=ORANGE, marker="o", lw=2.6, label="主な場"); ax.axhline(1, color=INK, lw=1); ax.set_xlim(1.3, 15.7); ax.text(1.4, 1.012, "足し算と同じ", fontsize=9, ha="left", va="bottom")
    ax.set_xticks(V); ax.set_xticklabels([f"{g}" for g in G]); ax.set_ylim(0, 1.4); ax.set_xlabel("2本の木の間（m）"); ax.set_ylabel("足し算の何倍か"); ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=9)
    ax.set_title("10mで1を超えるかどうかは、置き方で変わる"); save(fig, f"a{NO}_by_setting.png", SRC + "。200通りの平均", y=-0.04)
    print(got == FIELD_EXPECTED)
    for k, v in json.load(open(RES / f"a{NO}_main.json")).items():
        if k != "field_check": print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
