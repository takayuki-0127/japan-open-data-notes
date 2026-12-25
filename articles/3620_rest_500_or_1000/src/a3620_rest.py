"""3620：休ませた芝生にまた人が歩いたときの、前の踏み跡との重なり"""
import copy, csv, json, sys
from common import *

VAR = {"別の6か所の出入り口": dict(gates=GATES_B), "感じ方のぶれを5%に": dict(feel=0.05), "踏まれていない草の歩きにくさを1.6に": dict(hard=1.6), "16方向に進める": dict(ways=16)}
SEEDS = (360901, 360902, 360903, 360904, 360905)
R4 = lambda v: round_half_up(v, 4)
band = lambda v: [R4(x) for x in mean_band(v)]                      # 平均・幅の下・幅の上
pct = lambda a, b: [R4(100 * x) for x in ratio_band(a, b)]          # 平均どうしの割り算（%）と幅
area = lambda s, line=LINE: cells(trail(s["trod"], line)).astype(float)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def write_json(name, d):
    (RES / name).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def checked(s):
    got = rounded(field_check(s)); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def lawn_map(ax, layers, title, gates=GATES):
    """芝生の地図。layers は（マス, 色, 名前）の並びで、後のものを上に塗る"""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    im = np.ones((SIDE, SIDE, 3)) * np.array(to_rgb("#f3f5ee")); im[~GRASS] = to_rgb("#d6d5cf")
    for m, c, _ in layers:
        im[m] = to_rgb(c)
    ax.imshow(im, origin="lower", interpolation="nearest"); ax.set_title(title, fontsize=11, pad=15)
    for (x, y), n in zip(gates, "ABCDEF"):
        dx, dy = (0, -1.7) if y == 0 else (0, 1.7) if y == SIDE - 1 else (-1.7, 0) if x == 0 else (1.7, 0)
        ax.plot(x, y, "o", color=INK, ms=4, clip_on=False); ax.text(x + dx, y + dy, n, ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    for v in ax.spines.values():
        v.set_visible(False)
    return [Patch(color=c, label=n) for _, c, n in layers]


SOURCE = "作成者が置いた架空の芝生（乱数の種 3609）"


RESTS = (0, 250, 500, 1000, 2000)
label = lambda r: f"{r:,}人分"


def ov(a, b, line=LINE):
    v = overlap(trail(a, line), trail(b, line)); k = ~np.isnan(v); return v, [R4(100 * x) for x in mean_band(v[k])], int((~k).sum())


def run(runs, seed, rests, **kw):
    g = generators(runs, seed); a = simulate(runs, gens=g, keep_at=(30, 100), **kw); o = {"before_cells": band(area(a))}; keep = {"before": a}
    for r in rests + ("まっさら",):
        t = None if r == "まっさら" else a["trod"] * (1 - BACK) ** r; s = simulate(runs, groups=150, gens=copy.deepcopy(g), trod=t, **kw); keep[r] = s; v, b, none = ov(a["trod"], s["trod"])
        q = {"overlap": b, "q10_q90_min_max": [R4(100 * float(x)) for x in (q_inv(v[~np.isnan(v)], .1), q_inv(v[~np.isnan(v)], .9), np.nanmin(v), np.nanmax(v))], "lawns_no_trail": none, "after_cells": band(area(s)), "overlap_line30": ov(a["trod"], s["trod"], .3)[1], "overlap_line70": ov(a["trod"], s["trod"], .7)[1]}
        if t is not None:
            q |= {"left_factor": R4((1 - BACK) ** r), "start_trail_cells": R4(cells(trail(t)).mean()), "start_highest_percent": R4(100 * t.max())}
        o["まっさら" if t is None else label(r)] = q
    return o, keep


def main():
    o, k = run(RUNS, FIELD_SEED, RESTS); fc = checked(k["before"]); a = k["before"]["trod"]; out = {"field_check": fc, "main": o}; print(json.dumps(o, ensure_ascii=False), flush=True)
    names = [label(r) for r in RESTS] + ["まっさら"]; V = {n: ov(a, k[r]["trod"])[0] for n, r in zip(names, RESTS + ("まっさら",))}
    d = lambda x, y: [R4(100 * v) for v in mean_band(V[x] - V[y])]
    out["gap_points"] = {"500人分−1,000人分": d("500人分", "1,000人分"), "1,000人分−まっさら": d("1,000人分", "まっさら"), "2,000人分−まっさら": d("2,000人分", "まっさら")}
    out["lawns_500_higher_than_1000"] = int((V["500人分"] > V["1,000人分"]).sum())
    # 新しい踏み跡のうち前の踏み跡にあったマス、前の踏み跡のうち残ったマス
    m0 = trail(a); out["split"] = {n: {"both": band(cells(m0 & (m := trail(k[r]["trod"])))), "before_only": band(cells(m0 & ~m)), "after_only": band(cells(m & ~m0)), "after_in_before_percent": pct(cells(m0 & m), cells(m))} for n, r in zip(names, RESTS + ("まっさら",))}
    # 歩き始めの300人・900人の時点
    g = generators(); simulate(gens=g); early = {}
    for r in (500, 1000):
        s = simulate(groups=90, gens=copy.deepcopy(g), trod=a * (1 - BACK) ** r, keep_at=(30, 60)); early[label(r)] = {f"{n * 10}人": {"cells": band(area({"trod": t})), "overlap": ov(a, t)[1], "lawns_no_trail": ov(a, t)[2]} for n, t in ((30, s["keep"][30]), (60, s["keep"][60]), (90, s["trod"]))}
    out["early"] = early
    out["remake"] = {str(s): run(30, s, (500, 1000))[0] for s in SEEDS}; three = ("500人分", "1,000人分", "まっさら"); out["remake_range"] = {n: [f(v[n]["overlap"][0] for v in out["remake"].values()) for f in (min, max)] for n in three}; print(out["remake_range"], flush=True)
    out["cases"] = {n: run(20, FIELD_SEED, (500, 1000), **v)[0] for n, v in VAR.items()}; print({n: [v[t]["overlap"] for t in three] for n, v in out["cases"].items()}, flush=True)
    write_json("a3620_main.json", out)
    write_csv(RES / "by_rest.csv", ["休ませた時間", "重なり_%", "幅の下", "幅の上", "線3割_%", "線7割_%", "新しい踏み跡のマス", "休み明けのいちばん高い踏まれた割合_%"], [[n, *o[n]["overlap"], o[n]["overlap_line30"][0], o[n]["overlap_line70"][0], o[n]["after_cells"][0], o[n].get("start_highest_percent", 0.0)] for n in names])
    write_csv(RES / "check.csv", ["確かめ", "中身", "500人分_%", "幅の下", "幅の上", "1,000人分_%", "幅の下2", "幅の上2", "まっさら_%", "幅の下3", "幅の上3", "前の踏み跡のマス"], [[g_, n, *v["500人分"]["overlap"], *v["1,000人分"]["overlap"], *v["まっさら"]["overlap"], v["before_cells"][0]] for g_, t in (("作り直し", "remake"), ("置き方", "cases")) for n, v in out[t].items()])
    write_csv(DATA / "lawns.csv", ["芝生"] + names, [[i + 1] + [round_half_up(V[n][i], 6) for n in names] for i in range(RUNS)])
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(6); v = np.array([o[n]["overlap"] for n in names]); ax.bar(x, v[:, 0], .62, color=[BLUE] + [ORANGE] * 4 + [GREEN]); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.3)
    for i in x:
        ax.text(i, v[i, 2] + 1.5, f"{v[i, 0]:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(x, ["休ませない"] + [label(r) + "\n休ませる" for r in RESTS[1:]] + ["まっさらな\n芝生"]); ax.set_ylim(0, 105); ax.set_ylabel("前の踏み跡との重なり（%）"); ax.set_title("休ませる時間を延ばすと、また1,500人が歩いた跡の重なりは減る")
    save(fig, "a3620_by_rest.png", f"縦線は芝生60通りの幅。{SOURCE}", y=-.04)
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.3))
    for ax, r, n in zip(axs, (500, 1000, "まっさら"), ("500人分休ませたあと", "1,000人分休ませたあと", "まっさらな芝生")):
        m = trail(k[r]["trod"])[0]; b = m0[0]; h = lawn_map(ax, [(b & ~m, BLUE, "前だけ"), (m & ~b, ORANGE, "後だけ"), (b & m, INK, "両方")], f"{n}（重なり{100 * (b & m).sum() / (b | m).sum():.1f}%）")
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.02)); fig.suptitle("1つ目の芝生の、前の踏み跡と、また1,500人が歩いたあとの踏み跡", y=1.0); save(fig, "a3620_maps.png", f"60通りのうち番号がいちばん始めの芝生。灰色はふちの舗装路。{SOURCE}", y=-.05)
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); cs = [o] + list(out["cases"].values()); lab = ["主な置き方", "別の6か所の\n出入り口", "感じ方のぶれを\n5%に", "歩きにくさを\n1.6に", "16方向に\n進める"]; x = np.arange(5)
    for d, n, c, h, l in ((-.27, "500人分", ORANGE, None, "500人分休ませる"), (0, "1,000人分", ORANGE, "///", "1,000人分休ませる"), (.27, "まっさら", GREEN, None, "まっさらな芝生")):
        q = [t[n]["overlap"][0] for t in cs]; ax.bar(x + d, q, .25, color="white" if h else c, edgecolor=c, hatch=h, label=l)
        for i, w in enumerate(q):
            ax.text(i + d, w + 1.5, f"{w:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, lab); ax.set_ylim(0, 120); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("前の踏み跡との重なり（%）"); ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9.5); ax.set_title("置き方を変えても、長く休ませるほうが重ならない"); save(fig, "a3620_cases.png", f"主な置き方は芝生60通り、ほかは20通り。{SOURCE}", y=-.04)


if __name__ == "__main__":
    main()
