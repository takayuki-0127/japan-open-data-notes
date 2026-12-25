"""3604 50枚敷いた所から、あと何枚入るか。同じ50枚でも敷き方で変わるか（敷物の場所取り）

共通の場（場の種3597）の芝生で、はじめの50枚の敷き方だけを変え、51枚目からはどれもでたらめに敷く。この場面の乱数は引かない。
"""
import csv, json, time
from matplotlib.patches import Patch, Rectangle
from common import *

REMAKE = [359701, 359702, 359703, 359704, 359705]    # 場を作り直す5通りの種
SRC = "出典：作成者が置いた架空の芝生（乱数の種 3597）"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def num(v, nd=1):
    return f"{round_half_up(v, nd):,.{nd}f}"


def pct(b):
    return [100 * v for v in b]


def span(bands):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    v = [b[0] for b in bands]
    return [min(v), max(v)]


def bars(ax, x, v, width=.6, nd=1, unit="", up=None, size=10, **kw):
    """幅の線と数字を付けた棒。v は（平均・幅の下・幅の上）の列"""
    ax.bar(x, [i[0] for i in v], width, **kw)
    ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in zip(x, v):
        ax.text(i, t[2] + up, num(t[0], nd) + unit, ha="center", va="bottom", fontsize=size)


def draw_lawn(ax, mats, sizes, colors, width=WIDTH, depth=DEPTH, late=None):
    """芝生を上から見た図（1マス10cmをmに直す）。late 番目より後の敷物は白抜きにする"""
    ax.add_patch(Rectangle((0, 0), width / 10, depth / 10, facecolor="none", edgecolor=INK, lw=1.4, zorder=3))
    for i, (x, y, k) in enumerate(mats):
        a, b = sizes[k]; white = late is not None and i >= late
        ax.add_patch(Rectangle((x / 10, y / 10), a / 10, b / 10, facecolor="white" if white else colors[k], edgecolor=INK, lw=.5, zorder=2))
    ax.set_xlim(-.3, width / 10 + .3); ax.set_ylim(-.3, depth / 10 + .3); ax.set_aspect("equal"); ax.set_yticks(range(0, depth // 10 + 1, 5)); ax.set_xticks(range(0, width // 10 + 1, 5)); ax.set_xlabel("横（m）"); ax.set_ylabel("奥行き（m）")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)


N0 = 50


def start50(r, how, **kw):
    """はじめの50枚を敷いた芝生。random：でたらめ、touch：ふちかほかの敷物に付ける、corner：隅から横に並べ、下の行から詰める"""
    lawn = Lawn(**kw); a = lawn.sizes[0][0]
    if how == "corner":
        row = lawn.width // a
        for i in range(N0):
            lawn.put(i % row * a, i // row * a)
    else:
        for v in r[:N0]:
            lawn.pick(lawn.touching() if how == "touch" else lawn.free(), v)
    return lawn


def after(u, how, share=False, guide=False, **kw):
    """51枚目から満員までに入った枚数［回］。share=True なら50枚の時点の置ける割合（%）も返す。guide=True は、51枚目からを、敷ける所の下の行の左から順に案内する"""
    n, o = [], []
    for r in u:
        lawn = start50(r, how, **kw); assert len(lawn.mats) == N0; o.append(100 * len(lawn.free()) / lawn.cover[0].size)
        n.append(len(fill(np.zeros(DRAW) if guide else r, lawn=lawn, start=N0).mats) - N0)
    return (np.array(n), np.array(o)) if share else np.array(n)


HOW = {"random": "でたらめに50枚", "touch": "付けて50枚", "corner": "隅から詰めて50枚"}


def main():
    t0 = time.time(); out = {"field_check": check()}; u = draw_field(); full = full_counts(u); n, o = {}, {}
    for h in HOW:
        n[h], o[h] = after(u, h, True)
    assert (n["random"] == full - N0).all()
    s = lambda v: {"more": mean_band(v), "sd": float(v.std(ddof=1)), "min": int(v.min()), "max": int(v.max())}
    out["main"] = {h: s(n[h]) | {"open_pct_at_50": mean_band(o[h])} for h in HOW} | {"estimate": TILES - N0}
    out["diff_to_random"] = {h: mean_band(n[h] - n["random"]) for h in ("touch", "corner")}; out["corner_minus_touch"] = mean_band(n["corner"] - n["touch"])
    out["not_more_than_random_runs"] = {h: int((n[h] <= n["random"]).sum()) for h in ("touch", "corner")}
    out["at_mats"] = [dict(mats=a, more=mean_band(full - a), estimate=TILES - a, pct_of_estimate=pct(np.array(mean_band(full - a)) / (TILES - a)), miss=float(TILES - full.mean())) for a in (30, 50, 70)]
    q = np.argsort(np.argsort(o["random"], kind="stable")) * 3 // RUNS; out["open_share_and_more"] = {"corr": float(np.corrcoef(o["random"], n["random"])[0, 1])} | {k: {"open_pct": float(o["random"][q == i].mean()), "more": mean_band(n["random"][q == i]), "runs": int((q == i).sum())} for i, k in enumerate(("low", "middle", "high"))}
    out["open_share_and_more"]["high_minus_low"] = float(n["random"][q == 2].mean() - n["random"][q == 0].mean())
    g = after(u, "random", guide=True); out["guide_after_random50"] = s(g) | {"plus": mean_band(g - n["random"])}
    out["remake"] = {}
    for e in REMAKE:
        v = draw_field(e); r = {h: after(v, h) for h in HOW}; k = after(v, "random", guide=True)
        out["remake"][str(e)] = {h: mean_band(r[h]) for h in HOW} | {"guide": mean_band(k), "touch_minus_random": mean_band(r["touch"] - r["random"]), "corner_minus_random": mean_band(r["corner"] - r["random"])}
    out["remake_span"] = {k: span([r[k] for r in out["remake"].values()]) for k in ("random", "touch", "corner", "guide", "touch_minus_random", "corner_minus_random")}
    out["checks"] = {"no_edge": {"runs": 300} | {h: mean_band(after(u[:300], h, wrap=True)) for h in ("random", "corner")}, "grid_5cm": {"runs": 200} | {h: mean_band(after(u[:200], h, sizes=((40, 40),), width=600, depth=400)) for h in HOW}, "lawn_40x15": {"runs": RUNS} | {h: mean_band(after(u, h, width=400, depth=150)) for h in HOW}, "lawn_20x30": {"runs": RUNS} | {h: mean_band(after(u, h, width=200, depth=300)) for h in HOW}}
    dump(RES / "a3604_main.json", out)
    names = {"no_edge": "端のない芝生（300回）", "grid_5cm": "5cm刻み（200回）", "lawn_40x15": "40m×15m", "lawn_20x30": "20m×30m"}
    row = lambda name, r: dict(name=name) | {h: r[h][0] if h in r else "" for h in HOW}
    write_csv(RES / "ways.csv", [row("主な置き方", {h: out["main"][h]["more"] for h in HOW})] + [row(names[k], r) for k, r in out["checks"].items()] + [row(f"作り直し（種 {e}）", r) for e, r in out["remake"].items()])
    write_csv(RES / "at_mats.csv", [dict(mats=r["mats"], estimate=r["estimate"], more=r["more"][0], low=r["more"][1], high=r["more"][2], pct_of_estimate=r["pct_of_estimate"][0]) for r in out["at_mats"]])
    write_csv(DATA / "more_per_run.csv", [dict(run=i + 1, random=int(n["random"][i]), touch=int(n["touch"][i]), corner=int(n["corner"][i]), guide_after_random50=int(g[i]), open_pct_random=float(o["random"][i])) for i in range(RUNS)])

    # 図1：1回目の芝生
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1)); color = {"random": BLUE, "touch": ORANGE, "corner": "white"}
    for ax, h in zip(axes, HOW):
        lawn = start50(u[0], h); fill(u[0], lawn=lawn, start=N0); draw_lawn(ax, lawn.mats, lawn.sizes, (color[h],), late=N0)
        if h == "corner":
            for x, y, _ in lawn.mats[:N0]:
                ax.add_patch(Rectangle((x / 10, y / 10), 2, 2, facecolor="white", edgecolor=ORANGE, hatch="///", lw=.6, zorder=2.5))
        ax.set_title(f"{HOW[h]}：あと{len(lawn.mats) - N0}枚で満員", fontsize=11.5)
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor=INK, label="はじめの50枚（でたらめ）"), Patch(facecolor=ORANGE, edgecolor=INK, label="はじめの50枚（付けて敷く）"), Patch(facecolor="white", edgecolor=ORANGE, hatch="///", label="はじめの50枚（隅から詰める）"), Patch(facecolor="white", edgecolor=INK, label="51枚目から（どれもでたらめ）")], frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, .94), fontsize=9.5)
    save(fig, "a3604_lawn.png", SRC + "。1,000回のうち1回目の芝生")

    # 図2：あと何枚
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); st = [dict(color=BLUE), dict(color=ORANGE), dict(facecolor="white", edgecolor=ORANGE, hatch="///", lw=1.4), dict(facecolor="white", edgecolor=BLUE, lw=1.6)]
    for i, (v, k) in enumerate(zip([out["main"][h]["more"] for h in HOW] + [out["guide_after_random50"]["more"]], st)):
        bars(ax, [i], [v], .58, unit="枚", up=1, size=11, **k)
    ax.axhline(100, color=INK, ls=":", lw=1.8); ax.text(3.45, 101.5, "残りの広さからの見込み「あと100枚」", ha="right", va="bottom", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(["でたらめに50枚\n→でたらめ", "付けて50枚\n→でたらめ", "隅から詰めて50枚\n→でたらめ", "でたらめに50枚\n→下の左から案内"]); ax.set_ylim(0, 112); ax.set_xlim(-.5, 3.5); ax.set_ylabel("51枚目から満員までに入った枚数"); ax.set_title("同じ50枚でも、敷き方で「あと何枚」は変わる", fontsize=12.5)
    save(fig, "a3604_more.png", SRC + "。1,000回の平均。細い線は幅")

    # 図3：置ける割合とあとの枚数
    fig, ax = plt.subplots(figsize=(7.8, 4.8)); w = out["open_share_and_more"]
    ax.plot(o["random"], n["random"], "o", color=LIGHT, ms=4, alpha=.8, mec="none", label="1回ずつの芝生（1,000回）"); ax.plot([w[k]["open_pct"] for k in ("low", "middle", "high")], [w[k]["more"][0] for k in ("low", "middle", "high")], "o-", color=BLUE, ms=9, mec=INK, label="置ける割合の低い順に3つに分けた平均")
    for k in ("low", "middle", "high"):
        ax.text(w[k]["open_pct"], w[k]["more"][0] + .9, num(w[k]["more"][0]) + "枚", ha="center", fontsize=10.5, bbox=dict(facecolor="white", edgecolor="none", pad=.6, alpha=.85))
    ax.set_xlabel("50枚敷いた時点の置ける割合（%）"); ax.set_ylabel("あと入った枚数"); ax.set_ylim(20, 48); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=1); ax.set_title("でたらめな50枚どうしでは、置ける割合で見分けにくい", fontsize=12.5)
    save(fig, "a3604_open_share.png", SRC + "。縦軸は20枚から")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
