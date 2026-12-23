"""3366 無音の点の2%に一瞬の物音がまざると、最短0.5秒の決まりで切れる無音は何%減り、最短0.2秒なら何%の減りで済むのか？（無音の切り取り）

共通の場（種3357）の架空の録音200本。無音の点の2%を−30の一瞬の物音に置きかえ、線−45・残す長さ0秒で切れる無音を、まざらない録音と比べる。
物音の乱数は [3366, 0]（作り直しは [3366, 1]〜[3366, 5]）。
"""
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SEEDS = [335701, 335702, 335703, 335704, 335705]      # 場の作り直しの種
SRC = "出典：作成者が置いた架空の録音（乱数の種 3357%s）"


def three(b, k=1.0):
    """値・幅の下・幅の上"""
    return [float(k * v) for v in b]


def places():
    """置き方を1つずつ変えた場。名前、場、音量の置き方"""
    F = make_field()
    yield "主な場", F, {}
    for nm, kw in (("雑音が隣の点とつながる（0.9）", dict(noise_tie=0.9)), ("無音が短い（真ん中の値0.3秒）", dict(rest_mid=0.3)),
                   ("無音が長い（真ん中の値1秒）", dict(rest_mid=1.0)), ("無音の長さがほぼ同じ（0.62秒）", dict(rest_mid=0.62, rest_sig=0.1)),
                   ("話が短い（真ん中の値1秒）", dict(talk_mid=1.0)), ("波のつながり0.8", dict(wave_tie=0.8)), ("波のつながり0.98", dict(wave_tie=0.98))):
        yield nm, make_field(**kw), {}
    for nm, kw in (("終わり0.05秒・始め0.15秒", dict(fall=5, rise=15)), ("終わり0.3秒", dict(fall=30)), ("終わり0.05秒", dict(fall=5)),
                   ("波の標準偏差8", dict(wave_sd=8)), ("雑音のばらつき1", dict(noise_sd=1)), ("雑音のばらつき5", dict(noise_sd=5)),
                   ("雑音の平均−50", dict(noise=-50)), ("雑音の平均−60", dict(noise=-60))):
        yield nm, F, kw


def wcsv(folder, name, rows):
    """[値, 下, 上] の列は 名前・_low・_high の3列にする"""
    flat = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list):
                o[k], o[k + "_low"], o[k + "_high"] = v
            else:
                o[k] = v
        flat.append(o)
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for o in flat:
            f.write(",".join("%.6f" % v if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def span(rows, keys):
    """作り直しの範囲（いちばん小さい値と大きい値）"""
    pick = lambda v: v[0] if isinstance(v, list) else v
    return {k: [min(pick(r[k]) for r in rows), max(pick(r[k]) for r in rows)] for k in keys}


def sample(fig, spec, F, x, r, t0, t1, lines, rows, title="", ylabel=True, names=True):
    """音量の見本。上は音量の折れ線、下の帯は切る所（無音は青、話は橙）"""
    g = spec.subgridspec(2, 1, height_ratios=[4, 0.5 + 0.42 * len(rows)], hspace=0.08)
    a, b = fig.add_subplot(g[0]), fig.add_subplot(g[1]); t = np.arange(t0, t1); kind = F["kind"][r, t0:t1]
    for q in (a, b):
        d = np.diff(np.concatenate([[0], kind == 1, [0]]).astype(int))
        for p, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            q.axvspan((t0 + p) / 100, (t0 + e) / 100, color=LIGHT, alpha=.45, lw=0)
        q.set_xlim(t0 / 100, t1 / 100)
    a.plot((t + .5) / 100, x[r, t0:t1], color=INK, lw=.9)
    for v, st in lines:
        a.axhline(v, color=INK, ls=st, lw=1); a.text(t1 / 100, v, " −%d" % -v, va="center", fontsize=8.5)
    a.set_ylim(-68, -2); a.tick_params(labelbottom=False); a.set_title(title, fontsize=11)
    if ylabel:
        a.set_ylabel("音量（デシベル）", fontsize=10)
    for j, (nm, m) in enumerate(rows):
        for k, c in ((2, BLUE), (1, ORANGE)):
            on = np.concatenate([[False], m[r, t0:t1] & (kind == k), [False]]).astype(int); d = np.diff(on)
            b.broken_barh([((t0 + p) / 100, (q - p) / 100) for p, q in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))],
                          (len(rows) - 1 - j + .15, .7), color=c, lw=0)
    b.set_ylim(0, len(rows)); b.set_yticks([len(rows) - 1 - j + .5 for j in range(len(rows))])
    b.set_yticklabels([nm for nm, _ in rows] if names else [""] * len(rows), fontsize=8.5); b.set_xlabel("録音の始めからの時間（秒）", fontsize=9.5)
    return a


def sample_legend(fig, y, extra=()):
    h = [Patch(color=LIGHT, alpha=.45), Patch(color=BLUE), Patch(color=ORANGE)] + [e[0] for e in extra]
    fig.legend(h, ["話の区間（背景）", "切る所：無音の点", "切る所：話の点"] + [e[1] for e in extra], loc="upper center",
               bbox_to_anchor=(.5, y), ncol=len(h), fontsize=9, frameon=False)


def hits(F, i=0, share=.02, long=1):
    """物音がまざる印。long 点続く物音なら、始まりの割合を下げて、まざる点の割合をそろえる"""
    u = np.random.default_rng([3366, i]).random((RECS, COLS))[:, :F["kind"].shape[1]]; k = u < 1 - (1 - share) ** (1 / long); h = k.copy()
    for j in range(1, long):
        h[:, j:] |= k[:, :-j]
    return h


def drop(F, x, y, m):
    """物音なし x とあり y で、切れる無音の割合と、その減り（%）"""
    a, b = tally(F, cut(F, x, shortest=m)), tally(F, cut(F, y, shortest=m))
    return {"before_pct": three(ratio_band(a["rest_cut"], a["rest"]), 100), "after_pct": three(ratio_band(b["rest_cut"], b["rest"]), 100),
            "fewer_pct": three(boot_band(lambda p, q: 100 * (1 - q / p), a["rest_cut"], b["rest_cut"])),
            "times_before": int(a["times"].sum()), "times_after": int(b["times"].sum())}, a, b


def pair(F, x, y):
    return {"fewer_50_pct": drop(F, x, y, 50)[0]["fewer_pct"], "fewer_20_pct": drop(F, x, y, 20)[0]["fewer_pct"]}


def mixed(F, h):
    r = F["kind"] == 2; return float(100 * (h & r).sum() / r.sum())


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); x = level(F); h = hits(F); y = level(F, hit=h)
    d5, a5, b5 = drop(F, x, y, 50); d2, a2, b2 = drop(F, x, y, 20)
    gap = lambda a, b, c, d: 100 * (d / c - b / a)
    out["main"] = {"mixed_pct": mixed(F, h), "shortest_50": d5, "shortest_20": d2,
                   "fewer_gap_points": three(boot_band(gap, a5["rest_cut"], b5["rest_cut"], a2["rest_cut"], b2["rest_cut"])),
                   "formula_clear_pct": {str(n): 100 * .98 ** n for n in (20, 50)}}
    # 物音がまざった無音でも、間に長さが残っていれば切れる
    i = np.arange(RECS)[:, None]; size = F["size"][:, 1::2]; why = []
    count = lambda M: (lambda c: c[i, F["stop"][:, 1::2]] - c[i, F["begin"][:, 1::2]])(np.cumsum(np.pad(M & (F["kind"] == 2), ((0, 0), (1, 0))), 1))
    hit_n = count(h)
    for m in (50, 20):
        n = count(cut(F, y, shortest=m)["mask"]); k = (size >= m) & (hit_n > 0); w = size >= m
        why.append({"shortest_sec": m / 100, "rests_long_enough": int(w.sum()), "with_sound": int(k.sum()), "with_sound_still_cut": int((n[k] > 0).sum()),
                    "still_cut_pct": float(100 * (n[k] > 0).mean()), "cut_time_from_mixed_pct": float(100 * n[k].sum() / n.sum())})
    out["mixed_but_cut"] = why
    share = []
    for s in (.005, .01, .02, .04):
        q = hits(F, 0, s); share.append({"share_pct": 100 * s, "mixed_pct": mixed(F, q), **pair(F, x, level(F, hit=q)),
                                         "formula_50_pct": 100 * (1 - (1 - s) ** 50), "formula_20_pct": 100 * (1 - (1 - s) ** 20)})
    longs = []
    for L in (1, 2, 5, 10):
        q = hits(F, 0, .02, L); longs.append({"points_in_a_row": L, "mixed_pct": mixed(F, q), **pair(F, x, level(F, hit=q))})
    short = [{"shortest_sec": m / 100, **drop(F, x, y, m)[0]} for m in (10, 20, 30, 50, 70, 100)]
    lines = []
    for ln in (-50, -45, -40, -35):
        r = {"line": ln}
        for m in (50, 20):
            a, b = tally(F, cut(F, x, ln, m)), tally(F, cut(F, y, ln, m)); r["fewer_%d_pct" % m] = three(boot_band(lambda p, q: 100 * (1 - q / p), a["rest_cut"], b["rest_cut"]))
        lines.append(r)
    place = [{"place": nm, **pair(G, level(G, **kw), level(G, hit=hits(G), **kw))} for nm, G, kw in places()]
    redo = []
    for j, s in enumerate(SEEDS):
        G = make_field(s); q = hits(G, j + 1); redo.append({"seed": s, "mixed_pct": mixed(G, q), **pair(G, level(G), level(G, hit=q))})
    out.update({"by_share": share, "by_run_of_sound": longs, "by_shortest": short, "by_line": lines, "by_place": place, "remake": redo,
                "remake_range": span(redo, list(redo[0])[1:])})
    (RES / "a3366_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for nm, v in (("by_share.csv", share), ("by_run_of_sound.csv", longs), ("by_shortest.csv", short), ("by_line.csv", lines), ("by_place.csv", place), ("remake.csv", redo)):
        wcsv(RES, nm, v)
    wcsv(DATA, "records.csv", [{"rec": r + 1, "rest": int(a5["rest"][r]), "cut_50_no_sound": int(a5["rest_cut"][r]), "cut_50_sound": int(b5["rest_cut"][r]),
                                "cut_20_no_sound": int(a2["rest_cut"][r]), "cut_20_sound": int(b2["rest_cut"][r])} for r in range(RECS)])

    # ---- 図1：切れる無音 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); err = dict(fmt="none", ecolor=INK, capsize=4, lw=1)
    for i, d in enumerate((d5, d2)):
        for dx, k, st in ((-.19, "before_pct", dict(color=BLUE)), (.19, "after_pct", dict(facecolor="white", edgecolor=BLUE, hatch="///"))):
            v = d[k]; ax.bar(i + dx, v[0], .36, **st); ax.errorbar(i + dx, v[0], [[v[0] - v[1]], [v[2] - v[0]]], **err)
            ax.text(i + dx, v[2] + 1.5, "%.2f%%" % v[0], ha="center", fontsize=10.5)
        ax.text(i, 112, "%.2f%%減" % d["fewer_pct"][0], ha="center", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["最短0.5秒", "最短0.2秒"]); ax.set_ylim(0, 120); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("切れた無音の割合（%）")
    ax.legend(handles=[Patch(color=BLUE, label="物音なし"), Patch(facecolor="white", edgecolor=BLUE, hatch="///", label="無音の点の2%に物音"),
                       Line2D([], [], color=INK, lw=1, marker="_", label="95%の幅")], loc="upper center", bbox_to_anchor=(.5, -.1), ncol=3, fontsize=9, frameon=False)
    ax.set_title("一瞬の物音で切れなくなる無音は、最短0.5秒の方が多い（線−45）"); save(fig, "a3366_cut_with_sounds.png", SRC % "・物音は3366", y=-.06)

    # ---- 図2：物音の割合と、続く長さ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for m, st, mk in ((50, "-", "o"), (20, "--", "s")):
        axes[0].plot([r["share_pct"] for r in share], [r["formula_%d_pct" % m] for r in share], st, color=GRAY, lw=1.8)
        for ax, rows, key in ((axes[0], share, "share_pct"), (axes[1], longs, "points_in_a_row")):
            xs = [r[key] for r in rows] if ax is axes[0] else range(4); v = np.array([r["fewer_%d_pct" % m] for r in rows])
            ax.errorbar(xs, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], ls=st, marker=mk, color=BLUE, ecolor=INK, capsize=3, elinewidth=1)
            for p, z in zip(xs, v[:, 0]):
                ax.annotate("%.1f" % z, (p, z), (0, -15 if m == 20 else 7), textcoords="offset points", ha="center", fontsize=8.5)
    axes[0].set_xticks([.5, 1, 2, 4]); axes[0].set_xlabel("物音のまざる点の割合（%。1点ずつ）"); axes[0].set_ylabel("切れる無音の減り（%）"); axes[0].set_ylim(-6, 100)
    axes[1].set_xticks(range(4)); axes[1].set_xticklabels(["1点", "2点", "5点", "10点"]); axes[1].set_xlabel("1回の物音が続く長さ（まざる点は約2%にそろえる）"); axes[1].set_xlim(-.3, 3.3)
    axes[0].set_title("まざる割合が増えるほど、減りは大きい", fontsize=12); axes[1].set_title("同じ約2%でも、続く物音なら減りは小さい", fontsize=12)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="最短0.5秒（数えた値）"), Line2D([], [], color=BLUE, ls="--", marker="s", label="最短0.2秒（数えた値）"),
                        Line2D([], [], color=GRAY, label="式：0.5秒に1点でもまざる割合"), Line2D([], [], color=GRAY, ls="--", label="式：0.2秒に1点でもまざる割合")],
               loc="upper center", bbox_to_anchor=(.5, 0), ncol=4, fontsize=9, frameon=False); fig.tight_layout(); save(fig, "a3366_by_share_and_length.png", SRC % "・物音は3366", y=-.09)

    # ---- 図3：見本 ----
    n5, n2 = count(cut(F, y, shortest=50)["mask"]), count(cut(F, y)["mask"])
    r, g = np.argwhere((size >= 80) & (size < 110) & (hit_n == 2) & (n5 == 0) & (n2 > 40))[0]; a, b = F["begin"][r, 2 * g + 1], F["stop"][r, 2 * g + 1]
    fig = plt.figure(figsize=(9, 4.8)); gs = fig.add_gridspec(1, 1)
    sample(fig, gs[0], F, y, r, a - 40, b + 40, [(-45, ":")], [("物音なし・最短0.5秒", cut(F, x, shortest=50)["mask"]), ("物音あり・最短0.5秒", cut(F, y, shortest=50)["mask"]),
           ("物音あり・最短0.2秒", cut(F, y)["mask"])], "一瞬の物音が2点まざった%.2f秒の無音" % ((b - a) / 100))
    sample_legend(fig, 1.02); save(fig, "a3366_sample.png", SRC % "・物音は3366" + "。%d本目の%d番目の無音" % (r + 1, g + 1))
    print(json.dumps(out["main"], ensure_ascii=False), why, out["remake_range"], got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
