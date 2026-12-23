"""3367 切り始める線を−50、切り終える線を−40と2本に分けると、線−45を1本だけ置くより、切れる無音と話を切る割合はどちらへ何ポイント動くのか？（無音の切り取り）

共通の場（種3357）の架空の録音200本。低い線を下回ったら始まり、高い線を上回るまで続く決まりと、線−45だけの決まりを同じ録音で比べる。
最短0.2秒・残す長さ0秒。場面の乱数は使わない。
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


def move(F, x, low=-50, high=-40, m=SHORTEST):
    """1本の線−45から2本の線に変えたときの、切れた無音と話を切る割合、その差（ポイント）"""
    a, b = tally(F, cut(F, x, LINE, m)), tally(F, cut(F, x, low, m, line_out=high)); o = {}
    for k in ("rest", "talk"):
        o[k + "_one_pct"] = three(ratio_band(a[k + "_cut"], a[k]), 100); o[k + "_two_pct"] = three(ratio_band(b[k + "_cut"], b[k]), 100)
        o[k + "_move"] = three(gap_band(b[k + "_cut"], b[k], a[k + "_cut"], a[k]), 100)
    o["times_one"], o["times_two"] = int(a["times"].sum()), int(b["times"].sum())
    return o


def lost(F, C):
    """無音の前後で切られた話の割合（%）と、1か所あたりの欠け（ミリ秒）。終わりと始め"""
    o = {}
    for nm, e in zip(("end", "start"), edges(F, C)):
        h = e > 0; o[nm + "_share_pct"] = three(ratio_band(h.sum(1), np.full(RECS, TALKS - 1)), 100); o[nm + "_ms"] = three(ratio_band(e.sum(1), h.sum(1)), 10)
    return o


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); x = level(F); A = cut(F, x); B = cut(F, x, -50, line_out=-40)
    out["main"] = move(F, x)
    edge = [{"rule": nm, **lost(F, C)} for nm, C in (("−45だけ", A), ("−50と−40", B), ("−50だけ", cut(F, x, -50)), ("−40だけ", cut(F, x, -40)))]
    pairs = [{"low": a, "high": b, **move(F, x, a, b)} for a, b in ((-50, -40), (-45, -38), (-45, -40), (-48, -42), (-50, -45), (-50, -35), (-52, -40), (-55, -40))]
    single = []
    for ln in (-50, -45, -40):
        t = tally(F, cut(F, x, ln)); single.append({"line": ln, "rest_pct": three(ratio_band(t["rest_cut"], t["rest"]), 100), "talk_pct": three(ratio_band(t["talk_cut"], t["talk"]), 100)})
    short = [{"shortest_sec": m / 100, **move(F, x, m=m)} for m in (10, 20, 30, 50, 100)]
    place = [{"place": nm, **move(G, level(G, **kw))} for nm, G, kw in places()]
    redo = []
    for s in SEEDS:
        G = make_field(s); y = level(G); r, q = move(G, y), move(G, y, -45, -38)
        redo.append({"seed": s, "rest_move": r["rest_move"], "talk_move": r["talk_move"], "talk_two_pct": r["talk_two_pct"],
                     "rest_move_45_38": q["rest_move"], "talk_move_45_38": q["talk_move"]})
    out.update({"edges": edge, "by_pair": pairs, "single": single, "by_shortest": short, "by_place": place, "remake": redo,
                "remake_range": span(redo, list(redo[0])[1:])})
    (RES / "a3367_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for nm, v in (("edges.csv", edge), ("by_pair.csv", pairs), ("by_shortest.csv", short), ("by_place.csv", place), ("remake.csv", redo)):
        wcsv(RES, nm, v)
    ta, tb = tally(F, A), tally(F, B)
    wcsv(DATA, "records.csv", [{"rec": i + 1, "rest": int(ta["rest"][i]), "talk": int(ta["talk"][i]), "rest_cut_one": int(ta["rest_cut"][i]), "rest_cut_two": int(tb["rest_cut"][i]),
                                "talk_cut_one": int(ta["talk_cut"][i]), "talk_cut_two": int(tb["talk_cut"][i])} for i in range(RECS)])

    # ---- 図1：線の組み合わせと形で、向きが入れかわる ----
    P = {(r["low"], r["high"]): r for r in pairs}; Q = {r["place"]: r for r in place}; S = {r["shortest_sec"]: r for r in short}
    rows = [("−50と−40（主）", P[-50, -40]), ("−45と−38", P[-45, -38]), ("−45と−40", P[-45, -40]), ("−50と−45", P[-50, -45]), ("−55と−40", P[-55, -40]),
            ("−50と−40・終わり0.05秒と始め0.15秒", Q["終わり0.05秒・始め0.15秒"]), ("−50と−40・雑音がつながる（0.9）", Q["雑音が隣の点とつながる（0.9）"]), ("−50と−40・最短0.5秒", S[.5])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True); ys = np.arange(len(rows))[::-1]
    for ax, k, c, tt, lim in ((axes[0], "rest_move", BLUE, "切れた無音の割合の動き", (-2.35, 1.2)), (axes[1], "talk_move", ORANGE, "話を切る割合の動き", (-2.35, 1.2))):
        v = np.array([r[k] for _, r in rows]); ax.barh(ys, v[:, 0], .6, facecolor="white", edgecolor=c, hatch="///")
        ax.errorbar(v[:, 0], ys, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1); ax.axvline(0, color=INK, ls=":", lw=1)
        for y, (m, lo, hi) in zip(ys, v):
            ax.text(hi + .05 if m > 0 else lo - .05, y, ("%+.2f" % m).replace("-", "−"), va="center", ha="left" if m > 0 else "right", fontsize=9.5)
        ax.set_xlim(*lim); ax.set_title(tt, fontsize=12); ax.set_xlabel("線−45だけとの差（ポイント）"); ax.xaxis.set_major_formatter(lambda z, _: ("%g" % z).replace("-", "−"))
    axes[0].set_yticks(ys); axes[0].set_yticklabels([n for n, _ in rows], fontsize=9.5)
    fig.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, hatch="///", label="無音（2本−1本）"), Patch(facecolor="white", edgecolor=ORANGE, hatch="///", label="話（2本−1本）"),
                        Line2D([], [], color=INK, lw=1, marker="|", label="95%の幅")], loc="upper center", bbox_to_anchor=(.5, .02), ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(); save(fig, "a3367_moves.png", SRC % "", y=-.06)

    # ---- 図2：終わりと始めの欠け ----
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, k in enumerate(("end_ms", "start_ms")):
        for dx, e, st in ((-.19, edge[0], dict(color=ORANGE)), (.19, edge[1], dict(facecolor="white", edgecolor=ORANGE, hatch="///"))):
            v = e[k]; ax.bar(i + dx, v[0], .36, **st); ax.errorbar(i + dx, v[0], [[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, capsize=4, lw=1)
            ax.text(i + dx, v[2] + 1, "%.1f" % v[0], ha="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["話の終わり", "話の始め"]); ax.set_ylabel("切られた1か所あたりの欠け（ミリ秒）"); ax.set_ylim(0, 68)
    ax.legend(handles=[Patch(color=ORANGE, label="線−45だけ"), Patch(facecolor="white", edgecolor=ORANGE, hatch="///", label="始まり−50・終わり−40"),
                       Line2D([], [], color=INK, lw=1, marker="_", label="95%の幅")], frameon=False, fontsize=9.5)
    ax.set_title("2本に分けると、終わりの欠けは縮み、始めの欠けは伸びる"); save(fig, "a3367_edges.png", SRC % "")

    # ---- 図3：見本 ----
    (e1, s1), (e2, s2) = edges(F, A), edges(F, B); size = F["size"][:, 1::2]
    r, g = np.argwhere((size >= 30) & (size < 45) & (e1 == 6) & (e2 == 4) & (s1 == 2) & (s2 == 3))[0]; a, b = F["begin"][r, 2 * g + 1], F["stop"][r, 2 * g + 1]
    fig = plt.figure(figsize=(9, 4.8)); gs = fig.add_gridspec(1, 1)
    sample(fig, gs[0], F, x, r, a - 25, b + 15, [(-45, ":"), (-50, "--"), (-40, "--")], [("線−45だけ", A["mask"]), ("始まり−50・終わり−40", B["mask"])], "%.2f秒の無音と、その前後の話" % ((b - a) / 100))
    sample_legend(fig, 1.02, [(Line2D([], [], color=INK, ls=":"), "1本の線"), (Line2D([], [], color=INK, ls="--"), "2本の線")]); save(fig, "a3367_sample.png", SRC % "" + "。%d本目の%d番目の無音" % (r + 1, g + 1))
    print(json.dumps(out["main"], ensure_ascii=False), out["remake_range"], got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
