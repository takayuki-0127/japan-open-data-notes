"""3365 録音の2割が無音なら録音は2割短くなると見込むと、最短0.5秒の決まりと前後に残す0.1秒の分で、短くなる時間を何倍多く見込むのか？（無音の切り取り）

共通の場（種3357）の架空の録音200本。線−45・最短0.5秒・前後に0.1秒ずつ残す決まりで切り、短くなった時間を無音の時間と比べる。
見込みは、その場の無音の割合。場面の乱数は使わない。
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


def parts(F, x, shortest=50, keep=10, line=LINE):
    """録音ごとの、無音の点・切った点・録音の点と、差の内わけ（1点も切れない無音の点、切れた無音に残った点、切れた話の点）"""
    M = cut(F, x, line, shortest, keep, keep)["mask"]; i = np.arange(RECS)[:, None]
    c = np.cumsum(np.pad(M & (F["kind"] == 2), ((0, 0), (1, 0))), 1)
    n = c[i, F["stop"][:, 1::2]] - c[i, F["begin"][:, 1::2]]; size = F["size"][:, 1::2]
    return {"rest": size.sum(1), "cut": M.sum(1), "total": F["total"], "whole": np.where(n == 0, size, 0).sum(1),
            "left": np.where(n > 0, size - n, 0).sum(1), "talk_cut": (M & (F["kind"] == 1)).sum(1)}


def row(q):
    f = lambda a, b: a / b
    return {"rest_share_pct": three(ratio_band(q["rest"], q["total"]), 100), "shorter_pct": three(ratio_band(q["cut"], q["total"]), 100),
            "times": three(boot_band(f, q["rest"], q["cut"]))}


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); x = level(F); q = parts(F, x); m = row(q); n = q["total"]
    m.update({"rest_sec": float(q["rest"].mean() / 100), "shorter_sec": float(q["cut"].mean() / 100), "total_sec": float(n.mean() / 100),
              "times_if_20": float(.2 * n.sum() / q["cut"].sum())})
    for k in ("whole", "left", "talk_cut"):
        m[k + "_pct"] = three(ratio_band(q[k], n), 100); m[k + "_sec"] = float(q[k].mean() / 100)
    size = F["size"][:, 1::2]; m["rests_under_50_pct"] = float(100 * (size < 50).mean())
    out["main"] = m
    steps = []
    for nm, a, b in (("最短0.2秒・残さない", 20, 0), ("最短0.5秒・残さない", 50, 0), ("最短0.5秒・前後0.1秒", 50, 10)):
        p = parts(F, x, a, b); steps.append({"rule": nm, **row(p), **{k + "_pct": float(100 * p[k].sum() / n.sum()) for k in ("whole", "left", "talk_cut")}})
    grid = [{"shortest_sec": a / 100, "keep_sec": b / 100, **row(parts(F, x, a, b))} for a in (20, 50, 100) for b in (0, 5, 10, 20)]
    lines = [{"line": ln, **row(parts(F, x, line=ln))} for ln in (-50, -45, -40, -35)]
    place = [{"place": nm, **row(parts(G, level(G, **kw)))} for nm, G, kw in places()]
    redo = []
    for s in SEEDS:
        G = make_field(s); y = level(G); r = row(parts(G, y)); r0 = row(parts(G, y, 20, 0))
        redo.append({"seed": s, **r, "shorter_20_0_pct": r0["shorter_pct"], "times_20_0": r0["times"]})
    out.update({"steps": steps, "by_rule": grid, "by_line": lines, "by_place": place, "remake": redo,
                "remake_range": span(redo, list(redo[0])[1:])})
    (RES / "a3365_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for nm, v in (("by_step.csv", steps), ("by_rule.csv", grid), ("by_line.csv", lines), ("by_place.csv", place), ("remake.csv", redo)):
        wcsv(RES, nm, v)
    wcsv(DATA, "records.csv", [{"rec": i + 1, **{k: int(v[i]) for k, v in q.items()}} for i in range(RECS)])

    # ---- 図1：決まりを1段ずつ足す ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); v = np.array([s["shorter_pct"] for s in steps])
    ax.bar(range(3), v[:, 0], .55, color=PURPLE); ax.errorbar(range(3), v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, capsize=4, lw=1)
    e = m["rest_share_pct"][0]; ax.axhline(e, color=GRAY, lw=2)
    for i, s in enumerate(steps):
        ax.text(i, v[i, 2] + .35 if i != 1 else v[i, 1] - .5, "%.2f%%" % v[i, 0], ha="center", va="bottom" if i != 1 else "top",
                color=INK if i != 1 else "white", fontsize=11)
        ax.text(i, 1, "見込みは実際の\n%.4f倍" % s["times"][0], ha="center", color="white", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([s["rule"] for s in steps]); ax.set_ylim(0, 27); ax.set_ylabel("録音のうち短くなる割合（%）")
    ax.legend(handles=[Patch(color=PURPLE, label="実際に短くなる割合"), Line2D([], [], color=GRAY, lw=2, label="見込み：無音の割合%.2f%%" % e),
                       Line2D([], [], color=INK, lw=1, marker="_", label="95%の幅")], loc="upper right", fontsize=9, frameon=False)
    ax.set_title("無音の分だけ短くなるとは限らない（線−45）"); save(fig, "a3365_steps.png", SRC % "")

    # ---- 図2：最短と残す長さで、何倍か ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for a, st, mk in ((20, "-", "o"), (50, "--", "s"), (100, "-.", "^")):
        g = [r for r in grid if r["shortest_sec"] == a / 100]; ax.plot([r["keep_sec"] for r in g], [r["times"][0] for r in g], st, marker=mk, color=INK, label="最短%g秒" % (a / 100))
        for r in g:
            ax.annotate("%.2f" % r["times"][0], (r["keep_sec"], r["times"][0]), (0, -16 if a == 20 else 7), textcoords="offset points", ha="center", fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.8))
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.text(.225, 1.03, "見込みどおり", fontsize=9, ha="right")
    ax.set_xticks([0, .05, .1, .2]); ax.set_xlim(-.015, .23); ax.set_ylim(0, 4); ax.set_xlabel("前後に残す長さ（秒。片側）"); ax.set_ylabel("見込み÷実際（倍）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("見込みの多さは、最短と残す長さで動く（線−45）"); save(fig, "a3365_times_by_rule.png", SRC % "")

    # ---- 図3：長い無音と短い無音の見本 ----
    fig = plt.figure(figsize=(10.5, 4.6)); gs = fig.add_gridspec(1, 2, wspace=.13)
    M = [(nm, cut(F, x, LINE, a, b, b)["mask"]) for nm, a, b in (("最短0.2・残さない", 20, 0), ("最短0.5・残さない", 50, 0), ("最短0.5・前後0.1", 50, 10))]
    for j, k in enumerate((1, 5)):
        a, b = F["begin"][0, k], F["stop"][0, k]
        sample(fig, gs[j], F, x, 0, a - 40, b + 40, [(-45, ":")], M, "無音が%.2f秒の所" % ((b - a) / 100), j == 0, j == 0)
    sample_legend(fig, 1.02); save(fig, "a3365_sample.png", SRC % "" + "。1本目の1番目と3番目の無音", y=-.06)
    print(json.dumps(m, ensure_ascii=False), out["remake_range"], got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
