"""3368 平均−20で話す区間と平均−32で話す区間が交互に来る録音で、線を−40の1本にすると、小さい声の区間は大きい声の区間の何倍切られるのか？（無音の切り取り）

共通の場（種3357）の架空の録音200本。偶数番目の話の区間を−32に下げ、線−40・最短0.2秒・残す長さ0秒で、2通りの区間の切られる割合を比べる。
1本の最初と最後の話の区間は数えない。場面の乱数は使わない。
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


def soft_places(F, flip=0):
    return (F["no"] // 2 + flip) % 2 == 1


def count(F, line=-40, m=SHORTEST, gap=12, flip=0, keep=0, **kw):
    """録音ごとの、小さい声の切れた点・点、大きい声の切れた点・点、うち話の真ん中（始め5点と終わり15点を除く）の切れた点"""
    soft = soft_places(F, flip); x = level(F, talk=np.where(soft, TALK - gap, TALK), **kw); M = cut(F, x, line, m, keep, keep)["mask"]
    t = (F["kind"] == 1) & (F["no"] > 0) & (F["no"] < 2 * TALKS - 2); mid = (F["from_begin"] >= kw.get("rise", RISE)) & (F["to_stop"] >= kw.get("fall", FALL))
    return [z.sum(1) for z in (M & t & soft, t & soft, M & t & ~soft, t & ~soft, M & t & soft & mid, M & t & ~soft & mid)]


def row(V):
    a, b, c, d, e, g = V
    return {"soft_pct": three(ratio_band(a, b), 100), "loud_pct": three(ratio_band(c, d), 100), "times": three(boot_band(lambda p, q, r, s: (p / q) / (r / s), a, b, c, d)),
            "gap_points": three(gap_band(a, b, c, d), 100), "soft_middle_pct": float(100 * e.sum() / a.sum()), "loud_middle_pct": float(100 * g.sum() / max(c.sum(), 1)),
            "times_without_middle": three(boot_band(lambda p, q, r, s: (p / q) / (r / s), a - e, b, c - g, d))}


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); V = count(F); out["main"] = row(V)
    out["main"].update({"soft_talk_sec": float(V[1].mean() / 100), "loud_talk_sec": float(V[3].mean() / 100)})
    lines = [{"line": ln, **row(count(F, ln))} for ln in (-50, -45, -42, -40, -38, -35, -32)]
    rules = [{"rule": nm, **row(count(F, **k))} for nm, k in (("主", {}), ("前後に0.05秒残す", dict(keep=5)), ("前後に0.1秒残す", dict(keep=10)), ("最短0.5秒", dict(m=50)), ("順を逆にする", dict(flip=1)))]
    gaps = [{"gap": g, **row(count(F, gap=g))} for g in (0, 3, 6, 9, 12, 15)]
    place = [{"place": nm, **row(count(G, **kw))} for nm, G, kw in places()]
    place += [{"place": "波の標準偏差%d" % s, **row(count(F, wave_sd=s))} for s in (2, 3)]
    redo = [{"seed": s, **row(count(make_field(s)))} for s in SEEDS]
    out.update({"by_line": lines, "by_rule": rules, "by_gap": gaps, "by_place": place, "remake": redo, "remake_range": span(redo, list(redo[0])[1:])})
    (RES / "a3368_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for nm, v in (("by_line.csv", lines), ("by_rule.csv", rules), ("by_gap.csv", gaps), ("by_place.csv", place), ("remake.csv", redo)):
        wcsv(RES, nm, v)
    names = ("soft_cut", "soft", "loud_cut", "loud", "soft_cut_middle", "loud_cut_middle")
    wcsv(DATA, "records.csv", [{"rec": i + 1, **{k: int(v[i]) for k, v in zip(names, V)}} for i in range(RECS)])

    # ---- 図1：線の高さごとの切られる割合と倍率 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6)); n = len(lines); xs = np.arange(n); lab = ["−%d" % -r["line"] for r in lines]
    for dx, k, st in ((-.2, "soft_pct", dict(color=ORANGE)), (.2, "loud_pct", dict(facecolor="white", edgecolor=ORANGE))):
        v = np.array([r[k] for r in lines]); axes[0].bar(xs + dx, v[:, 0], .38, **st)
        axes[0].errorbar(xs + dx, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, capsize=2, lw=1)
        for p, z in zip(xs, v):
            axes[0].text(p + dx, z[2] + .5, "%.1f" % z[0], ha="center", fontsize=8.5)
    axes[0].set_ylabel("話を切る割合（%）"); axes[0].set_ylim(0, 41); axes[0].set_title("切られる割合", fontsize=12)
    axes[0].legend(handles=[Patch(color=ORANGE, label="小さい声の区間（−32）"), Patch(facecolor="white", edgecolor=ORANGE, label="大きい声の区間（−20）"),
                            Line2D([], [], color=INK, lw=1, marker="_", label="95%の幅")], loc="upper left", frameon=False, fontsize=9.5)
    v = np.array([r["times"] for r in lines]); axes[1].bar(xs, v[:, 0], .6, facecolor="white", edgecolor=INK); axes[1].axhline(1, color=INK, ls=":", lw=1)
    axes[1].errorbar(xs, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1)
    for p, z in zip(xs, v):
        axes[1].text(p, z[2] + .1, "%.2f" % z[0], ha="center", fontsize=9.5)
    axes[1].set_ylabel("小さい声÷大きい声（倍）"); axes[1].set_ylim(0, 7); axes[1].set_title("何倍か（点線は1倍）", fontsize=12)
    for ax in axes:
        ax.set_xticks(xs); ax.set_xticklabels(lab); ax.set_xlabel("線の高さ（デシベル）")
    fig.tight_layout(); save(fig, "a3368_by_line.png", SRC % "")

    # ---- 図2：切られた小さい声の中身（左が話の始めと終わり、右が話の真ん中。どちらも塗り） ----
    s = np.array([r["soft_pct"][0] for r in lines]); m = s * np.array([r["soft_middle_pct"] for r in lines]) / 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, v, nm in ((axes[0], s - m, "始め0.05秒と終わり0.15秒の分"), (axes[1], m, "話の真ん中の分")):
        ax.bar(xs, v, .6, color=ORANGE); ax.set_title(nm, fontsize=12)
        for p, z, r in zip(xs, v, lines):
            ax.text(p, z + .5, "%.1f" % z + ("" if ax is axes[0] else "\n（%.1f%%）" % r["soft_middle_pct"]), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(xs); ax.set_xticklabels(lab); ax.set_xlabel("線の高さ（デシベル）"); ax.set_ylim(0, 36)
        ax.legend(handles=[Patch(color=ORANGE, label="小さい声の区間の、切られた分")], loc="upper left", frameon=False, fontsize=9.5)
    axes[0].set_ylabel("小さい声の区間の点に対する割合（%）"); fig.suptitle("線が高いほど、小さい声の真ん中が切られる", fontsize=13); fig.tight_layout()
    save(fig, "a3368_soft_inside.png", SRC % "" + "。右のかっこの中は、切られた小さい声のうち話の真ん中の分")

    # ---- 図3：見本 ----
    soft = soft_places(F); x = level(F, talk=np.where(soft, TALK - 12, TALK)); M = {ln: cut(F, x, ln)["mask"] for ln in (-40, -35)}
    i = np.arange(RECS)[:, None]; mid = (F["kind"] == 1) & (F["from_begin"] >= RISE) & (F["to_stop"] >= FALL)
    c = np.cumsum(np.pad(M[-35] & mid, ((0, 0), (1, 0))), 1); k = c[i, F["stop"][:, 2:-2:4]] - c[i, F["begin"][:, 2:-2:4]]; z = F["size"][:, 2:-2:4]; q = np.cumsum(np.pad(M[-40] & mid, ((0, 0), (1, 0))), 1)
    k0 = q[i, F["stop"][:, 2:-2:4]] - q[i, F["begin"][:, 2:-2:4]]
    r, g = np.argwhere((z >= 120) & (z < 200) & (k >= 20) & (k0 == 0) & (F["size"][:, 3:-1:4] < 80) & (F["size"][:, 1:-3:4] < 80))[0]; j = 2 + 4 * g
    fig = plt.figure(figsize=(9.5, 4.8)); gs = fig.add_gridspec(1, 1)
    a = sample(fig, gs[0], F, x, r, F["begin"][r, j - 1] - 60, F["stop"][r, j + 1] + 60, [(-40, ":"), (-35, "--")], [("線−40", M[-40]), ("線−35", M[-35])], "")
    for no, nm in ((j - 1, None), (j, "小さい声の区間")):
        if nm:
            a.text((F["begin"][r, no] + F["stop"][r, no]) / 200, -5, nm, ha="center", va="center", fontsize=9)
    a.text((F["begin"][r, j - 1] - 30) / 100, -5, "大きい声", ha="center", va="center", fontsize=9); a.text((F["stop"][r, j + 1] + 30) / 100, -5, "大きい声", ha="center", va="center", fontsize=9)
    sample_legend(fig, .98); save(fig, "a3368_sample.png", SRC % "" + "。%d本目の%d番目の話の区間のまわり" % (r + 1, j // 2 + 1))
    print(json.dumps(out["main"], ensure_ascii=False), out["remake_range"], got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
