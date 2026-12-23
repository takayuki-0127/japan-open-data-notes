"""3360 話の終わりが0.15秒かけて小さくなるとき、線−45・最短0.2秒では、終わりを切られる話は何%で、1か所あたり平均何ミリ秒欠けるのか？（無音の切り取り）

共通の場（場の種3357）を使う。波も雑音もないときの式の値と、数えた値を並べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

BOX = dict(fc="white", ec="none", pad=1)
SRC = "出典：作成者が置いた架空の録音（乱数の種 3357）"
REMAKES = (335701, 335702, 335703, 335704, 335705)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def pc(b): return [100 * float(v) for v in b]


def span(rows, key): v = [r[key] for r in rows]; return [min(v), max(v)]


def num(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, x, bands, **k):
    """値の棒と、幅の細い線"""
    v = np.array(bands); b = ax.bar(x, v[:, 0], **k); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2); return b


def label(ax, x, y, t, **k): ax.text(x, y, t, ha="center", va="bottom", fontsize=k.pop("fontsize", 9), **k)


def places(F):
    """確かめの置き方。名前・場・音量の置き方"""
    yield "主な場", F, {}
    for nm, kw in (("雑音が隣とつながる（0.9）", dict(noise_tie=.9)), ("無音が短い（真ん中の値0.3秒）", dict(rest_mid=.3)), ("無音が長い（真ん中の値1秒）", dict(rest_mid=1.)),
                   ("無音の長さがほぼ同じ（0.62秒）", dict(rest_mid=.62, rest_sig=.1)), ("話が短い（真ん中の値1秒）", dict(talk_mid=1.)),
                   ("話の波のつながり0.8", dict(wave_tie=.8)), ("話の波のつながり0.98", dict(wave_tie=.98))):
        yield nm, make_field(**kw), {}
    for nm, kw in (("終わり0.05秒・始め0.15秒", dict(fall=5, rise=15)), ("終わり0.3秒", dict(fall=30)), ("終わり0.05秒", dict(fall=5)), ("話の波の散らばり8", dict(wave_sd=8)),
                   ("雑音のばらつき1", dict(noise_sd=1)), ("雑音のばらつき5", dict(noise_sd=5)), ("雑音の平均−50", dict(noise=-50)), ("雑音の平均−60", dict(noise=-60))):
        yield nm, F, kw


def formula_ms(line=LINE, fall=FALL, talk=TALK):
    """波も雑音もないとき、話の終わりで線より下に入る長さ（ミリ秒）"""
    return int(10 * (talk - DEPTH * np.arange(1, fall + 1) / fall < line).sum())


def ending(F, C):
    e = edges(F, C)[0]; h = e > 0
    return {"share_pct": pc(ratio_band(h.sum(1), np.full(RECS, TALKS - 1))), "ms": [10 * float(v) for v in ratio_band(e.sum(1), h.sum(1))]}


def main():
    out = checked(); F = make_field(); x = level(F); C = cut(F, x); e, s = edges(F, C); h = e > 0; r = F["size"][:, 1::2]; i = np.arange(RECS)[:, None]
    out["formula_ms"] = formula_ms(); out["main"] = ending(F, C)
    out["spread_ms"] = {"10_50_90": [10 * int(q_inv(e[h], q)) for q in (.1, .5, .9)], "max": 10 * int(e.max()), "over_100ms_pct": float(100 * (e[h] > 10).mean()), "exactly_formula_pct": float(100 * (e[h] == formula_ms() / 10).mean()), "within_10ms_of_formula_pct": float(100 * (abs(e[h] - formula_ms() / 10) <= 1).mean()),
                        "longer_than_formula_pct": float(100 * (e[h] > formula_ms() / 10).mean()), "shorter_than_formula_pct": float(100 * (e[h] < formula_ms() / 10).mean())}
    out["histogram"] = {str(10 * k): int((e == k).sum()) for k in range(0, int(e.max()) + 1)}
    last = x[i, F["stop"][:, 0:-1:2] - 1]; no = ~h
    out["not_cut"] = {"count": int(no.sum()), "rest_under_02": int((no & (r < 20)).sum()), "rest_under_02_pct": float(100 * (no & (r < 20)).sum() / no.sum()), "other_last_point_over_line": int((no & (r >= 20) & (last >= LINE)).sum()), "other_run_broken": int((no & (r >= 20) & (last < LINE)).sum())}
    # 小さくなり始める直前（終わりから16点目）の話の音量で4つに分ける
    before = x[i, F["stop"][:, 0:-1:2] - 1 - FALL]; q = np.digitize(before, np.quantile(before, (.25, .5, .75)))
    out["by_level_before"] = [{"level_mean": float(before[q == k].mean()), "formula_ms_at_mean": formula_ms(talk=before[q == k].mean()), "share_pct": pc(ratio_band((h & (q == k)).sum(1), (q == k).sum(1))), "ms": [10 * float(v) for v in ratio_band((e * (q == k)).sum(1), (h & (q == k)).sum(1))]} for k in range(4)]
    b = s > 0; out["beginning"] = {"share_pct": pc(ratio_band(b.sum(1), np.full(RECS, TALKS - 1))), "ms": [10 * float(v) for v in ratio_band(s.sum(1), b.sum(1))]}
    S = {"by_fall": {str(k): {**ending(F, cut(F, level(F, fall=k))), "formula_ms": formula_ms(fall=k)} for k in (5, 10, 15, 20, 30)},
         "by_shortest": {str(m): {**ending(F, cut(F, x, shortest=m)), "formula_ms": formula_ms()} for m in (10, 20, 30, 50, 70, 100)},
         "by_line": {str(l): {**ending(F, cut(F, x, l)), "formula_ms": formula_ms(l)} for l in (-50, -45, -40, -35)},
         "by_noise": {str(n): {**ending(F, cut(F, level(F, noise=n))), "formula_ms": formula_ms()} for n in (-60, -55, -52, -50, -48)}}
    out.update(S); out["by_place"] = {nm: ending(G, cut(G, level(G, **kw))) for nm, G, kw in places(F)}
    D = cut(F, x, shortest=50); d = edges(F, D)[0]; f = np.full(RECS, TALKS - 1)
    out["shortest_02_to_05"] = {"share_points": pc(gap_band((d > 0).sum(1), f, h.sum(1), f)), "ms": [10 * float(v) for v in gap_band(d.sum(1), (d > 0).sum(1), e.sum(1), h.sum(1))]}
    out["remake"] = []
    for sd in REMAKES: G = make_field(sd); v = ending(G, cut(G, level(G))); w = ending(G, cut(G, level(G), shortest=50)); out["remake"].append({"seed": sd, "share": v["share_pct"][0], "ms": v["ms"][0], "share_shortest05": w["share_pct"][0], "ms_shortest05": w["ms"][0]})
    out["remake_range"] = {k: span(out["remake"], k) for k in out["remake"][0] if k != "seed"}
    dump(out, "a3360_main.json")
    nm = {"by_fall": "小さくなる長さ（点）", "by_shortest": "切る最短（点）", "by_line": "線", "by_noise": "雑音の平均"}
    write(RES / "sweeps.csv", [{"changed": nm[g], "value": k, "share_pct": v["share_pct"][0], "share_low": v["share_pct"][1], "share_high": v["share_pct"][2], "ms": v["ms"][0], "ms_low": v["ms"][1], "ms_high": v["ms"][2], "formula_ms": v["formula_ms"]} for g in S for k, v in S[g].items()]
          + [{"changed": "置き方", "value": k, "share_pct": v["share_pct"][0], "share_low": v["share_pct"][1], "share_high": v["share_pct"][2], "ms": v["ms"][0], "ms_low": v["ms"][1], "ms_high": v["ms"][2], "formula_ms": ""} for k, v in out["by_place"].items()])
    write(DATA / "endings.csv", [{"recording": a + 1, "talk_no": j + 1, "next_rest_sec": float(r[a, j] / 100), "cut_ms": int(10 * e[a, j])} for a in range(20) for j in range(TALKS - 1)])

    # 図1：欠けの散らばり
    z = {int(k): v for k, v in out["histogram"].items() if int(k) > 0}; fig, ax = plt.subplots(figsize=(8.4, 4.5)); ax.bar(list(z), [100 * v / h.sum() for v in z.values()], width=8, color=ORANGE, label="数えた値")
    ax.axvline(out["formula_ms"], color=GRAY, lw=2, ls="--", label=f"波も雑音もないときの式の値（{out['formula_ms']}ミリ秒）")
    for k, v in z.items(): label(ax, k, 100 * v / h.sum() + .4, num(100 * v / h.sum()), fontsize=8.5, bbox=BOX)
    ax.set(xlabel="話の終わり1か所の欠け（ミリ秒）", ylabel="欠けた所のうちの割合（%）", xticks=list(z), ylim=(0, 36)); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("平均は式に近いが、1か所ずつの欠けは散らばる（主な場）"); save(fig, "a3360_spread.png", SRC + "。線−45・切る最短0.2秒")

    # 図2：割合と欠けの長さは別に動く
    G = [("by_fall", ["5", "15", "30"], ["0.05秒", "0.15秒\n（主）", "0.3秒"], "終わりの長さを変える"), ("by_shortest", ["20", "50", "100"], ["0.2秒\n（主）", "0.5秒", "1秒"], "切る最短を変える"), ("by_line", ["-50", "-45", "-35"], ["−50", "−45\n（主）", "−35"], "線を変える")]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.6), sharey="row"); j = np.arange(3)
    for c, (g, ks, tk, t) in enumerate(G):
        for a, key, top in ((ax[0, c], "share_pct", 122), (ax[1, c], "ms", 150)):
            b_ = [S[g][k][key] for k in ks]; bars(a, j, b_, width=.6, color=ORANGE, label="数えた値"); a.set_xticks(j, tk); a.set_ylim(0, top)
            f_ = [S[g][k]["formula_ms"] for k in ks]
            if key == "ms": a.hlines(f_, j - .36, j + .36, color=GRAY, lw=2.8, label="式の値")
            for m in j: label(a, m, max(b_[m][2], f_[m] if key == "ms" else 0) + top * .02, num(b_[m][0]))
        ax[0, c].set_title(t)
    ax[0, 0].set_ylabel("終わりを切られる話（%）"); ax[1, 0].set_ylabel("1か所の欠け（ミリ秒）"); ax[1, 0].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("主に割合が動く置き方と、主に欠けの長さが動く置き方がある", y=1.0); fig.tight_layout(); save(fig, "a3360_share_and_length.png", SRC + "。断りのない所は線−45・切る最短0.2秒・終わり0.15秒。数字は数えた値")

    # 図3：小さくなり始める前の音量で分ける
    z = out["by_level_before"]; fig, ax = plt.subplots(figsize=(7.6, 4.4)); b_ = [v["ms"] for v in z]; j = np.arange(4); bars(ax, j, b_, width=.6, color=ORANGE, label="数えた値")
    ax.axhline(out["formula_ms"], color=GRAY, lw=1.8, ls="--", label=f"式の値（{out['formula_ms']}ミリ秒）")
    for m in j: label(ax, m, b_[m][2] + 1.2, num(b_[m][0]), bbox=BOX)
    ax.set_xticks(j, [f"{a}\n（平均{num(v['level_mean']).replace('-', '−')}）" for a, v in zip(("いちばん小さい\n4分の1", "2番目", "3番目", "いちばん大きい\n4分の1"), z)]); ax.set(ylabel="1か所の欠け（ミリ秒）", ylim=(0, 100)); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("小さくなり始める前の音量が小さい話ほど、終わりが長く欠ける"); save(fig, "a3360_by_level_before.png", SRC + "。線−45・切る最短0.2秒。かっこの中は小さくなり始める直前の音量（デシベル）", y=-.12)


if __name__ == "__main__":
    main()
