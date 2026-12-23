"""3226 1周の締めで残る力の開きは、順に締めるのと向かい合わせに締めるのとで何ポイント違い、3周ではその差はどこまで縮むか（ねじ締めの順番）

開きと並べて、締めている途中の片寄りも同じ20,000組で数える。場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, weakest, spread, mean_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, BOLTS, BOLTS_MAX, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3226
REMAKE = (322501, 322502, 322503, 322504, 322505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
CALM = np.zeros((1, 3, BOLTS_MAX))                      # ぶれのない1組
NEXT_PAIR = [0, 4, 1, 5, 2, 6, 3, 7]                    # 確かめ：真向かいの次は隣へ（1・5・2・6・3・7・4・8番）


def show(v, nd=2):
    """図の数字（四捨五入。割合の計算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")


def band(v, k=1.0):
    """組ごとの値の［平均, 幅の下, 幅の上］。k は掛ける数（割合を%にするとき100）"""
    return [k * x for x in mean_band(v)]


def swing(v):
    """1組ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def flat3(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3225）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def options():
    """確かめの置き方：名前、締めるときに変える所、ぶれを均しくばらつかせるか"""
    return [("主な置き方", {}, False), ("ぶれ5%", dict(noise=.05), False), ("ぶれ20%", dict(noise=.2), False),
            ("均しくばらつくぶれ", {}, True), ("隣から抜ける割合10%", dict(c=drop_table(drop=.10)), False),
            ("隣から抜ける割合20%", dict(c=drop_table(drop=.20)), False), ("離れるごとに0.7倍", dict(c=drop_table(far=.7)), False),
            ("離れるごとに0.3倍", dict(c=drop_table(far=.3)), False), ("ねじごとに抜ける割合が違う", dict(c=mixed_drop()), False),
            ("強すぎるねじはゆるめて合わせる", dict(loosen=True), False), ("0で止めない", dict(floor=False), False)]


def bars_h(ax, names, vals, color, nd=2, edge=None, unit=""):
    """横の棒と幅の線、数字"""
    y = np.arange(len(names))[::-1]; top = max(abs(v[2]) for v in vals)
    for yy, v in zip(y, vals):
        ax.barh(yy, v[0], color=color, edgecolor=edge, height=.62)
        ax.plot(v[1:], [yy, yy], color=INK, lw=1.2)
        ax.text(max(v[2], 0) + top * .015, yy, show(v[0], nd) + unit, va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)


def laps_gap(z, order=None, n=BOLTS, **k):
    """周ごとの、向かい合わせ−順 の開き。order で向かい合わせの並びを替えられる"""
    F, G = tighten(z, around(n), n=n, **k)[0], tighten(z, across(n) if order is None else order, n=n, **k)[0]
    return [band(spread(b) - spread(a)) for a, b in zip(F, G)]


def signs(d):
    """向かい合わせの開きが大きい組・同じ組・小さい組の割合（%）。同じ＝差が10億分の1ポイントより小さい"""
    return {k: band(m, 100) for k, m in (("across_larger_pct", d > 1e-9), ("same_pct", np.abs(d) <= 1e-9), ("across_smaller_pct", d < -1e-9))}


def main():
    out = {"field_check": check_field()}; z = make_noise(); F, G = tighten(z, around())[0], tighten(z, across())[0]; strong = lambda X: 100 * X.max(1)
    out["main"] = []
    for r, (a, b) in enumerate(zip(F, G)):
        s, t = spread(a), spread(b)
        out["main"].append({"lap": r + 1, "around": band(s), "across": band(t), "gap": band(t - s), "gap_swing": swing(t - s), "around_swing": swing(s), "across_swing": swing(t), **signs(t - s),
                            "weakest_around": band(weakest(a)), "weakest_across": band(weakest(b)), "weakest_gap": band(weakest(b) - weakest(a)),
                            "strongest_around": band(strong(a)), "strongest_across": band(strong(b)), "strongest_gap": band(strong(b) - strong(a))})
    P, Q = tighten(CALM, around())[0], tighten(CALM, across())[0]
    out["calm"] = [{"lap": r + 1, "around": float(spread(P[r])[0]), "across": float(spread(Q[r])[0]), "gap": float(spread(Q[r])[0] - spread(P[r])[0])} for r in range(3)]
    out["bolt_means_lap1"] = {"around": [band(100 * F[0][:, i]) for i in range(BOLTS)], "across": [band(100 * G[0][:, i]) for i in range(BOLTS)],
                              "around_calm": [float(100 * v) for v in P[0][0]], "across_calm": [float(100 * v) for v in Q[0][0]]}
    p, q = tighten(z, around(), (1.0,))[2], tighten(z, across(), (1.0,))[2]
    out["pull_lap1"] = {"around": band(p), "across": band(q), "ratio": list(ratio_band(p, q)), "around_larger_pct": band(p > q, 100)}
    out["next_pair_order"] = laps_gap(z, NEXT_PAIR)
    out["cases"] = [{"case": name, "gap": laps_gap(make_noise(flat=True) if even else z, **k)} for name, k, even in options()]
    out["cases"] += [{"case": f"ねじ{n}本", "gap": laps_gap(z, n=n)} for n in (4, 12, 16)]
    out["remake"] = [{"seed": s, "gap": [v[0] for v in laps_gap(make_noise(s))]} for s in REMAKE]
    out["remake_range"] = [[min(r["gap"][i] for r in out["remake"]), max(r["gap"][i] for r in out["remake"])] for i in range(3)]
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], **flat3("lap1", r["gap"][0]), **flat3("lap2", r["gap"][1]), **flat3("lap3", r["gap"][2])} for r in out["cases"]])
    write_csv(DATA / "spread_by_lap.csv", [{"lap": r["lap"], **flat3("around", r["around"]), **flat3("across", r["across"]), **flat3("gap", r["gap"])} for r in out["main"]])
    write_csv(DATA / "bolt_means_lap1.csv", [{"bolt": i + 1, **flat3("around", out["bolt_means_lap1"]["around"][i]), **flat3("across", out["bolt_means_lap1"]["across"][i])} for i in range(BOLTS)])

    # 図1：周ごとの開きと差
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.6, 1]}); x = np.arange(3); ax = axes[0]
    for dx, k, col, lab in ((-.2, "around", ORANGE, "順に締める"), (.2, "across", BLUE, "向かい合わせに締める")):
        for i, r in enumerate(out["main"]):
            ax.bar(i + dx, r[k][0], width=.38, color=col, label=lab if i == 0 else None); ax.plot([i + dx] * 2, r[k][1:], color=INK, lw=1.2)
            ax.text(i + dx, r[k][2] + 1, show(r[k][0]), ha="center", fontsize=9)
    ax.set_ylim(0, 78); ax.set_ylabel("力の開き（ポイント）"); ax.legend(frameon=False, fontsize=9); ax.set_title("いちばん強いねじ−いちばん弱いねじ", fontsize=11)
    ax = axes[1]
    for i, r in enumerate(out["main"]):
        ax.bar(i, r["gap"][0], width=.5, color="white", edgecolor=INK); ax.plot([i] * 2, r["gap"][1:], color=INK, lw=1.2); ax.text(i, r["gap"][2] + .12, show(r["gap"][0]), ha="center", fontsize=9)
    ax.set_ylim(0, 8.8); ax.set_ylabel("差（ポイント）"); ax.set_title("差（向かい合わせ−順）", fontsize=11)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(["1周", "2周", "3周"])
    fig.suptitle("1周で開いていた差は、3周でほとんどなくなる（ぶれ10%）", y=1.02, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_spread_by_lap.png", SRC + "8本、20,000組。細い線は平均の確かさの幅")

    # 図2：開きと途中の片寄りを並べる
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2)); m = out["main"][0]
    for ax, a, b, yl, tt, top in ((axes[0], m["around"], m["across"], "ポイント", "1周のあとの力の開き", 78), (axes[1], out["pull_lap1"]["around"], out["pull_lap1"]["across"], "1本だけ目標の力で締めたとき＝1", "1周の途中の片寄りのいちばん大きい値", 2.6)):
        for i, (v, col) in enumerate(((a, ORANGE), (b, BLUE))):
            ax.bar(i, v[0], width=.55, color=col, label=("順に締める", "向かい合わせに締める")[i]); ax.plot([i] * 2, v[1:], color=INK, lw=1.2); ax.text(i, v[2] + top * .015, show(v[0]), ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["順", "向かい合わせ"]); ax.set_ylim(0, top); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=11)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(.5, .97))
    fig.suptitle("小さく済む締め方は、何を見るかで入れかわる", y=1.03, fontsize=13); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, f"a{NO}_spread_and_pull.png", SRC + "8本、ぶれ10%、20,000組")

    # 図3：1周のあとの、ねじごとの平均の力（弱い順）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, k, col, tt in ((axes[0], "around", ORANGE, "順に締める"), (axes[1], "across", BLUE, "向かい合わせに締める")):
        v = [r[0] for r in out["bolt_means_lap1"][k]]; o = np.argsort(v)
        for i, j in enumerate(o):
            ax.bar(i, v[j], width=.65, color=col); ax.text(i, v[j] + 1.5, show(v[j], 1), ha="center", fontsize=8.5, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=.6))
        ax.axhline(100, color=INK, lw=.9, ls=":"); ax.set_xticks(range(8)); ax.set_xticklabels([f"{j + 1}番" for j in o]); ax.set_title(tt, fontsize=11); ax.bar(0, 0, color=col, label=tt); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_ylim(0, 125)
    axes[0].set_ylabel("平均の力（目標を100とした%）"); fig.suptitle("向かい合わせでは、弱い側と強い側に2本ずつ並ぶ（1周のあと、弱い順）", y=1.02, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_bolt_means.png", SRC + "20,000組の平均。点線は目標")

    # 図4：置き方を変えたときの差
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), sharey=True); names = [r["case"] for r in out["cases"]]
    for ax, i, lo, hi in ((axes[0], 0, 0, 17), (axes[1], 2, -.4, 2.9)):
        bars_h(ax, names, [r["gap"][i] for r in out["cases"]], "white", 2, INK); ax.axvline(0, color=INK, lw=.9, ls=":"); ax.set_xlim(lo, hi)
        ax.set_title(f"{i + 1}周のあと", fontsize=11); ax.set_xlabel("開きの差（ポイント、向かい合わせ−順）")
    fig.suptitle("差の大きさは置き方で変わり、3周では0に近いものや逆のものもある", y=1.01, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_cases.png", SRC + "20,000組。左右で横軸の目盛りが違う。細い線は平均の確かさの幅")


if __name__ == "__main__":
    main()
