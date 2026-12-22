"""3102 並べる場所が30か所でなく10か所しかないと、並びの相関はどれだけ下がるか（出土品の並べ方）

30か所から10か所をでたらめに抜き、10か所だけで並べ直す。30か所で並べたあとに同じ10か所の順だけを取り出した値を、間に置く。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, rank_corr, turn, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, TYPES, LENGTH, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 3102
FEW = 10                                    # 抜き出す場所の数
SITE_STEPS = (5, 10, 15, 20, 30, 60, 100)   # 場ごと作り直して数える場所の数
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
PEAKSETS = {"wide": peaks(TYPES, -20, 120), "narrow": peaks(TYPES, 10, 90)}      # 型の山を外まで／内側だけに置く確かめ
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1回ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def ratio_band(x, y):
    """平均どうしの比 x÷y と、回を束にした引き直しの幅"""
    return list(boot_band(lambda a, b: a / b, x, y))


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3093）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def by_chance(sites=SITES):
    """場所をでたらめに並べ、向きだけそろえた番［回×場所］。手がかりがないときの値を出すのに使う"""
    return turn(np.argsort(np.random.default_rng([FIELD_SEED, 5]).random((RUNS, sites)), 1) + 1)


def choose(seed):
    """30か所から抜き出す10か所（本当の古い順の番号）［回×10］"""
    return np.sort(np.argsort(np.random.default_rng([seed, 4]).random((RUNS, SITES)), 1)[:, :FEW], 1)


def wrong_pairs(q):
    """2か所の組のうち、本当の順と逆に並ぶ組の割合（%）［回］"""
    s = q.shape[1]
    return 100. * sum((q[:, i:i + 1] > q[:, i + 1:]).sum(1) for i in range(s - 1)) / (s * (s - 1) / 2)


def compare(F, sub, n=30, center=None, length=LENGTH):
    """30か所全部、30か所で並べて10か所だけ取り出した順、10か所だけで並べた順の3つを比べる"""
    X = draw_types(F, type_share(F["t"], center, length), n); q = arrange(F, X); cut = lambda a: np.take_along_axis(a, sub, 1)
    G = {"seed": F["seed"], "t": cut(F["t"]), "key": cut(F["key"])}; few = arrange(G, np.take_along_axis(X, sub[:, :, None], 1))
    pull = np.argsort(np.argsort(cut(q), 1), 1) + 1; a, p, c = rank_corr(q), rank_corr(pull), rank_corr(few); w = [wrong_pairs(z) for z in (q, pull, few)]
    return {"all30": band(a), "all30_swing": swing(a), "pulled10": band(p), "pulled10_swing": swing(p), "only10": band(c), "only10_swing": swing(c), "drop": band(a - c), "drop_by_count": band(a - p), "drop_by_material": band(p - c),
            "count_share_pct": [100 * v for v in ratio_band(a - p, a - c)], "wrong_pairs_pct": {k: band(v) for k, v in zip(("all30", "pulled10", "only10"), w)}, "wrong_pairs_only10_minus_all30": band(w[2] - w[0])}


def main():
    out = {"field_check": check_field()}
    F = make_field(); sub = choose(NO)
    out["main"] = compare(F, sub)
    z = by_chance(); y = by_chance(FEW); out["by_chance"] = {"all30": band(rank_corr(z)), "only10": band(rank_corr(y)), "wrong_pairs_all30": band(wrong_pairs(z)), "wrong_pairs_only10": band(wrong_pairs(y))}
    out["finds"] = {str(n): compare(F, sub, n) for n in (10, 100)}
    out["length"] = {str(int(L)): compare(F, sub, length=L) for L in (18., 60.)}
    out["peaks"] = {k: compare(F, sub, center=c) for k, c in PEAKSETS.items()}
    out["sites"] = []
    for s in SITE_STEPS:
        G = make_field(sites=s); q = arrange(G, draw_types(G, type_share(G["t"]), 30)); out["sites"].append({"sites": s, "corr": band(rank_corr(q)), "wrong_pairs_pct": band(wrong_pairs(q)), "by_chance": band(rank_corr(by_chance(s)))}); del G, q
    out["remake"] = []
    for i, s in enumerate(REMAKE):
        e = compare(make_field(s), choose(NO * 100 + i + 1)); out["remake"].append({"seed": s, **{k: e[k][0] for k in ("all30", "pulled10", "only10", "drop", "drop_by_material", "count_share_pct")}})
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in out["remake"][0] if k != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("main", out["main"])] + [(f"{g}_{k}", v) for g in ("finds", "length", "peaks") for k, v in out[g].items()]
    write_csv(RES / "cases.csv", [{"case": k, **{c: x for m in ("all30", "pulled10", "only10", "drop", "drop_by_material") for c, x in flat(m, v[m]).items()}, **{"wrong_pairs_" + m: v["wrong_pairs_pct"][m][0] for m in v["wrong_pairs_pct"]}} for k, v in cases])
    write_csv(RES / "by_sites.csv", [{"sites": e["sites"], **flat("corr", e["corr"]), **flat("wrong_pairs_pct", e["wrong_pairs_pct"]), **flat("by_chance", e["by_chance"])} for e in out["sites"]])
    write_csv(DATA / "chosen_count.csv", [{"number": i + 1, "times_chosen": int((sub == i).sum())} for i in range(SITES)])

    # ---- 図1：3つの相関 ----
    E = {10: out["finds"]["10"], 30: out["main"], 100: out["finds"]["100"]}; fig, ax = plt.subplots(figsize=(9, 5))
    looks = (("all30", BLUE, None, "30か所全部の相関"), ("pulled10", LIGHT, "//", "30か所で並べ、10か所の順だけ取り出した相関"), ("only10", ORANGE, None, "10か所だけで並べた相関"))
    for i, v in enumerate(E.values()):
        for d, (k, col, ht, nm) in zip((-.27, 0, .27), looks):
            b = v[k]; ax.bar(i + d, b[0], width=.25, color=col, hatch=ht, edgecolor=INK if ht else col, linewidth=.7, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + .012, show(b[0], 3), ha="center", fontsize=9.5)
    c = out["by_chance"]; ax.plot((-.42, 2.42), [c["all30"][0]] * 2, color=GRAY, ls="--", lw=1.8, label=f"でたらめに並べたとき：30か所（{show(c['all30'][0])}）"); ax.plot((-.42, 2.42), [c["only10"][0]] * 2, color=GRAY, ls="-.", lw=1.8, label=f"でたらめに並べたとき：10か所（{show(c['only10'][0])}）")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"1か所{n}個" for n in E]); ax.set_ylim(0, 1.42); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("並びの相関"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("30個なら、下がりの大半は比べる場所が10か所に減ったことだけで出る")
    save(fig, f"a{NO}_three_corr.png", SRC + "細い縦線は95%の幅", y=-.03)

    # ---- 図2：逆に並ぶ組の割合 ----
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, v in enumerate(E.values()):
        for d, (k, col, ht, nm) in zip((-.27, 0, .27), looks):
            b = v["wrong_pairs_pct"][k]; ax.bar(i + d, b[0], width=.25, color=col, hatch=ht, edgecolor=INK if ht else col, linewidth=.7, label=nm.replace("の相関", "").replace("した相関", "した順").replace("並べた相関", "並べた順") if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + .4, show(b[0], 1) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"1か所{n}個" for n in E]); ax.set_ylim(0, 30); ax.set_ylabel("本当の順と逆に並ぶ2か所の組の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("組の割合で見ると、30個では30か所と10か所の違いは1ポイントに届かない")
    save(fig, f"a{NO}_wrong_pairs.png", SRC + "細い縦線は95%の幅", y=-.03)

    # ---- 図3：場所の数を変える ----
    S = out["sites"]; x = range(len(S)); fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    axs[0].plot(x, [e["corr"][0] for e in S], color=BLUE, marker="o", lw=2, label="型の割合で並べた順"); axs[0].plot(x, [e["by_chance"][0] for e in S], color=GRAY, marker="s", ls="--", lw=1.8, label="でたらめに並べたとき"); axs[1].plot(x, [e["wrong_pairs_pct"][0] for e in S], color=BLUE, marker="o", lw=2)
    for i, e in enumerate(S):
        for a, b, nd, up in ((axs[0], e["corr"], 3, .03), (axs[0], e["by_chance"], 2, .03), (axs[1], e["wrong_pairs_pct"], 1, .6)):
            a.plot([i, i], b[1:], color=INK, lw=1.4); a.text(i, b[2] + up, show(b[0], nd), ha="center", fontsize=9.5)
    axs[0].set_ylim(0, 1.2); axs[0].set_yticks(np.arange(0, 1.01, .2)); axs[0].set_ylabel("並びの相関"); axs[0].legend(frameon=False, fontsize=10, loc="center right"); axs[1].set_ylim(0, 20); axs[1].set_yticks(range(0, 21, 5)); axs[1].set_ylabel("逆に並ぶ2か所の組の割合（%）")
    for a in axs:
        a.set_xlim(-.5, 6.5); a.set_xticks(list(x)); a.set_xticklabels([str(e["sites"]) for e in S]); a.set_xlabel("並べる場所の数（1か所30個）")
    fig.suptitle("場所が少ないほど相関は低く出るが、逆に並ぶ組の割合の動きは小さい", fontsize=13, y=.99); fig.subplots_adjust(wspace=.24)
    save(fig, f"a{NO}_by_sites.png", SRC + "場所の数ごとに場を作り直した。細い縦線は95%の幅", y=-.04)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
