"""3103 8つの型のうち2つがいちどすたれてもう一度はやると、並びの相関はどれだけ下がるか（出土品の並べ方）

型2と型3に、60年あとの2度目の山を足す。この2つの型だけ、1度目も2度目も山の長さを20年にする。
もとの場（どの型も40年）と、同じ20年で1度だけはやる場の、両方と比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, rank_corr, turn, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, TYPES, LENGTH, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 3103
TWICE = (1, 2)                              # もう一度はやる型（0から数えて。型2と型3）
GAP = 60.0                                  # 2度目の山までの年
HUMP = 20.0                                 # もう一度はやる型の、山1つの長さ（標準偏差、年）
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


def strength(t, center=None, which=TWICE, gap=GAP, hump=HUMP, second=True, length=LENGTH):
    """年 t での、型ごとのはやりの強さ［…×型］。which の型だけ長さ hump の山にし、second なら gap 年あとに同じ高さの山を足す"""
    c = peaks() if center is None else center; t = np.asarray(t, float); a = np.exp(-0.5 * ((t[..., None] - c) / length) ** 2)
    for j in which:
        a[..., j] = np.exp(-0.5 * ((t - c[j]) / hump) ** 2) + (np.exp(-0.5 * ((t - c[j] - gap) / hump) ** 2) if second else 0)
    return a


def share_of(t, **kw):
    a = strength(t, **kw); return a / a.sum(-1, keepdims=True)


def middle(gap, hump):
    """2つの山のちょうど真ん中の年の強さが、1度目の山の年の強さの何%か（式の値）。100以上なら、間で弱まっていない"""
    return float(100 * 2 * np.exp(-gap ** 2 / (8 * hump ** 2)) / (1 + np.exp(-gap ** 2 / (2 * hump ** 2))))


def compare(F, n=30, **kw):
    """もとの場・1度だけはやる場・もう一度はやる場の相関と、2通りの下がり"""
    t = F["t"]; c = lambda p: rank_corr(arrange(F, draw_types(F, p, n)))
    a = c(type_share(t, kw.get("center"), kw.get("length", LENGTH))); o = c(share_of(t, second=False, **kw)); w = c(share_of(t, **kw))
    return {"plain": band(a), "once": band(o), "twice": band(w), "twice_swing": swing(w), "drop_from_plain": band(a - w), "drop_from_once": band(o - w), "lower_runs_pct": band(100. * (w < a)),
            "middle_to_peak_pct": middle(kw.get("gap", GAP), kw.get("hump", HUMP)), "twice_no_noise": float(rank_corr(arrange(F, share_of(t, **kw))).mean())}


def main():
    out = {"field_check": check_field()}
    F = make_field(); out["main"] = compare(F); out["by_chance"] = {"corr": band(rank_corr(by_chance()))}
    out["finds"] = {str(n): compare(F, n) for n in (10, 100)}
    out["gap"] = {str(int(g)): compare(F, gap=g) for g in (40., 50., 70., 80.)}
    out["which"] = {nm: compare(F, which=w) for nm, w in {"1_2": (0, 1), "1_3": (0, 2), "2": (1,), "1_2_3": (0, 1, 2)}.items()}
    out["hump"] = {str(int(h)): compare(F, hump=h) for h in (10., 15., 30.)}
    out["length"] = {str(int(L)): compare(F, length=L) for L in (18., 60.)}
    out["peaks"] = {k: compare(F, center=c) for k, c in PEAKSETS.items()}
    X = draw_types(F, share_of(F["t"]), 30); w, x = rank_corr(arrange(F, X)), rank_corr(arrange(F, np.delete(X, TWICE, 2))); out["without_two_types"] = {"corr": band(x), "minus_kept": band(x - w), "finds_left": band(np.delete(X, TWICE, 2).sum((1, 2)) / SITES)}
    g = np.arange(0, 101, 1.); s = strength(g)[:, list(TWICE)]; out["low_between_two_peaks"] = {f"type{j + 1}": {"year": float(g[k]), "strength": float(s[k, i])} for i, j in enumerate(TWICE) for k in [int(np.argmin(np.where((g > peaks()[j]) & (g < peaks()[j] + GAP), s[:, i], 9)))]}
    out["remake"] = []
    for s in REMAKE:
        e = compare(make_field(s)); out["remake"].append({"seed": s, **{k: e[k][0] for k in ("plain", "once", "twice", "drop_from_plain", "drop_from_once")}})
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in out["remake"][0] if k != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("main", out["main"])] + [(f"finds_{k}", v) for k, v in out["finds"].items()] + [(f"gap_{k}", v) for k, v in out["gap"].items()] + [(f"types_{k}", v) for k, v in out["which"].items()] + [(f"hump_{k}", v) for k, v in out["hump"].items()] \
        + [(f"other_length_{k}", v) for k, v in out["length"].items()] + [(f"peaks_{k}", v) for k, v in out["peaks"].items()]
    write_csv(RES / "cases.csv", [{"case": k, **{c: x for m in ("plain", "once", "twice", "drop_from_plain", "drop_from_once") for c, x in flat(m, v[m]).items()}, "twice_no_noise": v["twice_no_noise"], "middle_to_peak_pct": v["middle_to_peak_pct"]} for k, v in cases])
    A = strength(g); write_csv(DATA / "type_strength.csv", [{"year": int(y), **{f"type{j + 1}": float(A[i, j]) for j in range(TYPES)}} for i, y in enumerate(g)])

    # ---- 図1：型のはやりの山 ----
    fig, axs = plt.subplots(TYPES, 1, figsize=(8.4, 6.6), sharex=True); f = np.linspace(0, 100, 401); A = strength(f)
    for j, ax in enumerate(axs):
        col = ORANGE if j in TWICE else INK; ax.plot(f, A[:, j], color=col, lw=2.4 if j in TWICE else 1.3); ax.set_ylim(0, 1.12); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylabel(f"型{j + 1}", rotation=0, ha="right", va="center", color=col, fontsize=11)
    axs[0].plot([], [], color=INK, lw=1.3, label="1度だけはやる型（山の長さ40年）"); axs[0].plot([], [], color=ORANGE, lw=2.4, label="もう一度はやる型（山の長さ20年、2度目は60年あと）")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, fontsize=10, loc="upper center", bbox_to_anchor=(.5, .945)); axs[-1].set_xlabel("年（0が古く、100が新しい）"); axs[-1].set_xlim(0, 100)
    fig.suptitle("置いた8つの型のはやり：型2と型3だけ、いったん弱まってからもう一度はやる", fontsize=13, y=.985)
    save(fig, f"a{NO}_type_strength.png", SRC + "縦はその型のはやりの強さ（山のてっぺんの高さはどれも同じ）", y=.03)

    # ---- 図2：3つの場の相関 ----
    E = {10: out["finds"]["10"], 30: out["main"], 100: out["finds"]["100"]}; fig, ax = plt.subplots(figsize=(9, 5))
    for i, v in enumerate(E.values()):
        for d, (k, col, ht, nm) in zip((-.27, 0, .27), (("plain", BLUE, None, "もとの場（どの型も40年で1度だけ）"), ("once", LIGHT, "//", "型2と型3だけ20年で、1度だけはやる場"), ("twice", ORANGE, None, "型2と型3が20年で、もう一度はやる場"))):
            b = v[k]; ax.bar(i + d, b[0], width=.25, color=col, hatch=ht, edgecolor=INK if ht else col, linewidth=.7, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + .012, show(b[0], 3), ha="center", fontsize=9.5)
    z = out["by_chance"]["corr"][0]; ax.plot((-.42, 2.42), (z, z), color=GRAY, ls="--", lw=1.8, label=f"でたらめに並べたとき（{show(z)}）"); ax.set_xticks(range(3)); ax.set_xticklabels([f"1か所{n}個" for n in E]); ax.set_ylim(0, 1.4); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("並びの相関")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("2つの型がもう一度はやると相関は下がり、出た数が少ないほど下がりが大きい")
    save(fig, f"a{NO}_three_fields.png", SRC + "細い縦線は95%の幅", y=-.03)

    # ---- 図3：2度目までの年と、どの型か ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); P = [(f"{g}年\n（{show(middle(g, HUMP), 0)}%）", (out["main"] if g == 60 else out["gap"][str(g)])["drop_from_plain"]) for g in (40, 50, 60, 70, 80)]
    Q = [("型2だけ", out["which"]["2"]), ("型1と3", out["which"]["1_3"]), ("型2と3\n（主）", out["main"]), ("型1と2", out["which"]["1_2"]), ("型1〜3", out["which"]["1_2_3"])]
    for ax, L, xl in ((axs[0], P, "2度目の山は何年あとか（型2と型3）"), (axs[1], [(a, v["drop_from_plain"]) for a, v in Q], "もう一度はやる型（60年あと）")):
        for i, (nm, b) in enumerate(L):
            ax.bar(i, b[0], width=.6, color=ORANGE); ax.plot([i, i], b[1:], color=INK, lw=1.4); ax.text(i, b[2] + .002, show(b[0], 3), ha="center", fontsize=10)
        ax.set_xticks(range(len(L))); ax.set_xticklabels([a for a, _ in L], fontsize=10); ax.set_xlabel(xl)
    axs[0].set_ylabel("もとの場からの相関の下がり"); axs[0].set_ylim(0, .112); fig.suptitle("2度目が遅いほど、もう一度はやる型が多いほど、この場では下がりが大きい", fontsize=13, y=.99); fig.subplots_adjust(wspace=.08)
    save(fig, f"a{NO}_gap_and_types.png", SRC + "1か所30個。左のかっこは、2つの山の真ん中の年の強さ（1度目の山の年が100%）。100%を超える40年は、間で弱まらない。細い縦線は95%の幅", y=-.07)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
