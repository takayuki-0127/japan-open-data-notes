"""3104 出た数の合計が同じ900個でも、どの場所も30個ずつのときと場所ごとに大きく違うときとで、並びの相関はどれだけ違うか（出土品の並べ方）

大きく違うときは、5個・20個・65個の場所を10か所ずつ、でたらめに割り振る。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, to_place, rank_corr, turn, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, TYPES, LENGTH, DATA, RES, BLUE, ORANGE, GRAY, INK, PURPLE)

NO = 3104
UNEVEN = (5, 20, 65)                        # 10か所ずつの出た数（合計900個）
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


def assign(seed, sizes=UNEVEN):
    """どの場所が何個かを、でたらめに割り振った表［回×場所］"""
    o = np.argsort(np.random.default_rng([seed, 4]).random((RUNS, SITES)), 1)
    return np.repeat(sizes, SITES // len(sizes))[o]


def same_weight(F, X):
    """別の並べ方：場所の割合から型ごとの平均を引いた表で、いちばん大きい違いの軸を1本取り出す（出た数で重みを変えない）"""
    P = X / X.sum(2, keepdims=True); S = P - P.mean(1, keepdims=True)
    v = np.linalg.eigh(np.einsum("rik,ril->rkl", S, S))[1][:, :, -1]
    return turn(to_place(np.einsum("rik,rk->ri", S, v), F["key"]))


def off(q):
    """並べた番と本当の番の差の大きさ［回×場所］"""
    return np.abs(q - np.arange(1, q.shape[1] + 1))


def part(v, m):
    """印の付いた場所だけの、回ごとの平均"""
    return (v * m).sum(1) / m.sum(1)


def compare(F, N, sizes, center=None, length=LENGTH):
    """どこも同じ数のときと、場所ごとに違うときを比べる。同じ数は合計を場所の数で割った数"""
    p = type_share(F["t"], center, length); n = sum(sizes) * (SITES // len(sizes)) // SITES; X, Y = draw_types(F, p, n), draw_types(F, p, N)
    a, h = arrange(F, X), arrange(F, Y); c, e = rank_corr(a), rank_corr(h); d, g = off(a), off(h); u, w = rank_corr(same_weight(F, X)), rank_corr(same_weight(F, Y))
    return {"sizes": list(sizes), "each": n, "total": n * SITES, "even": band(c), "uneven": band(e), "uneven_swing": swing(e), "drop": band(c - e), "lower_runs_pct": band(100. * (e < c)),
            "off_even": band(d.mean(1)), "off_uneven": band(g.mean(1)), "off_by_size": {str(s): {"uneven": band(part(g, N == s)), "even": band(part(d, N == s)), "change": band(part(g - d, N == s))} for s in sizes},
            "same_weight": {"even": band(u), "uneven": band(w), "drop": band(u - w)}}


def drop_small(F, N, q):
    """5個の場所をあとから外し、残りの場所の順だけで出した相関［回］。割り振りはどの回も20か所残る"""
    keep = np.nonzero(N > min(UNEVEN))[1].reshape(RUNS, -1)
    return rank_corr(np.argsort(np.argsort(np.take_along_axis(q, keep, 1), 1), 1) + 1)


def main():
    out = {"field_check": check_field()}
    F = make_field(); N = assign(NO); out["main"] = compare(F, N, UNEVEN); p = type_share(F["t"]); q0, q1 = arrange(F, draw_types(F, p, 30)), arrange(F, draw_types(F, p, N))
    out["by_chance"] = {"corr": band(rank_corr(by_chance())), "off": band(off(by_chance()).mean(1)), "corr_20sites": band(rank_corr(by_chance(20)))}
    out["no_noise_corr"] = {k: float(rank_corr(arrange(F, p * m)).mean()) for k, m in (("even", 30), ("uneven", N[:, :, None]))}      # 割合どおりの数をそのまま並べたときの相関
    s0, s1 = drop_small(F, N, q0), drop_small(F, N, q1); out["without_5s"] = {"sites_left": 20, "uneven": band(s1), "even_same_20": band(s0), "drop": band(s0 - s1)}
    out["spread"] = {"_".join(map(str, z)): compare(F, assign(NO, z), z) for z in ((15, 25, 50), (2, 8, 80))}
    big = (15, 60, 195); R = compare(F, assign(NO, big), big); c30 = rank_corr(q0); cb = rank_corr(arrange(F, draw_types(F, p, assign(NO, big)))); out["total_2700"] = {**R, "minus_30_each": band(cb - c30)}
    old = np.broadcast_to(np.repeat(UNEVEN, 10), (RUNS, SITES)); out["old_sites_fewer"] = compare(F, old, UNEVEN)
    out["length"] = {str(int(L)): compare(F, N, UNEVEN, length=L) for L in (18., 60.)}
    out["peaks"] = {k: compare(F, N, UNEVEN, center=c) for k, c in PEAKSETS.items()}
    out["remake"] = []
    for i, s in enumerate(REMAKE):
        e = compare(make_field(s), assign(NO * 100 + i + 1), UNEVEN); out["remake"].append({"seed": s, **{k: e[k][0] for k in ("even", "uneven", "drop")}})
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in ("even", "uneven", "drop")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("main", out["main"])] + [(f"sizes_{k}", v) for k, v in out["spread"].items()] + [("total_2700", out["total_2700"]), ("old_sites_fewer", out["old_sites_fewer"])] + [(f"length_{k}", v) for k, v in out["length"].items()] + [(f"peaks_{k}", v) for k, v in out["peaks"].items()]
    write_csv(RES / "cases.csv", [{"case": k, "each": v["each"], "total": v["total"], **flat("even", v["even"]), **flat("uneven", v["uneven"]), **flat("drop", v["drop"]), **flat("same_weight_even", v["same_weight"]["even"]), **flat("same_weight_uneven", v["same_weight"]["uneven"])} for k, v in cases])
    write_csv(DATA / "off_by_size.csv", [{"case": k, "finds": int(s), **flat("off_uneven", w["uneven"]), **flat("off_even", w["even"])} for k, v in cases[:3] for s, w in v["off_by_size"].items()])

    # ---- 図1：ばらつきの大きさ ----
    M = out["main"]; S = out["spread"]; z = out["by_chance"]["corr"][0]; fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for i, (nm, b, col) in enumerate((("どこも30個", M["even"], BLUE), ("15・25・50個", S["15_25_50"]["uneven"], ORANGE), ("5・20・65個\n（主）", M["uneven"], ORANGE), ("2・8・80個", S["2_8_80"]["uneven"], ORANGE))):
        ax.bar(i, b[0], width=.58, color=col, label={0: "どの場所も同じ数", 2: "場所ごとに違う数（10か所ずつ）"}.get(i)); ax.plot([i, i], b[1:], color=INK, lw=1.4); ax.text(i, b[2] + .015, show(b[0], 3), ha="center", fontsize=11)
    ax.axhline(z, color=GRAY, ls="--", lw=1.8, label=f"でたらめに並べたとき（{show(z)}）"); ax.set_xticks(range(4)); ax.set_xticklabels(("どこも30個", "15・25・50個", "5・20・65個\n（主）", "2・8・80個")); ax.set_ylim(0, 1.22); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("並びの相関"); ax.set_xlabel("30か所の出た数（合計はどれも900個）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=3, columnspacing=1.2, handlelength=1.8); ax.set_title("合計が同じ900個でも、場所ごとの差が大きいほどこの場の相関は低い")
    save(fig, f"a{NO}_same_total.png", SRC + "細い縦線は95%の幅", y=-.04)

    # ---- 図2：場所ごとのずれ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); ks = [str(s) for s in UNEVEN]
    for i, k in enumerate(ks):
        for d, w, col, nm in ((-.2, "even", BLUE, "同じ場所が、どこも30個の場にあるとき"), (.2, "uneven", ORANGE, "数が違う場にあるとき")):
            b = M["off_by_size"][k][w]; ax.bar(i + d, b[0], width=.38, color=col, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + .08, show(b[0]), ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}個の10か所" for k in ks]); ax.set_ylim(0, 6.6); ax.set_ylabel("並べた番と本当の番の差の平均（番）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("65個の場所で縮むずれより、5個の場所で広がるずれの方が大きい")
    save(fig, f"a{NO}_off_by_size.png", SRC + "細い縦線は95%の幅", y=-.03)

    # ---- 図3：置き方を変えた下がり ----
    B = out["total_2700"]; rows = [("主な置き方", M["drop"], ORANGE), ("型の長さ18年", out["length"]["18"]["drop"], ORANGE), ("型の長さ60年", out["length"]["60"]["drop"], ORANGE), ("型の山を外まで", out["peaks"]["wide"]["drop"], ORANGE), ("型の山を内側だけ", out["peaks"]["narrow"]["drop"], ORANGE),
                                     ("古い場所ほど少ない", out["old_sites_fewer"]["drop"], ORANGE), ("合計2,700個（どこも90個との差）", B["drop"], ORANGE), ("場所の重みをそろえた並べ方", M["same_weight"]["drop"], PURPLE)]
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (nm, b, col) in enumerate(rows):
        y = len(rows) - 1 - i; ax.barh(y, b[0], height=.6, color=col, label={0: "主な並べ方", 7: "確かめの並べ方"}.get(i)); ax.plot(b[1:], [y, y], color=INK, lw=1.4); ax.text(b[2] + .002, y, show(b[0], 3), va="center", fontsize=10.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.set_xlim(0, .165); ax.set_xlabel("相関の下がり（どの場所も同じ数のとき−場所ごとに違う数のとき）"); ax.legend(frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(1, .98))
    ax.set_title("下がりの大きさは、型のはやる長さや並べ方で大きく変わる")
    fig.subplots_adjust(left=.3)
    save(fig, f"a{NO}_other_cases.png", SRC + "合計2,700個は15・60・195個の割り振り。細い横線は95%の幅", y=-.03)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
