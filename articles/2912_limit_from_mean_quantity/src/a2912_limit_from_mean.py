"""2912 欲しい数の平均2.2個から上限2個を決めたとき、超える人の割合と、その欲しい数の割合（物販の個数制限）"""
import json, time
from common import *

NO = 2912
SRC = f"出典：作成者が置いた架空の催し（記事{NO}、乱数の種 2901）"
VARIANTS = {"多く欲しい人5%": dict(heavy_p=.05), "多く欲しい人20%": dict(heavy_p=.2), "多く欲しい人が5個": dict(heavy_qty=5), "多く欲しい人が12個": dict(heavy_qty=12)}


def R(x, nd=4):
    return round_half_up(x, nd)


def band(t, k=1):
    """（平均, 下, 上）を k 倍して四捨五入で並べる（割合は k=100 で％）"""
    return [R(k * z) for z in t]


def spread(v, k=1):
    """1回の催しの振れ（10%点〜90%点）"""
    return [R(k * z) for z in q_inv(v, [.1, .9])]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


def one_item(heavy_p=HEAVY_P, heavy_qty=HEAVY_QTY):
    """（式）1つの品を欲しい人1人あたりの、欲しい数 → 割合"""
    d = {k + 1: (1 - heavy_p) * p for k, p in enumerate(QTY_P)}; d[heavy_qty] = d.get(heavy_qty, 0) + heavy_p
    return d


def by_item(d, L):
    """（式）品ごとに数えて：超える人の割合、その欲しい数の割合、上限で切られる数の割合（％）"""
    m = sum(k * p for k, p in d.items())
    return {"mean": R(m), "people_%": R(100 * sum(p for k, p in d.items() if k > L)), "units_%": R(100 * sum(k * p for k, p in d.items() if k > L) / m), "cut_%": R(100 * sum((k - L) * p for k, p in d.items() if k > L) / m)}


def by_person(L, kinds=range(1, 6)):
    """（式）人ごとに数えて：どれか1品でも上限を超える人の割合、その人の全部の欲しい数の割合（％）。kinds は欲しい品の数"""
    q = np.array(QTY_P); x = np.arange(1, 6); m0 = (x * q).sum(); inside = q[:L].sum(); m_in = (x[:L] * q[:L]).sum() / inside
    P = np.array([KIND_P[k - 1] for k in kinds]); P = P / P.sum(); K = np.array(list(kinds))
    people = HEAVY_P + (1 - HEAVY_P) * (P * (1 - inside ** K)).sum()
    units = HEAVY_P * HEAVY_QTY * (P * K).sum() + (1 - HEAVY_P) * (P * (K * m0 - K * m_in * inside ** K)).sum()
    return {"people_%": R(100 * people), "units_%": R(100 * units / ((HEAVY_P * HEAVY_QTY + (1 - HEAVY_P) * m0) * (P * K).sum()))}


def count(W, L):
    """数えた値（％、［平均, 下, 上］）"""
    over = W > L; per = over.any(2); tot = W.sum(2, dtype=np.int64); units = tot.sum(1)
    return {"item_people_%": band(mean_band(over.sum((1, 2)) / (W > 0).sum((1, 2))), 100), "item_units_%": band(ratio_band(np.where(over, W, 0).sum((1, 2), dtype=np.int64), units), 100),
            "cut_%": band(ratio_band(np.where(over, W.astype(np.int16) - L, 0).sum((1, 2), dtype=np.int64), units), 100),
            "person_any_%": band(mean_band(per.mean(1)), 100), "person_all_units_%": band(ratio_band((tot * per).sum(1), units), 100)}


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); W = F["want"]; w = W[W > 0]; d = one_item()
    out["formula"] = {"limit2_by_item": by_item(d, 2), "limit3_by_item": by_item(d, 3), "limit2_by_person": by_person(2), "limit3_by_person": by_person(3), "mean_without_heavy": R(sum((k + 1) * p for k, p in enumerate(QTY_P))),
                      "by_person_kinds_limit2": {str(k): by_person(2, [k]) for k in range(1, 6)}, "heavy_share_of_units_%": R(100 * .8 / 2.2)}
    out["counted"] = {"mean": R(w.mean()), "median": int(np.median(w)), "limit2": count(W, 2), "limit3": count(W, 3)}
    out["counted"]["limit2_spread"] = {"item_people_%": spread((W > 2).sum((1, 2)) / (W > 0).sum((1, 2)), 100), "person_any_%": spread((W > 2).any(2).mean(1), 100)}
    c, f = out["counted"]["limit2"], out["formula"]
    exact = {"item_people_%": f["limit2_by_item"]["people_%"], "item_units_%": f["limit2_by_item"]["units_%"], "cut_%": f["limit2_by_item"]["cut_%"], "person_any_%": f["limit2_by_person"]["people_%"], "person_all_units_%": f["limit2_by_person"]["units_%"]}
    out["formula_inside_counted_band"] = {k: c[k][1] <= v <= c[k][2] for k, v in exact.items()}
    over = W > 2; kinds = []
    for k in range(1, 6):
        h = F["kinds"] == k; kinds.append({"kinds": k, "item_people_formula_%": exact["item_people_%"], **dict(zip(("item_people_%", "item_low_%", "item_high_%"), band(mean_band((over & h[:, :, None]).sum((1, 2)) / (h.sum(1) * k)), 100))),
                              "person_any_formula_%": by_person(2, [k])["people_%"], **dict(zip(("person_any_%", "person_low_%", "person_high_%"), band(mean_band((over.any(2) & h).sum(1) / h.sum(1)), 100)))})
    write_csv(RES / "by_kinds_limit2.csv", kinds); out["by_kinds_limit2"] = kinds
    # 1回あたりの人数：品ごとの数え方と、人ごとの数え方
    out["counts_per_run_limit2"] = {"item_people_all": R((W > 0).sum((1, 2)).mean()), "item_people_over": R(over.sum((1, 2)).mean()), "persons_all": PEOPLE, "persons_over": R(over.any(2).sum(1).mean()),
                                    "persons_over_all_items": R((over.sum(2) == F["kinds"]).sum(1).mean()), "persons_over_part_of_items": R((over.any(2) & (over.sum(2) < F["kinds"])).sum(1).mean())}
    var = [{"case": k, "limit": L, **by_item(one_item(**z), L)} for k, z in {"主な場": {}, **VARIANTS}.items() for L in (2, 3)]
    write_csv(RES / "variants_formula.csv", var); out["variants_formula"] = var
    q = np.bincount(w, minlength=9); write_csv(DATA / "quantity.csv", [{"quantity": k, "people_formula_%": R(100 * d.get(k, 0)), "people_counted_%": R(100 * q[k] / q.sum()), "units_formula_%": R(100 * k * d.get(k, 0) / 2.2), "units_counted_%": R(100 * k * q[k] / w.sum(dtype=np.int64))} for k in range(1, 9)])
    out["remade_fields"] = {str(s): {k: v for k, v in count(make_field(s)["want"], 2).items() if k in ("item_people_%", "item_units_%", "person_any_%")} for s in (290101, 290102, 290103)}
    dump(out)

    # 図1：人の割合と欲しい数の割合
    fig, ax = plt.subplots(figsize=(9, 3.6)); cols = ("#e3e2dc", "#cfcec7", LIGHT, BLUE)
    parts = {"人（品ごとに\n数えて）": (100 * d[1], 100 * d[2], 100 * (d[3] + d[4] + d[5]), 100 * d[8]), "欲しい数": tuple(100 * z / 2.2 for z in (d[1], 2 * d[2], 3 * d[3] + 4 * d[4] + 5 * d[5], 8 * d[8]))}
    for i, (k, z) in enumerate(parts.items()):
        x = 0
        for j, (p, c_) in enumerate(zip(z, cols)):
            ax.barh(i, p, left=x, color=c_, height=.5, edgecolor="white", label=("1個", "2個", "3〜5個", "8個")[j] if i == 0 else None); ax.text(x + p / 2, i, f"{R(p, 1):g}%", ha="center", va="center", fontsize=10.5, color="white" if j == 3 else INK); x += p
        s = z[2] + z[3]; ax.plot([100 - s, 100 - s, 100, 100], [i - .29, i - .34, i - .34, i - .29], color=ORANGE, lw=1.4); ax.text(100 - s / 2, i - .37, f"上限2個を超える {R(s, 1):g}%", ha="center", va="bottom", color=ORANGE, fontsize=10.5)
    ax.set_yticks((0, 1)); ax.set_yticklabels(parts); ax.set_ylim(1.35, -.68); ax.set_xlim(0, 100); ax.set_xlabel("全体に占める割合（％）"); ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.2))
    ax.set_title("上限2個を超えて欲しい人は22%、その欲しい数は全体の55%（式どおり）"); save(fig, "a2912_people_and_units.png", f"出典：作成者が置いた架空の催し（記事{NO}）。置いた割合から式で出した値。上限は1つの品につき1人の個数", y=-.22)

    # 図2：品ごとと人ごと、欲しい品の数で分けて
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = range(1, 6)
    ax.plot(x, [z["person_any_formula_%"] for z in kinds], color=BLUE, lw=1.6); ax.plot(x, [z["item_people_formula_%"] for z in kinds], color=ORANGE, lw=1.6)
    for n, c_, d_ in (("person_any", BLUE, 2.4), ("item_people", ORANGE, -4.4)):
        ax.scatter(x, [z[n + "_%"] for z in kinds], color=c_, s=42, zorder=3)
        for k, z in zip(x, kinds):
            if (n, k) != ("person_any", 1):
                ax.text(k, z[n + "_%"] + d_, f"{R(z[n + '_%'], 1)}%", ha="center", color=c_, fontsize=10.5)
    ax.text(3.35, 48.5, "人ごと：どれか1品でも2個を超える人", color=BLUE, ha="right", fontsize=10.5); ax.text(5.2, 25, "品ごと：その品を2個を超えて欲しい人", color=ORANGE, ha="right", fontsize=10.5)
    ax.set_xticks(list(x)); ax.set_xticklabels([f"{k}種" for k in x]); ax.set_xlim(.6, 5.4); ax.set_ylim(0, 66); ax.set_xlabel("1人が欲しい品の数"); ax.set_ylabel("上限2個を超える人の割合（％）")
    ax.set_title("人ごとに数えると、欲しい品が多い人ほど「超える人」になりやすい"); save(fig, "a2912_by_item_or_person.png", SRC + "。線は式、点は500回で数えた値。上限は1つの品につき1人の個数")

    # 図3：5つの割合
    fig, ax = plt.subplots(figsize=(9, 4)); n = [("品ごと：超える人", "item_people_%", ORANGE), ("人ごと：どれか1品でも超える人", "person_any_%", BLUE), ("上限を超えて切られる数", "cut_%", GRAY), ("品ごと：超える人のその品の数", "item_units_%", ORANGE), ("人ごと：超える人の全部の数", "person_all_units_%", BLUE)]
    ax.barh(range(5), [c[k][0] for _, k, _ in n], color=[z for *_, z in n], height=.58)
    for i, (_, k, _) in enumerate(n):
        ax.text(c[k][0] + 1, i, f"{R(c[k][0], 1)}%（式 {R(exact[k], 1)}%）", va="center", fontsize=10.5)
    ax.axhline(1.5, color="#dddcd6", lw=1); ax.text(99, .5, "人の割合", ha="right", va="center", fontsize=10.5, color="#6b6a64"); ax.text(99, 2, "欲しい数の割合", ha="right", va="center", fontsize=10.5, color="#6b6a64")
    ax.set_yticks(range(5)); ax.set_yticklabels([k for k, *_ in n]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("割合（％）"); ax.set_title("同じ上限2個でも、何を数えるかで割合は22%から66%まで変わる"); save(fig, "a2912_five_shares.png", SRC + "。上限は1つの品につき1人の個数")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
