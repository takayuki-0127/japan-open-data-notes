"""2909 数が100個の品と2,000個の品で、上限を5個から3個にしたときに買える人数の増え方を比べる（物販の個数制限）"""
import json, time
from common import *

NO = 2909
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


LENGTHS = (100, 200, 300, 350, 400, 450, 500, 600, 800, 1000, 1500, 2000, 2500, 2750, 3000, 3250, 3500, 4000)
CAP_P = {5: (.57, .21, .08, .03, .11), 3: (.57, .21, .22)}      # 上限を置いたとき、1品あたりに頼む数 1個, 2個, … の割合


def buyers(want):
    """上限5個・3個のそれぞれで、品ごとに買えた人の数［回×品］と、売り切れたか［回×品］"""
    g5, g3 = buy(want, 5), buy(want, 3)
    return (g5 > 0).sum(1).astype(float), (g3 > 0).sum(1).astype(float), g5.sum(1, dtype=int) >= STOCK, g3.sum(1, dtype=int) >= STOCK


def up(a, b, i):
    """品 i の、5個→3個で買えた人が増える割合（％）と幅"""
    return band([z - 1 for z in ratio_band(b[:, i], a[:, i])], 100)


def gap(a, b, i=0, j=9):
    """品 i と品 j の増える割合の差（ポイント）。同じ引き直しの催しで差をとって幅を出す"""
    k = np.random.default_rng(1).integers(0, len(a), (2000, len(a))); r = lambda n: b[:, n][k].mean(1) / a[:, n][k].mean(1)
    d = r(i) - r(j)
    return band([b[:, i].mean() / a[:, i].mean() - b[:, j].mean() / a[:, j].mean(), np.quantile(d, .025), np.quantile(d, .975)], 100)


def pair(want):
    a, b, s5, s3 = buyers(want)
    return {"A_up_%": up(a, b, 0), "J_up_%": up(a, b, 9), "A_minus_J_point": gap(a, b),
            "A_soldout_runs_%_limit5_3": [R(100 * s5[:, 0].mean()), R(100 * s3[:, 0].mean())], "J_soldout_runs_%_limit5_3": [R(100 * s5[:, 9].mean()), R(100 * s3[:, 9].mean())]}


def end_formula(stock):
    """（式）最後の1人が残りだけ買う端の分まで入れた、買えた人の平均の見込み。
    買えた人≒（品の数＋最後の人が頼んで足りなかった分の平均）÷1人が頼む数の平均。足りなかった分の平均＝「数×（数−1）」の平均÷（2×数の平均）"""
    n = {}
    for L, p in CAP_P.items():
        x = np.arange(1, L + 1); m = (x * p).sum(); n[L] = (stock + (x * (x - 1) * p).sum() / (2 * m)) / m
    return n[5], n[3], 100 * (n[3] / n[5] - 1)


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); W = F["want"]; a, b, s5, s3 = buyers(W)
    out["formula"] = {"up_if_both_sold_out_%": R(100 * (1.9 / 1.65 - 1)), "with_end_A": [R(z) for z in end_formula(100)], "with_end_B_stock200": [R(z) for z in end_formula(200)], "with_end_H_stock1200": [R(z) for z in end_formula(1200)]}
    left3 = (STOCK[9] - buy(W, 3)[:, :, 9].sum(1, dtype=int)).astype(float)
    out["main"] = {**pair(W), "A_buyers_limit5": band(mean_band(a[:, 0])), "A_buyers_limit3": band(mean_band(b[:, 0])), "J_buyers_limit5": band(mean_band(a[:, 9])), "J_buyers_limit3": band(mean_band(b[:, 9])),
                   "A_more_people": band(mean_band(b[:, 0] - a[:, 0])), "J_more_people": band(mean_band(b[:, 9] - a[:, 9])),
                   "J_wanting": band(mean_band((W[:, :, 9] > 0).sum(1))), "J_left_limit3": band(mean_band(left3)), "J_left_limit3_spread": spread(left3),
                   "A_up_per_run_spread_%": spread(b[:, 0] / a[:, 0] - 1, 100), "J_up_per_run_spread_%": spread(b[:, 9] / a[:, 9] - 1, 100)}
    items = [{"item": "品" + ITEMS[i], "stock": int(STOCK[i]), "wanting_mean": R((W[:, :, i] > 0).sum(1).mean()), "buyers_limit5": R(a[:, i].mean()), "buyers_limit3": R(b[:, i].mean()),
              **dict(zip(("up_%", "up_low_%", "up_high_%"), up(a, b, i))), "soldout_runs_limit5_%": R(100 * s5[:, i].mean()), "soldout_runs_limit3_%": R(100 * s3[:, i].mean())} for i in range(10)]
    write_csv(RES / "by_item.csv", items); out["by_item"] = items

    # ---- 列の長さを変える（3,000人までは前から取り、その後ろは足した1,000人） ----
    X = np.concatenate([W, make_field(290110, RUNS, 1000)["want"]], 1); rows = []
    for n in LENGTHS:
        p = pair(X[:, :n]); row = {"people": n}
        for z in "AJ":
            row.update(zip((f"{z}_up_%", f"{z}_low_%", f"{z}_high_%"), p[f"{z}_up_%"])); row.update(zip((f"{z}_soldout_limit5_%", f"{z}_soldout_limit3_%"), p[f"{z}_soldout_runs_%_limit5_3"]))
        row.update(zip(("gap_point", "gap_low", "gap_high"), p["A_minus_J_point"])); rows.append(row)
    write_csv(DATA / "up_by_line_length.csv", rows); out["by_line_length"] = {str(r["people"]): r for r in rows if r["people"] in (300, 2500, 3000, 4000)}; del X

    # ---- 置き方を変えた確かめ（200回）と、場の作り直し（500回） ----
    out["variants_200_runs"] = {k: pair(make_field(FIELD_SEED, 200, **v)["want"]) for k, v in VARIANTS.items()}
    out["remade_fields"] = {str(s): pair(make_field(s)["want"]) for s in (290101, 290102, 290103)}
    write_csv(RES / "robust.csv", [{"case": k, "A_up_%": v["A_up_%"][0], "J_up_%": v["J_up_%"][0], **dict(zip(("gap_point", "gap_low", "gap_high"), v["A_minus_J_point"])), "J_soldout_limit3_%": v["J_soldout_runs_%_limit5_3"][1]}
                                   for k, v in [("主な場", out["main"])] + list(out["variants_200_runs"].items()) + [("作り直し" + k, v) for k, v in out["remade_fields"].items()]])
    dump(out); f15 = 100 * (1.9 / 1.65 - 1)

    # 図1：10種の増える割合
    fig, ax = plt.subplots(figsize=(9, 4.6)); u = [r["up_%"] for r in items]
    ax.bar(range(10), u, color=[BLUE if r["soldout_runs_limit3_%"] >= 99 else LIGHT if r["soldout_runs_limit3_%"] > 50 else ORANGE for r in items], width=.64)
    ax.errorbar(range(10), u, [[r["up_%"] - r["up_low_%"] for r in items], [r["up_high_%"] - r["up_%"] for r in items]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, r in enumerate(items):
        ax.text(i, max(r["up_high_%"], f15) + .35 if r["up_%"] > 10 else r["up_high_%"] + .35, f"{R(r['up_%'], 1)}%", ha="center", fontsize=10)
    ax.axhline(f15, color=GRAY, lw=1.2, ls="--", zorder=0); ax.text(9.5, f15 + .35, "式 15.2%", ha="center", fontsize=9.5, color="#6b6a64")
    ax.set_xticks(range(10)); ax.set_xticklabels([f"{r['item']}\n{r['stock']:,}個\n{R(r['soldout_runs_limit3_%'], 1):g}%" for r in items], fontsize=9.5); ax.set_xlim(-.6, 10.1); ax.set_ylim(0, 18.5)
    ax.text(-.65, -.105, "品の数\n売り切れ", transform=ax.get_xaxis_transform(), ha="right", va="center", fontsize=8.5, color="#6b6a64")
    ax.set_ylabel("買えた人が増える割合（％）"); ax.set_title("上限3個でも売り切れる品は約15%増え、売り切れない品Jは約8%で止まる")
    save(fig, "a2909_by_item.png", SRC + "。3,000人の列。上限は1つの品につき1人の個数。\n売り切れ＝上限3個で売り切れた催しの割合。縦の線は500回の平均の幅", y=-.05)

    # 図2：列の長さと増える割合
    fig, ax = plt.subplots(figsize=(9, 4.6)); x = [r["people"] for r in rows]
    for z, c, t, at in (("A", BLUE, "品A（100個）", (640, 11.6)), ("J", ORANGE, "品J（2,000個）", (2130, 7.2))):
        ax.fill_between(x, [r[f"{z}_low_%"] for r in rows], [r[f"{z}_high_%"] for r in rows], color=c, alpha=.18, lw=0); ax.plot(x, [r[f"{z}_up_%"] for r in rows], "o-", color=c, ms=4.5); ax.text(*at, t, color=c, fontsize=11)
    ax.axhline(f15, color=GRAY, lw=1.2, ls="--"); ax.text(1000, f15 + .4, "どちらの上限でも売り切れるときの式 15.2%", fontsize=9.5, color="#6b6a64")
    ax.axvline(3000, color=GRAY, lw=1, ls=":"); ax.text(3040, .5, "主な場 3,000人", fontsize=9.5, color="#6b6a64"); ax.set_xlim(0, 4100); ax.set_ylim(-.4, 18)
    ax.set_xlabel("列に並ぶ人（人）"); ax.set_ylabel("買えた人が増える割合（％）"); ax.set_title("どちらの品も、売り切れない短い列では0%、上限3個でも売り切れる長い列では約15%"); save(fig, "a2909_by_line_length.png", SRC.replace("2901）", "2901・290110）") + "。上限は1つの品につき1人の個数")

    # 図3：買えた人と欲しい人
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, i in zip(axs, (0, 9)):
        r = items[i]; v = [r["buyers_limit5"], r["buyers_limit3"], r["wanting_mean"]]; ax.bar(range(3), v, color=[LIGHT, BLUE, "#dddcd6"], width=.6)
        for k, z in enumerate(v):
            ax.text(k, z + max(v) * .015, f"{R(z, 1):,}人", ha="center", fontsize=10.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["上限5個で\n買えた人", "上限3個で\n買えた人", "欲しい人"]); ax.set_title(f"{r['item']}（{r['stock']:,}個）"); ax.set_ylim(0, max(v) * 1.12)
    axs[0].set_ylabel("人（1回の平均）"); fig.suptitle("品Jは上限3個で欲しい人の全員に渡り、それ以上は増えない", y=.97); fig.tight_layout(); save(fig, "a2909_buyers_and_wanting.png", SRC + "。3,000人の列、500回の平均。上限は1つの品につき1人の個数")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
