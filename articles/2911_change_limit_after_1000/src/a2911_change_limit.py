"""2911 最初の1,000人は1個まで、その後は5個までと上限を途中で変えたときの、買えた人数と売り切れる番号（物販の個数制限）"""
import json, time
from common import *

NO = 2911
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


def limits(change, first, after):
    """change 番目の人までは first 個、その次の人からは after 個まで"""
    return np.where(np.arange(PEOPLE) < change, first, after)


CASES = {"1,000人まで1個→5個": limits(1000, 1, 5), "500人まで1個→5個": limits(500, 1, 5), "2,000人まで1個→5個": limits(2000, 1, 5), "1,000人まで1個→3個": limits(1000, 1, 3),
         "1,000人まで5個→1個": limits(1000, 5, 1), "3個のまま": limits(0, 3, 3), "1個のまま": limits(0, 1, 1)}
MAIN = "1,000人まで1個→5個"


def walk(want, lim):
    """別の作り：1回の催しを、1人ずつ・1品ずつ素朴に渡す"""
    left = [int(x) for x in STOCK]; got = np.zeros(want.shape, int)
    for n in range(len(want)):
        for i in range(10):
            b = min(int(want[n, i]), int(lim[n]), left[i]); got[n, i] = b; left[i] -= b
    return got


def per_run(z):
    return z.sum(1).astype(float)


def case(want, base, lim):
    """上限の並び lim を、初めから5個（base）と同じ人で比べる"""
    g = buy(want, lim); a, a0 = got_any(g), got_any(base); s, s0 = sold_out_at(g), sold_out_at(base); items = []
    for i in range(10):
        ok = (s[:, i] > 0) & (s0[:, i] > 0); q = ok.sum() > 1
        items.append({"item": "品" + ITEMS[i], "stock": int(STOCK[i]), "soldout_runs_limit5": int((s0[:, i] > 0).sum()), "soldout_runs": int((s[:, i] > 0).sum()), "number_limit5": R(s0[ok, i].mean()) if q else None, "number": R(s[ok, i].mean()) if q else None,
                      **dict(zip(("later", "later_low", "later_high"), band(mean_band((s - s0)[ok, i])) if q else [None] * 3))})
    al, al0 = per_run(got_all(want, g)), per_run(got_all(want, base))
    return {"buyers": band(mean_band(per_run(a))), "more_than_limit5": band(mean_band(per_run(a) - per_run(a0))), "more_spread": spread(per_run(a) - per_run(a0)),
            "more_by_1000": [band(mean_band(per_run(a[:, k:k + 1000]) - per_run(a0[:, k:k + 1000]))) for k in (0, 1000, 2000)], "got_all": band(mean_band(al)), "got_all_more": band(mean_band(al - al0)),
            "soldout_items": band(mean_band((s > 0).sum(1))), "units": band(mean_band(g.sum((1, 2)))), "items": items}, a


def main():
    t0 = time.time(); out = {"field_check": field()}
    W = make_field()["want"]
    out["checks"] = {"walk_one_by_one_same_3_runs": all(bool((walk(W[r], CASES[MAIN]) == buy(W[r:r + 1], CASES[MAIN])[0]).all()) for r in range(3))}; assert all(out["checks"].values())
    base = buy(W, 5); a0 = got_any(base); s0 = sold_out_at(base)
    out["formula"] = {**{f"later_by_change_at_{c}": R(c * (1 - 1 / 1.9)) for c in (500, 1000, 2000)}, "A_later": R(100 / (W[:, :, 0] > 0).mean() * (1 - 1 / 1.9))}
    out["limit5"] = {"buyers": band(mean_band(per_run(a0))), "got_all": band(mean_band(per_run(got_all(W, base)))), "soldout_items": band(mean_band((s0 > 0).sum(1))), "units": band(mean_band(base.sum((1, 2))))}
    out["cases"] = {}
    for k, L in CASES.items():
        out["cases"][k], a = case(W, base, L)
        if k == MAIN:
            a1 = a
    M = out["cases"][MAIN]; it = M["items"]
    write_csv(RES / "by_item_main.csv", it)
    write_csv(RES / "cases.csv", [{"case": '"' + k + '"', "buyers": c["buyers"][0], **dict(zip(("more", "more_low", "more_high"), c["more_than_limit5"])), **{f"more_{i * 1000 + 1}_{i * 1000 + 1000}": c["more_by_1000"][i][0] for i in range(3)}, "got_all": c["got_all"][0], "soldout_items": c["soldout_items"][0], "H_soldout_runs": c["items"][7]["soldout_runs"], "H_later": c["items"][7]["later"]} for k, c in out["cases"].items()])
    h0, h1 = (100 * z.reshape(RUNS, 30, 100).mean((0, 2)) for z in (a0, a1))
    write_csv(DATA / "any_by_100_people.csv", [{"from": 100 * i + 1, "to": 100 * i + 100, "limit5_%": R(h0[i]), "change_at_1000_%": R(h1[i])} for i in range(30)])
    out["remade_fields"] = {}
    for sd in (290101, 290102, 290103):
        V = make_field(sd)["want"]; c = case(V, buy(V, 5), CASES[MAIN])[0]; out["remade_fields"][str(sd)] = {"more_than_limit5": c["more_than_limit5"], "H_later": [c["items"][7][z] for z in ("later", "later_low", "later_high")]}
    dump(out)

    # 図1：品ごとの番号
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, r in enumerate(it[:8]):
        ax.plot([r["number_limit5"], r["number"]], [i, i], color=GRAY, lw=2, zorder=1); ax.scatter(r["number_limit5"], i, s=55, color=ORANGE, zorder=2); ax.scatter(r["number"], i, s=55, color=BLUE, zorder=2)
        ax.text(r["number"] + 45, i, f"{R(r['later'], 1):.1f}人ぶん後ろ", va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.axvline(1000, color="#6b6a64", lw=1.2, ls="--", zorder=0); ax.text(1020, -.8, "ここまで1個、この後5個", color="#6b6a64", fontsize=9.5, va="center")
    ax.scatter([], [], s=55, color=ORANGE, label="初めから5個"); ax.scatter([], [], s=55, color=BLUE, label="途中で1個から5個へ"); ax.legend(frameon=False, loc="lower left")
    ax.set_yticks(range(8)); ax.set_yticklabels([f"{r['item']}（{r['stock']:,}個）" for r in it[:8]]); ax.set_ylim(7.6, -1.2); ax.set_xlim(0, 3100); ax.set_xlabel("売り切れた番号（列の何番目か、500回の平均）"); ax.set_title("品B〜Hはどれも約475人ぶん後ろへ、品Aは約352人ぶん後ろへ動く"); save(fig, "a2911_soldout_number.png", SRC + "。上限は1つの品につき1人の個数")

    # 図2：列の場所ごとの、何か買えた人の割合
    fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(30) * 100 + 50
    ax.plot(x, h0, "o-", ms=4, color=ORANGE); ax.plot(x, h1, "o-", ms=4, color=BLUE); ax.axvline(1000, color="#6b6a64", lw=1.2, ls="--"); ax.text(985, 6, "1,000番目まで1個", ha="right", color="#6b6a64", fontsize=10)
    ax.text(2080, 86, "途中で1個から5個へ", color=BLUE, fontsize=10.5); ax.text(1480, 55, "初めから5個", color=ORANGE, fontsize=10.5); ax.set_xlim(0, 3000); ax.set_ylim(0, 104); ax.set_xlabel("列の番号（100人ごと）"); ax.set_ylabel("何か1つでも買えた人の割合（％）")
    ax.set_title("買えた人の割合の差が大きく開くのは、列の後ろの方"); save(fig, "a2911_any_by_place.png", SRC + "。上限は1つの品につき1人の個数")

    # 図3：変え方ごとの買えた人
    fig, ax = plt.subplots(figsize=(9, 4.6)); L = [("初めから5個", out["limit5"]["buyers"])] + [(k, out["cases"][k]["buyers"]) for k in ("500人まで1個→5個", MAIN, "2,000人まで1個→5個", "1,000人まで1個→3個", "1,000人まで5個→1個", "3個のまま", "1個のまま")]
    ax.barh(range(len(L)), [v[0] for _, v in L], color=[ORANGE] + [BLUE if k == MAIN else LIGHT for k, _ in L[1:]], height=.6)
    for i, (k, v) in enumerate(L):
        ax.text(v[0] + 25, i, f"{int(R(v[0], 0)):,}人" + (f"（{int(R(out['cases'][k]['more_than_limit5'][0], 0)):+,}人）" if i else ""), va="center", fontsize=10.5)
    ax.set_yticks(range(len(L))); ax.set_yticklabels([k for k, _ in L]); ax.invert_yaxis(); ax.set_xlim(0, 3500); ax.set_xticks(range(0, 3001, 500)); ax.set_xlabel("何か1つでも買えた人（人、3,000人のうち、500回の平均）"); ax.set_title("1個と5個の順を逆にしても、買えた人は初めから5個より増える"); save(fig, "a2911_cases.png", SRC + "。上限は1つの品につき1人の個数")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
