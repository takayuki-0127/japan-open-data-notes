"""2910 欲しい品が売り切れていたら別の品を1つ買う人がいるときの、売り切れる品の数と番号（物販の個数制限）"""
import json, time
from common import *

NO = 2910
SRC = f"出典：作成者が置いた架空の催し（記事{NO}、乱数の種 2901・2910）"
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


def share_band(k, n, z=1.96):
    """割合 k÷n の95%の幅（端の割合でも0〜100%からはみ出さない形）、％"""
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [R(100 * p), R(100 * (c - h)), R(100 * (c + h))]


def substitute(F, limit, flag):
    """欲しい品のどれかが1個も買えなかった人のうち flag の人は、残っている別の品のうち次に欲しい順の品を1つ買う（1人1回）。
    返り値：自分の欲しい品で買えた数、別の品で買えた数［回×人×品］"""
    W, K = F["want"], F["rank"]; n_run, N, M = W.shape; ask = np.minimum(W, limit); left = np.tile(STOCK.astype(np.int32), (n_run, 1))
    own, sub = np.zeros_like(W), np.zeros_like(W); r = np.arange(n_run)
    for n in range(N):
        b = np.minimum(ask[:, n], left); own[:, n] = b; left -= b
        miss = ((W[:, n] > 0) & (b == 0)).any(1) & flag[:, n]
        if miss.any():
            k = np.where((W[:, n] == 0) & (left > 0), K[:, n], 99); i = k.argmin(1); ok = miss & (k[r, i] < 99)
            sub[r[ok], n, i[ok]] = 1; left[r[ok], i[ok]] -= 1
    return own, sub


def walk(want, rank, limit, flag):
    """別の作り：1回の催しを、1人ずつ・1品ずつ素朴に渡す"""
    left = [int(x) for x in STOCK]; own, sub = np.zeros(want.shape, int), np.zeros(want.shape, int)
    for n in range(len(want)):
        missed = False
        for i in range(10):
            w = int(want[n, i])
            if w:
                b = min(w, limit, left[i]); own[n, i] = b; left[i] -= b; missed = missed or b == 0
        if missed and flag[n]:
            for i in sorted(range(10), key=lambda i: rank[n, i]):
                if want[n, i] == 0 and left[i] > 0:
                    sub[n, i] = 1; left[i] -= 1; break
    return own, sub


def compare(F, base, limit, p, u):
    own, sub = substitute(F, limit, u < p); g = own + sub; x, y = sold_out_at(base), sold_out_at(g); n = len(x); cnt = lambda s: (s > 0).sum(1).astype(float); m = lambda z: z.sum(1).astype(float)
    items = []
    for i in range(10):
        ok = (x[:, i] > 0) & (y[:, i] > 0); q = ok.sum() > 1
        items.append({"item": "品" + ITEMS[i], "stock": int(STOCK[i]), "soldout_runs_before": int((x[:, i] > 0).sum()), "soldout_runs_after": int((y[:, i] > 0).sum()), "runs_both": int(ok.sum()),
                      "number_before": R(x[ok, i].mean()) if q else None, "number_after": R(y[ok, i].mean()) if q else None, **dict(zip(("earlier", "earlier_low", "earlier_high"), band(mean_band((x - y)[ok, i])) if q else [None] * 3))})
    out = {"soldout_items_before": band(mean_band(cnt(x))), "soldout_items_after": band(mean_band(cnt(y))), "soldout_items_more": band(mean_band(cnt(y) - cnt(x))),
           "runs_all_10_soldout_before_after": [int((cnt(x) == 10).sum()), int((cnt(y) == 10).sum())],
           "bought_other_people": band(mean_band(m(sub.any(2)))), "any_more_people": band(mean_band(m(got_any(g)) - m(got_any(base)))), "own_any_more_people": band(mean_band(m(got_any(own)) - m(got_any(base)))),
           "any_people_before_after": [R(m(got_any(base)).mean()), R(m(got_any(g)).mean())], "A_soldout_first_runs": int((np.where(x > 0, x, 9999).argmin(1) == 0).sum()), "A_number_same_runs": int((x[:, 0] == y[:, 0]).sum()),
           "runs": n, "items": items}
    return out, y, sub


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); W = F["want"]; u = np.random.default_rng([NO, 4]).random(F["kinds"].shape)
    b3, b5 = buy(W, 3), buy(W, 5); chk = []
    for r in range(3):
        o, s = substitute({k: F[k][r:r + 1] for k in ("want", "rank")}, 3, u[r:r + 1] < .3); o2, s2 = walk(W[r], F["rank"][r], 3, u[r] < .3); chk.append(bool((o[0] == o2).all() and (s[0] == s2).all()))
    o, s = substitute({k: F[k][:3] for k in ("want", "rank")}, 3, np.zeros((3, PEOPLE), bool))
    out["checks"] = {"walk_one_by_one_same_3_runs": all(chk), "zero_share_equals_plain_limit3": bool((o == b3[:3]).all() and not s.any())}; assert all(out["checks"].values())

    main3, y3, sub = compare(F, b3, 3, .3, u); out["main_limit3_share30%"] = main3
    x3 = sold_out_at(b3); out["I_J_soldout_runs_%"] = {z: {"before": share_band(int((x3[:, i] > 0).sum()), RUNS), "after": share_band(int((y3[:, i] > 0).sum()), RUNS)} for z, i in (("I", 8), ("J", 9))}
    out["missing_some_item_people_without_substitute"] = band(mean_band(((W > 0) & (b3 == 0)).any(2).sum(1)))
    to = sub.sum(1).mean(0); out["other_item_units_by_item"] = {"品" + ITEMS[i]: R(to[i]) for i in range(10)}
    write_csv(RES / "by_item_limit3_share30.csv", [{**r, "other_item_units": R(to[i])} for i, r in enumerate(main3["items"])])
    out["limit3_share10%"] = compare(F, b3, 3, .1, u)[0]; out["limit3_share60%"] = compare(F, b3, 3, .6, u)[0]; out["limit5_share30%"] = compare(F, b5, 5, .3, u)[0]
    rows = []
    for name in ("limit3_share10%", "main_limit3_share30%", "limit3_share60%", "limit5_share30%"):
        c = out[name]; H = c["items"][7]; rows.append({"case": name.replace("main_", ""), "soldout_before": c["soldout_items_before"][0], "soldout_after": c["soldout_items_after"][0], **dict(zip(("more", "more_low", "more_high"), c["soldout_items_more"])),
                     **dict(zip(("H_earlier", "H_low", "H_high"), (H["earlier"], H["earlier_low"], H["earlier_high"]))), "bought_other_people": c["bought_other_people"][0]})
    write_csv(RES / "robust.csv", rows)
    write_csv(DATA / "runs_soldout_items.csv", [{"run": r + 1, "before": int((x3[r] > 0).sum()), "after": int((y3[r] > 0).sum()), "H_before": int(x3[r, 7]), "H_after": int(y3[r, 7])} for r in range(RUNS)])
    rem = {}
    for s in (290101, 290102, 290103):
        G = make_field(s); c = compare(G, buy(G["want"], 3), 3, .3, u)[0]; rem[str(s)] = {k: c[k] for k in ("soldout_items_before", "soldout_items_after", "soldout_items_more")} | {"H_earlier": [c["items"][7][k] for k in ("earlier", "earlier_low", "earlier_high")]}; del G
    out["remade_fields"] = rem; dump(out); it = main3["items"]

    # 図1：番号の早まり（品A〜H）
    fig, ax = plt.subplots(figsize=(9, 4.4)); e = [r["earlier"] for r in it[:8]]
    ax.bar(range(8), e, color=BLUE, width=.62); ax.errorbar(range(8), e, [[r["earlier"] - r["earlier_low"] for r in it[:8]], [r["earlier_high"] - r["earlier"] for r in it[:8]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, r in enumerate(it[:8]):
        ax.text(i, r["earlier_high"] + 2, f"{R(r['earlier'], 1):g}", ha="center", fontsize=10.5)
    ax.set_xticks(range(8)); ax.set_xticklabels([f"{r['item']}\n{int(R(r['number_before'], 0)):,}\n→{int(R(r['number_after'], 0)):,}番目" for r in it[:8]], fontsize=9.5); ax.set_ylim(0, 142); ax.set_ylabel("売り切れる番号の早まり（人ぶん）")
    ax.set_title("別の品を買う人が3割いると、後に売り切れる品ほど大きく早まる（上限3個）"); save(fig, "a2910_earlier_by_item.png", SRC + "。上限は1つの品につき1人の個数。縦の線は500回の平均の幅", y=-.03)

    # 図2：売り切れる品の数の内わけ
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); a, b = (x3 > 0).sum(1), (y3 > 0).sum(1); ks = range(min(a.min(), b.min()), 11)
    for d, v, c, t in ((-.2, a, LIGHT, "別の品を買う人なし"), (.2, b, BLUE, "3割が別の品を買う")):
        h = [int((v == k).sum()) for k in ks]; ax.bar([k + d for k in ks], h, .38, color=c, label=t)
        for k, z in zip(ks, h):
            ax.text(k + d, z + 6, str(z), ha="center", fontsize=10)
    ax.set_xticks(list(ks)); ax.set_xticklabels([f"{k}種" for k in ks]); ax.set_ylim(0, 480); ax.set_xlabel("売り切れた品の数"); ax.set_ylabel("催しの回数（500回のうち）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"売り切れる品は平均{R(a.mean(), 2)}種から{R(b.mean(), 2)}種へ（上限3個）"); save(fig, "a2910_soldout_items.png", SRC + "。上限は1つの品につき1人の個数")

    # 図3：何か買えた人と、自分の欲しい品が買えた人
    fig, ax = plt.subplots(figsize=(8.8, 3.9)); names = ["1割が別の品を買う", "3割が別の品を買う", "6割が別の品を買う"]; cs = [out["limit3_share10%"], main3, out["limit3_share60%"]]
    for d, k, c, t in ((-.19, "any_more_people", BLUE, "何か1つでも買えた人"), (.19, "own_any_more_people", ORANGE, "自分の欲しい品を1つでも買えた人")):
        for i, z in enumerate(cs):
            m, lo, hi = z[k]; ax.barh(i + d, m, .34, color=c, label=t if i == 0 else None); ax.errorbar(m, i + d, xerr=[[m - lo], [hi - m]], color=INK, elinewidth=1, capsize=3); ax.text(hi + 4 if m > 0 else lo - 4, i + d, f"{R(m, 1):+g}人", va="center", ha="left" if m > 0 else "right", fontsize=10)
    ax.axvline(0, color=INK, lw=.9); ax.set_yticks(range(3)); ax.set_yticklabels(names); ax.invert_yaxis(); lo = min(z["own_any_more_people"][1] for z in cs); hi = max(z["any_more_people"][2] for z in cs); ax.set_xlim(lo - 45, hi + 45)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2); ax.set_xlabel("別の品を買う人がいないときとの差（人、1回の平均）"); ax.set_title("何か買えた人は増えるが、自分の欲しい品を買えた人は減る（上限3個）"); save(fig, "a2910_people_change.png", SRC + "。上限は1つの品につき1人の個数", y=-.15)
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
