"""2902 1つの品につき1人5個までを1個までにしたときの、買えた人とそろえて買えた人（物販の個数制限）"""
import json, time
from common import *

NO = 2902
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
VAR = {"多く欲しい人が5%": dict(heavy_p=.05), "多く欲しい人が20%": dict(heavy_p=.2), "多く欲しい人の数が5個": dict(heavy_qty=5), "多く欲しい人の数が12個": dict(heavy_qty=12)}


def band(t, k=1):
    """[平均, 下, 上] を k 倍して小数4桁に四捨五入"""
    return [round_half_up(k * z, 4) for z in t]


def mb(v, k=1):
    return band(mean_band(v), k)


def swing(v, k=1):
    """1回の催しの10%点と90%点"""
    return [round_half_up(k * float(z), 4) for z in q_inv(np.asarray(v, float), [.1, .9])]


def count(b):
    """催しごとの人数"""
    return b.sum(1).astype(float)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(out, t0):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1)); print("秒", round(time.time() - t0, 1))


def by_hand(W, L):
    """素朴な作り：1人ずつ、1品ずつ渡す。（買えた人, そろえて買えた人）"""
    left = [int(x) for x in STOCK]; p = q = 0
    for w in W:
        g = []
        for i in range(10):
            b = min(int(w[i]), L, left[i]); left[i] -= b; g.append(b)
        p += any(g); q += g == [int(x) for x in w]
    return p, q


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); W = F["want"]; Ls = {"none": None, "5": 5, "3": 3, "2": 2, "1": 1}; A, C, by = {}, {}, {}
    for k, L in Ls.items():
        g = buy(W, L); A[k], C[k] = got_any(g), got_all(W, g); s = sold_out_at(g)
        by[k] = {"bought": mb(count(A[k])), "complete": mb(count(C[k])), "units": mb(g.sum((1, 2), dtype=float)), "sold_out_items": mb((s > 0).sum(1))}
    out["by_limit"] = by; n = {k: count(v) for k, v in A.items()}; c = {k: count(v) for k, v in C.items()}
    out["main"] = {"runs": RUNS, "bought_5": by["5"]["bought"], "bought_1": by["1"]["bought"], "bought_more": mb(n["1"] - n["5"]), "bought_more_one_run_10_90": swing(n["1"] - n["5"]),
                   "complete_5": by["5"]["complete"], "complete_1": by["1"]["complete"], "complete_fewer": mb(c["5"] - c["1"]), "complete_fewer_one_run_10_90": swing(c["5"] - c["1"]),
                   "bought_5_but_not_1": int((A["5"] & ~A["1"]).sum()), "runs_bought_more": int((n["1"] > n["5"]).sum()), "runs_complete_fewer": int((c["1"] < c["5"]).sum())}
    out["steps"] = {f"{p}_to_{q}": {"bought": mb(n[q] - n[p]), "complete": mb(c[q] - c[p])} for p, q in (("none", "5"), ("5", "3"), ("3", "2"), ("2", "1"))}
    one = W.max(2) == 1
    out["inside"] = {"people_wanting_1_each": mb(count(one)), "their_complete_5": mb(count(C["5"] & one)), "their_complete_1": mb(count(C["1"] & one)), "their_change": mb(count(C["1"] & one) - count(C["5"] & one)),
                     "people_wanting_2_or_more_of_some": mb(count(~one)), "others_complete_5": mb(count(C["5"] & ~one)), "others_complete_1": mb(count(C["1"] & ~one)), "others_change": mb(count(C["1"] & ~one) - count(C["5"] & ~one))}
    same = all(by_hand(W[r], L) == (int(n[k][r]), int(c[k][r])) for r in range(3) for k, L in (("5", 5), ("1", 1))); out["by_hand_same_runs"] = {"runs": 3, "same": same}; assert same
    rows = []; pos = lambda b: b.reshape(RUNS, 30, 100).mean(2)
    for k in range(30):
        rows.append({"from": 100 * k + 1, "to": 100 * k + 100, **{f"{nm}_limit{L}_%": mb(pos(X[L])[:, k], 100)[0] for nm, X in (("bought", A), ("complete", C)) for L in ("5", "1")}})
    write_csv(DATA / "by_100.csv", rows)
    write_csv(RES / "by_limit.csv", [{"limit": k, **{f"{m}{z}": x for m, t in v.items() for z, x in zip(("", "_lo", "_hi"), t)}} for k, v in by.items()])
    out["by_1000"] = {f"{1000 * k + 1}-{1000 * k + 1000}": {"bought_more": mb(count((A["1"])[:, 1000 * k:1000 * k + 1000]) - count(A["5"][:, 1000 * k:1000 * k + 1000])), "complete_change": mb(count(C["1"][:, 1000 * k:1000 * k + 1000]) - count(C["5"][:, 1000 * k:1000 * k + 1000]))} for k in range(3)}
    del F; out["variants"] = {"runs": 200}
    for k, v in VAR.items():
        X = make_field(2901, 200, **v)["want"]; g, h = buy(X, 5), buy(X, 1)
        out["variants"][k] = {"bought_more": mb(count(got_any(h)) - count(got_any(g))), "complete_fewer": mb(count(got_all(X, g)) - count(got_all(X, h)))}

    # 図1
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); ks = list(Ls); x = np.arange(5)
    for nm, col, t, dy in (("bought", BLUE, "何か1つでも買えた人", 70), ("complete", GREEN, "そろえて買えた人", 70)):
        v = [by[k][nm][0] for k in ks]; ax.plot(x, v, "o-", color=col, lw=2.2); ax.text(4.15, v[-1], t, color=col, va="center", fontsize=10.5)
        for i, z in enumerate(v):
            ax.text(i, z + dy, f"{round_half_up(z, 1):,}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xlim(-.4, 5.6); ax.set_ylim(0, 3100); ax.set_xticks(x); ax.set_xticklabels(["上限なし", "5個まで", "3個まで", "2個まで", "1個まで"]); ax.set_ylabel("人数（1回3,000人のうち）")
    ax.set_title("買えた人は増え続け、そろえて買えた人は3個までがいちばん多い"); save(fig, "a2902_by_limit.png", SRC + "。500回の平均。上限は1つの品につき1人の個数")

    # 図2
    i = out["inside"]; fig, ax = plt.subplots(figsize=(8.8, 3.9)); v = [out["main"]["bought_more"][0], -out["main"]["complete_fewer"][0], i["their_change"][0], i["others_change"][0]]
    y = [3.4, 2.2, 1.2, .2]; ax.barh(y, v, color=[BLUE, GREEN, "#8fd0b4", "#8fd0b4"], height=.62); ax.axvline(0, color=INK, lw=1)
    for yy, z in zip(y, v):
        ax.text(z + (12 if z > 0 else -12), yy, f"{'+' if z > 0 else '−'}{abs(round_half_up(z, 1))}人", va="center", ha="left" if z > 0 else "right", fontsize=10.5)
    ax.set_yticks(y); ax.set_yticklabels(["買えた人", "そろえて買えた人", "うち どの品も1個でよい人", "うち 2個以上欲しい品がある人"]); ax.set_xlim(-800, 800); ax.tick_params(axis="y", length=0); ax.set_xlabel("5個までから1個までにしたときの増減（1回の平均、人）")
    ax.set_title("そろえて買えた人の減りは、増えた人と減った人の差し引き"); save(fig, "a2902_change_inside.png", SRC + "。500回の平均。上限は1つの品につき1人の個数")

    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), sharey=True); xx = [r["from"] + 49.5 for r in rows]
    for ax, nm, t in zip(axes, ("bought", "complete"), ("何か1つでも買えた人", "そろえて買えた人")):
        for L, col in (("5", ORANGE), ("1", BLUE)):
            ax.plot(xx, [r[f"{nm}_limit{L}_%"] for r in rows], color=col, lw=2.2, label=f"{L}個まで")
        ax.set_title(t, fontsize=12); ax.set_xlim(0, 3000); ax.set_ylim(0, 103); ax.set_xlabel("列の番号（100人ごと）")
    axes[0].set_ylabel("割合（%）"); axes[0].legend(frameon=False, loc="lower left"); fig.suptitle("1個までにすると、後ろの人は何か買いやすくなり、前の人はそろえにくくなる", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a2902_by_position.png", SRC + "。500回の平均。上限は1つの品につき1人の個数"); finish(out, t0)


if __name__ == "__main__":
    main()
