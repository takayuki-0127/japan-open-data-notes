"""2968 扉が10の面で全部の開け方を調べると、調べる順の数はいくつになり、同じ部屋のつながりになる順をまとめるといくつに減るのか？（鍵と扉）

共通の場の扉と鍵だけを10ずつに増やした面（場の種2961、40,000枚）で、終わるまでの開ける順の数と、
開けた扉の組み合わせが同じ順をまとめた数を、1枚ごとに数える。種を変えて作り直した3つの場でも数える。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_levels, solve, usable, field_check, rounded, FIELD_EXPECTED, mean_band, sum_ratio_band, q_inv,
                    RES, DATA, save, C_SAFE, C_NOSOL, C_FORMULA, INK)

C_ORDER, C_MERGED = C_NOSOL, C_SAFE        # 順の数・まとめた数の色（着けない面・詰まない面の意味ではない）
SRC = "出典：作成者が置いた架空のデータ（記事2968）。架空の面（乱数の種 2961）"

M = 40_000                     # 確かめで作る面の数
SEEDS = (296101, 296102, 296103)


def pc(b):
    """割合の［値, 下, 上］を%にする"""
    return [float(x) * 100 for x in b]


def wcsv(path, rows):
    """行の並びを csv に書く。［値, 下, 上］は3つの列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, (list, tuple)):
                d.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]})
            else:
                d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in d.values()) + "\n")


def check_field():
    got = field_check(); r = rounded(got)
    print("field_check", r == FIELD_EXPECTED, flush=True)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": r == FIELD_EXPECTED}


def one_by_one(L, i):
    """別の作り：まとめずに、開ける順を1つずつ最後までたどって数える。
    返り値：順の数、開けた扉の組み合わせの数、組み合わせが同じなのに着いた部屋か手持ちの鍵の数が違った回数"""
    par = L["parent"][i].tolist(); child = L["child"][i].tolist(); ex = int(L["exit"][i]); near = {r: [] for r in range(len(par))}
    for r in range(1, len(par)):
        dr = r if r in child else 0; near[par[r]].append((r, dr)); near[r].append((par[r], dr))
    key = [0] * len(par)
    for r in L["kroom"][i].tolist():
        key[r] += 1
    first, count = {}, [0, 0]

    def go(opened, old):
        seen, todo, front = set(old), list(old), set()
        while todo:
            x = todo.pop()
            for y, dr in near[x]:
                if dr and dr not in opened:
                    front.add(dr)
                elif y not in seen:
                    seen.add(y); todo.append(y)
        held = sum(key[r] for r in seen) - len(opened); now = (frozenset(seen), held)
        count[1] += first.setdefault(opened, now) != now
        can = [r for r in front if (par[r] in seen) != (r in seen)]
        if ex in seen or held == 0 or not can:
            count[0] += 1; return
        for r in can:
            go(opened | {r}, seen)

    go(frozenset(), {0}); return count[0], len(first), count[1]


def measure(**k):
    L = make_levels(**k); R = solve(L, play=False, count=True); u = usable(L, R); return L, R, u


def most_orders(D):
    """式：扉 D 枚がどれも初めから開けられ、うち1枚の向こうに出口があるときの順の数（ほかの扉を k 枚並べてから出口の扉を開ける。k＝0〜D−1 で足す）"""
    return sum(math.perm(D - 1, k) for k in range(D))


def summary(R, u):
    o, s = R["orders"][u], R["states"][u]; top = np.sort(o)[::-1]; k = len(o) // 10
    return {"levels": int(u.sum()), "orders_mean": list(mean_band(o)), "orders_median": int(q_inv(o, .5)), "orders_q10": int(q_inv(o, .1)),
            "orders_q90": int(q_inv(o, .9)), "orders_max": int(o.max()), "merged_mean": list(mean_band(s)), "merged_median": int(q_inv(s, .5)),
            "merged_q10": int(q_inv(s, .1)), "merged_q90": int(q_inv(s, .9)), "merged_max": int(s.max()), "ratio_of_means": list(sum_ratio_band(o, s)),
            "ratio_median": float(q_inv(o / s, .5)), "ratio_q10": float(q_inv(o / s, .1)), "ratio_q90": float(q_inv(o / s, .9)),
            "ratio_of_medians": float(q_inv(o, .5) / q_inv(s, .5)), "merged_more": pc(mean_band(s > o)), "over_mean": pc(mean_band(o > o.mean())),
            "top_tenth_share_orders": float(top[:k].sum() / o.sum()) * 100, "top_tenth_share_merged": float(np.sort(s)[::-1][:k].sum() / s.sum()) * 100}


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    L, R, u = measure(n=M, doors=10, keys=10); m = summary(R, u); nodoor = L["xreg"] == 0; o, s = R["orders"][u], R["states"][u]
    m["made"] = {"levels": M, "nodoor": float(nodoor.mean()) * 100, "nosol": float((~nodoor & ~R["ok"]).mean()) * 100, "use": float(u.mean()) * 100}
    k = len(o) // 1000; g = o[:k * 1000].reshape(k, 1000); gs = s[:k * 1000].reshape(k, 1000)
    m["by_1000_levels"] = {"groups": k, "orders_mean_q10": float(q_inv(g.mean(1), .1)), "orders_mean_q90": float(q_inv(g.mean(1), .9)),
                           "orders_median_q10": int(q_inv(np.quantile(g, .5, axis=1, method="inverted_cdf"), .1)),
                           "orders_median_q90": int(q_inv(np.quantile(g, .5, axis=1, method="inverted_cdf"), .9)),
                           "merged_mean_q10": float(q_inv(gs.mean(1), .1)), "merged_mean_q90": float(q_inv(gs.mean(1), .9))}
    m["formula"] = {"orders": math.factorial(10), "orders_stop_at_exit": most_orders(10), "merged": 2 ** 10, "orders_over_mean": math.factorial(10) / o.mean(), "merged_over_mean": 1024 / s.mean()}
    out["main"] = m; print("main", round(time.time() - t0, 1), flush=True)
    edge = np.arange(0, 6.01, .25); ho, _ = np.histogram(np.log10(o), edge); hs, _ = np.histogram(np.log10(s), edge)
    hist = [{"from_log10": float(a), "to_log10": float(b), "orders_levels": int(x), "merged_levels": int(y)} for a, b, x, y in zip(edge[:-1], edge[1:], ho, hs)]
    wcsv(DATA / "histogram_log10.csv", hist)

    # 別の作り：まとめずに1つずつたどる（順が5,000以下の面を、はじめから40枚）
    pick = np.nonzero(u & (R["orders"] <= 5000))[0][:40]; bad = diff = total = 0
    for i in pick:
        a = one_by_one(L, i); bad += not (a[0] == R["orders"][i] and a[1] == R["states"][i]); diff += a[2]; total += a[0]
    out["other_way"] = {"levels": len(pick), "orders_followed": total, "mismatch": bad, "same_doors_but_different": diff}
    print("別の作り", out["other_way"], round(time.time() - t0, 1), flush=True); del L, R

    doors = []
    for D in (5, 6, 8):
        L, R, w = measure(n=M, doors=D, keys=D); doors.append({"doors": D, "formula_orders": math.factorial(D), "formula_stop_at_exit": most_orders(D), "formula_merged": 2 ** D, **summary(R, w)})
    doors.append({"doors": 10, "formula_orders": math.factorial(10), "formula_stop_at_exit": most_orders(10), "formula_merged": 1024, **{a: b for a, b in m.items() if a not in ("made", "by_1000_levels", "formula")}})
    out["by_doors"] = doors; wcsv(RES / "by_doors.csv", doors); print("扉の数", round(time.time() - t0, 1), flush=True)
    var = []
    for nm, kw in {"鍵12本": dict(keys=12), "鍵を手前に置く決まり": dict(keys=10, place="front")}.items():
        L, R, w = measure(n=M, doors=10, **kw); var.append({"setting": nm, **summary(R, w)}); print(nm, round(time.time() - t0, 1), flush=True)
    out["variants"] = var; wcsv(RES / "variants.csv", var)
    sd = []
    for q in SEEDS:
        for D in (5, 6, 8, 10):
            L, R, w = measure(n=M, doors=D, keys=D, seed=q); sd.append({"seed": q, "doors": D, **summary(R, w)})
        print("種", q, round(time.time() - t0, 1), flush=True)
    out["seeds"] = sd; wcsv(RES / "seeds.csv", sd)
    with open(RES / "a2968_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    note = "色は数え方の違い（着けない面・詰まない面の色ではない）"
    # 図1：1枚ごとの数の広がり
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True); x = edge[:-1] + .125
    for ax, h, c, nm, mean, med in ((axes[0], ho, C_ORDER, "順の数（まとめない）", m["orders_mean"][0], m["orders_median"]), (axes[1], hs, C_MERGED, "まとめた数", m["merged_mean"][0], m["merged_median"])):
        y = h / len(o) * 100; ax.bar(x, y, width=.23, color=c, label=nm); ax.set_ylim(0, y.max() * 1.15)
        ax.axvline(np.log10(mean), color=INK, lw=1.4, label=f"平均 {mean:,.0f}"); ax.axvline(np.log10(med), color=INK, lw=1.4, ls=":", label=f"真ん中 {med:,}")
        ax.set_ylabel("面の割合（%）"); ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
        ax.legend(frameon=False, fontsize=9.5, loc="upper left" if ax is axes[0] else "upper right", title=note if ax is axes[0] else None, title_fontsize=8.5, alignment="left")
    axes[1].set_xticks(range(7)); axes[1].set_xticklabels(["1", "10", "100", "1,000", "1万", "10万", "100万"]); axes[1].set_xlabel("1枚の面を調べる数（目盛りは1つで10倍）")
    axes[0].set_title("扉10の面：順の数は平均が真ん中の2.4倍、まとめると平均と真ん中が近い", fontsize=12)
    fig.tight_layout(); save(fig, "a2968_spread.png", SRC + f"。面 {len(o):,}枚。扉10・鍵10、輪のない面")

    # 図2：扉の数と、2つの数の増え方
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); d = [r["doors"] for r in doors]
    ax.plot(d, [r["formula_orders"] for r in doors], color=C_FORMULA, ls="--", lw=1.3, label="式：扉を全部、好きな順に開けられるときの順の数")
    ax.plot(d, [r["orders_mean"][0] for r in doors], color=C_ORDER, marker="o", lw=2.2, label="順の数の平均"); ax.plot(d, [r["orders_median"] for r in doors], color=C_ORDER, marker="s", ls=":", lw=1.8, label="順の数の真ん中")
    ax.plot(d, [r["formula_merged"] for r in doors], color=C_FORMULA, ls="--", lw=1.3, marker="x", ms=5, label="式：扉の組み合わせの数（2を扉の数だけ掛ける）")
    ax.plot(d, [r["merged_mean"][0] for r in doors], color=C_MERGED, marker="o", lw=2.2, label="まとめた数の平均（真ん中もほぼ同じ所）")
    ax.set_yscale("log"); ax.set_ylim(5, 1e9); ax.set_yticks([10, 100, 1e3, 1e4, 1e5, 1e6]); ax.set_yticklabels(["10", "100", "1,000", "1万", "10万", "100万"]); ax.minorticks_off()
    for r in doors:
        if r["doors"] in (8, 10):
            ax.annotate(f"{r['orders_mean'][0]:,.0f}", (r["doors"], r["orders_mean"][0]), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=9)
            ax.annotate(f"{r['merged_mean'][0]:,.0f}", (r["doors"], r["merged_mean"][0]), xytext=(2, -15), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(d); ax.set_xlabel("扉の数（鍵も同じ数、部屋20）"); ax.set_ylabel("1枚の面を調べる数（1目盛りで10倍）"); ax.legend(frameon=False, fontsize=8.8, loc="upper left", title=note, title_fontsize=8.5, alignment="left")
    ax.set_title("扉が増えると、順の数はまとめた数よりずっと急に増える"); save(fig, "a2968_by_doors.png", SRC + "。輪のない面")

    # 図3：種を変えた場
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)); all4 = [("主な場", m)] + [(f"作り直し{j + 1}", r) for j, r in enumerate([r for r in sd if r["doors"] == 10])]
    for ax, a, c, nm, dg in ((axes[0], "orders", C_ORDER, "順の数", 0), (axes[1], "merged", C_MERGED, "まとめた数", 1)):
        for j, (_, r) in enumerate(all4):
            v, lo, hi = r[a + "_mean"]; w = r[a + "_median"]
            ax.bar(j - .19, v, width=.35, color=c, label=nm + "の平均" if j == 0 else None); ax.errorbar(j - .19, v, yerr=[[v - lo], [hi - v]], color=INK, lw=1, capsize=3)
            ax.bar(j + .19, w, width=.35, facecolor="white", edgecolor=c, hatch="///", lw=1.4, label=nm + "の真ん中" if j == 0 else None)
            ax.text(j - .19, hi * 1.015, f"{v:,.{dg}f}", ha="center", fontsize=8.5); ax.text(j + .19, w * 1.03, f"{w:,}", ha="center", fontsize=8.5)
        ax.set_xticks(range(len(all4))); ax.set_xticklabels([z[0] for z in all4], fontsize=9.5); ax.set_ylim(0, max(r[a + "_mean"][2] for _, r in all4) * 1.38)
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2, title=note, title_fontsize=8.5, alignment="left"); ax.set_title(nm, fontsize=12)
    axes[0].set_ylabel("1枚の面を調べる数")
    fig.tight_layout(); save(fig, "a2968_seeds.png", "出典：作成者が置いた架空のデータ（記事2968）。架空の面（乱数の種 2961・296101〜296103）。扉10・鍵10、輪のない面")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
