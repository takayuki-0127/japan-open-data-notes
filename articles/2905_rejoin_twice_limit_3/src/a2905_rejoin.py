"""2905 上限を超えて欲しい人が2回並び直すと、上限3個の効き目は何割消えるのか？（物販の個数制限）

共通の場（乱数の種 2901）の500回の催しを使う。上限は1つの品につき1人3個。
3個を超えて欲しい品がある人は、買ったあと、もとの番号で300人ぶん後ろに入り直し、足りない分をまた3個まで買う。これを2回まで。
効き目＝上限なしから上限3個にして増えた「買えた人」の数。消えた割合＝並び直しで減った人÷効き目。
並び直す場所（0〜3,000人ぶん後ろ）と回数を変えた値も同じ催しで数える。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, buy, sell, got_any, got_all, mean_band, ratio_band, q_inv, round_half_up, field_check, rounded, FIELD_EXPECTED,
                    STOCK, PEOPLE, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空の催しの物販（乱数の種 2901、催し500回）"
BEHINDS = (0, 50, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000)
VARIANTS = (("多く欲しい人が5%", dict(heavy_p=.05)), ("多く欲しい人が20%", dict(heavy_p=.2)),
            ("多く欲しい人が5個", dict(heavy_qty=5)), ("多く欲しい人が12個", dict(heavy_qty=12)))


def rejoin(want, limit, times, behind=300):
    """上限を超えて欲しい人が、もとの番号で behind 人ぶん後ろに times 回まで並び直す。返り値：買えた数の合計［回×人×品］"""
    N = want.shape[1]; w = want.astype(np.int16)
    ask = np.concatenate([np.clip(w - limit * v, 0, limit) for v in range(times + 1)], 1).astype(np.uint8)
    key = np.concatenate([np.arange(N) + v * behind + (.5 if v else 0) + v * .1 for v in range(times + 1)])
    o = np.argsort(key, kind="stable"); g = np.empty_like(ask); g[:, o] = sell(ask[:, o])
    return sum(g[:, v * N:(v + 1) * N] for v in range(times + 1))


def rejoin_one_by_one(want, limit, times, behind):
    """別の作り：1回の催しを、列に出てくる順に1人ずつ進める"""
    line = sorted((n + v * behind + (.5 if v else 0) + .1 * v, v, n) for n in range(len(want)) for v in range(times + 1))
    left = [int(x) for x in STOCK]; got = np.zeros(want.shape, int)
    for _, _, n in line:
        for i in np.flatnonzero(want[n]):
            b = min(int(want[n, i]) - got[n, i], limit, left[i]) if left[i] else 0
            got[n, i] += b; left[i] -= b
    return got


def band(t, k=1.0):
    return {"mean": k * t[0], "lo": k * t[1], "hi": k * t[2]}


def people(g):
    return got_any(g).sum(1).astype(float)


def lost(none, lim, x):
    """買えた人・減り・消えた割合（%）"""
    return {"buyers": band(mean_band(x)), "drop": band(mean_band(lim - x)), "lost_pct": band(ratio_band(lim - x, lim - none), 100)}


def hu(v, nd=2):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); W = F["want"]; del F["rank"]
    g0, g3 = buy(W), buy(W, 3); none, lim = people(g0), people(g3); over = (W > 3).any(2)

    # ---- 主な値 ----
    r2 = rejoin(W, 3, 2); x2 = people(r2); r1 = rejoin(W, 3, 1); x1 = people(r1)
    main_ = {"none": band(mean_band(none)), "limit3": band(mean_band(lim)), "effect": band(mean_band(lim - none)),
             "rejoin2": lost(none, lim, x2), "rejoin1": lost(none, lim, x1), "over3_people_pct": band(mean_band(over.mean(1)), 100),
             "lost_pct_one_event_q10_q90": [float(100 * v) for v in q_inv((lim - x2) / (lim - none), [.1, .9])],
             "effect_one_event_q10_q90": [float(v) for v in q_inv(lim - none, [.1, .9])]}
    for name, m in (("over3", over), ("not_over3", ~over)):          # だれが買えなくなったか
        main_["drop_" + name] = band(mean_band((got_any(g3) & m).sum(1) - (got_any(r2) & m).sum(1).astype(float)))
    main_["all_none"], main_["all_limit3"], main_["all_rejoin2"] = (band(mean_band(got_all(W, g).sum(1))) for g in (g0, g3, r2))
    out["main"] = main_

    # ---- 並び直す場所と回数 ----
    rows = []
    for d in BEHINDS:
        for times in (1, 2):
            x = x2 if (d, times) == (300, 2) else x1 if (d, times) == (300, 1) else people(rejoin(W, 3, times, d))
            v = lost(none, lim, x)
            rows.append({"behind": d, "times": times, "buyers": v["buyers"]["mean"], "drop": v["drop"]["mean"], "drop_lo": v["drop"]["lo"],
                         "drop_hi": v["drop"]["hi"], "lost_pct": v["lost_pct"]["mean"], "lost_lo": v["lost_pct"]["lo"], "lost_hi": v["lost_pct"]["hi"]})
    out["by_place"] = rows
    out["place0_equals_no_limit"] = bool((rejoin(W, 3, 2, 0) == g0).all())     # 作りどおり
    out["place3000_buyers_equal_limit3"] = bool((got_any(rejoin(W, 3, 2, PEOPLE)) == got_any(g3)).all())

    # ---- 上限1個、多く欲しい人の割合と数 ----
    l1 = people(buy(W, 1)); out["limit1_rejoin2"] = {"limit1": band(mean_band(l1)), **lost(none, l1, people(rejoin(W, 1, 2)))}
    seg = {n: got_any(g).reshape(len(W), 30, 100).mean((0, 2)) * 100 for n, g in (("none", g0), ("limit3", g3), ("rejoin2", r2))}

    # ---- 別の作りとの照らし合わせ（最初の3回） ----
    out["one_by_one_check"] = {f"behind{d}_times{t}": bool(all((rejoin_one_by_one(W[r], 3, t, d) == rejoin(W[:3], 3, t, d)[r]).all() for r in range(3)))
                               for d, t in ((300, 2), (300, 1), (1000, 2))}
    del g0, g3, r1, r2, F, W, over
    out["variants_200runs"] = []
    for name, v in VARIANTS:
        w = make_field(2901, 200, **v)["want"]; a, b = people(buy(w)), people(buy(w, 3))
        out["variants_200runs"].append({"variant": name, "effect": band(mean_band(b - a)), **lost(a, b, people(rejoin(w, 3, 2)))})

    # ---- 書き出し ----
    json.dump(out, open(RES / "a2905_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(RES / "by_place.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows: f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    with open(DATA / "runs_buyers.csv", "w", encoding="utf-8") as f:
        f.write("run,none,limit3,rejoin1_300,rejoin2_300\n")
        for r in range(len(none)): f.write(f"{r + 1},{none[r]:.0f},{lim[r]:.0f},{x1[r]:.0f},{x2[r]:.0f}\n")
    with open(DATA / "bought_by_place_in_line.csv", "w", encoding="utf-8") as f:
        f.write("from,to,none_pct,limit3_pct,rejoin2_pct\n")
        for k in range(30): f.write(f"{100 * k + 1},{100 * k + 100}," + ",".join(f"{seg[n][k]:.6f}" for n in seg) + "\n")

    # ---- 図1：買えた人の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); m = [none.mean(), lim.mean(), x1.mean(), x2.mean()]
    ax.bar(range(4), m, color=[GRAY, BLUE, LIGHT, ORANGE], width=.58)
    for i, v in enumerate(m): ax.text(i, v + 35, f"{hu(v, 1)}人", ha="center", fontsize=10)
    ax.axhline(m[0], color=GRAY, lw=1, ls="--"); ax.set_ylim(0, 2900)
    ax.set_xticks(range(4)); ax.set_xticklabels(["上限なし", "上限3個\n（並び直しなし）", "上限3個\n（1回並び直す）", "上限3個\n（2回並び直す）"])
    ax.set_ylabel("何か1つでも買えた人（3,000人のうち）"); ax.set_title("300人ぶん後ろに並び直すと、買えた人の数は上限なしに近づく")
    save(fig, "a2905_buyers.png", SRC + "。300人ぶん後ろに入り直すと置いた。500回の平均。上限は1つの品につき1人の個数", y=-.03)

    # ---- 図2：並び直す場所と消えた割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for times, c in ((2, ORANGE), (1, BLUE)):
        s = [r for r in rows if r["times"] == times]
        ax.plot([r["behind"] for r in s], [r["lost_pct"] for r in s], "o-", color=c, ms=5, label=f"{times}回並び直す")
        for r in s:
            if times == 2 and r["behind"] in (100, 300, 600, 1000, 2000):
                ax.annotate(f"{hu(r['lost_pct'], 1)}%", (r["behind"], r["lost_pct"]), xytext=(8, 6), textcoords="offset points", fontsize=9)
    ax.set_ylim(0, 107); ax.set_xlim(-60, 3100); ax.set_xlabel("何人ぶん後ろに入り直すか（1回ごと）"); ax.set_ylabel("上限3個の効き目が消えた割合（%）")
    ax.legend(frameon=False); ax.set_title("後ろに入り直すほど、消える割合は小さい")
    save(fig, "a2905_by_place.png", SRC + "。500回の催しをまとめた比。上限は1つの品につき1人の個数")

    # ---- 図3：列のどこの人が買えなくなるか ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(30) * 100 + 50
    for n, c, l in (("limit3", BLUE, "上限3個（並び直しなし）"), ("rejoin2", ORANGE, "上限3個（2回並び直す）"), ("none", GRAY, "上限なし")):
        ax.plot(x, seg[n], color=c, lw=2, label=l)
    ax.set_ylim(0, 105); ax.set_xlim(0, 3000); ax.set_xlabel("初めに並んだ列の番号（100人ごと）"); ax.set_ylabel("何か1つでも買えた人の割合（%）")
    ax.legend(frameon=False, loc="lower left"); ax.set_title("差が大きいのは、列の後ろのほう")
    save(fig, "a2905_by_position.png", SRC + "。300人ぶん後ろに入り直すと置いた。500回の平均。上限は1つの品につき1人の個数")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
