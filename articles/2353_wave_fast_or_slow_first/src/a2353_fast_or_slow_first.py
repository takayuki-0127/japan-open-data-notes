"""2353 速い組を先に出すのと遅い組を先に出すのとで、追い越しの数は何倍違うのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
3組・5分おき・人数を均等で、出る順だけを「速い組から」（基本）と「遅い組から」に変え、
追い越しの数（10区間の合計と区間ごとの内わけ）を同じ乱数で比べる。
追い越しを「同じ組の2人」と「別の組の2人」に分けて数える（この記事で足した数え方）。
確かめ：間隔10分、組の数2・6、場を作り直す（種235301〜235305）。
この場面は場面の乱数を使わない（場面の種2353は、場を作り直す確かめの種 2353×100＋k にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, simulate, inversions, paces, make_groups, field_check_rounded, q_inv, round_half_up, FIELD_EXPECTED, BASE,
                    KM, NARROW_KM, N, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2353
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画130の共通の場、乱数 seed 2349、200回）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def split_ot(T, g, groups):
    """区間ごとの追い越しを、同じ組の2人の入れかわり（within）と別の組の2人（between）に分ける"""
    within = np.zeros(KM, dtype=np.int64)
    for k in range(KM):
        if k == NARROW_KM:
            continue
        for j in range(groups):
            m = g == j
            within[k] += inversions(T[m, k], T[m, k + 1])
    return within


def run(field, kw, detail=False):
    rows = []
    for z, e, u, w in field:
        s = simulate(z, e, u, w, **kw)
        r = {"ot": int(s["ot"].sum()), "ot_sec": s["ot"].copy(), "peak": s["peak"],
             "delay_min": float(s["delay"].sum() / 60), "last_min": s["last_finish"] / 60}
        if detail:
            wi = split_ot(s["T"], s["g"], kw["groups"])
            r["within"] = int(wi.sum()); r["within_sec"] = wi
        rows.append(r)
    return rows


def pack(rows):
    o = {"ot": summ([r["ot"] for r in rows]), "ot_by_section_mean": [float(v) for v in np.mean([r["ot_sec"] for r in rows], axis=0)],
         "peak": summ([r["peak"] for r in rows]), "delay_min": summ([r["delay_min"] for r in rows]),
         "last_min": summ([r["last_min"] for r in rows])}
    if "within" in rows[0]:
        o["within"] = summ([r["within"] for r in rows])
        o["between"] = summ([r["ot"] - r["within"] for r in rows])
        o["within_by_section_mean"] = [float(v) for v in np.mean([r["within_sec"] for r in rows], axis=0)]
    return o


def compare(field, kw, detail=False):
    f = run(field, dict(kw, fast_first=True), detail)
    s = run(field, dict(kw, fast_first=False), detail)
    ratio = np.array([b["ot"] / a["ot"] for a, b in zip(f, s)])
    return {"fast_first": pack(f), "slow_first": pack(s),
            "ratio_of_means": float(np.mean([r["ot"] for r in s]) / np.mean([r["ot"] for r in f])),
            "ratio_mean_of_event": summ(ratio),
            "runs_slow_more_pct": float(100 * np.mean([b["ot"] > a["ot"] for a, b in zip(f, s)]))}, f, s, ratio


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    main_cmp, f_rows, s_rows, ratio = compare(field, dict(BASE), detail=True)
    out["main"] = main_cmp
    z1, e1, u1, w1 = field[0]
    sizes = np.bincount(make_groups(paces(z1, e1, w1)[1], 3), minlength=3)   # 人数を均等に分けるので、どの回も1,000人ずつ
    pairs_between = int(sum(int(sizes[i]) * int(sizes[j]) for i in range(3) for j in range(i + 1, 3)))
    pairs_within = int(sum(int(n) * (int(n) - 1) // 2 for n in sizes))
    out["main"]["pairs"] = {"group_sizes": [int(n) for n in sizes], "between_pairs": pairs_between, "within_pairs": pairs_within,
                            "fast_between_share_of_pairs_pct": 100 * main_cmp["fast_first"]["between"]["mean"] / pairs_between,
                            "slow_between_share_of_pairs_pct": 100 * main_cmp["slow_first"]["between"]["mean"] / pairs_between}
    print("main", round(time.time() - t_start, 1))

    rob = [{"variant": "3組・5分おき（主な比べ）", "groups": 3, "interval_min": 5.0, "field_seed": 2349,
            "fast_ot": main_cmp["fast_first"]["ot"]["mean"], "slow_ot": main_cmp["slow_first"]["ot"]["mean"],
            "ratio_of_means": main_cmp["ratio_of_means"], "ratio_mean_of_event": main_cmp["ratio_mean_of_event"]["mean"],
            "fast_peak": main_cmp["fast_first"]["peak"]["mean"], "slow_peak": main_cmp["slow_first"]["peak"]["mean"]}]
    for name, gr, iv in [("3組・10分おき", 3, 10.0), ("2組・5分おき", 2, 5.0), ("6組・5分おき", 6, 5.0)]:
        c = compare(field, dict(BASE, groups=gr, interval_min=iv))[0]
        rob.append({"variant": name, "groups": gr, "interval_min": iv, "field_seed": 2349,
                    "fast_ot": c["fast_first"]["ot"]["mean"], "slow_ot": c["slow_first"]["ot"]["mean"],
                    "ratio_of_means": c["ratio_of_means"], "ratio_mean_of_event": c["ratio_mean_of_event"]["mean"],
                    "fast_peak": c["fast_first"]["peak"]["mean"], "slow_peak": c["slow_first"]["peak"]["mean"]})
        print(name, round(time.time() - t_start, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        c = compare(list(iter_field(seed=sd)), dict(BASE))[0]
        rob.append({"variant": f"場を作り直す（種{sd}）", "groups": 3, "interval_min": 5.0, "field_seed": sd,
                    "fast_ot": c["fast_first"]["ot"]["mean"], "slow_ot": c["slow_first"]["ot"]["mean"],
                    "ratio_of_means": c["ratio_of_means"], "ratio_mean_of_event": c["ratio_mean_of_event"]["mean"],
                    "fast_peak": c["fast_first"]["peak"]["mean"], "slow_peak": c["slow_first"]["peak"]["mean"]})
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    fs, ss = main_cmp["fast_first"], main_cmp["slow_first"]
    by_sec = []
    for k in range(KM):
        by_sec.append({"section": k, "km": f"{k}-{k + 1}", "fast_ot": fs["ot_by_section_mean"][k], "slow_ot": ss["ot_by_section_mean"][k],
                       "fast_within": fs["within_by_section_mean"][k], "slow_within": ss["within_by_section_mean"][k],
                       "fast_between": fs["ot_by_section_mean"][k] - fs["within_by_section_mean"][k],
                       "slow_between": ss["ot_by_section_mean"][k] - ss["within_by_section_mean"][k]})
    wcsv(RES / "by_section.csv", by_sec)
    with open(DATA / "runs_fast_slow.csv", "w", encoding="utf-8") as fo:
        fo.write("event,fast_ot,slow_ot,ratio,fast_within,slow_within,fast_peak,slow_peak\n")
        for i, (a, b) in enumerate(zip(f_rows, s_rows)):
            fo.write(f"{i + 1},{a['ot']},{b['ot']},{b['ot'] / a['ot']:.6f},{a['within']},{b['within']},{a['peak']},{b['peak']}\n")
    with open(DATA / "by_section_mean.csv", "w", encoding="utf-8") as fo:
        fo.write("section,km,fast_ot,slow_ot\n")
        for x in by_sec:
            fo.write(f"{x['section']},{x['km']},{x['fast_ot']:.3f},{x['slow_ot']:.3f}\n")

    # ---- 図1：追い越しの数（同じ組・別の組） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    lab = ["速い組から出す", "遅い組から出す"]
    wv = [fs["within"]["mean"] / 1e4, ss["within"]["mean"] / 1e4]
    bv = [fs["between"]["mean"] / 1e4, ss["between"]["mean"] / 1e4]
    ax.bar([0, 1], wv, color=LIGHT, width=0.55, label="同じ組の2人の入れかわり")
    ax.bar([0, 1], bv, bottom=wv, color=ORANGE, width=0.55, label="別の組の2人の入れかわり")
    for i in range(2):
        tot = wv[i] + bv[i]
        ax.text(i, tot * 1.02, f"{round_half_up(tot * 1e4, 0):,.0f}", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(lab)
    ax.set_ylabel("追い越しの数（万、200回の平均）")
    ax.set_ylim(0, (wv[1] + bv[1]) * 1.18)
    ax.set_title(f"3組・5分おき・人数を均等：遅い組からは{round_half_up(main_cmp['ratio_of_means'], 3):.3f}倍")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_overtakes_fast_slow.png", SRC)

    # ---- 図2：区間ごとの追い越し ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(KM)
    ax.bar(x - 0.2, np.array(fs["ot_by_section_mean"]) / 1e4, width=0.4, color=BLUE, label="速い組から出す")
    ax.bar(x + 0.2, np.array(ss["ot_by_section_mean"]) / 1e4, width=0.4, color=ORANGE, label="遅い組から出す")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}〜{k + 1}" for k in range(KM)], fontsize=9)
    ax.set_xlabel("区間（km）。4〜5km は狭い区間で、作りで追い越しは0")
    ax.set_ylabel("追い越しの数（万、200回の平均）")
    ax.set_title("区間ごとの追い越しの数")
    ax.legend(frameon=False)
    save(fig, f"a{NO}_by_section.png", SRC)

    # ---- 図3：置き方を変えたときの倍率 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    names = [("場の種" + str(r["field_seed"])) if r["variant"].startswith("場を作り直す") else r["variant"].replace("（主な比べ）", "\n（主な比べ）") for r in rob]
    vals = [r["ratio_of_means"] for r in rob]
    cols = [ORANGE] + [GRAY] * 3 + [LIGHT] * 5
    ax.barh(np.arange(len(rob))[::-1], vals, color=cols, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.03, len(rob) - 1 - i, f"{round_half_up(v, 3):.3f}倍", va="center", fontsize=9)
    ax.set_yticks(np.arange(len(rob))[::-1]); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xlabel("遅い組から出したときの追い越し ÷ 速い組から出したとき（200回の平均どうしの比）")
    ax.set_title("置き方と場を変えた倍率")
    save(fig, f"a{NO}_ratio_checks.png", SRC)
    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
