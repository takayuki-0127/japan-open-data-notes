"""2728 1台が止まる割合が1日0.1%で、ふだんの使用の割合が85%の10台では、1年のうち全部が止まる日は何日あるのか？（止まる台の連鎖）

企画161の共通の場の決まり（台10、ばらつき±5ポイント・一様、残り全部で均等に受け持つ）で、1日ごとに10台がそれぞれ0.1%の割合で止まる
（同じ日に2台以上もありうる）。止まった台が1台以上の日だけ、その日の使用の割合を引き直して連鎖を数える。100,000年（1年365日）。
乱数の順（種2728、2,000年ずつ）：① 止まる・止まらない 一様（2,000×365×10個、＜0.001 で止まる）② 止まった日の台ごとのばらつき 一様（日数×10個）。
比べる式：85%・±5ポイントでは1台だけの日は連鎖が起きず、2台以上の日は全部止まる。全部止まる日≒365×(1−0.999^10−10×0.001×0.999^9)。
確かめ：平均80・86・88・90%、幅±10ポイント（同じ種2728の乱数の上で）、種を2728×100＋1〜5 に変えた5通り（85%・86%）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, cascade_equal, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT)


def fmt(x, nd):
    """図の数字：四捨五入（round half up）"""
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


NO = 2728
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場の決まり、1年の日々は乱数 seed {NO}"
YEARS, CHUNK, P, N = 100_000, 2_000, 0.001, 10


def year_sim(configs, seed=NO, years=YEARS, chunk=CHUNK, p=P):
    """configs：(m, d) の並び。同じ日々の乱数（止まる台・その日のばらつき v）の上で、置き方ごとに数える"""
    rng = np.random.default_rng(seed)
    C = len(configs)
    per_year = np.zeros((C, years), dtype=np.int64)
    keys = ("all_days", "all_from_single", "all_from_multi", "partial_days")
    tot = [{k: 0 for k in keys} for _ in configs]
    days = {"fail_days": 0, "single_days": 0, "multi_days": 0, "machine_fail_events": 0}
    first_fail_days = []
    for c in range(years // chunk):
        a = rng.random((chunk * 365, N)) < p
        k = a.sum(1)
        idx = np.nonzero(k > 0)[0]
        v = rng.random((len(idx), N))
        f0 = a[idx]
        kk = k[idx]
        days["fail_days"] += len(idx)
        days["single_days"] += int((kk == 1).sum())
        days["multi_days"] += int((kk >= 2).sum())
        days["machine_fail_events"] += int(kk.sum())
        if c == 0:
            first_fail_days = [int(x) for x in idx[:3]]
        for j, (m, d) in enumerate(configs):
            u = m + d * (2 * v - 1)
            dead = cascade_equal(u, f0)
            allm = dead.all(1)
            tot[j]["all_days"] += int(allm.sum())
            tot[j]["all_from_single"] += int((allm & (kk == 1)).sum())
            tot[j]["all_from_multi"] += int((allm & (kk >= 2)).sum())
            tot[j]["partial_days"] += int(((dead.sum(1) > kk) & ~allm).sum())
            np.add.at(per_year[j], c * chunk + idx[allm] // 365, 1)
    q = 1 - p
    res = []
    for j, (m, d) in enumerate(configs):
        t, py = tot[j], per_year[j]
        r = {"m": m, "d": d, "seed": seed, "years": years,
             "all_days_total": t["all_days"], "all_days_per_year": t["all_days"] / years,
             "from_single_per_year": t["all_from_single"] / years, "from_multi_per_year": t["all_from_multi"] / years,
             "fail_days_per_year": days["fail_days"] / years, "single_days_per_year": days["single_days"] / years,
             "multi_days_per_year": days["multi_days"] / years, "partial_days_total": t["partial_days"],
             "machine_fail_events_per_year": days["machine_fail_events"] / years,
             "share_single_days_all_stop_pct": t["all_from_single"] / max(days["single_days"], 1) * 100,
             "share_multi_days_all_stop_pct": t["all_from_multi"] / max(days["multi_days"], 1) * 100,
             "formula_multi_days_per_year": 365 * (1 - q ** N - N * p * q ** (N - 1)),
             "formula_fail_days_per_year": 365 * (1 - q ** N),
             "formula_single_days_per_year": 365 * N * p * q ** (N - 1),
             "years_with_0_pct": float((py == 0).mean() * 100),
             "years_with_1_pct": float((py == 1).mean() * 100),
             "years_with_2plus_pct": float((py >= 2).mean() * 100),
             "max_days_in_a_year": int(py.max()),
             "first_fail_day_index_first3": first_fail_days}
        if r["all_days_per_year"] > 0:
            r["years_per_all_day"] = 1 / r["all_days_per_year"]
        res.append((r, py))
    return res


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    CONF = ((0.85, 0.05), (0.80, 0.05), (0.86, 0.05), (0.88, 0.05), (0.90, 0.05), (0.85, 0.10))
    res = year_sim(CONF)
    rows = [r for r, _ in res]
    main_, py85 = res[0]
    r86, py86 = res[2]
    hists = {0.85: py85, 0.86: py86}
    out["main"] = main_
    out["by_m"] = rows
    # 見積もり（足した物差し）：1台だけの日の数×共通の場の均等・86%で全部止まる割合（37.815%、field_check の equal86）
    out["ratio_86_over_85_all_days"] = r86["all_days_per_year"] / main_["all_days_per_year"]
    out["check_86_single_days_x_field_share"] = r86["single_days_per_year"] * got["equal86"][1] / 100
    print("by_m", round(time.time() - t0, 1))

    ref = []
    for k in range(1, 6):
        row = {"seed": NO * 100 + k}
        for (r, _), m in zip(year_sim(((0.85, 0.05), (0.86, 0.05)), seed=NO * 100 + k), (85, 86)):
            row[f"m{m}_all_days_per_year"] = r["all_days_per_year"]
            row[f"m{m}_fail_days_per_year"] = r["fail_days_per_year"]
        ref.append(row)
    out["robust_seed"] = ref
    print("seed", round(time.time() - t0, 1))

    keys = [k for k in rows[0].keys() if k not in ("first_fail_day_index_first3",)]
    with open(RES / "by_m.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k) for k in keys])
    with open(RES / "seeds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(ref[0].keys()))
        for r in ref:
            w.writerow(list(r.values()))
    with open(DATA / "years_by_all_days.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["all_stop_days_in_year", "years_m85", "years_m86"])
        mx = int(max(hists[0.85].max(), hists[0.86].max()))
        b85 = np.bincount(hists[0.85], minlength=mx + 1)
        b86 = np.bincount(hists[0.86], minlength=mx + 1)
        for i in range(mx + 1):
            w.writerow([i, int(b85[i]), int(b86[i])])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：使用の割合ごとの、1年に全部止まる日（1台だけの日から／2台以上の日から） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    sel = [r for r in rows if r["d"] == 0.05]
    sel.sort(key=lambda r: r["m"])
    xs = np.arange(len(sel))
    s1 = [r["from_single_per_year"] for r in sel]
    s2 = [r["from_multi_per_year"] for r in sel]
    ax.bar(xs, s2, color=INK, width=0.6, label="同じ日に2台以上止まった日から")
    ax.bar(xs, s1, bottom=s2, color=ORANGE, width=0.6, label="1台だけ止まった日から")
    for i, r in enumerate(sel):
        ax.text(i, r["all_days_per_year"] + 0.08, fmt(r["all_days_per_year"], 4) + "日", ha="center", fontsize=9)
    ax.axhline(main_["fail_days_per_year"], color=GRAY, lw=0.8, ls="--")
    ax.text(-0.45, main_["fail_days_per_year"] + 0.08, "1台以上止まる日 " + fmt(main_["fail_days_per_year"], 3) + "日", fontsize=8.5,
            color=GRAY)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['m'] * 100:.0f}%" for r in sel])
    ax.set_xlabel("ふだんの使用の割合の平均（ばらつき±5ポイント）")
    ax.set_ylabel("1年に全部止まる日（日）")
    ax.set_ylim(0, 4.3)
    ax.set_title("85%では1年0.0163日、86%に上げると1.381日", fontsize=12)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.6), fontsize=9)
    save(fig, f"a{NO}_days_by_m.png", SRC + "。台10・1日0.1%・100,000年")

    # ---- 図2：1年に全部止まる日の数ごとの年の割合（85% と86%） ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    cats = ["0日", "1日", "2日", "3日", "4日以上"]
    def bins(py):
        return [float((py == 0).mean() * 100), float((py == 1).mean() * 100), float((py == 2).mean() * 100),
                float((py == 3).mean() * 100), float((py >= 4).mean() * 100)]
    b85, b86 = bins(hists[0.85]), bins(hists[0.86])
    x = np.arange(5)
    ax.bar(x - 0.2, b85, width=0.4, color=BLUE, label="平均85%")
    ax.bar(x + 0.2, b86, width=0.4, color=ORANGE, label="平均86%")
    for i in range(5):
        ax.text(i - 0.2, b85[i] + 1.5, fmt(b85[i], 1) + "%", ha="center", fontsize=8, color=BLUE)
        ax.text(i + 0.2, b86[i] + 1.5, fmt(b86[i], 1) + "%", ha="center", fontsize=8, color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_xlabel("1年のうち全部止まる日の数")
    ax.set_ylabel("年の割合（%、100,000年のうち）")
    ax.set_ylim(0, 110)
    ax.set_title("85%ではほぼどの年も0日、86%では0日の年は4分の1ほど", fontsize=12)
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_years_hist.png", SRC + "。台10・ばらつき±5ポイント・100,000年")

    # ---- 図3：種を変えた5通り ----
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8))
    for ax, m, c, val in ((axs[0], 85, BLUE, main_["all_days_per_year"]), (axs[1], 86, ORANGE, r86["all_days_per_year"])):
        ys = [r[f"m{m}_all_days_per_year"] for r in ref]
        ax.plot(range(1, 6), ys, "o", color=c, label="種を変えた5通り")
        ax.axhline(val, color=INK, lw=1, ls="--", label=f"主な値（種{NO}）")
        if m == 85:
            ax.axhline(main_["formula_multi_days_per_year"], color=GRAY, lw=1, ls=":", label="式：2台以上の日")
            ax.set_ylim(0.0140, 0.0185)
        else:
            ax.set_ylim(1.30, 1.46)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([str(NO * 100 + k) for k in range(1, 6)], fontsize=7.5, rotation=30)
        ax.set_title(f"平均{m}%", fontsize=11)
        ax.set_ylabel("1年に全部止まる日（日）")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("乱数の種を変えても、85%は0.016日前後、86%は1.38日前後", fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_seeds.png", SRC + "。種 272801〜272805 は確かめ")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
