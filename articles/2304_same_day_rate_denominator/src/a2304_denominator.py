"""2304 当日に出せた割合を「締めまでに来た注文」で割るか「その日に来た注文全部」で割るかで、何ポイント違うのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）を既定のまま使い、当日の割合（締めまで）＝当日に出た件数の合計÷締めまでに来た件数の合計と、
当日の割合（全部）＝当日に出た件数の合計÷その日に来た件数の合計を並べる。差＝締めまで−全部。締め12:00〜16:00でも並べる。
式（定義どおり）：全部＝締めまで×締めまでに来た割合。差＝締めまで×(1−締めまでに来た割合)。
確かめ：場の種10個（rng(2304).integers(10_000, 100_000, size=10)）／日ごとの割合の平均で出した場合。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, summary, daily, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, WARM_DAYS)

NO = 2304
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
CUTS = (720, 780, 840, 900, 960)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def rates(od, res):
    dl = daily(od, res)
    n_all, n_pre, n_same = int(dl["n_all"].sum()), int(dl["n_pre"].sum()), int(dl["n_same"].sum())
    pre = 100 * n_same / n_pre; al = 100 * n_same / n_all; share = 100 * n_pre / n_all
    return dl, {"n_all": n_all, "n_pre": n_pre, "n_same": n_same, "n_pre_left": n_pre - n_same, "n_post": n_all - n_pre,
                "rate_pre_pct": pre, "rate_all_pct": al, "diff_pt": pre - al, "pre_share_pct": share,
                "formula_rate_all_pct": pre * share / 100, "formula_diff_pt": pre * (1 - share / 100),
                "daily_mean_rate_pre_pct": float(100 * dl["rate_pre"].mean()),
                "daily_mean_rate_all_pct": float(100 * dl["rate_all"].mean()),
                "daily_mean_diff_pt": float(100 * (dl["rate_pre"] - dl["rate_all"]).mean()),
                "days_pre_lt70": int((dl["rate_pre"] < 0.7).sum()),
                "days_diff_min_pt": float(100 * (dl["rate_pre"] - dl["rate_all"]).min()),
                "days_diff_max_pt": float(100 * (dl["rate_pre"] - dl["rate_all"]).max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field(); od = make_orders(fld)
    rows, dls = [], {}
    for c in CUTS:
        dl, r = rates(od, simulate(od, cutoff=c))
        rows.append({"cutoff": f"{c // 60}:00", "cutoff_min": c, **r}); dls[c] = dl
    base = rows[2]
    out["main"] = {"cut14": base,
                   "check_formula_rate_all_abs_err": abs(base["formula_rate_all_pct"] - base["rate_all_pct"]),
                   "change_12_to_16": {"rate_pre_pt": rows[4]["rate_pre_pct"] - rows[0]["rate_pre_pct"],
                                       "rate_all_pt": rows[4]["rate_all_pct"] - rows[0]["rate_all_pct"],
                                       "diff_pt": rows[4]["diff_pt"] - rows[0]["diff_pt"]},
                   "by_cutoff": rows}
    for i in range(1, 5):
        rows[i]["step_rate_pre_pt"] = rows[i]["rate_pre_pct"] - rows[i - 1]["rate_pre_pct"]
        rows[i]["step_rate_all_pt"] = rows[i]["rate_all_pct"] - rows[i - 1]["rate_all_pct"]
    rows[0]["step_rate_pre_pt"] = float("nan"); rows[0]["step_rate_all_pt"] = float("nan")
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：場の種10個 ----
    rob = [{"variant": "既定の場", "seed": 2301, **{k: base[k] for k in (
        "rate_pre_pct", "rate_all_pct", "diff_pt", "pre_share_pct", "formula_diff_pt",
        "daily_mean_rate_pre_pct", "daily_mean_rate_all_pct", "daily_mean_diff_pt")}}]
    seeds = np.random.default_rng(NO).integers(10_000, 100_000, size=10)
    for sd in seeds:
        o2 = make_orders(draw_field(int(sd)))
        _, r = rates(o2, simulate(o2))
        rob.append({"variant": "場の種", "seed": int(sd), **{k: r[k] for k in (
            "rate_pre_pct", "rate_all_pct", "diff_pt", "pre_share_pct", "formula_diff_pt",
            "daily_mean_rate_pre_pct", "daily_mean_rate_all_pct", "daily_mean_diff_pt")}})
        print("seed", sd, round(time.time() - t0, 1))
    out["robust"] = rob
    sr = [r for r in rob if r["variant"] == "場の種"]
    out["seed_range"] = {k: [min(r[k] for r in sr), max(r[k] for r in sr)]
                         for k in ("diff_pt", "rate_pre_pct", "rate_all_pct", "pre_share_pct", "daily_mean_diff_pt")}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_cutoff.csv", rows)
    wcsv(RES / "robust.csv", rob)
    d = dls[840]
    drows = [{"day": i + 1, "weekday": "月火水木金土日"[i % 7], "n_all": int(d["n_all"][i]), "n_pre": int(d["n_pre"][i]),
              "n_same": int(d["n_same"][i]), "rate_pre_pct": float(100 * d["rate_pre"][i]),
              "rate_all_pct": float(100 * d["rate_all"][i])} for i in range(len(d["n_all"]))]
    wcsv(DATA / "daily_rates.csv", drows)

    # ---- 図1：分母の中身 ----
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    n = base["n_all"]
    parts = [(base["n_same"], "当日に出た", BLUE), (base["n_pre_left"], "締めまでに来て積み残し", ORANGE),
             (base["n_post"], "締めのあとに来た（翌日の扱い）", GRAY)]
    left = 0
    for v, lab, col in parts:
        ax.barh(0, 100 * v / n, left=left, color=col, height=0.5, label=f"{lab}（{v:,}件）")
        left += 100 * v / n
    ax.annotate("", xy=(0, 0.42), xytext=(base["pre_share_pct"], 0.42),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    ax.text(base["pre_share_pct"] / 2, 0.5, f"締めまでの分母（{base['n_pre']:,}件）→ 当日の割合（締めまで）"
            f"{round_half_up(base['rate_pre_pct'], 3):.3f}%", ha="center", fontsize=8.5)
    ax.annotate("", xy=(0, -0.42), xytext=(100, -0.42), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    ax.text(50, -0.58, f"全部の分母（{n:,}件）→ 当日の割合（全部）{round_half_up(base['rate_all_pct'], 3):.3f}%",
            ha="center", fontsize=8.5, va="top")
    ax.set_xlim(0, 100); ax.set_ylim(-0.85, 0.75); ax.set_yticks([])
    ax.set_xlabel("90日にその日に来た注文全部に占める割合（%）")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title("同じ「当日に出た件数」を、2つの分母で割る")
    save(fig, f"a{NO}_two_denominators.png", SRC + "。締め14:00、17:00に1便、20人、90日の合計", y=-0.2)

    # ---- 図2：締め時刻ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    x = np.arange(len(CUTS))
    ax = axes[0]
    ax.plot(x, [r["rate_pre_pct"] for r in rows], "o-", color=ORANGE, label="当日の割合（締めまで）")
    ax.plot(x, [r["rate_all_pct"] for r in rows], "o-", color=BLUE, label="当日の割合（全部）")
    ax.plot(x, [r["pre_share_pct"] for r in rows], "s--", color=GRAY, ms=4, label="締めまでに来た割合")
    for xi, r in zip(x, rows):
        ax.text(xi, r["rate_pre_pct"] + 2.5, f"{round_half_up(r['rate_pre_pct'], 3):.3f}", ha="center", fontsize=7.5, color=ORANGE)
        ax.text(xi, r["rate_all_pct"] - 6, f"{round_half_up(r['rate_all_pct'], 3):.3f}", ha="center", fontsize=7.5, color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels([r["cutoff"] for r in rows]); ax.set_ylim(0, 108); ax.set_xlim(-0.45, 4.45)
    ax.set_xlabel("締め時刻"); ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.62))
    ax.set_title("2つの割合は動き方が違う")
    ax = axes[1]
    v = [r["diff_pt"] for r in rows]
    ax.bar(x, v, color=INK, width=0.55, label="数えた差")
    ax.plot(x, [r["formula_diff_pt"] for r in rows], "_", color=ORANGE, ms=22, mew=2.5, label="式：締めまで×(1−締めまでに来た割合)")
    for xi, vv in zip(x, v):
        ax.text(xi, vv + 1.5, f"{round_half_up(vv, 3):.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r["cutoff"] for r in rows]); ax.set_ylim(0, 80)
    ax.set_xlabel("締め時刻"); ax.set_ylabel("差（ポイント）")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("差＝締めまで−全部")
    save(fig, f"a{NO}_by_cutoff.png", SRC + "。90日の合計どうしの比")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    labs = ["既定の場"] + [f"種{r['seed']}" for r in sr]
    xx = np.arange(len(rob))
    ax.bar(xx - 0.2, [r["diff_pt"] for r in rob], width=0.4, color=BLUE, label="合計どうしの比の差")
    ax.bar(xx + 0.2, [r["daily_mean_diff_pt"] for r in rob], width=0.4, color=LIGHT, label="日ごとの割合の平均の差")
    ax.set_xticks(xx); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylim(0, 70); ax.set_ylabel("差（ポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("場の種を変えても、差は50ポイント前後")
    save(fig, f"a{NO}_checks.png", SRC + "。締め14:00", y=-0.1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
