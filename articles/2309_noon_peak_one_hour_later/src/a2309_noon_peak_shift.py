"""2309 注文の来る時刻の山が昼から1時間あとへずれると、締め14:00での当日の割合は何ポイント下がるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）。昼の山の中心を12:00→13:00 にした場（make_orders(fld, noon_mu=780.0)。
同じ乱数で中心だけずらす）を、共通の場と同じ締め14:00・20人・17:00便・来た順で流し、当日の割合（全部・締めまで）を比べる。
確かめ：ずれ30分・90分／締め15:00／場の種10個（np.random.default_rng(2309).integers(10_000, 100_000, size=10)）。
この場面は場面の乱数を使わない（記事の番号2309は場の種を引くのにだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, daily, summary, field_check, FIELD_EXPECTED, round_half_up, hhmm,
                    WARM_DAYS, FIELD_DAYS, MAXN, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2309
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def measure(od, res):
    """90日の主な値（%）"""
    s = summary(od, res)
    cnt = (od["day"] >= WARM_DAYS) & (od["day"] < FIELD_DAYS)
    return {"rate_all_pct": 100 * float(s["rate_all"]), "rate_pre_pct": 100 * float(s["rate_pre"]),
            "pre_share_pct": 100 * float(res["pre"][cnt].mean()), "n_all": int(cnt.sum()),
            "n_pre": int(res["pre"][cnt].sum()), "n_same": int((res["same"] & cnt).sum()),
            "days_left": s["days_left"], "left_total": s["left_total"], "pile9_mean": s["pile9_mean"]}


def compare(fld, noon_mu, cutoff=840):
    """共通の場（昼の山12:00）と、昼の山を noon_mu にした場を、同じ締めで比べる"""
    o0 = make_orders(fld); r0 = simulate(o0, cutoff=cutoff)
    o1 = make_orders(fld, noon_mu=noon_mu); r1 = simulate(o1, cutoff=cutoff)
    a, b = measure(o0, r0), measure(o1, r1)
    return {"noon_mu_min": noon_mu, "shift_min": noon_mu - 720.0, "cutoff_min": cutoff, "base": a, "shifted": b,
            "drop_rate_all_pt": a["rate_all_pct"] - b["rate_all_pct"],
            "drop_rate_pre_pt": a["rate_pre_pct"] - b["rate_pre_pct"],
            "drop_pre_share_pt": a["pre_share_pct"] - b["pre_share_pct"]}, (o0, r0, o1, r1)


def decompose(o0, r0, o1, r1):
    """注文を（日, その日の何番目の乱数か）で対応させ、当日に出た件数の変わりを注文の種類で分ける"""
    key0 = o0["day"] * MAXN + o0["pool"]; key1 = o1["day"] * MAXN + o1["pool"]
    i1 = np.empty(FIELD_DAYS * MAXN, dtype=np.int64); i1[key1] = np.arange(len(key1))
    j = i1[key0]                                   # o0 の注文 → o1 の同じ注文の位置
    cnt = (o0["day"] >= WARM_DAYS) & (o0["day"] < FIELD_DAYS)
    p0, p1 = r0["pre"], r1["pre"][j]
    s0, s1 = r0["same"], r1["same"][j]
    N = int(cnt.sum())
    out = {}
    for name, m in [("pre_both", p0 & p1), ("crossed_to_after", p0 & ~p1), ("crossed_to_before", ~p0 & p1),
                    ("after_both", ~p0 & ~p1)]:
        mm = m & cnt
        out[name] = {"n": int(mm.sum()), "same_base": int((s0 & mm).sum()), "same_shifted": int((s1 & mm).sum()),
                     "contrib_pt": 100 * (int((s1 & mm).sum()) - int((s0 & mm).sum())) / N}
    moved = cnt & (o0["tod_s"] != o1["tod_s"][j])
    out["n_moved_orders"] = int(moved.sum())
    out["n_total"] = N
    return out


def hourly(od):
    cnt = (od["day"] >= WARM_DAYS) & (od["day"] < FIELD_DAYS)
    return np.bincount(od["tod_s"][cnt] // 3600, minlength=24) / 90.0


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field()
    main_cmp, (o0, r0, o1, r1) = compare(fld, 780.0)
    dec = decompose(o0, r0, o1, r1)
    a, b = main_cmp["base"], main_cmp["shifted"]
    # 式どおりの分け方：全部＝締めまで×締めまでに来た割合
    part_share = (b["pre_share_pct"] - a["pre_share_pct"]) * a["rate_pre_pct"] / 100
    part_rate = b["pre_share_pct"] * (b["rate_pre_pct"] - a["rate_pre_pct"]) / 100
    main_cmp["split_by_formula"] = {"from_pre_share_pt": part_share, "from_rate_pre_pt": part_rate,
                                    "sum_pt": part_share + part_rate}
    main_cmp["by_order_kind"] = dec
    main_cmp["diff_shifted_minus_base"] = {k: b[k] - a[k] for k in ("n_pre", "n_same", "days_left", "left_total", "pile9_mean")}
    main_cmp["excess_over_pre_share_pt"] = main_cmp["drop_rate_all_pt"] - main_cmp["drop_pre_share_pt"]
    main_cmp["pre_both_lost_same"] = dec["pre_both"]["same_base"] - dec["pre_both"]["same_shifted"]
    d0, d1 = daily(o0, r0), daily(o1, r1)
    main_cmp["daily_drop_rate_all_pt"] = {"min": float(100 * (d0["rate_all"] - d1["rate_all"]).min()),
                                          "max": float(100 * (d0["rate_all"] - d1["rate_all"]).max()),
                                          "days_rate_all_lower": int((d1["rate_all"] < d0["rate_all"]).sum())}
    h0, h1 = hourly(o0), hourly(o1)
    main_cmp["peak_hour_base"] = int(np.argmax(np.where(np.arange(24) < 18, h0, 0)))
    main_cmp["peak_hour_shifted"] = int(np.argmax(np.where(np.arange(24) < 18, h1, 0)))
    out["main"] = main_cmp
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：ずれ30分・90分、締め15:00 ----
    rob = []
    for mu, cut, name in [(750.0, 840, "ずれ30分（締め14:00）"), (780.0, 840, "ずれ60分（締め14:00、主な比べ）"),
                          (810.0, 840, "ずれ90分（締め14:00）"), (780.0, 900, "ずれ60分（締め15:00）")]:
        c = main_cmp if (mu == 780.0 and cut == 840) else compare(fld, mu, cut)[0]
        rob.append({"variant": name, "shift_min": mu - 720.0, "cutoff": hhmm(cut),
                    "rate_all_base": c["base"]["rate_all_pct"], "rate_all_shifted": c["shifted"]["rate_all_pct"],
                    "drop_rate_all_pt": c["drop_rate_all_pt"],
                    "rate_pre_base": c["base"]["rate_pre_pct"], "rate_pre_shifted": c["shifted"]["rate_pre_pct"],
                    "drop_rate_pre_pt": c["drop_rate_pre_pt"], "drop_pre_share_pt": c["drop_pre_share_pt"],
                    "excess_over_pre_share_pt": c["drop_rate_all_pt"] - c["drop_pre_share_pt"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 確かめ：場の種10個 ----
    seeds = [int(x) for x in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    sd = []
    for s in seeds:
        c = compare(draw_field(s), 780.0)[0]
        sd.append({"seed": s, "rate_all_base": c["base"]["rate_all_pct"], "rate_all_shifted": c["shifted"]["rate_all_pct"],
                   "drop_rate_all_pt": c["drop_rate_all_pt"], "rate_pre_base": c["base"]["rate_pre_pct"],
                   "rate_pre_shifted": c["shifted"]["rate_pre_pct"], "drop_rate_pre_pt": c["drop_rate_pre_pt"],
                   "drop_pre_share_pt": c["drop_pre_share_pt"],
                   "excess_over_pre_share_pt": c["drop_rate_all_pt"] - c["drop_pre_share_pt"]})
        print("seed", s, round(time.time() - t0, 1))
    out["seeds"] = {"rows": sd, "drop_rate_all_pt_min": min(x["drop_rate_all_pt"] for x in sd),
                    "drop_rate_all_pt_max": max(x["drop_rate_all_pt"] for x in sd),
                    "drop_rate_pre_pt_min": min(x["drop_rate_pre_pt"] for x in sd),
                    "drop_rate_pre_pt_max": max(x["drop_rate_pre_pt"] for x in sd),
                    "excess_over_pre_share_pt_min": min(x["excess_over_pre_share_pt"] for x in sd),
                    "excess_over_pre_share_pt_max": max(x["excess_over_pre_share_pt"] for x in sd)}

    # ---- 書き出し ----
    with open(RES / "a2309_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "seeds.csv", sd)
    wcsv(DATA / "arrivals_by_hour.csv", [{"hour": h, "per_day_base": float(h0[h]), "per_day_shifted": float(h1[h])}
                                         for h in range(24)])
    wcsv(DATA / "daily_rates.csv", [{"day": i + 1, "n_all": int(d0["n_all"][i]),
                                     "n_pre_base": int(d0["n_pre"][i]), "n_same_base": int(d0["n_same"][i]),
                                     "n_pre_shifted": int(d1["n_pre"][i]), "n_same_shifted": int(d1["n_same"][i]),
                                     "rate_all_base": float(d0["rate_all"][i]), "rate_all_shifted": float(d1["rate_all"][i])}
                                    for i in range(90)])

    # ---- 図1：1時間ごとの来る件数 ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    x = np.arange(24)
    ax.bar(x - 0.2, h0, width=0.4, color=BLUE, label=f"共通の場（昼の山12:00）　締めまで {round_half_up(a['pre_share_pct'], 3):.3f}%")
    ax.bar(x + 0.2, h1, width=0.4, color=ORANGE, label=f"昼の山を13:00 に　締めまで {round_half_up(b['pre_share_pct'], 3):.3f}%")
    ax.axvline(14 - 0.5, color=INK, lw=1.2, ls="--")
    ax.text(14 - 0.4, max(h0.max(), h1.max()) * 1.02, "締め14:00", fontsize=9, color=INK)
    ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels([f"{h}時" for h in range(0, 24, 2)], fontsize=9)
    ax.set_ylim(0, max(h0.max(), h1.max()) * 1.12)
    ax.set_xlabel("来た時刻（1時間ごと）"); ax.set_ylabel("1日あたりの件数（90日の平均）")
    ax.set_title("昼の山だけが1時間あとへずれる")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a2309_arrivals_by_hour.png", SRC)

    # ---- 図2：当日の割合2つ ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, key, tt in [(axes[0], "rate_all_pct", "当日の割合（全部）"), (axes[1], "rate_pre_pct", "当日の割合（締めまで）")]:
        v = [a[key], b[key]]
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv + 1.5, f"{round_half_up(vv, 3):.3f}%", ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["昼の山12:00", "昼の山13:00"], fontsize=9.5)
        ax.set_ylim(0, 110); ax.set_ylabel("%"); ax.set_title(tt, fontsize=12)
        dd = b[key] - a[key]
        ax.text(0.5, 103, f"{round_half_up(dd, 3):+.3f}ポイント", ha="center", fontsize=10, color=INK)
    fig.suptitle("締め14:00・20人・17:00便（90日の合計どうしの比）", y=1.02)
    save(fig, "a2309_rates.png", SRC)

    # ---- 図3：ずれの幅と下がり（式：締めまでに来た割合の減り） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    rr = [r for r in rob if r["cutoff"] == "14:00"]
    xs = [0] + [r["shift_min"] for r in rr]
    ys = [0] + [r["drop_rate_all_pt"] for r in rr]
    yf = [0] + [r["drop_pre_share_pt"] for r in rr]
    ax.plot(xs, ys, "o-", color=ORANGE, label="当日の割合（全部）の下がり")
    ax.plot(xs, yf, "s--", color=GRAY, label="締めまでに来た割合の減り（目安）")
    lo, hi = out["seeds"]["drop_rate_all_pt_min"], out["seeds"]["drop_rate_all_pt_max"]
    ax.errorbar([63], [(lo + hi) / 2], yerr=[[(hi - lo) / 2]], fmt="none", ecolor=BLUE, capsize=5, lw=2)
    ax.text(66, (lo + hi) / 2, f"場の種10個\n{round_half_up(lo, 3):.3f}〜{round_half_up(hi, 3):.3f}", fontsize=8.5,
            color=BLUE, va="center")
    for xx, yy in zip(xs[1:], ys[1:]):
        ax.text(xx - 3, yy + 0.35, f"{round_half_up(yy, 3):.3f}", fontsize=8.5, color=ORANGE, ha="right")
    ax.set_xticks([0, 30, 60, 90]); ax.set_xticklabels(["0分", "30分", "60分", "90分"])
    ax.set_xlim(-5, 110); ax.set_ylim(0, max(ys + yf) * 1.2)
    ax.set_xlabel("昼の山のずれ（締め14:00）"); ax.set_ylabel("ポイント")
    ax.set_title("ずれが大きいほど、当日の割合（全部）は下がる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2309_shift_robust.png", SRC)
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
