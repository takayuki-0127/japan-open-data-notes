"""2357 組の人数を均等にするのと、速さの幅を均等にするのとで、追い越しの数と狭い区間の山はどちらが小さいのか？
企画130の共通の場（場の種2349）。3組・5分おき・速い組から。split="count" と split="width" を同じ乱数で比べる。"""
import json, time
import numpy as np
from common import *

NO = 2357
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の走る催し、共通の場（3,000人・200回、乱数 seed 2349）"
SPLIT_JA = {"count": "人数を均等", "width": "速さの幅を均等"}


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, .1)), "q50": float(q_inv(x, .5)), "q90": float(q_inv(x, .9))}


def run(field, **kw):
    """置き方1つを field の全回で数える。1回ごとの追い越し・区間ごとの追い越し・山・組の人数・最後のゴール"""
    groups = kw.get("groups", 3)
    ot, ot_sec, peak, sizes, last, delay, line_last, start_late = [], [], [], [], [], [], [], []
    iv = kw.get("interval_min", 5.0)
    for z, e, u, w in field:
        s = simulate(z, e, u, w, **kw)
        line_last.append(float(s["t0"].max()))
        # 組ごとに、組の先頭が線を越えた時刻−自分の組の合図（前の組が越え終わらず合図どおりに出られなかった秒。人のいない組は nan）
        start_late.append([float(s["t0"][s["g"] == j].min() - j * iv * 60.0) if (s["g"] == j).any() else np.nan
                           for j in range(groups)])
        ot.append(int(s["ot"].sum())); ot_sec.append(s["ot"]); peak.append(s["peak"])
        sizes.append(np.bincount(s["g"], minlength=groups)); last.append(s["last_finish"] / 60)
        delay.append(float(s["delay"].sum() / 60))
    return {"ot": np.array(ot), "ot_sec": np.array(ot_sec), "peak": np.array(peak), "sizes": np.array(sizes),
            "last": np.array(last), "delay": np.array(delay), "line_last": np.array(line_last), "start_late": np.array(start_late)}


def pair(field, **kw):
    a = run(field, split="count", **kw); b = run(field, split="width", **kw)
    return a, b


def pair_row(name, a, b):
    return {"variant": name,
            "ot_count": float(a["ot"].mean()), "ot_width": float(b["ot"].mean()),
            "ot_ratio_width_over_count": float(b["ot"].mean() / a["ot"].mean()),
            "peak_count": float(a["peak"].mean()), "peak_width": float(b["peak"].mean()),
            "peak_ratio_width_over_count": float(b["peak"].mean() / a["peak"].mean()),
            "runs_count_smaller_ot_pct": float(100 * np.mean(a["ot"] < b["ot"])),
            "runs_count_smaller_peak_pct": float(100 * np.mean(a["peak"] < b["peak"])),
            "width_last_group_size_mean": float(b["sizes"][:, -1].mean())}


def main():
    t0 = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", round(time.time() - t0, 1))
    field = list(iter_field())

    # ---- 主な比べ：3組・5分・速い組から ----
    a, b = pair(field, **{k: v for k, v in BASE.items() if k != "split"})
    main_ = {}
    for key, r in (("count", a), ("width", b)):
        main_[key] = {"split_ja": SPLIT_JA[key], "overtakes": summ(r["ot"]), "peak": summ(r["peak"]),
                      "overtakes_by_section_mean": r["ot_sec"].mean(axis=0).tolist(),
                      "group_size_mean": r["sizes"].mean(axis=0).tolist(),
                      "group_size_min": r["sizes"].min(axis=0).tolist(), "group_size_max": r["sizes"].max(axis=0).tolist(),
                      "last_finish_min": summ(r["last"]), "delay_total_min": summ(r["delay"]),
                      "line_last_cross_s": summ(r["line_last"]),
                      "group_start_late_s_mean": [float(np.nanmean(r["start_late"][:, j])) for j in range(3)],
                      "group_start_late_runs_pct": [float(100 * np.mean(r["start_late"][:, j] > 1e-9)) for j in range(3)],
                      "group_empty_runs": [int(np.isnan(r["start_late"][:, j]).sum()) for j in range(3)]}
    main_["diff_width_minus_count"] = {"overtakes": summ(b["ot"] - a["ot"]), "peak": summ(b["peak"] - a["peak"])}
    main_["ratio_of_means_width_over_count"] = {"overtakes": float(b["ot"].mean() / a["ot"].mean()),
                                                "peak": float(b["peak"].mean() / a["peak"].mean())}
    main_["runs_count_smaller_pct"] = {"overtakes": float(100 * np.mean(a["ot"] < b["ot"])),
                                       "peak": float(100 * np.mean(a["peak"] < b["peak"])),
                                       "both": float(100 * np.mean((a["ot"] < b["ot"]) & (a["peak"] < b["peak"])))}
    main_["events"] = EVENTS
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：組の数2・4・6、間隔10分、場を作り直す ----
    rob = [pair_row("3組・5分（主な比べ）", a, b)]
    for gk in (2, 4, 6):
        x, y = pair(field, groups=gk, interval_min=5.0, fast_first=True)
        rob.append(pair_row(f"{gk}組・5分", x, y)); print(gk, round(time.time() - t0, 1))
    x, y = pair(field, groups=3, interval_min=10.0, fast_first=True)
    rob.append(pair_row("3組・10分", x, y)); print("iv10", round(time.time() - t0, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        f2 = list(iter_field(seed=sd))
        x, y = pair(f2, groups=3, interval_min=5.0, fast_first=True)
        rob.append(pair_row(f"場の種{sd}（3組・5分）", x, y)); print(sd, round(time.time() - t0, 1))
        del f2
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = list(rob[0].keys())
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rob:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    with open(RES / "by_section.csv", "w", encoding="utf-8") as f:
        f.write("section,km_from,km_to,overtakes_count,overtakes_width\n")
        for k in range(KM):
            f.write(f"{k},{k},{k + 1},{main_['count']['overtakes_by_section_mean'][k]:.3f},{main_['width']['overtakes_by_section_mean'][k]:.3f}\n")
    with open(DATA / "runs_count_width.csv", "w", encoding="utf-8") as f:
        f.write("event,ot_count,ot_width,peak_count,peak_width,width_size_g0,width_size_g1,width_size_g2\n")
        for r in range(EVENTS):
            s = b["sizes"][r]
            f.write(f"{r + 1},{a['ot'][r]},{b['ot'][r]},{a['peak'][r]},{b['peak'][r]},{s[0]},{s[1]},{s[2]}\n")

    # ---- 図1：追い越しの数と山 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["人数を均等\n（1,000人ずつ）", "速さの幅を均等"]
    for ax, key, yl, tt, fmt in [(axes[0], "overtakes", "追い越しの数（200回の平均）", "追い越しの数", "{:,.3f}"),
                                 (axes[1], "peak", "狭い区間の人数の山（人、200回の平均）", "狭い区間（4〜5km）の山", "{:,.3f}人")]:
        v = [main_["count"][key]["mean"], main_["width"][key]["mean"]]
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
        if key == "overtakes":
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda vv, _: f"{vv / 1e4:,.0f}万"))
    fig.suptitle("3組・5分おき・速い組から：どちらも人数を均等にした方が小さい", y=1.02)
    save(fig, f"a{NO}_count_vs_width.png", SRC)

    # ---- 図2：組ごとの人数 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3); wdt = 0.36
    vc, vw = main_["count"]["group_size_mean"], main_["width"]["group_size_mean"]
    ax.bar(x - wdt / 2, vc, wdt, color=BLUE, label="人数を均等")
    ax.bar(x + wdt / 2, vw, wdt, color=ORANGE, label="速さの幅を均等")
    for xi, v1, v2 in zip(x, vc, vw):
        ax.text(xi - wdt / 2, v1 + 20, f"{v1:,.0f}", ha="center", fontsize=8.5)
        ax.text(xi + wdt / 2, v2 + 20, f"{v2:,.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["組0（速い）\n最初の合図", "組1\n5分後", "組2（遅い）\n10分後"])
    ax.set_ylabel("組の人数（200回の平均）"); ax.set_ylim(0, max(vw) * 1.18)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("速さの幅を均等にすると、遅い組の人数がとても少なくなる")
    save(fig, f"a{NO}_group_sizes.png", SRC + "。申し込みの速さで分けた")

    # ---- 図3：置き方を変えた確かめ（幅均等÷人数均等） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    names = [r["variant"].replace("（3組・5分）", "").replace("（主な比べ）", "\n（主な比べ）") for r in rob]
    yy = np.arange(len(rob))
    ax.scatter([r["ot_ratio_width_over_count"] for r in rob], yy, color=BLUE, label="追い越しの数", zorder=3)
    ax.scatter([r["peak_ratio_width_over_count"] for r in rob], yy, color=ORANGE, marker="s", label="狭い区間の山", zorder=3)
    ax.axvline(1.0, color=GRAY, lw=1)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlabel("速さの幅を均等 ÷ 人数を均等（200回の平均どうしの比）")
    lo = min(min(r["ot_ratio_width_over_count"], r["peak_ratio_width_over_count"]) for r in rob)
    hi = max(max(r["ot_ratio_width_over_count"], r["peak_ratio_width_over_count"]) for r in rob)
    ax.set_xlim(min(0.9, lo - 0.05), hi + 0.08)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("1より右なら、人数を均等にした方が小さい")
    save(fig, f"a{NO}_checks.png", SRC + "。場の種は確かめに 235701〜235705")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
