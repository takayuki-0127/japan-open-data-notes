"""2382 「3回続けて失敗で終わり」を「通して4回の失敗で終わり」にすると、試す回数の合計と記録はどう変わるのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）。out_total=4 を足す（1つの高さで3回まで、3回続けて失敗で終わり、は残す）。
1大会の試した回数の合計の平均、記録の平均、通しての4回目の失敗で終わった人の割合を数える。
確かめ：通して3・5・6回、刻み2・5cm、1つの高さの上限を外した場合（tries・out_consec を99にして通しての失敗だけで終わる）。
場面の乱数は使わない（場面の種2382は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, ranks, pair_agree, field_check, q_inv, FIELD_EXPECTED, START,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2382）。企画132の共通の場（乱数 seed 2373）"


def end_reason(r, out_total, out_consec=3, tries=3):
    """終わった理由。記録の高さのあとの失敗（最後の高さでの失敗）は fails − fail_to_rec で、すべて続けての失敗。
    記録なしの人は fails がすべて最初の高さでの失敗。
    total_only：通しての失敗が上限に達し、最後の高さでの失敗は上限（続けて／1つの高さ）に届いていない
    both：同じ1回の失敗で両方に達した／consec：続けての失敗（1つの高さの上限）だけで終わった"""
    last = np.where(r["rec_i"] >= 0, r["fails"] - r["fail_to_rec"], r["fails"])
    lim = min(out_consec, tries)
    by_total = (r["fails"] >= out_total) if out_total is not None else np.zeros_like(last, bool)
    by_consec = last >= lim
    return {"total_only": float(np.mean(by_total & ~by_consec)), "both": float(np.mean(by_total & by_consec)),
            "consec_only": float(np.mean(~by_total & by_consec))}


def stats(b, r, base=None, out_total=None, out_consec=3, tries=3):
    tot = r["att"].sum(axis=1)
    s = {"att_per_meet": float(tot.mean()), "att_per_meet_q10": float(q_inv(tot, 0.1)),
         "att_per_meet_q90": float(q_inv(tot, 0.9)), "att_per_jumper": float(r["att"].mean()),
         "fails_per_meet": float(r["fails"].sum(axis=1).mean()),
         "clears_per_meet": float((r["att"] - r["fails"]).sum(axis=1).mean()),
         "mean_rec": float(np.nanmean(r["rec"])), "rec_minus_b": float(np.nanmean(r["rec"] - b)),
         "no_rec": int(np.isnan(r["rec"]).sum()), "pair_agree": float(pair_agree(b, ranks(r)).mean()),
         "max_att": int(r["att"].max())}
    s.update({"end_" + k: v for k, v in end_reason(r, out_total, out_consec, tries).items()})
    s["end_reached_total"] = s["end_total_only"] + s["end_both"]
    if base is not None:
        both = ~np.isnan(base["rec"]) & ~np.isnan(r["rec"])
        dr = r["rec"][both] - base["rec"][both]
        s["rec_diff_mean"] = float(np.nanmean(r["rec"]) - np.nanmean(base["rec"]))
        s["att_diff_per_meet"] = float(tot.mean() - base["att"].sum(axis=1).mean())
        s["fails_diff_per_meet"] = float(r["fails"].sum(axis=1).mean() - base["fails"].sum(axis=1).mean())
        s["clears_diff_per_meet"] = float((r["att"] - r["fails"]).sum(axis=1).mean() - (base["att"] - base["fails"]).sum(axis=1).mean())
        s["share_rec_lower"] = float(np.mean(dr < 0)); s["share_rec_higher"] = float(np.mean(dr > 0))
        s["mean_drop_when_lower"] = float(-dr[dr < 0].mean()) if (dr < 0).any() else 0.0
    return s


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    r0 = simulate(b, d, e)
    r4 = simulate(b, d, e, out_total=4)
    s0 = stats(b, r0)
    s4 = stats(b, r4, base=r0, out_total=4)
    dr = r4["rec"] - r0["rec"]
    lower_by_j = [float(np.mean(dr[:, i] < 0)) for i in range(24)]
    last4 = np.where(r4["rec_i"] >= 0, r4["fails"] - r4["fail_to_rec"], r4["fails"])
    cut = (r4["fails"] >= 4) & (last4 < 3)          # 通しての4回目の失敗だけで終わった人・大会
    s4["n_total_only"] = int(cut.sum())
    s4["n_rec_lower"] = int((dr < 0).sum())
    s4["share_lower_among_total_only"] = float((dr[cut] < 0).mean())
    s4["att_saved_by_total_only"] = float((r0["att"][cut] - r4["att"][cut]).mean())
    out["main"] = {"consec3": s0, "total4": s4,
                   "share_rec_lower_by_jumper": {f"J{i + 1:02d}": lower_by_j[i] for i in range(24)}}

    # ---- 確かめ ----
    rob = []
    for name, step, kw, base_kw in [
        ("通して3回", 3, dict(out_total=3), {}), ("通して4回（主な比べ）", 3, dict(out_total=4), {}),
        ("通して5回", 3, dict(out_total=5), {}), ("通して6回", 3, dict(out_total=6), {}),
        ("刻み2cm・通して4回", 2, dict(out_total=4), {}), ("刻み5cm・通して4回", 5, dict(out_total=4), {}),
        ("上限なし・通して3回", 3, dict(out_total=3, tries=99, out_consec=99), {}),
        ("上限なし・通して4回", 3, dict(out_total=4, tries=99, out_consec=99), {}),
        ("上限なし・通して5回", 3, dict(out_total=5, tries=99, out_consec=99), {}),
        ("上限なし・通して6回", 3, dict(out_total=6, tries=99, out_consec=99), {})]:
        hs = heights(START, step)
        rb = simulate(b, d, e, hs=hs)
        rr = simulate(b, d, e, hs=hs, **kw)
        sb = stats(b, rb)
        sr = stats(b, rr, base=rb, out_total=kw["out_total"], out_consec=kw.get("out_consec", 3), tries=kw.get("tries", 3))
        rob.append({"variant": name, "step": step, "out_total": kw["out_total"],
                    "per_height_cap": 0 if kw.get("tries", 3) == 99 else 3,
                    "base_att_per_meet": sb["att_per_meet"], "att_per_meet": sr["att_per_meet"],
                    "att_diff_per_meet": sr["att_diff_per_meet"],
                    "base_mean_rec": sb["mean_rec"], "mean_rec": sr["mean_rec"], "rec_diff_mean": sr["rec_diff_mean"],
                    "share_rec_lower": sr["share_rec_lower"], "share_rec_higher": sr["share_rec_higher"],
                    "end_total_only": sr["end_total_only"], "end_both": sr["end_both"],
                    "base_pair_agree": sb["pair_agree"], "pair_agree": sr["pair_agree"],
                    "no_rec": sr["no_rec"], "max_att": sr["max_att"]})
    out["robust"] = rob

    with open(RES / "a2382_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    t0s, t4s = r0["att"].sum(axis=1), r4["att"].sum(axis=1)
    with open(DATA / "meets_attempts.csv", "w", encoding="utf-8") as f:
        f.write("meet,att_total_consec3,att_total_total4,mean_rec_consec3,mean_rec_total4\n")
        for m in range(len(t0s)):
            f.write(f"{m + 1},{t0s[m]},{t4s[m]},{np.nanmean(r0['rec'][m]):.6f},{np.nanmean(r4['rec'][m]):.6f}\n")
    v, c = np.unique(dr[~np.isnan(dr)], return_counts=True)
    with open(DATA / "rec_change_counts.csv", "w", encoding="utf-8") as f:
        f.write("rec_change_cm,count\n")
        for vv, cc in zip(v, c):
            f.write(f"{vv:.0f},{cc}\n")

    # ---- 図1：試す回数と記録 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["3回続けて失敗\nで終わり", "通して4回の失敗\nでも終わり"]
    v1 = [s0["att_per_meet"], s4["att_per_meet"]]
    v2 = [s0["mean_rec"], s4["mean_rec"]]
    axes[0].bar([0, 1], v1, color=[BLUE, ORANGE], width=0.55)
    for i, vv in enumerate(v1):
        axes[0].text(i, vv + 4, f"{vv:.3f}回", ha="center", fontsize=9)
    axes[0].set_ylim(0, max(v1) * 1.18); axes[0].set_ylabel("1大会の試した回数の合計（24人、平均）", fontsize=9.5)
    axes[0].set_title(f"試す回数は{s0['att_per_meet'] - s4['att_per_meet']:.1f}回減る", fontsize=12)
    axes[1].bar([0, 1], v2, color=[BLUE, ORANGE], width=0.55)
    for i, vv in enumerate(v2):
        axes[1].text(i, vv + 0.05, f"{vv:.3f}cm", ha="center", fontsize=9)
    axes[1].set_ylim(196, 198.2); axes[1].set_ylabel("記録の平均（cm）", fontsize=9.5)
    axes[1].set_title("記録はほとんど動かない", fontsize=12)
    axes[1].text(0.02, 0.98, "縦軸は196cm から", transform=axes[1].transAxes, ha="left", va="top", fontsize=8, color=GRAY)
    for ax in axes:
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9)
    fig.suptitle("終わりの決まりを変える（1,000回の平均）", y=1.02)
    save(fig, "a2382_attempts_and_record.png", SRC)

    # ---- 図2：1人1大会の記録の変わり方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(v, c, width=2.2, color=[ORANGE if vv < 0 else BLUE for vv in v])
    for vv, cc in zip(v, c):
        ax.text(vv, cc * 1.15, f"{cc:,}", ha="center", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(0.8, c.max() * 4)
    ax.set_xticks(v)
    ax.set_xlabel("通して4回にしたときの記録の変わり（cm）")
    ax.set_ylabel("人・大会の数（対数の目盛り）")
    ax.set_title("同じ乱数で比べた1人1大会の記録の変わり（記録なしを除く）")
    save(fig, "a2382_rec_change.png", SRC)

    # ---- 図3：通しての回数を変える ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for cap, col, lb in ((3, BLUE, "1つの高さで3回・3回続けて失敗も残す"), (0, ORANGE, "通しての失敗だけで終わる")):
        xs = [x["out_total"] for x in rob if x["per_height_cap"] == cap and x["step"] == 3]
        ys = [x["att_per_meet"] for x in rob if x["per_height_cap"] == cap and x["step"] == 3]
        ax.plot(xs, ys, "o-", color=col, label=lb)
        for xx, yy in zip(xs, ys):
            if xx == 3 and cap == 0:
                continue
            if cap == 0:
                ax.text(xx - 0.07, yy + 2, f"{yy:.1f}", ha="right", fontsize=8.5, color=col)
            else:
                ax.text(xx + 0.05, yy - 7, f"{yy:.1f}", ha="left", fontsize=8.5, color=col)
    ax.axhline(s0["att_per_meet"], color=GRAY, ls="--", lw=1)
    ax.text(6.12, s0["att_per_meet"] + 1.5, f"共通の場\n{s0['att_per_meet']:.1f}回", fontsize=8.5, color=GRAY, va="bottom")
    ax.set_xlim(2.8, 6.6)
    ax.set_xticks([3, 4, 5, 6]); ax.set_xlabel("通しての失敗の上限（回）")
    ax.set_ylabel("1大会の試した回数の合計（平均）")
    ax.set_title("通しての失敗の上限と試す回数（刻み3cm）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2382_total_limit.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
