"""2691 途中で帰る人が2割いると、終わったあとの受け取りの山は何人減り、列が消える時刻は何分早まるのか？（荷物の預かり）

企画158の共通の場（場の種2685、100日、来る人5,000・預ける3割・窓口4つ・空いた近い棚）で、
early_q=0.2（u_early < 0.2 の人は催しの3時間に一様の時刻に受け取る）と、途中で帰る人なし（共通の場）を、
同じ人・同じ乱数で比べる。「受け取りの山」＝終わったあとに受け取りに来る人数と、受け取りの列のいちばん長いときの人数。
確かめ：途中で帰る割合1割・3割、途中で帰る時刻を最後の1時間（終わる前の60分）に一様に寄せる置き方。
この場面は新しい乱数を使わない（場面の種2691は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, field_check, q_inv, fifo, line_max, tri_inv, FIELD_EXPECTED,
                    ENTRY_S, EVENT_S, END_S, COUNTERS, RET_BASE, LOOK_S, WALK_MPS, WAIT_EPS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2691）。企画158の共通の場（乱数 seed 2685、100日）"
GRID = np.arange(-180, 181) * 60.0      # 終わる3時間前〜終わってから3時間、1分ごと（列の長さの図）


def ret_day(D, q, last_hour=False):
    """返す側の1日（build_day の policy="near"・batch=1 と同じ作り）。
    last_hour=True なら途中で帰る時刻を終わる前の60分に一様にする（確かめ）"""
    B = build_day(D)                                  # 預ける側と置いた場所（途中で帰る人がいても変わらない）
    idx = B["idx"]; n = B["n"]; dist = B["dist"]
    t_out = END_S + tri_inv(D["u_out"][idx])
    early = D["u_early"][idx] < q
    et = (END_S - 3600.0 + 3600.0 * D["u_etime"][idx]) if last_hour else (ENTRY_S + EVENT_S * D["u_etime"][idx])
    t_out = np.where(early, et, t_out)
    hand = RET_BASE * D["h_out"][idx]
    lookv = np.full(n, LOOK_S)
    r = np.argsort(t_out, kind="stable")
    r_svc = hand[r] + lookv[r] + 2.0 * dist[r] / WALK_MPS
    s_, e_, _ = fifo(t_out[r], r_svc, COUNTERS)
    r_start = np.empty(n); r_end = np.empty(n)
    r_start[r] = s_; r_end[r] = e_
    r_wait = r_start - t_out
    waited = r_wait > WAIT_EPS
    clear = (r_end[waited].max() - END_S) if waited.any() else 0.0
    return {"n": n, "t_out": t_out, "early": early, "ret_wait": r_wait, "ret_start": r_start, "ret_end": r_end,
            "ret_svc": r_end - r_start, "clear_s": max(clear, 0.0), "ret_line_max": line_max(t_out[r], s_)}


def stats(B):
    after = B["t_out"] >= END_S
    e = B["early"]
    svc_after = float(B["ret_svc"][after].mean())
    return {"n": B["n"], "after_end": int(after.sum()), "early": int(e.sum()),
            "line_max": B["ret_line_max"], "clear_min": B["clear_s"] / 60,
            "wait_after_min": float(B["ret_wait"][after].mean() / 60),
            "wait_all_min": float(B["ret_wait"].mean() / 60),
            "early_waited_share": float((B["ret_wait"][e] > WAIT_EPS).mean()) if e.any() else 0.0,
            "early_wait_mean_s": float(B["ret_wait"][e].mean()) if e.any() else 0.0,
            "svc_after_s": svc_after,
            "guide_min": int(after.sum()) * svc_after / COUNTERS / 60}


def line_curve(B):
    """GRID の各時刻の受け取りの列の長さ（着いて、まだ窓口に着いていない人）"""
    t = END_S + GRID
    return (np.searchsorted(np.sort(B["t_out"]), t, side="right") - np.searchsorted(np.sort(B["ret_start"]), t, side="right"))


def agg(lst):
    d = {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
    cl = np.array([x["clear_min"] for x in lst])
    d["clear_q10"] = float(q_inv(cl, 0.1)); d["clear_q90"] = float(q_inv(cl, 0.9))
    d["clear_min_day"] = float(cl.min()); d["clear_max_day"] = float(cl.max())
    return d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    variants = [("q00", 0.0, False), ("q10", 0.1, False), ("q20", 0.2, False), ("q30", 0.3, False), ("q20_last1h", 0.2, True)]
    rows = {v[0]: [] for v in variants}
    curve = {"q00": np.zeros(len(GRID)), "q20": np.zeros(len(GRID)), "q20_last1h": np.zeros(len(GRID))}
    same = True
    early_end = {"q20": [], "q20_last1h": []}   # 途中で帰る人のうち、いちばん遅く受け取り終わる人の時刻−終わり（秒）
    after_same_days = 0                          # 終わったあとに来た人の窓口に着く時刻が、3時間に一様と最後の1時間とで同じだった日
    for D in iter_field():
        starts = {}
        for name, q, lh in variants:
            B = ret_day(D, q, lh)
            if name in early_end:
                early_end[name].append(float(B["ret_end"][B["early"]].max() - END_S))
                starts[name] = B["ret_start"][B["t_out"] >= END_S]
            if name in ("q00", "q20"):          # 自分の作りが build_day と同じ値になることの確かめ
                C = build_day(D, early_q=q)
                same &= bool(np.array_equal(B["ret_end"], C["ret_end"]) and B["clear_s"] == C["clear_s"]
                             and B["ret_line_max"] == C["ret_line_max"])
            rows[name].append(stats(B))
            if name in curve:
                curve[name] += line_curve(B)
        after_same_days += int(np.array_equal(starts["q20"], starts["q20_last1h"]))
    print("days", round(time.time() - t0, 1), same)

    A = {k: agg(v) for k, v in rows.items()}
    b, e = A["q00"], A["q20"]
    clear_diff_day = np.array([x["clear_min"] - y["clear_min"] for x, y in zip(rows["q00"], rows["q20"])])
    out["main"] = {
        "base": b, "early20": e,
        "after_end_drop": b["after_end"] - e["after_end"],
        "after_end_drop_pct": 100 * (1 - e["after_end"] / b["after_end"]),
        "formula_after_end_drop": b["n"] * 0.2,
        "line_max_drop": b["line_max"] - e["line_max"],
        "line_max_drop_pct": 100 * (1 - e["line_max"] / b["line_max"]),
        "clear_earlier_min": b["clear_min"] - e["clear_min"],
        "clear_earlier_by_day": {"mean": float(clear_diff_day.mean()), "q10": float(q_inv(clear_diff_day, 0.1)),
                                 "q90": float(q_inv(clear_diff_day, 0.9)), "min": float(clear_diff_day.min()),
                                 "max": float(clear_diff_day.max())},
        "clear_ratio": e["clear_min"] / b["clear_min"],
        "own_build_equals_build_day": same,
        "early_end_check": {k: {"max_s": float(np.max(v)), "mean_s": float(np.mean(v)),
                                "days_after_end": int(np.sum(np.array(v) > 0))} for k, v in early_end.items()},
        "after_end_start_same_days_uniform_vs_last1h": after_same_days,
    }
    labels = {"q00": "途中で帰る人なし（共通の場）", "q10": "1割", "q20": "2割（主な比べ）", "q30": "3割",
              "q20_last1h": "2割・最後の1時間に帰る"}
    rb = []
    for k in rows:
        a = A[k]
        rb.append({"variant": labels[k], "after_end": a["after_end"], "after_end_drop": b["after_end"] - a["after_end"],
                   "line_max": a["line_max"], "line_max_drop": b["line_max"] - a["line_max"],
                   "clear_min": a["clear_min"], "clear_earlier_min": b["clear_min"] - a["clear_min"],
                   "clear_q10": a["clear_q10"], "clear_q90": a["clear_q90"],
                   "guide_min": a["guide_min"], "wait_after_min": a["wait_after_min"],
                   "early_waited_pct": 100 * a["early_waited_share"], "early_wait_mean_s": a["early_wait_mean_s"]})
    out["robust"] = rb

    with open(RES / "a2691_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rb)
    cv = [{"min_from_end": int(g // 60), "line_none": float(curve["q00"][i] / 100), "line_early20": float(curve["q20"][i] / 100),
           "line_early20_last1h": float(curve["q20_last1h"][i] / 100)} for i, g in enumerate(GRID)]
    wcsv(DATA / "line_by_minute.csv", cv)
    daily = [{"day": i + 1, "after_end_none": x["after_end"], "after_end_early20": y["after_end"],
              "line_max_none": x["line_max"], "line_max_early20": y["line_max"],
              "clear_none": x["clear_min"], "clear_early20": y["clear_min"]}
             for i, (x, y) in enumerate(zip(rows["q00"], rows["q20"]))]
    wcsv(DATA / "daily.csv", daily)

    # ---- 図1：受け取りの山（人数と列のいちばん長いとき） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["途中で帰る\n人なし", "途中で帰る\n人が2割"]
    for ax, v, yl, tt in [(axes[0], [b["after_end"], e["after_end"]], "終わったあとに受け取りに来る人数", "終わったあとに来る人"),
                          (axes[1], [b["line_max"], e["line_max"]], "受け取りの列のいちばん長いとき（人）", "列のいちばん長いとき")]:
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, f"{vv:,.2f}人", ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    fig.suptitle("途中で帰る人が2割いると、来る人は2割、列のいちばん長いときは25%ほど減る", y=1.02)
    save(fig, "a2691_peak.png", SRC + "。100日の日ごとの値の平均")

    # ---- 図2：列の長さの動き ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    mm = GRID / 60
    ax.plot(mm, [c["line_none"] for c in cv], color=BLUE, lw=2, label="途中で帰る人なし")
    ax.plot(mm, [c["line_early20"] for c in cv], color=ORANGE, lw=2, label="途中で帰る人が2割（催しの3時間に一様）")
    ax.plot(mm, [c["line_early20_last1h"] for c in cv], color=GREEN, lw=1.4, ls="--", label="2割が最後の1時間に帰る")
    ax.axvline(0, color=GRAY, lw=1, ls=":")
    ax.text(-2, 1100, "終わり", fontsize=8.5, color=INK, ha="right")
    ax.set_xlim(-60, 180); ax.set_ylim(0, None)
    ax.set_xlabel("終わってからの時刻（分。負は終わる前）"); ax.set_ylabel("受け取りの列の長さ（人、100日の平均）")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("途中で帰る人は列にほとんど並ばず、終わったあとの列だけが短くなる")
    save(fig, "a2691_line_over_time.png", SRC + "。1分ごとの時刻の列の長さを100日で平均。2割の2本は重なる")

    # ---- 図3：割合ごとの列が消えるまで ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    order = ["q00", "q10", "q20", "q30", "q20_last1h"]
    x = np.arange(len(order))
    cm = [A[k]["clear_min"] for k in order]
    ax.bar(x, cm, 0.6, color=[BLUE, LIGHT, ORANGE, LIGHT, GREEN])
    ax.errorbar(x, cm, yerr=[[A[k]["clear_min"] - A[k]["clear_q10"] for k in order], [A[k]["clear_q90"] - A[k]["clear_min"] for k in order]],
                fmt="none", ecolor=INK, capsize=4, lw=1)
    ax.plot(x, [A[k]["guide_min"] for k in order], "o", color=INK, ms=5, label="目安：終わったあとに来る人数×返す1件÷窓口4つ")
    for xi, v in zip(x, cm):
        ax.text(xi + 0.32, v, f"{v:.1f}分", ha="left", va="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["なし", "1割", "2割", "3割", "2割・最後の\n1時間に帰る"], fontsize=9)
    ax.set_xlabel("途中で帰る人の割合"); ax.set_ylabel("受け取りの列が消えるまで（分）"); ax.set_ylim(0, max(cm) * 1.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("途中で帰る人の割合に合わせて、列が消える時刻は早まる")
    save(fig, "a2691_clear_by_share.png", SRC + "。棒は100日の平均、線は10%点〜90%点")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
