"""2718 技を1つ使うたびにほかの技の待ち時間が1秒縮む決まりを足すと、60秒の戦いで4つの技の使える回数の合計は何回増えるのか？（技の待ち時間）

企画160の共通の場（場の種2709）のまま、4つの技を1人で使う（simulate、既定は待ち時間の明けた順、動き1秒）。
足す決まり：技を1つ使うたびに、ほかの技の残りの待ち時間を refund_ms 縮める（明けている技はそのまま、明ける時刻は今より前にしない）。
主な値は乱数を使わない60秒の1回の戦い（作りどおりに決まる値）。共通の場の長さ100,000回の平均も並べる。
確かめ：縮める秒0.5・2秒（ほかに0.25・1.5・3秒）、効き目の大きい順、場を作り直す（seed 271801〜271805）。
60秒の戦いの使った時刻は、simulate と同じ決まりを1回ずつ進める trace で出し、回数が simulate と同じことを確かめる。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, simulate, round_half_up,
                    CD_MS, POWER, SKILLS, MOTION_MS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2718
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場、乱数 seed 2709"
R = round_half_up
L60 = np.array([60000], dtype=np.int64)
REFUNDS = (0, 250, 500, 1000, 1500, 2000, 3000)


def trace(L_ms, rule="ready", refund_ms=0, motion_ms=MOTION_MS):
    """simulate と同じ決まりで1回の戦いを進め、使った（時刻 ms, 技の番号0〜3）を返す"""
    ready = [0, 0, 0, 0]; free = 0; ev = []
    while True:
        t = max(free, min(ready))
        if t >= L_ms:
            break
        avail = [k for k in range(4) if ready[k] <= t]
        if rule == "ready":
            k = min(avail, key=lambda j: (ready[j], j))
        else:
            k = min(avail, key=lambda j: (-int(POWER[j]), j))
        ev.append((t, k))
        if refund_ms > 0:
            ready = [max(r - refund_ms, t) if r > t else r for r in ready]
        ready[k] = t + int(CD_MS[k])
        free = t + motion_ms
    return ev


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    F = make_field()
    L = F["L_ms"]
    got = field_check(F)
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    # ---- 60秒の1回の戦い ----
    rows60 = []
    for rule in ("ready", "power"):
        for rf in REFUNDS:
            c, tot = simulate(L60, rule=rule, refund_ms=rf)
            ev = trace(60000, rule, rf)
            tc = np.bincount([k for _, k in ev], minlength=4)
            assert (tc == c[0]).all()
            idle = 60000 - len(ev) * MOTION_MS
            rows60.append({"rule": rule, "refund_ms": rf, **{f"uses_{i + 1}": int(c[0, i]) for i in range(4)},
                           "uses_sum": int(c[0].sum()), "power_total": int(tot[0]), "idle_ms_after_motion": idle})
    base = next(r for r in rows60 if r["rule"] == "ready" and r["refund_ms"] == 0)
    one = next(r for r in rows60 if r["rule"] == "ready" and r["refund_ms"] == 1000)
    pb = next(r for r in rows60 if r["rule"] == "power" and r["refund_ms"] == 0)
    p1 = next(r for r in rows60 if r["rule"] == "power" and r["refund_ms"] == 1000)
    main_r = {"L60_counts0": [base[f"uses_{i}"] for i in range(1, 5)], "L60_counts1": [one[f"uses_{i}"] for i in range(1, 5)],
              "L60_sum0": base["uses_sum"], "L60_sum1": one["uses_sum"], "L60_sum_up": one["uses_sum"] - base["uses_sum"],
              "L60_up_by_skill": [one[f"uses_{i}"] - base[f"uses_{i}"] for i in range(1, 5)],
              "L60_total0": base["power_total"], "L60_total1": one["power_total"],
              "L60_total_up_pct": R((one["power_total"] / base["power_total"] - 1) * 100, 4),
              "L60_max_by_motion": 60, "L60_idle_ms0": base["idle_ms_after_motion"], "L60_idle_ms1": one["idle_ms_after_motion"],
              "power_L60_sum": [pb["uses_sum"], p1["uses_sum"]], "power_L60_total": [pb["power_total"], p1["power_total"]],
              "refund_L60_sum": {str(r["refund_ms"]): r["uses_sum"] for r in rows60 if r["rule"] == "ready"}}
    ev0, ev1 = trace(60000, "ready", 0), trace(60000, "ready", 1000)
    main_r["L60_first10_t_s_0"] = [[round(t / 1000, 1), k + 1] for t, k in ev0[:10]]
    main_r["L60_first10_t_s_1"] = [[round(t / 1000, 1), k + 1] for t, k in ev1[:10]]

    # ---- 共通の場の長さ 100,000回 ----
    rowsF = []
    for rule in ("ready", "power"):
        for rf in (0, 500, 1000, 2000):
            c, tot = simulate(L, rule=rule, refund_ms=rf)
            rowsF.append({"rule": rule, "refund_ms": rf, **{f"uses_mean_{i + 1}": R(c[:, i].mean(), 4) for i in range(4)},
                          "uses_sum_mean": R(c.sum(1).mean(), 4), "power_total_mean": R(tot.mean(), 4), "_sum": c.sum(1), "_tot": tot})
    f0 = next(r for r in rowsF if r["rule"] == "ready" and r["refund_ms"] == 0)
    f1 = next(r for r in rowsF if r["rule"] == "ready" and r["refund_ms"] == 1000)
    up = f1["_sum"] - f0["_sum"]
    main_r.update({"field_sum_mean0": f0["uses_sum_mean"], "field_sum_mean1": f1["uses_sum_mean"],
                   "field_sum_up_pct": R((f1["_sum"].mean() / f0["_sum"].mean() - 1) * 100, 4),
                   "field_sum_up_mean": R(up.mean(), 4), "field_sum_up_min_max": [int(up.min()), int(up.max())],
                   "field_share_up_le0_pct": R((up <= 0).mean() * 100, 3),
                   "field_total_mean0": f0["power_total_mean"], "field_total_mean1": f1["power_total_mean"],
                   "field_total_up_pct": R((f1["_tot"].mean() / f0["_tot"].mean() - 1) * 100, 4),
                   "field_counts_mean0": [f0[f"uses_mean_{i}"] for i in range(1, 5)],
                   "field_counts_mean1": [f1[f"uses_mean_{i}"] for i in range(1, 5)]})
    # 長さの帯ごとの増え（data）
    edges = np.array([30, 45, 60, 90, 120, 180, 240, 300.01]) * 1000
    band = np.digitize(L, edges) - 1
    band_rows = []
    for b in range(len(edges) - 1):
        m = band == b
        band_rows.append({"L_from_s": int(edges[b] / 1000), "L_to_s": int(round(edges[b + 1] / 1000)), "n": int(m.sum()),
                          "sum_mean0": R(f0["_sum"][m].mean(), 4), "sum_mean1": R(f1["_sum"][m].mean(), 4),
                          "up_pct": R((f1["_sum"][m].mean() / f0["_sum"][m].mean() - 1) * 100, 4)})

    # ---- 場を作り直す ----
    refield = []
    for k in range(1, 6):
        Lk = make_field(seed=NO * 100 + k)["L_ms"]
        a, _ = simulate(Lk); b, _ = simulate(Lk, refund_ms=1000)
        refield.append({"seed": NO * 100 + k, "L_mean_s": R(Lk.mean() / 1000, 4), "sum_mean0": R(a.sum(1).mean(), 4),
                        "sum_mean1": R(b.sum(1).mean(), 4), "up_pct": R((b.sum(1).mean() / a.sum(1).mean() - 1) * 100, 4)})

    for r in rowsF:
        r.pop("_sum"); r.pop("_tot")
    out = {"no": NO, "field_check": fc, "main": main_r, "L60_by_refund": rows60, "field_by_refund": rowsF,
           "field_by_length_band": band_rows, "refield": refield,
           "run_note": "乱数はこの場面では引かない（共通の場の戦いの長さだけを使う）"}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "L60_by_refund.csv", rows60)
    wcsv(RES / "field_by_refund.csv", rowsF)
    wcsv(RES / "refield.csv", refield)
    wcsv(DATA / "field_by_length_band.csv", band_rows)
    with open(DATA / "L60_uses_time.csv", "w", encoding="utf-8") as f:
        f.write("refund_ms,use_no,t_s,skill\n")
        for rf, ev in ((0, ev0), (1000, ev1)):
            for i, (t, k) in enumerate(ev):
                f.write(f"{rf},{i + 1},{t / 1000:.1f},{SKILLS[k]}\n")

    # ---- 図1：60秒の戦いで使った時刻 ----
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 4.8), sharex=True)
    cols = [GRAY, BLUE, ORANGE, GREEN]
    for ax, ev, ttl in ((axes[0], ev0, f"決まりなし（合計{base['uses_sum']}回）"),
                        (axes[1], ev1, f"使うたびにほかの技を1秒縮める（合計{one['uses_sum']}回）")):
        for k in range(4):
            ts = [t / 1000 for t, kk in ev if kk == k]
            ax.scatter(ts, [3 - k] * len(ts), s=26, color=cols[k], marker="|" if k == 0 else "o", linewidths=1.6)
            ax.text(61.0, 3 - k, f"{len(ts)}回", va="center", fontsize=9)
        ax.set_yticks(range(4)); ax.set_yticklabels([f"{SKILLS[k]}（{CD_MS[k] // 1000}秒）" for k in range(3, -1, -1)])
        ax.set_ylim(-0.6, 3.6); ax.set_title(ttl, fontsize=11, loc="left")
    axes[1].set_xlim(-1, 64); axes[1].set_xlabel("使った時刻（秒）")
    fig.suptitle("60秒の戦いで4つの技を使った時刻（待ち時間の明けた順）", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_timeline_60s.png", SRC + "。乱数を使わない1回の戦い。動き1秒の間はどの技も使えない")

    # ---- 図2：技ごとの回数 60秒と共通の場の平均 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    xx = np.arange(4); wd = 0.36
    for ax, a, b, ttl, fmt in ((axes[0], main_r["L60_counts0"], main_r["L60_counts1"], "60秒の戦い", "{:.0f}"),
                               (axes[1], main_r["field_counts_mean0"], main_r["field_counts_mean1"], "共通の場の長さ（100,000回の平均）", "{:.2f}")):
        ax.bar(xx - wd / 2, a, wd, color=LIGHT, label="決まりなし")
        ax.bar(xx + wd / 2, b, wd, color=BLUE, label="ほかの技を1秒縮める")
        top = max(max(a), max(b))
        for i in range(4):
            ax.text(xx[i] - wd / 2, a[i] + top * 0.015, fmt.format(a[i]), ha="center", fontsize=8)
            ax.text(xx[i] + wd / 2, b[i] + top * 0.015, fmt.format(b[i]), ha="center", fontsize=8)
        ax.set_xticks(xx); ax.set_xticklabels(SKILLS); ax.set_ylim(0, top * 1.15)
        ax.set_title(ttl, fontsize=11)
    axes[0].set_ylabel("使える回数（回）")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig, f"a{NO}_by_skill.png", SRC)

    # ---- 図3：縮める秒と60秒の回数の合計 ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    xs = [r["refund_ms"] / 1000 for r in rows60 if r["rule"] == "ready"]
    ys = [r["uses_sum"] for r in rows60 if r["rule"] == "ready"]
    yp = [r["uses_sum"] for r in rows60 if r["rule"] == "power"]
    ax.plot(xs, ys, "o-", color=BLUE, label="待ち時間の明けた順")
    ax.plot(xs, yp, "s--", color=ORANGE, label="効き目の大きい順")
    for x_, y_ in zip(xs, ys):
        ax.text(x_, y_ + 1.2, f"{y_}", ha="center", fontsize=8.5, color=BLUE)
    for x_, y_ in zip(xs, yp):
        ax.text(x_, y_ - 2.8, f"{y_}", ha="center", fontsize=8.5, color=ORANGE)
    ax.axhline(60, color=GRAY, lw=0.8, ls=":")
    ax.text(0.02, 60.8, "動き1秒で決まる上限（60回）", fontsize=8.5, color=GRAY)
    ax.set_xlabel("1回使うごとにほかの技を縮める秒（秒）"); ax.set_ylabel("60秒の回数の合計（回）")
    ax.set_ylim(0, 66); ax.set_xticks(xs)
    ax.set_title("縮める秒ごとの、60秒の戦いの4つの技の回数の合計")
    ax.legend(frameon=False, loc="lower right")
    save(fig, f"a{NO}_by_refund_sec.png", SRC + "。乱数を使わない1回の戦い")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
