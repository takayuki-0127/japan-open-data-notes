"""2695 入る2時間のうち最初の30分に全体の半分が来ると、窓口4つの預ける列はいちばん長いとき何人になるのか？（荷物の預かり）

企画158の共通の場（場の種2685、100日、来る人5,000・預ける3割・窓口4つ・空いた近い棚）で、入る時刻の形だけを変える。
first30_share=0.5：最初の30分に半分、残りの半分を90分に一様（同じ u_in を通す）。既定は2時間に一様。
預ける列（着いて、まだ窓口に着いていない人）のいちばん長いときの人数を、100日の平均・90%点・最大で数える。
場面の乱数は使わない（場面の種2695は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2695
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場、乱数 seed 2685、100日"


def line_max_at(arr, start):
    """列のいちばん長いときの人数と、そのとき（初めてその人数になった人の着いた時刻、秒）"""
    st = np.sort(start)
    L = (np.arange(len(arr)) + 1) - np.searchsorted(st, arr, side="right")
    k = int(np.argmax(L))
    return int(L[k]), float(arr[k])


def line_curve(arr, start, grid_s):
    a = np.sort(arr); s = np.sort(start)
    return np.searchsorted(a, grid_s, side="right") - np.searchsorted(s, grid_s, side="right")


def variant(days, **kw):
    lm, lt, dw, dwmax, dsv, dsv_first, dsv_last, waited, n30, load30 = [], [], [], [], [], [], [], [], [], []
    c = kw.get("c_in", 4)
    for D in days:
        B = build_day(D, **kw)
        start = B["t_in"] + B["dep_wait"]
        L, t = line_max_at(B["t_in"], start)
        assert L == B["dep_line_max"]
        lm.append(L); lt.append(t / 60)
        dw.append(B["dep_wait"].mean()); dwmax.append(B["dep_wait"].max() / 60)
        dsv.append(B["dep_svc"].mean()); waited.append(100 * np.mean(B["dep_wait"] > 0))
        dsv_first.append(B["dep_svc"][B["t_in"] < 1800].mean())
        dsv_last.append(B["dep_svc"][B["t_in"] >= 5400].mean())
        f30 = B["t_in"] < 1800
        n30.append(int(f30.sum()))
        load30.append(float(B["dep_svc"][f30].sum() / (1800 * c)))   # 最初の30分に来た人の預かる時間の合計÷（30分×窓口の数）
    lm = np.array(lm); lt = np.array(lt)
    return {"line_max_mean": float(lm.mean()), "line_max_q10": float(q_inv(lm, 0.1)), "line_max_q50": float(q_inv(lm, 0.5)),
            "line_max_q90": float(q_inv(lm, 0.9)), "line_max_max": int(lm.max()), "line_max_min": int(lm.min()),
            "peak_in_first30_pct": float(100 * np.mean(lt < 30)), "peak_in_last30_pct": float(100 * np.mean(lt >= 90)),
            "peak_time_min_q50": float(q_inv(lt, 0.5)),
            "dep_wait_mean_s": float(np.mean(dw)), "dep_wait_max_min": float(np.mean(dwmax)),
            "dep_waited_pct": float(np.mean(waited)), "dep_svc_mean_s": float(np.mean(dsv)),
            "dep_svc_first30_s": float(np.mean(dsv_first)), "dep_svc_last30_s": float(np.mean(dsv_last)),
            "n_first30_mean": float(np.mean(n30)), "load_first30": float(np.mean(load30))}, lm, lt


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    days = list(iter_field())

    base, lm_b, lt_b = variant(days)
    f50, lm_f, lt_f = variant(days, first30_share=0.5)
    out["main"] = {"uniform": base, "first30_half": f50,
                   "line_max_ratio": f50["line_max_mean"] / base["line_max_mean"],
                   "line_max_diff": f50["line_max_mean"] - base["line_max_mean"],
                   "days_front_longer_pct": float(100 * np.mean(lm_f > lm_b))}
    rob = [{"variant": "2時間に一様（既定）", "first30_share": 0.25, "c_in": 4, **base}]
    for s in (0.4, 0.5, 0.6):
        v = f50 if s == 0.5 else variant(days, first30_share=s)[0]
        rob.append({"variant": f"最初の30分に{int(s * 10)}割", "first30_share": s, "c_in": 4, **v})
    for c in (3, 5):
        rob.append({"variant": f"2時間に一様・窓口{c}つ", "first30_share": 0.25, "c_in": c, **variant(days, c_in=c)[0]})
        rob.append({"variant": f"最初の30分に5割・窓口{c}つ", "first30_share": 0.5, "c_in": c,
                    **variant(days, first30_share=0.5, c_in=c)[0]})
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "days_line_max.csv", "w", encoding="utf-8") as f:
        f.write("day,line_max_uniform,peak_min_uniform,line_max_first30_half,peak_min_first30_half\n")
        for d in range(len(days)):
            f.write(f"{d + 1},{lm_b[d]},{lt_b[d]:.6f},{lm_f[d]},{lt_f[d]:.6f}\n")
    grid = np.arange(0, 7201, 60.0)
    B0 = build_day(days[0]); B1 = build_day(days[0], first30_share=0.5)
    c0 = line_curve(B0["t_in"], B0["t_in"] + B0["dep_wait"], grid)
    c1 = line_curve(B1["t_in"], B1["t_in"] + B1["dep_wait"], grid)
    with open(DATA / "day1_line.csv", "w", encoding="utf-8") as f:
        f.write("min_after_open,line_uniform,line_first30_half\n")
        for g, a, b in zip(grid, c0, c1):
            f.write(f"{int(g // 60)},{int(a)},{int(b)}\n")

    # ---- 図1：入り方と窓口の数で、預ける列のいちばん長いとき ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sel = rob[:4]
    xs = np.arange(len(sel)); v = [r["line_max_mean"] for r in sel]; q9 = [r["line_max_q90"] for r in sel]
    ax.bar(xs, v, color=[BLUE, GRAY, ORANGE, GRAY], width=0.55, label="100日の平均")
    ax.scatter(xs, q9, color=INK, marker="_", s=300, zorder=3, label="90%点")
    for i, vv in enumerate(v):
        ax.text(i, q9[i] + 4, f"平均{vv:.2f}人\n90%点{q9[i]:.0f}人", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(["2時間に一様\n（既定）", "最初の30分に\n4割", "最初の30分に\n5割", "最初の30分に\n6割"])
    ax.set_ylim(0, max(q9) * 1.3); ax.set_ylabel("預ける列のいちばん長いとき（人）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("入る時刻の偏りと預ける列のいちばん長いとき（窓口4つ）", fontsize=12)
    save(fig, "a2695_line_max_by_share.png", SRC)

    # ---- 図2：1日目の預ける列の人数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.plot(grid / 60, c0, color=BLUE, lw=1.4, label="2時間に一様（既定）")
    ax.plot(grid / 60, c1, color=ORANGE, lw=1.4, label="最初の30分に5割")
    ax.axvline(30, color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel("開場からの分"); ax.set_ylabel("預ける列の人数（1分ごとの時点）")
    ax.set_xlim(0, 120); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("1日目の預ける列の人数", fontsize=12)
    save(fig, "a2695_day1_line.png", SRC + "の1日目。1分ごとの時点の人数で、いちばん長いときとは限らない")

    # ---- 図3：いちばん長いときが来た時刻 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    bins = np.arange(0, 121, 5)
    ax.hist(lt_b, bins=bins, color=BLUE, alpha=0.8, label="2時間に一様（既定）")
    ax.hist(lt_f, bins=bins, color=ORANGE, alpha=0.8, label="最初の30分に5割")
    ax.set_xlabel("預ける列がいちばん長くなった時刻（開場からの分）"); ax.set_ylabel("日数（100日のうち）")
    ax.set_xlim(0, 120)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center")
    ax.set_title("いちばん長いときはいつ来たか", fontsize=12)
    save(fig, "a2695_peak_time.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
