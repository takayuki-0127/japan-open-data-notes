"""2742 60秒の遅れの平均で追いかけ方を比べると、走り出した直後の1秒の遅れの山をどれだけ小さく読むのか？（カメラの遅れ）

企画162の共通の場（場の種2733、10通りの記録・各60秒・1秒60コマ）のまま、METHODS10 の10通りの追いかけ方で数える。
60秒の平均＝全コマ（10記録×3,601コマ）の遅れの平均。走り出し＝止まる→走る（28回）。
山＝走り出しの時刻から1秒の間（時刻が走り出し以上・走り出し＋1秒以下のコマ）の遅れの最大を28回で平均。
「小さく読む」＝60秒の平均÷山の平均（比）と、1−比 の%。
確かめ：山を見る長さ0.5秒・2秒、止まる→歩くも入れる（動き出し51回）、1秒30コマ。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, run, lag, events, field_check, FIELD_EXPECTED, METHODS10, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2742
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場、乱数 seed 2733"
R = lambda x, nd=4: round_half_up(x, nd)


def peaks(S, recs, kind="run_start", win=1.0):
    L = lag(S); out = []
    for i, r in enumerate(recs):
        T = S["T"][i]
        for te in events(r, kind):
            m = (T >= te - 1e-9) & (T <= te + win + 1e-9)
            out.append(float(L[i][m].max()))
    return np.array(out)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    recs = make_records()
    rows, robust = [], []
    per_event = []
    for nm, md in METHODS10:
        S = run(recs, "60", md)
        Lm = float(lag(S).mean())
        pk = peaks(S, recs, "run_start", 1.0)
        row = {"method": nm, "mean_60s": R(Lm), "peak_mean": R(pk.mean()), "n_run_start": len(pk),
               "peak_min": R(pk.min()), "peak_max": R(pk.max()),
               "ratio_mean_over_peak": R(Lm / pk.mean()), "under_pct": R((1 - Lm / pk.mean()) * 100)}
        rows.append(row)
        for j, v in enumerate(pk):
            per_event.append({"method": nm, "event": j + 1, "peak_1s": R(v)})
        rb = {"method": nm}
        for w in (0.5, 2.0):
            p = peaks(S, recs, "run_start", w)
            rb[f"ratio_win{w}"] = R(Lm / p.mean()); rb[f"peak_mean_win{w}"] = R(p.mean())
        p = peaks(S, recs, "start", 1.0)
        rb["n_start"] = len(p); rb["peak_mean_start"] = R(p.mean()); rb["ratio_start"] = R(Lm / p.mean())
        S30 = run(recs, "30", md)
        L30 = float(lag(S30).mean()); p30 = peaks(S30, recs, "run_start", 1.0)
        rb["mean_60s_fps30"] = R(L30); rb["peak_mean_fps30"] = R(p30.mean()); rb["ratio_fps30"] = R(L30 / p30.mean())
        robust.append(rb)
    out["main"] = {"methods": rows}
    ratios = [r["ratio_mean_over_peak"] for r in rows]
    imin, imax = int(np.argmin(ratios)), int(np.argmax(ratios))
    out["main"]["ratio_min"] = {"method": rows[imin]["method"], "ratio": ratios[imin]}
    out["main"]["ratio_max"] = {"method": rows[imax]["method"], "ratio": ratios[imax]}
    # 平均の順と山の順
    mr = np.argsort(np.argsort([r["mean_60s"] for r in rows], kind="stable"), kind="stable") + 1
    pr = np.argsort(np.argsort([r["peak_mean"] for r in rows], kind="stable"), kind="stable") + 1
    out["main"]["rank_mean"] = [int(x) for x in mr]; out["main"]["rank_peak"] = [int(x) for x in pr]
    out["main"]["same_rank"] = int((mr == pr).sum())
    out["robust"] = robust
    rng = {}
    for key in ("ratio_win0.5", "ratio_win2.0", "ratio_start", "ratio_fps30"):
        v = [r[key] for r in robust]
        rng[key] = {"min": min(v), "max": max(v), "lerp10": robust[1][key]}
    out["robust_range"] = rng

    # 図3用：記録の中で走り出しがある記録1つの遅れ（毎コマ10%）
    S10 = run(recs, "60", METHODS10[1][1])
    ev = [(i, te) for i, r in enumerate(recs) for te in events(r, "run_start")]
    i0, te0 = ev[0]
    L0 = lag(S10)[i0]; T0 = S10["T"][i0]
    trace = [{"t": R(T0[k], 6), "lag": R(L0[k], 6)} for k in range(len(T0))]
    out["trace"] = {"record": i0 + 1, "run_starts": [R(te, 2) for i, te in ev if i == i0],
                    "record_mean": R(L0.mean())}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "methods.csv", rows)
    write_csv(RES / "robust.csv", robust)
    write_csv(DATA / "peaks_per_run_start.csv", per_event)
    write_csv(DATA / "trace_lerp10.csv", trace)
    figs(rows, robust, trace, out)
    print(json.dumps(rows, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def figs(rows, robust, trace, out):
    names = [r["method"] for r in rows]
    # 図1：60秒の平均と走り出し直後1秒の山
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    y = np.arange(len(rows))[::-1]; h = 0.38
    ax.barh(y + h / 2, [r["peak_mean"] for r in rows], h, color=ORANGE, label="走り出し直後1秒の遅れの山（28回の平均）")
    ax.barh(y - h / 2, [r["mean_60s"] for r in rows], h, color=BLUE, label="60秒の遅れの平均")
    for yy, r in zip(y, rows):
        ax.text(r["peak_mean"] + 0.05, yy + h / 2, f"{r['peak_mean']:.4f}", va="center", fontsize=8)
        ax.text(r["mean_60s"] + 0.05, yy - h / 2, f"{r['mean_60s']:.4f}（{r['ratio_mean_over_peak']:.4f}倍）",
                va="center", fontsize=8, color=BLUE)
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlabel("遅れ（印と画面の真ん中の距離、単位）")
    ax.set_xlim(0, max(r["peak_mean"] for r in rows) * 1.28)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.set_title(f"60秒の平均は走り出し直後の山の{out['main']['ratio_min']['ratio']:.4f}〜{out['main']['ratio_max']['ratio']:.4f}倍", fontsize=12)
    save(fig, f"a{NO}_mean_vs_peak.png", SRC + "。かっこは60秒の平均÷山の平均。10通りの記録・1秒60コマ")

    # 図2：山を見る長さなどを変えた比
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    keys = [("ratio_mean_over_peak", "走り出し・1秒（主な比べ）", INK, "o"),
            ("ratio_win0.5", "走り出し・0.5秒", BLUE, "s"),
            ("ratio_win2.0", "走り出し・2秒", LIGHT, "D"),
            ("ratio_start", "止まる→歩くも入れる・1秒", ORANGE, "^"),
            ("ratio_fps30", "1秒30コマ・走り出し・1秒", GREEN, "v")]
    x = np.arange(len(rows))
    for j, (k, lb, c, mk) in enumerate(keys):
        v = [r[k] for r in rows] if k == "ratio_mean_over_peak" else [r[k] for r in robust]
        ax.plot(x + (j - 2) * 0.09, v, mk, color=c, label=lb, ms=6, ls="none")
    ax.axhline(1, color=GRAY, lw=0.8, ls="--")
    ax.set_xticks(x, [n.replace("・", "\n").replace("＋", "\n＋") for n in names], fontsize=7.6)
    ax.set_ylabel("60秒の平均÷山の平均")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, f"a{NO}_ratio_robust.png", SRC + "。1より小さいほど、60秒の平均が山を小さく読む")

    # 図3：記録の遅れの時間の並び（毎コマ10%）
    t = np.array([r["t"] for r in trace]); L = np.array([r["lag"] for r in trace])
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.plot(t, L, color=BLUE, lw=0.9, label="遅れ（毎コマ10%）")
    ax.axhline(out["trace"]["record_mean"], color=INK, lw=1.2, ls="--",
               label=f"この記録の60秒の平均 {out['trace']['record_mean']:.4f}")
    for k, te in enumerate(out["trace"]["run_starts"]):
        ax.axvspan(te, te + 1.0, color=ORANGE, alpha=0.25, lw=0, label="走り出しから1秒" if k == 0 else None)
    ax.set_xlabel("秒"); ax.set_ylabel("遅れ（単位）"); ax.set_xlim(0, 60); ax.set_ylim(0, L.max() * 1.45)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="upper right", ncol=3)
    ax.set_title(f"記録{out['trace']['record']}の遅れと、走り出しから1秒の範囲（毎コマ10%）", fontsize=11)
    save(fig, f"a{NO}_trace_record.png", SRC + "。1秒60コマ")


if __name__ == "__main__":
    main()
