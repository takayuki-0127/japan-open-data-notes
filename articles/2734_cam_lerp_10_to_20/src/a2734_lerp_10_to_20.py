"""2734 詰める割合を10%から20%にすると、歩く印への遅れは半分になるのか、何分の1になるのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。まっすぐ歩く印（1秒4単位）を、1秒60コマ・毎コマ a（5・10・20・30・50%）で追い、
落ち着いた遅れ（5秒以降の平均）と、10%に対する比を式 ((1−a)÷a)÷(0.9÷0.1) と比べる。
確かめ：1秒30コマ、10通りの記録（記録ごとの比も）、記録の作り直し5通り（種 273401〜273405）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_walk, run, lag, field_check, FIELD_EXPECTED, WALK, DT60, DT30, JUMP_T,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2734
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
AS = (0.05, 0.1, 0.2, 0.3, 0.5)


def formula(a, v, dt):
    """落ち着いた遅れの式：(1−a)×速さ×コマの時間÷a"""
    return (1 - a) * v * dt / a


def steady(S, t_from=5.0):
    return lag(S)[:, S["T"][0] >= t_from]


def walk_steady_mask(recs, T, settle=1.0):
    """記録の中で、歩く動きに入って settle 秒以上たち、跳んだ前後（跳んでいる間と着いてから1秒）でないコマ"""
    ms = []
    for r in recs:
        j = np.clip(np.searchsorted(r["t1"], T, side="left"), 0, len(r["t0"]) - 1)
        m = (np.abs(r["vx"][j]) == WALK) & (T - r["t0"][j] >= settle)
        for js in r["jumps"]:
            m &= ~((T > js) & (T < js + JUMP_T + 1.0))
        ms.append(m)
    return np.stack(ms)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：まっすぐ歩く・1秒60コマ・a ごと ----
    rows = []
    for mode, dt in (("60", DT60), ("30", DT30)):
        base = None
        for a in AS:
            S = run(rec_walk(), mode, {"kind": "lerp", "a": a})
            l = float(steady(S).mean())
            if a == 0.1:
                base = l
            rows.append({"fps": int(mode), "a_pct": int(round(a * 100)), "steady_lag": l, "formula": formula(a, WALK, dt),
                         "lag_sec": l / WALK})
        for r in rows:
            if r["fps"] == int(mode):
                r["ratio_to_10"] = r["steady_lag"] / base
                r["formula_ratio_to_10"] = r["formula"] / formula(0.1, WALK, dt)
    g = {(r["fps"], r["a_pct"]): r for r in rows}
    a_half = 1 / (1 + 0.5 * 0.9 / 0.1)   # (1−a)/a ＝ 4.5 となる a（式）
    S_half = run(rec_walk(), "60", {"kind": "lerp", "a": a_half})
    out["main"] = {
        "by_a": rows,
        "ratio_20_10": g[(60, 20)]["ratio_to_10"], "formula_ratio_20_10": (0.8 / 0.2) / (0.9 / 0.1),
        "times_smaller_20_10": 1 / g[(60, 20)]["ratio_to_10"],
        "ratio_20_10_fps30": g[(30, 20)]["ratio_to_10"],
        "a_for_half_formula": a_half, "a_for_half_steady_lag": float(steady(S_half).mean()),
    }
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：10通りの記録 ----
    recs = make_records()
    Ls = {}
    for a in AS:
        Ls[a] = lag(run(recs, "60", {"kind": "lerp", "a": a}))
    T = np.arange(3601) * DT60
    wm = walk_steady_mask(recs, T)
    per_rec = []
    for i in range(len(recs)):
        per_rec.append({"record": i + 1, "lag10": float(Ls[0.1][i].mean()), "lag20": float(Ls[0.2][i].mean()),
                        "ratio_20_10": float(Ls[0.2][i].mean() / Ls[0.1][i].mean()),
                        "stop_share_pct": float(100 * np.sum((recs[i]["t1"] - recs[i]["t0"])[recs[i]["vx"] == 0]) / 60)})
    rr = np.array([r["ratio_20_10"] for r in per_rec])
    out["records"] = {
        "lag_mean_by_a": {str(int(round(a * 100))): float(Ls[a].mean()) for a in AS},
        "ratio_to_10_by_a": {str(int(round(a * 100))): float(Ls[a].mean() / Ls[0.1].mean()) for a in AS},
        "ratio_20_10": float(Ls[0.2].mean() / Ls[0.1].mean()),
        "per_record_ratio_min": float(rr.min()), "per_record_ratio_max": float(rr.max()),
        "max_lag_10": float(Ls[0.1].max()), "max_lag_20": float(Ls[0.2].max()),
        "max_lag_ratio_20_10": float(Ls[0.2].max() / Ls[0.1].max()),
        "walk_steady_lag10": float(Ls[0.1][wm].mean()), "walk_steady_lag20": float(Ls[0.2][wm].mean()),
        "walk_steady_ratio_20_10": float(Ls[0.2][wm].mean() / Ls[0.1][wm].mean()), "walk_steady_n": int(wm.sum()),
    }
    ref = []
    for k in range(1, 6):
        rk = make_records(seed=NO * 100 + k)
        l10 = lag(run(rk, "60", {"kind": "lerp", "a": 0.1})); l20 = lag(run(rk, "60", {"kind": "lerp", "a": 0.2}))
        ref.append({"seed": NO * 100 + k, "lag10": float(l10.mean()), "lag20": float(l20.mean()),
                    "ratio_20_10": float(l20.mean() / l10.mean())})
    out["records_refield"] = ref
    print("records", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rws[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rws:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_a.csv", rows)
    wcsv(RES / "per_record.csv", per_rec)
    wcsv(RES / "refield.csv", ref)
    Sx = {a: run(rec_walk(), "60", {"kind": "lerp", "a": a}) for a in (0.1, 0.2)}
    with open(DATA / "lag_first1s.csv", "w", encoding="utf-8") as fo:
        fo.write("frame,t_sec,lag_a10,lag_a20\n")
        for k in range(61):
            fo.write(f"{k},{k * DT60:.6f},{lag(Sx[0.1])[0, k]:.6f},{lag(Sx[0.2])[0, k]:.6f}\n")

    # ---- 図1：割合ごとの落ち着いた遅れ（10% を1とした比） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    r60 = [g[(60, int(round(a * 100)))] for a in AS]
    x = np.arange(len(AS))
    ax.bar(x, [r["steady_lag"] for r in r60], color=[GRAY, BLUE, ORANGE, GRAY, GRAY], width=0.6)
    ax.axhline(r60[1]["steady_lag"] / 2, color=INK, ls=":", lw=1, zorder=0)
    ax.text(4.35, r60[1]["steady_lag"] / 2 + 0.02, "10%の半分（0.3）", ha="right", va="bottom", fontsize=9, color=INK)
    for xi, r in zip(x, r60):
        ax.text(xi, r["steady_lag"] + 0.03, f"{r['steady_lag']:.4f}\n（10%の{r['ratio_to_10']:.4f}倍）", ha="center", va="bottom", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_xticks(x, [f"{int(round(a * 100))}%" for a in AS])
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("毎コマ詰める割合"); ax.set_ylabel("落ち着いた遅れ（単位、5秒以降の平均）")
    ax.set_title("1秒4単位で歩く印への落ち着いた遅れ（1秒60コマ）")
    save(fig, f"a{NO}_lag_by_a.png", SRC + "。もとの数は results/by_a.csv")

    # ---- 図2：歩き出しから1秒の遅れ（10% と20%） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    tt = np.arange(61) * DT60
    ax.plot(tt, lag(Sx[0.1])[0, :61], color=BLUE, lw=2, label="毎コマ10%")
    ax.plot(tt, lag(Sx[0.2])[0, :61], color=ORANGE, lw=2, label="毎コマ20%")
    ax.axhline(0.6, color=BLUE, ls="--", lw=1); ax.axhline(0.3, color=INK, ls=":", lw=1); ax.axhline(formula(0.2, WALK, DT60), color=ORANGE, ls="--", lw=1)
    ax.text(1.0, 0.61, "式 0.6", color=BLUE, ha="right", va="bottom", fontsize=9)
    ax.text(1.0, 0.31, "0.6 の半分 0.3", color=INK, ha="right", va="bottom", fontsize=9)
    ax.text(1.0, formula(0.2, WALK, DT60) - 0.015, f"式 {formula(0.2, WALK, DT60):.4f}", color=ORANGE, ha="right", va="top", fontsize=9)
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 0.75)
    ax.set_xlabel("歩き出してからの時間（秒）"); ax.set_ylabel("遅れ（単位）")
    ax.set_title("20%にすると、落ち着いた遅れは半分（0.3）より下に来る")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_lag_first1s.png", SRC + "。もとの数は data/lag_first1s.csv")

    # ---- 図3：記録ごとの比 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    xr = np.arange(1, len(per_rec) + 1)
    ax.scatter(xr, rr, color=BLUE, s=40, zorder=3, label="10通りの記録（各60秒の遅れの平均の比）")
    xs = np.arange(12, 17)
    ax.scatter(xs, [r["ratio_20_10"] for r in ref], color=GREEN, marker="s", s=36, zorder=3, label="記録の作り直し5通り（各10記録）")
    ax.axhline(4 / 9, color=ORANGE, ls="--", lw=1.2); ax.axhline(0.5, color=INK, ls=":", lw=1)
    ax.text(16.6, 4 / 9 - 0.004, "式 4/9（0.4444）", color=ORANGE, ha="right", va="top", fontsize=9)
    ax.text(16.6, 0.5 + 0.002, "半分（0.5）", color=INK, ha="right", va="bottom", fontsize=9)
    ax.set_xticks(list(xr) + list(xs), [str(i) for i in xr] + [f"再{k}" for k in range(1, 6)], fontsize=9)
    ax.set_ylim(0.40, 0.52)
    ax.set_xlabel("記録（1〜10 は共通の場の記録、再1〜再5 は作り直し）"); ax.set_ylabel("20%の遅れ÷10%の遅れ")
    ax.set_title("止まる・走るまじりの記録でも、比は半分より小さい")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    save(fig, f"a{NO}_ratio_records.png", SRC + "。もとの数は results/per_record.csv・refield.csv")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
