"""2735 同じ毎コマ10%でも、1秒60コマと30コマとで、走る印への遅れは何倍違うのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。まっすぐ走る印（1秒8単位）を、毎コマ10%のまま1秒60コマと30コマで追い、
落ち着いた遅れ（5秒以降の平均）の比を式 (1−a)×速さ×コマの時間÷a と比べる。
確かめ：歩く印、a＝20%、10通りの記録（動きの種類ごと・記録ごと）、記録の作り直し5通り（種 273501〜273505）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_walk, rec_run, run, lag, field_check, FIELD_EXPECTED, LERP10, WALK, RUN,
                    DT60, DT30, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2735
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
KINDS = ("止まる", "歩く", "走る")


def formula(a, v, dt):
    """落ち着いた遅れの式：(1−a)×速さ×コマの時間÷a"""
    return (1 - a) * v * dt / a


def steady(S, t_from=5.0):
    return lag(S)[:, S["T"][0] >= t_from]


def kind_of_frames(rec, T):
    """各コマの時刻の動きの種類（0 止まる・1 歩く・2 走る）"""
    j = np.clip(np.searchsorted(rec["t1"], T, side="left"), 0, len(rec["t0"]) - 1)
    return np.rint(np.abs(rec["vx"][j]) / WALK).astype(int)   # 0・4・8 → 0・1・2


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ・確かめ：走る（8）と歩く（4）、a＝10%・20%、60コマと30コマ ----
    rows = []
    for name, rec, v in (("走る", rec_run(), RUN), ("歩く", rec_walk(), WALK)):
        for a in (0.1, 0.2):
            r = {"mark": name, "speed": v, "a_pct": int(round(a * 100))}
            for mode, dt in (("60", DT60), ("30", DT30)):
                S = run(rec, mode, {"kind": "lerp", "a": a})
                Ls = steady(S)[0]; L = lag(S)[0]
                f = formula(a, v, dt)
                k99 = int(np.argmax(L >= 0.99 * f))
                r[f"lag{mode}"] = float(Ls.mean()); r[f"formula{mode}"] = f
                r[f"lag{mode}_sec"] = float(Ls.mean() / v)
                r[f"frames_to_99pct_{mode}"] = k99; r[f"sec_to_99pct_{mode}"] = float(S["T"][0, k99])
            r["ratio_30_60"] = r["lag30"] / r["lag60"]
            rows.append(r)
    out["main"] = {"run_a10": rows[0], "ratio_30_60": rows[0]["ratio_30_60"],
                   "formula_ratio_30_60": formula(0.1, RUN, DT30) / formula(0.1, RUN, DT60)}
    out["fixed_marks"] = rows
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：10通りの記録 ----
    recs = make_records()
    S60 = run(recs, "60", LERP10); S30 = run(recs, "30", LERP10)
    L60, L30 = lag(S60), lag(S30)
    T60, T30 = S60["T"][0], S30["T"][0]
    by_kind = []
    for k in range(3):
        m60 = np.stack([kind_of_frames(r, T60) == k for r in recs]); m60[:, 0] = False
        m30 = np.stack([kind_of_frames(r, T30) == k for r in recs]); m30[:, 0] = False
        a60, a30 = float(L60[m60].mean()), float(L30[m30].mean())
        by_kind.append({"kind": KINDS[k], "lag60": a60, "lag30": a30, "ratio_30_60": a30 / a60,
                        "frames60": int(m60.sum()), "frames30": int(m30.sum()),
                        "time_share_pct": float(100 * m60.sum() / (L60.shape[0] * (L60.shape[1] - 1)))})
    # 動いているコマのうち、動きの始めから1.5秒以上たち、跳んだ前後（跳んでいる間と着いてから1.5秒）でないコマ
    def settled(T, settle=1.5):
        ms = []
        for r in recs:
            j = np.clip(np.searchsorted(r["t1"], T, side="left"), 0, len(r["t0"]) - 1)
            m = (r["vx"][j] != 0) & (T - r["t0"][j] >= settle)
            for js in r["jumps"]:
                m &= ~((T > js) & (T < js + 0.8 + settle))
            ms.append(m)
        return np.stack(ms)
    s60, s30 = settled(T60), settled(T30)
    moving_settled = {}
    for k in (1, 2):
        k60 = np.stack([kind_of_frames(r, T60) == k for r in recs]) & s60
        k30 = np.stack([kind_of_frames(r, T30) == k for r in recs]) & s30
        moving_settled[KINDS[k]] = {"lag60": float(L60[k60].mean()), "lag30": float(L30[k30].mean()),
                                    "ratio_30_60": float(L30[k30].mean() / L60[k60].mean()), "frames60": int(k60.sum())}
    per_rec = [{"record": i + 1, "lag60": float(L60[i].mean()), "lag30": float(L30[i].mean()),
                "ratio_30_60": float(L30[i].mean() / L60[i].mean())} for i in range(len(recs))]
    rr = np.array([r["ratio_30_60"] for r in per_rec])
    # 止まっているコマの遅れ0 の割合（印が止まっていて、画面がほぼ追いついたコマ）
    stop60 = np.stack([kind_of_frames(r, T60) == 0 for r in recs])
    out["records"] = {"lag60": float(L60.mean()), "lag30": float(L30.mean()), "ratio_30_60": float(L30.mean() / L60.mean()),
                      "max60": float(L60.max()), "max30": float(L30.max()), "max_ratio": float(L30.max() / L60.max()),
                      "per_record_ratio_min": float(rr.min()), "per_record_ratio_max": float(rr.max()),
                      "stop_frames_lag_below_001_pct_60": float(100 * np.mean(L60[stop60] < 0.01)),
                      "by_kind": by_kind, "moving_settled": moving_settled}
    ref = []
    for k in range(1, 6):
        rk = make_records(seed=NO * 100 + k)
        l60 = lag(run(rk, "60", LERP10)).mean(); l30 = lag(run(rk, "30", LERP10)).mean()
        ref.append({"seed": NO * 100 + k, "lag60": float(l60), "lag30": float(l30), "ratio_30_60": float(l30 / l60)})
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
    wcsv(RES / "fixed_marks.csv", rows)
    wcsv(RES / "by_kind.csv", by_kind)
    wcsv(RES / "per_record.csv", per_rec)
    wcsv(RES / "refield.csv", ref)
    Sr60 = run(rec_run(), "60", LERP10); Sr30 = run(rec_run(), "30", LERP10)
    with open(DATA / "run_lag_first2s.csv", "w", encoding="utf-8") as fo:
        fo.write("fps,frame,t_sec,mark_x,camera_x,lag\n")
        for S, fps, K in ((Sr60, 60, 121), (Sr30, 30, 61)):
            for k in range(K):
                fo.write(f"{fps},{k},{S['T'][0, k]:.6f},{S['P'][0, k, 0]:.6f},{S['C'][0, k, 0]:.6f},{lag(S)[0, k]:.6f}\n")
    # 記録1 の最初の20秒（図3）
    with open(DATA / "record1_first20s.csv", "w", encoding="utf-8") as fo:
        fo.write("fps,t_sec,lag\n")
        for S, L, fps in ((S60, L60, 60), (S30, L30, 30)):
            m = S["T"][0] <= 20 + 1e-9
            for t, l in zip(S["T"][0][m], L[0][m]):
                fo.write(f"{fps},{t:.6f},{l:.6f}\n")

    # ---- 図1：走り出しから2秒の遅れ ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(Sr60["T"][0, :121], lag(Sr60)[0, :121], color=BLUE, lw=2, label="1秒60コマ")
    ax.step(Sr30["T"][0, :61], lag(Sr30)[0, :61], where="post", color=ORANGE, lw=2, label="1秒30コマ（コマごとの値を階段で描いた）")
    ax.axhline(1.2, color=BLUE, ls="--", lw=1); ax.axhline(2.4, color=ORANGE, ls="--", lw=1)
    ax.text(2.0, 1.23, "式 1.2", color=BLUE, ha="right", va="bottom", fontsize=10)
    ax.text(2.0, 2.43, "式 2.4", color=ORANGE, ha="right", va="bottom", fontsize=10)
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 2.9)
    ax.set_xlabel("走り出してからの時間（秒）"); ax.set_ylabel("遅れ（単位）")
    ax.set_title("毎コマ10%のまま、1秒8単位で走る印を追う")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_run_lag_first2s.png", SRC + "。もとの数は data/run_lag_first2s.csv")

    # ---- 図2：動きの種類ごとの遅れ（10通りの記録） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = np.arange(3); w = 0.36
    b1 = ax.bar(x - w / 2, [r["lag60"] for r in by_kind], w, color=BLUE, label="1秒60コマ")
    b2 = ax.bar(x + w / 2, [r["lag30"] for r in by_kind], w, color=ORANGE, label="1秒30コマ")
    for r, xi in zip(by_kind, x):
        ax.text(xi - w / 2, r["lag60"] + 0.03, f"{r['lag60']:.4f}", ha="center", va="bottom", fontsize=9)
        ax.text(xi + w / 2, r["lag30"] + 0.03, f"{r['lag30']:.4f}", ha="center", va="bottom", fontsize=9)
        ax.text(xi, max(r["lag30"], r["lag60"]) + 0.25, f"{r['ratio_30_60']:.4f}倍", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, [f"{r['kind']}動き\n（時間の{round(r['time_share_pct'], 2):g}%）" for r in by_kind])
    ax.set_ylim(0, 2.8)
    ax.set_ylabel("遅れの平均（単位）")
    ax.set_title("10通りの記録（各60秒）の、動きの種類ごとの遅れ")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_by_kind.png", SRC + "。もとの数は results/by_kind.csv")

    # ---- 図3：記録1 の最初の20秒 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    m60 = T60 <= 20 + 1e-9; m30 = T30 <= 20 + 1e-9
    ax.plot(T30[m30], L30[0][m30], color=ORANGE, lw=1.3, label="1秒30コマ")
    ax.plot(T60[m60], L60[0][m60], color=BLUE, lw=1.3, label="1秒60コマ")
    r0 = recs[0]
    for t0_, t1_, v in zip(r0["t0"], r0["t1"], r0["vx"]):
        if t0_ >= 20:
            break
        k = int(round(abs(v) / WALK))
        ax.axvspan(t0_, min(t1_, 20), ymin=0.96, ymax=1.0, color=[LIGHT, GRAY, INK][k], lw=0)
    ax.text(0.1, 3.75, "上の帯：薄い＝止まる、灰＝歩く、黒＝走る", fontsize=8.5, color=INK, va="top")
    ax.set_xlim(0, 20); ax.set_ylim(0, 3.9)
    ax.set_xlabel("時刻（秒）"); ax.set_ylabel("遅れ（単位）")
    ax.set_title("記録1 の最初の20秒（止まっている間は、どちらも遅れが0 に近づく）")
    ax.legend(loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(1.0, 0.92))
    save(fig, f"a{NO}_record1.png", SRC + "。もとの数は data/record1_first20s.csv")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
