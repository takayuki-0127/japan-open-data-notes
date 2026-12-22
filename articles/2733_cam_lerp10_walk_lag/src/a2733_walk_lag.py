"""2733 毎コマ距離の10%を詰める追いかけ方で、1秒に4単位歩く印に、カメラは何単位遅れてついていくのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。まっすぐ歩く印（1秒4単位）を、1秒60コマ・毎コマ10%で追う。
落ち着いた遅れ（5秒以降の平均）を式 (1−a)×速さ×コマの時間÷a と比べ、歩き出しから落ち着くまでのコマを数える。
確かめ：a＝5・20・30%、1秒30コマ、10通りの記録の歩く動き、記録の作り直し5通り（種 273301〜273305）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_walk, run, lag, positions, field_check, FIELD_EXPECTED, LERP10, WALK, RUN,
                    DT60, DT30, JUMP_T, q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2733
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"


def formula(a, v, dt):
    """落ち着いた遅れの式：(1−a)×速さ×コマの時間÷a"""
    return (1 - a) * v * dt / a


def steady(S, t_from=5.0):
    m = S["T"][0] >= t_from
    return lag(S)[:, m]


def walk_frames(recs, S, settle=1.0):
    """記録の中の歩く動きのコマ。all：歩く動きの中の全部のコマ、steady：歩き出し（動きの始め）から settle 秒以上たち、跳んでいないコマ"""
    L = lag(S); T = S["T"][0]
    out_all, out_st = [], []
    for i, r in enumerate(recs):
        j = np.clip(np.searchsorted(r["t1"], T, side="left"), 0, len(r["t0"]) - 1)
        walk = np.abs(r["vx"][j]) == WALK
        walk &= T > 0
        since = T - r["t0"][j]
        jump = np.zeros_like(T, bool)
        for js in r["jumps"]:
            jump |= (T > js) & (T < js + JUMP_T + 1.0)   # 跳んでいる間と、着いてから1秒
        out_all.append(L[i, walk])
        out_st.append(L[i, walk & (since >= settle) & ~jump])
    return np.concatenate(out_all), np.concatenate(out_st)


def summ(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：まっすぐ歩く・1秒60コマ・毎コマ10% ----
    S = run(rec_walk(), "60", LERP10)
    L = lag(S)[0]; T = S["T"][0]
    Ls = steady(S)[0]
    f = formula(0.1, WALK, DT60)
    k99 = int(np.argmax(L >= 0.99 * f))
    k99_formula = int(np.ceil(np.log(0.01) / np.log(0.9)))
    out["main"] = {
        "formula_lag": f, "formula_lag_sec": f / WALK,
        "steady_lag_mean": float(Ls.mean()), "steady_lag_min": float(Ls.min()), "steady_lag_max": float(Ls.max()),
        "steady_minus_formula_maxabs": float(np.abs(Ls - f).max()),
        "lag_all_mean": float(L.mean()), "frames": int(len(T)),
        "frames_to_99pct": k99, "sec_to_99pct": float(T[k99]), "frames_to_99pct_formula": k99_formula,
        "lag_first_frames": [float(x) for x in L[:6]],
        "lag_first_frames_formula": [float(f * (1 - 0.9 ** k)) for k in range(6)],
    }
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ1：割合 a と1秒30コマ（式との照らし） ----
    by_a = []
    for mode, dt in (("60", DT60), ("30", DT30)):
        for a in (0.05, 0.1, 0.2, 0.3):
            Sa = run(rec_walk(), mode, {"kind": "lerp", "a": a})
            la = steady(Sa)[0]
            fa = formula(a, WALK, dt)
            by_a.append({"fps": int(mode), "a_pct": int(round(a * 100)), "steady_lag": float(la.mean()), "formula": fa,
                         "diff": float(la.mean() - fa), "lag_sec": float(la.mean() / WALK)})
    out["by_a"] = by_a

    # ---- 確かめ2：10通りの記録（止まる・歩く・走るまじり）の歩く動き ----
    recs = make_records()
    Sr = run(recs, "60", LERP10)
    wa, ws = walk_frames(recs, Sr)
    Lr = lag(Sr)
    out["records"] = {"lag_mean_all_frames": float(Lr.mean()), "walk_all": summ(wa), "walk_steady": summ(ws),
                      "walk_steady_share_within_001_pct": float(100 * np.mean(np.abs(ws - f) <= 0.01)),
                      "walk_all_share_near_pct": float(100 * np.mean(np.abs(wa - f) <= 0.025)),
                      "walk_all_share_above_pct": float(100 * np.mean(wa > f + 0.025)),
                      "walk_all_share_below_pct": float(100 * np.mean(wa < f - 0.025)),
                      "walk_steady_share_of_walk_pct": float(100 * len(ws) / len(wa))}
    # 記録の作り直し5通り
    ref = []
    for k in range(1, 6):
        rk = make_records(seed=NO * 100 + k)
        Sk = run(rk, "60", LERP10)
        a_, s_ = walk_frames(rk, Sk)
        ref.append({"seed": NO * 100 + k, "lag_mean_all_frames": float(lag(Sk).mean()), "walk_all_mean": float(a_.mean()),
                    "walk_steady_mean": float(s_.mean()), "walk_steady_n": int(len(s_)), "walk_steady_max": float(s_.max())})
    out["records_refield"] = ref
    print("records", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_a.csv", by_a)
    wcsv(RES / "refield.csv", ref)
    S30 = run(rec_walk(), "30", LERP10)
    L30 = lag(S30)[0]; T30 = S30["T"][0]
    with open(DATA / "lag_first2s.csv", "w", encoding="utf-8") as fo:
        fo.write("fps,frame,t_sec,lag\n")
        for k in range(121):
            fo.write(f"60,{k},{T[k]:.6f},{L[k]:.6f}\n")
        for k in range(61):
            fo.write(f"30,{k},{T30[k]:.6f},{L30[k]:.6f}\n")
    edges = np.round(np.concatenate([[0.0], np.arange(0.025, 1.8751, 0.05)]), 3)   # 0.6 が幅0.05 の真ん中に来るように
    h_all = np.histogram(wa, bins=edges)[0]; h_st = np.histogram(ws, bins=edges)[0]
    with open(DATA / "walk_lag_hist.csv", "w", encoding="utf-8") as fo:
        fo.write("lag_from,lag_to,frames_walk_all,frames_walk_steady\n")
        for i in range(len(edges) - 1):
            fo.write(f"{edges[i]:.3f},{edges[i + 1]:.3f},{h_all[i]},{h_st[i]}\n")

    # ---- 図1：歩き出しから2秒の遅れ ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(T[:121], L[:121], color=BLUE, lw=2, label="1秒60コマ（主な比べ）")
    ax.plot(T30[:61], L30[:61], color=ORANGE, lw=2, label="1秒30コマ（確かめ）")
    ax.axhline(f, color=BLUE, ls="--", lw=1)
    ax.axhline(formula(0.1, WALK, DT30), color=ORANGE, ls="--", lw=1)
    ax.text(2.0, f + 0.03, f"式 {f:.1f}", color=BLUE, ha="right", va="bottom", fontsize=10)
    ax.text(2.0, formula(0.1, WALK, DT30) + 0.03, f"式 {formula(0.1, WALK, DT30):.1f}", color=ORANGE, ha="right", va="bottom", fontsize=10)
    ax.axvline(T[k99], color=GRAY, ls=":", lw=1)
    ax.text(T[k99] + 0.03, 0.08, f"式の値の99%に届く\n{k99}コマ目（{T[k99]:.2f}秒）", color=INK, fontsize=9)
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 1.45)
    ax.set_xlabel("歩き出してからの時間（秒）"); ax.set_ylabel("遅れ（印と画面の真ん中の距離、単位）")
    ax.set_title("毎コマ10%を詰めて、1秒4単位で歩く印を追う")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_lag_first2s.png", SRC + "。もとの数は data/lag_first2s.csv")

    # ---- 図2：割合ごとの落ち着いた遅れと式 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    aa = np.linspace(0.04, 0.32, 200)
    ax.plot(aa * 100, formula(aa, WALK, DT60), color=GRAY, lw=1.2, label="式 (1−a)×4×(1/60)÷a")
    xs = [r["a_pct"] for r in by_a if r["fps"] == 60]; ys = [r["steady_lag"] for r in by_a if r["fps"] == 60]
    ax.scatter(xs, ys, color=BLUE, s=45, zorder=3, label="数えた値（5秒以降の平均、1秒60コマ）")
    for x_, y_ in zip(xs, ys):
        ax.annotate(f"{y_:.4f}", (x_, y_), textcoords="offset points", xytext=(8, 4), fontsize=9, color=INK)
    ax.set_xlim(0, 35); ax.set_ylim(0, 1.45)
    ax.set_xlabel("毎コマ詰める割合 a（%）"); ax.set_ylabel("落ち着いた遅れ（単位）")
    ax.set_title("詰める割合ごとの落ち着いた遅れは、式の値と同じ")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, f"a{NO}_lag_by_a.png", SRC + "。もとの数は results/by_a.csv")

    # ---- 図3：10通りの記録の歩く動きの遅れ ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    w = np.diff(edges)
    ax.bar(edges[:-1], h_all / h_all.sum() * 100, width=w, align="edge", color=LIGHT, edgecolor="white", label="歩く動きの全部のコマ")
    ax.bar(edges[:-1], h_st / h_all.sum() * 100, width=w, align="edge", color=BLUE, edgecolor="white",
           label="うち歩き出しから1秒以上・跳んだ前後でないコマ")
    ax.axvline(f, color=ORANGE, ls="--", lw=1.2)
    ax.text(f + 0.03, ax.get_ylim()[1] * 0.92, f"式 {f:.1f}", color=ORANGE, fontsize=10)
    ax.set_xlim(0, 1.875)
    ax.set_xlabel("遅れ（単位、幅0.05。0.575〜0.625 の棒が0.6 を含む）"); ax.set_ylabel("歩く動きのコマの割合（%）")
    ax.set_title("10通りの記録（各60秒）の、歩く動きのコマの遅れ")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, f"a{NO}_records_walk_lag.png", SRC + "。もとの数は data/walk_lag_hist.csv")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
