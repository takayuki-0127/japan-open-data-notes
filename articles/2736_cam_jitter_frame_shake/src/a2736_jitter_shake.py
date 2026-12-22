"""2736 コマの時間が14〜20msと揺れると、毎コマ10%の追いかけ方では、まっすぐ歩く印でも画面の動きに細かい揺れがどれだけ出るのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。まっすぐ歩く印（1秒4単位）を毎コマ10%で追い、コマの時間を一様14〜20ms で揺らす
（`run(rec_walk(), "jitter", LERP10, reps=500, seed=2736)`）。横の揺れ（画面の速さの変わりの絶対値の合計÷秒数）を5秒以降で数え、
画面の速さのばらつきと遅れの振れも並べる。
確かめ：1秒60コマ一定、割合をコマの時間に合わせて直す置き方（fix=True）、揺れの幅16〜17ms・10〜23ms（同じ種2736）、
割合20%、10通りの記録。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_walk, run, follow, positions, frame_times, lag, cam_speed, shake, field_check,
                    FIELD_EXPECTED, LERP10, WALK, DT60, REC_SEC, q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2736
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
REPS = 500
FIX10 = {"kind": "lerp", "a": 0.1, "fix": True}


def frame_times_range(lo, hi, reps, seed, sec=REC_SEC):
    """揺れるコマの時間の幅を変えたもの（common.frame_times の "jitter" と同じ引き方で、幅だけ lo〜hi 秒にする）"""
    rng = np.random.default_rng(seed)
    K = int(np.ceil(sec / lo)) + 1
    dts = rng.uniform(lo, hi, (reps, K - 1))
    T = np.concatenate([np.zeros((reps, 1)), np.cumsum(dts, 1)], 1)
    return T, T <= sec + 1e-9


def run_T(rec, T, M, method):
    P = positions(rec, np.minimum(T, rec["sec"]))
    return {"P": P, "C": follow(P, T, method), "T": T, "mask": M}


def measure(S, t_from=5.0):
    """5秒以降の横の揺れ・画面の速さ・遅れ"""
    sh = shake(S, 0, t_from=t_from)
    v = cam_speed(S)[..., 0]; tv = S["T"][:, 1:]
    mv = (tv > t_from) & S["mask"][:, 1:]
    L = lag(S); mL = (S["T"] > t_from) & S["mask"]
    vv = v[mv]; LL = L[mL]
    return {"shake_mean": float(sh.mean()), "shake_min": float(sh.min()), "shake_q10": float(q_inv(sh, 0.1)),
            "shake_q50": float(q_inv(sh, 0.5)), "shake_q90": float(q_inv(sh, 0.9)), "shake_max": float(sh.max()),
            "speed_mean": float(vv.mean()), "speed_sd": float(vv.std()), "speed_min": float(vv.min()), "speed_max": float(vv.max()),
            "lag_mean": float(LL.mean()), "lag_sd": float(LL.std()), "lag_min": float(LL.min()), "lag_max": float(LL.max())}, sh


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    # 自分で書いた幅を変える関数が、14〜20ms では common.frame_times と同じ時刻を出すこと
    Tc, Mc = frame_times("jitter", 3, NO); Tr, Mr = frame_times_range(0.014, 0.020, 3, NO)
    out["frame_times_range_same_as_common"] = bool(np.array_equal(Tc, Tr) and np.array_equal(Mc, Mr))

    # ---- 主な比べ：14〜20ms・500回 ----
    SJ = run(rec_walk(), "jitter", LERP10, reps=REPS, seed=NO)
    mj, shj = measure(SJ)
    dt = np.diff(SJ["T"], axis=1)[SJ["mask"][:, 1:]]
    mj.update({"frames_per_rep_mean": float(SJ["mask"].sum(1).mean()), "dt_mean_ms": float(dt.mean() * 1000),
               "dt_min_ms": float(dt.min() * 1000), "dt_max_ms": float(dt.max() * 1000)})
    # 式：コマの時間 dt が続いたときの落ち着いた遅れ (1−a)×4×dt÷a（14ms と20ms）
    mj["formula_lag_dt14"] = 0.9 * WALK * 0.014 / 0.1
    mj["formula_lag_dt20"] = 0.9 * WALK * 0.020 / 0.1
    S60 = run(rec_walk(), "60", LERP10)
    m60, sh60 = measure(S60)
    out["main"] = {"jitter_14_20": mj, "const_60": m60}
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：直す置き方・幅・割合 ----
    variants = []
    def add(name, S):
        m, sh = measure(S)
        variants.append({"variant": name, **{k: m[k] for k in ("shake_mean", "shake_q10", "shake_q90", "speed_sd",
                                                               "speed_min", "speed_max", "lag_mean", "lag_sd", "lag_min", "lag_max")}})
        return sh
    add("1秒60コマ一定・毎コマ10%", S60)
    add("14〜20ms・毎コマ10%（主な比べ）", SJ)
    shf = add("14〜20ms・割合を直す（毎コマ10%を1/60秒あたりとして）", run(rec_walk(), "jitter", FIX10, reps=REPS, seed=NO))
    for lo, hi in ((0.016, 0.017), (0.010, 0.023)):
        T, M = frame_times_range(lo, hi, REPS, NO)
        add(f"{lo * 1000:.0f}〜{hi * 1000:.0f}ms・毎コマ10%", run_T(rec_walk(), T, M, LERP10))
        add(f"{lo * 1000:.0f}〜{hi * 1000:.0f}ms・割合を直す", run_T(rec_walk(), T, M, FIX10))
    add("14〜20ms・毎コマ20%", run(rec_walk(), "jitter", {"kind": "lerp", "a": 0.2}, reps=REPS, seed=NO))
    out["variants"] = variants
    print("variants", round(time.time() - t0, 2))

    # 10通りの記録（止まる・歩く・走るまじり）：1秒60コマ一定と14〜20ms（100回、種2736）
    recs = make_records()
    Sr60 = run(recs, "60", LERP10)
    shj_r, shf_r, shy_r = [], [], []
    for r in recs:   # 記録ごとに流して、メモリを抑える（100回の種はどの記録も2736）
        Sa = run(r, "jitter", LERP10, reps=100, seed=NO)
        shj_r.append(shake(Sa, 0)); shy_r.append(shake(Sa, 1)); del Sa
        Sb = run(r, "jitter", FIX10, reps=100, seed=NO)
        shf_r.append(shake(Sb, 0)); del Sb
    out["records"] = {"shake_x_60": float(shake(Sr60, 0).mean()), "shake_x_jitter": float(np.concatenate(shj_r).mean()),
                      "shake_x_jitter_fix": float(np.concatenate(shf_r).mean()), "reps": 100,
                      "shake_y_60": float(shake(Sr60, 1).mean()), "shake_y_jitter": float(np.concatenate(shy_r).mean())}
    print("records", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rws[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rws:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", variants)
    with open(DATA / "shake_per_rep.csv", "w", encoding="utf-8") as fo:
        fo.write("rep,shake_x_jitter,shake_x_jitter_fix\n")
        for i in range(REPS):
            fo.write(f"{i + 1},{shj[i]:.6f},{shf[i]:.6f}\n")
    # 1回目の10〜11秒の画面の速さ（図1）
    Sf1 = run(rec_walk(), "jitter", FIX10, reps=1, seed=NO)
    vj = cam_speed(SJ)[0, :, 0]; vf = cam_speed(Sf1)[0, :, 0]; tj = SJ["T"][0, 1:]
    w = (tj > 10) & (tj <= 11)
    with open(DATA / "speed_rep1_10to11s.csv", "w", encoding="utf-8") as fo:
        fo.write("t_sec,dt_ms,speed_lerp10,speed_fix\n")
        for t, d, a, b in zip(tj[w], np.diff(SJ["T"][0])[w] * 1000, vj[w], vf[w]):
            fo.write(f"{t:.6f},{d:.6f},{a:.6f},{b:.6f}\n")

    # ---- 図1：画面の速さ（1回目の10〜11秒） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.plot(tj[w], vj[w], color=BLUE, lw=1.4, marker="o", ms=2.5, label="毎コマ10%（コマの時間 14〜20ms）")
    ax.plot(tj[w], vf[w], color=GREEN, lw=1.4, label="割合を直す置き方（同じコマの時間）")
    ax.axhline(WALK, color=ORANGE, ls="--", lw=1.2)
    ax.text(10.99, 2.9, "破線：印の速さ4（1秒60コマ一定なら画面もずっと4）", color=ORANGE, ha="right", va="bottom", fontsize=9)
    ax.set_xlim(10, 11); ax.set_ylim(2.8, 5.6)
    ax.set_xlabel("時刻（秒）"); ax.set_ylabel("画面の横の速さ（単位/秒）")
    ax.set_title("まっすぐ歩く印を追う画面の速さ（揺れるコマの時間の1回目、10〜11秒）")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_speed_trace.png", SRC + "。もとの数は data/speed_rep1_10to11s.csv")

    # ---- 図2：置き方ごとの横の揺れ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    names = [v["variant"] for v in variants]
    vals = [v["shake_mean"] for v in variants]
    cols = [GRAY, BLUE, GREEN, LIGHT, GREEN, LIGHT, GREEN, ORANGE]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.5, yi, f"{v:.4f}", va="center", fontsize=9)
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("横の揺れ（画面の速さの変わりの絶対値を足し、秒数で割った値。5秒以降・500回の平均）")
    ax.set_title("まっすぐ歩く印（1秒4単位）を追うときの横の揺れ")
    save(fig, f"a{NO}_shake_by_variant.png", SRC + "。もとの数は results/variants.csv")

    # ---- 図3：500回の揺れの分かれ方 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.hist(shj, bins=30, color=BLUE, edgecolor="white")
    ax.axvline(mj["shake_mean"], color=ORANGE, ls="--", lw=1.2)
    ax.text(mj["shake_mean"] + 0.03, ax.get_ylim()[1] * 0.93, f"平均 {mj['shake_mean']:.4f}", color=ORANGE, fontsize=9)
    ax.set_xlabel("横の揺れ（1回＝55秒分、5〜60秒）"); ax.set_ylabel("回数（500回のうち）")
    ax.set_title("コマの時間 14〜20ms・毎コマ10% の、500回の横の揺れ")
    save(fig, f"a{NO}_shake_hist.png", SRC + "。もとの数は data/shake_per_rep.csv")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
