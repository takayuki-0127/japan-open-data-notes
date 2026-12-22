"""2738 走っていた印が急に止まったとき、毎コマ10%の追いかけ方では、カメラが印の0.1単位以内に戻るまで何秒かかるのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。rec_run_stop()（1秒8単位で10秒走り、急に止まって50秒止まる）を
毎コマ10%を詰める追いかけ方・1秒60コマで追う。
戻るまで＝止まった時刻のコマから、遅れが0.1単位以下に入ってその後ずっと出ないコマまでの時間。
比べる式：止まったコマの遅れ L0 が毎コマ0.9倍になるので、L0×0.9^n≤0.1 となる最小の n（コマ）。
確かめ：1秒30コマ、0.05単位以内（ほか0.01〜0.3）、ばねのように追う追いかけ方（強さ10・止まり具合1.0）、
10通りの記録の中の走る→止まる30回。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_run_stop, run, lag, events, field_check, q_inv, FIELD_EXPECTED, LERP10, SPRING0,
                    NEAR, RUN, JUMP_T, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2738
T_STOP = 10.0
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場（乱数 seed 2733）"
NEARS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]


def back_time(S, t_stop, near=NEAR, row=0, t_end=None):
    """止まった時刻のコマ k0 から、遅れが near 以下に入ってその後（t_end まで）出ないコマまでの時間と、コマの数・k0 の遅れ。
    t_end までに戻らなければ時間は nan"""
    T = S["T"][row]; Lr = lag(S)[row]
    k0 = int(np.searchsorted(T, t_stop - 1e-9))
    kend = len(T) if t_end is None else int(np.searchsorted(T, t_end - 1e-9))
    far = np.nonzero(Lr[k0:kend] > near)[0]
    kk = (far[-1] + 1) if len(far) else 0
    if k0 + kk >= kend:
        return math.nan, None, float(Lr[k0])
    return float(T[k0 + kk] - T[k0]), int(kk), float(Lr[k0])


def formula_frames(L0, near, a=0.1):
    """L0×(1−a)^n ≤ near となる最小の n"""
    return int(math.ceil(math.log(near / L0) / math.log(1 - a) - 1e-12))


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    S60 = run(rec_run_stop(), "60", LERP10)
    S30 = run(rec_run_stop(), "30", LERP10)
    Ssp = run(rec_run_stop(), "60", SPRING0)
    sec, fr, L0 = back_time(S60, T_STOP)
    nf = formula_frames(L0, NEAR)
    main = {"back_sec": sec, "back_frames": fr, "lag_at_stop": L0, "lag_before_stop": float(lag(S60)[0][599]),
            "formula_frames": nf, "formula_sec": nf / 60, "formula_frames_real": math.log(NEAR / 1.2) / math.log(0.9)}
    out["main"] = main

    # ---- 確かめ ----
    robust = []
    for label, S, fps, near, a in (("1秒60コマ・0.1単位以内（主な比べ）", S60, 60, 0.1, 0.1),
                                   ("1秒30コマ・0.1単位以内", S30, 30, 0.1, 0.1),
                                   ("1秒60コマ・0.05単位以内", S60, 60, 0.05, 0.1),
                                   ("ばね（強さ10・止まり具合1.0）・1秒60コマ・0.1単位以内", Ssp, 60, 0.1, None)):
        s, f, l0 = back_time(S, T_STOP, near)
        row = {"label": label, "back_sec": s, "back_frames": f, "lag_at_stop": l0,
               "formula_frames": formula_frames(l0, near) if a else "", "formula_sec": formula_frames(l0, near) / fps if a else ""}
        robust.append(row)
    # ばねの行き過ぎ（印より先へ出たか）
    e = S60["P"][0, :, 0] - S60["C"][0, :, 0]; esp = Ssp["P"][0, :, 0] - Ssp["C"][0, :, 0]
    k0 = int(np.searchsorted(S60["T"][0], T_STOP - 1e-9))
    out["overshoot_after_stop"] = {"lerp10": float(max(0.0, -e[k0:].min())), "spring": float(max(0.0, -esp[k0:].min()))}
    out["robust"] = robust

    # 0.01〜0.3 単位以内（60・30コマ）
    near_rows = []
    for near in NEARS:
        for fps, S in ((60, S60), (30, S30)):
            s, f, l0 = back_time(S, T_STOP, near)
            nf_ = formula_frames(l0, near)
            near_rows.append({"near": near, "fps": fps, "back_sec": s, "back_frames": f, "formula_frames": nf_, "formula_sec": nf_ / fps})
    out["by_near"] = near_rows
    out["by_near_all_match_formula"] = all(r["back_frames"] == r["formula_frames"] for r in near_rows)

    # ---- 10通りの記録の中の走る→止まる ----
    recs = make_records()
    SR = run(recs, "60", LERP10)
    LR = lag(SR)
    stops = []
    for i, r in enumerate(recs):
        for te in events(r, "stop"):
            j = int(np.searchsorted(r["t0"], te - 1e-9)); seg_end = r["t1"][j]
            s, f, l0 = back_time(SR, te, NEAR, row=i, t_end=seg_end)
            k0 = int(np.searchsorted(SR["T"][i], te - 1e-9))
            ly = float(abs(SR["P"][i, k0, 1] - SR["C"][i, k0, 1]))
            lx = float(abs(SR["P"][i, k0, 0] - SR["C"][i, k0, 0]))
            jump = bool(np.any((r["jumps"] < te) & (r["jumps"] + JUMP_T > te - 1.0)))   # 止まる前1秒〜止まった時刻に跳んでいた
            run_len = float(r["t1"][j - 1] - r["t0"][j - 1])
            stops.append({"rec": i + 1, "t_stop": float(te), "run_len_sec": run_len, "stop_len_sec": float(seg_end - te),
                          "lag_at_stop": l0, "lag_x_at_stop": lx, "lag_y_at_stop": ly, "jump_within_1s_before": jump,
                          "back_sec": s, "back_frames": f, "formula_frames_x_only": formula_frames(lx, NEAR) if lx > NEAR else 0})
    bs = np.array([s["back_sec"] for s in stops], float)
    ok = ~np.isnan(bs)
    jmp = np.array([s["jump_within_1s_before"] for s in stops])
    rec_sum = {"n_stops": len(stops), "n_not_back": int((~ok).sum()), "mean_sec": float(bs[ok].mean()),
               "min_sec": float(bs[ok].min()), "max_sec": float(bs[ok].max()), "q50_sec": float(q_inv(bs[ok], 0.5)),
               "n_exact_0_4": int(np.sum(np.isclose(bs[ok], 0.4))), "n_over_0_4": int(np.sum(bs[ok] > 0.4 + 1e-9)),
               "n_under_0_4": int(np.sum(bs[ok] < 0.4 - 1e-9)),
               "n_jump_before": int(jmp.sum()), "n_over_0_4_with_jump": int(np.sum((bs > 0.4 + 1e-9) & jmp)),
               "mean_sec_no_jump": float(np.nanmean(bs[~jmp])) if (~jmp).any() else None,
               "mean_sec_jump": float(np.nanmean(bs[jmp])) if jmp.any() else None}
    out["records_stops"] = rec_sum

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    wcsv(RES / "robust.csv", robust)
    wcsv(RES / "by_near.csv", near_rows)
    wcsv(RES / "records_stops.csv", stops)
    curve = []
    for nm, S in (("lerp10_60", S60), ("lerp10_30", S30), ("spring_60", Ssp)):
        T = S["T"][0]; m = (T >= T_STOP - 1e-9) & (T <= T_STOP + 1.5 + 1e-9)
        for t, l in zip(T[m], lag(S)[0][m]):
            curve.append({"setting": nm, "t_after_stop": round(float(t - T_STOP), 6), "lag": float(l)})
    wcsv(DATA / "lag_after_stop.csv", curve)

    # ---- 図1：止まったあとの遅れ ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for nm, c, lb in (("lerp10_60", BLUE, "毎コマ10%・1秒60コマ"), ("lerp10_30", ORANGE, "毎コマ10%・1秒30コマ"),
                      ("spring_60", GREEN, "ばね（強さ10・止まり具合1.0）・1秒60コマ")):
        xs = [r["t_after_stop"] for r in curve if r["setting"] == nm]; ys = [r["lag"] for r in curve if r["setting"] == nm]
        ax.step(xs, ys, where="post", color=c, label=lb, lw=1.6)
    ax.axhline(NEAR, color=GRAY, ls="--", lw=1)
    ax.text(1.5, NEAR * 1.12, "0.1単位", ha="right", fontsize=9, color=INK)
    ax.set_yscale("log"); ax.set_ylim(0.005, 4); ax.set_xlim(0, 1.5)
    for s_, c in ((robust[0]["back_sec"], BLUE), (robust[1]["back_sec"], ORANGE), (robust[3]["back_sec"], GREEN)):
        ax.axvline(s_, color=c, lw=0.8, ls=":")
    ax.text(robust[0]["back_sec"] - 0.02, 2.6, f"{robust[0]['back_sec']:.4f}秒", color=BLUE, fontsize=9, ha="right")
    ax.text(robust[3]["back_sec"] + 0.02, 2.6, f"{robust[3]['back_sec']:.4f}秒", color=GREEN, fontsize=9, ha="left")
    ax.text(robust[1]["back_sec"] + 0.02, 2.6, f"{robust[1]['back_sec']:.4f}秒", color=ORANGE, fontsize=9, ha="left")
    ax.set_xlabel("止まってからの秒"); ax.set_ylabel("遅れ（単位、対数の目盛り）")
    ax.set_title("走っていた印が止まったあとの遅れ")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=9)
    save(fig, f"a{NO}_lag_after_stop.png", SRC)

    # ---- 図2：戻ったとする距離と戻るまでの秒 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for fps, c in ((60, BLUE), (30, ORANGE)):
        rows = [r for r in near_rows if r["fps"] == fps]
        ax.plot([r["near"] for r in rows], [r["back_sec"] for r in rows], "o", color=c, label=f"数えた値・1秒{fps}コマ", ms=7)
        ax.plot([r["near"] for r in rows], [r["formula_sec"] for r in rows], "x-", color=INK if fps == 60 else GRAY, lw=0.8,
                label=f"式・1秒{fps}コマ", ms=8)
    for r in near_rows:
        ax.annotate(f"{r['back_sec']:.4f}", (r["near"], r["back_sec"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(NEARS); ax.set_xticklabels([str(x) for x in NEARS]); ax.minorticks_off()
    ax.set_ylim(0, 1.8)
    ax.set_xlabel("戻ったとする距離（単位、対数の目盛り）"); ax.set_ylabel("戻るまでの秒")
    ax.set_title("戻ったとする距離を変えると（毎コマ10%）")
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_back_by_near.png", SRC)

    # ---- 図3：記録の30回 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    frs = np.array([s_["back_frames"] if s_["back_frames"] is not None else -1 for s_ in stops])
    vals = sorted(set(int(v) for v in frs[frs >= 0]))
    n_no = [int(np.sum((frs == v) & ~jmp)) for v in vals]
    n_j = [int(np.sum((frs == v) & jmp)) for v in vals]
    xx = np.arange(len(vals))
    ax.bar(xx, n_no, color=BLUE, width=0.6, label="止まる前1秒に跳んでいない")
    ax.bar(xx, n_j, bottom=n_no, color=ORANGE, width=0.6, label="止まる前1秒に跳んでいた")
    for xi, a_, b_ in zip(xx, n_no, n_j):
        ax.text(xi, a_ + b_ + 0.4, f"{a_ + b_}回（うち跳んでいた{b_}）", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels([f"{v / 60:.4f}秒（{v}コマ）" for v in vals])
    ax.set_ylim(0, 32)
    ax.set_xlabel("0.1単位以内に戻るまでの秒"); ax.set_ylabel("回数")
    ax.set_title(f"10通りの記録の中の走る→止まる{len(stops)}回（毎コマ10%・1秒60コマ）")
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_records_stops.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
