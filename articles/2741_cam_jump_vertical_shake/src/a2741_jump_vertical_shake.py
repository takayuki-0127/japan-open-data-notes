"""2741 跳ぶ動き（上下に3単位）を縦にもそのまま追うと、画面の縦の揺れは横の何倍になり、縦だけ詰める割合を半分にすると何%減るのか？（カメラの遅れ）

企画162の共通の場（場の種2733、10通りの記録・各60秒・1秒60コマ）のまま。
毎コマ10%（縦も10%）と、縦だけ5% の追いかけ方で、横と縦の揺れ（shake）を数える。
倍率＝10記録の揺れの平均どうしの比（記録ごとの比も並べる）。減り＝1−（縦5% の縦の揺れの平均÷縦10% の縦の揺れの平均）。
確かめ：縦だけ2.5%・0%（ほかに20%）、1秒30コマ、記録を作り直す（seed 2741×100＋1〜5）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, run, lag, shake, cam_speed, positions, field_check, FIELD_EXPECTED, LERP10,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2741
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場、乱数 seed 2733"
R = lambda x, nd=4: round_half_up(x, nd)


def lerp_y(ay):
    return {"kind": "lerp", "a": 0.1, "ay": ay}


def ylag_max(S):
    return float(np.abs(S["P"][..., 1] - S["C"][..., 1])[S["mask"]].max())


def ylag_mean_in_jump(S, recs):
    """跳んでいる間（印の縦の位置が0より上のコマ）の縦の遅れの平均"""
    d = np.abs(S["P"][..., 1] - S["C"][..., 1])
    m = (S["P"][..., 1] > 0) & S["mask"]
    return float(d[m].mean())


def summary(recs, mode="60"):
    S10 = run(recs, mode, LERP10)
    S05 = run(recs, mode, lerp_y(0.05))
    shx, shy, shy5 = shake(S10, 0), shake(S10, 1), shake(S05, 1)
    return {"mode": mode, "jumps": int(sum(len(r["jumps"]) for r in recs)),
            "shake_x_mean": float(shx.mean()), "shake_y_mean": float(shy.mean()),
            "ratio_y_over_x": float(shy.mean() / shx.mean()),
            "shake_y_half_mean": float(shy5.mean()), "drop_pct": float((1 - shy5.mean() / shy.mean()) * 100),
            "shake_x_half_mean": float(shake(S05, 0).mean()),
            "ylag_max": ylag_max(S10), "ylag_max_half": ylag_max(S05)}, (S10, S05, shx, shy, shy5)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    recs = make_records()

    # 主な比べ：縦も10% と 縦だけ5%（1秒60コマ）
    main_s, (S10, S05, shx, shy, shy5) = summary(recs, "60")
    rows = []
    for i, r in enumerate(recs):
        rows.append({"record": i + 1, "jumps": len(r["jumps"]), "shake_x": R(shx[i]), "shake_y": R(shy[i]),
                     "ratio_y_over_x": R(shy[i] / shx[i]), "shake_y_half": R(shy5[i]),
                     "drop_pct": R((1 - shy5[i] / shy[i]) * 100),
                     "shake_y_sum_per_jump": R(shy[i] * 60 / len(r["jumps"])),
                     "shake_y_half_sum_per_jump": R(shy5[i] * 60 / len(r["jumps"]))})
    main_s["ratio_by_record_min"] = float(min(shy / shx)); main_s["ratio_by_record_max"] = float(max(shy / shx))
    nj = np.array([len(r["jumps"]) for r in recs])
    main_s["shake_y_sum_per_jump"] = float(shy.sum() * 60 / nj.sum())   # 縦の速さの変わりの合計（60秒×揺れ）を跳ぶ回数で割る
    main_s["shake_y_half_sum_per_jump"] = float(shy5.sum() * 60 / nj.sum())
    main_s["corr_jumps_shake_y"] = float(np.corrcoef(nj, shy)[0, 1])
    main_s["ylag_mean_in_jump"] = ylag_mean_in_jump(S10, recs)
    main_s["ylag_mean_in_jump_half"] = ylag_mean_in_jump(S05, recs)
    main_s["x_shake_same_when_y_changed"] = bool(np.array_equal(shake(S05, 0), shx))
    out["main"] = {k: (R(v) if isinstance(v, float) else v) for k, v in main_s.items()}
    out["by_record"] = rows

    # 縦だけの割合を変える
    sweep = []
    for ay in (0.0, 0.025, 0.05, 0.1, 0.2):
        S = run(recs, "60", lerp_y(ay))
        sweep.append({"ay_pct": ay * 100, "shake_y_mean": R(shake(S, 1).mean()),
                      "drop_pct_vs_10": R((1 - shake(S, 1).mean() / shy.mean()) * 100),
                      "ylag_max": R(ylag_max(S)), "ylag_mean_in_jump": R(ylag_mean_in_jump(S, recs)),
                      "ratio_y_over_x": R(shake(S, 1).mean() / shx.mean())})
    out["sweep_ay"] = sweep

    # 1秒30コマ
    s30, _ = summary(recs, "30")
    out["fps30"] = {k: (R(v) if isinstance(v, float) else v) for k, v in s30.items()}

    # 記録を作り直す（seed 2741×100＋k）
    remake = []
    for k in range(1, 6):
        sd = NO * 100 + k
        s, (_, _, a, b, c) = summary(make_records(seed=sd), "60")
        remake.append({"seed": sd, "jumps": s["jumps"], "shake_x_mean": R(s["shake_x_mean"]),
                       "shake_y_mean": R(s["shake_y_mean"]), "ratio_y_over_x": R(s["ratio_y_over_x"]),
                       "ratio_by_record_min": R(float(min(b / a))), "ratio_by_record_max": R(float(max(b / a))),
                       "shake_y_half_mean": R(s["shake_y_half_mean"]), "drop_pct": R(s["drop_pct"]),
                       "ylag_max": R(s["ylag_max"]), "ylag_max_half": R(s["ylag_max_half"])})
    out["remake"] = remake

    # 1回の跳びの様子（記録1の最初の跳び）
    j0 = float(recs[0]["jumps"][0])
    T = S10["T"][0]
    m = (T >= j0 - 0.2) & (T <= j0 + 1.6)
    vy10 = np.concatenate([[0.0], cam_speed(S10)[0, :, 1]])
    vy05 = np.concatenate([[0.0], cam_speed(S05)[0, :, 1]])
    trace = [{"t": R(T[k], 6), "mark_y": R(S10["P"][0, k, 1], 6), "cam_y_10": R(S10["C"][0, k, 1], 6),
              "cam_y_5": R(S05["C"][0, k, 1], 6), "cam_vy_10": R(vy10[k], 6), "cam_vy_5": R(vy05[k], 6)}
             for k in np.nonzero(m)[0]]
    out["trace_first_jump_record1"] = {"jump_start": j0, "frames": len(trace)}

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_record.csv", rows)
    write_csv(RES / "sweep_ay.csv", sweep)
    write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "trace_first_jump.csv", trace)
    figs(rows, sweep, trace, j0, out)
    print(json.dumps(out["main"], ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def figs(rows, sweep, trace, j0, out):
    # 図1：記録ごとの横と縦の揺れ
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.arange(len(rows)); w = 0.27
    ax.bar(x - w, [r["shake_x"] for r in rows], w, color=GRAY, label="横の揺れ（毎コマ10%）")
    ax.bar(x, [r["shake_y"] for r in rows], w, color=BLUE, label="縦の揺れ（縦も10%）")
    ax.bar(x + w, [r["shake_y_half"] for r in rows], w, color=ORANGE, label="縦の揺れ（縦だけ5%）")
    for i, r in enumerate(rows):
        ax.text(i, r["shake_y"] + 0.12, f"{r['ratio_y_over_x']:.2f}倍", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"記録{r['record']}\n跳ぶ{r['jumps']}回" for r in rows], fontsize=8.5)
    ax.set_ylabel("揺れ（画面の速さの変わりの合計÷60秒）")
    ax.set_ylim(0, max(r["shake_y"] for r in rows) * 1.18)
    m = out["main"]
    ax.set_title(f"縦の揺れは横の{m['ratio_y_over_x']:.4f}倍（10記録の平均の比）、縦だけ5%で{m['drop_pct']:.4f}%減")
    ax.legend(fontsize=8.5, loc="upper left", ncol=3, frameon=False)
    save(fig, f"a{NO}_by_record.png", SRC + "。棒の上の数字は記録ごとの縦÷横（縦も10%）")

    # 図2：縦だけの割合と、縦の揺れ・縦の遅れの最大
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9))
    ays = [s["ay_pct"] for s in sweep]
    ax[0].plot(ays, [s["shake_y_mean"] for s in sweep], "o-", color=BLUE)
    for s in sweep:
        ax[0].annotate(f"{s['shake_y_mean']:.4f}", (s["ay_pct"], s["shake_y_mean"]), textcoords="offset points",
                       xytext=(4, -12 if s["ay_pct"] in (10, 20) else 6), fontsize=8)
    ax[0].axhline(out["main"]["shake_x_mean"], color=GRAY, ls="--", lw=1)
    ax[0].text(20, out["main"]["shake_x_mean"] + 0.15, "横の揺れ 2.338", color=GRAY, fontsize=8, ha="right")
    ax[0].set_xlabel("縦だけ詰める割合（%）"); ax[0].set_ylabel("縦の揺れ（10記録の平均）")
    ax[0].set_ylim(0, max(s["shake_y_mean"] for s in sweep) * 1.2); ax[0].set_xticks(ays)
    ax[0].set_title("縦の割合を下げると縦の揺れは減る", fontsize=11)
    ax[1].plot(ays, [s["ylag_max"] for s in sweep], "o-", color=ORANGE)
    for s in sweep:
        ax[1].annotate(f"{s['ylag_max']:.4f}", (s["ay_pct"], s["ylag_max"]), textcoords="offset points",
                       xytext=(4, 6), fontsize=8)
    ax[1].set_xlabel("縦だけ詰める割合（%）"); ax[1].set_ylabel("縦の遅れの最大（単位）")
    ax[1].set_ylim(0, 3.5); ax[1].set_xticks(ays)
    ax[1].set_title("代わりに縦の遅れの最大は増える", fontsize=11)
    fig.tight_layout()
    save(fig, f"a{NO}_sweep_ay.png", SRC + "。横は毎コマ10%のまま、10通りの記録・1秒60コマ")

    # 図3：1回の跳び（記録1の最初の跳び）
    t = np.array([r["t"] for r in trace]) - j0
    fig, ax = plt.subplots(2, 1, figsize=(8.0, 5.6), sharex=True)
    ax[0].plot(t, [r["mark_y"] for r in trace], color=INK, lw=1.6, label="印の縦の位置")
    ax[0].plot(t, [r["cam_y_10"] for r in trace], color=BLUE, lw=1.4, label="画面の真ん中（縦も10%）")
    ax[0].plot(t, [r["cam_y_5"] for r in trace], color=ORANGE, lw=1.4, label="画面の真ん中（縦だけ5%）")
    ax[0].set_ylabel("縦の位置（単位）"); ax[0].legend(fontsize=8.5, frameon=False, loc="upper right")
    ax[0].set_title("記録1の最初の跳び：印の山なりと画面の縦の動き", fontsize=11)
    ax[1].plot(t, [r["cam_vy_10"] for r in trace], color=BLUE, lw=1.4, label="縦も10%")
    ax[1].plot(t, [r["cam_vy_5"] for r in trace], color=ORANGE, lw=1.4, label="縦だけ5%")
    ax[1].axhline(0, color=GRAY, lw=0.8)
    ax[1].set_ylabel("画面の縦の速さ（単位/秒）"); ax[1].set_xlabel("跳び始めからの秒")
    ax[1].legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, f"a{NO}_one_jump.png", SRC + "。跳び始めの0.2秒前〜1.6秒後")


if __name__ == "__main__":
    main()
