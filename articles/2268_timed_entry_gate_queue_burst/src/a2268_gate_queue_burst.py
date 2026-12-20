"""2268 来る人が枠の始まりの5分に集まると、入口の待ちはいちばん多いとき何人になり、何分で消えるのか？（時間指定の入場）

企画123の共通の場（場の種2265）の60日を使い、来る時刻のずれだけを差しかえる：
rng＝np.random.default_rng(2268) から1日ごとに rng.random(3000) を引き（d＝1〜60 の順）、ずれ＝floor(300×v)（S から5分の間に一様）。
入口の待ち（ready ≤ t ＜ entry の人数、1秒ごと）の1日の最大（60日の平均）と、枠ごとの「待ちが消えるまで」（clear_times）の平均を、
共通の場（ずれ＝−2＋5z 分）と比べる。比べる式：枠の人数÷入口の速さ（1分12人）。
確かめ：集まる幅を3分・10分、入口を4秒・6秒に1人（集まる場合）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, build_day, queue_len, clear_times, field_check, q_inv, FIELD_EXPECTED, SEC_GRID, SLOT_S,
                    N_SLOT, DAYS, POOL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2268）。架空の展示館、企画123の共通の場（場の種2265）、集まる時刻の種2268"
SCENE_SEED = 2268


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "max": float(x.max())}


def burst_offsets(width_s):
    rng = np.random.default_rng(SCENE_SEED)
    return [np.floor(width_s * rng.random(POOL)).astype(np.int64) for _ in range(DAYS)]


def run(field, offs=None, gate_s=5):
    """日ごとの待ちの最大、枠ごとの消えるまで（秒）、枠の始まりの待ち、枠の人数、枠の中の待ちの形（1秒ごと、合計）"""
    mq, clear, q_at_S, ready_at_S, n_slot = [], [], [], [], []
    prof = np.zeros(SLOT_S)
    for d, (u, za, zp, zr) in enumerate(field):
        p = build_day(u, za, zp, zr, off=None if offs is None else offs[d], gate_s=gate_s)
        q = queue_len(p["ready"], p["entry"], SEC_GRID)
        mq.append(int(q.max()))
        clear.append(clear_times(q))
        S = np.arange(N_SLOT) * SLOT_S
        q_at_S.append(q[S])
        ready_at_S.append(np.bincount(p["slot"], weights=(p["ready"] == p["S"]), minlength=N_SLOT))
        n_slot.append(np.bincount(p["slot"], minlength=N_SLOT))
        prof += q[:N_SLOT * SLOT_S].reshape(N_SLOT, SLOT_S).sum(axis=0)
    return (np.array(mq), np.array(clear), np.array(q_at_S), np.array(ready_at_S), np.array(n_slot),
            prof / (len(field) * N_SLOT))


def pack(mq, clear, q_at_S, ready_at_S, n_slot, gate_s=5):
    per_min = 60 / gate_s
    return {"max_queue_day": summ(mq), "clear_min": summ(clear.ravel() / 60),
            "queue_at_slot_start": float(q_at_S.mean()), "ready_at_slot_start": float(ready_at_S.mean()),
            "people_per_slot": float(n_slot.mean()),
            "formula_people_div_speed_min": float(n_slot.mean() / per_min),
            "formula_queue_at_start_div_speed_min": float(q_at_S.mean() / per_min),
            "clear_minus_formula_people_min": float(clear.mean() / 60 - n_slot.mean() / per_min),
            "gate_per_min": per_min}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED,
                           "n_items": len(FIELD_EXPECTED)}}
    field = list(iter_field())

    off5 = burst_offsets(300)
    rb = run(field, off5)
    rbase = run(field)
    burst, base = pack(*rb[:5]), pack(*rbase[:5])
    out["main"] = {"burst_5min": burst, "base": base,
                   "burst_first3_offset_day1_s": [int(v) for v in off5[0][:3]],
                   "max_queue_diff_burst_minus_base": burst["max_queue_day"]["mean"] - base["max_queue_day"]["mean"],
                   "clear_diff_burst_minus_base_min": burst["clear_min"]["mean"] - base["clear_min"]["mean"],
                   "base_clear_over_queue_start_formula": base["clear_min"]["mean"] / base["formula_queue_at_start_div_speed_min"]}
    print("main", round(time.time() - t0, 1))

    rob = []
    for name, width, g in [("共通の場（ずれ −2＋5z 分）", None, 5), ("5分に集まる（主な比べ）", 300, 5),
                           ("3分に集まる", 180, 5), ("10分に集まる", 600, 5),
                           ("5分に集まる・入口4秒に1人", 300, 4), ("5分に集まる・入口6秒に1人", 300, 6)]:
        if width is None:
            r = rbase
        elif width == 300 and g == 5:
            r = rb
        else:
            r = run(field, off5 if width == 300 else burst_offsets(width), g)
        pk = pack(*r[:5], gate_s=g)
        rob.append({"variant": name, "width_s": "" if width is None else str(width), "gate_s": g,
                    "max_queue_mean": pk["max_queue_day"]["mean"], "clear_min_mean": pk["clear_min"]["mean"],
                    "people_per_slot": pk["people_per_slot"], "formula_people_div_speed_min": pk["formula_people_div_speed_min"],
                    "queue_at_slot_start": pk["queue_at_slot_start"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    with open(RES / "a2268_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "queue_in_slot_mean.csv", "w", encoding="utf-8") as f:
        f.write("sec_after_slot_start,queue_burst_5min,queue_base\n")
        for s in range(SLOT_S):
            f.write(f"{s},{rb[5][s]:.6f},{rbase[5][s]:.6f}\n")
    with open(DATA / "daily_max_queue_clear.csv", "w", encoding="utf-8") as f:
        f.write("day,max_queue_burst,max_queue_base,clear_mean_min_burst,clear_mean_min_base\n")
        for d in range(DAYS):
            f.write(f"{d + 1},{rb[0][d]},{rbase[0][d]},{rb[1][d].mean() / 60:.6f},{rbase[1][d].mean() / 60:.6f}\n")

    # ---- 図1：枠の中の待ちの形 ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    m = np.arange(SLOT_S) / 60
    ax.plot(m, rb[5], color=ORANGE, lw=1.8, label="始まりの5分に集まる")
    ax.plot(m, rbase[5], color=BLUE, lw=1.8, label="共通の場（始まりの前から散らばって来る）")
    for v, c in [(burst["clear_min"]["mean"], ORANGE), (base["clear_min"]["mean"], BLUE)]:
        ax.axvline(v, color=c, ls=":", lw=1.2)
    ax.text(burst["clear_min"]["mean"] + 0.3, 60, f"消えるまで\n平均{burst['clear_min']['mean']:.3f}分", color=ORANGE, fontsize=8.5)
    ax.text(base["clear_min"]["mean"] - 0.3, 60, f"消えるまで\n平均{base['clear_min']['mean']:.3f}分", color=BLUE, fontsize=8.5, ha="right")
    ax.set_xlim(0, 30); ax.set_ylim(0, None)
    ax.set_xlabel("枠の始まりから（分）"); ax.set_ylabel("入口の待ち（人、960枠の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("集まると待ちの山は低くなるが、消えるまではほぼ同じ")
    save(fig, "a2268_queue_in_slot.png", SRC + "。16枠×60日の平均")

    # ---- 図2：待ちの最大と、消えるまでの式との比べ ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    v = [burst["max_queue_day"]["mean"], base["max_queue_day"]["mean"]]
    ax.bar([0, 1], v, color=[ORANGE, BLUE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 2, f"{round_half_up(vv, 3):g}人", ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["5分に集まる", "共通の場"]); ax.set_ylim(0, max(v) * 1.2)
    ax.set_ylabel("1日の入口の待ちの最大（60日の平均）"); ax.set_title("待ちの最大", fontsize=12)
    ax = axes[1]
    lab = ["5分に集まる", "共通の場"]
    sim = [burst["clear_min"]["mean"], base["clear_min"]["mean"]]
    f1 = [burst["formula_people_div_speed_min"], base["formula_people_div_speed_min"]]
    f2 = [burst["formula_queue_at_start_div_speed_min"], base["formula_queue_at_start_div_speed_min"]]
    xx = np.arange(2)
    ax.bar(xx - 0.27, sim, 0.27, color=[ORANGE, BLUE], label="数えた値")
    ax.bar(xx, f1, 0.27, color=GRAY, label="式：枠の人数÷1分12人")
    ax.bar(xx + 0.27, f2, 0.27, color=LIGHT, label="式：始まりの待ち÷1分12人")
    for i in range(2):
        for dx, vv in [(-0.27, sim[i]), (0, f1[i]), (0.27, f2[i])]:
            ax.text(i + dx, vv + 0.2, f"{vv:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylim(0, 15.5)
    ax.set_ylabel("待ちが消えるまで（分）"); ax.set_title("消えるまで", fontsize=12)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=1)
    fig.suptitle("人数÷速さで読むと、共通の場では始まりの待ちだけを割ると短く出る", y=1.02)
    save(fig, "a2268_max_and_clear.png", SRC)

    # ---- 図3：確かめ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    names = ["共通の場", "5分", "3分", "10分", "5分\n4秒に1人", "5分\n6秒に1人"]
    cols = [BLUE, ORANGE, LIGHT, LIGHT, LIGHT, LIGHT]
    for ax, key, yl, fmt, nd in [(axes[0], "max_queue_mean", "入口の待ちの最大（人）", "{:.1f}", 1),
                                 (axes[1], "clear_min_mean", "待ちが消えるまで（分）", "{:.2f}", 2)]:
        v = [r[key] for r in rob]
        ax.bar(range(len(rob)), v, color=cols, width=0.6)
        fm = [r["formula_people_div_speed_min"] for r in rob]
        for i, vv in enumerate(v):
            top = max(vv, fm[i]) if key == "clear_min_mean" else vv
            ax.text(i, top * 1.04 + 0.2, fmt.format(round_half_up(vv, nd)), ha="center", fontsize=8)
        if key == "clear_min_mean":
            ax.plot(range(len(rob)), [r["formula_people_div_speed_min"] for r in rob], "o", color=INK, ms=4,
                    label="式：枠の人数÷入口の速さ")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_xticks(range(len(rob))); ax.set_xticklabels(names, fontsize=8)
        ax.set_ylim(0, max(v) * 1.25); ax.set_ylabel(yl)
    fig.suptitle("集まる幅と入口の速さを変える（60日の平均）", y=1.02)
    save(fig, "a2268_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
