"""3318 480分のうち30分だけ直す人が離れると、10台の動く時間は1台あたり何分減り、30分より長いのか、短いのか？（機械の受け持ち）

共通の場（場の種3309）を使う。毎日240分の所で、直しかけを終えてから30分離れる。離れない場と同じ乱数で対にする。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, watch, running_pct, busy_pct, waits, inside, mean_band, boot_band, field_check, rounded,
                    always, two_kinds, even_half, FIELD_EXPECTED, FIELD_SEED, WARM, END, DAY, DAYS, RUNS, RES, DATA, save, BLUE, ORANGE, INK)

SRC = "出典：作成者が置いた架空の機械（乱数の種 3309）"
REMAKES = (330901, 330902, 330903, 330904, 330905)
ratio = lambda a, b: a / b


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def pair(n=10, away=30.0, at=240.0, seed=FIELD_SEED, **k):
    T, R = make_field(n, seed=seed, **k); return watch(T, R), watch(T, R, away=away, away_at=at)


def lost(A, B, away=30.0):
    """1台1日あたりの、動く時間の減り（分）"""
    d = (running_pct(A) - running_pct(B)) / 100 * DAY; m = mean_band(d)
    return {"lost_min": m, "share_of_away_pct": 100 * m[0] / away, "up_before": float(running_pct(A).mean()), "up_after": float(running_pct(B).mean())}


def by_clock(W):
    """1日の始まりから30分ごとの、1台1日あたりの止まっていた時間（分）［16×回］"""
    return np.stack([sum(inside(W["stop"], W["back"], a + 30 * j, a + 30 * j + 30).sum(0) for a in range(WARM, END, DAY)) for j in range(16)]) / W["n"] / DAYS


def after_leave(W, at=240.0):
    """直しかけを終えて手を放せる時刻（離れる場では離れた時刻）から30分ごとの、1台1日あたりの止まっていた時間［7×回］と、240分からの遅れの平均"""
    z = np.zeros((7, RUNS)); late = []
    for a in range(WARM, END, DAY):
        t = a + at; L = np.maximum(np.where(W["go"] < t, W["back"], 0).max(0), t); late.append(L - t)
        for j in range(7): z[j] += inside(W["stop"], W["back"], L + 30 * j, L + 30 * j + 30).sum(0)
    return z / W["n"] / DAYS, float(np.mean(late))


def main():
    out = checked(); A, B = pair(); a, b = by_clock(A), by_clock(B); (p, la), (q, lb) = after_leave(A), after_leave(B)
    s = lambda W: boot_band(ratio, *waits(W))
    out["main"] = {**lost(A, B), "all_machines_lost_min": 10 * lost(A, B)["lost_min"][0], "wait_before": s(A), "wait_after": s(B), "busy_before": float(busy_pct(A).mean()), "busy_after": float(busy_pct(B).mean()),
                   "lost_by_clock": [mean_band(v) for v in b - a], "lost_from_leave": [mean_band(v) for v in q - p], "leave_late_min": lb, "leave_late_min_no_away": la,
                   "second_minus_first": mean_band((b - a)[9] - (b - a)[8]), "second_minus_first_from_leave": mean_band((q - p)[1] - (q - p)[0])}
    out["remake"] = [{"seed": x, **lost(*pair(seed=x))} for x in REMAKES]
    out["by_count"] = {str(n): lost(A, B) if n == 10 else lost(*pair(n)) for n in (1, 2, 5, 8, 10, 15, 20)}
    out["by_length"] = {str(v): lost(A, B) if v == 30 else lost(*pair(away=float(v)), v) for v in (10, 15, 30, 60, 120)}
    out["by_time"] = {str(v): lost(A, B) if v == 240 else lost(*pair(at=float(v))) for v in (0, 120, 240)}
    out["by_shape"] = {nm: lost(*pair(**k)) for nm, k in (("直す時間がいつも6分", {"fix_shape": always}), ("直す時間が2分と22分", {"fix_shape": two_kinds}), ("動く時間が30〜90分", {"run_shape": even_half}))}
    dump(out, "a3318_main.json")
    write(RES / "sweeps.csv", [{"changed": nm, "value": k, "lost_min": v["lost_min"][0], "low": v["lost_min"][1], "high": v["lost_min"][2], "share_of_away_pct": v["share_of_away_pct"]}
                               for nm, key in (("台の数", "by_count"), ("離れる分", "by_length"), ("離れる時刻", "by_time"), ("時間の形", "by_shape")) for k, v in out[key].items()])
    write(DATA / "by_clock.csv", [{"from_min": 30 * j, "to_min": 30 * j + 30, "stopped_before": float(a[j].mean()), "stopped_after": float(b[j].mean()), "lost_min": float((b - a)[j].mean())} for j in range(16)])

    # 図
    c = out["main"]["lost_by_clock"]; x = 30 * np.arange(16) + 15; fig, axs = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True)
    axs[0].plot(x, 100 - a.mean(1) / 30 * 100, "-o", color=BLUE, ms=5, label="離れない"); axs[0].plot(x, 100 - b.mean(1) / 30 * 100, "--s", color=ORANGE, ms=5, label="240分の所で30分離れる")
    axs[0].set(ylabel="動いている台の割合（%）", ylim=(0, 100)); axs[0].legend(frameon=False, fontsize=9, loc="lower left"); axs[0].set_title("減りがいちばん大きいのは、離れた30分ではなく、その次の30分")
    axs[1].bar(x, [v[0] for v in c], width=26, color="white", edgecolor=INK, label="離れない場より減った動く時間"); axs[1].vlines(x, [v[1] for v in c], [v[2] for v in c], color=INK, lw=1.2)
    for j in range(8, 12): axs[1].text(x[j], c[j][2] + .15, f"{c[j][0]:.2f}分", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6), zorder=5)
    axs[1].set(xlabel="1日の始まりからの時刻（分）", ylabel="1台あたりの減り（分）", ylim=(-.3, 8), xticks=range(0, 481, 60)); axs[1].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axs: ax.axvline(240, color=INK, ls=":", lw=1); ax.axvline(270, color=INK, ls=":", lw=1)
    axs[1].text(238, 6.2, "離れる", ha="right", fontsize=9); save(fig, "a3318_when_lost.png", SRC + "。10台、42日×400回の平均。点線は240分と270分。離れるのは直しかけを終えてから", y=.02)

    for key, name, xl, tt in (("by_count", "a3318_by_count.png", "受け持つ台の数", "試した台の数ではどれも30分より短く、15台がいちばん大きい"), ("by_length", "a3318_by_length.png", "離れる長さ（分）", "長く離れるほど、離れた時間に対する減りの割合が上がる")):
        z = out[key]; v = np.array([r["lost_min"] for r in z.values()]); fig, ax = plt.subplots(figsize=(8, 4.4)); i = np.arange(len(z)); ax.bar(i, v[:, 0], color=ORANGE, width=.6, label="1台1日あたりの動く時間の減り"); ax.vlines(i, v[:, 1], v[:, 2], color=INK, lw=1.4)
        top = 36 if key == "by_count" else 138
        if key == "by_count": ax.axhline(30, color=INK, ls=":", label="離れた30分")
        else: ax.hlines([float(k) for k in z], i - .38, i + .38, color=INK, ls=":", label="離れた時間そのもの")
        for j, r in enumerate(z.values()): ax.text(j, (max(v[j, 2], float(list(z)[j])) if key == "by_length" and j < 2 else v[j, 2]) + top * .012, f"{v[j, 0]:.1f}分" + ("" if key == "by_count" else f"\n（{r['share_of_away_pct']:.0f}%）"), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.5))
        ax.set_xticks(i, [k + ("台" if key == "by_count" else "分") for k in z]); ax.set(xlabel=xl, ylabel="減った時間（分）", ylim=(0, top)); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2 if key == "by_count" else 1)
        ax.set_title(tt); save(fig, name, SRC + ("。毎日30分離れる" if key == "by_count" else "。10台。かっこの中は離れた時間に対する割合"))


if __name__ == "__main__":
    main()
