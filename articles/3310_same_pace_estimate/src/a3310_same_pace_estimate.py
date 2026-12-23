"""3310 止まりが同じ勢いで来続けるとして8台の直し待ちを見込むと、本当の待ちの何倍に出るのか？（機械の受け持ち）

同じ勢いの見込み＝手の埋まり÷（1−手の埋まり）×直す時間（ばらつきに応じた係数を掛ける）。
これを、式で出る本当の待ちと、同じ回の乱数で数えた待ちに並べる。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の機械の持ち場（乱数の種 3309）"
REMAKE = tuple(330901 + i for i in range(5))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


N = 8                                                   # 受け持つ台の数
SPREAD = {"long_tail": 1.0, "always": .5, "two_kinds": (1 + 16 / 9) / 2}    # 見込みの係数（（1＋ばらつきの2乗）÷2）
SHAPES = (("右に長い形（主）", "long_tail", long_tail), ("いつも6分", "always", always), ("2分と22分", "two_kinds", two_kinds))


def guess(busy, fix=FIX, shape="long_tail"):
    """止まりが同じ勢いで来続けると見たときの、待ちの見込み（分）。busy は 0〜1 の手の埋まり"""
    return busy / (1 - busy) * fix * SPREAD[shape]


def wait_band(W):
    return boot_band(lambda a, b: a / b, *waits(W))


def times_band(g, W):
    """見込み g 分が、数えた待ちの何倍か"""
    return boot_band(lambda a, b: g / (a / b), *waits(W))


def row(n, run=RUN, shape="long_tail"):
    """式どうしの比べ"""
    q = by_formula(n, run=run, shape=shape); g = guess(n * FIX / run, shape=shape); h = guess(q["busy"] / 100, shape=shape)
    return {"machines": n, "run_mean": float(run), "guess_busy_pct": 100 * n * FIX / run, "guess_wait": g, "true_wait": q["wait"], "times": g / q["wait"],
            "gap_min": g - q["wait"], "true_busy_pct": q["busy"], "guess_wait_true_pace": h, "times_true_pace": h / q["wait"]}


def main():
    out = {"field_check": checked()}
    T, R = make_field(9); W = {n: watch(T[:n], R[:n]) for n in (2, 3, 5, 7, 8, 9)}
    base = row(N); down = sum(inside(W[N]["stop"], W[N]["back"])) / (END - WARM)
    m = (W[N]["stop"] >= WARM) & (W[N]["stop"] < END)
    out["main"] = {"formula": base, "counted_wait": wait_band(W[N]), "counted_times": times_band(base["guess_wait"], W[N]),
                   "counted_busy_pct": mean_band(busy_pct(W[N])), "stopped_machines_mean": mean_band(down), "formula_stopped_machines": N * (1 - by_formula(N)["up"] / 100),
                   "stops_per_day_if_never_waiting": N * DAY / RUN, "stops_per_day_counted": float(m.sum(0).mean() / DAYS),
                   "stops_per_day_formula": by_formula(N)["busy"] / 100 * DAY / FIX}
    # ---- 台の数 ----
    by_n = []
    for n in range(2, 10):
        r = row(n)
        if n in W:
            a, b = wait_band(W[n]), times_band(r["guess_wait"], W[n]); r |= {"counted_wait": a[0], "wait_low": a[1], "wait_high": a[2], "counted_times": b[0], "times_low": b[1], "times_high": b[2]}
        else:
            r |= {k: "" for k in ("counted_wait", "wait_low", "wait_high", "counted_times", "times_low", "times_high")}
        by_n.append(r)
    # ---- 見込みの手の埋まりを80%にそろえ、台を増やして1台ずつの止まりを減らす ----
    thin = [row(n, run=n * FIX / .8) for n in (2, 4, 8, 16, 40, 80, 160, 400)]
    # ---- 直す時間の形・動く時間の形 ----
    shapes = []
    for nm, key, sh in SHAPES:
        r = row(N, shape=key); V = watch(*make_field(N, fix_shape=sh)); a, b = wait_band(V), times_band(r["guess_wait"], V)
        shapes.append({"way": "直す時間 " + nm, "guess_wait": r["guess_wait"], "true_wait": r["true_wait"], "times": r["times"], "counted_wait": a[0], "wait_low": a[1], "wait_high": a[2], "counted_times": b[0], "times_low": b[1], "times_high": b[2]})
    for nm, sh in (("30〜90分のどこも同じ", even_half), ("いつも60分", always)):
        V = watch(*make_field(N, run_shape=sh)); a, b = wait_band(V), times_band(base["guess_wait"], V)
        shapes.append({"way": "動く時間 " + nm, "guess_wait": base["guess_wait"], "true_wait": "", "times": "", "counted_wait": a[0], "wait_low": a[1], "wait_high": a[2], "counted_times": b[0], "times_low": b[1], "times_high": b[2]})
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        V = watch(*make_field(N, seed=s)); a, b = wait_band(V), times_band(base["guess_wait"], V)
        remake.append({"seed": s, "wait": a[0], "wait_low": a[1], "wait_high": a[2], "times": b[0], "times_low": b[1], "times_high": b[2]})
    out |= {"by_count": by_n, "same_guess_busy": thin, "shapes": shapes, "remake": remake}
    json.dump(out, open(RES / "a3310_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_count.csv", by_n); write_csv(RES / "same_guess_busy.csv", thin); write_csv(RES / "shapes.csv", shapes); write_csv(RES / "remake.csv", remake)
    s, c = waits(W[N]); write_csv(DATA / "wait_by_run.csv", [{"run": i + 1, "stops": int(c[i]), "wait_mean": float(s[i] / c[i])} for i in range(RUNS)])

    # ---- 図1：見込みと本当の待ち ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); q = out["main"]["counted_wait"]
    v = [base["guess_wait"], base["guess_wait_true_pace"], q[0]]
    ax.bar([0, 1, 2], v, color=[GRAY, GRAY, BLUE], width=.56); ax.errorbar(2, q[0], yerr=[[q[0] - q[1]], [q[2] - q[0]]], fmt="none", ecolor=INK, lw=1, capsize=3)
    for i, x in enumerate(v): ax.text(i, x + .5, f"{round_half_up(x, 2):.2f}分", ha="center", fontsize=10.5)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["同じ勢いで来続けると見込む\n（手の埋まり80%）", f"勢いだけ本当の値に直す\n（手の埋まり{round_half_up(base['true_busy_pct'], 1):.1f}%）", "数えた待ち"], fontsize=10)
    ax.set_ylim(0, 27.5); ax.set_ylabel("直し待ちの平均（分）"); ax.set_title("8台の直し待ち：見込みと、数えた値")
    ax.bar(0, 0, color=GRAY, label="同じ勢いの見込み（式）"); ax.bar(0, 0, color=BLUE, label="数えた値"); ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a3310_guess_and_true.png", SRC + "。平均60分動き、平均6分で直る8台", y=-.01)

    # ---- 図2：台の数ごとの、分と倍率 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3)); x = [r["machines"] for r in by_n]
    ax[0].plot(x, [r["guess_wait"] for r in by_n], color=GRAY, lw=2, marker="s", ms=5, label="同じ勢いの見込み")
    ax[0].plot(x, [r["true_wait"] for r in by_n], color=BLUE, lw=2, label="本当の待ち（線は式、丸は数えた値）")
    z = [r for r in by_n if r["counted_wait"] != ""]; ax[0].plot([r["machines"] for r in z], [r["counted_wait"] for r in z], "o", color=BLUE, ms=6)
    ax[0].set_ylim(0, 58); ax[0].set_ylabel("直し待ちの平均（分）"); ax[0].set_title("分で見る", fontsize=12); ax[0].legend(loc="upper left", fontsize=9, frameon=False)
    ax[1].bar(x, [r["times"] for r in by_n], color="white", edgecolor=INK, width=.62)
    for r in by_n: ax[1].text(r["machines"], r["times"] + .1, f"{round_half_up(r['times'], 2):.2f}", ha="center", fontsize=9)
    ax[1].axhline(1, color=INK, lw=1, ls="--"); ax[1].set_ylim(0, 7.2); ax[1].set_ylabel("見込みが本当の待ちの何倍か（式）"); ax[1].set_title("倍率で見る（点線は1倍）", fontsize=12)
    for a in ax: a.set_xlabel("受け持つ台の数"); a.set_xticks(x)
    fig.tight_layout(); save(fig, "a3310_by_count.png", SRC + "。10台では見込みが限りなく大きくなり、倍率が出ない", y=-.01)

    # ---- 図3：手の埋まりの見込みを80%にそろえて、台を増やす ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(len(thin))
    ax.axhline(24, color=GRAY, lw=2.2, label="同じ勢いの見込み（どれも24分）")
    ax.bar(x, [r["true_wait"] for r in thin], color=BLUE, width=.6, label="本当の待ち（式）")
    for i, r in enumerate(thin): ax.text(i, r["true_wait"] + (.35 if r["true_wait"] < 18 else -.35), f"{round_half_up(r['true_wait'], 1):.1f}分\n{round_half_up(r['times'], 2):.2f}倍", ha="center", va="bottom" if r["true_wait"] < 18 else "top", color=INK if r["true_wait"] < 18 else "white", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['machines']}台\n{r['run_mean']:,.0f}分" for r in thin], fontsize=9.5); ax.set_ylim(0, 31)
    ax.set_xlabel("受け持つ台の数と、動く時間の平均（止まりの見込みの勢いは同じ）"); ax.set_ylabel("直し待ちの平均（分）")
    ax.set_title("台が多く、1台ずつがめったに止まらないほど、見込みに近づく"); ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=2)
    save(fig, "a3310_many_machines.png", SRC + "。直す時間は平均6分。倍率は、見込み÷本当の待ち", y=-.06)


if __name__ == "__main__":
    main()
