"""3369 全員の向きがでたらめで、だれも合わせていなくても、そろい具合は0にならず、50個ではいくつ、200個ではいくつなのか？（群れの動き）

答えは式で決まる。向きだけを引いた値・ぶれ10割で動かした値を式と照らし合わせ、同じ向きの組があるとき・合わせる決まりがあるときと比べる。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3369）"
REMAKE = tuple(336901 + i for i in range(5))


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


def order(noise, **kw):
    """回ごとの、後ろの300刻みのそろい具合"""
    return tail(flock(noise, **kw)["order"])


def diff(a, b):
    """同じ回どうしの差 a−b の平均と幅（頭からそろう回だけ）"""
    n = min(len(a), len(b)); return mean_band(a[:n] - b[:n])


def times(a, b):
    """平均どうしの比 a÷b と幅（頭からそろう回だけ）"""
    n = min(len(a), len(b)); return boot_band(lambda x, y: x / y, a[:n], b[:n])


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


COUNTS = (50, 100, 200)
DRAWS = 100000
COLOR = {50: LIGHT, 100: BLUE, 200: PURPLE}
LOOK = {50: dict(color=LIGHT, ec=INK, lw=.7), 100: dict(color=BLUE), 200: dict(color=PURPLE)}


def draws(n, same=1):
    """向きだけを10万回引いた、1回ごとのそろい具合。same＝何個ずつ同じ向きの組にするか"""
    g = np.random.default_rng([FIELD_SEED, 1000000 + n]); out = []
    for _ in range(DRAWS // 5000):
        a = g.random((5000, n // same)) * 2 * np.pi; a = np.repeat(a, same, axis=1)
        out.append(np.hypot(np.cos(a).mean(1), np.sin(a).mean(1)))
    return np.concatenate(out)


def main():
    out = {"field_check": checked()}
    # ---- 式 ----
    F = {n: random_order(n) for n in (10, 25, 40, 50, 100, 200, 400)}
    out["formula"] = {str(n): F[n] for n in F}; out["formula_short"] = {str(n): float(np.sqrt(np.pi / 4 / n)) for n in F}
    out["formula_200_over_50"] = F[200] / F[50]
    # ---- 向きだけを10万回引く ----
    one, rows = {n: draws(n) for n in COUNTS}, []
    for n in COUNTS:
        v = one[n]; q = np.quantile(v, (.05, .5, .95)); m = mean_band(v)
        rows.append({"points": n, "formula": F[n], "mean": m[0], "low": m[1], "high": m[2], "point5": float(q[0]), "point50": float(q[1]), "point95": float(q[2]), "over_013_pct": float(100 * (v > .13).mean())})
    out["draws"] = rows; out["draws_200_higher_than_50"] = mean_band(100. * (one[200] > one[50]))
    # ---- 5個ずつ同じ向き ----
    five = []
    for n in COUNTS:
        v = draws(n, 5); m = mean_band(v); f = random_order(n // 5); five.append({"points": n, "free_headings": n // 5, "formula": f, "mean": m[0], "low": m[1], "high": m[2], "times_formula": f / F[n]})
    out["five_alike"] = five
    # ---- 動かす：ぶれ10割（でたらめ）と、7割（合わせる決まりが少し残る） ----
    full = {n: order(1., n=n) for n in COUNTS}; part = {n: order(.7, n=n, runs=40 if n == 200 else 50 if n == 50 else RUNS) for n in COUNTS}
    out["moving_full"] = {str(n): mean_band(full[n]) for n in COUNTS}; out["moving_full_50_400runs"] = mean_band(order(1., n=50, runs=400))
    out["moving_full_200_over_50"] = times(full[200], full[50])
    out["moving_07"] = {str(n): mean_band(part[n]) for n in COUNTS}; out["moving_07_200_over_50"] = times(part[200], part[50])
    # ---- 種を替える ----
    remake = [{"seed": s} | {f"full_{n}": float(order(1., n=n, seed=s, runs=40 if n == 200 else 100).mean()) for n in COUNTS} for s in REMAKE]
    # 50個・400回の値が式からわずかに外れたのが偶然かどうかを、別の種の400回ずつで見る
    more = [order(1., n=50, runs=400, seed=s) for s in REMAKE]
    out["remake_50_400runs"] = [{"seed": s, "order": mean_band(v)} for s, v in zip(REMAKE, more)]; out["remake_50_2000runs"] = mean_band(np.concatenate(more))
    out["remake"] = remake; out["remake_mean"] = {str(n): float(np.mean([r[f"full_{n}"] for r in remake])) for n in COUNTS}
    json.dump(out, open(RES / "a3369_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_count.csv", rows); write_csv(RES / "five_alike.csv", five); write_csv(RES / "remake.csv", remake)
    edge = np.arange(0, .4001, .01); h = {n: np.histogram(one[n], edge)[0] / DRAWS * 100 for n in COUNTS}
    write_csv(DATA / "one_draw.csv", [{"from": float(edge[i]), "to": float(edge[i + 1])} | {f"pct_{n}": float(h[n][i]) for n in COUNTS} for i in range(40)])

    # ---- 図1：点の数と式 ----
    x = np.arange(3); w = .36; fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, n in enumerate(COUNTS):
        ax.bar(i - w / 2, rows[i]["mean"], w, **LOOK[n], label=f"1個ずつでたらめ（{n}個）"); ax.text(i - w / 2, F[n] + .006, two(F[n], 4), ha="center", fontsize=9.5)
        ax.bar(i + w / 2, five[i]["mean"], w, color=ORANGE, label="5個ずつ同じ向きの組" if i == 0 else None); ax.text(i + w / 2, five[i]["formula"] + .006, two(five[i]["formula"], 4), ha="center", fontsize=9.5)
        for z, f in ((i - w / 2, F[n]), (i + w / 2, five[i]["formula"])):
            ax.plot([z - w / 2, z + w / 2], [f, f], color=GRAY, ls="--", lw=2, label="式の値" if (i, f) == (0, F[50]) else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}個" for n in COUNTS]); ax.set_ylim(0, .36); ax.set_ylabel("そろい具合の平均"); ax.legend(fontsize=9, frameon=False, loc="upper right", ncol=2)
    ax.set_title("だれも合わせていなくても0にならない。同じ向きの組があると大きく出る", fontsize=12)
    save(fig, "a3369_by_count.png", SRC + "。棒は向きだけを10万回引いた平均、数字は式の値。縦の軸は0.36まで")

    # ---- 図2：1回ごとの振れ ----
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, n, r in zip(axes, COUNTS, rows):
        ax.bar(edge[:-1], h[n], .01, align="edge", color=COLOR[n], ec=INK if n == 50 else "white", lw=.5, label=f"{n}個")
        ax.axvline(r["formula"], color=GRAY, ls="--", lw=2, label="平均（式の値）"); ax.plot([r["point5"], r["point95"]], [14.6] * 2, color=INK, lw=1.2, marker="|", ms=8, label="5%点から95%点")
        ax.text(.395, 3.2, f"5%点 {two(r['point5'], 4)}\n95%点 {two(r['point95'], 4)}", ha="right", fontsize=10); ax.set_ylim(0, 16); ax.set_xlim(0, .4); ax.set_ylabel("回の割合（%）"); ax.legend(fontsize=9, frameon=False, loc="upper right")
    axes[2].set_xlabel("1回ごとのそろい具合（0.01きざみ）"); axes[0].set_title("でたらめな向きの1回の値は、平均のまわりで大きく振れる"); fig.tight_layout()
    save(fig, "a3369_one_draw.png", SRC + "。向きだけを10万回引いた割合。横の軸は0.4まで", y=.01)

    # ---- 図3：動かしたとき ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, k, tt in ((axes[0], full, "ぶれ10割（でたらめ）"), (axes[1], part, "ぶれ7割（少し合う）")):
        for i, n in enumerate(COUNTS):
            m = mean_band(k[n]); ax.bar(i, m[0], .6, **LOOK[n], label=f"{n}個"); ax.errorbar(i, m[0], yerr=err(m), fmt="none", ecolor=INK, lw=1, capsize=3); ax.text(i, m[2] + .02, two(m[0], 4), ha="center", fontsize=10)
            ax.plot([i - .36, i + .36], [F[n]] * 2, color=GRAY, ls="--", lw=2, label="式の値（でたらめな向き）" if i == 2 else None)
        ax.set_xticks(x); ax.set_xticklabels([f"{n}個" for n in COUNTS]); ax.set_ylim(0, 1); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("そろい具合の平均"); axes[1].legend(fontsize=9.5, frameon=False); fig.suptitle("向きが少し合うぶれ7割では、200個と50個の差がほとんど見えない", y=.98); fig.tight_layout()
    save(fig, "a3369_moving.png", SRC + "。7×7の広場、見る範囲1。後ろの300刻みの平均、細い線は95%の幅", y=-.01)


if __name__ == "__main__":
    main()
