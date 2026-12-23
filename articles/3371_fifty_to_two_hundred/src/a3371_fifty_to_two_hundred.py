"""3371 同じ7×7の広場で点を50個から200個に増やすと、ぶれ5割のときのそろい具合は何倍になるのか？（群れの動き）

50個と200個のそろい具合の比を数え、ぶれの割合と見る範囲を変えて、倍率の動きと逆になる所を確かめる。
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


LEVELS = (.1, .3, .4, .5, .6, .7, 1.)


def row(name, a, b, **more):
    """50個 a と200個 b の平均・差・倍（倍は頭からそろう回どうし、点の値は全部の回の平均の比）"""
    x, y, t, e = mean_band(a), mean_band(b), times(b, a), diff(b, a)
    return {"setting": name, **more, "order_50": x[0], "low_50": x[1], "high_50": x[2], "order_200": y[0], "low_200": y[1], "high_200": y[2],
            "times": t[0], "times_low": t[1], "times_high": t[2], "diff": e[0], "diff_low": e[1], "diff_high": e[2]}


def inside(ax, x, r, n, nd, size):
    """棒の値。高い棒では、天井の線と重ならないように棒の中に書く"""
    v = r[f"order_{n}"]; tall = v > .3
    ax.text(x, r[f"low_{n}"] - .02 if tall else r[f"high_{n}"] + .02, two(v, nd), ha="center", va="top" if tall else "bottom", fontsize=size, color="white" if tall and n == 200 else INK)


def main():
    out = {"field_check": checked()}
    a, m, b = (flock(.5, n=n, mates=True, keep=True) for n in (50, 100, 200)); v = {n: tail(z["order"]) for n, z in ((50, a), (100, m), (200, b))}
    out["order_100"] = mean_band(v[100]); out["mates"] = {str(n): mean_band(tail(z["mates"])) for n, z in ((50, a), (100, m), (200, b))}
    out["times_100_over_50"] = times(v[100], v[50]); out["times_200_over_100"] = times(v[200], v[100])
    out["run_200_higher_pct"] = float(100 * (v[200] > v[50]).mean())
    out["ceiling"] = ceiling(.5); out["ceiling_over_50"] = ceiling(.5) / float(v[50].mean()); out["chance"] = {str(n): random_order(n) for n in (50, 100, 200)}; out["chance_200_over_50"] = random_order(200) / random_order(50)
    # ---- ぶれを変える ----
    rows = [row(f"ぶれ{round(q * 10)}割", v[50], v[200], noise=q, ceiling=ceiling(q)) if q == .5 else row(f"ぶれ{round(q * 10)}割", order(q, n=50, runs=50), order(q, n=200, runs=40), noise=q, ceiling=ceiling(q)) for q in LEVELS]
    out["by_noise"] = rows; out["main"] = rows[LEVELS.index(.5)]
    # ---- 見る範囲を変える（ぶれ4割） ----
    sight = [row(f"範囲{s:g}", order(.4, n=50, runs=50, sight=s), order(.4, n=200, runs=40, sight=s), sight=s, ceiling=ceiling(.4)) for s in (.5, 1., 2.)]
    out["by_sight_noise4"] = sight
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        x, y = float(order(.5, n=50, seed=s).mean()), float(order(.5, n=200, seed=s).mean()); remake.append({"seed": s, "order_50": x, "order_200": y, "times": y / x, "diff": y - x})
    out["remake"] = remake
    json.dump(out, open(RES / "a3371_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_noise.csv", rows); write_csv(RES / "by_sight.csv", sight); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "by_run.csv", [{"run": i + 1} | {f"order_{n}": float(v[n][i]) for n in v} for i in range(RUNS)])

    # ---- 図1：ぶれごとの50個と200個 ----
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.4, 7), sharex=True, gridspec_kw=dict(height_ratios=(3, 2))); x = np.arange(len(LEVELS)); w = .37
    for off, n, kw in ((-w / 2, 50, dict(color=LIGHT, ec=INK, lw=.7)), (w / 2, 200, dict(color=PURPLE))):
        ax.bar(x + off, [r[f"order_{n}"] for r in rows], w, label=f"{n}個", **kw)
        for i, r in enumerate(rows): ax.errorbar(i + off, r[f"order_{n}"], yerr=err((r[f"order_{n}"], r[f"low_{n}"], r[f"high_{n}"])), fmt="none", ecolor=INK, lw=1, capsize=2); inside(ax, i + off, r, n, 2, 8.5)
    for i, r in enumerate(rows):
        if r["noise"] < 1: ax.plot([i - .42, i + .42], [r["ceiling"]] * 2, color=GRAY, ls="--", lw=2, label="式の天井" if i == 0 else None)
    ax.set_ylim(0, 1.12); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("そろい具合"); ax.legend(fontsize=9.5, frameon=False, loc="upper right"); ax.set_title("同じ広場で50個を200個に増やしたときの倍率は、ぶれで大きく変わる", fontsize=12.5)
    t = [r["times"] for r in rows]; bx.bar(x, t, .55, color="white", ec=INK, lw=1.2, label="200個÷50個"); bx.axhline(1, color=INK, ls=":", lw=1.2, label="1倍（変わらない）")
    for i, r in enumerate(rows): bx.errorbar(i, r["times"], yerr=err((r["times"], r["times_low"], r["times_high"])), fmt="none", ecolor=INK, lw=1, capsize=3); bx.text(i, r["times_high"] + .05, two(r["times"]) + "倍", ha="center", fontsize=9.5)
    bx.set_ylim(0, 2.5); bx.set_ylabel("何倍か"); bx.set_xticks(x); bx.set_xticklabels([f"{round(q * 10)}割" for q in LEVELS]); bx.set_xlabel("向きのぶれ"); bx.legend(fontsize=9.5, frameon=False, loc="upper right", ncol=2); fig.tight_layout()
    save(fig, "a3371_by_noise.png", SRC + "。7×7の広場、見る範囲1。細い線は95%の幅。ぶれ10割の天井は0", y=.01)

    # ---- 図2：見る範囲（ぶれ4割） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for off, n, kw in ((-w / 2, 50, dict(color=LIGHT, ec=INK, lw=.7)), (w / 2, 200, dict(color=PURPLE))):
        ax.bar(np.arange(3) + off, [r[f"order_{n}"] for r in sight], w, label=f"{n}個", **kw)
        for i, r in enumerate(sight): ax.errorbar(i + off, r[f"order_{n}"], yerr=err((r[f"order_{n}"], r[f"low_{n}"], r[f"high_{n}"])), fmt="none", ecolor=INK, lw=1, capsize=2); inside(ax, i + off, r, n, 4, 9)
    ax.axhline(ceiling(.4), color=GRAY, ls="--", lw=2, label="式の天井", zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"範囲{r['sight']:g}\n（{two(r['times'], 4)}倍）" for r in sight]); ax.set_ylim(0, 1); ax.set_ylabel("そろい具合"); ax.legend(fontsize=9.5, frameon=False, ncol=3, loc="upper left"); ax.set_title("広く見る群れは50個でも天井に近く、増やしても上がる余地が少ない", fontsize=12)
    save(fig, "a3371_by_sight.png", SRC + "。7×7の広場、ぶれ4割。細い線は95%の幅")

    # ---- 図3：見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.8))
    for ax, z, n, c in ((axes[0], a, 50, LIGHT), (axes[1], b, 200, PURPLE)):
        px, py, h = z["end"][0]; ax.quiver(px, py, np.cos(h), np.sin(h), color=c, ec=INK, lw=.4 if n == 50 else 0, scale=22, width=.007, pivot="mid", label=f"{n}個")
        ax.set_xlim(0, 7); ax.set_ylim(0, 7); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(True) for q in ax.spines.values()]; ax.set_title(f"{n}個：この刻みのそろい具合 {two(z['order'][0, -1])}", fontsize=11.5); ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.01), frameon=False)
    fig.suptitle("1回目の、いちばん後ろの刻みの場所と向き（ぶれ5割）", y=.99); fig.tight_layout()
    save(fig, "a3371_sample.png", SRC + "。7×7の広場、見る範囲1。1回の1刻みだけの姿で、平均の値ではない", y=-.03)


if __name__ == "__main__":
    main()
