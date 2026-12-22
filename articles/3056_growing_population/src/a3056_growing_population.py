"""3056 1代ごとに5%ずつ増えてきた集まりの、10代前の先祖の人数と、当時の人に占める割合（先祖の数）

代ごとの人数を変えて系図を作り、ずっと1,000人だった集まりと比べる。増え方は2・5・10%と、5%ずつ減ってきた置き方を並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (parents, size_at, trace_focus, count_ancestors, expect_ancestors, mean_band, boot_band, round_half_up, rounded, field_check, save,
                    FIELD_EXPECTED, FIELD_SEED, DATA, RES, BLUE, GRAY, INK)

NO = 3056
SRC = "出典：作成者が置いた架空のデータ（記事3056）。"
REMAKE = (304501, 304502, 304503, 305601, 305602)      # 場を作り直すときの種
GROW = (-.05, 0.0, .02, .05, .1)
NAME = {-.05: "5%ずつ減", 0.0: "ずっと\n1,000人", .02: "2%ずつ増", .05: "5%ずつ増", .1: "10%ずつ増"}


def band(v):
    """回ごとの値の平均と95%の幅"""
    return list(mean_band(np.asarray(v, float)))


def ratio(fn, *cols):
    """回ごとの列の平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def write_json(path, d):
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, zorder=4)


def remade(rows, key, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    v = [r[key][0] for r in rows]
    return {"low": min(v), "high": max(v), "main": now, "main_inside": min(v) <= now <= max(v)}


def trace(grow, gens, seed=FIELD_SEED, n=1000):
    """1人の先祖の数（10人の平均）［代×回］"""
    return np.array([count_ancestors(C).mean(1) for _, C, _ in trace_focus(n, gens, seed, grow=grow)])


def case(grow, a, base, t=10):
    """t 代前の値。fewer＝ずっと1,000人より何%少ないか（マイナスは多い）、of_then＝当時の人の何%か、of_now＝いまの1,000人で割った%"""
    m = size_at(t, 1000, grow)
    return {"grow": grow, "gen": t, "people_then": m, "ancestors": band(a[t - 1]), "formula": float(expect_ancestors(1000, t, grow)[-1]),
            "fewer": ratio(lambda x, y: 100 * (1 - x / y), a[t - 1], base[t - 1]), "of_then": band(100 * a[t - 1] / m), "of_now": band(a[t - 1] / 10)}


def walk_check(runs=20, people=10, gens=10, grow=.05):
    """別の作り：1人ずつ番号の集まりでたどって先祖を数え、合わない人の数を返す"""
    size = [size_at(t, 1000, grow) for t in range(gens + 1)]; P = [parents(t, size[t - 1], size[t], now=1000)[:runs] for t in range(1, gens + 1)]; bad = 0
    for t, C, _ in trace_focus(1000, gens, grow=grow):
        pass
    a = count_ancestors(C)
    for k in range(runs):
        for i in range(people):
            s = {i}
            for p in P:
                s = {int(z) for h in s for z in p[k, h]}
            bad += len(s) != a[k, i]
    return {"people": runs * people, "mismatch": int(bad)}


def main():
    out = {"field_check": check_field()}; T = {g: trace(g, 15) for g in GROW}; base = T[0.0]
    cases = [case(g, T[g], base) for g in GROW]; m = out["main"] = cases[GROW.index(.05)]; out["cases"] = cases
    a = trace(0.0, 10, n=614)[9]; out["always_614"] = {"ancestors": band(a), "of_then": band(100 * a / 614)}
    out["gens_5pct"] = gens = [case(.05, T[.05], base, t) for t in range(1, 16)]; out["peak_gen_5pct"] = int(np.argmax([r["ancestors"][0] for r in gens])) + 1; re = []
    for s in REMAKE:
        b = trace(0.0, 10, s)
        for g in (.05, .02, .1, -.05):
            re.append({"seed": s, **{k: v for k, v in case(g, trace(g, 10, s), b).items() if k in ("grow", "ancestors", "fewer", "of_then")}})
    out["remake"] = re; out["remake_range"] = {str(g): {k: remade([r for r in re if r["grow"] == g], k, next(c for c in cases if c["grow"] == g)[k][0]) for k in ("ancestors", "fewer", "of_then")} for g in (.05, .02, .1, -.05)}
    out["walk_check"] = walk_check(); write_json(RES / "a3056_main.json", out)
    line = lambda r: {"grow": r["grow"], "gen": r["gen"], "people_then": r["people_then"], **flat("ancestors", r["ancestors"]), "formula": r["formula"], **flat("fewer", r["fewer"]), **flat("of_then", r["of_then"]), "of_now": r["of_now"][0]}
    write_csv(RES / "by_growth.csv", [line(r) for r in cases]); write_csv(RES / "by_gen_5pct.csv", [{**line(r), "always_1000": float(base[r["gen"] - 1].mean())} for r in gens])
    write_csv(RES / "remake.csv", [{"seed": r["seed"], "grow": r["grow"], **flat("ancestors", r["ancestors"]), **flat("fewer", r["fewer"]), **flat("of_then", r["of_then"])} for r in re])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, **{"gen10_grow_%d" % round(100 * g): float(T[g][9, i]) for g in GROW}} for i in range(1000)])

    # 図1：増え方ごとの人数と割合
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6)); fig.subplots_adjust(wspace=.25); x = np.arange(5)
    for q, key, lim in ((ax[0], "ancestors", 1850), (ax[1], "of_then", 85)):
        for i, r in enumerate(cases):
            q.bar(i, r[key][0], .6, color=BLUE, hatch="//" if r["grow"] == 0 else None, edgecolor="white" if r["grow"] == 0 else BLUE, label="1人の先祖" if i == 0 else ("1人の先祖（ずっと1,000人）" if i == 1 else None))
            if key == "ancestors":
                q.text(i, r[key][0] - 40, num(r[key][0]) + "人", ha="center", va="top", fontsize=8.5, color="white", bbox={"fc": BLUE, "ec": "none", "pad": 1})
            else:
                q.text(i, r[key][0] + 2, num(r[key][0]) + "%", ha="center", fontsize=9)
        bands(q, x, [r[key] for r in cases]); q.set_xticks(x, [NAME[g] for g in GROW], fontsize=9.5); q.set_ylim(0, lim)
    ax[0].plot(x, [r["people_then"] for r in cases], color=GRAY, marker="D", ls="none", ms=8, label="10代前の当時の人数")
    for i, r in enumerate(cases):
        ax[0].text(i, r["people_then"] + 50, f"{r['people_then']:,}", ha="center", fontsize=9, color="#5b5a55")
    ax[0].set_ylabel("人数"); ax[1].set_ylabel("当時の人に占める割合（%）"); ax[0].legend(frameon=False, loc="upper right", fontsize=9); ax[1].legend(frameon=False, loc="upper left", fontsize=9)
    ax[0].set_title("10代前の先祖の人数は、増え方で大きく動く", loc="left"); ax[1].set_title("当時の人の何%に当たるか", loc="left"); save(fig, "a3056_by_growth.png", SRC)

    # 図2：代ごとの人数（5%ずつ増えてきた集まり）
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); g = range(1, 16)
    ax.plot(g, [r["people_then"] for r in gens], color=GRAY, marker="D", ms=5, label="当時の人数（5%ずつ増えてきた集まり）"); ax.plot(g, base.mean(1), color=BLUE, marker="s", ms=5, ls="--", mfc="white", label="1人の先祖（ずっと1,000人）"); ax.plot(g, [r["ancestors"][0] for r in gens], color=BLUE, marker="o", label="1人の先祖（5%ずつ増えてきた集まり）")
    ax.annotate(num(m["ancestors"][0]) + "人", (10, m["ancestors"][0]), xytext=(0, -17), textcoords="offset points", fontsize=9, ha="left"); ax.annotate(num(base[9].mean()) + "人", (10, base[9].mean()), xytext=(-8, 5), textcoords="offset points", fontsize=9, ha="right")
    ax.set_xticks(g); ax.set_ylim(0, 1280); ax.set_xlabel("何代前か"); ax.set_ylabel("人数"); ax.legend(frameon=False, loc="upper center", ncol=1, fontsize=9)
    ax.set_title("増えてきた集まりでは、さかのぼると先祖の人数が頭を打って減る", loc="left"); save(fig, "a3056_by_gen.png", SRC)

    # 図3：ずっと1,000人との差
    fig, ax = plt.subplots(figsize=(8, 4.3)); y = [-r["fewer"][0] for r in cases]
    for i, r in enumerate(cases):
        ax.bar(i, y[i], .6, color=BLUE, label="1人の先祖" if i == 0 else None); ax.text(i, y[i] + (1.5 if y[i] >= 0 else -1.5), ("+" if y[i] > 0 else "−" if y[i] < 0 else "") + num(abs(y[i])) + "%", ha="center", va="bottom" if y[i] >= 0 else "top")
    bands(ax, x, [[0, -r["fewer"][2], -r["fewer"][1]] for r in cases]); ax.axhline(0, color=INK, lw=1); ax.set_xticks(x, [NAME[g] for g in GROW]); ax.set_ylim(-55, 38); ax.set_ylabel("ずっと1,000人のときとの差（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("増えてきたか減ってきたかで、10代前の先祖の人数の差は向きが変わる", loc="left", fontsize=12); save(fig, "a3056_difference.png", SRC)


if __name__ == "__main__":
    main()
