"""3296 100歩以内に会えた組だけの記録で平均を出すと、待つのと2人とも歩くのとの1.65倍の差は、何倍に見えるのか？（はぐれた相手探し）

共通の場（場の種3285）の4つの動き方で、まだ会っていない割合を1歩ずつ出し、100歩以内に会えた組だけの平均を作る。
全部の組の平均と並べ、比と順がどう見えるかを調べる。線の歩数・会場の広さ・見える距離も変える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, exact_left, pair_left, pair_mean, mean_steps, quick_mean, make_starts, walk_pairs, mean_band, ratio_band,
                    field_check, rounded, FIELD_EXPECTED, FIELD_SEED, WAITS, RES, DATA, save, BLUE, ORANGE, INK)

SRC = "出典：作成者が置いた架空の会場（乱数の種 3285）"
REMAKES = (328501, 328502, 328503, 328504, 328505)
LINE = 100
NAMES = {"random_wait": "待つ相手をでたらめに探す", "random_random": "2人ともでたらめに歩く", "route_wait": "待つ相手を順に探す", "route_route": "2人とも順に回る"}
H = make_hall()


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def walked(seed, name):
    a, b, way = make_starts(seed); return walk_pairs(H, a, b, way, WAITS[name], np.random.default_rng([seed, 2, list(WAITS).index(name)]))


def compare(w, r, mw, mr, line=LINE):
    """w・r＝待つ・2人とも歩くの、まだ会っていない割合。mw・mr＝全部の組の平均"""
    a, b = quick_mean(w, line), quick_mean(r, line)
    return {"line": line, "wait_met": a[0], "walk_met": b[0], "seen_times": a[0] / b[0], "true_times": mw / mr, "wait_met_pct": 100 * a[1], "walk_met_pct": 100 * b[1]}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = {k: exact_left(H, k) for k in WAITS}; m = {k: mean_steps(v) for k, v in L.items()}; w, r = L["random_wait"], L["random_random"]; mw, mr = m["random_wait"], m["random_random"]
    out["main"] = compare(w, r, mw, mr)
    rows = []
    for k, v in L.items():
        q = quick_mean(v, LINE); rows.append({"way": NAMES[k], "true_mean": m[k], "met_mean": q[0], "met_pct": 100 * q[1], "looks_shorter_pct": 100 * (1 - q[0] / m[k])})
    out["four_ways"] = rows; write(RES / "four_ways.csv", rows)
    out["by_line"] = [compare(w, r, mw, mr, n) for n in (50, 100, 200, 300, 500, 1000)]; write(RES / "by_line.csv", out["by_line"])
    curve = [compare(w, r, mw, mr, n) for n in range(10, 2001, 10)]; write(DATA / "seen_times_by_line.csv", curve)
    write(DATA / "left_by_step.csv", [dict(step=t, **{k: float(v[t]) if t < len(v) else 0.0 for k, v in L.items()}) for t in range(301)])

    # 直し方：a は会えなかった組を100歩として入れる、b は会えなかった組の歩数も足し、会えた組の数で割る
    cap = float(w[:LINE].sum()), float(r[:LINE].sum()); per = cap[0] / (1 - w[LINE]), cap[1] / (1 - r[LINE])
    out["repair"] = [{"how": n, "wait": float(x), "walk": float(y), "times": float(x / y)} for n, x, y in (
        ("全部の組（本当の平均）", mw, mr), ("会えた組だけ", out["main"]["wait_met"], out["main"]["walk_met"]), ("会えなかった組を100歩として入れる", *cap), ("歩数の合計÷会えた組の数", *per))]
    write(RES / "repair.csv", out["repair"])

    rows = []
    h = make_hall(20); rows.append(dict(case="会場20×20", **compare(pair_left(h, "wait", until=LINE), pair_left(h, until=LINE), pair_mean(h, "wait"), pair_mean(h))))
    for s in (1, 2):
        x, y = pair_left(H, "wait", s), pair_left(H, sight=s); rows.append(dict(case=f"見える距離{s}マス", **compare(x, y, mean_steps(x), mean_steps(y))))
    h = make_hall(edge="inside"); x, y = pair_left(h, "wait"), pair_left(h); rows.append(dict(case="会場の外への向きは選ばない", **compare(x, y, mean_steps(x), mean_steps(y))))
    out["other_field"] = rows; write(RES / "other_field.csv", rows)

    a, b = walked(FIELD_SEED, "random_wait"), walked(FIELD_SEED, "random_random"); p, q = a[a <= LINE], b[b <= LINE]
    out["walked"] = {"wait_met": mean_band(p), "walk_met": mean_band(q), "seen_times": ratio_band(p, q), "wait_met_pct": mean_band(100 * (a <= LINE)), "walk_met_pct": mean_band(100 * (b <= LINE)), "wait_met_pairs": len(p), "walk_met_pairs": len(q)}
    out["remake"] = []
    for sd in REMAKES:
        a, b = walked(sd, "random_wait"), walked(sd, "random_random"); p, q = a[a <= LINE], b[b <= LINE]
        out["remake"].append({"seed": sd, "wait_met": float(p.mean()), "walk_met": float(q.mean()), "seen_times": float(p.mean() / q.mean()), "true_times": float(a.mean() / b.mean()), "walk_shorter_pct": float(100 * (1 - q.mean() / b.mean()))})
    write(RES / "remake.csv", out["remake"])
    json.dump(out, open(RES / "a3296_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図
    f = out["four_ways"]; style = [("white", ORANGE), (ORANGE, ORANGE), ("white", BLUE), (BLUE, BLUE)]; fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True)
    for ax, k, t, top in ((axes[0], "true_mean", "全部の組の平均", 340), (axes[1], "met_mean", "100歩以内に会えた組だけの平均", 62)):
        for i, q in enumerate(f):
            ax.barh(i, q[k], .58, color=style[i][0], edgecolor=style[i][1], lw=1.8); ax.text(q[k] + top * .015, i, f"{q[k]:.4f}", va="center", fontsize=9.5)
        ax.set(xlabel="歩数", xlim=(0, top)); ax.set_title(t, fontsize=12)
    axes[0].set_yticks(range(4), [q["way"] for q in f]); axes[0].invert_yaxis()
    fig.suptitle("会えた組だけで比べると、いちばん早い動き方がいちばん遅く見える", y=1.02); save(fig, "a3296_four_ways.png", SRC + "。左右で横軸の目盛りが違う")

    fig, ax = plt.subplots(figsize=(8, 4.6)); ax.plot([c["line"] for c in curve], [c["seen_times"] for c in curve], color=INK, lw=2, label="線までに会えた組だけの平均の比")
    ax.axhline(mw / mr, color=INK, ls="--", lw=1.2, label=f"全部の組の平均の比 {mw / mr:.4f}倍"); ax.axhline(1, color=INK, ls=":", lw=1.2, label="差がない（1倍）")
    ax.plot([LINE], [out["main"]["seen_times"]], "o", color=INK); ax.annotate(f"100歩の線 {out['main']['seen_times']:.4f}倍", (LINE, out["main"]["seen_times"]), (190, .84), fontsize=10, arrowprops={"arrowstyle": "-", "color": INK, "lw": .8})
    ax.set(xlabel="記録に残す線（歩）", ylabel="待つ÷2人とも歩く（倍）", xlim=(0, 2000), ylim=(.7, 1.9)); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("線が短いほど、待つのと歩くのとの差が消える"); save(fig, "a3296_by_line.png", SRC + "。どちらも、でたらめに歩いて探す")

    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for i, q in enumerate(out["repair"]):
        ax.barh(i, q["times"], .55, color="white", edgecolor=INK, lw=1.4); ax.text(q["times"] + .02, i, f"{q['times']:.4f}倍", va="center", fontsize=10)
    ax.axvline(1, color=INK, ls=":", lw=1.2, label="差がない（1倍）"); ax.set_yticks(range(4), [q["how"] for q in out["repair"]]); ax.invert_yaxis(); ax.set(xlabel="待つ÷2人とも歩く（倍）", xlim=(0, 1.95))
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=9.5); ax.set_title("同じ100歩の線でも、割り方で比は変わる", loc="left"); save(fig, "a3296_repair.png", SRC + "。どちらも、でたらめに歩いて探す", y=-.04)


if __name__ == "__main__":
    main()
