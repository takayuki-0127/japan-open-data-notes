"""3289 見える距離を0マスから1マス、2マスと延ばすと、2人ともでたらめに歩く組の平均の歩数は何分の1ずつになるのか？（はぐれた相手探し）

共通の場（場の種3285）。見える距離は歩数で測る（ななめの隣は2マス）。
でたらめに歩く値は、2人の位置の割合を1歩ずつ送って解く。順に回る値は、始めのマスと向きを全部並べて出す。
20,000組を歩かせた値は照らし合わせに使う。
"""
import json
import numpy as np
from common import (make_hall, make_starts, walk_pairs, exact_left, pair_left, pair_mean, mean_steps, slow_mean, mean_band, ratio_band,
                    round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, PAIRS, WAITS, RES, DATA, save, plt, ORANGE, BLUE, INK)

SRC = "出典：作成者が置いた架空の場（記事3289。乱数の種 3285）"
H = make_hall()
NAMES = {"random_random": "2人ともでたらめ", "random_wait": "待つ相手をでたらめに探す", "route_wait": "待つ相手を順に探す", "route_route": "2人とも順に回る"}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"

def walked(seed, name, hall=None, pairs=PAIRS, **kw):
    """2人を歩かせた、組ごとの歩数（共通の場と同じ引き方）"""
    hall = hall or H; a, b, way = make_starts(seed, pairs, hall["side"])
    return walk_pairs(hall, a, b, way, WAITS[name], np.random.default_rng([seed, 2, list(WAITS).index(name)]), **kw)


def two_steps(case, q):
    return {"case": case, "sight0": q[0], "sight1": q[1], "sight2": q[2], "one_over_0to1": q[0] / q[1], "one_over_1to2": q[1] / q[2]}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = {s: pair_left(H, sight=s) for s in range(5)}; m = {s: mean_steps(v) for s, v in L.items()}; rows = []
    for s in range(5):
        rows.append({"sight": s, "mean": m[s], "one_over_from_previous": m[s - 1] / m[s] if s else 1.0, "one_over_from_0": m[0] / m[s],
                     "seen_squares_mean": float((H["dist"] <= s).sum(1).mean()), "seen_at_start_pct": 100 * float(1 - L[s][0]),
                     "mean_without_seen_at_start": m[s] / float(L[s][0]), "median": int(np.argmax(L[s] <= .5)),
                     "q90": int(np.argmax(L[s] <= .1)), "slow_tenth_mean": slow_mean(L[s])})
    out["main"] = rows; wcsv(DATA / "by_sight.csv", rows)
    # ---- 動き方・会場・見え方・歩き方を変える ----
    cs = [two_steps(NAMES["random_random"], [m[s] for s in range(3)])]
    for k in ("random_wait", "route_wait", "route_route"):
        cs.append(two_steps(NAMES[k], [mean_steps(exact_left(H, k, sight=s)) for s in range(3)]))
    h = make_hall(20); cs.append(two_steps("2人ともでたらめ・会場20×20", [pair_mean(h, sight=s) for s in range(3)]))
    box = np.maximum(np.abs(H["x"][:, None] - H["x"]), np.abs(H["y"][:, None] - H["y"]))
    cs.append(two_steps("2人ともでたらめ・ななめの隣も1マスと数える", [mean_steps(pair_left(H, sight=box <= s)) for s in range(3)]))
    h = make_hall(edge="inside"); cs.append(two_steps("2人ともでたらめ・会場の外への向きは選ばない", [mean_steps(pair_left(h, sight=s)) for s in range(3)]))
    out["cases"] = cs; wcsv(RES / "cases.csv", cs)
    # ---- 歩かせた値と、場の作り直し5通り ----
    v = [walked(FIELD_SEED, "random_random", sight=s) for s in range(3)]
    out["walked"] = {"pairs": PAIRS, "mean": [mean_band(x) for x in v], "one_over_0to1": ratio_band(v[0], v[1]), "one_over_1to2": ratio_band(v[1], v[2])}
    out["remake"] = []
    for k in range(1, 6):
        sd = FIELD_SEED * 100 + k; out["remake"].append({"seed": sd, **two_steps("作り直し", [float(walked(sd, "random_random", sight=s).mean()) for s in range(3)])})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in ("one_over_0to1", "one_over_1to2")}
    with open(RES / "a3289_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：見える距離と平均の歩数 ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); x = np.arange(5); y = [m[s] for s in x]
    ax.plot(x, y, "-o", color=ORANGE, lw=2, ms=8, label="2人ともでたらめに歩く")
    for s in x:
        ax.text(s + .06, y[s] + 5, f"{lab(y[s])}歩" + (f"\n（前の{lab(y[s - 1] / y[s])}分の1）" if s else ""), fontsize=10)
    ax.set_xticks(x); ax.set_xlim(-.2, 4.9); ax.set_ylim(0, 190); ax.set_xlabel("見える距離（マス。歩数で測り、ななめの隣は2マス）"); ax.set_ylabel("会うまでの平均の歩数")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("この場では、1マス延ばして約2分の1、次の1マスは約1.7分の1")
    save(fig, "a3289_mean_by_sight.png", SRC + "。会場10×10、式で解いた値")

    # ---- 図2：動き方で、1マス目と2マス目のどちらが効くかが変わる ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); w = .36
    for i, r in enumerate(cs[:4]):
        for d, k, ht in ((-w / 2, "one_over_0to1", ""), (w / 2, "one_over_1to2", "///")):
            ax.bar(i + d, r[k], w, color="white", ec=INK, hatch=ht, lw=1.2, label={"": "0→1マス", "///": "1→2マス"}[ht] if i == 0 else None)
            ax.text(i + d, r[k] + .03, lab(r[k]), ha="center", fontsize=10)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.text(3.98, 1.02, "1＝縮まない", ha="right", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlim(-.5, 4); ax.set_xticks(range(4)); ax.set_xticklabels(["2人とも\nでたらめ", "待つ相手を\nでたらめに探す", "待つ相手を\n順に探す", "2人とも\n順に回る"]); ax.set_ylim(0, 2.4)
    ax.set_ylabel("平均の歩数が何分の1になるか"); ax.legend(frameon=False, ncol=2, loc="upper right"); ax.set_title("順に回る動き方では、2マス目の方がよく縮む")
    save(fig, "a3289_by_moves.png", SRC + "。会場10×10、式で解いた値と全部並べた値")

    # ---- 図3：見えるマスの数ほどは縮まない ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); a = [r["seen_squares_mean"] for r in rows]; b = [r["one_over_from_0"] for r in rows]
    ax.plot(x, a, "--s", color=INK, label="見えるマスの数が何倍か"); ax.plot(x, b, "-o", color=ORANGE, lw=2, label="平均の歩数が何分の1か")
    for s in x[1:]:
        ax.text(s - .08, a[s] + .5, f"{lab(a[s])}倍", ha="right", fontsize=10); ax.text(s + .07, b[s] - 1.5, f"{lab(b[s])}分の1", ha="left", fontsize=10)
    ax.set_xticks(x); ax.set_xlim(-.2, 4.7); ax.set_ylim(0, 34); ax.set_xlabel("見える距離（マス）"); ax.set_ylabel("0マスのときとくらべて")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("見えるマスの数がふえるほどには、歩数は縮まない")
    save(fig, "a3289_squares_and_steps.png", SRC + "。2人ともでたらめ、会場10×10、式で解いた値")


if __name__ == "__main__":
    main()
