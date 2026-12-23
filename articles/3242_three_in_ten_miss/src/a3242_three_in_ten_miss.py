"""3242 板を3割の人が見落とすと、16枚の板で縮む歩数は、見落としのないときの何枚分に当たるのか？（案内板の置き場所）

共通の場（場の種3237）の、でたらめな置き方の先頭5,000通りに16枚を置く。見落としの読みは2つ。
・通るたび：板のある角を通るたびに3割が見落とす（板のある角の割合を 0.7×95＋0.3×60 にして解く）
・ずっと：決まった3割の人が、どの板もずっと見落とす（縮む歩数はちょうど0.7倍）
何枚分かは、見落としのない0〜17枚の縮む歩数の間を直線でつないで読む。
"""
import json
import numpy as np
from common import (make_field, make_net, know_with, turn, mean_steps, walk, busy_order, mean_band, q_inv, round_half_up, rounded,
                    field_check, FIELD_EXPECTED, FIELD_SEED, BOARD, KNOW, START, RES, DATA, save, plt, BLUE, ORANGE, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3242。乱数の種 3237）"
NONE = np.empty((1, 0), int)
NET = make_net()
MISS = .3


def st(net, corners, board=BOARD, base=KNOW, wrong=None):
    """入口 (0,0) から目的の所までの歩数の平均［置き方］。式で解く"""
    return mean_steps(net, turn(net, know_with(corners, board, base), wrong))[:, START]


def orders(seed, n):
    """でたらめな置き方の角の順（共通の場と同じ引き方の、先頭の n 通り）"""
    return np.random.default_rng([seed, 0]).random((n, 63)).argsort(1)


def spread(v):
    """置き方ごとの違い：10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


E0 = float(st(NET, NONE)[0])


def seen_rate(q):
    """通るたびに q の割合で見落とすときの、板のある角で道が分かる割合"""
    return (1 - q) * BOARD + q * KNOW


def curve(order, ms):
    """見落としなしで m 枚置いたときに縮む歩数［置き方×枚数の並び］"""
    return np.array([E0 - st(NET, order[:, :m]) for m in ms]).T


def boards_for(cur, target):
    """縮む歩数 cur[m]（m＝0・1・2…）が target になる枚数（間は直線）"""
    return float(np.interp(target, cur, np.arange(len(cur))))


def two_readings(order, m=16, q=MISS, top=17):
    c = curve(order, range(top + 1)).mean(0); each = float((E0 - st(NET, order[:, :m], board=seen_rate(q))).mean())
    return {"no_miss_cut": float(c[m]), "each_time_cut": each, "always_cut": float((1 - q) * c[m]), "each_time_boards": boards_for(c, each),
            "always_boards": boards_for(c, (1 - q) * c[m]), "simple_boards": (1 - q) * m}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    o = orders(FIELD_SEED, 5000); tab = curve(o, range(18)); each = E0 - st(NET, o[:, :16], board=seen_rate(MISS)); c = tab.mean(0)
    g = np.random.default_rng(1); r = np.empty((1000, 2))
    for k in range(1000):
        i = g.integers(0, len(o), len(o)); t = tab[i].mean(0); r[k] = boards_for(t, each[i].mean()), boards_for(t, (1 - MISS) * t[16])
    bd = lambda v, x: [float(v), float(np.quantile(x, .025)), float(np.quantile(x, .975))]
    out["main"] = {"places": len(o), "steps_none": E0, "seen_rate_pct": 100 * seen_rate(MISS), "no_miss_cut": mean_band(tab[:, 16]),
                   "each_time_cut": mean_band(each), "always_cut": mean_band((1 - MISS) * tab[:, 16]),
                   "each_time_boards": bd(boards_for(c, each.mean()), r[:, 0]), "always_boards": bd(boards_for(c, (1 - MISS) * c[16]), r[:, 1]),
                   "boards_diff": bd(boards_for(c, each.mean()) - boards_for(c, (1 - MISS) * c[16]), r[:, 0] - r[:, 1]),
                   "simple_boards": (1 - MISS) * 16, "each_time_left_pct": 100 * float(each.mean() / c[16]),
                   "each_time_left_q10_q50_q90_pct": [100 * v for v in spread(each / tab[:, 16])]}
    out["remake"] = [{"seed": FIELD_SEED * 100 + k, **two_readings(orders(FIELD_SEED * 100 + k, 2000))} for k in range(1, 6)]
    # ---- 置き方・見落としの割合・枚数を変える ----
    top = busy_order(make_field(places=2)["seen"][0]); few = o[:2000]; rows = []
    add = lambda nm, n, d: rows.append({"case": nm, "places": n, **d})
    add("人の多い角から16枚", 1, two_readings(top)); add("人の少ない角から16枚", 1, two_readings(top[:, ::-1]))
    for q in (.1, .2, .5):
        add(f"見落とし{round(10 * q)}割", len(few), two_readings(few, q=q))
    for m, t in ((8, 9), (32, 33)):
        add(f"{m}枚を置く", len(few), two_readings(few, m, top=t))
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    # ---- 見落としなしの16枚と同じだけ縮めるのに要る枚数 ----
    ms = np.arange(14, 28); need = np.array([(E0 - st(NET, few[:, :m], board=seen_rate(MISS))).mean() for m in ms]); goal = curve(few, [16]).mean()
    out["needed_with_miss"] = {"places": len(few), "no_miss_cut_16": float(goal), "each_time_boards": float(np.interp(goal, need, ms)), "simple_boards": 16 / (1 - MISS)}
    # ---- 人を歩かせた値との照らし合わせ：1人ずつ置き方を割り当てる（5,000通り×4人） ----
    # 2万人で比べ、振れを小さくした20万人（2万人ずつ10組）でも比べる
    n = 20000; who = np.arange(n) % len(o); chk = {}; rng = np.random.default_rng([3242, 0]); blind = rng.permutation(n) < MISS * n
    K1 = know_with(o[who, :16], seen_rate(MISS)); K2 = know_with(o[who, :16]); K2[blind] = KNOW
    for nm, K, s, cutv in (("each_time", K1, 1, each.mean()), ("always", K2, 2, (1 - MISS) * c[16])):
        P = turn(NET, K); x = walk(NET, P, n, np.random.default_rng([3242, s]))[0]
        more = np.concatenate([walk(NET, P, n, np.random.default_rng([3242, s, b]))[0] for b in range(1, 11)])
        chk[nm] = {"people": n, "walk_mean": mean_band(x), "people_more": len(more), "walk_mean_more": mean_band(more), "solved_mean": float(E0 - cutv)}
    out["walk_check"] = chk
    wcsv(DATA / "cut_by_boards.csv", [{"boards": m, "random": float(c[m]), "busy_first": float(E0 - st(NET, top[:, :m])[0]),
                                      "least_busy_first": float(E0 - st(NET, top[:, ::-1][:, :m])[0])} for m in range(18)])
    with open(RES / "a3242_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：何枚分かを読む ----
    M = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 5)); x = np.arange(18)
    ax.plot(x, c, "-", color=BLUE, lw=2, label="見落としなし（枚数ごとの縮む歩数）"); ax.plot(16, c[16], "D", color=BLUE, ms=7)
    ax.text(15.8, c[16] + .1, f"見落としなしの16枚 {lab(c[16])}歩", ha="right", fontsize=10)
    for (b, v, mk, nm, dy) in ((M["each_time_boards"][0], M["each_time_cut"][0], "o", "通るたびに3割が見落とす", .02),
                               (M["always_boards"][0], M["always_cut"][0], "^", "決まった3割がずっと見落とす", -.06)):
        ax.plot([0, b, b], [v, v, 0], color=INK, lw=.8, ls=":"); ax.plot(b, v, mk, color=BLUE, ms=10, mec=INK, label=f"{nm}：{lab(b)}枚分")
    ax.plot(11.2, 0, "s", color=LIGHT, mec=INK, ms=10, clip_on=False, zorder=5, label="16×0.7だけで出す見込み：11.2枚")
    ax.set_xlabel("見落としのないときの板の枚数"); ax.set_ylabel("縮む歩数（平均）"); ax.set_xlim(0, 17.5); ax.set_ylim(0, 3.3)
    ax.set_xticks(range(0, 18, 2)); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("16枚を置いて3割が見落とすと、11枚前後の分しか縮まない")
    save(fig, "a3242_read_boards.png", SRC + "。でたらめな置き方5,000通りの平均")

    # ---- 図2：置く角で変わる ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); busy, lo = rows[0], rows[1]
    for i, (nm, e, a, fc, ec) in enumerate((("でたらめな角", M["each_time_boards"][0], M["always_boards"][0], BLUE, BLUE),
                                            ("人の多い角から", busy["each_time_boards"], busy["always_boards"], ORANGE, ORANGE),
                                            ("人の少ない角から", lo["each_time_boards"], lo["always_boards"], "white", ORANGE))):
        for d, v, mk in ((.13, e, "o"), (-.13, a, "^")):
            ax.plot(v, i + d, mk, ms=11, color=fc, mec=ec, mew=1.8, ls=""); ax.text(v + (.13 if mk == "o" else -.13), i + d, lab(v), va="center", ha="left" if mk == "o" else "right", fontsize=10)
    ax.axvline(11.2, color=INK, lw=1, ls=":"); ax.text(11.2, 2.56, "16×0.7＝11.2枚", ha="center", fontsize=9.5)
    h = [plt.Line2D([], [], marker=k, color="white", mec=INK, ms=9, ls="", label=n) for k, n in (("o", "通るたびに3割が見落とす"), ("^", "決まった3割がずっと見落とす"))]
    ax.legend(handles=h, frameon=False, fontsize=9.5, loc="lower right"); ax.set_yticks(range(3)); ax.set_yticklabels(["でたらめな角", "人の多い角から", "人の少ない角から"])
    ax.set_ylim(-.5, 2.5); ax.set_xlim(9.8, 14.5); ax.set_xlabel("見落としのないときの何枚分か（16枚を置く。軸は0から始めていない）")
    ax.set_title("人の少ない角に置くと、どちらの読みでも11.2枚を超える", pad=24)
    save(fig, "a3242_by_corners.png", SRC + "。人の多い角・少ない角は記録1つから選んだ角の値")

    # ---- 図3：見落としの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); q = [0, 10, 20, 30, 50]; z = {r["case"]: r for r in rows}
    e = [16, z["見落とし1割"]["each_time_boards"], z["見落とし2割"]["each_time_boards"], M["each_time_boards"][0], z["見落とし5割"]["each_time_boards"]]
    a = [16, z["見落とし1割"]["always_boards"], z["見落とし2割"]["always_boards"], M["always_boards"][0], z["見落とし5割"]["always_boards"]]
    ax.plot(q, [16 * (1 - v / 100) for v in q], "s", ms=12, color=LIGHT, mec=INK, mew=.8, label="16×（1−見落とす割合）だけで出す見込み")
    ax.plot(q, e, "-o", color=BLUE, label="通るたびに見落とす"); ax.plot(q, a, "--^", color=BLUE, label="決まった人がずっと見落とす")
    ax.set_xticks(q); ax.set_xlabel("見落とす割合（%）"); ax.set_ylabel("見落としのないときの何枚分か"); ax.set_ylim(0, 17.5); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("見落とす割合を変えても、見込みは2つの読みの間に入る")
    save(fig, "a3242_by_miss.png", SRC + "。3割は5,000通り、ほかは2,000通りの平均")


if __name__ == "__main__":
    main()
