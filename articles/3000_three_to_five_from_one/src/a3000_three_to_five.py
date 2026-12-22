"""3000 残った8本のうち同じ1本から写したものが3本・4本・5本と増えると、多数決で戻した文の間違いは何語から何語に増えるのか？（写しの系統）

共通の場（場の種2997、1,000回）。親の写し（20本からでたらめに選んだ1本。残らない）から直に写した写しを新しく j 本足し、残りの 8−j 本は場の写しから採る。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3000
SRC = "出典：作成者が置いた架空の場（記事3000、乱数の種 2997・3000）"
REMAKE = (299701, 299702, 299703, 299704)  # 場を作り直す確かめの種


def m3(v):
    """1回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回ごとの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列（10%点・90%点）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """平均と、図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def dump(res, name):
    json.dump(res, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


INKBAR = {"ecolor": INK, "elinewidth": 1, "capsize": 3}


def same_from_one(seed=FIELD_SEED, jmax=8, star=False, **kw):
    """20本からでたらめに選んだ1本（親の写し。残らない）から、直に写した写しを jmax 本、新しく足す。
    ほかの写しは、親の写しと、場の中で親から直に写した写しを除いて、残る順に採る。star＝場の20本とも、もとの文から直に写した置き方"""
    F = make_field(seed, first=COPIES, **kw) if star else make_field(seed, **kw); g = np.random.default_rng([NO, 4, seed]); R = len(F["par"]); r = np.arange(R)
    x = g.integers(0, COPIES, R); Y = np.zeros((R, jmax, WORDS), dtype=np.int8); T = F["text"][r, x]; p = kw.get("p", P_ERR)
    for j in range(jmax):
        u = g.random((R, WORDS)); s = g.integers(1, ALT + 1, (R, WORDS), dtype=np.int8); Y[:, j] = np.where(u < p, (T + s) % (ALT + 1), T)
    ban = (F["par"] == x[:, None]); ban[r, x] = True; o = (F["order"].argsort(1) + 100 * ban).argsort(1)
    return F, T, Y, np.take_along_axis(F["text"], o[:, :KEEP, None], 1), (~ban).sum(1)


def eight(Y, O, j):
    """親から直に写した j 本と、ほかの 8−j 本"""
    return np.concatenate([Y[:, :j], O[:, :KEEP - j]], 1)


def tie_rules(X, tie):
    """同数の票の決め方ごとの間違い（1回ごと）"""
    c = np.stack([(X == k).sum(1) for k in range(ALT + 1)], 2); top = c == c.max(2, keepdims=True); many = top.sum(2) > 1; zero = top[:, :, 0]
    return {"random": wrong(vote(X, tie)), "original_if_tied": (~zero).sum(1), "wrong_if_tied": (~zero | many).sum(1), "left_open_decided_wrong": (~zero & ~many).sum(1),
            "tied_words": many.sum(1), "tied_with_original": (many & zero).sum(1), "tied_original_vs_one": (many & zero & (top.sum(2) == 2)).sum(1)}


SETTINGS = [("ほかの写しは全部もとの文から直に写した", {"star": True}), ("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("直に写した写し2本", {"first": 2}), ("直に写した写し5本", {"first": 5}), ("直前の3本からだけ写す", {"recent": 3})]


def three(name, seed=FIELD_SEED, **kw):
    """3・4・5本の値"""
    F, T, Y, O, n = same_from_one(seed, **kw); assert n.min() >= KEEP
    v = {j: wrong(vote(eight(Y, O, j), F["tie"])) for j in (3, 4, 5)}
    return {"setting": name, "three": m3(v[3]), "four": m3(v[4]), "five": m3(v[5]), "five_minus_three": m3(v[5] - v[3]), "five_over_three": b3(lambda a, b: a / b, v[5], v[3]), "parent": m3(wrong(T))}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F, T, Y, O, n = same_from_one(); par = wrong(T); v = {}; rows = []; rules = []
    for j in range(9):
        X = eight(Y, O, j); v[j] = wrong(vote(X, F["tie"])); rows.append({"from_same_one": j, "vote": m3(v[j]), "swing": swing(v[j]), "same_text_as_parent_words": m3((vote(X, F["tie"]) != T).sum(1))})
        q = tie_rules(X, F["tie"]); rules.append({"from_same_one": j, **{k: m3(z) for k, z in q.items()}})
    res["main"] = {"three": m3(v[3]), "four": m3(v[4]), "five": m3(v[5]), "three_to_four": m3(v[4] - v[3]), "four_to_five": m3(v[5] - v[4]), "five_minus_three": m3(v[5] - v[3]), "five_over_three": b3(lambda a, b: a / b, v[5], v[3]),
                   "zero_to_two": m3(v[2] - v[0]), "zero_to_one": m3(v[1] - v[0]), "two_to_three": m3(v[3] - v[2]), "five_to_eight": m3(v[8] - v[5]), "parent": m3(par), "other_copies_available_min": int(n.min()),
                   "five_not_more_than_three_pct": m3(100. * (v[5] <= v[3]))}
    res["by_count"] = rows; res["tie_rules"] = rules
    write_csv(DATA / "runs_three_four_five.csv", [{"run": i + 1, "three": int(v[3][i]), "four": int(v[4][i]), "five": int(v[5][i]), "parent": int(par[i])} for i in range(RUNS)])
    del F, T, Y, O, X
    rob = [{"setting": "主な場", **{k: res["main"][k] for k in ("three", "four", "five", "five_minus_three", "five_over_three", "parent")}}] + [three(nm, **kw) for nm, kw in SETTINGS]
    res["robust"] = rob; res["remake"] = [{"seed": s, **three("作り直し", s)} for s in REMAKE]
    dump(res, "a3000_main.json"); write_csv(RES / "by_count.csv", rows); write_csv(RES / "tie_rules.csv", rules); write_csv(RES / "robust.csv", rob)

    # 図1：同じ1本から写した本数と間違い
    x = np.arange(9); y, e = err(rows, "vote"); fig, ax = plt.subplots(figsize=(8.8, 4.8)); p = res["main"]["parent"][0]
    ax.plot([-.3, 8.3], [p, p], color=INK, lw=4.6, solid_capstyle="butt"); ax.plot([-.3, 8.3], [p, p], color=LIGHT, lw=3.2, solid_capstyle="butt", label=f"親の写し（写しのもとになった1本）の間違い {t(p)}語")
    ax.errorbar(x, y, yerr=e, color=BLUE, marker="o", ecolor=INK, elinewidth=1, capsize=3, label="8本の多数決で戻した文")
    for a, b in zip(x, y): ax.annotate(t(b, 1), (a, b), xytext=(0, -20) if a >= 5 else (-16, 8) if a in (3, 4) else (0, 11), textcoords="offset points", ha="center", fontsize=10, color=BLUE)
    ax.set_xticks(x); ax.set_ylim(0, 34); ax.set_xlabel("8本のうち、同じ1本から直に写した写しの本数"); ax.set_ylabel("もとの文と違う語（語）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("増えるのはおもに3本から5本の間で、5本で親の写しと並ぶ")
    save(fig, "a3000_by_count.png", SRC + "。細い縦線は1,000回の平均の幅")

    # 図2：同数の票の決め方
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); Q = rules[2:7]; x = np.arange(len(Q))
    for key, dx, st, lab in (("original_if_tied", -.27, {"color": "white", "edgecolor": BLUE, "hatch": ".."}, "同数の語を、全部もとの語に決められたとき"), ("random", 0, {"color": BLUE}, "同じ割合で1つを選ぶ（主な決め方）"), ("wrong_if_tied", .27, {"color": "white", "edgecolor": BLUE, "hatch": "//"}, "同数の語を、全部外したとき")):
        y, e = err(Q, key); ax.bar(x + dx, y, .26, yerr=e, error_kw=INKBAR, label=lab, **st)
        for a, b, c in zip(x + dx, y, e[1]): ax.text(a, b + c + .5, t(b, 1), ha="center", fontsize=9)
    ax.set_xticks(x, [f"{r['from_same_one']}本" for r in Q]); ax.set_ylim(0, 41); ax.set_xlabel("8本のうち、同じ1本から直に写した写しの本数"); ax.set_ylabel("もとの文と違う語（語）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("4本のときの値は、同数の票の決め方で大きく動く")
    save(fig, "a3000_tie_rules.png", SRC + "。棒の先の細い線は1,000回の平均の幅")

    # 図3：置き方を変える
    pick = [r for r in rob if not r["setting"].startswith("間違い")]; nm = ["主な場\n（直に写した写し3本）", "ほかの写しは全部\nもとの文から直に写した", "直に写した写し2本", "直に写した写し5本", "直前の3本からだけ写す"]; fig, ax = plt.subplots(figsize=(8.8, 4.8)); k = np.arange(len(pick))[::-1]
    for i, r in zip(k, pick): ax.plot([r["three"][0], r["five"][0]], [i, i], color=BLUE, lw=1.4, zorder=1)
    for key, mk, fc, lab in (("three", "o", "white", "3本"), ("four", "D", LIGHT, "4本"), ("five", "o", BLUE, "5本")):
        z = [r[key][0] for r in pick]; ax.scatter(z, k, marker=mk, s=62, facecolor="white" if key != "five" else BLUE, edgecolor=BLUE, linewidth=1.6, zorder=3, label=f"同じ1本から{lab}")
        for a, b in zip(z, k): ax.text(a, b + .2, t(a, 1), ha="center", fontsize=9.5, color=BLUE)
    ax.scatter([r["parent"][0] for r in pick], k - .24, marker="^", s=55, facecolor=LIGHT, edgecolor=INK, linewidth=.9, zorder=3, label="親の写し")
    ax.set_yticks(k, nm); ax.set_ylim(-.6, 5.1); ax.set_xlim(-2, 54); ax.set_xlabel("もとの文と違う語（語）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=4); ax.set_title("置き方を変えても、3本から5本へ増える向きは同じ")
    save(fig, "a3000_settings.png", SRC)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
