"""3389 撮り終えた1場面を最後に撮り直すと、その場面に出る人の待つ回は、合計で平均何回増えるのか？（撮影の順番）

共通の場（場の種3381）の3つの順（入れかえで決めた順・話の順・でたらめな順）で20場面を撮り終えたあと、1場面をもう1回撮る。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の出番の表（乱数の種 3381）"
REMAKES = (338101, 338102, 338103, 338104, 338105)


def g(*s): return np.random.default_rng(list(s))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def band(v): return list(mean_band(v))


def span(v): return [float(min(v)), float(max(v))]


def t(v, nd=4): return f"{round_half_up(v, nd):.{nd}f}".rstrip("0").rstrip(".")


def whisk(ax, x, b): ax.vlines(x, b[1], b[2], color=INK, lw=1.3, zorder=5)


WHISK = Line2D([], [], color=INK, lw=1.3, label="95%の幅")


def redo(M, P, at=SCENES):
    """撮る順 i 番目の場面を、at 番目のあとにもう1回撮ったときの、待つ回の増え［撮る順×表］"""
    X = take(M, P); b = total_wait(X); return np.stack([total_wait(np.concatenate([X[:at], X[i:i + 1], X[at:]])) - b for i in range(at)])


def redo_next(M, P):
    """撮ったすぐ次に、同じ場面をもう1回撮ったときの、待つ回の増え［撮る順×表］"""
    X = take(M, P); b = total_wait(X); return np.stack([total_wait(np.concatenate([X[:i + 1], X[i:]])) - b for i in range(SCENES)])


def story(M): return np.tile(np.arange(SCENES)[:, None], (1, M.shape[1]))


def after_last(k):
    """式：でたらめな順で、出番 k 回の人の最後の出番から後ろにある場面の数の平均＝（20＋1）÷（k＋1）−1"""
    return np.where(k > 0, (SCENES + 1) / (k + 1) - 1, 0)


def by_formula(M, people=PEOPLE):
    """式：でたらめな順で、1場面を最後に撮り直したときの増え（20場面の平均）［表］"""
    k = counts(M, people); return (k * after_last(k)).sum(0) / SCENES


def main():
    out = checked(); M = make_field(); P, w = base_orders(M); k = counts(M); X = take(M, P); n = np.bitwise_count(X).astype(int); c = np.arange(SCENES)[:, None]
    S = story(M); Z = random_orders(SCENES, TABLES, g(3389, 0)); f = by_formula(M); f0 = random_wait(k).sum(0)
    e, s, z = redo(M, P), redo(M, S), redo(M, Z); E = e.mean(0)
    out["main"] = {"swap": band(E), "story": band(s.mean(0)), "random_formula": band(f), "random_counted": band(z.mean(0)), "swap_minus_random": band(E - f), "swap_over_random": list(ratio_band(E, f)),
                   "swap_over_story": list(ratio_band(E, s.mean(0))), "per_person": list(ratio_band(e.sum(0), n.sum(0))), "tables_swap_more_than_random_pct": float(100 * (E > f).mean()), "tables_swap_more_than_story_pct": float(100 * (E > s.mean(0)).mean()),
                   "scenes_no_increase_pct": float(100 * (e == 0).mean()), "scenes_20_or_more_pct": float(100 * (e >= 20).mean())}
    out["with_original"] = {nm: {"original": float(a.mean()), "increase": float(b.mean()), "sum": band(a + b)} for nm, a, b in (("swap", w, E), ("story", total_wait(M), s.mean(0)), ("random_formula", f0, f))}
    last = lambda Y: np.stack([SCENES - 1 - np.where((Y >> p) & 1, c, -1).max(0) for p in range(PEOPLE)])
    has = k > 0; per = lambda L: band((L * has).sum(0) / has.sum(0))          # 出番のある人だけで平均する
    out["scenes_after_last_turn"] = {"swap": per(last(X)), "story": per(last(M)), "random_formula": per(after_last(k)), "people_without_turns": int((~has).sum())}
    out["by_position"] = [{"position": i + 1, "increase": band(e[i]), "people_in_scene": float(n[i].mean())} for i in range(SCENES)]
    out["by_people_in_scene"] = [{"people": q, "scenes": int((n == q).sum()), "increase": float(e[n == q].mean())} for q in range(1, 7)]
    rows = [{"after": at, **{nm: float(redo(M, Q, at).mean()) for nm, Q in (("swap", P), ("story", S), ("random_counted", Z))}} for at in range(1, SCENES + 1)]
    out["after_10_15_swap"] = {str(at): band(redo(M, P, at).mean(0)) for at in (5, 10, 15)}
    out["after_swap_minus_random"] = {str(at): band(redo(M, P, at).mean(0) - redo(M, Z, at).mean(0)) for at in range(1, SCENES + 1)}
    out["right_after"] = {"swap": band(redo_next(M, P).mean(0)), "story": band(redo_next(M, S).mean(0)), "random_formula": band(f0 / SCENES)}
    r = redo(M, P[::-1]).mean(0); out["reversed"] = {"increase": band(r), "better_side": band(np.minimum(E, r))}
    out["settings"] = []
    for nm, kw in (("引きつぎ0", dict(carry=0)), ("引きつぎ60%", dict(carry=.6)), ("出番の割合20%", dict(rate=.2)), ("出番の割合50%", dict(rate=.5)), ("出番の割合70%", dict(rate=.7)), ("4人", dict(people=4)), ("12人", dict(people=12))):
        Y = make_field(FIELD_SEED, 500, **kw); O, _ = swap_search(Y, g(3381, 9), starts=10); a, b = redo(Y, O).mean(0), by_formula(Y, kw.get("people", PEOPLE))
        out["settings"].append({"setting": nm, "swap": band(a), "random_formula": band(b), "story": band(redo(Y, story(Y)).mean(0)), "swap_over_random": list(ratio_band(a, b))})
    re = []
    for sd in REMAKES:
        Y = make_field(sd); O, _ = base_orders(Y, sd); a, b, h = redo(Y, O).mean(), by_formula(Y).mean(), redo(Y, story(Y)).mean(); re.append({"seed": sd, "swap": float(a), "random_formula": float(b), "story": float(h), "swap_over_random": float(a / b)})
    out["remake"] = {"rows": re, "range": {q: span([x[q] for x in re]) for q in ("swap", "random_formula", "story", "swap_over_random")}}
    dump(out, "a3389_main.json")
    write(RES / "settings.csv", [{"setting": x["setting"], "swap": x["swap"][0], "random_formula": x["random_formula"][0], "story": x["story"][0], "times": x["swap_over_random"][0]} for x in out["settings"]])
    write(DATA / "increase_by_position.csv", [{"position": i + 1, "swap": float(e[i].mean()), "story": float(s[i].mean()), "random_counted": float(z[i].mean())} for i in range(SCENES)])
    write(DATA / "increase_by_time.csv", rows)
    write(DATA / "increase_per_table.csv", [{"table": i + 1, "wait_swap": int(w[i]), "increase_swap": float(E[i]), "increase_story": float(s[:, i].mean()), "increase_random_formula": float(f[i])} for i in range(TABLES)])

    # 図1：1つ目の表で、8番目の場面を最後に撮り直す
    q = 7; x = X[:, 0]; y = np.append(x, x[q]); W0 = np.append(waiting(x[:, None])[:, 0], 0); W1 = waiting(y[:, None])[:, 0]
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    for p in range(PEOPLE):
        for i in range(SCENES + 1):
            on, a, b = (int(v[i]) >> p & 1 for v in (y, W0, W1)); xx = i + (.35 if i == SCENES else 0)
            ax.add_patch(plt.Rectangle((xx + .54, p - .42), .92, .84, facecolor=INK if on else LIGHT if a else "white", edgecolor=BLUE if b and not a else "#d9d8d2", hatch="////" if b and not a else None, lw=.6))
    ax.set_xlim(.4, 22); ax.set_ylim(7.6, -.6); ax.set_yticks(range(PEOPLE)); ax.set_yticklabels(list("ABCDEFGH")); ax.set_xticks([1 + i for i in range(SCENES)] + [21.35]); ax.set_xticklabels([str(i + 1) for i in range(SCENES)] + ["撮り直し"], fontsize=9)
    ax.set_xlabel("撮る順（1つ目の表を、入れかえで決めた順に並べたもの）"); ax.set_ylabel("出る人"); add = int(np.bitwise_count(W1).sum() - np.bitwise_count(W0).sum())
    ax.set_title(f"8番目の場面を最後に撮り直すと、この表では待つ回が{add}回増える")
    ax.legend(handles=[Patch(facecolor=INK, label="出番"), Patch(facecolor=LIGHT, label="もとの待つ回"), Patch(facecolor="white", edgecolor=BLUE, hatch="////", label="撮り直しで増えた待つ回")], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.17), fontsize=9.5)
    save(fig, "a3389_one_table.png", SRC, y=-.08)

    # 図2：3つの順
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5)); m = out["main"]; ax = axes[0]; bars = (("でたらめな順\n（式）", "random_formula", ORANGE), ("話の順", "story", GREEN), ("入れかえで\n決めた順", "swap", BLUE))
    for i, (nm, key, col) in enumerate(bars):
        ax.bar(i, m[key][0], color=col, width=.6); whisk(ax, i, m[key]); ax.text(i, m[key][2] + .25, t(m[key][0]), ha="center")
        a = out["with_original"][key]; axes[1].bar(i, a["original"], color=col, width=.6); axes[1].bar(i, a["increase"], bottom=a["original"], facecolor="white", edgecolor=col, hatch="////", width=.6); axes[1].text(i, a["sum"][0] + 1.5, t(a["sum"][0]), ha="center")
    for ax in axes: ax.set_xticks(range(3)); ax.set_xticklabels([b[0] for b in bars])
    axes[0].set_ylim(0, 14.5); axes[0].set_ylabel("待つ回の増え（8人の合計、回）"); axes[0].set_title("最後に撮り直したときの増え"); axes[0].legend(handles=[WHISK], frameon=False, loc="upper left")
    axes[1].set_ylim(0, 100); axes[1].set_ylabel("待つ回の合計（回）"); axes[1].set_title("もとの待つ回に増えを足した合計"); axes[1].legend(handles=[Patch(facecolor=GRAY, label="もとの待つ回（塗り）"), Patch(facecolor="white", edgecolor=GRAY, hatch="////", label="撮り直しで増えた分（斜線）")], frameon=False, loc="upper right", fontsize=9.5)
    fig.tight_layout(); save(fig, "a3389_three_orders.png", SRC)

    # 図3：何番目の場面か・いつ撮り直すか
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5)); ax = axes[0]
    for i in range(SCENES): ax.bar(i + 1, e[i].mean(), color=BLUE, width=.75); whisk(ax, i + 1, mean_band(e[i]))
    ax.set_xticks((1, 5, 8, 10, 15, 20)); ax.set_xlabel("撮り直すのは何番目に撮った場面か"); ax.set_ylabel("待つ回の増え（回）"); ax.set_ylim(0, 25); ax.set_title("入れかえで決めた順：最後に撮り直す"); ax.legend(handles=[WHISK], frameon=False)
    ax = axes[1]
    for key, nm, col, st in (("swap", "入れかえで決めた順", BLUE, "-o"), ("story", "話の順", GREEN, "--s"), ("random_counted", "でたらめな順（数えた値）", ORANGE, ":^")): ax.plot(range(1, 21), [r[key] for r in rows], st, color=col, ms=5, label=nm)
    ax.set_xticks((1, 5, 10, 15, 20)); ax.set_ylim(0, 13.5); ax.set_xlabel("何番目のあとに撮り直しを入れるか"); ax.set_ylabel("待つ回の増え（撮り終えた場面の平均、回）"); ax.set_title("早く入れると、大小が逆になる"); ax.legend(frameon=False, fontsize=9.5)
    fig.tight_layout(); save(fig, "a3389_which_and_when.png", SRC)


if __name__ == "__main__":
    main()
