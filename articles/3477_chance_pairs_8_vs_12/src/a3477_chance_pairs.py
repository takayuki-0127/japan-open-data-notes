"""3477 使い回しのない400字の文章1,000本でも、続いて8字が同じになる組は約50万組のうち何組あり、線を12字に上げると何組に減るのか？（似た文章探し）

共通の場（場の種3477）で、使い回しを1組も入れない文章を作り、偶然に続く字が同じになる組を線ごとに数える。
続き方の決まり・文章の本数を替え、続き方の決まりから作り直した5通りとも並べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の文章（乱数の種 3477）"
REMAKES = tuple(347701 + i for i in range(5))
ALL = TEXTS * (TEXTS - 1) // 2                 # 1,000本から2本を選ぶ組の数


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def band(v):
    """平均と幅。数や割合なので、幅の下は0で止める"""
    m, a, b = mean_band(v)
    return [m, max(a, 0.0), b]


def num(x, nd=4):
    """四捨五入して、3桁ごとの区切りを付けた文字（図の中の数字）"""
    s = f"{round_half_up(x, nd):,.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


LINES = (8, 9, 10, 11, 12, 13, 14)
STEEPS = (1.1, 1.2, 1.4, 1.5)


def chance(lines, seed=FIELD_SEED, sets=SETS, habit=None, **kw):
    """使い回しのない場で、線ごとの偶然の組の数（集まり×線）"""
    h = habit or make_habit(seed); o = []
    for r in range(sets):
        m = longest(one_set(r, seed, h, pairs=0, **kw)["texts"], min(lines))[1]; o.append([(m >= x).sum() for x in lines])
    return np.array(o)


def by_line(c, lines):
    return {str(x): band(c[:, i]) for i, x in enumerate(lines)}


def formula(h, lines, **kw):
    """式：同じになる位置の数と、続きの数（その前の字が違う位置だけ。1本の始まりの分は近似）"""
    return {str(x): {"places": expect_places(h, x, **kw), "runs": expect_places(h, x, **kw) * (1 - h["same"])} for x in lines}


def main():
    out = checked(); h = make_habit(); c = chance(LINES, habit=h); e, t = c[:, 0], c[:, 4]
    out["main"] = {"pairs_all": ALL, "chance": by_line(c, LINES), "pct_8": 100 * float(e.mean()) / ALL, "min_max_8": [int(e.min()), int(e.max())], "cut_8_to_12": band(e - t),
                   "one_in_8_to_12": float(e.mean() / t.mean()), "step": [float(c[:, i].mean() / c[:, i + 1].mean()) for i in range(4)],
                   "sets_with_12_pct": 100 * float((t > 0).mean()), "sets_by_count_12": np.bincount(t).tolist(), "same_next_pct": 100 * h["same"], "formula": formula(h, LINES)}
    out["remake"] = []
    for sd in REMAKES:
        g = make_habit(sd); v = chance((8, 12, 14), sd, habit=g); out["remake"].append({"seed": sd, "chance": by_line(v, (8, 12, 14)), "formula": formula(g, (8, 12))})
    out["steep"] = {}
    for s in STEEPS:
        g = make_habit(steep=s); out["steep"][str(s)] = {"same_next_pct": 100 * g["same"], "chance": by_line(chance((8, 12), sets=100, habit=g), (8, 12)), "formula": formula(g, (8, 12))}
    out["steep"]["1.3"] = {"same_next_pct": 100 * h["same"], "chance": {k: out["main"]["chance"][k] for k in ("8", "12")}, "formula": formula(h, (8, 12))}
    out["texts"] = {str(n): {"pairs_all": n * (n - 1) // 2, "chance": by_line(chance((8, 12), sets=100, habit=h, n=n), (8, 12))} for n in (100, 300, 2000)}
    s = chance((5, 6), sets=20, habit=h); out["short_lines"] = {"chance": by_line(s, (5, 6)), "pct_5": 100 * float(s[:, 0].mean()) / ALL}
    dump(out, "a3477_main.json")
    keys = ("1.1", "1.2", "1.3", "1.4", "1.5"); q = out["steep"]
    write(RES / "a3477_steep.csv", [{"steep": k, "same_next_pct": q[k]["same_next_pct"], "chance_8": q[k]["chance"]["8"][0], "chance_12": q[k]["chance"]["12"][0], "runs_formula_8": q[k]["formula"]["8"]["runs"], "runs_formula_12": q[k]["formula"]["12"]["runs"]} for k in keys])
    write(DATA / "a3477_sets.csv", [{"set": i + 1, **{f"line_{x}": int(v) for x, v in zip(LINES, r)}} for i, r in enumerate(c)])

    # 図1：線ごとの偶然の組
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.6)); y = c.mean(0); on = y > 0; x = np.array(LINES)
    ax.plot(x, [m["formula"][str(k)]["runs"] for k in LINES], "--", color=GRAY, lw=2, label="式（同じになる続きの数）"); ax.plot(x[on], y[on], "o-", color=ORANGE, ms=8, lw=1.6, label="数えた偶然の組（200の集まりの平均）")
    for k, v in zip(LINES, y):
        if v > 0: ax.annotate(f"{num(v, 3)}組", (k, v), xytext=(9, 5), textcoords="offset points", fontsize=10)
        else: ax.text(k, .0022, "0", ha="center", fontsize=11, color=ORANGE)
    ax.set_yscale("log"); ax.set_ylim(.0015, 6000); ax.set_xlim(7.6, 14.7); ax.set_yticks((.01, .1, 1, 10, 100, 1000), ["0.01", "0.1", "1", "10", "100", "1,000"]); ax.minorticks_off(); ax.set_xticks(x, [f"{k}字" for k in LINES])
    ax.set(xlabel="線（続いて同じになる字の数）", ylabel="1つの集まりの偶然の組（1目盛りで10倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("線を1字延ばすごとに、偶然の組は約7分の1になる"); save(fig, "a3477_by_line.png", SRC + "。使い回しのない1,000本（499,500組）、続き方は1.3乗")

    # 図2：続き方の置き方
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); x = np.arange(5); r8, r12 = ["〜".join(num(f(r["chance"][k][0] for r in out["remake"]), 2) for f in (min, max)) for k in ("8", "12")]
    for k, mk, nm in (("8", "o", "線8字"), ("12", "s", "線12字")):
        v = [q[s]["chance"][k][0] for s in keys]; ax.plot(x, v, mk + "-", color=ORANGE, ms=8, lw=1.3, ls="-" if k == "8" else ":", label=nm)
        for a, b in zip(x, v): ax.annotate(f"{num(b, 3)}組", (a, b), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9.5)
    ax.set_yscale("log"); ax.set_ylim(.004, 200000); ax.set_yticks((.01, .1, 1, 10, 100, 1000, 10000), ["0.01", "0.1", "1", "10", "100", "1,000", "10,000"]); ax.minorticks_off()
    ax.set_xlim(-.4, 4.4); ax.set_xticks(x, [f"{k}乗" + ("（主な場）" if k == "1.3" else "") + f"\n次も同じ {num(q[k]['same_next_pct'], 2)}%" for k in keys], fontsize=9.5); ax.set(xlabel="続き方の決まりやすさ（右ほど、次に来る字が決まりやすい）", ylabel="1つの集まりの偶然の組（1目盛りで10倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("偶然の組の数は、続き方の置き方で何桁も動く"); save(fig, "a3477_by_habit.png", SRC + f"。使い回しのない1,000本。主な場は200、ほかは100の集まりの平均。\n1.3乗のまま続き方の決まりを作り直した5通りでは、線8字で{r8}組、線12字で{r12}組")

    # 図3：12字以上の組が何組あったか
    fig, ax = plt.subplots(figsize=(7.4, 4.2)); b = m["sets_by_count_12"]; ax.bar(range(len(b)), b, .62, color=ORANGE)
    for i, v in enumerate(b): ax.text(i, v + 1.5, str(v), ha="center", fontsize=11)
    ax.set_xticks(range(len(b)), [f"{i}組" for i in range(len(b))]); ax.set_ylim(0, max(b) * 1.14); ax.set(xlabel="1つの集まりにある、12字以上続く偶然の組", ylabel="集まりの数（全部で200）"); ax.set_title(f"線を12字にしても、{num(m['sets_with_12_pct'], 0)}%の集まりには偶然の組が残る"); save(fig, "a3477_twelve_per_set.png", SRC + "。使い回しのない1,000本、続き方は1.3乗")


if __name__ == "__main__":
    main()
