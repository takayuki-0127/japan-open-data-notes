"""2838 かっこを使えず掛け算と割り算を先にする決まりだけにすると、10を作れる組は何組減るのか？

全部数え上げ。場の乱数・場面の種は使わない（場の確かめだけが場の種2829を使う）。
数の並べ方は自由、掛け算と割り算を先に、同じ強さは左から計算する。
"""
import csv
import json
import re
import time
from fractions import Fraction
from common import (groups, makes, values, values_no_paren, answers, text, field_check, FIELD_EXPECTED, round_half_up,
                    permutations, product, np, plt, RES, DATA, save, BLUE, ORANGE, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2838）。1〜9から重複ありで選んだ4つの数の495組、数の並べ方は自由"
CHECK_T = (6, 10, 12, 20, 24)


def fmt(x, nd=2):
    """四捨五入（round half up）した文字"""
    return f"{round_half_up(x, nd):.{nd}f}"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = field_check()
    assert got == FIELD_EXPECTED, got
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def by_text(g):
    """別の作り：かっこのない式を文字にして、1つずつ分数で計算した値の集まり"""
    s = set()
    for p in set(permutations(g)):
        for o in product("+-*/", repeat=3):
            e = f"F({p[0]})" + "".join(f"{op}F({n})" for op, n in zip(o, p[1:]))
            v = eval(e, {"F": Fraction}); s.add((v.numerator, v.denominator))     # 1〜9 なので0で割ることはない
    return s


def value_of(s):
    """読める式の文字を分数で計算する"""
    e = "".join(f"F({c})" if c.isdigit() else {"×": "*", "÷": "/", "＋": "+", "−": "-"}.get(c, c) for c in s)
    return eval(e, {"F": Fraction})


def no_leading_minus(s):
    """−4−7×(4−6) のように引く印で始まる文字を、7×(6−4)−4 の形に書き直す（まとめる数え方では同じ式）"""
    return re.sub(r"^−(\d)−(\d)×\((\d)−(\d)\)$", r"\2×(\4−\3)−\1", s)


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    G = groups(); S = {g: values(g) for g in G}; NP = {g: values_no_paren(g) for g in G}
    good = [g for g in G if (10, 1) in S[g]]
    lost = [g for g in good if (10, 1) not in NP[g]]
    nodiv = {g for g in good if not makes(g, ops="+-*")}
    L = set(lost); D = {g for g in good if len(set(g)) == 4}
    n, k = len(good), len(lost)
    out["main"] = {"groups": len(G), "with_brackets": n, "without_brackets": n - k, "lost": k, "lost_pct_of_447": k / n * 100,
                   "with_pct_of_495": n / len(G) * 100, "without_pct_of_495": (n - k) / len(G) * 100, "points_down": k / len(G) * 100,
                   "lost_distinct": len(L & D), "good_distinct": len(D), "lost_distinct_pct": len(L & D) / len(D) * 100,
                   "lost_repeated": len(L - D), "good_repeated": n - len(D), "lost_repeated_pct": len(L - D) / (n - len(D)) * 100}
    out["with_no_division"] = {"lost_no_division": len(nodiv), "both": len(L & nodiv), "only_brackets": len(L - nodiv),
                               "only_division": len(nodiv - L), "either": len(L | nodiv)}
    tg = []
    for t in range(1, 31):
        a = sum((t, 1) in S[g] for g in G); b = sum((t, 1) in NP[g] for g in G)
        tg.append({"target": t, "with_brackets": a, "without_brackets": b, "lost": a - b, "lost_pct": (a - b) / a * 100,
                   "with_pct_of_495": a / len(G) * 100, "without_pct_of_495": b / len(G) * 100})
    pick = lambda key, f: f(tg, key=lambda x: x[key])
    out["targets"] = {"check": [x for x in tg if x["target"] in CHECK_T], "fewest_lost": pick("lost", min), "most_lost": pick("lost", max),
                      "lowest_lost_pct": pick("lost_pct", min), "highest_lost_pct": pick("lost_pct", max)}
    out["values_per_group"] = {"with_mean": float(np.mean([len(S[g]) for g in G])), "without_mean": float(np.mean([len(NP[g]) for g in G]))}
    ex = G[::10]
    out["checks"] = {"no_bracket_values_all_inside": all(NP[g] <= S[g] for g in G), "text_check_groups": len(ex),
                     "text_check_equal": all(by_text(g) == NP[g] for g in ex)}
    rows = []
    for g in lost:
        A = [no_leading_minus(text(f)) for f in answers(g)]
        assert all(value_of(s) == 10 and sorted(int(c) for c in s if c.isdigit()) == list(g) and "(" in s and s[0] != "−" for s in A)
        rows.append({"a": g[0], "b": g[1], "c": g[2], "d": g[3], "answers_with_brackets": len(A), "example": min(A, key=lambda s: (len(s), s)),
                     "needs_division": int(g in nodiv)})
    out["checks"]["lost_answers_all_have_brackets_and_equal_10"] = True
    na = np.array([x["answers_with_brackets"] for x in rows]); ag = np.array([len(answers(g)) for g in good if g not in L])
    out["answers"] = {"lost_groups_mean": float(na.mean()), "lost_groups_single": int((na == 1).sum()), "lost_groups_max": int(na.max()),
                      "kept_groups_mean": float(ag.mean()), "kept_groups_single": int((ag == 1).sum())}
    out["first_lost"] = rows[:8]
    dump(out, "a2838_main.json"); wcsv(RES / "by_target.csv", tg); wcsv(DATA / "lost_groups.csv", rows)

    # 図1：外す決まりごとの減り
    fig, ax = plt.subplots(figsize=(8.8, 3.4)); w = out["with_no_division"]
    for y, lv, col in ((1, k, BLUE), (0, len(nodiv), GREEN)):
        ax.barh(y, n - lv, color=col, height=.5); ax.barh(y, lv, left=n - lv, color=LIGHT, height=.5)
        ax.text((n - lv) / 2, y, f"作れる {n - lv}組", ha="center", va="center", color="white"); ax.text(n - lv / 2, y, f"減る {lv}組", ha="center", va="center")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["かっこを使えない", "割り算を使えない"]); ax.set_xlim(0, n * 1.01)
    ax.set_xlabel(f"10を作れる{n}組の内訳（組）"); ax.set_title(f"かっこを使えないと{k}組減る（両方の決まりで減るのは{w['both']}組）")
    save(fig, "a2838_lost_groups.png", SRC, y=-.06)

    # 図2：目標1〜30 の減る組
    fig, ax = plt.subplots(figsize=(9.2, 4.4)); ts = [x["target"] for x in tg]; v = [x["lost"] for x in tg]
    ax.bar(ts, v, color=[ORANGE if t == 10 else BLUE for t in ts], width=.72)
    for t, vv in zip(ts, v):
        ax.text(t, vv + 3, str(vv), ha="center", fontsize=8)
    ax.set_xticks(ts); ax.tick_params(axis="x", labelsize=8.5); ax.set_ylim(0, max(v) * 1.12); ax.set_xlabel("目標の数（オレンジは10）"); ax.set_ylabel("減る組の数")
    ax.set_title("かっこを使えないと減る組の数は、目標で大きく違う")
    save(fig, "a2838_lost_by_target.png", SRC)

    # 図3：作れる割合の前後
    fig, ax = plt.subplots(figsize=(9.2, 4.6)); y1 = [x["with_pct_of_495"] for x in tg]; y2 = [x["without_pct_of_495"] for x in tg]
    ax.vlines(ts, y2, y1, color=LIGHT, lw=3, zorder=1)
    ax.plot(ts, y1, "o", color=BLUE, label="かっこを使える"); ax.plot(ts, y2, "o", color=ORANGE, label="かっこを使えない")
    ax.set_xticks(ts); ax.tick_params(axis="x", labelsize=8.5); ax.set_ylim(0, 105); ax.set_xlabel("目標の数"); ax.set_ylabel("495組のうち作れる割合（%）")
    ax.legend(frameon=False, loc="lower left"); ax.set_title("目標ごとの作れる割合")
    save(fig, "a2838_rate_by_target.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
