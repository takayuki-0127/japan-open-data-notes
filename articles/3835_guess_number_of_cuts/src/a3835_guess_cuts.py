"""3835 番号順の山を1〜7回のどれかだけ差しこみ切りした並びを見て、何回切ったかを当てると、何%ずつ当たるか（札の切り混ぜ）

番号を順にたどり、上へ戻るたびに1つ増える「上がり列」の本数を数え、その本数がいちばん出やすい回数を答える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (rising_runs, runs_table, new_decks, rng_of, mean_band, share_band, riffle, cut_many, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, RUNS, CARDS, RES, DATA, save, BLUE, PURPLE, GRAY, INK, LIGHT)

NO = 3835
SRC = f"出典：作成者が置いた架空の絵札48枚（記事{NO}）。"
RULES = {"1枚ずつ落とす（主な場）": {}, "平均2枚ずつかたまる": {"clump": 2}, "4対6に分ける": {"half": .4}, "半分は交互に落とす": {"neat": .5}}


def band(b, nd=4):
    """(値, 幅の下, 幅の上) を四捨五入"""
    return [round_half_up(v, nd) for v in b]


def dump(out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        w.writerows(list(r.values()) for r in rows)


def answers(table, weight=None):
    """本数ごとに答える回数（表の行の番号）。weight：回数ごとの出やすさ"""
    return (table if weight is None else table * np.asarray(weight)[:, None]).argmax(0)


def exact(table, weight=None):
    """回数ごとに当たる割合（%）"""
    g = answers(table, weight)
    return [100 * float(table[k][g == k].sum()) for k in range(len(table))]


def counted(seed, part, guess, most=7, **kw):
    """切るたびに本数を数え、答えた回数を並べる［回数×山］"""
    g = rng_of(seed, part); d = new_decks(); out = []
    for _ in range(most):
        d = riffle(d, g, **kw); out.append(guess[rising_runs(d) - 1] + 1)
    return np.array(out)


def by_hand(cuts, runs):
    """別の作り：1枚ずつ落とし、番号を順に探して本数を数える"""
    g = rng_of(NO, 900 + cuts); out = []
    for _ in range(runs):
        d = list(range(48))
        for _ in range(cuts):
            c = g.binomial(48, .5); a, b = d[:c], d[c:]; o = []
            while a or b:
                s = a if g.random() * (len(a) + len(b)) < len(a) else b; o.append(s.pop(0))
            d = o
        place = {x: i for i, x in enumerate(d)}; out.append(1 + sum(place[i + 1] < place[i] for i in range(47)))
    return np.array(out)


def main():
    t12 = runs_table(12); t = t12[:7]; g = answers(t); e = exact(t); r48 = np.arange(1, CARDS + 1)
    out = {"formula_hit_pct": [{"cuts": k + 1, "hit_pct": round_half_up(v, 4), "miss_pct": float(f"{100 * float(t[k][g != k].sum()):.4g}")} for k, v in enumerate(e)], "formula_mean_of_7": round_half_up(np.mean(e), 4), "blind_guess_pct": round_half_up(100 / 7, 4)}
    q = counted(NO, 0, g)
    out["counted_hit_pct"] = [{"cuts": k + 1, "hit_pct": band(share_band(q[k] == k + 1))} for k in range(7)]
    re = np.array([[100 * (counted(NO * 100 + j, 0, g)[k] == k + 1).mean() for k in range(7)] for j in range(1, 6)])
    out["remake"] = [{"cuts": k + 1, "low": round_half_up(re[:, k].min(), 4), "high": round_half_up(re[:, k].max(), 4)} for k in range(7)]
    lines = [{"cuts": k + 1, "runs_from": int(r48[g == k].min()), "runs_to": int(r48[g == k].max()), "mean_runs": round_half_up(float(t[k] @ r48), 4)} for k in range(7)]
    out["lines"] = lines; out["mean_runs_random"] = (CARDS + 1) / 2
    miss = [{"cuts": k + 1, **{f"answer_{j + 1}": round_half_up(100 * float(t[k][g == j].sum()), 4) for j in range(7)}} for k in range(7)]
    span = []
    for m in range(5, 13):
        x = exact(t12[:m]); span.append({"candidates": f"1〜{m}回", **{f"cut_{k + 1}": round_half_up(x[k], 4) if k < m else "" for k in range(12)}, "mean": round_half_up(np.mean(x), 4)})
    for lo, hi in ((3, 7), (5, 7), (5, 10)):
        x = exact(t12[lo - 1:hi]); span.append({"candidates": f"{lo}〜{hi}回", **{f"cut_{k + 1}": round_half_up(x[k - lo + 1], 4) if lo <= k + 1 <= hi else "" for k in range(12)}, "mean": round_half_up(np.mean(x), 4)})
    share = []
    for n, w in (("どれも同じ数（主な場）", [1] * 7), ("3〜5回が2倍", [1, 1, 2, 2, 2, 1, 1]), ("3〜5回が4倍", [1, 1, 4, 4, 4, 1, 1]), ("7回が2倍", [1] * 6 + [2]), ("7回が半分", [2] * 6 + [1]), ("回数が多いほど少ない（7・6・5・4・3・2・1）", list(range(7, 0, -1))), ("回数が多いほど多い（1・2・3・4・5・6・7）", list(range(1, 8)))):
        for know in (True, False):
            x = exact(t, w) if know else e; share.append({"deck_shares": n, "guesser_knows": int(know), **{f"cut_{k + 1}": round_half_up(x[k], 4) for k in range(7)}, "all_decks": round_half_up(float(np.dot(x, w)) / sum(w), 4)})
    rules = []
    for n, kw in RULES.items():
        a = q if not kw else counted(NO, 0, g, **kw); rules.append({"rule": n, **{f"cut_{k + 1}": round_half_up(100 * float((a[k] == k + 1).mean()), 4) for k in range(7)}, **{f"read_as_{k + 1}": round_half_up(a[k].mean(), 4) for k in range(7)}})
    h = by_hand(5, 3000)
    out["other_way_5cuts_3000"] = {"mean_runs": band(mean_band(h)), "hit_pct": band(share_band(g[h - 1] + 1 == 5))}
    out |= {"answered_as_pct": miss, "candidate_ranges": span, "deck_shares": share, "rules": rules}
    dump(out)
    wcsv(RES / "candidate_ranges.csv", span); wcsv(RES / "answered_as.csv", miss); wcsv(RES / "deck_shares.csv", share); wcsv(RES / "rules.csv", rules)
    wcsv(DATA / "runs_share.csv", [{"runs": r, **{f"cut_{k + 1}_pct": round(100 * float(t12[k][r - 1]), 8) for k in range(10)}} for r in range(1, 49)])

    # ---- 図1：上がり列の数え方（12枚の小さな山を2回切った例） ----
    small = None
    for j in range(100):
        d = cut_many(new_decks(1, 12), rng_of(NO, 700 + j), riffle, 2)
        if rising_runs(d)[0] == 4:
            small = d[0]; break
    place = np.argsort(small); run = np.r_[0, np.cumsum(np.diff(place) < 0)]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for x in range(12):
        ax.add_patch(plt.Rectangle((x + .08, 4.15), .84, .95, fc="white", ec=INK, lw=1)); ax.text(x + .5, 4.62, str(small[x] + 1), ha="center", va="center", fontsize=13)
    for r in range(4):
        who = np.nonzero(run == r)[0]; y = 3.3 - r * .95; px = place[who]
        ax.plot(px + .5, [y] * len(px), color=BLUE, lw=1.8, zorder=1)
        for x, w in zip(px, who):
            ax.plot(x + .5, y, "o", ms=20, color=LIGHT, mec=BLUE, zorder=2); ax.text(x + .5, y, str(w + 1), ha="center", va="center", fontsize=11, zorder=3)
        ax.text(-.25, y, f"{r + 1}本目", ha="right", va="center", fontsize=11)
    ax.text(-.25, 4.62, "山の並び", ha="right", va="center", fontsize=11); ax.text(.5, 5.35, "上", ha="center", fontsize=10); ax.text(11.5, 5.35, "下", ha="center", fontsize=10)
    ax.set_xlim(-1.6, 12.2); ax.set_ylim(-.1, 5.7); ax.axis("off"); ax.set_title("上がり列の数え方：1番から順にたどり、上へ戻るたびに次の本へ（この並びは4本）", fontsize=12)
    save(fig, f"a{NO}_how_to_count.png", SRC.replace("48枚", "") + "12枚の山を2回差しこみ切りした例", y=.06)

    # ---- 図2：本数の分布 ----
    fig, axs = plt.subplots(7, 1, figsize=(9.5, 8.4), sharex=True)
    for k, ax in enumerate(axs):
        ok = g == k; v = 100 * t[k]
        ax.bar(r48[ok], v[ok], .8, color=BLUE, ec=BLUE); ax.bar(r48[~ok], v[~ok], .8, color=LIGHT, ec=LIGHT); ax.set_ylim(0, max(v) * 1.25); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.text(-1.2, max(v) * .5, f"{k + 1}回", ha="right", fontsize=11); ax.text(31.5, max(v) * .5, "当たる：" + ("全部（作りどおり）" if k == 0 else "ほぼ全部" if e[k] > 99.99 else f"{e[k]:.1f}%"), fontsize=11)
    axs[-1].set_xlim(0, 38); axs[-1].set_xticks([1, 5, 10, 15, 20, 25, 30]); axs[-1].set_xlabel("上がり列の本数（本）"); axs[0].set_title("切った回数ごとの、本数の出やすさ（候補は1〜7回）")
    from matplotlib.patches import Patch
    axs[1].legend(handles=[Patch(fc=BLUE, label="その回数と答える本数（当たり）"), Patch(fc=LIGHT, label="ほかの回数と答える本数（外れ）")], frameon=False, fontsize=9.5, loc="center", bbox_to_anchor=(.55, .5))
    save(fig, f"a{NO}_runs_by_cuts.png", SRC + "棒の高さは回数ごとにそろえていない。式の値", y=.05)

    # ---- 図3：候補の範囲と落とし方 ----
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"wspace": .22}); ax = axs[0]
    for m, c, mk, ls, z in ((10, GRAY, "^", "--", 1), (8, GRAY, "s", "-", 2), (7, BLUE, "o", "-", 4), (6, INK, "D", ":", 3)):
        x = exact(t12[:m]); ax.plot(range(1, m + 1), x, clip_on=False, color=c, marker=mk, ls=ls, lw=1.6, ms=6, zorder=z, label=f"候補が1〜{m}回" + ("（主な場）" if m == 7 else ""))
    ax.set_ylim(0, 105); ax.set_xticks(range(1, 11)); ax.set_xlabel("本当に切った回数（回）"); ax.set_ylabel("当たる割合（%）"); ax.set_title("候補の範囲を変える（式の値）", fontsize=12)
    hd, lb = ax.get_legend_handles_labels(); ax.legend(hd[::-1], lb[::-1], frameon=False, fontsize=9.5, loc="upper right")
    ax = axs[1]
    for r, c, mk, ls in zip(rules, (BLUE, PURPLE, GRAY, GRAY), "osD^", ("-", "-", "-", "--")):
        ax.plot(range(1, 8), [r[f"cut_{k}"] for k in range(1, 8)], clip_on=False, color=c, marker=mk, ls=ls, lw=1.6, ms=6, label=r["rule"], zorder=3 if c == BLUE else 2)
    ax.set_ylim(0, 105); ax.set_xticks(range(1, 8)); ax.set_xlabel("本当に切った回数（回）"); ax.set_title("落とし方を知らずに同じ見方で当てる（候補1〜7回）", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    save(fig, f"a{NO}_ranges_and_rules.png", SRC + "右は20,000回ずつ数えた値", y=-.03)


if __name__ == "__main__":
    main()
