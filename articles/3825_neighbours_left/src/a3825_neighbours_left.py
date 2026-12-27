"""3825 番号順の48枚で、始めに隣どうしだった47組のうち、差しこみ切り3回・5回と、重ね切り10回・20回のあとに、
まだ隣にいるのは平均何組ずつなのか？（札の切り混ぜ）

共通の場の山（種 3825）をそのまま使い、残る隣を、一度も離れなかった組と、離れたあとまた隣になった組に分けて数える。
"""
import csv, json, time
from common import *

SRC = "出典：作成者が置いた架空の札の山（乱数の種 3825）"
CASES = [("差しこみ切り", 3), ("差しこみ切り", 5), ("重ね切り", 10), ("重ね切り", 20)]
WAYS = {"差しこみ切り": (1, riffle, (3, 5)), "重ね切り": (2, overhand, (10, 20))}


def clean(v):
    """json に書く形にする（小数は四捨五入で6桁）"""
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head); w.writerows([[clean(v) for v in r] for r in rows])


def checked_field():
    """共通の場の確かめの値と照らし、違えば止める"""
    got = rounded(field_check())
    if got != FIELD_EXPECTED:
        raise RuntimeError("共通の場の確かめの値と違う")
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": True}


def remake_range(main, remakes):
    """作り直し5通りの範囲と、主な値がその中か"""
    r = np.array(remakes, float)
    return [{"main": m, "low": r[:, j].min(), "high": r[:, j].max(), "inside": bool(r[:, j].min() <= m <= r[:, j].max()),
             "each": r[:, j]} for j, m in enumerate(main)]


def cut_and_count(way, seed=FIELD_SEED, **kw):
    """決めた回数ごとの、残る隣・同じ向きだけ・一度も離れない組・一度も向きも変わらず離れない組［山ごと］"""
    part, how, stops = WAYS[way]; g = rng_of(seed, part); d = new_decks(); out = {}
    always = np.ones((RUNS, CARDS - 1), bool); straight = always.copy()
    for k in range(1, stops[-1] + 1):
        d = how(d, g, **kw)
        gap = np.diff(np.argsort(d, 1), axis=1)      # 番号が1違いの2枚の、場所の差
        always &= np.abs(gap) == 1; straight &= gap == 1
        if k in stops:
            out[k] = {"left": left_neighbours(d), "same_way": left_in_order(d), "always": always.sum(1), "straight": straight.sum(1)}
    return out


def main():
    out = {"field_check": checked_field()}
    got = {w: cut_and_count(w) for w in WAYS}; x = [got[w][k] for w, k in CASES]
    out["main"] = []
    for (w, k), v in zip(CASES, x):
        left = v["left"]
        r = {"way": w, "times": k, "left": mean_band(left), "q10": q_inv(left, .1), "q50": q_inv(left, .5), "q90": q_inv(left, .9),
             "zero_pct": share_band(left == 0), "same_way": mean_band(v["same_way"]), "never_apart": mean_band(v["always"]),
             "met_again": mean_band(left - v["always"]), "never_apart_same_way": mean_band(v["straight"])}
        if w == "差しこみ切り":
            a, b = riffle_neighbours(k); r["formula"] = {"left": a + b, "never_apart": a, "other": b}
        else:
            r["formula"] = {"never_cut": 47 * (1 - 1 / PACK) ** k}
        out["main"].append(r)
    means = [v["left"].mean() for v in x]
    out["remakes"] = remake_range(means, [[cut_and_count(w, s)[k]["left"].mean() for w in WAYS for k in WAYS[w][2]] for s in range(382501, 382506)])
    rnd = left_neighbours(np.argsort(rng_of(3825, 9).random((RUNS, CARDS)), 1))
    out["random_deck"] = {"formula": random_neighbours(), "counted": mean_band(rnd), "zero_pct": share_band(rnd == 0), "same_way_formula": 47 / 48}
    out["variants"] = []
    for w, name, kw in [("差しこみ切り", "平均1.5枚ずつかたまって落ちる", {"clump": 1.5}), ("差しこみ切り", "平均2枚ずつかたまって落ちる", {"clump": 2}),
                        ("差しこみ切り", "平均3枚ずつかたまって落ちる", {"clump": 3}), ("差しこみ切り", "4対6に分ける", {"half": .4}),
                        ("差しこみ切り", "半分は前と違う山から落とす", {"neat": .5}), ("重ね切り", "束を平均3枚ごとに切る", {"pack": 3}),
                        ("重ね切り", "束を平均12枚ごとに切る", {"pack": 12}), ("重ね切り", "束が1〜11枚の同じ出やすさ", {"even": True})]:
        v = cut_and_count(w, **kw); out["variants"].append({"way": w, "name": name, "values": {k: mean_band(q["left"]) for k, q in v.items()}})
    (RES / "a3825_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "breakdown.csv", ["切り方", "回数", "残る隣", "幅の下", "幅の上", "一度も離れない組", "また隣になった組", "同じ向きの組", "0組の山の割合"],
              [[r["way"], r["times"], *r["left"], r["never_apart"][0], r["met_again"][0], r["same_way"][0], r["zero_pct"][0]] for r in out["main"]])
    write_csv(RES / "variants.csv", ["切り方", "置き方", "回数", "残る隣", "幅の下", "幅の上"],
              [[v["way"], v["name"], k, *b] for v in out["variants"] for k, b in v["values"].items()])
    top = max(int(v["left"].max()) for v in x)
    write_csv(DATA / "left_neighbours_counts.csv", ["残る隣の組"] + [f"{w}{k}回の山の数" for w, k in CASES] + ["でたらめな山の数"],
              [[i] + [int((v["left"] == i).sum()) for v in x] + [int((rnd == i).sum())] for i in range(top + 1)])

    # ---- 図1：残る隣の内わけ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); col = [BLUE, BLUE, ORANGE, ORANGE]
    for i, r in enumerate(out["main"]):
        a, b = r["never_apart"][0], r["met_again"][0]
        ax.bar(i, a, color=col[i], width=.55); ax.bar(i, b, bottom=a, color="white", edgecolor=col[i], hatch="//", width=.55, lw=1.2)
        ax.text(i, a + b + .2, f"{round_half_up(a + b, 1)}組", ha="center", fontsize=11)
    ax.axhline(random_neighbours(), color=INK, ls=":", lw=1.4)
    h = [plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, hatch="//"), plt.Line2D([], [], color=INK, ls=":", lw=1.4)]
    ax.legend(h, ["一度も離れなかった組", "離れたあと、また隣になった組", "でたらめな山の平均（1.96組）"], frameon=False, fontsize=9, loc="upper left")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{w}\n{k}回" for w, k in CASES]); ax.set_ylabel("残る隣（47組のうち）"); ax.set_ylim(0, 12)
    ax.set_title("回数を重ねると、「また隣になった組」の割合が増える")
    save(fig, "a3825_breakdown.png", SRC + "。20,000個の山の平均", y=-.04)

    # ---- 図2：山ごとの散らばり ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True); lim = 20; bx = np.arange(lim)
    for ax, i in ((axes[0], 1), (axes[1], 3)):
        w, k = CASES[i]; c = col[i]
        ax.bar(bx, [100 * (x[i]["left"] == j).mean() for j in bx], color=c, width=.8, label=f"{w}{k}回")
        j = i - 1; ax.step(np.arange(-.5, lim), [100 * (x[j]["left"] == q).mean() for q in range(lim + 1)], where="post", color=GRAY, lw=1.6, label=f"{w}{CASES[j][1]}回")
        ax.plot(bx[:10], [100 * (rnd == q).mean() for q in bx[:10]], "o:", color=INK, ms=4, lw=1, label="でたらめな山")
        ax.set_xlabel("残る隣の組"); ax.set_xticks(range(0, 20, 2)); ax.set_xlim(-.7, 18.7); ax.legend(frameon=False, fontsize=9); ax.set_title(w)
    axes[0].set_ylabel("山の割合（%）"); fig.suptitle("でたらめな山でも、残る隣が0組とは限らない", y=1.02)
    save(fig, "a3825_spread.png", SRC + "。20,000個ずつ。重ね切り10回の19組以上の山は図の外", y=-.04)

    # ---- 図3：落ち方・束の決め方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, w, (a, b), c in ((axes[0], "差しこみ切り", (3, 5), BLUE), (axes[1], "重ね切り", (10, 20), ORANGE)):
        rows = [("主な場", {a: means[2 * (w == "重ね切り")], b: means[2 * (w == "重ね切り") + 1]}, c)] + \
               [(v["name"], {k: q[0] for k, q in v["values"].items()}, PURPLE if "かたまって" in v["name"] else GRAY) for v in out["variants"] if v["way"] == w]
        for i, (n, v, cc) in enumerate(rows):
            ax.barh(i - .19, v[a], .36, color=cc); ax.barh(i + .19, v[b], .36, color="white", edgecolor=cc, lw=1.3)
            for y, q in ((i - .19, v[a]), (i + .19, v[b])):
                ax.text(q + (.3 if q > 2 else .9), y, f"{round_half_up(q, 1)}", va="center", fontsize=8.5)
        ax.axvline(random_neighbours(), color=INK, ls=":", lw=1.3)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 31 if w == "差しこみ切り" else 24)
        ax.set_xlabel("残る隣の平均（組）"); ax.set_title(w)
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY), plt.Line2D([], [], color=INK, ls=":")],
                  [f"{a}回", f"{b}回", "でたらめな山"], frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("同じ回数でも、落ち方や束の大きさで残る隣は大きく変わる", y=1.0); fig.tight_layout()
    save(fig, "a3825_variants.png", SRC + "。20,000個の山の平均")


if __name__ == "__main__":
    t = time.time(); main(); print("秒", round(time.time() - t, 1))
