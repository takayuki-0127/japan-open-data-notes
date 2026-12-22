"""2889 2通りに分かれる選ぶ所が10回あると、分かれたままなら書く場面は何個になり、2回ごとに合流すると何個で済むのか？（分かれ道の物語）

書く場面の数は式どおりに決まる。道を全部たどって違う場面を集める素朴な数え方でも確かめる。
1場面の話の量（字）だけは乱数で置き、1,000回くり返して字の数でも比べる。
"""
import json
import time
from itertools import product
from matplotlib.ticker import FuncFormatter
from common import *

SRC = "出典：作成者が置いた架空の物語（選ぶ所は1回に2通り。場面の数は式の値）"
NAME = {"tree": "分かれたまま", "merge": "2回ごとに合流", "key": "大事な所だけ分かれる"}
COLOR = {"tree": ORANGE, "merge": BLUE, "key": GREEN}


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi}


def rband(a, b):
    m, lo, hi = ratio_band(a, b)
    return {"ratio": m, "lo": lo, "hi": hi}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{z:.6f}" if isinstance(z, float) else str(z) for z in r) + "\n")


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

def walk(st):
    """道を全部たどり、違う場面を集合に入れて数える（式と別の作り）"""
    seen = set()
    for path in product(*[range(z) for z in st["opts"]]):
        for k, s in enumerate(st["mem"]):
            seen.add((k, tuple(path[j - 1] for j in s)))
    return len(seen)


def main():
    t0 = time.time()
    out = {"field_check": field()}
    st = {r: make_story(r) for r in NAME}
    out["main"] = {r: {"scenes": s["total"], "last": s["sizes"][-1], "paths": s["paths"], "layers": s["sizes"]} for r, s in st.items()}
    out["main"]["ratio_tree_over_merge"] = st["tree"]["total"] / st["merge"]["total"]
    out["main"]["without_start"] = {"tree": st["tree"]["total"] - 1, "merge": st["merge"]["total"] - 1}
    out["main"]["last_share_pct_of_tree"] = 100 * st["tree"]["sizes"][-1] / st["tree"]["total"]

    every = []
    for g in range(1, 11):
        s = make_story("merge", every=g)
        every.append({"every": g, "scenes": s["total"], "tree_over_this": 2047 / s["total"], "last": s["sizes"][-1], "walk": walk(s)})
    out["by_interval"] = every
    byn = []
    for n in range(5, 13):
        a, b = make_story("tree", n), make_story("merge", n)
        byn.append({"n": n, "tree": a["total"], "merge": b["total"], "ratio": a["total"] / b["total"], "walk_tree": walk(a), "walk_merge": walk(b)})
    out["by_choices"] = byn
    out["walk_all_equal"] = all(e["scenes"] == e["walk"] for e in every) and all(e["tree"] == e["walk_tree"] and e["merge"] == e["walk_merge"] for e in byn)

    W = {r: scene_length(st[r], seed=2889).sum(1) for r in ("tree", "merge")}
    out["chars"] = {"tree": band(W["tree"]), "merge": band(W["merge"]), "ratio": rband(W["tree"], W["merge"]),
                    "per_run_ratio_q10_q90": [float(q_inv(W["tree"] / W["merge"], z)) for z in (.1, .9)]}
    dump("a2889_main.json", out)
    wcsv(RES / "by_interval.csv", list(every[0]), [list(e.values()) for e in every])
    wcsv(RES / "by_choices.csv", list(byn[0]), [list(e.values()) for e in byn])
    wcsv(DATA / "layers.csv", ["k", "分かれたまま", "2回ごとに合流"], [[k, st["tree"]["sizes"][k], st["merge"]["sizes"][k]] for k in range(11)])
    wcsv(DATA / "chars_per_run.csv", ["run", "分かれたまま_字", "2回ごとに合流_字"], [[i + 1, int(a), int(b)] for i, (a, b) in enumerate(zip(W["tree"], W["merge"]))])

    comma = FuncFormatter(lambda v, p: f"{v:,.0f}")
    # ---- 図1：何回目のあとに何場面書くか ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for r in ("tree", "merge"):
        y = st[r]["sizes"]
        ax.plot(range(11), y, "o-", color=COLOR[r], label=f"{NAME[r]}（合わせて{st[r]['total']:,}場面）")
        for k, v in enumerate(y):
            if r == "merge" and k < 3:
                continue
            ax.text(k, v * (1.25 if r == "tree" else .68), f"{v:,}", ha="center", fontsize=8.5, color=COLOR[r])
    ax.set_yscale("log"); ax.set_ylim(.7, 2600); ax.yaxis.set_major_formatter(comma)
    ax.set_xticks(range(11)); ax.set_xticklabels(["始まり"] + [f"{k}回目" for k in range(1, 11)], fontsize=9)
    ax.set_xlabel("何回目に選んだあとか"); ax.set_ylabel("そこで書く場面の数（10倍ごとの目盛り）")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5); ax.set_title("合流すると、2と4のくり返しで増えなくなる")
    save(fig, "a2889_scenes_by_step.png", SRC)

    # ---- 図2：合流の間隔 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = [e["every"] for e in every]; y = [e["scenes"] for e in every]
    ax.plot(x, y, "-", color=GRAY, lw=1); ax.scatter(x, y, s=45, zorder=3, color=[BLUE if g == 2 else ORANGE if g == 10 else GRAY for g in x])
    for a, b in zip(x, y):
        ax.text(a, b * 1.22, f"{b:,}", ha="center", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(10, 3500); ax.yaxis.set_major_formatter(comma)
    ax.set_xticks(x); ax.set_xticklabels([f"{g}回" for g in x[:-1]] + ["10回\n（合流なし）"], fontsize=9)
    ax.set_xlabel("何回ごとに合流するか"); ax.set_ylabel("書く場面の数（10倍ごとの目盛り）")
    ax.set_title("選ぶ所10回で、合流の間隔を変えたときの書く場面の数")
    save(fig, "a2889_by_interval.png", SRC, y=-0.06)

    # ---- 図3：選ぶ所の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    n = [e["n"] for e in byn]
    for r in ("tree", "merge"):
        y = [e[r] for e in byn]; ax.plot(n, y, "o-", color=COLOR[r], label=NAME[r])
        for a, b in zip(n, y):
            ax.text(a, b * 1.25, f"{b:,}", ha="center", fontsize=8.5, color=COLOR[r])
    ax.set_yscale("log"); ax.set_ylim(8, 16000); ax.yaxis.set_major_formatter(comma)
    ax.set_xticks(n); ax.set_xticklabels([f"{k}回" for k in n]); ax.set_xlabel("選ぶ所の数"); ax.set_ylabel("書く場面の数（10倍ごとの目盛り）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("選ぶ所を1つ増やすと、分かれたままは約2倍、合流すれば2か4増える")
    save(fig, "a2889_by_choices.png", SRC)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"], out["walk_all_equal"])


if __name__ == "__main__":
    main()
