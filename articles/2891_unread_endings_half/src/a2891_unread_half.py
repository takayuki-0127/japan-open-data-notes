"""2891 選び方が半々なら、1,000人が1回ずつ遊ぶと、分かれたままの物語の最後の場面のうち何%が誰にも読まれないのか？（分かれ道の物語）

1,000人×1,000回（乱数の種 2891）で、最後の1,024場面のうち読んだ人が0人の割合を回ごとに数え、式と比べる。
"""
import json
import time
from matplotlib.ticker import FuncFormatter
from common import *

SRC = "出典：作成者が置いた架空の物語（分かれたまま、選び方は半々。乱数の種 2891）"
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

def count_last(st, u, q=.5):
    return last_part(st, readers(st, scenes_read(st, choose(u, q))))


def unread_pct(N):
    return 100 * (N == 0).mean(1)


def seed_check(st, seeds):
    """種だけを変えた流し直し。数えた平均の幅が式の値を外すか、外れる向きがそろうかを見る"""
    f = {"last": 100 * unread_formula(st), "all": 100 * unread_formula(st, last=False)}; rows = []
    for s in seeds:
        N = readers(st, scenes_read(st, choose(make_u(s))))
        rows.append({"seed": s, **{k: band(unread_pct(x)) for k, x in (("last", last_part(st, N)), ("all", N))}})
    out = {"runs_each": RUNS, "rows": rows}
    for k in f:
        b = [r[k] for r in rows]
        out[k] = {"formula_pct": f[k], "seeds": len(b), "mean_above_formula": sum(z["mean"] > f[k] for z in b), "mean_below_formula": sum(z["mean"] < f[k] for z in b),
                  "band_all_above": sum(z["lo"] > f[k] for z in b), "band_all_below": sum(z["hi"] < f[k] for z in b), "mean_of_seeds": band([z["mean"] for z in b])}
    return out


def main():
    t0 = time.time()
    out = {"field_check": field()}
    st = make_story(); u = make_u(2891)
    N = readers(st, scenes_read(st, choose(u))); L = last_part(st, N); v = unread_pct(L)
    out["main"] = {"people": 1000, "last_scenes": 1024, "unread_last_pct": band(v), "unread_last_scenes": band((L == 0).sum(1)), "formula_pct": 100 * unread_formula(st),
                   "q10_q90_pct": [float(q_inv(v, z)) for z in (.1, .9)], "min_max_scenes": [int((L == 0).sum(1).min()), int((L == 0).sum(1).max())]}
    a = unread_pct(N); out["all_scenes"] = {"scenes": st["total"], "unread_pct": band(a), "unread_scenes": band((N == 0).sum(1)), "formula_pct": 100 * unread_formula(st, last=False)}
    # 何人に読まれたか
    mx = int(L.max()); share = [band(100 * (L == k).mean(1)) for k in range(6)] + [band(100 * (L >= 6).mean(1))]
    out["readers_per_last_scene_pct"] = {**{str(k): share[k] for k in range(6)}, "6以上": share[6]}; out["max_readers"] = mx
    m = make_story("merge"); w = readers(m, scenes_read(m, choose(u)))
    out["merge"] = {"runs_with_any_unread": int(((w == 0).sum(1) > 0).sum()), "min_readers_last": int(last_part(m, w).min()), "min_readers_any": int(w.min()), "formula_pct": 100 * unread_formula(m)}
    # 別の乱数の種（同じ作り）
    r = unread_pct(count_last(st, make_u(2892))); out["other_seed_2892"] = band(r)
    # 選ぶ所の数（1,000人）
    byn = []
    for n in range(5, 13):
        s = make_story("tree", n); b = band(unread_pct(count_last(s, u))); byn.append({"n": n, "last_scenes": s["sizes"][-1], "formula_pct": 100 * unread_formula(s), "counted_pct": b["mean"], "lo": b["lo"], "hi": b["hi"]})
    out["by_choices"] = byn
    # 人数（選ぶ所10回）。100・300人は1,000人のうち前から、10,000人は引き直して200回
    cnt = {100: band(unread_pct(count_last(st, u[:, :100]))), 300: band(unread_pct(count_last(st, u[:, :300]))), 1000: band(v)}
    del u, N, w
    L2 = count_last(st, make_u(2891, 200, 10000)); cnt[10000] = band(unread_pct(L2)); out["people_10000"] = {"runs": 200, "unread_scenes": band((L2 == 0).sum(1)), "runs_all_read": int(((L2 == 0).sum(1) == 0).sum())}
    byp = [{"people": p, "formula_pct": 100 * unread_formula(st, p), "formula_scenes": 1024 * unread_formula(st, p), **({"counted_pct": cnt[p]["mean"], "lo": cnt[p]["lo"], "hi": cnt[p]["hi"]} if p in cnt else {"counted_pct": "", "lo": "", "hi": ""})}
           for p in (100, 300, 1000, 2000, 3000, 5000, 10000)]
    out["by_people"] = byp
    del L2; out["seed_check"] = seed_check(st, range(289101, 289121))     # 種だけを変えた20通り
    dump("a2891_main.json", out)
    wcsv(RES / "by_choices.csv", list(byn[0]), [list(e.values()) for e in byn])
    wcsv(RES / "by_people.csv", list(byp[0]), [list(e.values()) for e in byp])
    wcsv(DATA / "unread_per_run.csv", ["run", "読まれない最後の場面", "読まれない場面_全部"], [[i + 1, int(x), int(y)] for i, (x, y) in enumerate(zip((L == 0).sum(1), a * st["total"] / 100 + .5))])

    # ---- 図1：何人に読まれたか ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); y = [s["mean"] for s in share]
    ax.bar(range(7), y, .68, color=[ORANGE] + [LIGHT] * 6)
    for i, z in enumerate(y):
        ax.text(i, z + .7, f"{round_half_up(z, 2):.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(7)); ax.set_xticklabels([f"{k}人" for k in range(6)] + ["6人以上"]); ax.set_ylim(0, 44)
    ax.set_xlabel("1つの最後の場面を読んだ人の数"); ax.set_ylabel("最後の1,024場面のうちの割合（%）")
    ax.set_title("1,000人が遊んでも、最後の1,024場面の4割弱は0人のまま")
    save(fig, "a2891_readers_per_ending.png", SRC + "。1,000人×1,000回の平均")

    # ---- 図2：遊ぶ人の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); px = np.unique(np.round(np.logspace(2, 4, 80)).astype(int))
    ax.plot(px, [100 * unread_formula(st, int(p)) for p in px], color=GRAY, label="式の値")
    ax.scatter(list(cnt), [c["mean"] for c in cnt.values()], s=55, color=ORANGE, zorder=3, label="数えた値")
    for e in byp:
        f = e["formula_pct"]; ax.text(e["people"] * 1.05, f + (7 if e["people"] == 10000 else 2.5), f"{round_half_up(f, 2):.2f}%" if f > .1 else f"{round_half_up(f, 4):.4f}%", fontsize=9, ha="right" if e["people"] == 10000 else "left")
    ax.set_xscale("log"); ax.set_xticks([e["people"] for e in byp]); ax.minorticks_off(); ax.xaxis.set_major_formatter(FuncFormatter(lambda z, p: f"{z:,.0f}"))
    ax.set_ylim(0, 100); ax.set_xlabel("遊ぶ人の数（1人1回。右ほど間隔が詰まる目盛り）"); ax.set_ylabel("誰にも読まれない最後の場面（%）")
    ax.legend(frameon=False); ax.set_title("選ぶ所10回（最後の場面1,024個）。答えは人数で大きく変わる")
    save(fig, "a2891_by_people.png", SRC + "。図の数字は式の値")

    # ---- 図3：選ぶ所の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); n = [e["n"] for e in byn]
    ax.bar(n, [e["counted_pct"] for e in byn], .62, color=[ORANGE if k == 10 else LIGHT for k in n], label="数えた値")
    ax.plot(n, [e["formula_pct"] for e in byn], "o", color=INK, ms=4, label="式の値")
    for e in byn:
        ax.text(e["n"], e["counted_pct"] + 2, f"{round_half_up(e['counted_pct'], 2):.2f}%", ha="center", fontsize=9)
    ax.set_xticks(n); ax.set_xticklabels([f"{e['n']}回\n（{e['last_scenes']:,}）" for e in byn]); ax.set_ylim(0, 90)
    ax.set_xlabel("選ぶ所の数（かっこは最後の場面の数）"); ax.set_ylabel("誰にも読まれない最後の場面（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("1,000人が1回ずつ遊ぶとき。選ぶ所が増えると急に残る")
    save(fig, "a2891_by_choices.png", SRC + "。1,000人×1,000回の平均", y=-0.07)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
