"""2892 1,000人が1回ずつ遊ぶとき、選び方が8:2に偏ると、誰にも読まれない場面の割合は半々のときの何倍になるのか？（分かれ道の物語）

1,000人×1,000回（乱数の種 2892）。同じ乱数に半々と8:2を当て、最後の1,024場面のうち0人の場面の割合を比べる。
"""
import json
import time
from math import comb
from matplotlib.ticker import FuncFormatter
from common import *

SRC = "出典：作成者が置いた架空の物語（分かれたまま、選ぶ所10回。乱数の種 2892）"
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

def count(st, u, q):
    return readers(st, scenes_read(st, choose(u, q)))


def unread_pct(N):
    return 100 * (N == 0).mean(1)


def main():
    t0 = time.time()
    out = {"field_check": field()}
    st = make_story(); u = make_u(2892); A = {q: count(st, u, q) for q in (.5, .6, .7, .8, .9)}
    v = {q: unread_pct(last_part(st, N)) for q, N in A.items()}; a = {q: unread_pct(N) for q, N in A.items()}
    byq = []
    for q in v:
        b, r = band(v[q]), rband(v[q], v[.5])
        byq.append({"popular_share": q, "unread_last_pct": b["mean"], "lo": b["lo"], "hi": b["hi"], "unread_last_scenes": float(v[q].mean() * 10.24), "formula_pct": 100 * unread_formula(st, q=q),
                    "ratio_to_half": r["ratio"], "ratio_lo": r["lo"], "ratio_hi": r["hi"]})
    out["main"] = {"people": 1000, "last_scenes": 1024, "half": band(v[.5]), "eight": band(v[.8]), "ratio": rband(v[.8], v[.5]), "diff_points": band(v[.8] - v[.5]),
                   "formula_ratio": unread_formula(st, q=.8) / unread_formula(st), "runs_eight_larger": int((v[.8] > v[.5]).sum())}
    out["by_skew"] = byq
    out["all_scenes"] = {"scenes": st["total"], "half": band(a[.5]), "eight": band(a[.8]), "ratio": rband(a[.8], a[.5]), "formula_pct": [100 * unread_formula(st, q=q, last=False) for q in (.5, .8)]}
    h = unread_pct(last_part(st, count(st, u, [.5, .8] * 6))); out["half_of_choices"] = {"unread_last_pct": band(h), "ratio": rband(h, v[.5])}
    m = make_story("merge"); w = {q: count(m, u, q) for q in (.5, .8)}
    out["merge"] = {str(q): {"runs_with_any_unread": int(((N == 0).sum(1) > 0).sum()), "min_readers": int(N.min())} for q, N in w.items()}
    # 8:2で、少ない側を選んだ回数ごとの、最後の場面
    ones = np.array([bin(i).count("1") for i in range(1024)]); G = {q: last_part(st, A[q]) for q in (.5, .8)}
    kinds = [{"rare_choices": i, "last_scenes": comb(10, i), "readers_eight": float(G[.8][:, ones == i].mean()), "unread_eight_pct": float(100 * (G[.8][:, ones == i] == 0).mean()),
              "formula_unread_pct": 100 * (1 - .8 ** (10 - i) * .2 ** i) ** 1000, "readers_half": float(G[.5][:, ones == i].mean()), "unread_half_pct": float(100 * (G[.5][:, ones == i] == 0).mean())} for i in range(11)]
    out["by_rare_choices"] = kinds
    few = np.array([k["last_scenes"] for k in kinds]); top = G[.8][:, ones <= 2].sum(1) / 10
    out["popular_side"] = {"last_scenes_with_0_to_2_rare": int(few[:3].sum()), "people_pct": band(top)}
    # 人数。300人は1,000人のうち前から、10,000人は引き直して200回
    c300 = {q: unread_pct(last_part(st, count(st, u[:, :300], q))) for q in (.5, .8)}
    del A, G, w, u
    u2 = make_u(2892, 200, 10000); c10k = {q: unread_pct(last_part(st, count(st, u2, q))) for q in (.5, .8)}; del u2
    byp = []
    for p in (300, 1000, 2000, 3000, 5000, 10000):
        f = [100 * unread_formula(st, p, q) for q in (.5, .8)]; c = {300: c300, 1000: v, 10000: c10k}.get(p)
        byp.append({"people": p, "formula_half_pct": f[0], "formula_eight_pct": f[1], "formula_ratio": f[1] / f[0], "formula_diff_points": f[1] - f[0],
                    "counted_half_pct": float(c[.5].mean()) if c else "", "counted_eight_pct": float(c[.8].mean()) if c else ""})
    out["by_people"] = byp
    out["counted_300"] = {"half": band(c300[.5]), "eight": band(c300[.8]), "ratio": rband(c300[.8], c300[.5])}
    out["counted_10000"] = {"runs": 200, "half": band(c10k[.5]), "eight": band(c10k[.8]), "unread_half_scenes_total": int(round(c10k[.5].sum() * 10.24)), "runs_half_all_read": int((c10k[.5] == 0).sum()), "ratio": rband(c10k[.8], c10k[.5])}
    dump("a2892_main.json", out)
    wcsv(RES / "by_skew.csv", list(byq[0]), [list(e.values()) for e in byq])
    wcsv(RES / "by_people.csv", list(byp[0]), [list(e.values()) for e in byp])
    wcsv(RES / "by_rare_choices.csv", list(kinds[0]), [list(e.values()) for e in kinds])
    wcsv(DATA / "unread_per_run.csv", ["run", "半々", "6対4", "7対3", "8対2", "9対1"], [[i + 1] + [int(round(v[q][i] * 10.24)) for q in v] for i in range(RUNS)])

    # ---- 図1：偏りごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); y = [e["unread_last_pct"] for e in byq]
    ax.bar(range(5), y, .62, color=[BLUE, LIGHT, LIGHT, ORANGE, LIGHT])
    for i, e in enumerate(byq):
        ax.text(i, y[i] + 1.5, f"{round_half_up(y[i], 2):.2f}%" + (f"\n（半々の{round_half_up(e['ratio_to_half'], 2):.2f}倍）" if i else ""), ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(["半々", "6:4", "7:3", "8:2", "9:1"]); ax.set_ylim(0, 105); ax.set_xlabel("1つの選ぶ所での選ばれ方（どの選ぶ所も同じ）")
    ax.set_ylabel("誰にも読まれない最後の場面（%）"); ax.set_title("1,000人が1回ずつ遊ぶとき。8:2では4割弱が7割5分ほどに増える")
    save(fig, "a2892_by_skew.png", SRC + "。1,000人×1,000回の平均")

    # ---- 図2：人数で割合も倍率も動く ----
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"wspace": .3}); px = np.unique(np.round(np.logspace(np.log10(300), 4, 60)).astype(int)); F = {q: np.array([100 * unread_formula(st, int(p), q) for p in px]) for q in (.5, .8)}
    ax = axes[0]
    for q, c, l in ((.8, ORANGE, "8:2"), (.5, BLUE, "半々")):
        ax.plot(px, F[q], color=c, label=l); ax.scatter([e["people"] for e in byp], [e["formula_eight_pct" if q == .8 else "formula_half_pct"] for e in byp], color=c, s=22)
        for e in byp:
            if e["people"] in (300, 1000, 3000, 10000):
                f = e["formula_eight_pct" if q == .8 else "formula_half_pct"]; ax.text(e["people"], f + (-7 if q == .8 and e["people"] == 10000 else 3), f"{round_half_up(f, 1):.1f}%" if f > .1 else f"{round_half_up(f, 4):.4f}%", ha="right" if e["people"] == 10000 else "left", fontsize=9, color=c)
    ax.set_ylim(0, 100); ax.set_ylabel("誰にも読まれない最後の場面（%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("2つの割合")
    ax = axes[1]; ax.plot(px, F[.8] / F[.5], color=INK); ax.scatter([e["people"] for e in byp], [e["formula_ratio"] for e in byp], color=INK, s=22)
    for e in byp:
        r = e["formula_ratio"]; ax.text(e["people"] * (1.06 if e["people"] < 9000 else .93), r * (.72 if e["people"] < 9000 else 1), f"{round_half_up(r, 2):,.2f}倍" if r < 100 else f"{round_half_up(r, 0):,.0f}倍", fontsize=9, ha="left" if e["people"] < 9000 else "right", va="center")
    ax.set_yscale("log"); ax.set_ylim(.6, 15000); ax.yaxis.set_major_formatter(FuncFormatter(lambda z, p: f"{z:,.0f}")); ax.set_ylabel("8:2は半々の何倍か（10倍ごとの目盛り）"); ax.set_title("割り算した倍率")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks([300, 1000, 3000, 10000]); ax.minorticks_off(); ax.xaxis.set_major_formatter(FuncFormatter(lambda z, p: f"{z:,.0f}")); ax.set_xlim(270, 14000); ax.set_xlabel("遊ぶ人の数（1人1回。右ほど間隔が詰まる目盛り）")
    fig.suptitle("倍率は人数で大きく動くので、2つの割合と人数を並べる", y=1.02)
    save(fig, "a2892_by_people.png", "出典：作成者が置いた架空の物語（分かれたまま、選ぶ所10回）。式の値")

    # ---- 図3：少ない側を選んだ回数ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(11); n = np.array([k["last_scenes"] for k in kinds]); z = np.array([k["last_scenes"] * k["unread_eight_pct"] / 100 for k in kinds])
    ax.bar(x, n - z, .7, color=BLUE, label="誰かに読まれた"); ax.bar(x, z, .7, bottom=n - z, color=ORANGE, label="誰にも読まれない")
    for i in range(11):
        ax.text(i, n[i] + 5, f"{round_half_up(kinds[i]['unread_eight_pct'], 1):.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{i}回" for i in x]); ax.set_ylim(0, 285); ax.set_xlabel("その場面に着くまでに、少ない側（2割）を選ぶ回数"); ax.set_ylabel("最後の場面の数（合わせて1,024）")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("1,000人・8:2では、少ない側を4回以上通る場面の多くが読まれない")
    save(fig, "a2892_by_rare_choices.png", SRC + "。1,000人×1,000回の平均。数字は読まれない割合")
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
