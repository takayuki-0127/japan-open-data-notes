"""3621 見分けのつかない60本の傘立てで、最初に帰る人だけが必ず違う傘を取るとき、最後の人が自分の傘を持ち帰る割合（傘の取り違え）

前半（最初の人だけが間違える）は式で決まる。後半（ほかの人も5%で間違える）を数える。
見た目は1種類。人数ごとに場の種3621で乱数を引く。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（記事3621、乱数の種 3621）"
REMAKE = (362101, 362102, 362103, 362104, 362105)

def pc(x):
    """1回の集まりごとの割合（%）"""
    return 100 * x.mean(1)


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def by_hand(d, group, slip, tell, runs):
    """残った傘の一覧から1本ずつ除く、別の作り（照らし合わせ用）。slip・tell は人ごとの表"""
    out = np.full((runs, group.shape[1]), -1)
    for r in range(runs):
        left = list(range(group.shape[1]))
        for i in d["order"][r]:
            like = [u for u in left if group[r, u] == group[r, i] and u != i]
            if i in left:
                j = i if not like or d["slip"][r, i] >= slip[r, i] else like[int(d["pick"][r, i] * len(like))]
            elif tell[r, i] or not like:
                continue
            else:
                j = like[int(d["pick"][r, i] * len(like))]
            out[r, i] = j; left.remove(j)
    return out


def check_field(out):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    assert out["field_check"]["all_equal"]


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def formula(n):
    """最初の人だけが必ず間違えるとき：最後の人が自分の傘を持つ割合（%）と、違う傘の人数"""
    return 100 * (n - 2) / (2 * (n - 1)), 1 + n / (n - 1) * sum(1 / k for k in range(2, n + 1))


def calc_last_own(n, slip):
    """最初の人は必ず、ほかの人は slip で間違えるとき、最後の人が自分の傘を持つ割合（%）の見込み（全部の場合を足した計算）。
    残り m 人のうち、最後の人のほかで自分の傘がまだある人 h 人と、最後の人の傘が残っているか（1か0）の割合をたどる"""
    now = {(n - 1, 1): 1.0}
    for m in range(n, 1, -1):
        nxt = {}; p = 1.0 if m == n else slip
        def add(h, own, q):
            if q > 0:
                nxt[(h, own)] = nxt.get((h, own), 0.0) + q
        for (h, own), q in now.items():
            have = q * h / (m - 1); add(h - 1, own, have * (1 - p))
            miss = have * p / (m - 1)                              # ほかの m-1 本からでたらめに1本
            add(h - 1, 0, miss * own); add(h - 2, own, miss * (h - 1)); add(h - 1, own, miss * (m - own - h))
            gone = q * (m - 1 - h) / (m - 1) / m                   # 自分の傘がない人は、残り m 本からでたらめに1本
            add(h, 0, gone * own); add(h - 1, own, gone * h); add(h, own, gone * (m - own - h))
        now = nxt
    return 100 * sum(q for (h, own), q in now.items() if own)


def slips(d, other):
    """最初に帰る人は必ず、ほかの人は other の割合で間違える（人ごとの表）"""
    s = np.full(d["order"].shape, float(other)); s[np.arange(len(s)), d["order"][:, 0]] = 1.0
    return s


def last_person(d, group, other, **kw):
    """最後に帰る人が持ち帰った傘の内わけと、違う傘の人数"""
    t = go_home(d, group, slip=slips(d, other), **kw); r = np.arange(len(t))
    last, first = d["order"][:, -1], d["order"][:, 0]; got = t[r, last]; w = is_wrong(t)
    return {"last_own_pct": band(100 * (got == last)), "last_first_pct": float(100 * (got == first).mean()),
            "last_other_pct": float(100 * ((got != last) & (got != first) & (got >= 0)).mean()),
            "last_none_pct": float(100 * (got < 0).mean()), "wrong_people": band(w.sum(1)),
            "own_slip_people": float((w & ~own_gone(d, t)).sum(1).mean()),
            "none_people": float((t < 0).sum(1).mean())}


def main():
    out = {}; check_field(out)
    one = lambda n, runs: np.zeros((runs, n), np.int64)

    # ---- 60本と200本。ほかの人の取り違えを0〜10%に変える ----
    rows = []; fields = {60: draws(people=60, runs=40_000), 200: draws(people=200, runs=10_000)}
    for n, d in fields.items():
        runs = len(d["order"]); fo = formula(n)
        for p in (0.0, 0.01, 0.02, 0.03, 0.05, 0.10):
            m = last_person(d, one(n, runs), p); m["calc_last_own_pct"] = calc_last_own(n, p)
            out[f"n{n}_other{round(100 * p)}"] = {**m, "runs": runs}
            rows.append({"people": n, "other_slip_pct": 100 * p, "runs": runs, "last_own_pct": m["last_own_pct"][0],
                         "last_own_low": m["last_own_pct"][1], "last_own_high": m["last_own_pct"][2], "calc_last_own_pct": m["calc_last_own_pct"],
                         "last_first_pct": m["last_first_pct"], "last_other_pct": m["last_other_pct"],
                         "wrong_people": m["wrong_people"][0], "own_slip_people": m["own_slip_people"]})
        out[f"formula_n{n}"] = {"last_own_pct": fo[0], "wrong_people": fo[1]}
    write_csv(DATA / "by_other_slip.csv", rows)

    # ---- 本数を変える ----
    sizes = []
    for n in (10, 20, 30, 60, 100, 150, 200):
        d = draws(people=n, runs=10_000); g = one(n, 10_000)
        a, b = last_person(d, g, 0.0), last_person(d, g, 0.05); fo = formula(n)
        sizes.append({"people": n, "formula_first_only_pct": fo[0], "first_only_pct": a["last_own_pct"][0],
                      "first_only_low": a["last_own_pct"][1], "first_only_high": a["last_own_pct"][2],
                      "others5_pct": b["last_own_pct"][0], "others5_low": b["last_own_pct"][1], "others5_high": b["last_own_pct"][2], "others5_calc_pct": calc_last_own(n, 0.05),
                      "formula_wrong_people": fo[1], "wrong_first_only": a["wrong_people"][0], "wrong_others5": b["wrong_people"][0]})
    out["by_size"] = sizes; write_csv(DATA / "by_size.csv", sizes)

    # ---- 決まりを変える（60人、20,000回） ----
    d = draws(); half = np.random.default_rng([FIELD_SEED, 9]).random((RUNS, PEOPLE)) < 0.5; cases = []
    for name, g, kw in (("主な置き方（1種類）", one(60, RUNS), {}), ("見た目10種類", kinds_even(d), {}), ("見た目5種類", kinds_even(d, 5), {}),
                        ("見た目2種類", kinds_even(d, 2), {}), ("いちばん近い似た傘を取る", one(60, RUNS), {"nearest": True}),
                        ("自分の傘がない人の半分は受付へ言う", one(60, RUNS), {"tell": half}),
                        ("自分の傘がない人は全員受付へ言う", one(60, RUNS), {"tell": True})):
        a, b = last_person(d, g, 0.0, **kw), last_person(d, g, 0.05, **kw)
        cases.append({"case": name, "first_only_pct": a["last_own_pct"][0], "first_only_low": a["last_own_pct"][1], "first_only_high": a["last_own_pct"][2],
                      "others5_pct": b["last_own_pct"][0], "others5_low": b["last_own_pct"][1], "others5_high": b["last_own_pct"][2],
                      "first_only_last_none_pct": a["last_none_pct"], "others5_last_none_pct": b["last_none_pct"],
                      "wrong_first_only": a["wrong_people"][0], "wrong_others5": b["wrong_people"][0]})
    out["cases"] = cases; write_csv(RES / "cases.csv", cases)

    # ---- 場の作り直し5通り ----
    redo = []
    for s in REMAKE:
        r = {"seed": s}
        for n, runs in ((60, 20_000), (200, 10_000)):
            e = draws(s, n, runs)
            for p in (0.0, 0.05):
                m = last_person(e, one(n, runs), p); k = f"n{n}_other{round(100 * p)}"
                r[k + "_last_own_pct"] = m["last_own_pct"][0]; r[k + "_wrong_people"] = m["wrong_people"][0]
        redo.append(r)
    out["remake"] = span([{k: v for k, v in r.items() if k != "seed"} for r in redo]); write_csv(RES / "remake.csv", redo)

    # ---- 別の作りとの照らし合わせ ----
    same = 0
    for p in (0.0, 0.05):
        s = slips(d, p); no = np.zeros_like(half); g = one(60, RUNS)
        same += int((by_hand(d, g, s, no, 300) == go_home({k: v[:300] for k, v in d.items()}, g[:300], slip=s[:300])).all())
    out["by_hand"] = {"runs": 300, "settings": 2, "settings_all_equal": same}; assert same == 2
    write_json("a3621_main.json", out)

    # ---- 図1：最後の人が自分の傘を持ち帰る割合 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); x = np.arange(2)
    for k, (p, lab) in enumerate(((0, "最初の人だけが間違える"), (5, "ほかの人も5%で間違える"))):
        v = np.array([out[f"n{n}_other{p}"]["last_own_pct"] for n in (60, 200)])
        ax.bar(x + (k - .5) * .36, v[:, 0], .34, label=lab, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=3, ecolor=INK,
               **(dict(color=GREEN) if k == 0 else dict(color="white", edgecolor=GREEN, hatch="///")))
        for xi, vv in zip(x, v):
            ax.text(xi + (k - .5) * .36, vv[2] + 1.0, f"{round_half_up(vv[0], 2):.2f}%", ha="center", fontsize=10)
    for xi, n in zip(x, (60, 200)):
        ax.plot([xi - .37, xi + .01], [formula(n)[0]] * 2, ":", color=INK, lw=1.8, label="式の値（最初の人だけ）" if n == 60 else None)
    ax.set_xticks(x); ax.set_xticklabels(["60本（60人）", "200本（200人）"]); ax.set_ylim(0, 66); ax.set_ylabel("最後の人が自分の傘を持ち帰る割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center"); ax.set_title("ほかの人も間違えると、本数の多い傘立てほど大きく下がる")
    save(fig, "a3621_last_own.png", SRC + "。60本は40,000回、200本は10,000回。どれも同じ見た目")

    # ---- 図2：本数ごと ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); n = np.array([r["people"] for r in sizes])
    fine = np.arange(5, 201); ax.plot(fine, [formula(k)[0] for k in fine], ":", color=INK, lw=1.6, label="式の値（最初の人だけ）")
    for key, lab, st in (("first_only", "最初の人だけが間違える", dict(fmt="o", mfc=GREEN)), ("others5", "ほかの人も5%で間違える", dict(fmt="o--", mfc="white"))):
        v = np.array([[r[key + "_pct"], r[key + "_low"], r[key + "_high"]] for r in sizes])
        ax.errorbar(n, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=GREEN, capsize=3, ms=6, label=lab, **st)
    ax.set_xlim(0, 208); ax.set_ylim(0, 60); ax.set_xlabel("傘の本数（人数も同じ）"); ax.set_ylabel("最後の人が自分の傘を持ち帰る割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("最初の人だけの間違いなら、本数でほとんど変わらない")
    save(fig, "a3621_by_size.png", SRC + "。どの本数も10,000回。縦の線は平均の幅")

    # ---- 図3：最後の人が持ち帰った傘の内わけ ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); ps = (0, 1, 2, 3, 5, 10)
    for ax, n in zip(axes, (60, 200)):
        m = [out[f"n{n}_other{p}"] for p in ps]; x = np.arange(len(ps))
        a = np.array([v["last_own_pct"][0] for v in m]); b = np.array([v["last_first_pct"] for v in m]); c = np.array([v["last_other_pct"] for v in m])
        ax.bar(x, a, .66, color=GREEN, label="自分の傘"); ax.bar(x, b, .66, bottom=a, color=BLUE, label="最初に帰った人の傘")
        ax.bar(x, c, .66, bottom=a + b, color="white", edgecolor=BLUE, hatch="///", label="ほかの人の傘")
        for xi, v in zip(x, a):
            ax.text(xi, v - 1.2 if v > 8 else v / 2, f"{round_half_up(v, 1):.1f}", ha="center", va="top" if v > 8 else "center", color="white", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([f"{p}%" for p in ps]); ax.set_xlabel("最初の人のほかの、取り違えの割合"); ax.set_title(f"{n}本", fontsize=12)
    axes[0].set_ylabel("回の割合（%）"); axes[0].set_ylim(0, 100)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, 1.0))
    fig.suptitle("最後の人が持ち帰った傘は、だれの傘か", y=1.05); fig.subplots_adjust(top=.85)
    save(fig, "a3621_whose_umbrella.png", SRC + "。60本は40,000回、200本は10,000回。どれも同じ見た目")


if __name__ == "__main__":
    main()
