"""3087 始めの上位10の名のうち、20代後も上位10にいる名はいくつか（名の残り方）

始めの人数がまちまちな共通の場（11〜20人が1種ずつ、1〜10人が49種ずつ）で数える。始めの上位10の人数の置き方を変えた場も並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_mixed, make_order, top_set, gone_by, mean_band, q_inv, round_half_up, field_check, rounded,
                    save, FIELD_EXPECTED, MIXED, RUNS, NAMES, GENS, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3087
SRC = "出典：作成者が置いた架空のデータ（記事3087）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種
GROUPS = (("11〜20人", slice(0, 10)), ("6〜10人", slice(10, 255)), ("1〜5人", slice(255, 500)))


def pct(x):
    """0か1かの値を、回ごとの割合（%）にする"""
    return 100.0 * np.asarray(x).mean(-1)


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3081）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(v, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    return {"low": min(v), "high": max(v), "main": now, "main_inside": bool(min(v) <= now <= max(v))}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, zorder=6)


def stay(H, o, t=GENS, k=10):
    """始めの上位 k の名のうち、t 代後も上位 k にいる名の数（回ごと）"""
    return (top_set(H[0], o, k) & top_set(H[t], o, k)).sum(1)


def fixed_total(seed, k, start):
    """毎代の人の数の合計を始めと同じにそろえる場"""
    g = np.random.default_rng([seed, k]); N = int(start.sum()); n = np.broadcast_to(start, (RUNS, NAMES)).astype(np.int64); H = [n]
    for _ in range(GENS): n = g.multinomial(N, n / N); H.append(n)
    return np.stack(H).astype(np.int32)


def case(nm, H, o, k=10):
    s = stay(H, o, k=k); f = lambda q: float(q_inv(s, q))
    return {"case": nm, **flat("stay", mean_band(s)), "q10": f(.1), "q90": f(.9), "none_pct": float(100 * (s == 0).mean()), "all_pct": float(100 * (s == k).mean()), "random": k * k / NAMES}


def start_shares(H, o):
    """20代後の上位10を、始めの人数で分けた数"""
    T = top_set(H[GENS], o); return [mean_band(T[:, w].sum(1)) for _, w in GROUPS]


def slow_mismatch(H, o, runs=200):
    """別の数え方：1回ずつ並べかえて上位10を選び、残った名の数を照らす"""
    s = stay(H, o); bad = 0
    for r in range(runs):
        a, b = (set(sorted(range(NAMES), key=lambda i: (int(H[t, r, i]), float(o[r, i])))[-10:]) for t in (0, GENS)); bad += len(a & b) != s[r]
    return {"runs": runs, "different": int(bad)}


def main():
    out = {"field_check": check_field()}; H = make_mixed(); o = make_order(); s = stay(H, o); T = top_set(H[GENS], o); q = gone_by()[-1]
    srt = np.sort(H[GENS], 1)
    out["main"] = {"stay": mean_band(s), "q10_q90": [float(q_inv(s, x)) for x in (.1, .9)], "none_pct": float(100 * (s == 0).mean()), "random": .2,
                   "gone": mean_band((H[GENS][:, :10] == 0).sum(1)), "gone_formula": float((q ** MIXED[:10]).sum()), "alive_not_top": mean_band(((H[GENS][:, :10] > 0) & ~T[:, :10]).sum(1)),
                   "tie_at_border_pct": float(100 * (srt[:, -10] == srt[:, -11]).mean()), "border_people": mean_band(srt[:, -10]), "border_q10_q90": [float(q_inv(srt[:, -10], x)) for x in (.1, .9)],
                   "start_top10_mean_people": mean_band(H[GENS][:, :10].mean(1)), "start_top10_mean": float(MIXED[:10].mean())}
    up = np.zeros(NAMES); up[:10] = .5; e = o * .4       # 並んだとき、始めの上位10をいつも上／いつも下にしたときの上と下
    A = top_set(H[GENS], e + up)[:, :10].sum(1); B = top_set(H[GENS], e + .5 - up)[:, :10].sum(1); out["tie_rule"] = {"start_top10_first": mean_band(A), "start_top10_last": mean_band(B)}
    out["distribution"] = [{"stay": k, "runs": int((s == k).sum()), "pct": float(100 * (s == k).mean())} for k in range(int(s.max()) + 1)]
    out["by_gen"] = [{"gen": t, **flat("stay", mean_band(stay(H, o, t)))} for t in range(1, GENS + 1)]
    out["by_start_group"] = [{"group": g, "names": w.stop - w.start, **flat("in_top10", b), "per_name_pct": 100 * b[0] / (w.stop - w.start)} for (g, w), b in zip(GROUPS, start_shares(H, o))]
    out["by_name"] = [{"name": i + 1, "start": int(MIXED[i]), "in_top10_pct": float(100 * T[:, i].mean()), "gone_pct": float(100 * (H[GENS][:, i] == 0).mean()), "gone_formula": float(100 * q ** MIXED[i])} for i in range(10)]
    C = [case("主な場（上位10は11〜20人）", H, o)]; stack = [("11〜20人", start_shares(H, o))]
    def gap(m):
        w = MIXED.copy(); w[:10] = m * MIXED[:10]; return w
    for m, k in ((2, 8), (5, 9), (10, 5)):
        G = make_field(NO, k, start=gap(m)); C.append(case("始めの上位10を%d倍（%d〜%d人）" % (m, gap(m)[9], gap(m)[0]), G, o)); stack.append(("%d〜%d人" % (gap(m)[9], gap(m)[0]), start_shares(G, o)))
        if m == 10: far = [mean_band(stay(G, o, t)) for t in range(1, GENS + 1)]
    del G
    C.append(case("1〜20人を25種ずつ", make_field(NO, 1, start=np.repeat(np.arange(20, 0, -1), 25)), o))
    C.append(case("伝える数の分散4", make_field(NO, 2, start=MIXED, var=4), o)); C.append(case("伝える数の平均1.05人", make_field(NO, 3, start=MIXED, mean=1.05), o)); C.append(case("毎代の合計の人数をそろえる", fixed_total(NO, 6, MIXED), o))
    C.append(case("主な場を上位20で数える", H, o, 20)); C.append(case("主な場を上位50で数える", H, o, 50)); out["cases"] = C
    out["by_gen_10times"] = [{"gen": t + 1, **flat("stay", b)} for t, b in enumerate(far)]
    out["stack"] = [{"start_top10": nm, **{g: float(b[0]) for (g, _), b in zip(GROUPS, v)}} for nm, v in stack]
    out["remake"] = []
    for sd in REMAKE:
        G, p = make_mixed(sd), make_order(sd); v = stay(G, p); out["remake"].append({"seed": sd, **flat("stay", mean_band(v)), "none_pct": float(100 * (v == 0).mean())})
    out["remake_range"] = {k: spread([r[k] for r in out["remake"]], m) for k, m in (("stay", out["main"]["stay"][0]), ("none_pct", out["main"]["none_pct"]))}
    out["other_way"] = slow_mismatch(H, o)
    (RES / "a3087_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_case.csv", C); write_csv(RES / "by_gen.csv", out["by_gen"]); write_csv(RES / "by_name.csv", out["by_name"]); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "stay": int(s[i]), "gone": int((H[GENS][i, :10] == 0).sum()), "tenth_people": int(srt[i, -10])} for i in range(RUNS)])

    # ---- 図1：代ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = range(21); a = [10] + [r["stay"] for r in out["by_gen"]]; b = [10] + [r["stay"] for r in out["by_gen_10times"]]
    ax.plot(x, b, color=ORANGE, lw=2.2, ls="--", marker="s", ms=4, label="始めの上位10が110〜200人の場"); ax.plot(x, a, color=ORANGE, lw=2.4, marker="o", ms=4, label="主な場（始めの上位10が11〜20人）"); ax.axhline(.2, color=GRAY, lw=1.6, label="でたらめに10種を選ぶとき（0.2種）")
    for t in (5, 10, 20): ax.text(t, a[t] + .45, num(a[t], 2) + "種", ha="center", fontsize=9.5)
    ax.text(20, b[20] - .85, num(b[20], 2) + "種", ha="center", fontsize=9.5)
    ax.set_xlim(0, 21); ax.set_ylim(0, 10.6); ax.set_xticks(range(0, 21, 5)); ax.set_xlabel("代（始めを0代目とする）"); ax.set_ylabel("上位10に残る名の数（種）"); ax.legend(frameon=False, fontsize=9.5, loc="center right", bbox_to_anchor=(1, .6)); ax.set_title("始めの上位10が残る数は、始めの離し方で大きく変わる")
    save(fig, "a3087_by_gen.png", SRC + "500種。ほかの490種はどちらも1〜10人。2,000回の平均")

    # ---- 図2：20代後の上位10の中身 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); x = range(4); bot = np.zeros(4)
    for (g, _), h, fc, nm in zip(GROUPS, ("", "////", "...."), (ORANGE, "white", "white"), ("始めの上位10の名", "始めが6〜10人の名（245種）", "始めが1〜5人の名（245種）")):
        v = np.array([r[g] for r in out["stack"]]); ax.bar(x, v, bottom=bot, width=.6, fc=fc, ec=ORANGE, hatch=h, lw=1.2, label=nm)
        for i in x:
            if v[i] > .45: ax.text(i, bot[i] + v[i] / 2, num(v[i], 2), ha="center", va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1.2))
        bot += v
    ax.set_xticks(x); ax.set_xticklabels([r["start_top10"] + ("\n（主な場）" if i == 0 else f"\n（{(2, 5, 10)[i - 1]}倍）") for i, r in enumerate(out["stack"])]); ax.set_xlabel("始めの上位10の人数"); ax.set_ylim(0, 13.6); ax.set_yticks(range(0, 11, 2)); ax.set_ylabel("20代後の上位10の名（種）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("20代後の上位10は、始めにどんな人数だった名か"); save(fig, "a3087_who_is_top.png", SRC + "500種、2,000回の平均。0.45種以下の数字は省いた", y=-.04)

    # ---- 図3：1回ごと ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3)); d = out["distribution"]; ax.bar([r["stay"] for r in d], [r["pct"] for r in d], width=.6, color=ORANGE, label="上位10に残った名の数")
    for r in d: ax.text(r["stay"], r["pct"] + .8, num(r["pct"]) + "%", ha="center", fontsize=10)
    ax.set_xticks([r["stay"] for r in d]); ax.set_xlabel("始めの上位10のうち、20代後も上位10にいた名の数（種）"); ax.set_ylabel("回の割合（%）"); ax.set_ylim(0, 48); ax.legend(frameon=False, fontsize=9.5); ax.set_title("主な場では、1種も残らない回が3回に1回あまり")
    save(fig, "a3087_by_run.png", SRC + "始めの上位10が11〜20人の場。2,000回")
    print(out["field_check"]["all_equal"], out["other_way"])


if __name__ == "__main__":
    main()
