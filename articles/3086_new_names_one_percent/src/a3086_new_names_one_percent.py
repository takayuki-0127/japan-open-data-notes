"""3086 代ごとに人の1%が新しい名を始めると、20代後の名の種類は何種類多く、始めからの名は何種類か（名の残り方）

種類の数の平均は式で決まる。1回ごとの振れ、上位10に集まる割合、1人だけの名の割合は数えて出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pass_on, count_kinds, top_share, gone_by, mean_band, boot_band, q_inv, round_half_up, field_check, rounded,
                    save, FIELD_EXPECTED, RUNS, NAMES, START, GENS, DATA, RES, BLUE, ORANGE, GRAY, GREEN, INK)

NO = 3086
SRC = "出典：作成者が置いた架空のデータ（記事3086）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種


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


def newborn(seed, k, share=.01, var=None):
    """伝わったあとの人ごとに share の割合で前の名を抜け、1人で新しい名を始める。0〜499番が始めからの名。
    返り値：最後の代の人数［回×名］、最後の代に始まった名の数、代ごとの（始めからの名の数, 新しい名の数）"""
    g = np.random.default_rng([seed, k]); n = np.full((RUNS, NAMES), START, np.int64); tr = []
    for _ in range(GENS):
        n = pass_on(g, n, 1.0, var); go = g.binomial(n, share); n -= go; m = go.sum(1)
        n = np.concatenate([n, (np.arange(m.max()) < m[:, None]).astype(np.int64)], 1)
        n = np.concatenate([n[:, :NAMES], -np.sort(-n[:, NAMES:], 1)], 1); n = n[:, :NAMES + int((n[:, NAMES:] > 0).sum(1).max())]
        tr.append((count_kinds(n[:, :NAMES]), count_kinds(n[:, NAMES:])))
    return n, m, tr


def formula(share, gens=GENS, var=None):
    """式：gens 代後の（始めからの名, 新しい名）の数の平均。
    抜けたあとに同じ名を受けつぐ人の平均は 1−share 人。新しい名は毎代 2,500×share 種ずつ、1人で始まる"""
    m = 1 - share; q = gone_by(gens, m, None if var is None else m + m ** 2 * (var - 1))
    return float(NAMES * (1 - q[-1] ** START)), float(NAMES * START * share * (1 - q[:gens]).sum())


def share_for_500():
    """式：20代後の種類の合計が、始めの500種と同じになる割合"""
    lo, hi = .01, .05
    for _ in range(60):
        c = (lo + hi) / 2; lo, hi = (c, hi) if sum(formula(c)) < NAMES else (lo, c)
    return 100 * hi


def one_by_one(share=.01, runs=100):
    """別の作り：1人ずつ、伝える数を引き、抜けるかどうかを引く"""
    g = np.random.default_rng([NO, 90]); a, b = [], []
    for _ in range(runs):
        p = np.repeat(np.arange(NAMES), START).tolist(); top = NAMES
        for _ in range(GENS):
            q = []
            for x, c in zip(p, g.poisson(1, len(p)).tolist()): q += [x] * c
            for i, u in enumerate(g.random(len(q)).tolist()):
                if u < share: q[i] = top; top += 1
            p = q
        s = set(p); a.append(sum(x < NAMES for x in s)); b.append(len(s) - a[-1])
    return {"runs": runs, "from_start": mean_band(a), "new": mean_band(b)}


def main():
    out = {"field_check": check_field()}; H = make_field(); K0 = np.array([count_kinds(h) for h in H]); base = K0[-1]; s0 = top_share(H[-1]); del H
    f0 = float(NAMES * (1 - gone_by()[-1] ** START)); rows = [{"share_pct": 0.0, **flat("all", mean_band(base)), **flat("more", (0.0, 0.0, 0.0)), **flat("from_start", mean_band(base)), **flat("new", (0.0, 0.0, 0.0)), "from_start_formula": f0, "new_formula": 0.0, **flat("top10", mean_band(s0)), **flat("top10_less", (0.0, 0.0, 0.0)), **flat("new_people_pct", (0.0, 0.0, 0.0)), "over500_pct": 0.0}]
    for k, p in ((1, .001), (2, .005), (0, .01), (3, .02), (4, .05)):
        n, m, tr = newborn(NO, k, p); a, c = count_kinds(n), count_kinds(n[:, :NAMES]); f = formula(p)
        rows.append({"share_pct": 100 * p, **flat("all", mean_band(a)), **flat("more", mean_band(a - base)), **flat("from_start", mean_band(c)), **flat("new", mean_band(a - c)), "from_start_formula": f[0], "new_formula": f[1], **flat("top10", mean_band(top_share(n))), **flat("top10_less", mean_band(s0 - top_share(n))),
                     **flat("new_people_pct", mean_band(100 * n[:, NAMES:].sum(1) / n.sum(1))), "over500_pct": float(100 * (a > 500).mean())})
        if p == .01:
            w = a - c; one = (n[:, NAMES:] == 1).sum(1); s1 = top_share(n)
            j = np.argpartition(n + np.random.default_rng([NO, 50]).random(n.shape), -10, axis=1)[:, -10:]; T = (j >= NAMES).sum(1)
            out["main"] = {"all": mean_band(a), "none": mean_band(base), "more": mean_band(a - base), "from_start": mean_band(c), "from_start_less": mean_band(base - c), "new": mean_band(w), "all_q10_q90": [float(q_inv(a, q)) for q in (.1, .9)], "none_q10_q90": [float(q_inv(base, q)) for q in (.1, .9)],
                           "formula": {"none": f0, "from_start": f[0], "new": f[1], "all": sum(f), "more": sum(f) - f0, "from_start_less": f0 - f[0]}, "started_total": float(NAMES * START * p * GENS), "new_in_last_gen": mean_band(m), "one_person_share_of_new": mean_band(100 * one / w),
                           "new_people_pct": mean_band(100 * n[:, NAMES:].sum(1) / n.sum(1)), "people": mean_band(n.sum(1)), "top10": mean_band(s1), "top10_none": mean_band(s0), "top10_less": mean_band(s0 - s1), "new_names_in_top10": mean_band(T)}
            out["by_gen"] = [{"gen": t, "none": float(K0[t].mean()), "from_start": float(tr[t - 1][0].mean()), "new": float(tr[t - 1][1].mean()), "all": float((tr[t - 1][0] + tr[t - 1][1]).mean()), "none_formula": float(NAMES * (1 - gone_by(t)[-1] ** START)), "from_start_formula": formula(p, t)[0], "new_formula": formula(p, t)[1]} for t in range(1, GENS + 1)]
            runs = [{"run": i + 1, "all": int(a[i]), "from_start": int(c[i]), "new": int(w[i]), "none": int(base[i])} for i in range(RUNS)]
        del n
    out["by_share"] = rows; out["share_for_500_formula_pct"] = share_for_500()
    out["long_formula"] = [{"gen": t, "none": float(NAMES * (1 - gone_by(t)[-1] ** START)), "from_start": formula(.01, t)[0], "new": formula(.01, t)[1]} for t in (20, 50, 100)]
    n, m, _ = newborn(NO, 5, .01, var=4); a, c = count_kinds(n), count_kinds(n[:, :NAMES]); b = count_kinds(make_field(NO, 6, var=4)[-1]); f = formula(.01, var=4)
    out["var4"] = {"none": mean_band(b), "none_formula": float(NAMES * (1 - gone_by(20, 1, 4)[-1] ** START)), "all": mean_band(a), "more": mean_band(a - b), "from_start": mean_band(c), "new": mean_band(a - c), "from_start_formula": f[0], "new_formula": f[1]}
    out["remake"] = []
    for sd in REMAKE:
        b = count_kinds(make_field(sd)[-1]); n, _, _ = newborn(sd, 1); a, c = count_kinds(n), count_kinds(n[:, :NAMES])
        out["remake"].append({"seed": sd, **flat("all", mean_band(a)), **flat("more", mean_band(a - b)), **flat("from_start", mean_band(c)), **flat("top10", mean_band(top_share(n)))})
    out["remake_range"] = {k: spread([r[k] for r in out["remake"]], out["main"][k][0]) for k in ("all", "more", "from_start", "top10")}
    out["other_way"] = one_by_one()
    (RES / "a3086_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_share.csv", rows); write_csv(RES / "by_gen.csv", out["by_gen"]); write_csv(RES / "remake.csv", out["remake"]); write_csv(DATA / "by_run.csv", runs); write_csv(DATA / "long_formula.csv", out["long_formula"])

    # ---- 図1：代ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); G = [out["by_gen"][t - 1] for t in (5, 10, 15, 20)]; x = np.arange(4)
    ax.bar(x - .2, [r["none"] for r in G], width=.36, color=BLUE, label="残る名（左：新しい名なし、右：うち始めからの名）"); ax.bar(x + .2, [r["from_start"] for r in G], width=.36, color=BLUE)
    ax.bar(x + .2, [r["new"] for r in G], bottom=[r["from_start"] for r in G], width=.36, color=GREEN, label="途中で始まった新しい名")
    for i, r in enumerate(G):
        ax.text(i - .2, r["none"] + 8, num(r["none"]), ha="center", fontsize=9.5); ax.text(i + .2, r["all"] + 8, num(r["all"]), ha="center", fontsize=9.5); ax.text(i + .2, r["from_start"] / 2, num(r["from_start"]), ha="center", va="center", color="white", fontsize=9.5); ax.text(i + .2, r["from_start"] + r["new"] / 2, num(r["new"]), ha="center", va="center", color="white", fontsize=9.5)
    ax.axhline(500, color=INK, ls=":", lw=1.2, label="始めの500種"); ax.set_xticks(x); ax.set_xticklabels([f"{t}代後\nなし　　1%" for t in (5, 10, 15, 20)]); ax.set_ylim(0, 690); ax.set_ylabel("名の種類（種）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("新しい名で種類は多く見えるが、始めからの名は減り続ける")
    save(fig, "a3086_by_gen.png", SRC + "始めは500種・5人ずつ。右の棒は代ごとに人の1%が新しい名を始める場。2,000回の平均", y=-.04)

    # ---- 図2：割合ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); x = range(6)
    ax.bar(x, [r["from_start"] for r in rows], width=.6, color=BLUE, label="始めからの名"); ax.bar(x, [r["new"] for r in rows], bottom=[r["from_start"] for r in rows], width=.6, color=GREEN, label="途中で始まった新しい名"); bands(ax, x, [[r["all"], r["all_lo"], r["all_hi"]] for r in rows])
    for i, r in enumerate(rows): ax.text(i, r["all"] + 10, num(r["all"]), ha="center", fontsize=10); ax.text(i, r["from_start"] / 2, num(r["from_start"]), ha="center", va="center", color="white", fontsize=9.5)
    ax.axhline(500, color=INK, ls=":", lw=1.2, label="始めの500種"); ax.set_xticks(x); ax.set_xticklabels(["なし", "0.1%", "0.5%", "1%", "2%", "5%"]); ax.set_xlabel("代ごとに新しい名を始める人の割合"); ax.set_ylim(0, 760); ax.set_ylabel("20代後の名の種類（種）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("割合を上げるほど種類は増え、始めからの名は減る")
    save(fig, "a3086_by_share.png", SRC + "始めは500種・5人ずつ。2,000回の平均、細い縦線は合計の95%の幅")

    # ---- 図3：上位10 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.bar(0, rows[0]["top10"], width=.6, color=ORANGE, label="新しい名のない場"); ax.bar(range(1, 6), [r["top10"] for r in rows[1:]], width=.6, fc="white", ec=ORANGE, hatch="////", lw=1.2, label="新しい名が始まる場"); bands(ax, x, [[r["top10"], r["top10_lo"], r["top10_hi"]] for r in rows])
    for i, r in enumerate(rows): ax.text(i, r["top10"] + .5, num(r["top10"]) + "%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["なし", "0.1%", "0.5%", "1%", "2%", "5%"]); ax.set_xlabel("代ごとに新しい名を始める人の割合"); ax.set_ylim(0, 27); ax.set_ylabel("20代後の上位10の名に集まる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("新しい名が多く始まる場ほど、上位10には集まりにくい")
    save(fig, "a3086_top10.png", SRC + "始めは500種・5人ずつ。2,000回の平均、細い縦線は95%の幅")
    print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
