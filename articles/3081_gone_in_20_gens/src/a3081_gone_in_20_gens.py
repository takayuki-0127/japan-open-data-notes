"""3081 1人が平均1人に名を伝えるとき、始めに1人・5人・20人いた名が20代のうちに途絶える割合は、それぞれ何%なのか？（名の残り方）

共通の場（場の種3081）の架空の名500種を20代伝え、途絶えた名の割合を始めの人数ごとに数えて、式の値と並べる。
"""
import json
from common import *

NO = 3081
REMAKE = [NO * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空のデータ（記事3081）。"
FIELD_K = {1: 3, 5: 0, 20: 4}             # 始めの人数ごとの乱数の並び


def num(x, nd):
    """四捨五入して、桁をそろえた文字にする"""
    return f"{round_half_up(x, nd):.{nd}f}"


def flat(k, b):
    return {k: b[0], k + "_lo": b[1], k + "_hi": b[2]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows: f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3081）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def remake_range(rows, main):
    """作り直した場の、いちばん小さい値と大きい値。主な場の値がその中にあるか"""
    return {k: {"low": min(r[k] for r in rows), "high": max(r[k] for r in rows), "main": m, "main_inside": bool(min(r[k] for r in rows) <= m <= max(r[k] for r in rows))} for k, m in main.items()}


def swing(v):
    """1回ごとの振れ（10%点と90%点）"""
    return {"q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def bands(ax, xs, rows, k):
    """95%の幅の細い縦線"""
    for x, r in zip(xs, rows): ax.plot([x, x], [r[k + "_lo"], r[k + "_hi"]], color=INK, lw=1.2, zorder=6)


def fixed_total(seed, k, start=START, gens=GENS, runs=RUNS):
    """毎代の人の数の合計を始めと同じにそろえる：次の代の人が、前の代の人からでたらめに名をもらう"""
    g = np.random.default_rng([seed, k]); n = np.full((runs, NAMES), start, np.int64); N = int(n[0].sum())
    for t in range(gens): n = g.multinomial(N, n / N)
    return n


def gone_pct(n):
    """途絶えた名の割合（%、回ごと）"""
    return 100 - 100 * count_kinds(n) / n.shape[-1]


def formula(a, t=GENS, **kw):
    """式：a 人で始まった名が t 代のうちに途絶える割合（%）"""
    return float(100 * gone_by(t, **kw)[-1] ** a)


def one_by_one(a, runs=60):
    """別の作り：1人ずつ伝える数を引く。返り値は回ごとの途絶えた割合（%）"""
    g = np.random.default_rng([NO, 50, a]); r = []
    for _ in range(runs):
        people = np.repeat(np.arange(NAMES), a)
        for t in range(GENS): people = np.repeat(people, g.poisson(1, len(people)))
        r.append(100 - 100 * len(set(people.tolist())) / NAMES)
    return np.array(r)


def main():
    out = {"field_check": check_field(), "main": [], "by_gens": [], "settings": [], "fixed_total": [], "one_by_one": []}; runs = {}
    for a in (1, 5, 20):
        H = make_field(FIELD_SEED, FIELD_K[a], start=a); v = runs[a] = gone_pct(H[GENS])
        out["main"].append({"start": a, **flat("gone", mean_band(v)), "formula": formula(a), **swing(v), "dead_names": int(round(v.sum() * NAMES / 100)), "all_names": RUNS * NAMES})
        out["by_gens"] += [{"start": a, "gens": t, "field": "主な場", **flat("gone", mean_band(gone_pct(H[t]))), "formula": formula(a, t)} for t in (1, 5, 10, 20)]
        del H
    for i, a in enumerate((1, 5, 20)):            # 50代まで伸ばした場
        H = make_field(NO, 40 + i, start=a, gens=50)
        out["by_gens"] += [{"start": a, "gens": t, "field": "50代まで伸ばした場", **flat("gone", mean_band(gone_pct(H[t]))), "formula": formula(a, t)} for t in (30, 50)]
        del H
    out["by_gens"].sort(key=lambda r: (r["start"], r["gens"]))
    out["formula_other_starts"] = [{"start": a, **{f"gens_{t}": formula(a, t) for t in (5, 10, 20, 30, 50)}} for a in (1, 2, 5, 10, 20)]
    out["half_start"] = float(np.log(.5) / np.log(gone_by()[-1])); out["formula_7_8"] = [formula(7), formula(8)]
    out["divided_by_start"] = {"5": formula(1) / 5, "20": formula(1) / 20}      # 1人の割合を人数で割った、誤った見込み
    for nm, kw, k in (("分散1（主な場と同じ）", {}, None), ("分散2", {"var": 2}, None), ("分散4", {"var": 4}, 43), ("分散8", {"var": 8}, None), ("平均0.95人", {"mean": .95}, None), ("平均1.05人", {"mean": 1.05}, 46)):
        for i, a in enumerate((1, 5, 20)):
            r = {"setting": nm, "start": a, "formula": formula(a, **kw)}; c = {"gone": "", "gone_lo": "", "gone_hi": ""}
            if not kw: c = {q: out["main"][i][q] for q in c}
            elif k: c = flat("gone", mean_band(gone_pct(make_field(NO, k + i, start=a, **kw)[GENS])))
            out["settings"].append({**r, **c})
    for a in (1, 5, 20):
        out["fixed_total"].append({"start": a, **flat("gone", mean_band(gone_pct(fixed_total(NO, 10 + a, a))))})
        out["one_by_one"].append({"start": a, "runs": 60, **flat("gone", mean_band(one_by_one(a)))})
    out["remake"] = [{"seed": s, **{k: x for a in (1, 5, 20) for k, x in flat(f"gone{a}", mean_band(gone_pct(make_field(s, FIELD_K[a], start=a)[GENS]))).items()}} for s in REMAKE]
    out["remake_range"] = remake_range(out["remake"], {f"gone{r['start']}": r["gone"] for r in out["main"]})
    (RES / "a3081_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("by_gens", "settings", "remake"): write_csv(RES / f"{k}.csv", out[k])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, **{f"gone_names_start{a}": int(round(runs[a][i] * NAMES / 100)) for a in (1, 5, 20)}} for i in range(RUNS)])

    # ---- 図1：始めの人数ごとの途絶える割合 ----
    hollow = dict(color="white", ec=BLUE, lw=2)
    fig, ax = plt.subplots(figsize=(8, 4.5)); M = out["main"]; ax.bar(range(3), [r["gone"] for r in M], width=.55, label="数えた値", **hollow); bands(ax, range(3), M, "gone")
    ax.plot([i + .36 for i in range(3)], [r["formula"] for r in M], "D", color=GRAY, ms=7, label="式の値")
    for i, r in enumerate(M): ax.text(i, r["gone"] + 2, num(r["gone"], 1) + "%", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"始め{r['start']}人" for r in M]); ax.set_ylim(0, 105); ax.set_ylabel("20代のうちに途絶えた名の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_title("始めの人数が多いほど途絶えにくいが、20人いても0にはならない")
    save(fig, "a3081_by_start.png", SRC + "1人が伝える数は平均1人・分散1。細い縦線は95%の幅")

    # ---- 図2：代の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for a, ls, mk in ((1, ":", "^"), (5, "-", "o"), (20, "--", "s")):
        q = 100 * gone_by(50) ** a; r = [x for x in out["by_gens"] if x["start"] == a and x["gens"] > 1]
        ax.plot(range(51), q, color=GRAY, ls=ls, lw=1.8, label=f"始め{a}人（式）", zorder=1); ax.plot([x["gens"] for x in r], [x["gone"] for x in r], mk, mfc="white", mec=BLUE, mew=1.8, ms=8, label=f"始め{a}人（数えた値）", zorder=3, clip_on=False)
        ax.text(51.5, r[-1]["gone"], num(r[-1]["gone"], 1) + "%", va="center", fontsize=10)
    ax.axvline(20, color=INK, ls=":", lw=1); ax.text(20.5, 3, "20代", fontsize=10); ax.set_xlim(0, 57); ax.set_ylim(0, 105); ax.set_xticks(range(0, 51, 10)); ax.set_xlabel("代の数"); ax.set_ylabel("途絶えた名の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3); ax.set_title("代を重ねると、始めに20人いた名も途絶えていく")
    save(fig, "a3081_by_gens.png", SRC + "30代・50代の点は、別に50代まで伝えた場で数えた", y=-.12)

    # ---- 図3：伝える数の置き方 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(1, 31)
    for nm, kw, ls, mk in (("分散4", {"var": 4}, "--", "s"), ("平均1人・分散1（主な場）", {}, "-", "o"), ("平均1.05人", {"mean": 1.05}, ":", "^")):
        ax.plot(x, [formula(a, **kw) for a in x], color=GRAY, ls=ls, lw=1.8, zorder=1, label=f"{nm}（式）")
        r = out["main"] if "主" in nm else [z for z in out["settings"] if z["setting"] == nm]; ax.plot([z["start"] for z in r], [z["gone"] for z in r], mk, mfc="white", mec=BLUE, mew=1.8, ms=8, zorder=3, label=f"{nm}（数えた値）")
        ax.text(20.7, r[-1]["gone"] + 2.2, num(r[-1]["gone"], 1) + "%", fontsize=10)
    ax.axhline(50, color=INK, ls=":", lw=1); ax.text(30.3, 50, "半分", va="center", fontsize=10); ax.set_xlim(0, 30); ax.set_ylim(0, 105); ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.set_xlabel("始めの人数（人）"); ax.set_ylabel("20代のうちに途絶えた名の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3); ax.set_title("伝える数のばらつきと平均で、途絶える割合は大きく変わる")
    save(fig, "a3081_by_setting.png", SRC + "分散は1人が伝える数のばらつき。大きいほど、伝える数が人ごとに偏る", y=-.12)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
