"""3050 近くの組どうしから親が決まる集まりでは、でたらめに決まる集まりより、10代前の先祖の人数は何割少ないか（先祖の数）

1,000人を10人ずつ100組に分けて輪に並べ、親1人ごとに、近くの組を1つ選んでその中からでたらめに選ぶ。
近さの段（両どなり1つまで・3つまで・10まで）ごとに、1人の先祖の数を代ごとに1,000回数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (trace_all, mean_band, boot_band, rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, BLUE, INK)

NO = 3050
SRC = "出典：作成者が置いた架空のデータ（記事3050）。"
GENS = 15
NEAR = (("near1", "両どなり1つまで", (100, 1)), ("near3", "両どなり3つまで", (100, 3)), ("near10", "両どなり10まで", (100, 10)))
OTHER = (("size5", "5人の組200・両どなり1つまで", (200, 1)), ("size20", "20人の組50・両どなり1つまで", (50, 1)),
         ("own90", "10人の組・自分の組9割、ほかの組1割", (100, .1)), ("own99", "10人の組・自分の組99%、ほかの組1%", (100, .01)))
REMAKE = (304501, 304502, 304503, 304504, 304505)              # 場を作り直すときの種（親も組も引き直す）


def num(v, nd):
    return f"{round_half_up(v, nd):.{nd}f}"


def flat(name, b):
    """［値, 幅の下, 幅の上］を csv の3列に広げる"""
    return {name: b[0], name + "_lo": b[1], name + "_hi": b[2]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(rows[0]) + "\n")
        for r in rows:
            h.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")


def less(x, y):
    """x が y より何%少ないか"""
    return 100 * (1 - x / y)


def near(x, seed=FIELD_SEED, extra=NO, gens=GENS):
    """代ごとの、1人の先祖の数（いまの1,000人の平均）［代×回］"""
    return trace_all(1000, seed, gens=gens, how="block", x=x, extra=extra)["mean"]


def reach(x, t):
    """両どなり w まで選べるとき、t 代前までに行ける組の人数の上限（作りどおり）"""
    m, w = x
    return min(m, 2 * w * t + 1) * (1000 // m)


def draw(out):
    """図3枚。数字は全部 out（results の json と同じ中身）から取る"""
    C = {c["key"]: c for c in out["cases"]}
    # ---- 図1：近さの段と10代前の先祖の数 ----
    rows = [("でたらめ\n（どの組からも）", out["even"]["gen10"], None)] + [(f"両どなり\n{n}まで", C[k]["gen10"], C[k]["less_pct"][0]) for n, k in (("10", "near10"), ("3つ", "near3"), ("1つ", "near1"))]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (nm, b, p) in enumerate(rows):
        ax.bar(i, b[0], width=.62, **(dict(color=BLUE) if p is not None else dict(color="white", edgecolor=BLUE, hatch="//")), label="近くの組から選ぶ" if i == 1 else "でたらめに選ぶ（比べる場）" if i == 0 else None)
        ax.plot([i, i], b[1:], color=INK, lw=1.6); ax.text(i, b[0] + 12, num(b[0], 1) + "人" + ("" if p is None else f"\n（{num(p, 1)}%少ない）"), ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 580); ax.set_xlabel("親を選ぶ組の広さ（右ほど近くだけ）"); ax.set_ylabel("10代前の先祖の数（人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("少なくなる割合は、近さの置き方で約8割から約2割まで動く")
    save(fig, "a3050_by_nearness.png", SRC + "1,000人・10人の組100。95%の幅は線の太さほどなので、棒の上の端に重なって見える", y=-.04)

    # ---- 図2：代ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.7)); x = range(1, GENS + 1)
    for k, nm, ls, mk, mf in (("even", "でたらめ", "-", "o", "white"), ("near10", "両どなり10まで", "-", "o", BLUE), ("near3", "両どなり3つまで", "--", "s", BLUE), ("near1", "両どなり1つまで", ":", "^", BLUE)):
        v = out["even"]["by_gen"] if k == "even" else C[k]["by_gen"]; ax.plot(x, v, color=BLUE, ls=ls, marker=mk, mfc=mf, ms=6, label=nm)
        ax.text(15.25, v[-1] + (14 if k == "even" else -14 if k == "near10" else 0), num(v[-1], 0), va="center", fontsize=10)
    ax.axvline(10, color=INK, ls=":", lw=1); ax.set_xticks(range(1, 16)); ax.set_xlim(.5, 16.2); ax.set_ylim(0, 860); ax.set_xlabel("何代前か"); ax.set_ylabel("1人の先祖の数（人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("両どなり10までの場は15代前でほぼ追いつき、1つまでの場は離れたまま")
    save(fig, "a3050_by_generation.png", SRC + "1,000回の平均。点線の縦線は10代前")

    # ---- 図3：置き方ごとの、少なくなる割合 ----
    order = ("near10", "near3", "near1", "size20", "size5", "own90", "own99"); fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, k in enumerate(order):
        p = C[k]["less_pct"]; ax.barh(i, p[0], color=BLUE, height=.6, label="先祖の少なさ（でたらめの場が0%）" if i == 0 else None); ax.plot(p[1:], [i, i], color=INK, lw=1.6); ax.text(p[0] + 1.2, i, num(p[0], 1) + "%", va="center", fontsize=10)
    ax.set_yticks(range(7)); ax.set_yticklabels(["10人の組・" + C[k]["name"] if k.startswith("near") else C[k]["name"] for k in order], fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, 110); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("でたらめに選ぶ集まりより何%少ないか（10代前）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("先祖の少なさは、組の大きさや、遠い組から選ぶ割合でも変わる")
    save(fig, "a3050_other_settings.png", SRC + "1,000人。どの置き方も1,000回の平均どうしを割った")


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    base = trace_all(1000, gens=GENS)["mean"]; M = {k: near(x) for k, _, x in NEAR + OTHER}
    out["even"] = {"gen10": mean_band(base[9]), "by_gen": [float(v.mean()) for v in base]}
    out["cases"] = [{"key": k, "name": nm, "gen10": mean_band(M[k][9]), "less_pct": boot_band(less, M[k][9], base[9]), "times_even": float(M[k][9].mean() / base[9].mean()),
                     "reach_limit_gen10": reach(x, 10) if isinstance(x[1], int) else None,
                     "by_gen": [float(v.mean()) for v in M[k]], "less_by_gen_pct": [float(less(a.mean(), b.mean())) for a, b in zip(M[k], base)]} for k, nm, x in NEAR + OTHER]
    out["runs_fewer_than_even_pct"] = {k: float(100 * (M[k][9] < base[9]).mean()) for k in M}
    out["remake"] = []
    for s in REMAKE:
        b = trace_all(1000, s, gens=10)["mean"][9]; r = {"seed": s, "even": float(b.mean())}
        for k, _, x in NEAR:
            v = near(x, s, s, 10)[9]; r[k] = float(v.mean()); r[k + "_less_pct"] = less(v.mean(), b.mean()).item()
        out["remake"].append(r)
    C = {c["key"]: c for c in out["cases"]}
    out["remake_range"] = {k: {"low": min(v), "high": max(v), "main": C[k]["less_pct"][0], "main_inside": min(v) <= C[k]["less_pct"][0] <= max(v)} for k, v in ((k, [r[k + "_less_pct"] for r in out["remake"]]) for k, _, _ in NEAR)}

    (RES / "a3050_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_case.csv", [{"case": c["name"].replace("、", "・"), **flat("gen10", c["gen10"]), **flat("less_pct", c["less_pct"])} for c in out["cases"]])
    write_csv(RES / "by_generation.csv", [{"generation": t + 1, "even": out["even"]["by_gen"][t], **{c["key"]: c["by_gen"][t] for c in out["cases"]}} for t in range(GENS)])
    write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "even": float(base[9][i]), **{k: float(M[k][9][i]) for k in M}} for i in range(base.shape[1])])
    draw(out)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
