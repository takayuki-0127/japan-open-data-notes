"""3393 1拍ごとのずれの4割を全員の平均へ直す合奏で、人数を2人から12人に増やすと、最初の音と最後の音の差は何倍に広がるのか？（合奏のそろい）

共通の場（場の種3393）を使う。場面の乱数は使わない。全員の平均に合わせるときの差は式で決まる。数えた値はその確かめ。
隣へ順に・両隣のときの差は、数えて出す。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の合奏（乱数の種 3393）"
REMAKES = (339301, 339302, 339303, 339304, 339305)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def G(z, *a, **k): return gap(play(z, *a, **k))
COUNTED = (2, 3, 4, 6, 8, 12)
RULE_ONLY = (24, 48, 100)


def others_rule(n, share):
    """自分を除いた平均に合わせるのは、全員の平均に n÷(n−1) 倍の割合で直すのと、差については同じ"""
    return gap_by_rule(n, share * n / (n - 1))


def main():
    out = checked(); z = make_noise()
    a = {n: G(z, people=n) for n in COUNTED}
    out["by_people"] = {str(n): {"rule": gap_by_rule(n), "rule_times": normal_range(n) / normal_range(2),
                                 **({"counted": mean_band(a[n]), "times": ratio_band(a[n], a[2])} if n in a else {})} for n in COUNTED + RULE_ONLY}
    out["main"] = {"gap_2": mean_band(a[2]), "gap_12": mean_band(a[12]), "times": ratio_band(a[12], a[2]), "rule_gap_2": gap_by_rule(2), "rule_gap_12": gap_by_rule(12),
                   "rule_times": gap_by_rule(12) / gap_by_rule(2), "rule_times_4_over_2": gap_by_rule(4) / gap_by_rule(2), "rule_times_100_over_12": gap_by_rule(100) / gap_by_rule(12)}
    w = {n: width(play(z, people=n)) for n in (2, 12)}
    out["one_beat_10_50_90"] = {str(n): [float(q_inv(v[FIRST:], q)) for q in (.1, .5, .9)] for n, v in w.items()}
    out["by_share"] = {str(g): {"counted_times": ratio_band(G(z, share=g), G(z, share=g, people=2)), "rule_times": gap_by_rule(12, g) / gap_by_rule(2, g)} for g in (.1, .7, 1., 1.6)}
    o = {n: G(z, "others", people=n) for n in (2, 4, 12)}
    out["others"] = {"gap": {str(n): mean_band(v) for n, v in o.items()}, "rule_gap": {str(n): others_rule(n, SHARE) for n in o}, "times": ratio_band(o[12], o[2]),
                     "rule_times_by_share": {str(g): others_rule(12, g) / others_rule(2, g) for g in (.1, .4, .7)}}
    for to in ("front", "ring"):
        p, q = G(z, to, people=2), G(z, to); out[to] = {"gap_2": mean_band(p), "gap_12": mean_band(q), "times": ratio_band(q, p)}
    out["shapes"] = {}
    for s in ("flat", "tails", "alike", "shared"):
        q = make_noise(shape=s); p, r = G(q, people=2), G(q); out["shapes"][s] = {"gap_2": mean_band(p), "gap_12": mean_band(r), "times": ratio_band(r, p)}
    q = None; out["remake"] = {}
    for s in REMAKES:
        q = make_noise(s); p, r = G(q, people=2), G(q); out["remake"][str(s)] = {"gap_2": mean_band(p), "gap_12": mean_band(r), "times": ratio_band(r, p)}
    dump(out, "a3393_main.json")
    write(RES / "by_people.csv", [{"people": n, "rule_gap": v["rule"], "rule_times": v["rule_times"], **({"gap": v["counted"][0], "gap_low": v["counted"][1], "gap_high": v["counted"][2], "times": v["times"][0], "times_low": v["times"][1], "times_high": v["times"][2]}
                                   if "counted" in v else dict.fromkeys(("gap", "gap_low", "gap_high", "times", "times_low", "times_high"), ""))} for n, v in ((int(k), v) for k, v in out["by_people"].items())])
    write(DATA / "first_run_gap.csv", [{"beat": k, "gap_2_people": float(w[2][k, 0]), "gap_12_people": float(w[12][k, 0])} for k in range(BEATS + 1)])

    # 図1：人数ごとの差
    ns = np.arange(2, 101); r1 = np.array([gap_by_rule(int(n)) for n in ns]); write(DATA / "rule_by_people.csv", [{"people": int(n), "rule_gap": float(v)} for n, v in zip(ns, r1)])
    fig, ax = plt.subplots(figsize=(9, 4.8)); ax.plot(ns, r1, color=GRAY, lw=2, label="式の値（2〜100人）", zorder=1)
    ax.plot(COUNTED, [a[n].mean() for n in COUNTED], "o", color=BLUE, ms=8, label="数えた値（2〜12人）", zorder=3)
    for n, dx, dy in ((2, 2, -3.2), (12, 2, -4)): ax.text(n + dx, a[n].mean() + dy, f"{n}人：{t(a[n].mean())}ミリ秒", fontsize=10.5)
    ax.text(100, r1[-1] + 1.5, f"100人：{t(r1[-1])}ミリ秒（式）", ha="right", fontsize=10.5)
    ax.set(xlim=(0, 103), ylim=(0, 72), xlabel="合奏の人数", ylabel="最初と最後の音の差（ミリ秒）"); ax.set_xticks([2, 12, 24, 48, 100]); ax.legend(frameon=False, loc="lower right")
    ax.set_title("人数が6倍でも、差は約2.9倍。増え方は人数が多いほど小さい"); save(fig, "a3393_by_people.png", SRC + "。全員の平均へ4割直す。101〜300拍の平均、4,000回")

    # 図2：合わせる相手ごとの、12人は2人の何倍か
    rows = [("全員の平均\n（自分も入れる）", out["main"]["times"], BLUE), ("自分を除いた\n平均", out["others"]["times"], PURPLE), ("両隣の2人", out["ring"]["times"], GREEN), ("隣の1人へ\n順に", out["front"]["times"], ORANGE)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (nm, v, c) in enumerate(rows):
        ax.bar(i, v[0], width=.55, color=c); ax.vlines(i, v[1], v[2], color=INK, lw=1.4); ax.text(i, v[2] + .1, t(v[0], 2) + "倍", ha="center", fontsize=11.5)
    ax.set_xticks(range(4), [r[0] for r in rows]); ax.set(ylim=(0, 6.2), ylabel="12人の差は、2人の差の何倍か", xlabel="合わせる相手")
    ax.set_title("何倍に広がるかは、だれの音に合わせるかで変わる"); save(fig, "a3393_by_partner.png", SRC + "。直す割合は4割。4,000回。棒の先の細い線は95%の幅（短いので、ほとんど見えない）", y=-.04)

    # 図3：1回目の60拍
    k = np.arange(101, 161); fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(k, w[12][k, 0], color=BLUE, lw=2, label="12人"); ax.plot(k, w[2][k, 0], color=BLUE, lw=1.8, ls=":", label="2人（1人目と2人目だけ）")
    ax.set(xlim=(100, 161), ylim=(0, 92), xlabel="拍", ylabel="最初と最後の音の差（ミリ秒）"); ax.legend(frameon=False, ncol=2, loc="upper right"); ax.set_title("差は1拍ごとに大きく振れる。平均だけでは1拍の差は分からない")
    save(fig, "a3393_first_run.png", SRC + "。1回目の101〜160拍。全員の平均へ4割直す")


if __name__ == "__main__":
    main()
