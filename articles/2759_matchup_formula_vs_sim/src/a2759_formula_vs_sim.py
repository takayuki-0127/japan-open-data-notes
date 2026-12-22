"""2759 相性表から式で出した落ち着く割合と、10,000人のシミュレーションの200日の平均は何ポイント違うか（相性表）

差を、選び方の分（くり返しの落ち着いた値−式）・始まりの分（くり返しの1〜200日の平均−落ち着いた値）・ゆらぎの分（シミュレーション−くり返しの平均）に分ける。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2759
REPS = 1000
SRC = "出典：作成者が置いた架空のデータ（記事2759）"
R4 = lambda x: round_half_up(x, 4)
P = lambda v: [R4(a * 100) for a in np.ravel(v)]      # 割合→%（小数4桁）
COL = {"A": BLUE, "B": ORANGE, "C": GREEN}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def dump(out):
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def check():
    got = field_check()
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def abc(prefix, v):
    return {f"{prefix}_{t}": a for t, a in zip("ABC", v)}


W = TABLE3_ADJ
E = equilibrium(W)


def parts(label, m=M_DEF, H=H_DEF, people=N_PLAYERS, start=None, seed=NO, d0=1, days=DAYS):
    if start is None:
        start = np.full(3, people // 3); start[:people % 3] += 1
    e = eq_iter(W, m=m, H=H); it = iterate(W, m=m, H=H, start=start, days=days)["X"][0, d0 - 1:].mean(0)
    X = simulate(W, m=m, H=H, start=start, reps=REPS, seed=seed, days=days)["X"][:, d0 - 1:].mean(1); s = X.mean(0); j = int(np.argmax(np.abs(s - E)))
    return {"setting": label, **abc("sim", P(s)), **abc("eq_iter", P(e)), **abc("diff", P(s - E)), "far_type": TYPES3[j], "far_pt": P(abs(s[j] - E[j]))[0],
            **abc("choice", P(e - E)), **abc("start", P(it - e)), **abc("noise", P(s - it)), "A_q10": P(q_inv(X[:, 0], .1))[0], "A_q90": P(q_inv(X[:, 0], .9))[0]}


def main():
    fc = check(); base = parts("主な比べ（1〜200日の平均）")
    e = eq_iter(W); pe = choice_prob(W @ E); pi = choice_prob(W @ e)
    X = simulate(W, reps=REPS, seed=NO)["X"].mean(1); dm = np.abs(X - E).max(1)
    X4 = simulate(W, reps=REPS, seed=NO, start=[4000, 4000, 2000])["X"]; It4 = iterate(W, start=[4000, 4000, 2000])["X"][0]
    main_ = {"formula": P(E), "iter_mean_1_200": P(iterate(W)["X"][0].mean(0)), **{k: v for k, v in base.items() if k != "setting"},
             "runs_far_is_A": int((np.abs(X - E).argmax(1) == 0).sum()), "runs_min_far_pt": P(dm.min())[0],
             "win_at_formula": P(W @ E), "choice_at_formula": P(pe), "win_at_settled": P(W @ e), "choice_at_settled": P(pi),
             "start_at_formula_iter_day200": P(It4[-1]), "start_at_formula_sim_day200": P(X4[:, -1].mean(0)), "start_at_formula_sim_mean": P(X4.mean((0, 1)))}
    rob = [base, parts("101〜200日の平均", d0=101), parts("1〜1,000日の平均", days=1000),
           parts("選び方：0.5ポイントで2倍", H=.005), parts("選び方：2ポイントで2倍", H=.02), parts("1日に選び直す人 1%", m=.01), parts("1日に選び直す人 10%", m=.10),
           parts("遊ぶ人 1,000人", people=1000), parts("遊ぶ人 100,000人", people=100_000), parts("式の値（40・40・20%）から始める", start=np.array([4000, 4000, 2000]))]
    rob += [parts(f"乱数の種 {NO * 100 + k}", seed=NO * 100 + k) for k in range(1, 6)]
    write_csv(RES / "robust.csv", rob)
    sharp = []
    for h in (.0025, .005, .01, .02, .04):
        ee = eq_iter(W, m=.01, H=h, days=20000); late = iterate(W, m=.01, H=h, days=20000)["X"][0, -1000:]
        sharp.append({"double_pt": R4(h * 100), **abc("eq_iter", P(ee)), **abc("minus_formula", P(ee - E)), "left_wave_pt": P((late.max(0) - late.min(0)).max())[0]})
    write_csv(RES / "settled_by_sharpness.csv", sharp)
    late5 = iterate(W, H=.005, days=5000)["X"][0]
    note = {"m5_half_pt_day5000": P(late5[-1]), "m5_half_pt_left_wave_pt": P((late5[-1000:].max(0) - late5[-1000:].min(0)).max())[0]}
    write_csv(DATA / "runs_mean.csv", [{"run": k + 1, **abc("mean_1_200", P(X[k]))} for k in range(REPS)])
    dump({"no": NO, "field_check": fc, "main": main_, "robust": rob, "settled_by_sharpness": sharp, "half_pt_note": note})

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3)
    rows = [(main_["formula"], GRAY, "式の値（相性表だけで決まる）"), (P(e), ORANGE, "割合のくり返しの落ち着いた値"), ([main_[f"sim_{t}"] for t in "ABC"], BLUE, "シミュレーションの1〜200日の平均")]
    for k, (v, c, l) in enumerate(rows):
        ax.bar(x + (k - 1) * .27, v, .25, color=c, label=l)
        for i in range(3): ax.text(x[i] + (k - 1) * .27, v[i] + .6, f"{round_half_up(v[i], 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["型A", "型B", "型C"]); ax.set_ylim(0, 60); ax.set_ylabel("使われる割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("「落ち着く値」3つの比べ", loc="left"); save(fig, f"a{NO}_three_values.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, (key, c, l) in enumerate([("choice", ORANGE, "選び方の分"), ("start", LIGHT, "始まりの分"), ("noise", GRAY, "ゆらぎの分"), ("diff", BLUE, "合計（シミュレーション−式）")]):
        v = [main_[f"{key}_{t}"] for t in "ABC"]; ax.bar(x + (k - 1.5) * .21, v, .2, color=c, label=l)
        for i in range(3): ax.text(x[i] + (k - 1.5) * .21, v[i] + (.12 if v[i] >= 0 else -.12), f"{round_half_up(v[i], 2):+.2f}", ha="center", va="bottom" if v[i] >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x, ["型A", "型B", "型C"]); ax.set_ylim(-6, 5.5); ax.set_ylabel("式の値との差（ポイント）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("差の大半は、選び方の決まりから来る", loc="left"); save(fig, f"a{NO}_diff_parts.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.4)); hx = np.arange(len(sharp))
    for i, t in enumerate("ABC"):
        v = [s[f"eq_iter_{t}"] for s in sharp]; ax.plot(hx, v, marker="o", color=COL[t]); ax.text(hx[-1] + .12, v[-1], f"型{t}", color=COL[t], va="center")
    ax.axhline(40, color=GRAY, ls=":"); ax.axhline(20, color=GRAY, ls=":"); ax.text(2.75, 37.0, "式：A・B 40%", fontsize=9); ax.text(2.75, 17.5, "式：C 20%", fontsize=9)
    ax.set_xticks(hx, [f"{s['double_pt']:g}" for s in sharp]); ax.set_xlim(-.2, len(sharp) - .5); ax.set_ylim(0, 55)
    ax.set_xlabel("選ばれやすさが2倍になる勝率の差（ポイント。左ほど勝率に敏感に選ぶ）"); ax.set_ylabel("くり返しの落ち着いた値（%）")
    ax.set_title("型AとCは、勝率に敏感に選ぶほど式の値に近づく", loc="left"); save(fig, f"a{NO}_sharpness.png", SRC)
    print(json.dumps({"main": main_, "rob": rob, "sharp": sharp, "note": note}, ensure_ascii=False)); print(fc["all_equal"])


if __name__ == "__main__":
    main()
