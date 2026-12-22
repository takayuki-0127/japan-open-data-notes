"""2760 好みで移らない人（選び直さない人）が3割いると、使われる割合の波の幅は何割縮み、落ち着く割合はどれだけ動くか（相性表）
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2760
REPS = 1000
SRC = "出典：作成者が置いた架空のデータ（記事2760）"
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


def split(n):
    b = np.full(3, n // 3, np.int64); b[:n % 3] += 1
    return b


def run(label, fixed, m=M_DEF, H=H_DEF, seed=NO, start=None):
    fx = np.asarray(fixed, np.int64); st = split(N_PLAYERS - int(fx.sum())) if start is None else start
    X = simulate(W, m=m, H=H, reps=REPS, seed=seed, fixed=fx, start=st)["X"]; e = eq_iter(W, m=m, H=H, fixed=fx, start=st)
    fm = np.maximum(np.round(e * N_PLAYERS).astype(np.int64) - fx, 0); fm[0] += N_PLAYERS - fx.sum() - fm.sum()
    F = simulate(W, m=m, H=H, reps=REPS, seed=seed, fixed=fx, start=fm)["X"]
    ww = wave_width(X)
    r = {"setting": label, "fixed_pct": R4(fx.sum() / N_PLAYERS * 100), "m_pct": R4(m * 100), "width_pt": P(ww.mean())[0], **abc("width", P(ww.mean(0))),
         "width_q10": P(q_inv(ww.mean(1), .1))[0], "width_q90": P(q_inv(ww.mean(1), .9))[0], "sd_pt": P(X[:, 100:].std(1).mean())[0],
         "iter_width_pt": P(wave_width(iterate(W, m=m, H=H, fixed=fx, start=st)["X"]).mean())[0], "settled_start_width_pt": P(wave_width(F).mean())[0],
         **abc("sim", P(X[:, 100:].mean((0, 1)))), **abc("eq_iter", P(e)), "formula_reachable": bool((E * N_PLAYERS >= fx - 1e-6).all())}
    r["_raw"] = ww.mean(); p = (e * N_PLAYERS - fx) / (N_PLAYERS - fx.sum())
    r.update({**abc("choosers", P(p)), **abc("win_settled", P(W @ e))})
    return r, X


def main():
    fc = check(); NOFIX = [0, 0, 0]; F30 = [1000, 1000, 1000]
    r0, X0 = run("いない（全員が選び直す側）", NOFIX); r3, X3 = run("3割（型ごとに1,000人）", F30)
    shr = lambda a, b: R4((1 - a["_raw"] / b["_raw"]) * 100)
    main_ = {"formula": P(E), "none": r0, "loyal30": r3, "width_shrink_pct": R4((1 - wave_width(X3).mean() / wave_width(X0).mean()) * 100),
             "sd_shrink_pct": R4((1 - X3[:, 100:].std(1).mean() / X0[:, 100:].std(1).mean()) * 100),
             **abc("move", P(X3[:, 100:].mean((0, 1)) - X0[:, 100:].mean((0, 1)))),
             **abc("move_iter", P(eq_iter(W, fixed=F30, start=split(7000)) - eq_iter(W)))}
    for i, t in enumerate("ABC"):
        main_[f"shrink_{t}"] = R4((1 - wave_width(X3).mean(0)[i] / wave_width(X0).mean(0)[i]) * 100)
    rob = [r0, r3, run("1割（334・333・333人）", split(1000))[0], run("5割（1,667・1,667・1,666人）", split(5000))[0],
           run("3割が全部 型A", [3000, 0, 0])[0], run("3割が全部 型B", [0, 3000, 0])[0], run("3割が全部 型C", [0, 0, 3000])[0]]
    for r in rob: r["width_shrink_pct"] = shr(r, r0)
    a, b = run("1日10%・いない", NOFIX, m=.10)[0], run("1日10%・3割", F30, m=.10)[0]
    a["width_shrink_pct"], b["width_shrink_pct"] = 0.0, shr(b, a)
    c = run("いない・1日3.5%（選び直す人数を3割のときとそろえる）", NOFIX, m=.035)[0]; c["width_shrink_pct"] = shr(c, r0)
    rob += [a, b, c]
    for r in rob: del r["_raw"]
    write_csv(RES / "robust.csv", rob)
    seeds = []
    for k in range(1, 6):
        s0, s3 = run("", NOFIX, seed=NO * 100 + k)[0], run("", F30, seed=NO * 100 + k)[0]
        seeds.append({"seed": NO * 100 + k, "width0": s0["width_pt"], "width30": s3["width_pt"], "width_shrink_pct": shr(s3, s0), "move_A": R4(s3["sim_A"] - s0["sim_A"])})
    write_csv(RES / "seeds.csv", seeds)
    w0, w3 = wave_width(X0).mean(1), wave_width(X3).mean(1)
    write_csv(DATA / "runs_width.csv", [{"run": k + 1, "width0": P(w0[k])[0], "width30": P(w3[k])[0]} for k in range(REPS)])
    dump({"no": NO, "field_check": fc, "main": main_, "robust": rob, "seeds": seeds})

    fig, axs = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True, sharey=True); dd = np.arange(1, DAYS + 1)
    for ax, X, r, l in zip(axs, (X0, X3), (r0, r3), ("選び直さない人なし", "選び直さない人3割")):
        for i, t in enumerate("ABC"):
            ax.plot(dd, X[0, :, i] * 100, color=COL[t], lw=1.3); ax.plot([1, 200], [r[f"eq_iter_{t}"]] * 2, color=COL[t], ls=":", lw=1); ax.text(202, r[f"eq_iter_{t}"], f"型{t}", color=COL[t], va="center")
        ax.set_xlim(1, 212); ax.set_ylim(0, 60); ax.set_ylabel("使われる割合（%）"); ax.set_title(f"{l}：波の幅の平均 {round_half_up(r['width_pt'], 2)}ポイント（101〜200日、1,000回）", loc="left", fontsize=12)
    axs[1].set_xlabel("日（線はシミュレーションの1回目、点線は割合のくり返しの落ち着いた値）"); fig.tight_layout(); save(fig, f"a{NO}_daily.png", SRC, y=-.01)

    fig, ax = plt.subplots(figsize=(8, 4.2)); rr = [rob[0], rob[2], rob[1], rob[3]]; xx = [0, 10, 30, 50]
    ax.bar(range(4), [r["width_pt"] for r in rr], .55, color=[GRAY, LIGHT, BLUE, LIGHT])
    for i, r in enumerate(rr): ax.text(i, r["width_pt"] + .08, f"{round_half_up(r['width_pt'], 2):.2f}" + ("" if i == 0 else f"\n（{round_half_up(r['width_shrink_pct'], 1)}%縮む）"), ha="center", fontsize=10)
    ax.set_xticks(range(4), ["いない", "1割", "3割", "5割"]); ax.set_ylim(0, 5.2); ax.set_xlabel("選び直さない人の割合（型ごとに等分）"); ax.set_ylabel("波の幅（ポイント、型の平均）")
    ax.set_title("波の幅は、選び直さない人の割合より大きく縮む", loc="left"); save(fig, f"a{NO}_width.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3)
    for k, (v, c, l) in enumerate([(P(E), GRAY, "式の値（3割いても動かない）"), ([r0[f"sim_{t}"] for t in "ABC"], LIGHT, "シミュレーション・いない"), ([r3[f"sim_{t}"] for t in "ABC"], BLUE, "シミュレーション・3割")]):
        ax.bar(x + (k - 1) * .27, v, .25, color=c, label=l)
        for i in range(3): ax.text(x[i] + (k - 1) * .27, v[i] + .6, f"{round_half_up(v[i], 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["型A", "型B", "型C"]); ax.set_ylim(0, 60); ax.set_ylabel("使われる割合（%、101〜200日の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("落ち着く割合：式は同じ、置いた選び方では型Aが減る", loc="left"); save(fig, f"a{NO}_settled.png", SRC)
    print(json.dumps({"main": main_, "rob": rob, "seeds": seeds}, ensure_ascii=False)); print(fc["all_equal"])


if __name__ == "__main__":
    main()
