"""2758 1日に移る割合（選び直す人の割合）1%・5%・10%で、使われる割合の波の幅と落ち着くまでの日数はどう変わるか（相性表）

波の幅を、割合のくり返しの幅（落ち着く途中の動き）と、落ち着いた値から始めたシミュレーションの幅（ゆらぎだけ）に照らして中身を分ける。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2758
REPS = 1000
SRC = "出典：作成者が置いた架空のデータ（記事2758）"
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


MS = (0.01, 0.05, 0.10)
W = TABLE3_ADJ


def settled_counts(e):
    """落ち着いた割合に近い人数（合計10,000人、端数の大きい型から1人ずつ足す）"""
    n = np.floor(e * N_PLAYERS).astype(np.int64); r = e * N_PLAYERS - n
    n[np.argsort(-r)[:N_PLAYERS - n.sum()]] += 1
    return n


def best_only(m, days=5000):
    """はじめに試した決まり：選び直す人の全員が、前の日の勝率がいちばん高い型へ移る（乱数なし）。終わりの100日の波の幅（型の平均）"""
    x = np.array([3334, 3333, 3333]) / N_PLAYERS; xs = []
    for _ in range(days):
        xs.append(x); x = x * (1 - m) + m * np.eye(3)[int(np.argmax(W @ x))]
    s = np.array(xs[-100:]); full = np.array(xs[-1000:])
    return {"m_pct": R4(m * 100), "width_last100_pt": P((s.max(0) - s.min(0)).mean())[0], "width_last100_max_type_pt": P((s.max(0) - s.min(0)).max())[0],
            "width_last1000_pt": P((full.max(0) - full.min(0)).mean())[0]}


def one(m, H=H_DEF, seed=NO):
    e = eq_iter(W, m=m, H=H)
    S = simulate(W, m=m, H=H, reps=REPS, seed=seed); X = S["X"]
    long_ = iterate(W, days=5000, m=m, H=H)["X"]; it = long_[0, :DAYS]
    F = simulate(W, m=m, H=H, reps=REPS, seed=seed, start=settled_counts(e))["X"]
    ww = wave_width(X); sd = np.array([settle_day(X[k], e, .02) for k in range(REPS)])
    med = q_inv(np.where(np.isnan(sd), np.inf, sd), .5)
    s200 = settle_day(it, e, .01); s5000 = settle_day(long_[0], e, .01)
    left = wave_width(long_, 4001, 5000).mean()          # くり返しの4,001〜5,000日に残る波の幅。1ポイント以上なら「落ち着いた値」がないとする
    ok = left < .01
    r = {"m_pct": R4(m * 100), "double_pt": R4(H * 100), "width_pt": P(ww.mean())[0], **abc("width", P(ww.mean(0))),
         "width_q10": P(q_inv(ww.mean(1), .1))[0], "width_q90": P(q_inv(ww.mean(1), .9))[0],
         "iter_width_pt": P(wave_width(long_[:, :DAYS]).mean())[0], "iter_left_wave_pt": P(left)[0], "noise_width_pt": P(wave_width(F).mean())[0] if ok else None,
         "iter_settle_200d": None if np.isnan(s200) else int(s200), "iter_settle_5000d": None if np.isnan(s5000) or not ok else int(s5000),
         "sim_settle2_median": None if np.isinf(med) or not ok else int(med), "sim_settle2_not_pct": R4(np.isnan(sd).mean() * 100) if ok else None,
         **abc("eq_iter", P(e) if ok else [None] * 3), "move_share_pct": P(1 - (e * choice_prob(W @ e, H)).sum())[0] if ok else None,
         "iter_first_peak_B_pct": P(it[:, 1].max())[0], "iter_first_peak_B_day": int(it[:, 1].argmax() + 1)}
    return r, X, it, e


def main():
    fc = check(); res, Xs, Its, Es = [], {}, {}, {}
    for m in MS:
        r, Xs[m], Its[m], Es[m] = one(m); res.append(r)
    write_csv(RES / "by_rate.csv", res)
    sweep = [one(m)[0] for m in (.01, .02, .03, .04, .05, .06, .07, .08, .10)]
    write_csv(RES / "sweep_rate.csv", sweep)
    sharp = [one(m, H)[0] for H in (.005, .02) for m in MS]
    write_csv(RES / "robust_sharpness.csv", sharp)
    longr = []
    for m in MS:
        S = simulate(W, days=1000, m=m, reps=REPS, seed=NO)["X"]; I = iterate(W, days=1000, m=m)["X"]
        for a, b in ((101, 200), (201, 300), (901, 1000)):
            longr.append({"m_pct": R4(m * 100), "from": a, "to": b, "sim_width_pt": P(wave_width(S, a, b).mean())[0], "iter_width_pt": P(wave_width(I, a, b).mean())[0]})
    write_csv(RES / "long_1000days.csv", longr)
    seeds = [{"seed": NO * 100 + k, **{f"width_{int(m * 100)}pct": P(wave_width(simulate(W, m=m, reps=REPS, seed=NO * 100 + k)["X"]).mean())[0] for m in MS}} for k in range(1, 6)]
    write_csv(RES / "seeds.csv", seeds)
    tried = [best_only(m) for m in MS]
    write_csv(DATA / "daily.csv", [{"day": d + 1, **{f"{k}_{t}_{int(m * 100)}pct": P(v)[0] for m in MS for i, t in enumerate("ABC")
                                    for k, v in (("run1", Xs[m][0, d, i]), ("iter", Its[m][d, i]))}} for d in range(DAYS)])
    dump({"no": NO, "field_check": fc, "formula": P(equilibrium(W)), "main": res, "sweep": sweep, "sharpness": sharp, "long": longr, "seeds": seeds, "tried_best_only": tried})

    fig, axs = plt.subplots(3, 1, figsize=(8, 8.4), sharex=True, sharey=True); dd = np.arange(1, DAYS + 1)
    for ax, m, r in zip(axs, MS, res):
        ax.axvspan(101, 200, color="#f3f2ee", zorder=0)
        for i, t in enumerate("ABC"):
            ax.plot(dd, Xs[m][0, :, i] * 100, color=COL[t], lw=.9, alpha=.6); ax.plot(dd, Its[m][:, i] * 100, color=COL[t], lw=2)
            ax.text(202, Es[m][i] * 100, f"型{t}", color=COL[t], va="center")
        ax.set_ylim(0, 60); ax.set_xlim(1, 212); ax.set_ylabel("使われる割合（%）")
        ax.set_title(f"1日に選び直す人 {int(m * 100)}%：波の幅（101〜200日） 平均{round_half_up(r['width_pt'], 2)}ポイント", loc="left", fontsize=12)
    axs[-1].set_xlabel("日（太い線は割合のくり返し、細い線はシミュレーションの1回目、灰色の帯は幅を測る101〜200日）")
    fig.tight_layout(); save(fig, f"a{NO}_daily.png", SRC, y=-.01)

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3)
    for k, (key, c, l) in enumerate([("width_pt", BLUE, "シミュレーション（等分から始める）"), ("iter_width_pt", ORANGE, "割合のくり返し（落ち着く途中の動きだけ）"),
                                     ("noise_width_pt", GRAY, "落ち着いた値から始めたシミュレーション（ほぼゆらぎだけ）")]):
        v = [r[key] for r in res]; ax.bar(x + (k - 1) * .27, v, .25, color=c, label=l)
        for i in range(3): ax.text(x[i] + (k - 1) * .27, v[i] + .1, f"{round_half_up(v[i], 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["1日に1%", "1日に5%", "1日に10%"]); ax.set_ylim(0, 10.5); ax.set_ylabel("波の幅（ポイント、型の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1%の幅は落ち着く途中の動き、10%の幅はほぼゆらぎ", loc="left"); save(fig, f"a{NO}_width_parts.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.2)); mx = [r["m_pct"] for r in sweep]
    for key, c, l, mk in (("width_pt", BLUE, "シミュレーション", "o"), ("iter_width_pt", ORANGE, "割合のくり返し", "s"), ("noise_width_pt", GRAY, "落ち着いた値から始めたシミュレーション", "^")):
        ax.plot(mx, [r[key] for r in sweep], color=c, marker=mk, label=l)
    ax.set_ylim(0, 9); ax.set_xticks(range(1, 11)); ax.set_xlabel("1日に選び直す人の割合（%）"); ax.set_ylabel("波の幅（ポイント、型の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("選び直す割合を細かく変えたときの波の幅（101〜200日）", loc="left"); save(fig, f"a{NO}_sweep.png", SRC)
    print(json.dumps({"main": res, "sweep": sweep, "sharp": sharp, "long": longr, "seeds": seeds, "tried": tried}, ensure_ascii=False)); print(fc["all_equal"])


if __name__ == "__main__":
    main()
