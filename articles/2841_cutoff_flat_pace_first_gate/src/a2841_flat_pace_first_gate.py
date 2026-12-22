"""2841 40kmの制限時間6時間を一定の速さで割った締め時刻を関門5か所に置くと、
途中で止められる人は何人で、どの関門に何割が集まるのか？（関門の時刻）

共通の場（場の種2841）のまま数える。もともと1kmの時間が9.0分より長い人（式で出る）と、それ以外を分ける。
"""
import json
import time
from math import erf, exp, log, sqrt
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

NO = 2841
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の場の乱数の種 2841、催し200回"
N, EV = c.N_ENTRY, c.N_EVENT
POS, CLOSE = c.base_setting()
R = lambda x, n=4: c.round_half_up(x, n)
F = lambda x, n: format(R(x, n), f".{n}f")   # 図に書く数字（四捨五入）


def ms(x):
    """催しごとの値の平均、平均の標準誤差、催しごとの10%点と90%点"""
    x = np.asarray(x, dtype=float)
    return {"mean": R(x.mean()), "se": R(x.std(ddof=1) / sqrt(len(x))), "q10": R(c.q_inv(x, .1)), "q90": R(c.q_inv(x, .9))}


def ratio(a, b, k=100.0):
    """割合＝a の合計÷b の合計（×k）。標準誤差は催しごとの a−割合×b の散らばりから、10%点・90%点は催しごとの割合から"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    q = a.sum() / b.sum()
    e = a / b * k
    return {"pct": R(q * k), "se": R((a - q * b).std(ddof=1) / sqrt(len(a)) / b.mean() * k), "q10": R(c.q_inv(e, .1)), "q90": R(c.q_inv(e, .9))}


def n_slower(minute, sig=c.PACE_SIG):
    """式：1kmの時間が minute 分より長い人の数（5,000人のうち）"""
    x = (log(minute / c.PACE_MEAN) + sig ** 2 / 2) / sig
    return N * .5 * (1 - erf(x / sqrt(2)))


def setting(n=5, limit=c.LIMIT_MIN):
    pos = np.append(c.even_gates(n), c.DIST)
    return pos, c.flat_close(pos, limit_min=limit)


def run(sets, seed=c.FIELD_SEED, ev=EV):
    """sets：名前→(位置, 締め時刻, 進み方の引数)。同じ乱数で全部の置き方を流し、催しごとの人数（関門…・遅れ・間に合った）を返す"""
    out = {k: [] for k in sets}
    for r in range(ev):
        d = c.draw(r, seed=seed)
        for k, (pos, close, kw) in sets.items():
            out[k].append(np.bincount(c.judge(c.pass_times(d, pos, **kw), close), minlength=len(pos) + 1))
    return {k: np.array(v) for k, v in out.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def split():
    """止められた人を、もとの1kmの時間が9.0分より長いか、20km より先で遅くなった人かで分ける。
    返り値：催し×(関門1〜5・遅れ・間に合った)×(9.0分より長い, 9.0分以下で遅くなった, 9.0分以下で遅くならない)"""
    out = np.zeros((EV, 7, 3), dtype=int)
    for r in range(EV):
        T, D, m, p = c.pass_times(c.draw(r), POS, detail=True)
        s = c.judge(T, CLOSE)
        g = np.where(p > 540, 0, np.where(D < c.DIST, 1, 2))
        np.add.at(out[r], (s, g), 1)
    return out


def main():
    t0 = time.time()
    out = {"field_check": check()}
    S = split()
    C = S.sum(axis=2)
    mid = C[:, :5].sum(axis=1)
    over = S[:, :, 0].sum(axis=1)
    f9 = n_slower(9.0)
    out["formula"] = {"slower_than_9min": R(f9), "slower_than_9min_pct": R(f9 / N * 100),
                      "slower_than_8.25min": R(n_slower(8.25)), "slower_than_9.75min": R(n_slower(9.75))}
    out["main"] = {"stopped": ms(mid), "stopped_pct_of_all": ratio(mid, C.sum(axis=1)),
                   "by_gate": [ms(C[:, k]) for k in range(5)], "share_by_gate_pct": [ratio(C[:, k], mid) for k in range(5)],
                   "late_goal": ms(C[:, 5]), "finish": ms(C[:, 6]),
                   "events_gate1_is_max": int((C[:, :5].argmax(axis=1) == 0).sum()),
                   "gate1_minus_formula": {**ms(C[:, 0] - f9)}, "stopped_minus_formula": ms(mid - f9)}
    out["split"] = {"slower9_counted": ms(over), "slower9_at_gate1": ms(S[:, 0, 0]), "slower9_at_gate2to5": ms(S[:, 1:5, 0].sum(axis=1)),
                    "slower9_not_stopped": ms(S[:, 5:, 0].sum(axis=1)), "slower9_gate1_pct": ratio(S[:, 0, 0], over),
                    "within9_at_gate1": ms(S[:, 0, 1:].sum(axis=1)), "within9_at_gate2to5": ms(S[:, 1:5, 1:].sum(axis=(1, 2))),
                    "within9_slowed_stopped": ms(S[:, :5, 1].sum(axis=1)), "within9_notslowed_stopped": ms(S[:, :5, 2].sum(axis=1)),
                    "slower9_share_of_stopped_pct": ratio(S[:, :5, 0].sum(axis=1), mid)}
    by = [{"gate": k + 1, "km": R(POS[k]), "close_min": int(CLOSE[k] // 60), "stopped_mean": out["main"]["by_gate"][k]["mean"],
           "stopped_se": out["main"]["by_gate"][k]["se"], "share_pct": out["main"]["share_by_gate_pct"][k]["pct"],
           "share_se": out["main"]["share_by_gate_pct"][k]["se"], "share_q10": out["main"]["share_by_gate_pct"][k]["q10"],
           "share_q90": out["main"]["share_by_gate_pct"][k]["q90"], "slower9": R(S[:, k, 0].mean()),
           "within9_slowed": R(S[:, k, 1].mean()), "within9_notslowed": R(S[:, k, 2].mean())} for k in range(5)]
    wcsv(RES / "by_gate.csv", by)
    print("main", round(time.time() - t0, 1))

    sets = {"共通の場のまま（主な値）": (POS, CLOSE, {}), "遅くなる人0": (POS, CLOSE, {"slow_share": 0}), "遅くなる人4割": (POS, CLOSE, {"slow_share": .4}),
            "1kmごとの上下0": (POS, CLOSE, {"walk_sd": 0}), "1kmごとの上下2%": (POS, CLOSE, {"walk_sd": .02}),
            "遅くなる人0・上下0": (POS, CLOSE, {"slow_share": 0, "walk_sd": 0}),
            "制限時間5.5時間": (*setting(limit=330), {}), "制限時間6.5時間": (*setting(limit=390), {})}
    base = {"制限時間5.5時間": n_slower(8.25), "制限時間6.5時間": n_slower(9.75)}
    rob = []

    def add(name, q, f, seed):
        m = q[:, :5].sum(axis=1); a, s = ms(m), ratio(q[:, 0], m)
        rob.append({"variant": name, "seed": seed, "events": len(q), "formula_slower": R(f), "stopped": a["mean"], "stopped_se": a["se"], "gate1": R(q[:, 0].mean()),
                    "gate1_share_pct": s["pct"], "gate1_share_se": s["se"], **{f"gate{k + 1}": R(q[:, k].mean()) for k in range(1, 5)}})
    for k, q in run(sets).items():
        add(k, q, base.get(k, f9), 2841)
    for k in (1, 2, 3):
        add(f"作り直し{k}", run({"m": (POS, CLOSE, {})}, seed=NO * 100 + k, ev=100)["m"], f9, NO * 100 + k)
    out["robust"] = rob
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "events_counts.csv", [{"event": r + 1, **{f"gate{k + 1}": C[r, k] for k in range(5)}, "late_goal": C[r, 5], "finish": C[r, 6], "slower9": over[r]} for r in range(EV)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：関門ごとの人数（もともと遅い人とそれ以外）
    lab = [f"関門{k + 1}\n{F(POS[k], 1)}km\n{CLOSE[k] // 60}分" for k in range(5)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bot = np.zeros(5)
    for key, col, nm in (("slower9", BLUE, "もとの1kmの時間が9.0分より長い人"), ("within9_slowed", ORANGE, "9.0分以下で、20kmから先で遅くなった人"), ("within9_notslowed", GRAY, "9.0分以下で、遅くならなかった人")):
        v = np.array([b[key] for b in by]); ax.bar(range(5), v, bottom=bot, color=col, width=.6, label=nm); bot += v
    ax.axhline(f9, color=INK, lw=1, ls="--"); ax.text(4.42, f9 + 6, f"式：9.0分より長い人 {R(f9, 1)}人", ha="right", fontsize=9)
    for k, b in enumerate(by):
        ax.text(k, bot[k] + (24 if k == 0 else 6), f"{F(b['stopped_mean'], 2)}人\n（{F(b['share_pct'], 1)}%）", ha="center", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 430); ax.set_ylabel("止められた人（1回平均、人）")
    ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("止められる人は関門1に集まり、そのほとんどはもともと遅い人")
    save(fig, f"a{NO}_by_gate.png", SRC)

    # 図2：催しごとの、関門1に集まる割合
    fig, ax = plt.subplots(figsize=(8, 4))
    x = C[:, 0] / mid * 100; s = out["main"]["share_by_gate_pct"][0]
    ax.hist(x, bins=np.arange(np.floor(x.min()), np.ceil(x.max()) + .5, .5), color=LIGHT, edgecolor="white")
    ax.axvline(s["pct"], color=BLUE, lw=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.text(s["pct"] + .1, ax.get_ylim()[1] * .94, f" 200回の合計で {F(s['pct'], 2)}%", color=BLUE, fontsize=9.5)
    ax.set_xlabel("途中で止められた人のうち、関門1の割合（%、催しごと）"); ax.set_ylabel("催しの数（200回のうち）")
    ax.set_title(f"催しごとに見ると、10回に8回は{F(s['q10'], 1)}〜{F(s['q90'], 1)}%")
    save(fig, f"a{NO}_share_per_event.png", SRC + "。横軸は途中から")

    # 図3：置き方を変えたときの人数
    fig, ax = plt.subplots(figsize=(8.5, 4.8)); rr = rob[:8]; y = np.arange(8)[::-1]
    g1 = np.array([b["gate1"] for b in rr]); al = np.array([b["stopped"] for b in rr])
    ax.barh(y, g1, color=BLUE, height=.6, label="関門1"); ax.barh(y, al - g1, left=g1, color=LIGHT, height=.6, label="関門2〜5")
    ax.plot([b["formula_slower"] for b in rr], y, "D", color=INK, ms=5, label="式：締めの速さより遅い人")
    for yy, b in zip(y, rr):
        ax.text(b["stopped"] + 18, yy, f"{F(b['stopped'], 1)}人、関門1に{F(b['gate1_share_pct'], 1)}%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([b["variant"] for b in rr], fontsize=9); ax.set_xlim(0, 1290)
    ax.set_xlabel("途中で止められた人（1回平均、人）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("関門1の人数は、どの置き方でも式の人数の近く")
    save(fig, f"a{NO}_robust.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
