"""2843 後ろの関門ほど締め時刻に余裕を足すと、途中で止められる人は何割減り、
ゴールの制限時間に間に合わない人は何人増えるのか？（関門の時刻）

関門 k の締め時刻に 5×k 分を足す。ゴールの制限時間は動かさない。同じ人を余裕なしの場と並べて行き先を数える。
"""
import json
import time
from math import erf, exp, log, sqrt
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

NO = 2843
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


def close_add(minutes):
    """関門1〜5の締め時刻に minutes（分、5つ）を足す。ゴールは360分のまま"""
    cl = CLOSE.copy(); cl[:5] += np.asarray(minutes) * 60
    return cl


K = np.arange(1, 6)


def main():
    t0 = time.time()
    out = {"field_check": check()}
    c5 = close_add(5 * K)
    # 同じ人を、余裕なしと5×k分で並べる
    A = []
    for r in range(EV):
        T, D, m, p = c.pass_times(c.draw(r), POS, detail=True)
        a, b = c.judge(T, CLOSE), c.judge(T, c5)
        st = a < 5; mv = st & (b == 5)
        A.append([st.sum(), (st & (b < 5)).sum(), mv.sum(), (st & (b == 6)).sum(), (~st & (b != a)).sum(), (mv & (a == 0)).sum(), (mv & (p > 540)).sum(),
                  (st & (T[-1] <= CLOSE[-1])).sum(), ((p > 540) & (p <= 585)).sum(), (mv & (p > 540) & (p <= 585)).sum()])
    A = np.array(A)
    n9, n975 = n_slower(9.0), n_slower(9.75)
    out["formula"] = {"slower_than_9min": R(n9), "slower_than_9.75min": R(n975), "between_9_and_9.75min": R(n9 - n975),
                      "gate_close_min": [int(x) for x in c5[:5] // 60], "gate_close_pace_min": R(65 / (40 / 6))}
    out["same_people"] = {"stopped_flat": ms(A[:, 0]), "still_stopped": ms(A[:, 1]), "to_late_goal": ms(A[:, 2]), "to_finish": ms(A[:, 3]), "to_late_goal_pct": ratio(A[:, 2], A[:, 0] - A[:, 1]),
                          "not_stopped_changed": int(A[:, 4].sum()), "to_late_from_gate1": ms(A[:, 5]), "to_late_slower9": ms(A[:, 6]), "could_finish_if_no_gates": ms(A[:, 7]),
                          "between_9_and_9.75_counted": ms(A[:, 8]), "to_late_between_9_and_9.75": ms(A[:, 9])}
    print("people", round(time.time() - t0, 1))

    s4 = {"slow_share": .4}
    sets = {"余裕なし": (POS, CLOSE, {}), "2×k分": (POS, close_add(2 * K), {}), "5×k分（主な値）": (POS, c5, {}), "8×k分": (POS, close_add(8 * K), {}),
            "どの関門も15分": (POS, close_add(np.full(5, 15)), {}), "余裕なし・遅くなる人4割": (POS, CLOSE, s4), "5×k分・遅くなる人4割": (POS, c5, s4),
            "余裕なし・遅くなる人0・上下0": (POS, CLOSE, {"slow_share": 0, "walk_sd": 0}), "5×k分・遅くなる人0・上下0": (POS, c5, {"slow_share": 0, "walk_sd": 0}),
            "制限時間6.5時間を一定の速さで割る": (*setting(limit=390), {})}
    q = run(sets)
    rob = []

    def add(name, C, Z, seed):
        m, z = C[:, :5].sum(axis=1), Z[:, :5].sum(axis=1)
        d = ratio(z - m, z); l = ms(C[:, 5] - Z[:, 5]); f = ms(C[:, 6] - Z[:, 6]); e = ms(z - m)
        rob.append({"variant": name, "seed": seed, "events": len(C), "stopped": R(m.mean()), "late_goal": R(C[:, 5].mean()), "finish": R(C[:, 6].mean()),
                    "stopped_drop": e["mean"], "stopped_drop_se": e["se"], "stopped_drop_pct": d["pct"], "stopped_drop_pct_se": d["se"], "stopped_drop_pct_q10": d["q10"], "stopped_drop_pct_q90": d["q90"],
                    "late_up": l["mean"], "late_up_se": l["se"], "late_up_q10": l["q10"], "late_up_q90": l["q90"], "finish_up": f["mean"], "finish_up_se": f["se"], **{f"gate{k + 1}": R(C[:, k].mean()) for k in range(5)}})
    for k in list(sets)[:9]:
        add(k, q[k], q["余裕なし・" + k.split("・", 1)[1]] if "・" in k else q["余裕なし"], 2841)
    for k in (1, 2, 3):
        w = run({"z": sets["余裕なし"], "m": sets["5×k分（主な値）"]}, seed=NO * 100 + k, ev=100)
        add(f"作り直し{k}（5×k分）", w["m"], w["z"], NO * 100 + k)
    out["robust"] = rob
    Z, C = q["余裕なし"], q["5×k分（主な値）"]
    out["main"] = {"flat": {"stopped": ms(Z[:, :5].sum(axis=1)), "late_goal": ms(Z[:, 5]), "finish": ms(Z[:, 6])},
                   "slack": {"stopped": ms(C[:, :5].sum(axis=1)), "late_goal": ms(C[:, 5]), "finish": ms(C[:, 6])},
                   "stopped_drop": ms(Z[:, :5].sum(axis=1) - C[:, :5].sum(axis=1)), "stopped_drop_pct": ratio(Z[:, :5].sum(axis=1) - C[:, :5].sum(axis=1), Z[:, :5].sum(axis=1)),
                   "late_up": ms(C[:, 5] - Z[:, 5]), "finish_up": ms(C[:, 6] - Z[:, 6]), "not_finish_down": ms(Z[:, :6].sum(axis=1) - C[:, :6].sum(axis=1)),
                   "gate1_drop": ms(Z[:, 0] - C[:, 0]), "gate1_share_of_drop_pct": ratio(Z[:, 0] - C[:, 0], Z[:, :5].sum(axis=1) - C[:, :5].sum(axis=1)),
                   "gates_same_as_limit_6.5h": bool((C[:, :5] == q["制限時間6.5時間を一定の速さで割る"][:, :5]).all())}
    by = [{"gate": k + 1, "km": R(POS[k]), "close_flat_min": int(CLOSE[k] // 60), "close_slack_min": int(c5[k] // 60), "stopped_flat": R(Z[:, k].mean()), "stopped_slack": R(C[:, k].mean()),
           "diff": ms(C[:, k] - Z[:, k])["mean"], "diff_se": ms(C[:, k] - Z[:, k])["se"]} for k in range(5)]
    wcsv(RES / "by_gate.csv", by)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "events_counts.csv", [{"event": r + 1, "stopped_flat": Z[r, :5].sum(), "late_flat": Z[r, 5], "finish_flat": Z[r, 6], "stopped_slack": C[r, :5].sum(), "late_slack": C[r, 5], "finish_slack": C[r, 6]} for r in range(EV)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：足す余裕ごとの、止められた人・遅れた人
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); rr = rob[:5]; x = np.arange(5)
    a = np.array([b["stopped"] for b in rr]); l = np.array([b["late_goal"] for b in rr])
    ax.bar(x, a, color=BLUE, width=.6, label="途中で止められた人"); ax.bar(x, l, bottom=a, color=ORANGE, width=.6, label="ゴールに遅れた人")
    for k in range(5):
        ax.text(k, a[k] / 2, f"{F(a[k], 1)}", ha="center", va="center", color="white", fontsize=9.5); ax.text(k, a[k] + l[k] / 2, f"{F(l[k], 1)}", ha="center", va="center", color="white", fontsize=9.5)
        ax.text(k, a[k] + l[k] + 7, f"合わせて {R(a[k] + l[k], 1)}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["余裕なし", "関門kに\n2×k分", "関門kに\n5×k分（主な値）", "関門kに\n8×k分", "どの関門も\n15分"], fontsize=9)
    ax.set_ylim(0, 660); ax.set_ylabel("間に合わなかった人（1回平均、人）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_title("余裕を足すと止められる人は減るが、その多くがゴールで遅れる側へ移る")
    save(fig, f"a{NO}_by_slack.png", SRC)

    # 図2：余裕なしで止められた人の行き先
    fig, ax = plt.subplots(figsize=(8.5, 2.9)); s = out["same_people"]; left = 0
    for key, col, nm in (("still_stopped", BLUE, "やはり途中で\n止められる"), ("to_late_goal", ORANGE, "ゴールに着くが\n遅れる"), ("to_finish", GREEN, "間に合う")):
        v = s[key]["mean"]; ax.barh([0], [v], left=left, color=col, height=.5)
        ax.text(left + v / 2, 0, f"{F(v, 2)}人", ha="center", va="center", color="white", fontsize=9.5 if v > 60 else 8); ax.text(left + v / 2, .3, nm, ha="center", va="bottom", fontsize=9, color=INK); left += v
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(-.35, .65); ax.set_xlim(0, 470); ax.set_xlabel("余裕なしで途中で止められた人（1回平均、人）")
    ax.set_title("余裕なしで止められた454.995人は、5×k分の余裕でどこへ行くか")
    save(fig, f"a{NO}_where_they_go.png", SRC, y=-.06)

    # 図3：関門ごと
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(5)
    ax.bar(x - .2, [b["stopped_flat"] for b in by], width=.38, color=GRAY, label="余裕なし"); ax.bar(x + .2, [b["stopped_slack"] for b in by], width=.38, color=BLUE, label="関門kに5×k分")
    for k, b in enumerate(by):
        ax.text(k - .2, b["stopped_flat"] + 4, f"{F(b['stopped_flat'], 1)}", ha="center", fontsize=9); ax.text(k + .2, b["stopped_slack"] + 4, f"{F(b['stopped_slack'], 1)}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"関門{b['gate']}\n{b['close_flat_min']}→{b['close_slack_min']}分" for b in by], fontsize=9); ax.set_ylim(0, 390)
    ax.set_ylabel("止められた人（1回平均、人）"); ax.legend(frameon=False, fontsize=9); ax.set_title("減った分の約8割は、5分延ばした関門1で出る")
    save(fig, f"a{NO}_by_gate.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
