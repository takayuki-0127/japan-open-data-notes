"""2766 調整の前後の1週間の勝率を比べると、使う人が移った分で、相性を変えた組の効き目を何ポイント読み違えるのか？（相性表）

企画164の共通の場。1〜100日目は調整の前の表 TABLE3_BASE、101日目から TABLE3_ADJ（A が B に勝つ割合だけ60→55%）。
見た差＝A の勝率の（101〜107日の平均）−（94〜100日の平均）。
効き目＝使われる割合が前の1週間のまま動かないとしたときの A の勝率の変わり＝前の週の B の割合×(55−60)。
読み違え＝見た差−効き目（使う人が移った分）。シミュレーション1,000回（種2766）と割合のくり返しで数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, iterate, eq_iter, equilibrium, field_check, FIELD_EXPECTED, TABLE3_BASE, TABLE3_ADJ,
                    q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO, REPS, CH = 2766, 1000, 101
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画164の共通の場、乱数 seed {NO}"
R = lambda x, nd=4: round_half_up(x, nd)
P = lambda v: [R(a * 100) for a in np.ravel(v)]
DW = TABLE3_ADJ - TABLE3_BASE


def compare(S, win=7, gap=0):
    """前 win 日・後 win 日（gap 日おいてから）の比べ。どれも reps×型"""
    b, a = slice(CH - 1 - win, CH - 1), slice(CH - 1 + gap, CH - 1 + gap + win)
    wb, wa = S["w"][:, b].mean(1), S["w"][:, a].mean(1)
    xb, xa = S["X"][:, b].mean(1), S["X"][:, a].mean(1)
    direct = xb @ DW.T                                       # 効き目：前の週の割合×表の変わり
    moved = (xa - xb)[:, None, :] * (TABLE3_ADJ - 0.5)[None]  # 移った分の中身：相手の型ごとの 割合の変わり×（後の表−50%）
    luck = (wa - xa @ TABLE3_ADJ.T) - (wb - xb @ TABLE3_BASE.T)
    return {"wb": wb, "wa": wa, "seen": wa - wb, "direct": direct, "mis": wa - wb - direct, "xb": xb, "xa": xa, "moved": moved, "luck": luck}


def row_of(nm, C, k=0):
    q = lambda v, p: R(q_inv(v, p) * 100)
    s, dr, mi = C["seen"][:, k], C["direct"][:, k], C["mis"][:, k]
    return {"setting": nm, "before": R(C["wb"][:, k].mean() * 100), "after": R(C["wa"][:, k].mean() * 100),
            "seen_pt": R(s.mean() * 100), "effect_pt": R(dr.mean() * 100), "misread_pt": R(mi.mean() * 100),
            "misread_over_effect_pct": R(-mi.mean() / dr.mean() * 100) if abs(dr.mean()) > 1e-9 else None,
            "seen_q10": q(s, .1), "seen_q90": q(s, .9), "misread_q10": q(mi, .1), "misread_q90": q(mi, .9),
            "seen_up_runs": int((s > 0).sum()), "smaller_runs": int((mi > 0).sum()) if dr.mean() < 0 else int((mi < 0).sum()),
            "B_before": R(C["xb"][:, 1].mean() * 100), "B_after": R(C["xa"][:, 1].mean() * 100)}


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    got = field_check()
    kw = dict(W_after=TABLE3_ADJ, change_day=CH)
    S = simulate(TABLE3_BASE, reps=REPS, seed=NO, **kw); It = iterate(TABLE3_BASE, **kw)
    C, Ci = compare(S), compare(It)
    mx, mw = S["X"].mean(0), S["w"].mean(0)
    base_w, eff = C["wb"].mean(0)[0], C["direct"].mean(0)[0]
    daily = []
    for d in range(94, 201):
        seen, e = mw[d - 1, 0] - base_w, (eff if d >= CH else 0.0)
        daily.append({"day": d, **{f"share_{t}": R(mx[d - 1, i] * 100) for i, t in enumerate("ABC")},
                      **{f"w_{t}": R(mw[d - 1, i] * 100) for i, t in enumerate("ABC")},
                      "seen_A_pt": R(seen * 100), "effect_A_pt": R(e * 100), "misread_A_pt": R((seen - e) * 100)})
    mv = C["moved"].mean(0)[0]
    itr = row_of("くり返し", Ci)
    out = {
        "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
        "settled_before": {"formula": P(equilibrium(TABLE3_BASE)), "sim_week_before": P(C["xb"].mean(0))},
        "settled_after": {"formula": P(equilibrium(TABLE3_ADJ)), "iter_5000": P(eq_iter(TABLE3_ADJ)),
                          "sim_151_200": P(S["X"][:, 150:].mean((0, 1)))},
        "main": row_of("主な置き方", C),
        "iter": {k: itr[k] for k in ("before", "after", "seen_pt", "effect_pt", "misread_pt", "misread_over_effect_pct", "B_after")},
        "by_type": {t: row_of("型" + t, C, k) for k, t in enumerate("ABC")},
        "share_week": {"before": P(C["xb"].mean(0)), "after": P(C["xa"].mean(0))},
        "moved_parts_pt": {"opp_A": R(mv[0] * 100), "opp_B": R(mv[1] * 100), "opp_C": R(mv[2] * 100), "luck": R(C["luck"].mean(0)[0] * 100)},
        "daily_101_107": [r for r in daily if 101 <= r["day"] <= 107],
    }
    rob = [row_of("主な置き方（前後7日）", C)]
    for nm, w_, g in (("前後3日", 3, 0), ("前後14日", 14, 0), ("前後28日", 28, 0), ("後の週を108〜114日に", 7, 7), ("後の週を194〜200日に", 7, 93)):
        rob.append(row_of(nm, compare(S, w_, g)))
    for nm, k in (("選び直す人 1%", dict(m=.01)), ("選び直す人 10%", dict(m=.10)), ("0.5ポイントで2倍", dict(H=.005)), ("2ポイントで2倍", dict(H=.02))):
        rob.append(row_of(nm, compare(simulate(TABLE3_BASE, reps=REPS, seed=NO, **kw, **k))))
    out["robust"] = rob
    (RES / "a2766_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write(RES / "robust.csv", rob); write(RES / "by_type.csv", list(out["by_type"].values()))
    write(DATA / "daily_path.csv", daily)
    write(DATA / "runs.csv", [{"run": i + 1, "seen_pt": R(a * 100), "effect_pt": R(b * 100), "misread_pt": R(c * 100)}
                              for i, (a, b, c) in enumerate(zip(C["seen"][:, 0], C["direct"][:, 0], C["mis"][:, 0]))])

    # 図1：A の勝率の道すじ
    dd = np.arange(94, 131)
    def weeks(ax, y):
        ax.axvspan(93.5, 100.5, color=GRAY, alpha=.18, lw=0); ax.axvspan(100.5, 107.5, color=LIGHT, alpha=.35, lw=0)
        ax.text(97, y, "前の週", ha="center", fontsize=10); ax.text(104, y, "後の週", ha="center", fontsize=10); ax.set_xlim(93, 130)
    fig, ax = plt.subplots(figsize=(9, 4.8)); weeks(ax, 50.65)
    ax.plot(dd, mw[dd - 1, 0] * 100, color=BLUE, lw=2, marker="o", ms=3, label="型Aの勝率（1,000回の平均）")
    ax.plot([100.5, 130], [(base_w + eff) * 100] * 2, color=ORANGE, lw=1.8, ls="--", label="使われる割合が動かないとした勝率")
    ax.plot([93.5, 100.5], [base_w * 100] * 2, color=INK, lw=1.2, label="1週間の平均"); ax.plot([100.5, 107.5], [C["wa"].mean(0)[0] * 100] * 2, color=INK, lw=1.2)
    ax.set_ylim(48, 50.9); ax.set_xlabel("日（101日目から新しい表）"); ax.set_ylabel("その日の勝率（%）")
    ax.set_title("下がった型Aの勝率は、人が移るにつれて日ごとに戻っていく", loc="left"); ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, .13))
    save(fig, "a2766_winrate_path.png", SRC)

    # 図2：使われる割合
    fig, ax = plt.subplots(figsize=(9, 4.5)); weeks(ax, 54)
    for k, (t, c) in enumerate(zip("ABC", (BLUE, ORANGE, GREEN))):
        ax.plot(dd, mx[dd - 1, k] * 100, color=c, lw=2); ax.text(130.4, mx[129, k] * 100, f"型{t}", color=INK, va="center", fontsize=10)
    ax.set_ylim(0, 58); ax.set_xlabel("日（101日目から新しい表）"); ax.set_ylabel("使われる割合（%、1,000回の平均）")
    ax.set_title("後の週のうちに、型Bの割合が毎日増える", loc="left")
    save(fig, "a2766_share_path.png", SRC)

    # 図3：比べ方ごとの見た差と読み違え
    fig, ax = plt.subplots(figsize=(9, 5)); y = np.arange(len(rob))[::-1]
    ax.barh(y, [-r["seen_pt"] for r in rob], color=BLUE, height=.62, label="見た差（下がり）")
    ax.barh(y, [r["misread_pt"] for r in rob], left=[-r["seen_pt"] for r in rob], color=ORANGE, height=.62, label="読み違え（見えなくなった分）")
    for yy, r in zip(y, rob):
        ax.text(max(-r["effect_pt"], -r["seen_pt"]) + .03, yy, f"{round_half_up(r['misread_pt'], 2):.2f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r["setting"] for r in rob], fontsize=9); ax.set_xlim(-0.12, 2.05)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_xlabel("型Aの勝率の下がり（ポイント）。右の数字は読み違え")
    ax.set_title("青とオレンジを足した長さが効き目", loc="left"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=2)
    save(fig, "a2766_robust.png", SRC, y=-0.08)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
