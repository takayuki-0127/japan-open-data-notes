"""2503 円を描いて逃げる相手には、追う側の速さを1.2倍にするのと曲がれる速さを2倍にするのとで、追いつく割合はどちらが何%上がるのか？（追いかける敵）

企画142の共通の場（場の種2493）の1,000通りのうち円の339本。基準は速さ1.5・曲がれる速さ10度/秒（相手の方を向く・毎刻み）。
速さを1.8（1.2倍）にした置き方と、曲がれる速さを20度/秒（2倍）にした置き方を比べる。
「追いつく割合」＝30秒までに追いついた道の割合。「何%上がる」はポイント（割合どうしの差）で書く。
確かめ：基準の曲がれる速さ15度（30度・速さ1.8）、20秒・200秒まで、曲がれる速さの上限なし。
1回の計算は200秒まで回し、20・30・200秒までの割合は同じ計算から数える（時刻 ≤ 限り）。
場面の乱数は使わない（共通の場の円の道に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, subset, chase, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2503）。企画142の共通の場（乱数 seed 2493）の円の道339本"
LIMITS = [20, 30, 200]


def rate(T, lim):
    return 100 * float(np.mean(T <= lim))       # nan は False（追いつかない）


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    C = subset(P, P["kind"] == 1)
    n = len(C["x0"])
    configs = [("基準（速さ1.5・10度/秒）", 1.5, 10.0), ("速さ1.8・10度/秒", 1.8, 10.0), ("速さ1.5・20度/秒", 1.5, 20.0),
               ("速さ1.5・15度/秒", 1.5, 15.0), ("速さ1.8・15度/秒", 1.8, 15.0), ("速さ1.5・30度/秒", 1.5, 30.0),
               ("速さ1.5・上限なし", 1.5, None), ("速さ1.8・上限なし", 1.8, None)]
    res = {}
    rows = []
    for name, v, tr in configs:
        r = chase(C, v=v, turn=tr)
        T = r["T"]
        res[name] = T
        row = {"variant": name, "v": v, "turn": "なし" if tr is None else tr, "n": n}
        for lim in LIMITS:
            row[f"rate_{lim}s"] = rate(T, lim)
        row["not_caught_200s"] = int(np.isnan(T).sum())
        row["mean_T_caught"] = float(np.nanmean(T))
        row["turn_max_deg_s"] = float(np.nanmax(r["turn_max"]))
        rows.append(row)
        print(name, round(time.time() - t0, 1))
    R = {x["variant"]: x for x in rows}
    b, s, t = R["基準（速さ1.5・10度/秒）"], R["速さ1.8・10度/秒"], R["速さ1.5・20度/秒"]
    main_s = {"n_circle": n, "limit_s": 30,
              "rate_base": b["rate_30s"], "rate_speed": s["rate_30s"], "rate_turn": t["rate_30s"],
              "count_base": int(round(b["rate_30s"] * n / 100)), "count_speed": int(round(s["rate_30s"] * n / 100)),
              "count_turn": int(round(t["rate_30s"] * n / 100)),
              "up_speed_pt": s["rate_30s"] - b["rate_30s"], "up_turn_pt": t["rate_30s"] - b["rate_30s"],
              "up_speed_rel_pct": 100 * (s["rate_30s"] / b["rate_30s"] - 1),
              "up_turn_rel_pct": 100 * (t["rate_30s"] / b["rate_30s"] - 1)}
    Tb, Ts, Tt = res[b["variant"]], res[s["variant"]], res[t["variant"]]
    cb, cs, ct = Tb <= 30, Ts <= 30, Tt <= 30
    main_s["paths_speed_only"] = int((cs & ~cb).sum()); main_s["paths_speed_lost"] = int((~cs & cb).sum())
    main_s["paths_turn_only"] = int((ct & ~cb).sum()); main_s["paths_turn_lost"] = int((~ct & cb).sum())
    # 半径ごと（3〜20 を3つに分ける）
    Rr = C["R"]
    bands = [(3, 8.67), (8.67, 14.33), (14.33, 20.01)]
    byR = []
    for lo, hi in bands:
        mk = (Rr >= lo) & (Rr < hi)
        byR.append({"R_from": lo, "R_to": min(hi, 20.0), "n": int(mk.sum()),
                    "rate_base": 100 * float(np.mean(cb[mk])), "rate_speed": 100 * float(np.mean(cs[mk])),
                    "rate_turn": 100 * float(np.mean(ct[mk]))})
    main_s["by_radius"] = byR
    out["main"] = main_s
    out["variants"] = rows
    b15, s15, t15 = R["速さ1.5・15度/秒"], R["速さ1.8・15度/秒"], R["速さ1.5・30度/秒"]
    out["check_base15"] = {"rate_base": b15["rate_30s"], "rate_speed": s15["rate_30s"], "rate_turn": t15["rate_30s"],
                           "up_speed_pt": s15["rate_30s"] - b15["rate_30s"], "up_turn_pt": t15["rate_30s"] - b15["rate_30s"]}
    out["check_limits"] = {f"{lim}s": {"rate_base": b[f"rate_{lim}s"], "rate_speed": s[f"rate_{lim}s"],
                                       "rate_turn": t[f"rate_{lim}s"],
                                       "up_speed_pt": s[f"rate_{lim}s"] - b[f"rate_{lim}s"],
                                       "up_turn_pt": t[f"rate_{lim}s"] - b[f"rate_{lim}s"]} for lim in LIMITS}

    # ---- 書き出し ----
    with open(RES / "a2503_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "variants.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "circle_paths_time.csv", "w", encoding="utf-8") as f:
        f.write("path_in_circle,R,D,T_base,T_speed18,T_turn20\n")
        for i in range(n):
            f.write(f"{i + 1},{C['R'][i]:.6f},{C['D'][i]:.6f},{Tb[i]:.2f},{Ts[i]:.2f},{Tt[i]:.2f}\n")
    tt = np.round(np.arange(0, 200.01, 0.5), 2)
    with open(DATA / "rate_by_time.csv", "w", encoding="utf-8") as f:
        f.write("t_s,rate_base,rate_speed18,rate_turn20\n")
        for x in tt:
            f.write(f"{x:.1f},{rate(Tb, x):.4f},{rate(Ts, x):.4f},{rate(Tt, x):.4f}\n")

    # ---- 図1：30秒までに追いつく割合 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labs = ["基準\n速さ1.5・10度/秒", "速さを1.2倍\n速さ1.8・10度/秒", "曲がれる速さを2倍\n速さ1.5・20度/秒"]
    vals = [b["rate_30s"], s["rate_30s"], t["rate_30s"]]
    ax.bar([0, 1, 2], vals, color=[GRAY, ORANGE, BLUE], width=0.55)
    for i, vv in enumerate(vals):
        tx = f"{vv:.2f}%" if i == 0 else f"{vv:.2f}%\n（{vv - vals[0]:+.2f}ポイント）"
        ax.text(i, vv + 1.5, tx, ha="center", fontsize=9)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("30秒までに追いついた道の割合（%）")
    ax.set_title("この場では、曲がれる速さを2倍にする方が多く上がる")
    save(fig, "a2503_rate_30s.png", SRC + "。相手の方を向く・毎刻み")

    # ---- 図2：限りの時間を変えたときの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for TT, c, lab in [(Tb, GRAY, "基準（速さ1.5・10度/秒）"), (Ts, ORANGE, "速さ1.8・10度/秒"), (Tt, BLUE, "速さ1.5・20度/秒")]:
        ax.plot(tt, [rate(TT, x) for x in tt], color=c, lw=1.8, label=lab)
    for lim in LIMITS:
        ax.axvline(lim, color=LIGHT, lw=1, ls=":")
        ax.text(lim + (-1.5 if lim == 200 else 1.5), 3, f"{lim}秒", fontsize=8.5, color=GRAY, ha="right" if lim == 200 else "left")
    ax.set_xlim(0, 200); ax.set_ylim(0, 102)
    ax.set_xlabel("限りの時間（秒）"); ax.set_ylabel("その時間までに追いついた割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("限りを200秒まで延ばすと、速さを上げた方が基準より低くなる")
    save(fig, "a2503_rate_by_time.png", SRC)

    # ---- 図3：基準の曲がれる速さを10度と15度にしたとき ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(2); w = 0.26
    v_base = [b["rate_30s"], b15["rate_30s"]]; v_sp = [s["rate_30s"], s15["rate_30s"]]; v_tr = [t["rate_30s"], t15["rate_30s"]]
    for off, vv, c, lab in [(-w, v_base, GRAY, "基準"), (0, v_sp, ORANGE, "速さを1.2倍（1.8）"), (w, v_tr, BLUE, "曲がれる速さを2倍")]:
        ax.bar(x + off, vv, w, color=c, label=lab)
        for xi, y in zip(x + off, vv):
            ax.text(xi, y + 1.2, f"{y:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["基準の曲がれる速さ 10度/秒\n（2倍は20度/秒）", "基準の曲がれる速さ 15度/秒\n（2倍は30度/秒）"])
    ax.set_ylim(0, 100); ax.set_ylabel("30秒までに追いついた割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    ax.set_title("基準の曲がれる速さを15度にすると、どちらが上がるかが入れかわる")
    save(fig, "a2503_base10_vs_base15.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
