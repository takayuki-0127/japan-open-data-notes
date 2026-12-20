"""2292 試合の前半で使い切るチームと、得点の重い終盤まで1回残すチームとで、直る判定の得点の重さの合計はどれだけ違うのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）で、
A＝既定（1試合1チーム2回まで、q≥0.5 なら時刻にかかわらず求める、当たっても外れても1減る、見直す人1人）と、
B＝reserve_late=1（t＜0.75 の間は残りが2回のときだけ求め、最後の1回は t≥0.75 まで残す）を、
全チームが同じ決まりを使う置き方で比べる。
数える量：1チーム1試合あたりの、直った誤りの得点の重さ w の合計（over かつ wrong の w）、正しい判定を覆して失った w。
両チーム合わせた1試合あたりの直った数と、終盤（t≥0.75）で直った w。
確かめ：決まりの終盤の区切り t≥0.67・0.8（w の重さの区切りは場の0.75のまま）、上限3回で2回残す、
終盤の w の重さを前半と同じにした場（common.W_LATE = common.W_EARLY）、場の種229201〜229205（各200シーズン）。
場面の乱数は使わない（場の乱数に決まりを当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2292
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。架空の球技のリーグ、共通の場の乱数 seed 2289、1,000シーズン＝90,000試合）"


def new_acc():
    return {"games": 0, "fixed_w": 0, "lost_w": 0, "fixed": 0, "bad": 0, "chal": 0, "fixed_w_late": 0, "fixed_late": 0,
            "err": 0, "err_w": 0, "err_w_late": 0, "team_games_left": 0, "w_tenth": np.zeros(10, np.int64)}


def tally(F, R, a):
    W, ch, ov, w = F["wrong"], R["chal"], R["over"], F["w"]
    fx = ov & W; bd = ov & ~W; late = F["late"]
    a["games"] += W.shape[0]
    a["fixed_w"] += int((w * fx).sum()); a["lost_w"] += int((w * bd).sum())
    a["fixed"] += int(fx.sum()); a["bad"] += int(bd.sum()); a["chal"] += int(ch.sum())
    a["fixed_w_late"] += int((w * (fx & late)).sum()); a["fixed_late"] += int((fx & late).sum())
    a["err"] += int(W.sum()); a["err_w"] += int((w * W).sum()); a["err_w_late"] += int((w * (W & late)).sum())
    a["team_games_left"] += int((R["left_home"] > 0).sum() + (R["left_away"] > 0).sum())
    ti = np.minimum((F["t"] * 10).astype(int), 9)
    a["w_tenth"] += np.bincount(ti[fx], weights=w[fx], minlength=10).astype(np.int64)


def summary(a):
    n = a["games"]; tg = 2 * n
    return {"games": n,
            "team_game_fixed_w": a["fixed_w"] / tg, "team_game_lost_w": a["lost_w"] / tg,
            "team_game_net_w": (a["fixed_w"] - a["lost_w"]) / tg,
            "game_fixed": a["fixed"] / n, "game_bad": a["bad"] / n, "game_chal": a["chal"] / n,
            "game_fixed_w_late": a["fixed_w_late"] / n, "game_fixed_late": a["fixed_late"] / n,
            "game_fixed_w": a["fixed_w"] / n,
            "team_game_err_w": a["err_w"] / tg, "game_err_w_late": a["err_w_late"] / n, "game_err": a["err"] / n,
            "fixed_w_share_of_err_w": a["fixed_w"] / a["err_w"],
            "team_game_left_share": a["team_games_left"] / tg,
            "fixed_w_by_tenth_per_game": [float(x / n) for x in a["w_tenth"]]}


def compare(a, b):
    sa, sb = summary(a), summary(b)
    return {"A": sa, "B": sb,
            "diff_team_game_fixed_w": sb["team_game_fixed_w"] - sa["team_game_fixed_w"],
            "pct_team_game_fixed_w": 100 * (sb["team_game_fixed_w"] / sa["team_game_fixed_w"] - 1),
            "diff_team_game_net_w": sb["team_game_net_w"] - sa["team_game_net_w"],
            "pct_team_game_net_w": 100 * (sb["team_game_net_w"] / sa["team_game_net_w"] - 1)}


def run(pairs, seed=2289, seasons=1000, t0=0.0, tag=""):
    accs = {k: (new_acc(), new_acc()) for k in pairs}
    for F in iter_field(seed=seed, seasons=seasons):
        for k, (ka, kb) in pairs.items():
            tally(F, review(F, **ka), accs[k][0]); tally(F, review(F, **kb), accs[k][1])
        print(tag, "chunk", int(F["season"][0]), round(time.time() - t0, 1))
    return {k: compare(*v) for k, v in accs.items()}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    A = dict(limit=2)
    pairs = {"main": (A, dict(limit=2, reserve_late=1)),
             "rule_late_t0.67": (A, dict(limit=2, reserve_late=1, late_t=0.67)),
             "rule_late_t0.8": (A, dict(limit=2, reserve_late=1, late_t=0.8)),
             "limit3_reserve2": (dict(limit=3), dict(limit=3, reserve_late=2)),
             "limit3_reserve1": (dict(limit=3), dict(limit=3, reserve_late=1))}
    res = run(pairs, t0=t0, tag="main")
    out["main"] = {"unit": "w の合計は1チーム1試合あたり。直った数・終盤で直った w は1試合あたり（両チーム合わせて）",
                   "A_rule": "2回まで・q≥0.5 なら時刻にかかわらず求める・当たっても減る・見直す人1人",
                   "B_rule": "2回まで・t＜0.75 の間は残りが2回のときだけ求め、最後の1回は t≥0.75 まで残す・ほかは A と同じ",
                   **res["main"]}
    out["robust"] = {k: v for k, v in res.items() if k != "main"}

    # 終盤の w の重さを前半と同じにした場
    keep = common.W_LATE
    common.W_LATE = common.W_EARLY
    try:
        r = run({"w_late_equals_early": pairs["main"]}, t0=t0, tag="wflat")
    finally:
        common.W_LATE = keep
    out["robust"]["w_late_equals_early"] = r["w_late_equals_early"]

    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        r = run({"s": pairs["main"]}, seed=sd, seasons=200, t0=t0, tag=f"seed{sd}")["s"]
        r["seed"] = sd; r["seasons"] = 200
        seeds.append(r)
    out["seeds"] = seeds
    out["seeds_pct_range"] = [min(s["pct_team_game_fixed_w"] for s in seeds), max(s["pct_team_game_fixed_w"] for s in seeds)]
    out["seeds_all_B_more"] = all(s["diff_team_game_fixed_w"] > 0 for s in seeds)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    cols = ["team_game_fixed_w", "team_game_lost_w", "team_game_net_w", "game_fixed", "game_bad", "game_chal", "game_fixed_w_late"]
    rows = [("main", out["main"])] + list(out["robust"].items()) + [(f"seed_{s['seed']}_200seasons", s) for s in seeds]
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant," + ",".join("A_" + c for c in cols) + "," + ",".join("B_" + c for c in cols) + ",pct_team_game_fixed_w,pct_team_game_net_w\n")
        for name, r in rows:
            f.write(name + "," + ",".join(f"{r['A'][c]:.6f}" for c in cols) + "," + ",".join(f"{r['B'][c]:.6f}" for c in cols)
                    + f",{r['pct_team_game_fixed_w']:.6f},{r['pct_team_game_net_w']:.6f}\n")
    m = out["main"]
    with open(DATA / "fixed_w_by_time_tenth.csv", "w", encoding="utf-8") as f:
        f.write("t_from,t_to,A_fixed_w_per_game,B_fixed_w_per_game\n")
        for i in range(10):
            f.write(f"{i / 10:.1f},{(i + 1) / 10:.1f},{m['A']['fixed_w_by_tenth_per_game'][i]:.6f},{m['B']['fixed_w_by_tenth_per_game'][i]:.6f}\n")

    # ---- 図1：A と B の w の合計 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    w = 0.55
    ax = axes[0]
    v = [m["A"]["team_game_fixed_w"], m["B"]["team_game_fixed_w"]]
    ax.bar([0, 1], v, color=[LIGHT, BLUE], width=w)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.005, f"{vv:.4f}", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["A：q≥0.5 なら\nすぐ使う（既定）", "B：最後の1回を\n終盤まで残す"])
    ax.set_ylim(0, 0.3); ax.set_ylabel("直った誤りの w の合計（1チーム1試合）")
    ax.set_title(f"w の合計は B が {m['pct_team_game_fixed_w']:+.2f}%", fontsize=12)
    ax = axes[1]
    v2 = [m["A"]["game_fixed"], m["B"]["game_fixed"]]
    ax.bar([0, 1], v2, color=[LIGHT, BLUE], width=w)
    for i, vv in enumerate(v2):
        ax.text(i, vv + 0.04, f"{vv:.4f}回", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["A", "B"])
    ax.set_ylim(0, 2.6); ax.set_ylabel("直った誤りの数（1試合、両チーム合わせて）")
    ax.set_title("直った数は B のほうが少ない", fontsize=12)
    save(fig, f"a{NO}_weight_vs_count.png", SRC)

    # ---- 図2：時刻ごとの直った w ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(10); ww = 0.38
    a_ = m["A"]["fixed_w_by_tenth_per_game"]; b_ = m["B"]["fixed_w_by_tenth_per_game"]
    ax.bar(x - ww / 2, a_, ww, color=LIGHT, label="A：q≥0.5 ならすぐ使う（既定）")
    ax.bar(x + ww / 2, b_, ww, color=BLUE, label="B：最後の1回を終盤まで残す")
    ax.axvline(7.0, color=GRAY, ls="--", lw=1)
    ax.text(7.05, max(max(a_), max(b_)) * 1.08, "t=0.75（終盤の始まり）", fontsize=8.5, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels([f"{i / 10:.1f}〜" for i in range(10)], fontsize=9)
    ax.set_xlabel("判定の時刻（試合の時間の割合。終盤は t≥0.75）")
    ax.set_ylabel("直った誤りの w（1試合、両チーム合わせて）")
    ax.set_ylim(0, max(max(a_), max(b_)) * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("B は前半で直す分を減らし、終盤で直す分を増やす")
    save(fig, f"a{NO}_by_time.png", SRC)

    # ---- 図3：置き方を変えたときの B の増え（%） ----
    fig, ax = plt.subplots(figsize=(11, 4.8))
    items = [("主な比べ", m), ("決まりの\n終盤\nt≥0.67", out["robust"]["rule_late_t0.67"]),
             ("決まりの\n終盤\nt≥0.8", out["robust"]["rule_late_t0.8"]),
             ("3回まで\n2回残す", out["robust"]["limit3_reserve2"]), ("3回まで\n1回残す", out["robust"]["limit3_reserve1"]),
             ("終盤の w\nを前半と\n同じに", out["robust"]["w_late_equals_early"])]
    items += [(f"種\n{s['seed']}", s) for s in seeds]
    v = [r["pct_team_game_fixed_w"] for _, r in items]
    cols_ = [BLUE] + [ORANGE] * 5 + [GRAY] * 5
    ax.bar(np.arange(len(v)), v, color=cols_, width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + (0.4 if vv >= 0 else -0.4), f"{vv:+.2f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(len(v))); ax.set_xticklabels([l for l, _ in items], fontsize=8)
    lo, hi = min(v + [0]), max(v + [0])
    ax.set_ylim(lo - 3, hi + 3)
    ax.set_ylabel("B の w の合計の増え（A に対する%）")
    ax.set_title("置き方を変えたときの、終盤まで残す決まりの増え（種は各200シーズン）")
    save(fig, f"a{NO}_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
