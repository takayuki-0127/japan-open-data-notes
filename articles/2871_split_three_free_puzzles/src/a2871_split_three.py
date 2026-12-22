"""2871 どの順でもよい謎を3つまぜて、4人の組が手分けして解くと、全部を順に解く決まりより何分早く終わるのか？

共通の場（場の種2865）。4〜6番目の3つを同時に開く。どの謎も必ず解けると置いて、終わる時刻を比べる。足した乱数はない。
"""
import csv
import json
from common import *

R6 = lambda v: [round_half_up(x, 6) for x in v]
PC = lambda x: R6(100 * z for z in mean_band(per_run(x)))                       # 割合（%）と幅
MB = lambda x: R6(mean_band(per_run(x)))                                        # 平均と幅
DF = lambda a, b: R6(100 * z for z in mean_band(per_run(a) - per_run(b)))       # 割合の差（ポイント）と幅
DM = lambda a, b: R6(mean_band(per_run(a) - per_run(b)))                        # 平均の差と幅
REMAKE = (286501, 286502, 286503, 286504, 286505)                               # 場を作り直す種（5通り）


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def fmt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def check_field():
    got = field_check()
    assert got == FIELD_EXPECTED, got
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2871）。1,000組×500回、謎8つ・平均6分、どの謎も必ず解けると置く"
POWERS = (0., .25, .5, .75, 1., 1.25)          # 少人数で解く速さ＝(人数÷4) の何乗か


def split_time(T3, g, m=4):
    """3つの謎を4人で手分けする時間。始めは2・1・1人、1つ解けたら2・2人、残り1つは4人（手の空いた人は残りへ移る）"""
    w = T3.copy(); t = np.zeros(len(w)); live = np.ones_like(w, bool); row = np.arange(len(w))
    for k in (3, 2, 1):
        rank = np.where(live, np.cumsum(live, 1), 0)          # 残りの中で何番目か
        men = {3: np.array([0, 2, 1, 1.]), 2: np.array([0, 2, 2, 0.]), 1: np.array([0, 4., 0, 0])}[k][rank]
        v = np.where(live, (np.maximum(men, 1e-9) / m) ** g, 1); need = np.where(live, w / v, np.inf)
        j = need.argmin(1); d = need[row, j]; t += d; w = np.where(live, w - d[:, None] * v, 0); live[row, j] = False
    return t


def stay_time(T3, g):
    """手の空いた人が移らない：2・1・1人のまま、いちばん遅い1つが終わるまで"""
    return (T3 / (np.array([2, 1, 1.]) / 4) ** g).max(axis=1)


def clean(x):
    """順に解く時間との差。計算の端数（1億分の1分より小さい差）は0にする"""
    return np.where(np.abs(x) < 1e-8, 0.0, x)


def main():
    out = {"field_check": check_field()}
    F = make_field(); T, S = own_time(F), can_solve(F).all(1); del F
    s, t3 = T.sum(1), T[:, 3:6]; q3 = t3.sum(1); a = s <= LIMIT
    out["in_order"] = {"total_min": MB(s), "three_min": MB(q3), "all60_p1": PC(a), "all60_p90": PC(a & S)}
    out["by_power"] = []; keep = {}
    for g in POWERS:
        r = {"power": g, "speed_1": .25 ** g, "speed_2": .5 ** g}
        for name, fn in (("move", split_time), ("stay", stay_time)):
            q = fn(t3, g); d = clean(q3 - q); e = s - d; keep[name, g] = d
            r[name] = {"three_min": MB(q), "earlier_min": MB(d), "later_teams_pct": PC(d < 0), "all60_p1": PC(e <= LIMIT), "all60_p1_diff": DF(e <= LIMIT, a),
                       "all60_p90": PC((e <= LIMIT) & S), "all60_p90_diff": DF((e <= LIMIT) & S, a & S)}
        out["by_power"].append(r)
    d = keep["move", .5]; out["main"] = {"earlier_min": MB(d), "team_10_50_90": R6(q_inv(d, z) for z in (.1, .5, .9)), "earlier_share_of_three_pct": R6([100 * d.mean() / q3.mean()])[0],
                                         "one_run_10_90": R6(q_inv(per_run(d), z) for z in (.1, .9))}
    wcsv(RES / "by_power.csv", [{"power": r["power"], "speed_2": r["speed_2"], "speed_1": r["speed_1"], **{f"{n}_{k}_{e}": x for n in ("move", "stay") for k, v in r[n].items() for e, x in zip(("mean", "low", "high"), v)}} for r in out["by_power"]])
    wcsv(DATA / "runs_minutes.csv", [{"run": i + 1, "in_order_total": float(x), **{f"earlier_power_{g:g}": float(z) for g, z in zip(POWERS, v)}} for i, (x, *v) in enumerate(zip(per_run(s), *[per_run(keep["move", g]) for g in POWERS]))])
    out["remake"] = {}
    for sd in REMAKE:
        G = make_field(sd); U = own_time(G)[:, 3:6]; del G; k = U.sum(1)
        out["remake"][str(sd)] = {**{f"move_{g:g}": MB(clean(k - split_time(U, g))) for g in POWERS}, "stay_0.5": MB(clean(k - stay_time(U, .5)))}
    finish("a2871_main.json", out)

    # 図1：速さの置き方と、早く終わる分
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.array(POWERS)
    for n, c, mk, l in (("move", BLUE, "o", "手の空いた人が残りの謎へ移る"), ("stay", ORANGE, "s", "手の空いた人は移らない")):
        y = [r[n]["earlier_min"][0] for r in out["by_power"]]; ax.plot(x, y, marker=mk, color=c, label=l)
        for i, (p, v) in enumerate(zip(x, y)):
            if n == "stay" and i == 0: continue                    # 0乗では2つが同じ値
            ax.annotate(fmt(v).replace("-", "−"), (p, v), textcoords="offset points", xytext=(6, 7) if n == "move" else (-8, -5 if i == 2 else -15), ha="left" if n == "move" else "right", fontsize=9)
    ax.axhline(0, color=INK, lw=.8, zorder=0); ax.set_ylim(-30, 13); ax.set_xlim(-.18, 1.45); ax.set_xticks(x)
    ax.set_xticklabels([f"{r['power']:g}乗\n1人で{fmt(r['speed_1'])}倍" for r in out["by_power"]], fontsize=9); ax.set_xlabel("少人数で解く速さの置き方（4人のとき＝1倍）"); ax.set_ylabel("順に解くより早く終わる分（分）\n（0より下は、遅くなる分）", linespacing=1.5)
    ax.legend(frameon=False, fontsize=9); ax.set_title("何分早いかは、少人数で解く速さの置き方でほぼ決まる"); save(fig, "a2871_by_speed.png", SRC)

    # 図2：組ごとの散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2)); bins = np.arange(-10, 20.5, .5)
    for n, c, l in (("stay", ORANGE, "移らない"), ("move", BLUE, "残りの謎へ移る")):
        ax.hist(np.clip(keep[n, .5], -9.99, 19.99), bins=bins, weights=np.full(len(d), 100 / len(d)), histtype="stepfilled", alpha=.6, color=c, label=l)
    ax.axvline(0, color=INK, lw=.8); ax.set_xlabel("順に解くより早く終わる分（分、両端は外側もまとめた）"); ax.set_ylabel("組の割合（%）"); ax.legend(frameon=False)
    ax.set_title("組ごとの早さ（1人で0.5倍・2人で0.71倍の置き方）"); save(fig, "a2871_team_spread.png", SRC)

    # 図3：時間内に全部解ける割合の上がり
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(len(POWERS))
    for o, k, c, l in ((-.2, "all60_p1_diff", BLUE, "どの謎も必ず解ける"), (.2, "all60_p90_diff", LIGHT, "解ける割合9割")):
        y = [r["move"][k][0] for r in out["by_power"]]; ax.bar(x + o, y, .38, color=c, label=l)
        for i in x: ax.text(i + o, y[i] + (.25 if y[i] >= 0 else -.9), fmt(y[i]).replace("-", "−"), ha="center", fontsize=8.5)
    ax.axhline(0, color=INK, lw=.8); ax.set_ylim(-10, 15); ax.set_xticks(x); ax.set_xticklabels([f"{g:g}乗" for g in POWERS]); ax.set_xlabel("少人数で解く速さの置き方（(人数÷4) の何乗か）"); ax.set_ylabel("60分で全部解ける割合の上がり\n（ポイント）", linespacing=1.5)
    ax.legend(frameon=False, fontsize=9); ax.set_title("解けない謎がある置き方では、手分けで上がる分は小さい"); save(fig, "a2871_all_solved.png", SRC.replace("、どの謎も必ず解けると置く", "・60分、手の空いた人は残りの謎へ移る"))


if __name__ == "__main__":
    main()
