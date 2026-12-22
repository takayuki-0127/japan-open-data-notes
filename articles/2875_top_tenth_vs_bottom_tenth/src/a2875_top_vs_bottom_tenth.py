"""2875 腕前が上位1割の組の全部解ける割合は何%で、謎を2つ増やすと、上位1割と下位1割の差は広がるのか？（謎解きの催し）

催しごとに腕前の順で上から100組・下から100組をとる。謎8つと10個（1つの平均6分のまま）。場の種2865（場面の乱数は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, LIMIT, TEAMS, make_field, own_time, can_solve, play, solved, all_done, per_run, mean_band, ratio_band, q_inv,
                    save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

R = lambda x, n=4: c.round_half_up(x, n)
SRC = "出典：作成者が置いた架空のデータ（記事2875、場の乱数の種 2865）"


def band(v, k=1.0):
    """催しごとの値 v の平均と、500回の散らばりから出した幅（k 倍して返す）"""
    m, lo, hi = mean_band(v)
    return {"mean": R(k * m), "lo": R(k * lo), "hi": R(k * hi)}


pct = lambda x: band(per_run(x), 100)                             # 割合（%）
dif = lambda a, b: band(per_run(a) - per_run(b), 100)             # 割合の差（ポイント。同じ催しどうし）
run8 = lambda v: [R(100 * q_inv(v, q)) for q in (.1, .9)]         # 1回の催しの10%点・90%点


def base(F, n=c.N, mean=c.MEAN, p=c.P, sp=c.SKILL_P, st=c.SKILL_T, sd=c.SD_T, limit=LIMIT):
    """順に解く催し（ヒントなし）で、時間内に全部解けたか"""
    return all_done(play(own_time(F, n, mean, st, sd), can_solve(F, n, p, sp), limit=limit), limit)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok, flush=True)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(out):
    with open(RES / "a2875_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


sg = lambda v, n=2: f"{R(v, n):+.{n}f}".replace("-", "−")
err = lambda bs: [[b["mean"] - b["lo"] for b in bs], [b["hi"] - b["mean"] for b in bs]]


SETS = (("main", "主な場", {}), ("no_limit", "制限時間なし", None), ("same48", "合計48分のまま10個", dict(total=48.)), ("sp1.2", "腕前の効き1.2", dict(sp=1.2)),
        ("sp0.4", "腕前の効き0.4", dict(sp=.4)), ("p1", "どの謎も解ける（割合10割）", dict(p=1)))


def tenths(F):
    """催しごとに、腕前の上から100組・下から100組の印"""
    rk = np.argsort(np.argsort(F["theta"].reshape(-1, TEAMS), 1), 1)
    return rk >= TEAMS - 100, rk < 100


def part(x, m):
    """催しごとの、印の付いた100組の平均"""
    return np.where(m, np.asarray(x, float).reshape(-1, TEAMS), 0).sum(1) / 100


def done(F, n, kw):
    """謎 n 個を全部解けたか。kw が None なら制限時間なし"""
    if kw is None:
        return can_solve(F, n).all(1)
    kw = dict(kw); total = kw.pop("total", None)
    return base(F, n, **({"mean": total / n} if total else {}), **kw)


def smooth(F, n, sp=c.SKILL_P, limit=LIMIT):
    """散らばりを減らした数え方：解けるかの乱数の代わりに、その組の1つの解ける割合の n 乗を使う（時間は同じ乱数）"""
    q = c.p_of(F["theta"], c.P, sp) ** n
    return q if limit is None else q * (own_time(F, n).sum(1) <= limit)


def verdict(b):
    return "広がる" if b["lo"] > 0 else "縮む" if b["hi"] < 0 else "どちらとも言えない"


def change(f, tb):
    """謎の数 n→組ごとの値 f から、8つと10個の上位・下位・差と、差の変わり方"""
    v = {n: tuple(part(f(n), m) for m in tb) for n in (8, 10)}; ch = band((v[10][0] - v[10][1]) - (v[8][0] - v[8][1]), 100)
    return v, {**{str(n): {"top": band(a, 100), "bottom": band(b, 100), "gap": band(a - b, 100)} for n, (a, b) in v.items()}, "gap_change": ch, "verdict": verdict(ch)}


def main():
    t0 = time.time(); out = start(); F = make_field(); tb = tenths(F); out["settings"] = {}
    for k, name, kw in SETS:
        v, s = change(lambda n: done(F, n, kw), tb); out["settings"][k] = {"name": name, **s}
        if k == "main":
            keep = v; dg = (v[10][0] - v[10][1]) - (v[8][0] - v[8][1]); one = c.p_of(F["theta"])
            out["main_more"] = {"ratio_top_over_bottom": {str(n): dict(zip(("ratio", "lo", "hi"), [R(x) for x in ratio_band(*v[n])])) for n in v},
                                "gap_change_run_q10_q90": run8(dg), "runs_gap_wider": int((dg > 1e-9).sum()), "runs_gap_same": int((abs(dg) <= 1e-9).sum()), "runs_gap_narrower": int((dg < -1e-9).sum()),
                                "drop_top": band(v[8][0] - v[10][0], 100), "drop_bottom": band(v[8][1] - v[10][1], 100),
                                "one_puzzle_rate_pct": {"top": R(100 * part(one, tb[0]).mean()), "bottom": R(100 * part(one, tb[1]).mean())}}
    print("settings", round(time.time() - t0, 1), flush=True)
    out["smooth_change_8_to_10"] = {}
    for k, sp, L in (("main", c.SKILL_P, LIMIT), ("no_limit", c.SKILL_P, None), ("sp1.2", 1.2, LIMIT), ("sp0.4", .4, LIMIT)):
        s = change(lambda n: smooth(F, n, sp, L), tb)[1]; out["smooth_change_8_to_10"][k] = {"gap_change": s["gap_change"], "verdict": s["verdict"]}
    out["smooth_by_n"] = []
    for n in (4, 6, 8, 10, 12):
        x = smooth(F, n); a, b = part(x, tb[0]), part(x, tb[1]); out["smooth_by_n"].append({"n": n, "top": band(a, 100), "bottom": band(b, 100), "gap": band(a - b, 100)})
    out["remake"] = []
    for sd in (286501, 286502, 286503):
        G = make_field(sd); g = tenths(G)
        out["remake"].append({"seed": sd, **{k: change(lambda n: done(G, n, kw), g)[1]["gap_change"] for k, _, kw in SETS if k in ("main", "no_limit", "sp0.4")}})
    dump(out); S = out["settings"]
    wcsv(RES / "by_setting.csv", ["setting", "top_8", "bottom_8", "gap_8", "top_10", "bottom_10", "gap_10", "gap_change", "lo", "hi", "verdict"],
         [[s["name"], *[s[n][k]["mean"] for n in ("8", "10") for k in ("top", "bottom", "gap")], *s["gap_change"].values(), s["verdict"]] for s in S.values()])
    wcsv(RES / "smooth_by_n.csv", ["n", "top", "bottom", "gap", "gap_lo", "gap_hi"], [[x["n"], x["top"]["mean"], x["bottom"]["mean"], *x["gap"].values()] for x in out["smooth_by_n"]])
    wcsv(DATA / "events_top_bottom.csv", ["event", "top_8", "bottom_8", "top_10", "bottom_10"],
         [[i + 1, *[int(round(100 * keep[n][j][i])) for n in (8, 10) for j in (0, 1)]] for i in range(c.RUNS)])

    fig, ax = plt.subplots(figsize=(8.4, 4.5)); it = [S[k] for k in ("same48", "sp1.2", "main", "sp0.4", "no_limit")]
    for i, s in enumerate(it):
        b = s["gap_change"]; cl = {"広がる": ORANGE, "縮む": BLUE}.get(s["verdict"], GRAY)
        ax.plot([b["lo"], b["hi"]], [i, i], color=cl, lw=7, alpha=.45, solid_capstyle="butt"); ax.plot(b["mean"], i, "o", color=cl, ms=8); ax.text(1.45, i, f"{sg(b['mean'])}　{s['verdict']}", va="center", fontsize=9.5, color=INK if cl == GRAY else cl)
    ax.axvline(0, color=INK, lw=1, ls="--"); ax.set_yticks(range(len(it))); ax.set_yticklabels([s["name"] for s in it]); ax.set_xlim(-2.4, 3.6); ax.set_ylim(-.6, len(it) - .4); ax.set_xticks([-2, -1, 0, 1])
    ax.set_xlabel("謎を8つから10個にしたときの、上位1割と下位1割の差の変わり方（ポイント）"); ax.set_title("差が広がるか縮むかは、置き方で入れかわる")
    save(fig, "a2875_gap_change.png", SRC + f"。帯は500回の散らばりから出した幅。どの謎も解ける置き方（{sg(S['p1']['gap_change']['mean'])}ポイント）は枠の外", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.8)); ns = [x["n"] for x in out["smooth_by_n"]]
    for k, cl, lb, dy in (("top", BLUE, "上位1割", 3), ("gap", INK, "差（上位−下位）", -7), ("bottom", ORANGE, "下位1割", 3)):
        y = [x[k]["mean"] for x in out["smooth_by_n"]]; ax.plot(ns, y, "o--" if k == "gap" else "o-", color=cl, lw=2, label=lb)
        for n, v in zip(ns, y):
            ax.text(n, v + dy, f"{R(v, 1):.1f}", ha="center", fontsize=9, color=cl)
    ax.set_ylim(0, 108); ax.set_xlim(3.4, 12.6); ax.set_xticks(ns); ax.set_xlabel("謎の数（1つの平均6分のまま）"); ax.set_ylabel("全部解けた組の割合（%）・差（ポイント）"); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .33), fontsize=9.5)
    ax.set_title("差は謎8つのあたりで頭打ちになり、12個では縮む")
    save(fig, "a2875_by_number.png", SRC + "。制限時間60分、散らばりを減らした数え方の値", y=-.03)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for dx, n, al in ((-.19, "8", 1), (.19, "10", .5)):
        for j, (k, cl) in enumerate((("top", BLUE), ("bottom", ORANGE))):
            v = S["main"][n][k]["mean"]; ax.bar(j + dx, v, .36, color=cl, alpha=al); ax.text(j + dx, v + 1.5, f"{R(v, 2):.2f}%\n（{n}{'つ' if n == '8' else '個'}）", ha="center", fontsize=9.5)
    q = out["main_more"]["ratio_top_over_bottom"]; ax.text(.98, .72, f"差：{R(S['main']['8']['gap']['mean'], 2):.2f}→{R(S['main']['10']['gap']['mean'], 2):.2f}ポイント\n比：{R(q['8']['ratio'], 1):.1f}→{R(q['10']['ratio'], 1):.1f}倍", transform=ax.transAxes, ha="right", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["上位1割の組", "下位1割の組"]); ax.set_ylim(0, 102); ax.set_ylabel("60分で全部解けた組の割合（%）"); ax.set_title("差はほぼ同じでも、比は大きく開く")
    save(fig, "a2875_top_bottom.png", SRC + "。謎8つと10個、500回の平均", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
