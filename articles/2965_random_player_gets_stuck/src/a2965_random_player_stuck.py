"""2965 詰む開け方がある面で、でたらめに扉を開ける遊ぶ人が詰む割合は何%なのか？（鍵と扉）

共通の場（場の種2961、100,000枚）の詰む面で、開けられる扉から同じ割合で1枚ずつ選ぶ遊ぶ人が詰む割合を、
開けた扉の組み合わせをたどって1枚ごとに出し、面で平均する。遊ぶ人の動きに乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_levels, solve, usable, field_check, rounded, FIELD_EXPECTED, mean_band, q_inv,
                    RES, DATA, save, C_TRAP, C_FRONT, INK, GRAY)

SRC = "出典：作成者が置いた架空のデータ（記事2965）。架空の面（乱数の種 2961）"

M = 40_000                     # 確かめで作る面の数
SEEDS = (296101, 296102, 296103)
ALT = {"出口をでたらめに選ぶ": dict(exit_rule="any"), "扉のない通り道を2本足す（輪あり）": dict(loops=2), "部屋15": dict(rooms=15),
       "部屋30": dict(rooms=30), "扉6・鍵6": dict(doors=6, keys=6), "扉7・鍵7": dict(doors=7, keys=7)}


def pc(b):
    """割合の［値, 下, 上］を%にする"""
    return [float(x) * 100 for x in b]


def wcsv(path, rows):
    """行の並びを csv に書く。［値, 下, 上］は3つの列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, (list, tuple)):
                d.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]})
            else:
                d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in d.values()) + "\n")


def check_field():
    got = field_check(); r = rounded(got)
    print("field_check", r == FIELD_EXPECTED, flush=True)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": r == FIELD_EXPECTED}


def walk_through(L, i, oneway=False):
    """別の作り：部屋を1つずつ歩いて着ける所を調べ、開けられる扉を1枚ずつ開けていく（区画の印は使わない）。
    返り値：着けるか、詰む開け方があるか、でたらめに開けるときの詰む割合、一方通行の扉を開けたあとも出口に着ける所の数、その扉を開けられる所の数"""
    par = L["parent"][i].tolist(); child = L["child"][i].tolist(); ex = int(L["exit"][i])
    dcol = dict(zip(child, L["dcol"][i].tolist())); ow = child[L["oneway"][i]] if oneway else -1
    keys = {}
    for r, c in zip(L["kroom"][i].tolist(), L["kcol"][i].tolist()):
        keys.setdefault(r, []).append(c)
    near = {r: [] for r in range(len(par))}                 # 部屋 r から行ける (部屋, 通る扉の向こう側の部屋。扉なしは0)
    for r in range(1, len(par)):
        dr = r if r in child else 0
        near[par[r]].append((r, dr))
        if r != ow:
            near[r].append((par[r], dr))
    for a, b in L["links"][i].tolist():
        near[a].append((b, 0)); near[b].append((a, 0))
    memo = {}

    def go(at, opened, got, held):
        if opened in memo:
            return memo[opened]
        seen, todo, front = {at}, [at], set()
        while todo:
            x = todo.pop()
            for y, dr in near[x]:
                if dr and dr not in opened:
                    front.add(dr)
                elif y not in seen:
                    seen.add(y); todo.append(y)
        held = held + [c for r in sorted(seen - got) for c in keys.get(r, [])]
        if ex in seen:
            memo[opened] = (True, 0.0); return memo[opened]
        can = [r for r in sorted(front) if ((par[r] in seen) != (r in seen)) and dcol[r] in held]
        ok, p = False, 0.0 if can else 1.0
        for r in can:
            h = list(held); h.remove(dcol[r])
            a, b = go(r if r == ow else at, opened | {r}, got | seen, h)
            ok |= a; p += b / len(can)
        memo[opened] = (ok, p); return memo[opened]

    ok, p = go(0, frozenset(), frozenset(), [])
    after = [v[0] for s, v in memo.items() if ow in s]
    return ok, ok and any(not v[0] for v in memo.values()), p, sum(after), len(after)


def play(**k):
    L = make_levels(**k); R = solve(L); u = usable(L, R)
    return L, R, u, u & R["trap"]


def summary(R, u, t):
    return {"levels": int(u.sum()), "trap_levels": int(t.sum()), "trap_share": pc(mean_band(R["trap"][u])),
            "stuck_in_trap": pc(mean_band(R["p"][t])), "stuck_in_all": pc(mean_band(R["p"][u]))}


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    L, R, u, t = play(); p = R["p"][t]
    out["main"] = {**summary(R, u, t), "median": float(q_inv(p, .5)) * 100, "q10": float(q_inv(p, .1)) * 100, "q90": float(q_inv(p, .9)) * 100,
                   "min": float(p.min()) * 100, "max": float(p.max()) * 100, "over_half": pc(mean_band(p > .5)), "under_tenth": pc(mean_band(p < .1))}
    k = len(p) // 1000; g = p[:k * 1000].reshape(k, 1000).mean(1) * 100
    out["main"]["mean_of_1000_levels"] = {"groups": k, "q10": float(q_inv(g, .1)), "q90": float(q_inv(g, .9))}
    edge = np.linspace(0, 1, 21); cnt, _ = np.histogram(p, edge)
    hist = [{"from_pct": int(round(a * 100)), "to_pct": int(round(b * 100)), "trap_levels": int(c), "share_pct": float(c / len(p) * 100)}
            for a, b, c in zip(edge[:-1], edge[1:], cnt)]
    wcsv(DATA / "stuck_hist.csv", hist)
    h = (L["kreg"] == 0).sum(1); by = []
    for q in range(1, 8):
        m = t & (h == q)
        by.append({"start_keys": q, "levels": int((u & (h == q)).sum()), "trap_levels": int(m.sum()),
                   "stuck_in_trap": pc(mean_band(R["p"][m])), "stuck_in_all": pc(mean_band(R["p"][u & (h == q)]))})
    out["by_start_keys"] = by; wcsv(RES / "by_start_keys.csv", by)
    print("main", round(time.time() - t0, 1), flush=True)

    # 別の作りとの照らし合わせ（はじめの500枚）
    bad = 0
    for i in range(500):
        a = walk_through(L, i)
        bad += not (a[0] == R["ok"][i] and a[1] == R["trap"][i] and abs(a[2] - R["p"][i]) < 1e-9)
    out["other_way"] = {"levels": 500, "mismatch": bad}
    print("別の作り 合わない数", bad, flush=True)
    del L, R

    rows = []; keep = {}
    for nm, kw in {"鍵8本（主な置き方と同じ）": {}, "鍵9本": dict(keys=9), "鍵10本": dict(keys=10), "鍵を手前に置く決まり": dict(place="front"), **ALT}.items():
        L, R, u, t = play(n=M, **kw); rows.append({"setting": nm, **summary(R, u, t)})
        if nm.startswith("鍵8") or nm in ("鍵9本", "鍵10本"):
            keep[nm] = (R["p"], t)
        print(nm, round(time.time() - t0, 1), flush=True)
    out["variants"] = rows; wcsv(RES / "variants.csv", rows)
    # 鍵を足しても詰む面のまま残った面だけを、足す前と比べる（はじめの8本の鍵の場所は同じ）
    p8, t8 = keep["鍵8本（主な置き方と同じ）"]; same = []
    for nm in ("鍵9本", "鍵10本"):
        q, tq = keep[nm]; b = t8 & tq; gone = t8 & ~tq
        same.append({"keys": nm, "still_trap": int(b.sum()), "no_longer_trap": int(gone.sum()), "before_still": pc(mean_band(p8[b])),
                     "after_still": pc(mean_band(q[b])), "before_gone": pc(mean_band(p8[gone]))})
    out["same_levels"] = same; wcsv(RES / "same_levels.csv", same)
    sd = []
    for s in SEEDS:
        L, R, u, t = play(n=M, seed=s); q = R["p"][t]
        sd.append({"seed": s, **summary(R, u, t), "median": float(q_inv(q, .5)) * 100, "min": float(q.min()) * 100, "max": float(q.max()) * 100})
    out["seeds"] = sd; wcsv(RES / "seeds.csv", sd)
    with open(RES / "a2965_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：詰む面ごとの、遊ぶ人が詰む割合の広がり
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.3)); y = [r["share_pct"] for r in hist]; x = [r["from_pct"] + 2.5 for r in hist]
    ax.bar(x, y, width=4.6, color=C_TRAP, label="詰む面（1枚ごとに詰む割合を出した）")
    top = max(y) * 1.22; ax.set_ylim(0, top); ax.set_xlim(0, 100)
    ax.axvline(m["stuck_in_trap"][0], color=INK, lw=1.4, label=f"平均 {m['stuck_in_trap'][0]:.1f}%")
    ax.axvline(m["median"], color=INK, lw=1.4, ls=":", label=f"真ん中 {m['median']:.1f}%")
    ax.set_xticks(range(0, 101, 10)); ax.set_xlabel("でたらめに開ける遊ぶ人が詰む割合（%）"); ax.set_ylabel(f"詰む面 {m['trap_levels']:,}枚のうち（%）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("同じ「詰む面」でも、詰む割合はほぼ0%からほぼ100%まである")
    save(fig, "a2965_spread.png", SRC + "。部屋20・扉8・鍵8、輪のない面")

    # 図2：初めに拾える鍵の数ごと
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = [r["start_keys"] for r in by]; v = np.array([r["stuck_in_trap"] for r in by])
    ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=C_TRAP, marker="o", lw=2, ecolor=INK, elinewidth=1, capsize=3,
                label="詰む面での平均（細い縦線は散らばりの幅）")
    for a, b in zip(x, v):
        ax.annotate(f"{b[0]:.1f}%", (a, b[2]), xytext=(4, 5), textcoords="offset points", ha="left", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['start_keys']}本\n({r['trap_levels']:,}枚)" for r in by], fontsize=9)
    ax.set_ylim(0, v[:, 2].max() * 1.2); ax.set_xlabel("扉を開けずに拾える鍵の数（かっこは詰む面の枚数）"); ax.set_ylabel("遊ぶ人が詰む割合の平均（%）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("初めに拾える鍵が1本から6本までは、多い詰む面ほど詰みにくい")
    save(fig, "a2965_by_start_keys.png", SRC + "。輪のない面。鍵が8本とも初めに拾える面には詰む面がない", y=-0.07)

    # 図3：置き方を変える
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3)); four = rows[:4]; lab = ["鍵8本", "鍵9本", "鍵10本", "8本を\n手前に置く"]
    for ax, key, tt, yl in ((axes[0], "trap_share", "詰む面は減る", "面のうち詰む面の割合（%）"),
                            (axes[1], "stuck_in_trap", "残った詰む面での割合は、鍵を足しても少ししか減らない", "詰む面で遊ぶ人が詰む割合の平均（%）")):
        for j, r in enumerate(four):
            a, lo, hi = r[key]
            ax.bar(j, a, width=.6, color=C_FRONT if j == 3 else C_TRAP, label={0: "でたらめに置く", 3: "手前に置く決まり"}.get(j))
            ax.errorbar(j, a, yerr=[[a - lo], [hi - a]], color=INK, lw=1, capsize=3); ax.text(j, hi + 1, f"{a:.1f}%", ha="center", fontsize=9.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 85); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=11)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a2965_placements.png", SRC + "。輪のない面。4つの置き方とも40,000枚ずつ作った面")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
