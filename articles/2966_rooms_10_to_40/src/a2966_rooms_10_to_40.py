"""2966 部屋を10から40に増やし、鍵と扉の数は同じにすると、詰む面の割合はどう動くのか？（鍵と扉）

共通の場（場の種2961、100,000枚）の部屋の数だけを10・15・20・30・40に変え、扉8・鍵8のまま、詰む面の割合を数える。
初めに拾える鍵の数ごとに分けた割合と、その内訳を部屋10にそろえた割合も出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_levels, solve, usable, field_check, rounded, FIELD_EXPECTED, mean_band, diff_band, ratio_band,
                    RES, DATA, save, C_TRAP, C_SAFE, C_NOSOL, INK)

SRC = "出典：作成者が置いた架空のデータ（記事2966）。架空の面（乱数の種 2961）"
ROOM_LIST = (10, 15, 20, 30, 40)

M = 40_000                     # 確かめで作る面の数
SEEDS = (296101, 296102, 296103)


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
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else "" if v is None else str(v) for v in d.values()) + "\n")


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


def run(**k):
    L = make_levels(**k); R = solve(L, play=False); return L, R, usable(L, R)


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    rows, by, tr, share, mix, first = [], [], {}, {}, {}, []
    for r in ROOM_LIST:
        L, R, u = run(rooms=r); t = u & R["trap"]; h = (L["kreg"] == 0).sum(1); nodoor = L["xreg"] == 0; tr[r] = R["trap"][u]
        rows.append({"rooms": r, "levels": int(u.sum()), "trap_levels": int(t.sum()), "trap_share": pc(mean_band(R["trap"][u])),
                     "made_nodoor": float(nodoor.mean()) * 100, "made_nosol": float((~nodoor & ~R["ok"]).mean()) * 100,
                     "made_trap": pc(mean_band(t)), "made_safe": float((u & ~t).mean()) * 100, "start_keys": list(mean_band(h[u])),
                     "start_rooms": list(mean_band((L["region"][u] == 0).sum(1))), "need_doors": list(mean_band(L["need"][u]))})
        for q in range(1, 9):
            m = u & (h == q); share[r, q] = R["trap"][m].mean(); mix[r, q] = m.sum() / u.sum()
            by.append({"rooms": r, "start_keys": q, "levels": int(m.sum()), "mix_pct": float(mix[r, q]) * 100, "trap_share": pc(mean_band(R["trap"][m])) if m.sum() >= 30 else [float(share[r, q]) * 100, None, None]})    # 30枚に満たない所は幅を付けない
        first += [{"rooms": r, "i": i + 1, "exit_room": int(L["exit"][i]), "need_doors": int(L["need"][i]), "start_keys": int(h[i]), "can_reach": int(R["ok"][i]),
                   "level": int(u[i]), "trap": int(t[i])} for i in range(100)]
        print("部屋", r, round(time.time() - t0, 1), flush=True)
    out["main"] = rows; out["by_start_keys"] = by
    out["change_10_to_40"] = pc(diff_band(tr[40], tr[10])); out["ratio_40_over_10"] = list(ratio_band(tr[40], tr[10]))
    out["steps"] = [{"from": a, "to": b, "change": pc(diff_band(tr[b], tr[a]))} for a, b in zip(ROOM_LIST[:-1], ROOM_LIST[1:])]
    # 初めに拾える鍵の数の内訳だけを、部屋10（または部屋40）にそろえる
    out["same_mix"] = [{"rooms": r, "mix_of_10": float(sum(mix[10, q] * share[r, q] for q in range(1, 9))) * 100,
                        "mix_of_40": float(sum(mix[40, q] * share[r, q] for q in range(1, 9))) * 100} for r in ROOM_LIST]
    wcsv(RES / "by_rooms.csv", rows); wcsv(RES / "by_start_keys.csv", by); wcsv(RES / "same_mix.csv", out["same_mix"]); wcsv(DATA / "first_100_levels.csv", first)

    bad = 0                                                     # 別の作り：部屋10と部屋40の、はじめの300枚ずつ
    for r in (10, 40):
        L = make_levels(n=300, rooms=r); R = solve(L, play=False)
        for i in range(300):
            a = walk_through(L, i); bad += not (a[0] == R["ok"][i] and a[1] == R["trap"][i])
    out["other_way"] = {"levels": 600, "mismatch": bad}; print("別の作り 合わない数", bad, flush=True)

    var = []
    for nm, k in {"主な置き方と同じ（扉8・鍵8）": {}, "出口をでたらめに選ぶ": dict(exit_rule="any"), "扉のない通り道を2本足す（輪あり）": dict(loops=2),
                  "鍵を手前に置く決まり": dict(place="front"), "鍵10本": dict(keys=10), "扉6・鍵6": dict(doors=6, keys=6)}.items():
        d = {"setting": nm}; e = {}
        for r in (10, 20, 40):
            L, R, u = run(n=M, rooms=r, **k); e[r] = R["trap"][u]; d[f"rooms{r}"] = pc(mean_band(e[r]))
        d["change_10_to_40"] = pc(diff_band(e[40], e[10])); var.append(d)
        print(nm, round(time.time() - t0, 1), flush=True)
    out["variants"] = var; wcsv(RES / "variants.csv", var)
    sd = []
    for s in SEEDS:
        d = {"seed": s}; e = {}
        for r in ROOM_LIST:
            L, R, u = run(n=M, rooms=r, seed=s); e[r] = R["trap"][u]; d[f"rooms{r}"] = pc(mean_band(e[r]))
        d["change_10_to_40"] = pc(diff_band(e[40], e[10])); sd.append(d)
        print("種", s, round(time.time() - t0, 1), flush=True)
    out["seeds"] = sd; wcsv(RES / "seeds.csv", sd)
    with open(RES / "a2966_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：部屋の数と詰む面の割合
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = np.array([r["trap_share"] for r in rows]); x = list(ROOM_LIST)
    ax.plot(x, v[:, 0], color=C_TRAP, marker="o", lw=2, label="詰む面の割合（散らばりの幅は点より小さい）")
    for a, b in zip(x, v[:, 0]):
        ax.annotate(f"{b:.1f}%", (a, b), xytext=(6, 7), textcoords="offset points", fontsize=9.5)
    ax.set_xticks(x); ax.set_xlim(8, 43); ax.set_ylim(0, 100); ax.set_xlabel("部屋の数（扉8枚・鍵8本のまま）"); ax.set_ylabel("面のうち詰む面の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("部屋を増やすと、詰む面の割合は下がる")
    save(fig, "a2966_share_by_rooms.png", SRC + "。面＝出口までに扉があり、着ける開け方が1つはある面。輪のない面", y=-0.03)

    # 図2：作った全部の内訳
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); left = np.zeros(5); y = np.arange(5)[::-1]
    for key, c, nm, hatch in (("made_trap", C_TRAP, "詰む面", None), ("made_safe", C_SAFE, "詰まない面", None), ("made_nosol", C_NOSOL, "着けない面（捨てる）", None),
                              ("made_nodoor", C_NOSOL, "扉なしの面（捨てる）", "///")):
        w = np.array([r[key][0] if isinstance(r[key], list) else r[key] for r in rows])
        ax.barh(y, w, left=left, color=c, hatch=hatch, edgecolor="white", label=nm, height=.62)
        for yy, a, b in zip(y, left, w):
            if b > 4:
                ax.text(a + b / 2, yy, f"{b:.1f}%", ha="center", va="center", fontsize=9, color=INK if key in ("made_nosol", "made_nodoor") else "white",
                        bbox=dict(facecolor=C_NOSOL, edgecolor="none", pad=1) if hatch else None)
        left += w
    ax.set_yticks(y); ax.set_yticklabels([f"部屋{r}" for r in ROOM_LIST]); ax.set_xlim(0, 100); ax.set_xlabel("作った100,000枚のうち（%）")
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.14), columnspacing=1.2); ax.set_title("捨てた面も入れて見ると、詰む面がいちばん多いのは部屋15")
    save(fig, "a2966_all_made.png", SRC + "。輪のない面", y=-0.08)

    # 図3：初めに拾える鍵の数ごと
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25])); ax = axes[0]
    a = np.array([r["start_keys"][0] for r in rows]); ax.plot(x, a, color=INK, marker="o", lw=1.8, label="平均の本数")
    for p, q in zip(x, a):
        ax.annotate(f"{q:.2f}本", (p, q), xytext=(4, -14), textcoords="offset points", ha="left", fontsize=9)
    ax.set_ylim(0, 5); ax.set_xticks(x); ax.set_xlim(7, 46); ax.set_xlabel("部屋の数"); ax.set_ylabel("扉を開けずに拾える鍵（本）"); ax.set_title("初めに拾える鍵が増える", fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax = axes[1]
    for q, ls, mk in ((1, "-", "o"), (2, "--", "s"), (3, "-.", "^"), (4, ":", "D")):
        z = [share[r, q] * 100 for r in ROOM_LIST]; ax.plot(x, z, color=C_TRAP, ls=ls, marker=mk, lw=1.8, label=f"{q}本")
        ax.text(41.2, z[-1], f"{z[-1]:.1f}%", va="center", fontsize=9)
    ax.set_xticks(x); ax.set_xlim(8, 46); ax.set_ylim(0, 100); ax.set_xlabel("部屋の数"); ax.set_ylabel("詰む面の割合（%）")
    ax.legend(title="初めに拾える鍵", frameon=False, fontsize=9, ncol=2, loc="lower left"); ax.set_title("拾える鍵が同じ面どうしなら、動きは小さい", fontsize=11.5)
    fig.tight_layout(); save(fig, "a2966_by_start_keys.png", SRC + "。右の図は、面のうち初めに拾える鍵が1〜4本のものを本数ごとに分けた。輪のない面")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
