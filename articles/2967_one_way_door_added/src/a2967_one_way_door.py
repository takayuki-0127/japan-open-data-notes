"""2967 開けると戻れない一方通行の扉を1つ入れると、詰む面の割合は何ポイント上がるのか？（鍵と扉）

共通の場（場の種2961、100,000枚）の扉8枚のうち、でたらめに選んだ1枚を、通ると戻れない扉に変え、詰む面の割合を変える前と比べる。
一方通行にした扉が、出口への道にあるか、寄り道にあるかで分けて数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_levels, solve, usable, field_check, rounded, FIELD_EXPECTED, mean_band, diff_band,
                    RES, DATA, save, C_TRAP, INK)

SRC = "出典：作成者が置いた架空のデータ（記事2967）。架空の面（乱数の種 2961）"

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


def on_path(L):
    """一方通行にする扉が、入口から出口への道の上にあるか（出口から入口へ、扉を1枚ずつ戻って調べる）"""
    n = len(L["exit"]); ar = np.arange(n); x = L["xreg"].copy(); on = np.zeros(n, bool)
    for _ in range(L["doors"]):
        on |= (x > 0) & (x - 1 == L["oneway"]); x = np.where(x > 0, L["ea"][ar, np.maximum(x - 1, 0)], 0)
    return on


def both_ways(**k):
    L = make_levels(**k); A, B = solve(L, False, False), solve(L, True, False); return L, A, B, usable(L, A), usable(L, B)


def compare(L, A, B, ua, ub):
    """全部と、扉の場所ごとの、変える前・変えた後・差。場所ごとは、前も後も「面」だったものだけで1枚ごとに引く"""
    on = on_path(L); b = ua & ub; d = B["trap"].astype(float) - A["trap"]; r = {
        "levels_before": int(ua.sum()), "levels_after": int(ub.sum()), "before": pc(mean_band(A["trap"][ua])), "after": pc(mean_band(B["trap"][ub])),
        "rise": pc(diff_band(B["trap"][ub], A["trap"][ua])), "both_levels": int(b.sum()), "both_rise": pc(mean_band(d[b])),
        "lost_levels": int((ua & ~ub).sum()), "lost_share": pc(mean_band(~B["ok"][ua]))}
    for nm, m in (("side", ~on), ("path", on)):
        x = b & m
        r.update({nm + "_levels": int(x.sum()), nm + "_mix": float(x.sum() / b.sum()) * 100, nm + "_before": pc(mean_band(A["trap"][x])),
                  nm + "_after": pc(mean_band(B["trap"][x])), nm + "_rise": pc(mean_band(d[x])),
                  nm + "_up": int((d[x] > 0).sum()), nm + "_down": int((d[x] < 0).sum()), nm + "_lost": int((ua & ~ub & m).sum())})
    return r


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    L, A, B, ua, ub = both_ways(); out["main"] = compare(L, A, B, ua, ub); on = on_path(L)
    print("main", round(time.time() - t0, 1), flush=True)
    # 必ず通る扉の数ごと：一方通行の扉が寄り道に当たる割合が変わる
    nd = []
    for q in range(1, 6):
        m = L["need"] == q; b = ua & ub & m
        nd.append({"need_doors": q, "levels_both": int(b.sum()), "side_mix": pc(mean_band(~on[b])), "before": pc(mean_band(A["trap"][b])),
                   "after": pc(mean_band(B["trap"][b])), "rise": pc(mean_band(B["trap"][b].astype(float) - A["trap"][b]))})
    out["by_need"] = nd; wcsv(RES / "by_need.csv", nd)

    # 別の作り（はじめの500枚。一方通行あり）。寄り道の一方通行の扉を開けたあと、出口に着ける所が残るかも数える
    bad = side_open = side_ok = closed = closed_new = 0
    for i in range(500):
        a = walk_through(L, i, True); bad += not (a[0] == B["ok"][i] and a[1] == B["trap"][i])
        if ua[i] and not on[i]:
            side_open += a[4] > 0; side_ok += a[3]
            if a[4] == 0:
                closed += 1; closed_new += B["trap"][i] != A["trap"][i]
    out["other_way"] = {"levels": 500, "mismatch": bad, "side_levels_openable": int(side_open), "side_open_still_ok_states": int(side_ok),
                        "side_levels_never_open": int(closed), "never_open_changed": int(closed_new)}
    print("別の作り", out["other_way"], flush=True)
    rows = [{"i": i + 1, "exit_room": int(L["exit"][i]), "oneway_door_room": int(L["child"][i, L["oneway"][i]]), "on_path": int(on[i]), "level_before": int(ua[i]),
             "level_after": int(ub[i]), "trap_before": int(A["trap"][i]), "trap_after": int(B["trap"][i])} for i in range(200)]
    wcsv(DATA / "first_200_levels.csv", rows); del L, A, B

    var = []
    for nm, k in {"主な置き方と同じ（鍵8本・1色）": {}, "鍵9本": dict(keys=9), "鍵10本": dict(keys=10), "鍵を手前に置く決まり": dict(place="front"), "2色": dict(colors=2), "4色": dict(colors=4),
                  **{a: b for a, b in ALT.items() if "loops" not in b}}.items():
        var.append({"setting": nm, **compare(*both_ways(n=M, **k))}); print(nm, round(time.time() - t0, 1), flush=True)
    out["variants"] = var; wcsv(RES / "variants.csv", var)
    sd = [{"seed": s, **compare(*both_ways(n=M, seed=s))} for s in SEEDS]
    out["seeds"] = sd; wcsv(RES / "seeds.csv", sd)
    with open(RES / "a2967_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：場所の違いの説明
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, side in zip(axes, (True, False)):
        ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
        rooms = {"入口": (.3, 3.2), "部屋": (4.0, 3.2), "出口": (7.7, 3.2), "寄り道\nの部屋": (4.0, .4)}
        for nm, (x, y) in rooms.items():
            ax.add_patch(Rectangle((x, y), 2, 1.5, fill=False, ec=INK, lw=1.6)); ax.text(x + 1, y + .75, nm, ha="center", va="center", fontsize=11)
        ax.plot([2.3, 4.0], [3.95, 3.95], color=INK, lw=1.4); ax.plot([6.0, 7.7], [3.95, 3.95], color=INK, lw=1.4); ax.plot([5, 5], [3.2, 1.9], color=INK, lw=1.4)
        for x, y, one in ((3.15, 3.95, not side), (6.85, 3.95, False), (5, 2.55, side)):
            w, h = (.16, .8) if y > 3 else (.8, .16)
            ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=C_TRAP if one else "white", ec=INK, lw=1.2, zorder=3))
        if side:
            ax.annotate("", (5.75, 2.0), (5.75, 3.1), arrowprops=dict(arrowstyle="-|>", color=C_TRAP, lw=2)); ax.text(6.05, 2.45, "一方通行の扉\n開けたら、出口へは戻れない", fontsize=9.5, va="center")
        else:
            ax.annotate("", (3.75, 4.75), (2.55, 4.75), arrowprops=dict(arrowstyle="-|>", color=C_TRAP, lw=2)); ax.text(3.15, 5.0, "一方通行の扉\n戻れないが、出口はこの先", fontsize=9.5, ha="center", va="bottom")
        ax.set_title("寄り道の扉が一方通行" if side else "出口への道の扉が一方通行", fontsize=12, y=1.04)
    fig.tight_layout(); save(fig, "a2967_where_is_the_door.png", "作成者が描いた説明の図（白い四角の印はふつうの扉、色つきの印は一方通行の扉）", y=.02)

    # 図2：扉の場所ごとの、変える前と後
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.4)); g = [("before", "after", f"全部\n({m['levels_before']:,}枚→{m['levels_after']:,}枚)"),
        ("side_before", "side_after", f"寄り道の扉を変えた\n({m['side_levels']:,}枚)"), ("path_before", "path_after", f"出口への道の扉を変えた\n({m['path_levels']:,}枚)")]
    for j, (a, b, _) in enumerate(g):
        for dx, key, kw, nm in ((-.19, a, dict(facecolor="white", edgecolor=C_TRAP, hatch="///"), "変える前"), (.19, b, dict(facecolor=C_TRAP, edgecolor=C_TRAP), "1枚を一方通行に変えた後")):
            v, lo, hi = m[key]; ax.bar(j + dx, v, width=.35, lw=1.4, label=nm if j == 0 else None, **kw)
            ax.errorbar(j + dx, v, yerr=[[v - lo], [hi - v]], color=INK, lw=1, capsize=3); ax.text(j + dx, hi + 1.3, f"{v:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([z[2] for z in g], fontsize=9.5); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("面のうち詰む面の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center"); ax.set_title("上がった分は、寄り道の扉を変えた面から来る")
    save(fig, "a2967_side_or_path.png", SRC + "。場所ごとの棒は、変える前も後も「面」だったものだけで数えた。輪のない面", y=-0.05)

    # 図3：置き方を変えたときの上がり方
    order = ["主な置き方と同じ（鍵8本・1色）", "鍵9本", "鍵10本", "鍵を手前に置く決まり", "2色", "4色"]; lab = ["鍵8本", "鍵9本", "鍵10本", "8本を手前\nに置く", "2色", "4色"]
    v = {r["setting"]: r for r in var}; fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for dx, key, kw, nm in ((-.19, "side_rise", dict(facecolor=C_TRAP, edgecolor=C_TRAP), "寄り道の扉を変えた面"), (.19, "path_rise", dict(facecolor="white", edgecolor=C_TRAP, hatch="..."), "出口への道の扉を変えた面")):
        for j, s in enumerate(order):
            a, lo, hi = v[s][key]; ax.bar(j + dx, a, width=.35, lw=1.4, label=nm if j == 0 else None, **kw)
            if a:
                ax.errorbar(j + dx, a, yerr=[[a - lo], [hi - a]], color=INK, lw=1, capsize=3)
            ax.text(j + dx, hi + 1, f"{a:.1f}" if a else "0", ha="center", fontsize=9)
    ax.set_xticks(range(6)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 80); ax.set_ylabel("詰む面の割合の上がり（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("鍵を多く置いた面ほど大きく上がり、出口への道の扉は色があるときだけ上がる", fontsize=12)
    save(fig, "a2967_rise_by_setting.png", SRC + "。輪のない面。40,000枚ずつ作り、変える前も後も「面」だったもので1枚ごとに引いた", y=-0.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
