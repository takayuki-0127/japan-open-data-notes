"""2961 どの鍵でもどの扉も開く決まりで、鍵が扉と同じ数の面は、開ける順しだいで詰む面が何%あるのか？（鍵と扉）

共通の場（場の種2961、部屋20・扉8・鍵8、100,000枚）で、1枚ごとに全部の開け方を調べ、
出口に着ける面のうち、開ける順しだいで着けなくなる面（詰む面）の割合を数える。
入口から扉を開けずに拾える鍵の数で分けた割合と、出口・部屋の数・輪などの置き方を変えた割合も出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2961
SRC = "出典：作成者が置いた架空のデータ（記事%d、乱数の種 2961）" % NO
M = 40_000                                 # 置き方を変えた確かめの枚数
ALT = [("出口をでたらめに選ぶ", dict(exit_rule="any")), ("輪を2本足す", dict(loops=2)), ("部屋15", dict(rooms=15)), ("部屋30", dict(rooms=30)),
       ("扉6・鍵6", dict(doors=6, keys=6)), ("扉7・鍵7", dict(doors=7, keys=7))]
REMAKE = (296101, 296102, 296103)          # 場を作り直す確かめの種


def run(**k):
    """面を作って全部の開け方を調べる。返り値：面の作り、調べた結果、「面」の印"""
    L = make_levels(**k); R = solve(L, play=False)
    return L, R, usable(L, R)


def pc(b):
    """割合［平均, 幅の下, 幅の上］を % にする"""
    return [100 * x for x in b]


def share(R, u):
    """「面」のうちの詰む面の割合（%）と幅"""
    return pc(mean_band(R["trap"][u]))


def made(L, R, u):
    """作った全部を分母にした、扉なし・着けない・詰まない・詰むの割合（%）"""
    n0 = L["xreg"] == 0; t = u & R["trap"]
    return {"made": len(u), "levels": int(u.sum()), "trap_levels": int(t.sum()), "no_door_pct": pc(mean_band(n0)), "no_way_pct": pc(mean_band(~n0 & ~R["ok"])),
            "safe_pct_of_made": pc(mean_band(u & ~t)), "trap_pct_of_made": pc(mean_band(t)), "trap_share": share(R, u)}


def by_hand(L, R, m=300):
    """別の作り：1枚ずつ部屋を歩いて開け方をたどり、着けるか・詰むかを solve と比べる。合わない枚数を返す"""
    bad = 0
    for i in range(m):
        par, child, ex = L["parent"][i].tolist(), L["child"][i].tolist(), int(L["exit"][i]); kc = list(zip(L["kroom"][i].tolist(), L["kcol"][i].tolist())); dc = L["dcol"][i].tolist()
        way = [(par[r], r, child.index(r) if r in child else -1) for r in range(1, L["rooms"])] + [(a, b, -1) for a, b in L["links"][i].tolist()]
        memo = {}; stuck = [False]

        def go(op):
            if op in memo:
                return memo[op]
            seen = {0}; grow = True
            while grow:
                grow = False
                for a, b, d in way:
                    if (d < 0 or d in op) and (a in seen) != (b in seen):
                        seen |= {a, b}; grow = True
            if ex in seen:
                memo[op] = True; return True
            hand = [c for r, c in kc if r in seen]
            for d in op:
                hand.remove(dc[d])
            res = [go(op | {d}) for a, b, d in way if d >= 0 and d not in op and (a in seen) != (b in seen) and dc[d] in hand]
            memo[op] = any(res); stuck[0] |= not memo[op]
            return memo[op]
        ok = go(frozenset()); bad += (ok != bool(R["ok"][i])) or ((ok and stuck[0]) != bool(R["trap"][i]))
    return {"levels": m, "mismatch": int(bad)}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（値・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list):
                o[k], o[k + "_low"], o[k + "_high"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(bands):
    """棒や折れ線の値と、幅（値からの下・上の長さ）"""
    a = np.array(bands, float); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


BAR = dict(error_kw={"ecolor": INK, "elinewidth": 1}, edgecolor="white")

def example(L, i):
    """図に描く1枚：いちばん少ない枚数で詰む開け方と、着く開け方を1つずつ探す（同じ枚数なら番号の小さい扉から）"""
    ea, eb, kr, x = L["ea"][i].tolist(), L["eb"][i].tolist(), L["kreg"][i].tolist(), int(L["xreg"][i]); found = {}; line = [({0}, [])]
    while line and len(found) < 2:
        got, path = line.pop(0)
        if x in got:
            found.setdefault("goal", path); continue
        have = sum(k in got for k in kr) - len(path)
        can = [d for d in range(len(ea)) if d not in path and (ea[d] in got) != (eb[d] in got)] if have > 0 else []
        if not can: found.setdefault("stuck", path)
        line += [(got | {ea[d], eb[d]}, path + [d]) for d in can]
    return found


def tree_xy(par):
    """区画の並べ方：横は入口から通る扉の数、縦は行き止まりの区画を上から順に"""
    n = len(par); kids = [[c for c in range(1, n) if par[c] == r] for r in range(n)]; pos = {}; row = [0]

    def put(r, d):
        for c in kids[r]:
            put(c, d + 1)
        if kids[r]:
            y = float(np.mean([pos[c][1] for c in kids[r]]))
        else:
            y = -row[0]; row[0] += 1
        pos[r] = (d, y)
    put(0, 0); return pos


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    L, R, u = run(); x = R["trap"][u].astype(float)
    m = made(L, R, u); k = len(x) // 1000; g = 100 * x[:k * 1000].reshape(k, 1000).mean(1)
    m["groups_of_1000"] = {"groups": k, "p10": float(q_inv(g, .1)), "p90": float(q_inv(g, .9)), "min": float(g.min()), "max": float(g.max())}
    m["start_keys_mean"] = list(mean_band((L["kreg"][u] == 0).sum(1)))
    res["main"] = m; res["by_hand"] = by_hand(L, R)

    h = (L["kreg"] == 0).sum(1); door = L["xreg"] != 0; rows = []
    for q in range(KEYS + 1):
        w = u & (h == q)
        rows.append({"start_keys": q, "made_with_door": int((door & (h == q)).sum()), "levels": int(w.sum()), "levels_pct": float(100 * w.sum() / u.sum()),
                     "trap_levels": int((w & R["trap"]).sum()), "trap_share": share(R, w) if w.sum() > 1 else [float("nan")] * 3})
    res["by_start_keys"] = [r for r in rows if r["levels"]]
    res["start_keys_0"] = {"made_with_door": rows[0]["made_with_door"], "levels": rows[0]["levels"]}

    i = int(np.nonzero(u & R["trap"])[0][0]); ex = example(L, i)
    par, child = L["parent"][i].tolist(), L["child"][i].tolist(); kr = L["kroom"][i].tolist()
    res["example"] = {"level": i + 1, "exit": int(L["exit"][i]), "start_keys": int(h[i]), "stuck": ["ABCDEFGH"[d] for d in ex["stuck"]], "goal": ["ABCDEFGH"[d] for d in ex["goal"]]}
    write_csv(DATA / "example_level.csv", [{"room": r, "joins_to": par[r] if r else "", "door": "ABCDEFGH"[child.index(r)] if r in child else "", "zone": int(L["region"][i][r]), "keys": kr.count(r), "exit": int(r == L["exit"][i])} for r in range(ROOMS)])

    alt = [{"name": "主な場（100,000枚）", **m}]
    for a, kw in ALT:
        A = run(n=M, **kw); alt.append({"name": a, **made(*A)})
        if a == "輪を2本足す": res["by_hand_loops"] = by_hand(A[0], A[1])
    keep = [c for c in alt[0] if c not in ("groups_of_1000", "start_keys_mean")]
    res["variants"] = [{c: r[c] for c in keep} for r in alt]
    res["remake"] = [{"seed": s, "trap_share": share(*run(seed=s, n=M)[1:])} for s in REMAKE]
    json.dump(res, open(RES / "a2961_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_start_keys.csv", res["by_start_keys"]); write_csv(RES / "variants.csv", res["variants"]); write_csv(RES / "remake.csv", res["remake"])

    # 図1：詰む面の1枚（扉なしで行き来できる部屋を1つの区画にまとめて描く）
    zp = [0] + L["ea"][i].tolist(); pos = tree_xy(zp); zk = L["kreg"][i].tolist(); rooms = L["region"][i].tolist(); xz = int(L["xreg"][i])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for z in range(1, DOORS + 1):
        (x0, y0), (x1, y1) = pos[zp[z]], pos[z]; ax.plot([x0, x0 + .5, x1], [y0, y1, y1], color=INK, lw=1.2, zorder=1)
        ax.text(x0 + .56, y1, "扉" + "ABCDEFGH"[z - 1], ha="center", va="center", fontsize=9.5, color="white", bbox=dict(boxstyle="square,pad=.25", fc=INK, ec=INK), zorder=3)
    for z, (a, b) in pos.items():
        tag = "入口\n" if z == 0 else "出口\n" if z == xz else ""
        ax.text(a, b, f"{tag}部屋{rooms.count(z)}・鍵{zk.count(z)}", ha="center", va="center", fontsize=10, zorder=4, bbox=dict(boxstyle="round,pad=.35", fc="white", ec=INK, lw=2.6 if z in (0, xz) else 1.1))
    nm = lambda p: "→".join("扉" + "ABCDEFGH"[d] for d in p)
    ax.set_title("同じ面でも、開ける順しだいで詰む\n詰む順の例：%s　　　着く順の例：%s" % (nm(ex["stuck"]), nm(ex["goal"])), fontsize=12); ax.axis("off")
    ax.set_xlim(-.35, max(a for a, b in pos.values()) + .4); ax.set_ylim(min(b for a, b in pos.values()) - .5, .6)
    save(fig, "a2961_example.png", SRC + "。はじめに出てくる詰む面。扉なしで行き来できる部屋を1つの四角にまとめ、部屋の数と鍵の数を書いた")

    # 図2：初めに拾える鍵の数ごと
    s = res["by_start_keys"]; X = [r["start_keys"] for r in s]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    y, er = err([r["trap_share"] for r in s]); axes[0].bar(X, y, yerr=er, color=C_TRAP, width=.62, label="詰む面の割合", **BAR)
    for a, b, d in zip(X, y, er[1]): axes[0].text(a, b + d + 2, t1(b) + "%", ha="center", fontsize=10)
    axes[0].axhline(m["trap_share"][0], color=INK, ls=":", lw=1.2); axes[0].text(8.45, m["trap_share"][0] + 1.5, "全部の面では" + t1(m["trap_share"][0]) + "%", ha="right", fontsize=9.5)
    axes[0].set_ylim(0, 108); axes[0].set_ylabel("面のうち詰む面（%）"); axes[0].legend(frameon=False, loc="upper right", fontsize=9.5)
    T = np.array([r["trap_levels"] for r in s]); N = np.array([r["levels"] for r in s])
    axes[1].bar(X, T, color=C_TRAP, width=.62, label="詰む面", edgecolor="white"); axes[1].bar(X, N - T, bottom=T, color=C_SAFE, width=.62, label="詰まない面", edgecolor="white")
    axes[1].set_ylabel("面の数（枚）"); axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}")); axes[1].legend(frameon=False, fontsize=9.5); axes[1].set_xlabel("入口から扉を開けずに拾える鍵の数（本）"); axes[1].set_xticks(X)
    axes[0].set_title("初めに拾える鍵が少ない面ほど、詰む面が多い"); fig.tight_layout()
    save(fig, "a2961_by_start_keys.png", SRC + "。輪のない場、部屋20・扉8・鍵8。棒の先の細い線は散らばりの幅。8本の0%は作りどおり")

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); v = res["variants"]; y, er = err([r["trap_share"] for r in v]); p = np.arange(len(v))[::-1]
    ax.barh(p, y, xerr=er, color=C_TRAP, height=.62, label="詰む面の割合", **BAR)
    for a, b, d in zip(p, y, er[1]): ax.text(b + d + 1, a, t1(b) + "%", va="center", fontsize=10)
    ax.set_yticks(p); ax.set_yticklabels([r["name"].replace("（100,000枚）", "") for r in v]); ax.set_xlim(0, 100); ax.set_xlabel("面のうち詰む面（%）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("輪を2本足すと、詰む面は半分より少なくなる")
    save(fig, "a2961_variants.png", SRC + "。主な場は100,000枚、ほかは40,000枚ずつ作った。棒の先の細い線は散らばりの幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
