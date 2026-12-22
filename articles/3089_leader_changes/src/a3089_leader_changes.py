"""3089 始めの人数が1〜20人とまちまちなとき、いちばん人の多い名は20代のあいだに何回入れかわるのか？（名の残り方）

まちまちな始めの場（場の種3081、名500種、2,000回）で、1位の名が人数で抜かれた回数を数える。
代の区切りごとの回数、始めの1位のその後を数え、始めの人数・伝える数・数え方を変えて確かめる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

NO = 3089
SRC = "出典：作成者が置いた架空の場（記事3089、乱数の種 3081・3089）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def pc(v):
    """割合（%）の平均と幅。0・100をはみ出す幅はそこで止める"""
    m, a, b = mean_band(v); return [m, max(a, 0.), min(b, 100.)]


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list) and len(v) == 2:
                o[k + "_p10"], o[k + "_p90"] = v
            elif not isinstance(v, list):
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(vals):
    """棒や点の高さと、付ける幅（平均からの下・上の長さ）"""
    a = np.array(vals, float); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


EB = {"ecolor": INK, "elinewidth": 1.1, "capsize": 2.5}


def fixed_total(seed, k, start=START, gens=GENS, runs=RUNS):
    """毎代の人の数の合計を始めと同じにそろえる：次の代の人が、前の代の人からでたらめに名をもらう"""
    g = np.random.default_rng([seed, k]); n = np.broadcast_to(np.asarray(start), (runs, NAMES)).astype(np.int64); N = int(n[0].sum()); H = [n]
    for _ in range(gens):
        n = g.multinomial(N, n / N); H.append(n)
    return np.stack(H).astype(np.int32)


def path_stats(H, L, name):
    """1位の道 L［代×回］から、入れかわりの回数と始めの1位のその後"""
    d = L[1:] != L[:-1]; c = d.sum(0); r = np.arange(H.shape[1]); step = len(d) // 4
    s = np.sort(L, 0); kinds = 1 + (s[1:] != s[:-1]).sum(0)
    cut = [round(len(d) * i / 4) for i in range(5)] if len(d) % 4 else [step * i for i in range(5)]
    part = [d[a:b].sum(0) for a, b in zip(cut[:-1], cut[1:])]
    return {"name": name, "gens": len(d), "changes": m3(c), "changes_swing": swing(c), "none_pct": pc(100. * (c == 0)),
            "quarter1": m3(part[0]), "quarter2": m3(part[1]), "quarter3": m3(part[2]), "quarter4": m3(part[3]), "first_minus_last": m3(part[0] - part[3]),
            "leaders": m3(kinds), "start_leader_still_pct": pc(100. * (L[-1] == L[0])), "start_leader_gone_pct": pc(100. * (H[-1][r, L[0]] == 0)),
            "leader_people_last": m3(H[-1].max(1))}, d


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    H = make_mixed(); o = make_order(); L = leader_path(H, o)
    m, d = path_stats(H, L, "主な場"); c = d.sum(0); res["main"] = m; sets = [m]
    res["start_leader_gone_formula_pct"] = float(100 * gone_by()[-1] ** 20)
    # 代ごと：入れかわった回の割合と、代の初めの1位・2位の差
    rows = []
    for t in range(1, GENS + 1):
        two = np.partition(H[t - 1], -2, axis=1)[:, -2:].astype(float); gap = two[:, 1] - two[:, 0]
        rows.append({"gen": t, "changed_pct": m3(100. * d[t - 1]), "first_before": m3(two[:, 1]), "second_before": m3(two[:, 0]), "gap_before": m3(gap),
                     "gap_in_swing": m3(gap / np.sqrt(two.sum(1)))})
    res["by_gen"] = rows
    n = np.bincount(c, minlength=20); dist = [{"changes": i, "runs": int(v), "pct": float(100 * v / RUNS)} for i, v in enumerate(n)]
    one = [{"gen": t, "leader": int(L[t, 0]) + 1, "leader_people": int(H[t, 0].max()), "name1_people": int(H[t, 0, 0])} for t in range(GENS + 1)]
    L2 = np.stack([(H[t] + o).argmax(1) for t in range(GENS + 1)]); sets.append(path_stats(H, L2, "並んだだけでも1位を選び直す")[0])
    del H, L2
    b40, b100 = MIXED.copy(), MIXED.copy(); b40[0] = 40; b100[0] = 100
    for name, fn in (("始めの1位だけ40人", lambda: make_field(NO, 7, start=b40)), ("始めの1位だけ100人", lambda: make_field(NO, 5, start=b100)),
                     ("1〜20人が25種ずつ", lambda: make_field(NO, 1, start=np.repeat(np.arange(20, 0, -1), 25))), ("伝える数の分散4", lambda: make_field(NO, 2, start=MIXED, var=4)),
                     ("伝える数の平均1.05人", lambda: make_field(NO, 3, start=MIXED, mean=1.05)), ("毎代の合計をそろえる", lambda: fixed_total(NO, 4, MIXED)),
                     ("50代まで続ける", lambda: make_field(NO, 6, start=MIXED, gens=50))):
        G = fn(); sets.append(path_stats(G, leader_path(G, o), name)[0]); del G
    res["settings"] = sets; res["remake"] = []
    for sd in REMAKE:
        G = make_mixed(sd); r = path_stats(G, leader_path(G, make_order(sd)), "作り直し")[0]; del G
        res["remake"].append({"seed": sd, **{k: r[k] for k in ("changes", "quarter1", "quarter4", "none_pct", "leaders", "start_leader_still_pct")}})

    json.dump(res, open(RES / "a3089_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", res["remake"]); write_csv(RES / "by_gen.csv", rows)
    write_csv(DATA / "changes_dist.csv", dist); write_csv(DATA / "first_run.csv", one)

    # 図1：代ごとの、1位が入れかわった回の割合
    fig, ax = plt.subplots(figsize=(9, 4.4)); y, e = err([r["changed_pct"] for r in rows]); x = np.arange(1, GENS + 1)
    ax.bar(x, y, yerr=e, color=PURPLE, width=.7, error_kw=EB, label="1位が入れかわった回の割合")
    for i, k in enumerate(("quarter1", "quarter2", "quarter3", "quarter4")):
        ax.text(5 * i + 3, 73, f"{5 * i + 1}〜{5 * i + 5}代\n計{t1(m[k][0], 2)}回", ha="center", va="center", fontsize=10.5)
        if i: ax.axvline(5 * i + .5, color=INK, ls=":", lw=1)
    ax.set_xticks(x); ax.set_ylim(0, 80); ax.set_xlabel("代"); ax.set_ylabel("2,000回のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.15)); ax.set_title("主な場では、代が進むほど1位は入れかわりにくい")
    save(fig, "a3089_by_gen.png", SRC + "。黒い細い線は平均の幅", y=-.09)

    # 図2：20代のあいだの入れかわりの回数の分かれ方
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); k = [r for r in dist if r["changes"] <= int(c.max())]
    ax.bar([r["changes"] for r in k], [r["pct"] for r in k], color=PURPLE, width=.75, label="回の割合")
    ax.axvline(m["changes"][0], color=INK, ls="--", lw=1.2, label=f"平均 {t1(m['changes'][0], 2)}回")
    ax.set_xticks(range(0, int(c.max()) + 1)); ax.set_ylim(0); ax.set_xlabel("20代のあいだに1位が入れかわった回数"); ax.set_ylabel("2,000回のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("1回ごとに見ると、入れかわりの回数は大きく振れる"); save(fig, "a3089_dist.png", SRC)

    # 図3：置き方を変える（20代の場だけ）
    S = sorted([r for r in sets if r["gens"] == GENS], key=lambda r: r["changes"][0]); yy = np.arange(len(S)); fig, ax = plt.subplots(figsize=(9.4, 4.8)); v, e = err([r["changes"] for r in S])
    for i, r in enumerate(S):
        ax.barh(i, v[i], color=PURPLE if r["name"] == "主な場" else "white", edgecolor=PURPLE, lw=1.3, hatch="" if r["name"] == "主な場" else "//", height=.6)
        ax.text(v[i] + .25, i, t1(v[i], 2) + "回", va="center", fontsize=10)
    ax.errorbar(v, yy, xerr=e, fmt="none", **EB)
    ax.set_yticks(yy, [r["name"] for r in S]); ax.set_xlim(0, 11); ax.set_xlabel("20代のあいだの入れかわり（2,000回の平均、回）"); ax.legend(handles=[Patch(color=PURPLE, label="主な場"), Patch(facecolor="white", edgecolor=PURPLE, hatch="//", label="置き方・数え方を1つ変えた場")], frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("始めの1位が飛びぬけて多いと、入れかわりは大きく減る"); save(fig, "a3089_settings.png", SRC + "。黒い細い線は平均の幅")
    # 図4：代の区切りごとの回数（始めの1位の大きさで向きが変わる）
    T = [next(r for r in sets if r["name"] == k) for k in ("主な場", "始めの1位だけ40人", "始めの1位だけ100人")]; fig, axes = plt.subplots(1, 3, figsize=(10.8, 4), sharey=True); x = np.arange(4)
    for ax, r, l in zip(axes, T, ("始めの1位が20人（主な場）", "始めの1位だけ40人", "始めの1位だけ100人")):
        y, e = err([r[f"quarter{i}"] for i in range(1, 5)]); q = r["name"] == "主な場"; ax.bar(x, y, yerr=e, color=PURPLE if q else "white", edgecolor=PURPLE, hatch="" if q else "//", width=.62, error_kw=EB, label="入れかわりの回数")
        for i in x: ax.text(i, y[i] + .13, t1(y[i], 2), ha="center", fontsize=10)
        ax.set_xticks(x, ["1〜5", "6〜10", "11〜15", "16〜20"]); ax.set_xlabel("代"); ax.set_title(l, fontsize=11.5); ax.set_ylim(0, 3.4); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("5代のあいだの入れかわり（回）"); fig.suptitle("始めの1位が飛びぬけて多い場では、入れかわりは後の代のほうが多い", fontsize=13); fig.tight_layout(); save(fig, "a3089_by_start_leader.png", SRC + "。黒い細い線は平均の幅")
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
