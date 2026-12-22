"""3100 型の割合でなく「その型が出たか出ないか」だけで並べると、出た数が30個から100個に増えたとき、並びの相関は上がるのか下がるのか（出土品の並べ方）

型の数の表を、1個以上なら1、0個なら0に替え、同じ並べ方に入れる。出た数・型の長さ・山の置き方を変えた場合も数える。
下がるわけは、8つの型が全部出た場所の割合と、全部は出ていない場所の数ごとの相関で確かめる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, type_share, draw_types, arrange, rank_corr, peaks, mean_band, q_inv, round_half_up, field_check, rounded, turn, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, TYPES, DATA, RES, BLUE, GREEN, GRAY, INK)

NO = 3100
FINDS = (5, 10, 20, 30, 50, 100, 200, 300)
WEIGHT = np.array([1, 3, 1, 3, 1, 3, 1, 3.])           # 出やすさが型で3倍違う（確かめ）
SRC = "出典：作成者が置いた架空の場（乱数の種 3093）。"
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
PEAKSETS = (("山を外まで（−20〜120年）", (-20.0, 120.0)), ("山を内側だけ（10〜90年）", (10.0, 90.0)))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def pct(v):
    """割合（%）の［平均, 幅の下, 幅の上］。幅は0と100で止める"""
    m, a, b = mean_band(v); return [m, max(a, 0.0), min(b, 100.0)]


def swing(v):
    """1回ごとの10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def random_corr():
    """でたらめに並べて、向きだけをそろえたときの相関（手がかりがないときの値）"""
    z = np.argsort(np.random.default_rng([FIELD_SEED, 5]).random((RUNS, SITES)), 1) + 1
    return band(rank_corr(turn(z)))


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]])


def one(F, p, n):
    """出た数 n の、出たか出ないかで並べた相関・割合で並べた相関・全部の型が出た場所［回×場所］・違う出方の数［回］"""
    X = draw_types(F, p, n); H = X > 0; code = np.sort((H * 2 ** np.arange(TYPES)).sum(2), 1)
    return rank_corr(arrange(F, H)), rank_corr(arrange(F, X)), H.all(2), 1 + (np.diff(code, axis=1) != 0).sum(1)


def row(c, a, full, kinds):
    f = full.mean(1)
    return {**flat("corr_present", band(c)), **flat("corr_share", band(a)), **flat("all8_sites_pct", pct(100 * f)), **flat("all8_every_site_runs_pct", pct(100. * (f == 1))), **flat("patterns", band(kinds))}


def pair(F, **kw):
    """30個と100個の比べ"""
    p = type_share(F["t"], **kw); x, y = one(F, p, 30), one(F, p, 100); g = {}
    for n, z in ((30, x), (100, y)):
        r = row(*z); g.update({f"n{n}_{k}": v for k, v in r.items() if not k.startswith(("patterns", "all8_every"))})
    return {**g, **flat("diff_present", band(y[0] - x[0])), **flat("diff_share", band(y[1] - x[1])), **flat("down_runs_pct", band(100. * (y[0] < x[0])))}


def main():
    out = {"field_check": check_field(), "random_corr": random_corr()}; F = make_field(); table = []; keep = {}
    for L in (40.0, 18.0, 60.0):
        p = type_share(F["t"], length=L)
        for n in FINDS:
            z = one(F, p, n); table.append({"length": int(L), "finds": n, **row(*z)})
            if L == 40 and n in (30, 100):
                keep[n] = z
    c30, c100 = keep[30], keep[100]
    out["main"] = {"length": 40, "n30": band(c30[0]), "n30_swing": swing(c30[0]), "n100": band(c100[0]), "n100_swing": swing(c100[0]), "diff": band(c100[0] - c30[0]), "down_runs_pct": band(100. * (c100[0] < c30[0])),
                   "share_n30": band(c30[1]), "share_n100": band(c100[1]), "share_diff": band(c100[1] - c30[1])}
    # ---- わけの確かめ：全部は出ていない場所が何か所あるかで分ける（100個） ----
    miss = SITES - c100[2].sum(1); why = []
    for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 6), (7, SITES)):
        s = (miss >= lo) & (miss <= hi); why.append({"missing_sites_from": lo, "missing_sites_to": hi, "runs": int(s.sum()), "runs_pct": float(100 * s.mean()), **flat("corr_present", band(c100[0][s])), **flat("corr_share", band(c100[1][s]))})
    out["missing_sites_mean_n100"] = band(miss)
    # ---- 置き方 ----
    rob = [{"setting": "主な場（型の長さ40年）", **pair(F)}] + [{"setting": "型の長さ%d年" % L, **pair(F, length=float(L))} for L in (18, 30, 60)]
    rob += [{"setting": s, **pair(F, center=peaks(8, *b))} for s, b in PEAKSETS] + [{"setting": "型の出やすさが3倍違う", **pair(F, weight=WEIGHT)}]
    remake = []
    for s in REMAKE:
        H = make_field(s); a, b = pair(H), pair(H, length=18.0)
        remake.append({"seed": s, **{k: v for k, v in a.items() if "present" in k}, **{"len18_" + k: v for k, v in b.items() if k.startswith("diff_present")}})
    out.update(by_length_and_finds=table, by_missing_sites_n100=why, robust=rob, remake=remake)
    with open(RES / "a3100_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_length_and_finds.csv", table); write_csv(RES / "by_missing_sites.csv", why); write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "runs_30_and_100.csv", [{"run": i + 1, "present_30": float(c30[0][i]), "present_100": float(c100[0][i]), "share_30": float(c30[1][i]), "share_100": float(c100[1][i]), "all8_sites_30": int(c30[2][i].sum()), "all8_sites_100": int(c100[2][i].sum())} for i in range(RUNS)])

    # ---- 図1：出た数と相関（長さ40年と18年） ----
    rnd = out["random_corr"][0]; x = np.arange(len(FINDS)); fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for ax, L in zip(axes, (40, 18)):
        t = [r for r in table if r["length"] == L]
        ax.plot(x, [r["corr_share"] for r in t], color=BLUE, marker="s", ms=5.5, lw=1.8, label="型の割合で並べる"); ax.plot(x, [r["corr_present"] for r in t], color=GREEN, marker="o", ms=6, lw=2, label="出たか出ないかだけで並べる")
        ax.axhline(rnd, color=GRAY, lw=1.4, ls="--", label="でたらめに並べた値（%s）" % show(rnd, 2))
        for i in (3, 5):
            v = t[i]["corr_present"]; ax.text(i + (.12 if L == 40 else 0), v + (.03 if L == 40 else -.05), show(v, 4), ha="left" if L == 40 else "center", va="bottom" if L == 40 else "top", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{n}" for n in FINDS]); ax.set_xlabel("1か所で出た数（個）"); ax.set_ylim(0, 1.08); ax.set_title(f"型の長さ{L}年", fontsize=12)
    axes[0].set_ylabel("並びの相関（0〜1）"); axes[1].legend(frameon=False, fontsize=9, loc="center right"); fig.tight_layout()
    save(fig, "a3100_corr_by_finds.png", SRC + "5,000回の平均。数字は30個と100個の、出たか出ないかの値")

    # ---- 図2：全部の型が出た場所 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for L, ls, mk in ((60, "--", "s"), (40, "-", "o"), (18, ":", "^")):
        t = [r for r in table if r["length"] == L]; y = [r["all8_sites_pct"] for r in t]; ax.plot(x, y, color=GREEN, ls=ls, marker=mk, ms=6, lw=1.9, mfc="white" if L == 18 else GREEN, label=f"型の長さ{L}年")
        for i in (3, 5):
            dy, va = (3, "bottom") if L != 40 else (-4, "top")
            ax.text(i + (.1 if L == 40 else -.05), y[i] + dy, show(y[i]) + "%", ha="left" if L == 40 else "right" if L == 60 else "center", va=va, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}個" for n in FINDS]); ax.set_ylim(0, 112); ax.set_xlabel("1か所で出た数"); ax.set_ylabel("8つの型が全部出た場所の割合（%）")
    ax.set_title("型の長さが40年・60年だと、100個でほとんどの場所に全部の型が出る", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3100_all_types_found.png", SRC + "5,000回の平均。数字は30個と100個の値")

    # ---- 図3：100個のとき、全部は出ていない場所の数ごと ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(len(why)); lab = ["0か所", "1か所", "2〜3か所", "4〜6か所", "7か所以上"]
    for d, key, col, s in ((-.2, "corr_present", GREEN, "出たか出ないかだけで並べる"), (.2, "corr_share", BLUE, "型の割合で並べる")):
        ax.bar(x + d, [r[key] for r in why], width=.37, color=col, yerr=err(why, key), ecolor=INK, error_kw={"elinewidth": 1}, label=s)
        for a, r in zip(x, why):
            ax.text(a + d, r[key + "_hi"] + .015, show(r[key], 2), ha="center", fontsize=9.5)
    ax.axhline(rnd, color=GRAY, lw=1.4, ls="--", label="でたらめに並べた値（%s）" % show(rnd, 2))
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\n（回の{show(r['runs_pct'])}%）" for a, r in zip(lab, why)], fontsize=9.5); ax.set_ylim(0, 1.24); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_xlabel("30か所のうち、8つの型の全部は出ていない場所の数"); ax.set_ylabel("並びの相関（0〜1）")
    ax.set_title("1か所100個のとき：全部は出ていない場所が少ない回ほど、相関が低い", fontsize=12); ax.legend(frameon=False, fontsize=8.8, loc="upper center", ncol=3)
    save(fig, "a3100_missing_sites.png", SRC + "型の長さ40年、5,000回。細い線は平均の幅", y=-0.05)


if __name__ == "__main__":
    main()
