"""3090 20代後の人の1割だけが記録に残ると、残っている名の何%が記録に出てこず、途絶えたと間違えられるのか？（名の残り方）

どの名も5人で始める場（場の種3081、名500種、2,000回）の20代後の人を、1人ずつ別々に1割の割合で記録に残す。
1人も記録に出ない名を数え、式と並べる。人数ごとの抜け方と、記録の残り方を変えた場も数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

NO = 3090
SRC = "出典：作成者が置いた架空の場（記事3090、乱数の種 3081・3090）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種
GROUPS = ((1, 1, "1人"), (2, 5, "2〜5人"), (6, 10, "6〜10人"), (11, 20, "11〜20人"), (21, 10 ** 6, "21人以上"))


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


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


def missing_formula(p, gens=GENS, start=START, var=None):
    """式：（残っているのに記録に出ない名の数の平均）÷（残る名の数の平均）、%。
    0〜1の値 s から始めて「1人の名が伝わった先の全員に s を掛けた値」の平均を1代ずつくり返す。s＝0 なら途絶える割合、s＝1−p なら1人も記録に出ない割合"""
    def go(s):
        for _ in range(gens):
            s = np.exp(s - 1) if var is None else (1 + (var - 1) * (1 - s)) ** (-1 / (var - 1))
        return s ** start
    gone, none = go(0.), go(1. - p)
    return {"missing_pct": float(100 * (none - gone) / (1 - gone)), "unseen_pct": float(100 * none), "gone_pct": float(100 * gone), "true_gone_in_unseen_pct": float(100 * gone / none)}


def miss_pct(n, m):
    """残る名のうち、記録に1人も出ない名の割合（%、回ごと）"""
    k = n > 0; return 100 * (k & (m == 0)).sum(1) / k.sum(1)


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    H = make_field(); n = H[GENS].copy(); H5, H10 = H[5].copy(), H[10].copy(); del H
    g = np.random.default_rng([NO, 0]); k = n > 0; sets, main_m = [], None
    for p in (.1, .05, .2, .3, .5):
        m = g.binomial(n, p); v = miss_pct(n, m); f = missing_formula(p)
        sets.append({"name": f"記録{round(100 * p)}%", "missing_pct": m3(v), "missing_swing": swing(v), "formula_pct": f["missing_pct"], "recorded_names": m3(count_kinds(m)), "names": m3(k.sum(1)), "people_per_name": m3(n.sum(1) / k.sum(1))})
        if p == .1: main_m = m
    m = main_m; z = m == 0
    res["main"] = {**sets[0], "missing_names": m3((k & z).sum(1)), "expected_from_counts_pct": m3(100 * np.where(k, .9 ** n, 0).sum(1) / k.sum(1)), "formula": missing_formula(.1),
                   "unseen_pct": m3(100 * z.mean(1)), "gone_pct": m3(100 * (~k).mean(1)), "true_gone_in_unseen_pct": b3(lambda a, c: 100 * a / c, (~k).sum(1), z.sum(1)),
                   "top10_true": m3(top_share(n)), "top10_recorded": m3(top_share(m)), "top10_diff": m3(top_share(m) - top_share(n)),
                   "recorded_people": m3(m.sum(1)), "names_recorded_by_one": m3((m == 1).sum(1))}
    rows = []
    for a, c, l in GROUPS:
        w = (n >= a) & (n <= c); x = (w & z).sum(1)
        rows.append({"people": l, "names": m3(w.sum(1)), "missing_names": m3(x), "recorded_names": m3(w.sum(1) - x), "share_of_names_pct": b3(lambda a, b: 100 * a / b, w.sum(1), k.sum(1)),
                     "missing_pct": b3(lambda a, b: 100 * a / b, x, w.sum(1)), "share_of_missing_pct": b3(lambda a, b: 100 * a / b, x, (k & z).sum(1)), "expected_from_counts_pct": float(100 * (.9 ** n[w]).mean())})
    res["by_people"] = rows; exact = []
    for i in range(1, 31):
        w = n == i; exact.append({"people": i, "names_per_run": float(w.sum(1).mean()), "missing_pct": float(100 * z[w].mean()), "formula_pct": float(100 * .9 ** i)})
    v = []
    for r in range(300):
        x = np.repeat(np.arange(NAMES), n[r]); y = np.bincount(g.choice(x, int(np.floor(len(x) * .1 + .5)), replace=False), minlength=NAMES); v.append(100 * ((y == 0) & k[r]).sum() / k[r].sum())
    v = np.array(v); sets.append({"name": "ちょうど1割を選ぶ（300回）", "missing_pct": m3(v), "missing_swing": swing(v), "formula_pct": "", "recorded_names": "", "names": m3(k[:300].sum(1)), "people_per_name": m3(n[:300].sum(1) / k[:300].sum(1))})

    def add(name, a, f):
        y = g.binomial(a, .1); v = miss_pct(a, y); sets.append({"name": name, "missing_pct": m3(v), "missing_swing": swing(v), "formula_pct": f["missing_pct"], "recorded_names": m3(count_kinds(y)), "names": m3(count_kinds(a)), "people_per_name": m3(a.sum(1) / count_kinds(a))})
    add("5代後に記録", H5, missing_formula(.1, 5)); add("10代後に記録", H10, missing_formula(.1, 10))
    add("伝える数の分散4", make_field(NO, 1, var=4)[GENS].copy(), missing_formula(.1, var=4)); add("始め20人", make_field(NO, 2, start=20)[GENS].copy(), missing_formula(.1, start=20))
    f = g.random((RUNS, NAMES)) < .1; v = 100 * (k & ~f).sum(1) / k.sum(1); sets.append({"name": "名ごとにまとめて1割が残る", "missing_pct": m3(v), "missing_swing": swing(v), "formula_pct": 90.0, "recorded_names": m3((k & f).sum(1)), "names": m3(k.sum(1)), "people_per_name": m3(n.sum(1) / k.sum(1))})
    res["settings"] = sets; res["remake"] = []
    for sd in REMAKE:
        a = make_field(sd)[GENS].copy(); y = np.random.default_rng([sd, 0]).binomial(a, .1); q = a > 0
        res["remake"].append({"seed": sd, "missing_pct": m3(miss_pct(a, y)), "unseen_pct": m3(100 * (y == 0).mean(1)), "gone_pct": m3(100 * (~q).mean(1)),
                              "true_gone_in_unseen_pct": b3(lambda a, c: 100 * a / c, (~q).sum(1), (y == 0).sum(1)), "top10_recorded": m3(top_share(y))})

    json.dump(res, open(RES / "a3090_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_people.csv", rows); write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "by_exact_people.csv", exact)

    M = res["main"]; hid = dict(color=LIGHT, edgecolor=INK, lw=.8, hatch="//")
    # 図1：500種の内わけ（本当と、記録だけで見たとき）
    fig, ax = plt.subplots(figsize=(9.4, 3.7)); tot, miss, rec = M["names"][0], M["missing_names"][0], M["recorded_names"][0]
    ax.barh(1, tot, color=BLUE, height=.5, label="残る名"); ax.barh(1, 500 - tot, left=tot, color="white", edgecolor=BLUE, lw=1.6, height=.5, label="途絶えた名")
    ax.barh(0, rec, color=BLUE, height=.5); ax.barh(0, miss, left=rec, height=.5, label="残っているのに記録に出てこない名", **hid); ax.barh(0, 500 - tot, left=tot, color="white", edgecolor=BLUE, lw=1.6, height=.5)
    bx = dict(facecolor="white", edgecolor="none", pad=1.5)
    ax.text(tot / 2, 1, t1(tot) + "種", color="white", ha="center", va="center"); ax.text((500 + tot) / 2, 1, t1(500 - tot) + "種", ha="center", va="center")
    ax.text(rec / 2, 0, t1(rec) + "種", color="white", ha="center", va="center"); ax.text(rec + miss / 2, 0, t1(miss) + "種", ha="center", va="center", bbox=bx); ax.text((500 + tot) / 2, 0, t1(500 - tot) + "種", ha="center", va="center")
    ax.annotate("", (rec, -.42), (500, -.42), arrowprops=dict(arrowstyle="<->", color=INK, lw=1)); ax.text((rec + 500) / 2, -.62, f"記録だけ見ると、ここまで途絶えたように見える（{t1(M['unseen_pct'][0])}%）", ha="center", va="center", fontsize=10)
    ax.set_yticks([1, 0], ["本当", "1割の記録で\n見たとき"]); ax.set_ylim(-.85, 1.4); ax.set_xlim(0, 505); ax.set_xlabel("名の種類（始めの500種、2,000回の平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3); ax.set_title("残る名の一部が、途絶えた名にまぎれる"); save(fig, "a3090_true_and_record.png", SRC, y=-.14)

    # 図2：人数ごとの、記録に出てこない割合
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4)); x = np.arange(5); ax = axes[0]; y, e = err([r["missing_pct"] for r in rows])
    ax.bar(x, y, yerr=e, width=.62, error_kw=EB, label="数えた値", **hid); ax.plot(x, [r["expected_from_counts_pct"] for r in rows], "D", color=GRAY, mec=INK, mew=.6, ms=6, label="人数から出した式の値")
    for i in x: ax.text(i, y[i] + 3.5, t1(y[i]) + "%", ha="center", fontsize=10)
    ax.set_xticks(x, [r["people"] for r in rows]); ax.set_ylim(0, 112); ax.set_ylabel("記録に出てこない割合（%）"); ax.set_xlabel("20代後のその名の人数"); ax.set_title("人数の少ない名ほど抜ける", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax = axes[1]; a = np.array([r["recorded_names"][0] for r in rows]); b = np.array([r["missing_names"][0] for r in rows]); ax.bar(x, a, color=BLUE, width=.62, label="記録に出る名"); ax.bar(x, b, bottom=a, width=.62, label="記録に出てこない名", **hid)
    for i in x: ax.text(i, a[i] + b[i] + 1, t1(a[i] + b[i]) + "種", ha="center", fontsize=10)
    ax.set_xticks(x, [r["people"] for r in rows]); ax.set_ylim(0, 68); ax.set_ylabel("残る名の数（種）"); ax.set_xlabel("20代後のその名の人数"); ax.set_title("残る名の内わけ", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(); save(fig, "a3090_by_people.png", SRC + "。左の黒い細い線は割合の幅")

    # 図3：記録の残り方・場を変える
    S = sorted(sets, key=lambda r: r["missing_pct"][0]); yy = np.arange(len(S)); fig, ax = plt.subplots(figsize=(9.4, 5.6)); v, e = err([r["missing_pct"] for r in S])
    for i, r in enumerate(S): q = r["name"] == "記録10%"; ax.barh(i, v[i], color=LIGHT, edgecolor=INK, lw=2 if q else .8, hatch="//", height=.62); ax.text(v[i] + 1.3, i, t1(v[i]) + "%", va="center", fontsize=10, weight="bold" if q else "normal")
    ax.errorbar(v, yy, xerr=e, fmt="none", **EB); 
    ax.set_yticks(yy, ["記録10%（主な場）" if r["name"] == "記録10%" else r["name"] for r in S]); ax.set_xlim(0, 102); ax.set_xlabel("残る名のうち、記録に出てこない割合（%）"); ax.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, lw=.8, hatch="//", label="記録に出てこない名の割合")], frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("同じ1割の記録でも、残り方と場で抜け方は変わる"); save(fig, "a3090_settings.png", SRC + "。黒い細い線は平均の幅")
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
