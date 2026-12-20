"""2352 申し込みのときの速さに誤差があると、速い組から出しても、追い越しは何割残るのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
基本の置き方（3組・5分おき・速い組から・人数を均等）で、申し込みの速さの誤差の係数を0・0.04・0.08（共通の場）・0.12・0.16 にする
（e は同じで係数だけ変える。係数0は本当の速さで分けるのと同じ）。
残る割合＝その置き方の追い越しの数÷一斉の追い越しの数（200回の平均どうしの比）。誤差の分＝誤差0との差。
本当の速さで分けたなら入る組と違う組に入った人の割合と、同じ組どうし・違う組どうしの内わけも出す。
確かめ：間隔10分、組の数6、場を作り直す（seed 235201〜235205、係数0・0.08）。
場面の種（2352）は、場を作り直す確かめだけに使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, paces, make_groups, line_cross, run_course, overtakes, simulate,
                    field_check_rounded, q_inv, round_half_up, FIELD_EXPECTED, KM, NARROW_KM, NARROW_GAP,
                    LINE_RATE, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2352
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画130の共通の場（乱数 seed 2349）、200回"
DECLS = [0.0, 0.04, 0.08, 0.12, 0.16]
SPLIT_DECLS = [0.0, 0.08, 0.16]      # 同じ組・違う組の内わけを出す係数


def fmt(v, nd=2):
    """図の数字：四捨五入（round half up）して3桁ごとにカンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def run(z, e, u, w, groups=3, interval_min=5.0, decl_lsd=0.08, with_split=False):
    """simulate と同じ手順（速い組から・人数を均等・狭い区間4km・中で追い越せない・線1秒に4人）"""
    p, d, pk = paces(z, e, w, decl_lsd=decl_lsd)
    g = make_groups(d, groups, "count")
    t0 = line_cross(g, u, groups, interval_min, True, LINE_RATE)
    T, a, b, delay = run_course(t0, pk, NARROW_KM, NARROW_GAP, True)
    ot = overtakes(T, NARROW_KM)
    out = {"ot": int(ot.sum()), "mis": float((g != make_groups(p, groups, "count")).mean())}
    if with_split:
        out["within"] = int(sum(overtakes(T[g == j], NARROW_KM).sum() for j in range(groups)))
    return out


def agg(field, with_split=False, **kw):
    rs = [run(z, e, u, w, with_split=with_split, **kw) for z, e, u, w in field]
    res = {"ot": np.array([r["ot"] for r in rs], dtype=float), "mis": np.array([r["mis"] for r in rs])}
    if with_split:
        res["within"] = np.array([r["within"] for r in rs], dtype=float)
    return res


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    same = []
    for z, e, u, w in field[:2]:
        for kw in (dict(groups=1, interval_min=0.0), dict(groups=3, interval_min=5.0, decl_lsd=0.0)):
            s = simulate(z, e, u, w, **kw); r = run(z, e, u, w, **kw)
            same.append(bool(int(s["ot"].sum()) == r["ot"]))
        s = simulate(z, e, u, w, groups=3, interval_min=5.0, use_true_pace=True); r = run(z, e, u, w, decl_lsd=0.0)
        same.append(bool(int(s["ot"].sum()) == r["ot"]))      # 係数0＝本当の速さで分ける

    one = agg(field, groups=1, interval_min=0.0)["ot"]
    print("one", round(time.time() - t_start, 1))
    res = {}
    for dl in DECLS:
        res[dl] = agg(field, with_split=dl in SPLIT_DECLS, decl_lsd=dl)
        print("decl", dl, round(time.time() - t_start, 1))
    base0 = res[0.0]["ot"]
    rows = []
    for dl in DECLS:
        r = res[dl]; ot = r["ot"]
        row = {"decl_lsd": dl, "ot_mean": float(ot.mean()), "ot_q10": float(q_inv(ot, 0.1)), "ot_q90": float(q_inv(ot, 0.9)),
               "remain_vs_one": float(ot.mean() / one.mean()), "remain_vs_one_mean_of_event": float(np.mean(ot / one)),
               "error_part": float(ot.mean() - base0.mean()), "more_than_decl0": float(ot.mean() / base0.mean() - 1),
               "error_part_share_of_one": float((ot.mean() - base0.mean()) / one.mean()),
               "misgrouped_share": float(r["mis"].mean())}
        if "within" in r:
            row["within_mean"] = float(r["within"].mean()); row["between_mean"] = float((ot - r["within"]).mean())
        else:
            row["within_mean"] = row["between_mean"] = None
        rows.append(row)
    d8 = res[0.08]["ot"] - base0
    out["main"] = {
        "light_equals_simulate": same,
        "one_ot_mean": float(one.mean()),
        "rows": rows,
        "events_decl008_more_than_decl0": int((d8 > 0).sum()),
        "decl008_minus_decl0_q10_q90": [float(q_inv(d8, 0.1)), float(q_inv(d8, 0.9))],
        "between_increase_0_to_008": float(rows[2]["between_mean"] - rows[0]["between_mean"]),
        "within_increase_0_to_008": float(rows[2]["within_mean"] - rows[0]["within_mean"]),
    }
    print("main", round(time.time() - t_start, 1))

    # ---- 確かめ ----
    rob = []
    for name, kw in [("間隔10分", dict(interval_min=10.0)), ("組の数6", dict(groups=6))]:
        vals = {dl: agg(field, decl_lsd=dl, **kw)["ot"] for dl in (0.0, 0.08, 0.16)}
        rob.append({"variant": name, "ot_decl0": float(vals[0.0].mean()), "ot_decl008": float(vals[0.08].mean()),
                    "ot_decl016": float(vals[0.16].mean()),
                    "remain_decl0": float(vals[0.0].mean() / one.mean()), "remain_decl008": float(vals[0.08].mean() / one.mean()),
                    "remain_decl016": float(vals[0.16].mean() / one.mean()),
                    "more_008_vs_0": float(vals[0.08].mean() / vals[0.0].mean() - 1),
                    "more_016_vs_0": float(vals[0.16].mean() / vals[0.0].mean() - 1)})
        print(name, round(time.time() - t_start, 1))
    rob.insert(0, {"variant": "共通の場（3組・5分おき）", "ot_decl0": rows[0]["ot_mean"], "ot_decl008": rows[2]["ot_mean"],
                   "ot_decl016": rows[4]["ot_mean"], "remain_decl0": rows[0]["remain_vs_one"],
                   "remain_decl008": rows[2]["remain_vs_one"], "remain_decl016": rows[4]["remain_vs_one"],
                   "more_008_vs_0": rows[2]["more_than_decl0"], "more_016_vs_0": rows[4]["more_than_decl0"]})
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        f2 = list(iter_field(seed=sd))
        a0 = agg(f2, decl_lsd=0.0)["ot"]; a8 = agg(f2, decl_lsd=0.08)["ot"]
        seeds.append({"seed": sd, "ot_decl0": float(a0.mean()), "ot_decl008": float(a8.mean()),
                      "more_008_vs_0": float(a8.mean() / a0.mean() - 1)})
        del f2
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust"] = rob
    out["by_seed"] = seeds

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else ("" if x[k] is None else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "overtakes_by_error.csv", rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_seed.csv", seeds)
    wcsv(DATA / "overtakes_by_event.csv",
         [{"event": i + 1, "one": int(one[i]), **{f"decl{dl:g}": int(res[dl]["ot"][i]) for dl in DECLS}} for i in range(len(field))])

    # ---- 図1：誤差の係数と、一斉に対して残る割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(DECLS))
    rem = [r["remain_vs_one"] * 100 for r in rows]
    base_rem = rows[0]["remain_vs_one"] * 100
    ax.bar(x, [base_rem] * len(x), color=LIGHT, width=0.6, label="誤差0でも残る分")
    ax.bar(x, [v - base_rem for v in rem], bottom=base_rem, color=ORANGE, width=0.6, label="申し込みの誤差の分")
    for xi, v in zip(x, rem):
        ax.text(xi, v + 1.2, f"{fmt(v)}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{dl:g}" + ("\n（共通の場）" if dl == 0.08 else "") for dl in DECLS], fontsize=9.5)
    ax.set_xlabel("申し込みの速さの誤差の係数（0.08でばらつき約8%）")
    ax.set_ylabel("一斉の追い越しの数に対して残る割合（%）"); ax.set_ylim(0, 70)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("3組・5分おき・速い組からで、一斉に対して残る追い越し")
    save(fig, f"a{NO}_remain_by_error.png", SRC + "。200回の平均どうしの比", y=-0.05)

    # ---- 図2：違う組に入った人の割合と、違う組どうしの追い越し ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    axes[0].plot(DECLS, [r["misgrouped_share"] * 100 for r in rows], "o-", color=ORANGE)
    for dl, r in zip(DECLS, rows):
        axes[0].text(dl, r["misgrouped_share"] * 100 + 1.2, f"{fmt(r['misgrouped_share'] * 100)}%", ha="center", fontsize=8.5)
    axes[0].set_xticks(DECLS); axes[0].set_xticklabels([f"{d:g}" for d in DECLS]); axes[0].set_xlim(-0.015, 0.175)
    axes[0].set_xlabel("誤差の係数"); axes[0].set_ylabel("本当の速さなら入る組と違う組の人（%）")
    axes[0].set_ylim(0, max(r["misgrouped_share"] for r in rows) * 100 * 1.25)
    axes[0].set_title("違う組に入った人", fontsize=11.5)
    sp = [r for r in rows if r["within_mean"] is not None]
    xx = np.arange(len(sp))
    axes[1].bar(xx, [r["within_mean"] / 1e4 for r in sp], color=BLUE, width=0.6, label="同じ組どうし")
    axes[1].bar(xx, [r["between_mean"] / 1e4 for r in sp], bottom=[r["within_mean"] / 1e4 for r in sp], color=ORANGE, width=0.6,
                label="違う組どうし")
    for xi, r in zip(xx, sp):
        axes[1].text(xi, r["ot_mean"] / 1e4 + 1.5, fmt(r["ot_mean"] / 1e4, 1), ha="center", fontsize=9)
    axes[1].set_xticks(xx); axes[1].set_xticklabels([f"係数{r['decl_lsd']:g}" for r in sp])
    axes[1].set_ylabel("追い越しの数（万、200回の平均）"); axes[1].set_ylim(0, max(r["ot_mean"] for r in sp) / 1e4 * 1.25)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    axes[1].set_title("増えるのは違う組どうしの追い越し", fontsize=11.5)
    fig.tight_layout()
    save(fig, f"a{NO}_misgroup_split.png", SRC)

    # ---- 図3：確かめ（間隔10分・組の数6・場を作り直す） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    labels = [r["variant"] for r in rob] + [f"場を作り直す（seed {s['seed']}）" for s in seeds]
    v8 = [r["more_008_vs_0"] * 100 for r in rob] + [s["more_008_vs_0"] * 100 for s in seeds]
    cols = [BLUE] + [LIGHT] * (len(rob) - 1) + [GRAY] * len(seeds)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, v8, color=cols, height=0.6)
    for yi, v in zip(y, v8):
        ax.text(max(v, 0) + 0.2, yi, ("+" if v >= 0 else "−") + f"{fmt(abs(v))}%", va="center", fontsize=9)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(-1.5, max(v8) * 1.2); ax.set_xlabel("誤差の係数0.08 の追い越しが、誤差0より多い割合（%）")
    ax.set_title("誤差0.08 の分：置き方を変えた確かめ")
    save(fig, f"a{NO}_checks.png", SRC)
    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
