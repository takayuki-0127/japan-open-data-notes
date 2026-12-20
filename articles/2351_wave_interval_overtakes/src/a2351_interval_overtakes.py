"""2351 組の間隔を0・5・10分にすると、追い越しの数はどう変わるのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
3組・速い組から・人数を均等で、組の間隔を0・2.5・5・7.5・10分にして、追い越しの数（10区間の入れかわりの組の数の合計）を
200回で平均する。一斉（1組・0分）も並べる。区間ごとの内わけと、同じ組どうし・違う組どうしの内わけ
（一斉では、3組に分けたなら入る組で分ける）も出す。
確かめ：スタートの線1秒に2人・8人（間隔0分・10分）、場を作り直す（seed 235101〜235105、間隔0分・10分）。
場面の種（2351）は、場を作り直す確かめだけに使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (iter_field, paces, make_groups, line_cross, run_course, overtakes, narrow_count, simulate,
                    field_check_rounded, q_inv, round_half_up, FIELD_EXPECTED, KM, DECL_LSD, NARROW_KM, NARROW_GAP,
                    LINE_RATE, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2351
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画130の共通の場（乱数 seed 2349）、200回"
INTERVALS = [0.0, 2.5, 5.0, 7.5, 10.0]
SPLIT_IV = [0.0, 5.0, 10.0]          # 同じ組・違う組の内わけを出す間隔（一斉も出す）


def fmt(v, nd=2):
    """図の数字：四捨五入（round half up）して3桁ごとにカンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def run(z, e, u, w, groups=3, interval_min=5.0, fast_first=True, line_rate=LINE_RATE, with_split=False):
    """simulate と同じ手順（split="count"・申し込みの誤差0.08・狭い区間4km・中で追い越せない）。
    with_split なら、同じ組どうしの追い越し（区間ごと）も数える。一斉（groups=1）のときの組は、3組に分けたなら入る組"""
    p, d, pk = paces(z, e, w)
    g = make_groups(d, groups, "count")
    t0 = line_cross(g, u, groups, interval_min, fast_first, line_rate)
    T, a, b, delay = run_course(t0, pk, NARROW_KM, NARROW_GAP, True)
    ot = overtakes(T, NARROW_KM)
    tt, c = narrow_count(a, b)
    out = {"ot": ot, "peak": int(c.max()), "last": float(T[:, -1].max()), "t0": t0}
    if with_split:
        g3 = g if groups == 3 else make_groups(d, 3, "count")
        within = np.zeros(KM, dtype=np.int64)
        for j in range(3):
            within += overtakes(T[g3 == j], NARROW_KM)
        out["within"] = within
    return out


def agg(field, with_split=False, **kw):
    rs = [run(z, e, u, w, with_split=with_split, **kw) for z, e, u, w in field]
    ot = np.array([r["ot"] for r in rs], dtype=float)                # 200×10
    res = {"ot_total": ot.sum(axis=1), "ot_by_sec": ot, "peak": np.array([r["peak"] for r in rs], dtype=float),
           "t0": [r["t0"] for r in rs]}
    if with_split:
        res["within"] = np.array([r["within"].sum() for r in rs], dtype=float)
    return res


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    same = []
    for z, e, u, w in field[:2]:
        for kw in (dict(groups=1, interval_min=0.0), dict(groups=3, interval_min=10.0)):
            s = simulate(z, e, u, w, **kw); r = run(z, e, u, w, **kw)
            same.append(bool(np.array_equal(s["ot"], r["ot"]) and s["peak"] == r["peak"]))

    res = {}
    res["one"] = agg(field, with_split=True, groups=1, interval_min=0.0)
    print("one", round(time.time() - t_start, 1))
    for iv in INTERVALS:
        res[iv] = agg(field, with_split=iv in SPLIT_IV, groups=3, interval_min=iv)
        print("iv", iv, round(time.time() - t_start, 1))
    one_mean = float(res["one"]["ot_total"].mean())
    rows = []
    for key in ["one"] + INTERVALS:
        r = res[key]; tot = r["ot_total"]
        row = {"setting": "一斉（1組）" if key == "one" else f"3組・{key:g}分おき",
               "interval_min": -1.0 if key == "one" else float(key),
               "ot_mean": float(tot.mean()), "ot_q10": float(q_inv(tot, 0.1)), "ot_q90": float(q_inv(tot, 0.9)),
               "ratio_vs_one": float(tot.mean() / one_mean),
               "change_vs_iv0": float(tot.mean() / res[0.0]["ot_total"].mean() - 1),
               "peak_mean": float(r["peak"].mean())}
        if "within" in r:
            row["within_mean"] = float(r["within"].mean()); row["between_mean"] = float((tot - r["within"]).mean())
            row["between_share"] = float((tot - r["within"]).mean() / tot.mean())
        else:
            row["within_mean"] = row["between_mean"] = row["between_share"] = None
        for k in range(KM):
            row[f"sec{k}"] = float(r["ot_by_sec"][:, k].mean())
        rows.append(row)
    # 間隔0分と2.5分で線を越える時刻が同じか（200回とも）
    same_t0 = all(np.array_equal(a, b) for a, b in zip(res[0.0]["t0"], res[2.5]["t0"]))
    d10 = res[10.0]["ot_total"] - res[0.0]["ot_total"]
    out["main"] = {
        "light_equals_simulate": same,
        "rows": rows,
        "one_ot_mean": one_mean,
        "iv0_equals_iv2_5_t0_all_events": bool(same_t0),
        "group_cross_sec": 1000 / LINE_RATE, "group_cross_min": 1000 / LINE_RATE / 60,
        "drop_iv0_to_iv10_people_mean": float(-d10.mean()),
        "drop_iv0_to_iv10_ratio_of_means": float(1 - res[10.0]["ot_total"].mean() / res[0.0]["ot_total"].mean()),
        "drop_iv0_to_iv10_mean_of_event": float(np.mean(1 - res[10.0]["ot_total"] / res[0.0]["ot_total"])),
        "events_iv10_fewer_than_iv0": int((d10 < 0).sum()),
        "drop_iv0_to_iv10_by_sec": [float(res[0.0]["ot_by_sec"][:, k].mean() - res[10.0]["ot_by_sec"][:, k].mean()) for k in range(KM)],
        "drop_iv0_to_iv10_between": float(np.mean(res[0.0]["ot_total"] - res[0.0]["within"]) - np.mean(res[10.0]["ot_total"] - res[10.0]["within"])),
        "drop_iv0_to_iv10_within": float(res[0.0]["within"].mean() - res[10.0]["within"].mean()),
        "sec0_share_base": float(res[5.0]["ot_by_sec"][:, 0].mean() / res[5.0]["ot_total"].mean()),
    }
    print("main", round(time.time() - t_start, 1))

    # ---- 確かめ：スタートの線の速さ、場を作り直す ----
    rob = []
    for rate in (2.0, 8.0):
        r1 = agg(field, groups=1, interval_min=0.0, line_rate=rate)
        r0 = agg(field, groups=3, interval_min=0.0, line_rate=rate)
        r10 = agg(field, groups=3, interval_min=10.0, line_rate=rate)
        rob.append({"variant": f"線1秒に{rate:g}人", "one": float(r1["ot_total"].mean()), "iv0": float(r0["ot_total"].mean()),
                    "iv10": float(r10["ot_total"].mean()),
                    "drop_iv0_to_iv10": float(1 - r10["ot_total"].mean() / r0["ot_total"].mean()),
                    "iv0_over_one": float(r0["ot_total"].mean() / r1["ot_total"].mean()),
                    "group_cross_min": 1000 / rate / 60})
        print("rate", rate, round(time.time() - t_start, 1))
    rob.insert(0, {"variant": "共通の場（線1秒に4人）", "one": one_mean, "iv0": float(res[0.0]["ot_total"].mean()),
                   "iv10": float(res[10.0]["ot_total"].mean()), "drop_iv0_to_iv10": out["main"]["drop_iv0_to_iv10_ratio_of_means"],
                   "iv0_over_one": float(res[0.0]["ot_total"].mean() / one_mean), "group_cross_min": 1000 / LINE_RATE / 60})
    for k in range(1, 6):
        sd = NO * 100 + k
        f2 = list(iter_field(seed=sd))
        r1 = agg(f2, groups=1, interval_min=0.0)
        r0 = agg(f2, groups=3, interval_min=0.0); r10 = agg(f2, groups=3, interval_min=10.0)
        rob.append({"variant": f"場を作り直す（seed {sd}）", "one": float(r1["ot_total"].mean()), "iv0": float(r0["ot_total"].mean()),
                    "iv10": float(r10["ot_total"].mean()),
                    "drop_iv0_to_iv10": float(1 - r10["ot_total"].mean() / r0["ot_total"].mean()),
                    "iv0_over_one": float(r0["ot_total"].mean() / r1["ot_total"].mean()), "group_cross_min": 1000 / LINE_RATE / 60})
        del f2
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else ("" if x[k] is None else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "overtakes_by_interval.csv", rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "overtakes_by_event.csv",
         [{"event": i + 1, "one": int(res["one"]["ot_total"][i]),
           **{f"iv{iv:g}": int(res[iv]["ot_total"][i]) for iv in INTERVALS}} for i in range(len(field))])

    # ---- 図1：間隔ごとの追い越しの数（同じ組どうし・違う組どうし） ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    keys = ["one"] + INTERVALS
    x = np.arange(len(keys))
    labs = ["一斉\n（1組）"] + [f"3組\n{iv:g}分おき" for iv in INTERVALS]
    tot = [r["ot_mean"] for r in rows]
    for xi, r in zip(x, rows):
        if r["within_mean"] is None:
            ax.bar(xi, r["ot_mean"] / 1e4, color=GRAY, width=0.6)
        else:
            ax.bar(xi, r["within_mean"] / 1e4, color=BLUE, width=0.6)
            ax.bar(xi, r["between_mean"] / 1e4, bottom=r["within_mean"] / 1e4, color=ORANGE, width=0.6)
        ax.text(xi, r["ot_mean"] / 1e4 + 2.5, fmt(r["ot_mean"] / 1e4, 1), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("追い越しの数（万、200回の平均）"); ax.set_ylim(0, max(tot) / 1e4 * 1.15)
    ax.legend(handles=[Patch(color=BLUE, label="同じ組どうし（一斉は、3組に分けたなら入る組で分けた）"),
                       Patch(color=ORANGE, label="違う組どうし"), Patch(color=GRAY, label="内わけは数えていない")],
              frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("組の間隔と追い越しの数（3組・速い組から）")
    save(fig, f"a{NO}_overtakes_by_interval.png", SRC + "。0分と2.5分は線を越える時刻が同じで、同じ結果")

    # ---- 図2：区間ごとの内わけ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    secs = np.arange(KM)
    for key, col, ls, lab in [("one", GRAY, "-", "一斉（1組）"), (0.0, ORANGE, "-", "3組・0分おき"),
                              (5.0, BLUE, "-", "3組・5分おき（基本）"), (10.0, GREEN, "--", "3組・10分おき")]:
        v = res[key]["ot_by_sec"].mean(axis=0) / 1e4
        v[NARROW_KM] = np.nan                       # 狭い区間は作りで0なので線を切る
        ax.plot(secs, v, marker="o", ms=4, color=col, ls=ls, label=lab)
    ax.axvspan(NARROW_KM - 0.4, NARROW_KM + 0.4, color=LIGHT, alpha=0.35, lw=0)
    ax.text(NARROW_KM, 1.0, "狭い区間\n（追い越し0）", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(secs); ax.set_xticklabels([f"{k}〜{k + 1}" for k in secs], fontsize=9)
    ax.set_xlabel("区間（km）。4〜5km は狭い区間で、中では追い越せない"); ax.set_ylabel("追い越しの数（万、200回の平均）")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("追い越しの多くは最初の数km で起きる")
    save(fig, f"a{NO}_overtakes_by_section.png", SRC)

    # ---- 図3：確かめ（線の速さ、場を作り直す） ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    labels = [r["variant"] for r in rob]
    v0 = [r["iv0"] / 1e4 for r in rob]; v10 = [r["iv10"] / 1e4 for r in rob]
    y = np.arange(len(rob))[::-1]
    ax.barh(y + 0.18, v0, height=0.34, color=ORANGE, label="3組・0分おき")
    ax.barh(y - 0.18, v10, height=0.34, color=GREEN, label="3組・10分おき")
    for yi, r in zip(y, rob):
        ax.text(max(r["iv0"], r["iv10"]) / 1e4 + 1, yi, f"−{fmt(r['drop_iv0_to_iv10'] * 100)}%", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(v0 + v10) * 1.2); ax.set_xlabel("追い越しの数（万、200回の平均）。右の％は0分→10分の減り")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("線の速さや場を変えても、10分おきのほうが少ない")
    save(fig, f"a{NO}_checks.png", SRC)
    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
