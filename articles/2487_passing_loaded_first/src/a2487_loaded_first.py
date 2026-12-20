"""2487 先に入った方を優先する決まりと、荷を積んだ側を優先する決まりとで、全体の待ち時間は1日何分違うのか？（狭い通路）

企画141の共通の場（場の種2481）の乱数をそのまま使う。120m・すれ違える場所なし・1時間20往復・30日。
「先に入った方を優先」＝共通の場の rule="fcfs"（通路に入った車が先に通り、待つ車は待ち始めた順）。
「荷を積んだ側を優先」＝rule="loaded"（行きが先。行きの中・帰りの中では待ち始めた順）。
数える量＝1日の待ち時間の合計（30日の平均、分）の差。行き・帰りに分けた平均も並べる。
確かめ：30往復、すれ違える場所1か所（60m）、帰りを優先（速い側を優先）、場の種を変える（make_field(seed=248701〜248705)）。
帰りを優先は common.py にないので、通路を左右に映して作る：帰りの車を「入口から来る車」、行きの車を「奥から来る車」とし、
速さを入れかえ（2.0・1.5m/秒）、すれ違える場所の位置を 120−x にして rule="loaded" で数える（端・すれ違える場所の秒は
もとの作りと同じになる）。先に待ち始めた方が先も同じ映し方で数え、もとの作りとの違い（同じ秒に着いたときの順番だけが変わる）を確かめに書く。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2487×100+k）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, arrivals, simulate_day, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS, LENGTH, SPEED_GO, SPEED_BACK)

NO = 2487
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"


def run_mirror(field, per_h=20, bays=(), rule="loaded"):
    """通路を左右に映して数える（rule="loaded" なら帰り（空）が先）。返り値は run と同じ向き（dir +1＝行き）にそろえる"""
    parts = []
    for d, (g, b) in enumerate(arrivals(field, per_h)):
        r = simulate_day(b, g, length=LENGTH, bays=[LENGTH - x for x in bays], v_go=SPEED_BACK, v_back=SPEED_GO,
                         rule=rule)
        parts.append({"dir": -r["dir"], "arr": r["arr"], "wait": r["wait"], "day": np.full(len(r["dir"]), d)})
    return {k: np.concatenate([p[k] for p in parts]) for k in ("dir", "arr", "wait", "day")}


def summarize(r, label):
    w = r["wait"].astype(float); g = r["dir"] == 1
    day_tot = np.array([w[r["day"] == d].sum() / 60 for d in range(DAYS)])
    return {"label": label, "n": int(len(w)), "n_go": int(g.sum()), "n_back": int((~g).sum()),
            "wait_day_min": float(w.sum() / DAYS / 60), "mean_wait": float(w.mean()),
            "mean_wait_go": float(w[g].mean()), "mean_wait_back": float(w[~g].mean()),
            "share_wait0": float((w == 0).mean()), "share_waited_go": float((w[g] > 0).mean()),
            "share_waited_back": float((w[~g] > 0).mean()),
            "max_wait": int(w.max()), "max_wait_go": int(w[g].max()), "max_wait_back": int(w[~g].max()),
            "day_total_min": [float(x) for x in day_tot]}


def compare(a, b, label):
    """a＝先に入った方を優先、b＝比べる決まり。差＝b−a"""
    d = np.array(b["day_total_min"]) - np.array(a["day_total_min"])
    return {"label": label, "fcfs_wait_day_min": a["wait_day_min"], "other_wait_day_min": b["wait_day_min"],
            "diff_min_per_day": b["wait_day_min"] - a["wait_day_min"],
            "diff_pct": 100 * (b["wait_day_min"] / a["wait_day_min"] - 1),
            "days_other_shorter": int((d < 0).sum()), "days_equal": int((d == 0).sum()), "days_other_longer": int((d > 0).sum()),
            "daily_diff_min": float(d.min()), "daily_diff_max": float(d.max()),
            "fcfs_go": a["mean_wait_go"], "fcfs_back": a["mean_wait_back"],
            "other_go": b["mean_wait_go"], "other_back": b["mean_wait_back"]}


def write_csv(path, rows, keys):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k, "") for k in keys])


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    fc = summarize(run(F), "先に入った方を優先")
    ld = summarize(run(F, rule="loaded"), "荷を積んだ側を優先")
    bk = summarize(run_mirror(F, rule="loaded"), "帰りを優先")
    fm = summarize(run_mirror(F, rule="fcfs"), "先に入った方を優先（映した作り）")
    out["main"] = {"fcfs": fc, "loaded": ld, "compare": compare(fc, ld, "共通の場（20往復）")}
    out["back_first"] = {"summary": bk, "compare": compare(fc, bk, "帰りを優先（20往復）")}
    out["mirror_check"] = {"fcfs_mirror": fm, "diff_min_per_day_vs_fcfs": fm["wait_day_min"] - fc["wait_day_min"]}
    print("main", round(time.time() - t0, 1))

    robust = [out["main"]["compare"], out["back_first"]["compare"]]
    f30 = summarize(run(F, 30), "30往復 先に入った方"); l30 = summarize(run(F, 30, rule="loaded"), "30往復 荷を積んだ側")
    robust.append(compare(f30, l30, "30往復"))
    f1 = summarize(run(F, bays=[60]), "1か所 先に入った方"); l1 = summarize(run(F, bays=[60], rule="loaded"), "1か所 荷を積んだ側")
    robust.append(compare(f1, l1, "すれ違える場所1か所（60m）"))
    for k in range(1, 6):
        seed = NO * 100 + k
        Fk = make_field(seed=seed)
        robust.append(compare(summarize(run(Fk), "fcfs"), summarize(run(Fk, rule="loaded"), "loaded"), f"場の種{seed}"))
    out["robust"] = robust
    sd = [r["diff_min_per_day"] for r in robust if r["label"].startswith("場の種")]
    out["seed_diff_range"] = [min(sd), max(sd)]
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["label", "n", "n_go", "n_back", "wait_day_min", "mean_wait", "mean_wait_go", "mean_wait_back", "share_wait0",
            "share_waited_go", "share_waited_back", "max_wait", "max_wait_go", "max_wait_back"]
    write_csv(RES / "main_rules.csv", [fc, ld, bk, fm], keys)
    write_csv(RES / "robust.csv", robust, ["label", "fcfs_wait_day_min", "other_wait_day_min", "diff_min_per_day", "diff_pct",
                                           "days_other_shorter", "days_equal", "days_other_longer", "daily_diff_min",
                                           "daily_diff_max", "fcfs_go", "fcfs_back", "other_go", "other_back"])
    with open(DATA / "daily_total_min.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["day", "fcfs_min", "loaded_min", "back_first_min"])
        for d in range(DAYS):
            w.writerow([d + 1, fc["day_total_min"][d], ld["day_total_min"][d], bk["day_total_min"][d]])

    # ---- 図1：1日の合計と向きごとの平均 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    rows = [fc, ld, bk]; cols = [BLUE, ORANGE, GREEN]
    names = ["先に入った方\nを優先", "荷を積んだ側\nを優先", "帰りを優先\n（確かめ）"]
    v = [r["wait_day_min"] for r in rows]
    ax.bar(range(3), v, color=cols, width=0.6)
    for i, vi in enumerate(v):
        ax.text(i, vi + 2, f"{vi:.1f}分", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("1日の待ち時間の合計（30日の平均、分）"); ax.set_ylim(0, max(v) * 1.18)
    ax.set_title("1日の合計", fontsize=11)
    ax = axes[1]
    x = np.arange(2); wdt = 0.26
    for j, (r, col) in enumerate(zip(rows, cols)):
        vals = [r["mean_wait_go"], r["mean_wait_back"]]
        ax.bar(x + (j - 1) * wdt, vals, width=wdt, color=col, label=names[j].replace("\n", ""))
        for xi, vi in zip(x + (j - 1) * wdt, vals):
            ax.text(xi, vi + 0.5, f"{vi:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["行き（荷あり）", "帰り（空）"])
    ax.set_ylabel("1回あたりの待ち時間の平均（秒）")
    ax.set_ylim(0, max(max(r["mean_wait_go"], r["mean_wait_back"]) for r in rows) * 1.35)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("向きごとの平均", fontsize=11)
    fig.suptitle(f"荷を積んだ側を優先すると、1日の合計は{-out['main']['compare']['diff_min_per_day']:.1f}分短い（20往復）",
                 fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_rules_main.png", SRC + "。すれ違える場所なし・1時間20往復")

    # ---- 図2：日ごとの合計の差 ----
    dd = np.array(ld["day_total_min"]) - np.array(fc["day_total_min"])
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.bar(np.arange(1, DAYS + 1), dd, color=[ORANGE if x < 0 else GRAY for x in dd], width=0.7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(dd.mean(), color=BLUE, lw=1.2, ls="--")
    ax.text(DAYS + 0.6, dd.mean() - 1.5, f"30日の平均\n{dd.mean():.1f}分", color=BLUE, fontsize=8.5, va="top", ha="left")
    ax.set_xlim(0.3, DAYS + 4.5)
    ax.set_xlabel("日"); ax.set_ylabel("1日の合計の差（荷を積んだ側−先に入った方、分）")
    c = out["main"]["compare"]
    ax.set_title(f"30日のうち{c['days_other_shorter']}日で荷を積んだ側を優先する方が短かった")
    save(fig, f"a{NO}_daily_diff.png", SRC + "。日ごとの待ち時間の合計の差")

    # ---- 図3：確かめ ----
    labs = [r["label"] for r in robust]
    vals = [r["diff_min_per_day"] for r in robust]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    y = np.arange(len(vals))[::-1]
    colors = [BLUE, GREEN, BLUE, BLUE] + [GRAY] * 5
    ax.barh(y, vals, color=colors, height=0.65)
    for yi, vv in zip(y, vals):
        ax.text(vv - 3 if vv < 0 else vv + 3, yi, f"{vv:+.1f}分", ha="right" if vv < 0 else "left", va="center",
                fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([l if i != 1 else "帰りを優先（20往復）" for i, l in enumerate(labs)], fontsize=9)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(min(vals) * 1.25, max(max(vals), 0) + 60)
    ax.set_xlabel("1日の待ち時間の合計の差（比べる決まり−先に入った方、分）")
    ax.set_title("どの確かめでも、先に入った方を優先するより1日の合計は短い")
    save(fig, f"a{NO}_robust.png", SRC + "。緑は帰りを優先、灰色は make_field(seed=248701〜248705)")
    print("sec", round(time.time() - t0, 1), out["main"]["compare"]["diff_min_per_day"])


if __name__ == "__main__":
    main()
