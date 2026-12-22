"""2744 遅れを印と画面の真ん中の距離で測るのと、カメラが何コマ遅れて動き出すかで測るのとで、10通りの追いかけ方の良い順は入れかわるのか？（カメラの遅れ）

企画162の共通の場（場の種2733、10通りの記録・各60秒・1秒60コマ）のまま、METHODS10 の10通りの追いかけ方で数える。
距離＝遅れの60秒平均（全コマ、小さいほど良い）。動き出しの遅れ＝止まる→動く（51回）それぞれの start_delay_frames
（画面が印の動く向きに0.1単位動いたコマまでのコマの数、2秒で届かなければ nan）の平均（nan を除く、小さいほど良い）。
順の付け方：値の小さい順。同じ値は METHODS10 の並び順で前を上にする（安定な並べかえ）。「同じ値」は、
コマの数の平均を小数3桁に四捨五入した値で比べる（丸める前の値の差は計算の誤差の大きさで、results に残す）。
一致の度合い＝順位どうしの相関（順位の数で出した相関の係数）と、順の同じ追いかけ方の数。
確かめ：記録を作り直す（seed 2744×100＋1〜5）、動いたとする距離0.05・0.2、1秒30コマ。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, run, lag, events, start_delay_frames, field_check, FIELD_EXPECTED, METHODS10,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2744
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場、乱数 seed 2733"
R = lambda x, nd=4: round_half_up(x, nd)
NAMES = [nm for nm, _ in METHODS10]


def rank(vals):
    """小さい順の順位。同じ値は METHODS10 の並び順で前を上にする（安定な並べかえ）"""
    order = np.argsort(np.asarray(vals), kind="stable")
    r = np.empty(len(vals), int); r[order] = np.arange(1, len(vals) + 1)
    return r


def measure(recs, mode="60", dist=0.1):
    rows = []
    for nm, md in METHODS10:
        S = run(recs, mode, md)
        ds = []
        for i, r in enumerate(recs):
            for te in events(r, "start"):
                j = int(np.searchsorted(r["t0"], te - 1e-9))
                ds.append(start_delay_frames(S, i, te, np.sign(r["vx"][j]), dist=dist))
        ds = np.array(ds)
        rows.append({"method": nm, "mean_lag_raw": float(lag(S)[S["mask"]].mean()),
                     "delay_raw": float(np.nanmean(ds)), "nan": int(np.isnan(ds).sum()), "n": len(ds),
                     "delays": ds})
    lag_r = [R(r["mean_lag_raw"]) for r in rows]
    dly_r = [R(r["delay_raw"], 3) for r in rows]
    rd, rf = rank(lag_r), rank(dly_r)
    rho = float(np.corrcoef(rd, rf)[0, 1])
    for r, a, b, lr, dr in zip(rows, rd, rf, lag_r, dly_r):
        r["mean_lag"] = lr; r["start_delay_frames"] = dr; r["rank_dist"] = int(a); r["rank_delay"] = int(b)
    return rows, rho, int((rd == rf).sum())


def table(rows):
    return [{"method": r["method"], "mean_lag": r["mean_lag"], "rank_dist": r["rank_dist"],
             "start_delay_frames": r["start_delay_frames"], "rank_delay": r["rank_delay"],
             "nan": r["nan"], "n": r["n"]} for r in rows]


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    recs = make_records()
    rows, rho, same = measure(recs)
    out["main"] = {"methods": table(rows), "rank_corr": R(rho), "same_rank": same,
                   "order_dist": [NAMES[i] for i in np.argsort([r["rank_dist"] for r in rows])],
                   "order_delay": [NAMES[i] for i in np.argsort([r["rank_delay"] for r in rows])]}
    # 同じ値の確かめ（毎コマ5% と ばね 強さ10・止まり1.0）
    a, b = rows[0], rows[5]
    out["main"]["tie_check"] = {
        "methods": [a["method"], b["method"]],
        "rounded": [a["start_delay_frames"], b["start_delay_frames"]],
        "raw": [a["delay_raw"], b["delay_raw"]], "raw_diff": a["delay_raw"] - b["delay_raw"],
        "same_count_per_event": int(np.sum(a["delays"] == b["delays"])), "n": a["n"],
        "sum_frames": [float(np.nansum(a["delays"])), float(np.nansum(b["delays"]))],
        "rank_given": [a["rank_delay"], b["rank_delay"]]}
    # 同じ値の順を逆にした場合（並び順で後を上にする）と、同じ値に同じ順位の平均（7.5位）を付けた場合
    rd = np.array([r["rank_dist"] for r in rows]); rf = np.array([r["rank_delay"] for r in rows])
    rv = rf.copy(); rv[0], rv[5] = rf[5], rf[0]
    ra = rf.astype(float); ra[0] = ra[5] = (rf[0] + rf[5]) / 2
    out["main"]["tie_check"]["if_reversed"] = {"rank_delay": [int(rv[0]), int(rv[5])], "same_rank": int((rd == rv).sum()),
                                               "rank_corr": R(np.corrcoef(rd, rv)[0, 1])}
    out["main"]["tie_check"]["if_average_rank"] = {"rank_delay": [float(ra[0]), float(ra[5])],
                                                   "same_rank": int((rd == ra).sum()),
                                                   "rank_corr": R(np.corrcoef(rd, ra)[0, 1])}
    # 動き出し1回ごとのコマ（data）
    per = []
    k = 0
    for i, r in enumerate(recs):
        for te in events(r, "start"):
            j = int(np.searchsorted(r["t0"], te - 1e-9))
            d = {"record": i + 1, "t_start": R(te, 2), "kind_after": ("歩く" if abs(r["vx"][j]) == 4 else "走る")}
            for rr in rows:
                v = rr["delays"][k]
                d[rr["method"]] = "" if np.isnan(v) else int(v)
            per.append(d); k += 1

    # 確かめ
    robust = []
    def add(label, rws, rh, sm):
        dv = [r["start_delay_frames"] for r in rws]
        ties = [f"{rws[i]['method']}={rws[j]['method']}" for i in range(len(dv)) for j in range(i + 1, len(dv)) if dv[i] == dv[j]]
        d = {"case": label, "rank_corr": R(rh), "same_rank": sm, "delay_ties": "／".join(ties) if ties else "なし",
             "nan_total": int(sum(r["nan"] for r in rws))}
        for r in rws:
            d[f"rank_dist:{r['method']}"] = r["rank_dist"]; d[f"rank_delay:{r['method']}"] = r["rank_delay"]
        robust.append(d)
        return d
    add("主な置き方（seed 2733・0.1単位・1秒60コマ）", rows, rho, same)
    detail = {}
    for k2 in range(1, 6):
        sd = NO * 100 + k2
        rw, rh, sm = measure(make_records(seed=sd))
        add(f"記録を作り直す seed {sd}", rw, rh, sm); detail[f"seed{sd}"] = table(rw)
    for dist in (0.05, 0.2):
        rw, rh, sm = measure(recs, dist=dist)
        add(f"動いたとする距離 {dist}単位", rw, rh, sm); detail[f"dist{dist}"] = table(rw)
    rw, rh, sm = measure(recs, mode="30")
    add("1秒30コマ（コマの数で）", rw, rh, sm); detail["fps30"] = table(rw)
    out["robust"] = [{k3: v for k3, v in d.items() if ":" not in k3} |
                     {"lead_rank_dist": d["rank_dist:毎コマ10%＋先回り1"], "lead_rank_delay": d["rank_delay:毎コマ10%＋先回り1"]}
                     for d in robust]
    out["robust_detail"] = detail

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "ranks.csv", table(rows))
    write_csv(RES / "robust.csv", robust)
    write_csv(DATA / "start_delay_per_event.csv", per)
    figs(rows, out)
    print(json.dumps(out["main"], ensure_ascii=False))
    print(json.dumps(out["robust"], ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def figs(rows, out):
    # 図1：2つの物差しの順位（左右に並べて線で結ぶ）
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for r in rows:
        moved = r["rank_dist"] != r["rank_delay"]
        c = ORANGE if moved else GRAY
        ax.plot([0, 1], [r["rank_dist"], r["rank_delay"]], "o-", color=c, lw=2.0 if moved else 1.2, ms=6)
        ax.text(-0.04, r["rank_dist"], f"{r['method']}  {r['mean_lag']:.4f}", ha="right", va="center", fontsize=8.5)
        ax.text(1.04, r["rank_delay"], f"{r['start_delay_frames']:.3f}コマ  {r['method']}", ha="left", va="center",
                fontsize=8.5)
    ax.set_xlim(-0.95, 1.95); ax.set_ylim(10.6, 0.4)
    ax.set_xticks([0, 1], ["距離（60秒の平均）の順", "動き出しの遅れ（コマ）の順"])
    ax.set_yticks(range(1, 11), [f"{k}位" for k in range(1, 11)])
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    m = out["main"]
    ax.set_title(f"順が同じなのは10通りのうち{m['same_rank']}通り（順位どうしの相関 {m['rank_corr']:.4f}）", fontsize=11)
    save(fig, f"a{NO}_rank_slope.png", SRC + "。オレンジは順位が動いた追いかけ方。動き出しの遅れの同じ値は並び順で前を上にした")

    # 図2：距離と動き出しの遅れの散らばり
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    pos = {"毎コマ50%": (0.02, 0.9), "毎コマ10%＋先回り1": (0.42, 1.0), "毎コマ30%": (0.02, 5.6), "毎コマ20%": (0.42, 3.4),
           "ばね 強さ10・止まり0.5": (0.08, 9.8), "毎コマ10%": (0.78, 4.4), "ばね 強さ10・止まり1.0": (0.9, 6.0),
           "毎コマ5%": (1.32, 9.6), "ばね 強さ5・止まり1.0": (1.62, 13.0), "枠4＋毎コマ10%": (2.3, 25.0)}
    for r in rows:
        c = BLUE if r["method"].startswith("毎コマ") and "先回り" not in r["method"] else (
            ORANGE if r["method"].startswith("ばね") else (GREEN if "先回り" in r["method"] else INK))
        ax.plot(r["mean_lag"], r["start_delay_frames"], "o", color=c, ms=7, zorder=3)
        tx, ty = pos[r["method"]]
        ax.annotate(r["method"], (r["mean_lag"], r["start_delay_frames"]), xytext=(tx, ty), textcoords="data",
                    fontsize=8.5, ha="right" if tx > r["mean_lag"] + 0.0 and r["method"].startswith("枠") else "left",
                    va="center", arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.7, "shrinkA": 2, "shrinkB": 4})
    ax.set_xlabel("距離：遅れの60秒の平均（単位）"); ax.set_ylabel("動き出しの遅れ（51回の平均、コマ）")
    ax.set_xlim(0, 2.7); ax.set_ylim(0, 26)
    ax.set_title("先回りは距離で3位、動き出しで1位", fontsize=11)
    save(fig, f"a{NO}_scatter.png", SRC + "。10通りの記録・1秒60コマ")

    # 図3：置き方を変えたときの、順が同じ数と相関
    rb = out["robust"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(rb))[::-1]
    ax.barh(y, [d["same_rank"] for d in rb], color=[INK] + [BLUE] * 5 + [ORANGE] * 2 + [GREEN], height=0.6)
    for yy, d in zip(y, rb):
        ax.text(d["same_rank"] + 0.1, yy, f"{d['same_rank']}通り（相関 {d['rank_corr']:.4f}、先回り 距離{d['lead_rank_dist']}位・動き出し{d['lead_rank_delay']}位）",
                va="center", fontsize=8)
    ax.set_yticks(y, [d["case"] for d in rb], fontsize=8.5)
    ax.set_xlim(0, 10); ax.set_xlabel("2つの物差しで順が同じ追いかけ方の数（10通りのうち）")
    save(fig, f"a{NO}_robust.png", SRC + "。記録を作り直したものは seed 274401〜274405")


if __name__ == "__main__":
    main()
