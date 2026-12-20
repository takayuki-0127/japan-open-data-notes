"""2330 2席の列に3人組を乗せるとき、組をばらさない決まりで、3人組の待ちは2人組の待ちの何倍なのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日、基準の乗せ方：優先なし・ひとり乗りの列なし・帰る人なし・飛ばす上限10組・2席×4列）。
組の人数ごとに、ふつうの列の待ち（人ごとの平均）を line_stats(res, 0, [k]) で数え、3人組÷2人組を出す。
飛ばされた回数：common.py は返さないので、この場面のファイルに、基準の乗せ方と同じ乗せ方で
「台ごとに列を前から見て、入らずにその台を見送った回数」を組ごとに数える関数を書く（乗った秒が common.py と一致することを確かめる）。
確かめ：飛ばさない（skip_max=0）、2組まで、30組まで、席の数だけで乗せる（row_rule=False）、くり返しの場 seed=[2330, k]（k＝1〜10）。
"""
import json
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, simulate_day, line_stats, seat_stats, sizes_from_u, dispatch_times, field_check,
                    round_half_up, FIELD_EXPECTED, ROWS, SEATS_PER_ROW, OPEN_S, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2330）。企画128の共通の場（乱数 seed 2325）"
SIZES = (1, 2, 3, 4, 5)


def skips_day(day, skip_max=10, row_rule=True):
    """基準の乗せ方（ふつうの列だけ）で1日を動かし、組ごとの乗った秒と、入らずに台を見送った回数を返す"""
    t = day["t"]; N = len(t)
    size = sizes_from_u(day["u_size"])
    need = (size + 1) // 2 if row_rule else size.copy()
    cap = ROWS if row_rule else ROWS * SEATS_PER_ROW
    board = np.full(N, -1, dtype=np.int64)
    skip = np.zeros(N, dtype=np.int64)
    q = deque(); i = 0
    for T in dispatch_times():
        T = int(T)
        while i < N and t[i] <= T:
            q.append(i); i += 1
        free = cap; k = 0
        while k < len(q) and free > 0:
            g = q[k]
            if need[g] <= free:
                del q[k]; free -= need[g]; board[g] = T
            else:
                skip[g] += 1; k += 1
                if k > skip_max:
                    break
        if i >= N and not q and T >= OPEN_S:
            break
    return board, skip, size


def by_size(res):
    return {str(k): line_stats(res, 0, [k]) for k in SIZES}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(seed=2325)

    variants = [("基準（飛ばすのは10組まで）", {}), ("飛ばさない（0組）", {"skip_max": 0}), ("2組まで", {"skip_max": 2}),
                ("30組まで", {"skip_max": 30}), ("席の数だけで乗せる（列を使わない）", {"row_rule": False})]
    rows = []
    main_bs = None
    for name, kw in variants:
        res = run_field(F, **kw)
        bs = by_size(res)
        all_ = line_stats(res, 0)
        # 飛ばされた回数（同じ乗せ方を場面のファイルで動かす）
        sk = {k: [] for k in SIZES}; match = True
        for d, (g, c) in zip(F, res):
            b, s, sz = skips_day(d, kw.get("skip_max", 10), kw.get("row_rule", True))
            match &= bool(np.array_equal(b, g["board"]))
            for k in SIZES:
                sk[k].append(s[sz == k])
        sk = {k: np.concatenate(v) for k, v in sk.items()}
        row = {"variant": name, "skip_max": kw.get("skip_max", 10), "row_rule": int(kw.get("row_rule", True)),
               "all_mean_min": all_["mean"], "ratio_3_over_2": bs["3"]["mean"] / bs["2"]["mean"],
               "diff_3_minus_2_min": bs["3"]["mean"] - bs["2"]["mean"], "board_match_common": int(match)}
        for k in SIZES:
            row[f"mean_{k}_min"] = bs[str(k)]["mean"]
        for k in SIZES:
            row[f"skip_mean_{k}"] = float(sk[k].mean())
        for k in SIZES:
            row[f"skip_share_{k}"] = float((sk[k] > 0).mean())
        rows.append(row)
        if not kw:
            main_bs = bs; main_sk = sk; main_ss = seat_stats(res)
    base = rows[0]
    out["main"] = {
        "by_size": main_bs, "ratio_3_over_2": base["ratio_3_over_2"], "diff_3_minus_2_min": base["diff_3_minus_2_min"],
        "all_mean_min": base["all_mean_min"],
        "ratio_max_3_over_2": main_bs["3"]["max_mean"] / main_bs["2"]["max_mean"],
        "skip_mean": {str(k): float(main_sk[k].mean()) for k in SIZES},
        "skip_share": {str(k): float((main_sk[k] > 0).mean()) for k in SIZES},
        "skip_max_count": {str(k): int(main_sk[k].max()) for k in SIZES},
        "skip_mean_x2min": {str(k): float(main_sk[k].mean() * 2) for k in SIZES},
        "groups": {str(k): int(len(main_sk[k])) for k in SIZES},
        "rows_needed": {str(k): (k + 1) // 2 for k in SIZES},
        "board_match_common": bool(base["board_match_common"]),
    }
    out["variants"] = rows

    # 飛ばされた回数の分かれ方（3人組・4人組・5人組）
    dist = []
    for n in range(0, int(max(main_sk[k].max() for k in SIZES)) + 1):
        r = {"skips": n}
        for k in SIZES:
            r[f"share_{k}"] = float((main_sk[k] == n).mean())
        dist.append(r)
    out["skip_dist"] = dist

    # くり返しの場
    rep = []
    for k in range(1, 11):
        res = run_field(make_field(seed=[2330, k]))
        bs = by_size(res)
        rep.append({"k": k, **{f"mean_{s}_min": bs[str(s)]["mean"] for s in SIZES},
                    "ratio_3_over_2": bs["3"]["mean"] / bs["2"]["mean"], "diff_3_minus_2_min": bs["3"]["mean"] - bs["2"]["mean"]})
    out["repeat"] = rep
    out["repeat_ratio_range"] = [min(x["ratio_3_over_2"] for x in rep), max(x["ratio_3_over_2"] for x in rep)]
    out["repeat_diff_range_min"] = [min(x["diff_3_minus_2_min"] for x in rep), max(x["diff_3_minus_2_min"] for x in rep)]
    out["estimate_kbrief"] = {"2": 28.426, "3": 29.583, "ratio": 1.041, "1": 27.864, "4": 29.230, "5": 29.823,
                              "skip0": 1.007, "skip2": 1.027, "skip30": 1.041, "seat_only": 1.049}
    e = out["estimate_kbrief"]
    out["estimate_match"] = bool(all(round_half_up(main_bs[str(k)]["mean"], 3) == e[str(k)] for k in SIZES)
                                 and round_half_up(base["ratio_3_over_2"], 3) == e["ratio"]
                                 and round_half_up(rows[1]["ratio_3_over_2"], 3) == e["skip0"]
                                 and round_half_up(rows[2]["ratio_3_over_2"], 3) == e["skip2"]
                                 and round_half_up(rows[3]["ratio_3_over_2"], 3) == e["skip30"]
                                 and round_half_up(rows[4]["ratio_3_over_2"], 3) == e["seat_only"])

    with open(RES / "a2330_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "variants.csv", rows)
    wcsv(RES / "repeat.csv", rep)
    wcsv(RES / "skip_dist.csv", dist)
    sz_rows = [{"size": k, "groups": len(main_sk[k]), "rows_needed": (k + 1) // 2, "mean_wait_min": main_bs[str(k)]["mean"],
                "daymax_mean_min": main_bs[str(k)]["max_mean"], "skip_mean": float(main_sk[k].mean()),
                "skip_share": float((main_sk[k] > 0).mean())} for k in SIZES]
    wcsv(DATA / "by_size.csv", sz_rows)

    # ---- 図1：組の人数ごとの待ち ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    v = [main_bs[str(k)]["mean"] for k in SIZES]
    cols = [GRAY, BLUE, ORANGE, GRAY, GRAY]
    ax.bar(range(5), v, color=cols, width=0.6)
    for k, vv in enumerate(v):
        ax.text(k, vv + 0.5, f"{vv:.3f}分", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{k}人組\n（{(k + 1) // 2}列）" for k in SIZES])
    ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel("ふつうの列の待ちの平均（分）")
    ax.set_title(f"3人組の待ちは2人組の{base['ratio_3_over_2']:.3f}倍（+{base['diff_3_minus_2_min']:.3f}分）")
    save(fig, "a2330_wait_by_size.png", SRC)

    # ---- 図2：飛ばされた回数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    xs = np.arange(len(dist)); w = 0.26
    for j, (k, col) in enumerate(((3, ORANGE), (4, GRAY), (5, GREEN))):
        hv = [100 * r[f"share_{k}"] for r in dist]
        ax.bar(xs + (j - 1) * w, hv, width=w, color=col, label=f"{k}人組（平均{main_sk[k].mean():.3f}回）")
        for x, h in zip(xs, hv):
            ax.text(x + (j - 1) * w, h + 1, f"{h:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels([r["skips"] for r in dist])
    ax.set_xlabel("入らずに台を見送った回数（1組あたり）"); ax.set_ylabel("組の割合（%）")
    ax.set_ylim(0, 100)
    ax.set_title("2列以上を使う組が、入らずに見送った回数（1人組・2人組は0回）")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2330_skip_counts.png", SRC)

    # ---- 図3：乗せ方を変えたときの3人組÷2人組 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    lab = ["基準\n（10組まで）", "飛ばさない\n（0組）", "2組まで", "30組まで", "席の数だけ\nで乗せる"]
    v = [r["ratio_3_over_2"] for r in rows]
    for k, (vv, r, col) in enumerate(zip(v, rows, [BLUE, LIGHT, LIGHT, LIGHT, GREEN])):
        ax.plot([k, k], [1, vv], color=col, lw=2.5)
        ax.scatter([k], [vv], s=70, color=col, zorder=3, edgecolor=INK, lw=0.6)
        ax.text(k, vv + 0.004, f"{vv:.3f}倍\n（2人組{r['mean_2_min']:.1f}分）", ha="center", fontsize=8.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(0.98, 1.08); ax.axhline(1, color=INK, lw=0.8); ax.set_xlim(-0.6, 4.6)
    ax.set_ylabel("3人組の待ち÷2人組の待ち（1で同じ）")
    ax.set_title(f"乗せ方を変えても、3人組の待ちは2人組の{min(v):.3f}〜{max(v):.3f}倍")
    save(fig, "a2330_ratio_by_rule.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
