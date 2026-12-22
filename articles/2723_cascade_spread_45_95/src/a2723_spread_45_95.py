"""2723 使用の割合の平均が70%でも台ごとに45〜95%と散らばると、均等に受け持つ決まりで連鎖が起きる割合はどれだけ増えるのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回）。台10・残り全部で均等に受け持つ決まり・使用の割合の平均70%。
台ごとのばらつきの幅 d＝0・±5・±10・±15・±20・±25ポイント（一様）を並べ、連鎖が起きる回（1台以上続けて止まる回）の割合を数える。
問いを直した：企画案の「40〜90%」では、いちばん高い台が90%で、止まった台の分（最大90%÷9＝10ポイント）を足しても
100%を超えないので連鎖は必ず0%（作りどおり）。平均70%と幅±25ポイントを保ち、45〜95%にした。40〜90%（一様・三角の形）は確かめに数える。
確かめ：平均65〜74%、台20、場の作り直し5通り（seed 2723×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, n_stopped, field_check, round_half_up,
                    FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2723
M = 0.70
WIDTHS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場（20,000回、乱数 seed 2721）"


def fmt(x, nd):
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


def summ(x, n):
    return {"any_pct": float((x > 0).mean() * 100), "mean_stopped": float(x.mean()),
            "all_pct": float((x == n - 1).mean() * 100), "middle_pct": float(((x > 0) & (x < n - 1)).mean() * 100)}


def run(F, n, m, d):
    f0 = first_mask(F, n)
    u = loads(F, n, m, d)
    return n_stopped(cascade_equal(u, f0), f0), u


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    by_w = []
    dist25 = None
    for n in (10, 20):
        for d in WIDTHS:
            x, u = run(F, n, M, d)
            row = {"n": n, "d_pt": round(d * 100, 1), "low_pct": round((M - d) * 100, 1), "high_pct": round((M + d) * 100, 1),
                   **summ(x, n), "u_max_pct": float(u.max() * 100)}
            by_w.append(row)
            if n == 10 and d == 0.25:
                dist25 = np.bincount(x, minlength=n)
    main_s = {"by_width_n10": [r for r in by_w if r["n"] == 10], "dist_n10_d25": [int(c) for c in dist25]}

    # 企画案どおりの40〜90%（一様、平均65%）と、三角の形40〜90%（いちばん多い所80%、平均70%）
    f0 = first_mask(F, 10)
    x, u = run(F, 10, 0.65, 0.25)
    main_s["plan_uniform_40_90"] = {**summ(x, 10), "u_mean_pct": float(u.mean() * 100), "u_max_pct": float(u.max() * 100)}
    v = F["v"][:, :10]
    ut = np.where(v < 0.8, 0.4 + np.sqrt(v * 0.5 * 0.4), 0.9 - np.sqrt((1 - v) * 0.5 * 0.1))
    x = n_stopped(cascade_equal(ut, f0), f0)
    main_s["plan_triangle_40_80_90"] = {**summ(x, 10), "u_mean_pct": float(ut.mean() * 100), "u_max_pct": float(ut.max() * 100)}
    main_s["formula_max_add_pt_at_90"] = 90 / 9
    out["main"] = main_s
    print("main", round(time.time() - t0, 1))

    # 平均65〜74%（±20・±25ポイント）
    by_m = []
    for d in (0.15, 0.20, 0.25):
        for mp in range(65, 75):
            if mp / 100 + d >= 1:
                break
            x, _ = run(F, 10, mp / 100, d)
            by_m.append({"d_pt": round(d * 100, 1), "m_pct": float(mp), **summ(x, 10)})
    out["by_mean"] = by_m

    refield = []
    for kk in range(1, 6):
        Fk = make_field(seed=NO * 100 + kk)
        x, _ = run(Fk, 10, M, 0.25)
        x20, _ = run(Fk, 10, M, 0.20)
        refield.append({"seed": NO * 100 + kk, **{f"d25_{k}": v for k, v in summ(x, 10).items()},
                        "d20_any_pct": float((x20 > 0).mean() * 100)})
    out["refield"] = refield
    out["by_width_n20"] = [r for r in by_w if r["n"] == 20]
    print("refield", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_width.csv", by_w)
    wcsv(RES / "by_mean.csv", by_m)
    wcsv(RES / "refield.csv", refield)
    wcsv(DATA / "dist_n10_d25.csv", [{"stopped": i, "runs": int(c), "pct": float(c / dist25.sum() * 100)} for i, c in enumerate(dist25)])

    # ---- 図1：幅ごとの連鎖が起きる割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    xx = np.arange(len(WIDTHS))
    for n, col, off in ((10, BLUE, -0.18), (20, ORANGE, 0.18)):
        vals = [r["any_pct"] for r in by_w if r["n"] == n]
        ax.bar(xx + off, vals, width=0.36, color=col, label=f"{n}台")
        for xi, vv in zip(xx, vals):
            ax.text(xi + off, vv + 0.8, f"{fmt(vv, 3)}%" if vv > 0 else "0", ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"±{int(round(d * 100))}\n（{int(round((M - d) * 100))}〜{int(round((M + d) * 100))}%）" if d > 0 else "なし\n（みな70%）"
                        for d in WIDTHS], fontsize=8.5)
    ax.set_ylim(0, 50); ax.set_xlabel("台ごとのばらつきの幅（ポイント）")
    ax.set_ylabel("連鎖が起きる回の割合（%）")
    ax.set_title("平均70%のまま幅を広げる：±25ポイント（45〜95%）で初めて連鎖")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_any_by_width.png", SRC + "。残り全部で均等に受け持つ決まり・使用の割合の平均70%")

    # ---- 図2：45〜95%（10台）の止まる台数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    pct = dist25 / dist25.sum() * 100
    ax.bar(np.arange(10), pct, color=[GREEN] + [ORANGE] * 8 + [BLUE], width=0.75)
    for i, p in enumerate(pct):
        ax.text(i, p + 1.2, fmt(p, 3), ha="center", fontsize=8)
    ax.set_xticks(np.arange(10)); ax.set_ylim(0, 75)
    ax.set_xlabel("1台の止まりから続けて止まる台数"); ax.set_ylabel("回の割合（%）")
    ax.set_title("45〜95%（平均70%・10台）：連鎖が起きると多くは全部止まる")
    save(fig, f"a{NO}_dist_45_95.png", SRC + "。台10・幅±25ポイント")

    # ---- 図3：平均65〜74%で幅ごと ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for d, col in ((0.25, ORANGE), (0.20, BLUE), (0.15, GRAY)):
        rows = [r for r in by_m if r["d_pt"] == round(d * 100, 1)]
        ax.plot([r["m_pct"] for r in rows], [r["any_pct"] for r in rows], marker="o", ms=4, color=col,
                label=f"±{int(round(d * 100))}ポイント")
    ax.axvline(70, color=GRAY, lw=0.8, ls=":")
    ax.set_xlim(64.5, 74.5); ax.set_ylim(0, 100)
    ax.set_xlabel("ふだんの使用の割合の平均（%）"); ax.set_ylabel("連鎖が起きる回の割合（%）")
    ax.set_title("平均が同じでも、幅が広いほど連鎖は低い平均から出る（10台）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_any_by_mean.png", SRC + "。1ポイント刻み。±25ポイントは74%まで（いちばん高い台が100%未満）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
