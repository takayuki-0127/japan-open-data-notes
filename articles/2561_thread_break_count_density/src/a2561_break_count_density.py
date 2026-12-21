"""2561 1本の糸は1か所でしか切れないので、試験で切れた位置の数から弱い所の密度を見込むと、本当の1mあたり0.5か所をどれだけ少なく見るのか？（糸の強さ）

企画147の共通の場（場の種2553）。試験の長さ1m（10万片）。
密度の見込み＝弱い所で切れた片の数÷試した長さ（m）。切れた位置が弱い所かは piece_weak で知る
（作成者は知っているが、試験の担当は切れた位置しか見られない、と置く）。
確かめ：試験の長さ10cm・50cm・10m、場で数えた本当の密度0.49659、弱い所の割合0.3・1.0/m、
場の作り直し（seed 256101〜256105）。この場面は場面の乱数を使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, piece_weak, field_check, FIELD_EXPECTED, WEAK_P, CELLS, N_THREADS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2561）。企画147の共通の場（乱数 seed 2553）の決まり"
LENGTHS = (10, 50, 100, 1000)
NAME = {10: "10cm", 50: "50cm", 100: "1m", 1000: "10m"}


def by_length(F, L, p=WEAK_P, true_density=0.5):
    """試験の長さ L（cm）で、弱い所で切れた片から密度を見込む"""
    S, W = F["S"], F["weak"]
    pw = piece_weak(F, L)                       # 切れた位置が弱い所か
    k = CELLS // L
    cnt = W[:, :k * L].reshape(S.shape[0], k, L).sum(axis=2)   # 片に入っていた弱い所の数
    n_pieces = pw.size
    meters = n_pieces * L / 100
    est = pw.sum() / meters
    field_density = W[:, :k * L].sum() / meters
    formula = (1 - (1 - p) ** L) / (L / 100)
    has = cnt > 0
    return {
        "length_cm": L, "n_pieces": int(n_pieces), "tested_m": float(meters),
        "broke_at_weak": int(pw.sum()), "share_broke_at_weak": float(pw.mean()),
        "est_density_per_m": float(est), "formula_density_per_m": float(formula),
        "true_density_per_m": true_density, "field_density_per_m": float(field_density),
        "under_pct_vs_true": float((1 - est / true_density) * 100),
        "under_pct_vs_field": float((1 - est / field_density) * 100),
        "formula_under_pct_vs_true": float((1 - formula / true_density) * 100),
        "weak_in_pieces": int(cnt.sum()), "pieces_with_weak": int(has.sum()),
        "pieces_with_2plus_weak": int((cnt >= 2).sum()),
        "missed_extra_weak": int((cnt - 1).clip(min=0).sum()),
        "pieces_with_weak_but_broke_elsewhere": int((has & ~pw).sum()),
        "count_dist": {str(c): int((cnt == c).sum()) for c in range(0, 4)} | {"4+": int((cnt >= 4).sum())},
    }


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows = {L: by_length(F, L) for L in LENGTHS}
    out["main"] = rows[100]
    out["by_length"] = [rows[L] for L in LENGTHS]
    del F

    # 確かめ：弱い所の割合を変える（1mあたり0.3・1.0）
    robust = []
    for p, d in ((0.003, 0.3), (0.010, 1.0)):
        G = make_field(p=p)
        for L in (10, 100, 1000):
            r = by_length(G, L, p=p, true_density=d)
            robust.append({"kind": f"p={p}", "seed": 2553, "p": p, **{k: v for k, v in r.items() if k != "count_dist"}})
        del G
    # 確かめ：場を作り直す（seed 256101〜256105）、1mの試験
    for k in range(1, 6):
        sd = 2561 * 100 + k
        G = make_field(seed=sd)
        r = by_length(G, 100)
        robust.append({"kind": "reseed", "seed": sd, "p": WEAK_P, **{k2: v for k2, v in r.items() if k2 != "count_dist"}})
        del G
    out["robust"] = robust
    rs = [r for r in robust if r["kind"] == "reseed"]
    out["reseed_summary"] = {"under_pct_vs_true_min": min(r["under_pct_vs_true"] for r in rs),
                             "under_pct_vs_true_max": max(r["under_pct_vs_true"] for r in rs),
                             "est_min": min(r["est_density_per_m"] for r in rs),
                             "est_max": max(r["est_density_per_m"] for r in rs)}

    # 書き出し
    cols = ["length_cm", "n_pieces", "tested_m", "broke_at_weak", "est_density_per_m", "formula_density_per_m",
            "field_density_per_m", "under_pct_vs_true", "under_pct_vs_field", "formula_under_pct_vs_true",
            "weak_in_pieces", "pieces_with_weak", "pieces_with_2plus_weak", "missed_extra_weak",
            "pieces_with_weak_but_broke_elsewhere"]
    with open(RES / "by_length.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols)
        for L in LENGTHS:
            w.writerow([rows[L][c] for c in cols])
    rcols = ["kind", "seed", "p", "true_density_per_m"] + cols
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(rcols)
        for r in robust:
            w.writerow([r[c] for c in rcols])
    with open(DATA / "weak_count_per_piece.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["length_cm", "weak_in_piece", "pieces"])
        for L in LENGTHS:
            for c, v in rows[L]["count_dist"].items():
                w.writerow([L, c, v])
    # 式の線（図1用）
    Ls = np.array([10, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000])
    with open(DATA / "formula_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["length_cm", "formula_density_per_m"])
        for L in Ls:
            w.writerow([int(L), (1 - (1 - WEAK_P) ** L) / (L / 100)])

    # 図1：試験の長さと見込みの密度
    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = np.array(LENGTHS) / 100
    ax.plot(Ls / 100, (1 - (1 - WEAK_P) ** Ls) / (Ls / 100), color=GRAY, lw=1.5, label="式 (1−(1−0.005)^区間の数)÷長さ")
    ax.plot(xs, [rows[L]["est_density_per_m"] for L in LENGTHS], "o", color=BLUE, ms=7, label="場で数えた見込み")
    ax.axhline(0.5, color=ORANGE, ls="--", lw=1.2, label="本当の密度 0.5/m")
    for L in LENGTHS:
        ax.annotate(f"{rows[L]['est_density_per_m']:.3f}", (L / 100, rows[L]["est_density_per_m"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=9, color=BLUE)
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([NAME[L] for L in LENGTHS])
    ax.set_ylim(0, 0.6); ax.set_xlabel("試験の長さ"); ax.set_ylabel("弱い所の密度の見込み（1mあたり）")
    ax.set_title("切れた位置から見込む密度は、試験の片が長いほど少なくなる")
    ax.legend(fontsize=9, loc="lower left", frameon=False)
    save(fig, "a2561_density_by_length.png", SRC + "。見込み＝弱い所で切れた片の数÷試した長さ")

    # 図2：1mの片に入っていた弱い所の数
    d = rows[100]["count_dist"]
    labels = ["0か所", "1か所", "2か所", "3か所", "4か所以上"]
    vals = [d["0"], d["1"], d["2"], d["3"], d["4+"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, vals, color=[GRAY, BLUE, ORANGE, ORANGE, ORANGE])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.12)
    ax.set_ylabel("1mの片の数（全部で10万片）"); ax.set_xlabel("1mの片に入っていた弱い所の数")
    ax.set_title("2か所以上入った片も、切れる位置は1か所（オレンジ）")
    save(fig, "a2561_weak_per_1m_piece.png", SRC + "。1本の糸を端から1mずつ切り分けた10万片")

    # 図3：確かめ（弱い所の割合・作り直し）
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    items = [("共通の場\n0.5/m", rows[100])] + \
            [(f"0.3/m", r) for r in robust if r["kind"] == "p=0.003" and r["length_cm"] == 100] + \
            [(f"1.0/m", r) for r in robust if r["kind"] == "p=0.01" and r["length_cm"] == 100] + \
            [(f"作り直し\n{r['seed']}", r) for r in rs]
    xl = [a for a, _ in items]; yv = [r["under_pct_vs_true"] for _, r in items]
    bars = ax.bar(range(len(items)), yv, color=[BLUE] + [GREEN, GREEN] + [LIGHT] * len(rs))
    for i, v in enumerate(yv):
        ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(items))); ax.set_xticklabels(xl, fontsize=8.5)
    ax.set_ylim(0, max(yv) * 1.15)
    ax.set_ylabel("本当の密度より少なく見る割合（%）")
    ax.set_title("1mの試験で少なく見る割合（弱い所の割合と場を変えて）")
    save(fig, "a2561_robust_1m.png", SRC + "。0.3/m・1.0/m は弱い所の割合を変えた場、作り直しは seed 256101〜256105")

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a2561_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))
    print("field all_equal", out["field_check"]["all_equal"], "run_sec", out["run_sec"])


if __name__ == "__main__":
    main()
