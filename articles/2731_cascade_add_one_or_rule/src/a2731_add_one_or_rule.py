"""2731 使用の割合80%の10台で、台を1台足すのと、受け持たせ方を隣の1台から均等に変えるのとでは、連鎖で止まる台数はどちらがより減るのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回）。もとは台10・隣の1台が全部受け持つ・平均80%・ばらつき±5ポイント。
① 台を1台足す：同じ仕事を11台で分ける（平均80%×10÷11、幅も10÷11倍、乱数は先頭11台）。隣の1台のまま。
② 受け持たせ方を残り全部で均等に変える（10台のまま）。
③（確かめ）11台にして均等にも変える。
数える量：止まる台数の平均、全部止まる回の割合、最後に残る台数、止まる台数÷(n−1)。
確かめ：もとの平均85・88・90%、もとの平均40〜90%（1ポイント刻み）、場を作り直す（seed 2731×100＋1〜5）。
場面の乱数は使っていない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, cascade_neighbor, n_stopped, field_check,
                    FIELD_EXPECTED, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2731
D = 0.05
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場、乱数 seed 2721"
SETS = (("base", "もと（10台・隣の1台）", 10, "neighbor"), ("add1", "①台を1台足す（11台・隣の1台）", 11, "neighbor"),
        ("rule", "②均等に変える（10台・均等）", 10, "equal"), ("both", "③11台・均等", 11, "equal"))


def fmt(x, nd):
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


def run(F, n, rule, m10):
    """m10 はもとの10台の平均。11台では同じ仕事を11台で分ける（平均と幅を10÷11倍）"""
    m, d = (m10, D) if n == 10 else (m10 * 10 / 11, D * 10 / 11)
    u = loads(F, n, m, d)
    f0 = first_mask(F, n)
    fn = cascade_neighbor if rule == "neighbor" else cascade_equal
    x = n_stopped(fn(u, f0), f0)
    return {"n": n, "rule": rule, "m10": m10, "m_per_machine": m, "d_per_machine": d,
            "total_load_mean": float(u.sum(1).mean()),
            "mean_stopped": float(x.mean()), "all_pct": float((x == n - 1).mean() * 100),
            "zero_pct": float((x == 0).mean() * 100), "middle_pct": float(((x > 0) & (x < n - 1)).mean() * 100),
            "remain_mean": float((n - 1 - x).mean()), "stopped_share_pct": float(x.mean() / (n - 1) * 100),
            "u_min": float(u.min())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    main_ = {key: dict(run(F, n, rule, 0.80), label=lab) for key, lab, n, rule in SETS}
    main_["reduce_add1"] = main_["base"]["mean_stopped"] - main_["add1"]["mean_stopped"]
    main_["reduce_rule"] = main_["base"]["mean_stopped"] - main_["rule"]["mean_stopped"]
    # 隣の1台：2台の和が100%を超えれば受け持った台が止まる。11台の最小の使用の割合×2
    main_["add1_min_pair_sum_lower_bound"] = 2 * main_["add1"]["u_min"]
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：もとの平均85・88・90% ----
    out["other_m"] = [{key: run(F, n, rule, m) for key, lab, n, rule in SETS} | {"m10": m} for m in (0.85, 0.88, 0.90)]
    # ---- 確かめ2：もとの平均40〜90%（1ポイント刻み） ----
    grid = []
    for m in np.round(np.arange(0.40, 0.9001, 0.01), 2):
        row = {"m10": float(m)}
        for key, lab, n, rule in SETS:
            r = run(F, n, rule, float(m))
            row[f"{key}_mean"] = r["mean_stopped"]; row[f"{key}_share_pct"] = r["stopped_share_pct"]
        grid.append(row)
    out["grid"] = grid
    # 止まり始め（平均が0を超える最初のもとの平均）と全部（止まる割合100%）になる最初のもとの平均
    def first_m(key, cond):
        for g in grid:
            if cond(g[f"{key}_share_pct"]):
                return g["m10"]
        return None
    out["grid_marks"] = {key: {"first_any": first_m(key, lambda s: s > 0), "first_all": first_m(key, lambda s: s >= 100)}
                         for key, *_ in SETS}
    # ---- 確かめ3：場を作り直す（80%） ----
    ref = []
    for k in range(1, 6):
        s = NO * 100 + k
        Fk = make_field(seed=s)
        row = {"seed": s}
        for key, lab, n, rule in SETS:
            row[f"{key}_mean"] = run(Fk, n, rule, 0.80)["mean_stopped"]
        ref.append(row)
    out["refield"] = ref
    print("checks", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for r_ in rows_:
                f.write(",".join(f"{r_[k]:.6f}" if isinstance(r_[k], float) else str(r_[k]) for k in ks) + "\n")
    rows = []
    for m_, block in [(0.80, main_)] + [(b["m10"], b) for b in out["other_m"]]:
        for key, lab, n, rule in SETS:
            r = block[key]
            rows.append({"m10": m_, "setting": key, "n": n, "rule": rule, "m_per_machine": r["m_per_machine"],
                         "mean_stopped": r["mean_stopped"], "all_pct": r["all_pct"], "zero_pct": r["zero_pct"],
                         "remain_mean": r["remain_mean"], "stopped_share_pct": r["stopped_share_pct"]})
    wcsv(RES / "settings.csv", rows)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "grid_40_90.csv", grid)

    cols = {"base": GRAY, "add1": ORANGE, "rule": BLUE, "both": GREEN}
    # ---- 図1：80% の3つの置き方 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    keys = ["base", "add1", "rule", "both"]
    ys = [main_[k]["mean_stopped"] for k in keys]
    ax.bar(range(4), ys, color=[cols[k] for k in keys], width=0.6)
    for i, k in enumerate(keys):
        ax.text(i, ys[i] + 0.2, f"{fmt(ys[i], 3)}台\n（{main_[k]['n'] - 1}台中）", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([main_[k]["label"].replace("（", "\n（") for k in keys], fontsize=9)
    ax.set_ylim(0, 12.5); ax.set_ylabel("1台の止まりで続けて止まる台数の平均")
    ax.set_title("もとの使用の割合の平均80%（11台は同じ仕事を11台で分ける）")
    save(fig, f"a{NO}_three_settings_80.png", SRC + "。ばらつき±5ポイント（11台は10÷11倍）。20,000回", y=-0.06)

    # ---- 図2：もとの平均40〜90%で、止まる台数÷(n−1) ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = [g["m10"] * 100 for g in grid]
    styles = {"base": "-", "add1": "--", "rule": "-", "both": ":"}
    for key, lab, n, rule in SETS:
        ax.plot(xs, [g[f"{key}_share_pct"] for g in grid], styles[key], color=cols[key], lw=1.8, label=lab)
    ax.axvline(80, color=INK, lw=0.8, ls=":")
    ax.text(80.4, 50, "80%", fontsize=9)
    ax.set_xlabel("もとの10台の使用の割合の平均（%）"); ax.set_ylabel("止まる台数÷（台数−1）（%）")
    ax.set_ylim(-3, 105); ax.set_xlim(40, 90)
    ax.set_title("もとの平均を40〜90%に変えると（1ポイント刻み）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.43, 0.1))
    save(fig, f"a{NO}_share_by_m.png", SRC + "。11台は同じ仕事を11台で分ける（平均と幅を10÷11倍）")

    # ---- 図3：もとの平均80・85・88・90% ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    blocks = [(0.80, main_)] + [(b["m10"], b) for b in out["other_m"]]
    wd = 0.2
    for j, key in enumerate(keys):
        ys = [b[key]["mean_stopped"] for _, b in blocks]
        ax.bar(np.arange(4) + (j - 1.5) * wd, ys, wd, color=cols[key], label=main_[key]["label"])
        for i, y in enumerate(ys):
            ax.text(i + (j - 1.5) * wd, y + 0.15, fmt(y, 2), ha="center", fontsize=7)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{int(round(m_ * 100))}%" for m_, _ in blocks])
    ax.set_xlabel("もとの10台の使用の割合の平均"); ax.set_ylabel("止まる台数の平均")
    ax.set_ylim(0, 13.5)
    ax.set_title("もとの平均ごとの止まる台数の平均")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    save(fig, f"a{NO}_by_base_m.png", SRC + "。ばらつき±5ポイント（11台は10÷11倍）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
