"""2725 台数を10台から40台に増やすと、均等に受け持つ決まりで連鎖が始まる使用の割合は何%まで上がるのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回、ばらつき±5ポイント・一様、残り全部で均等に受け持つ）。
台数を10・20・30・40台にして、使用の割合の平均 m を0.1ポイント刻みで上げ、
「全部止まる回の割合が初めて50%以上になる m」（全部に広がる線）と「連鎖が起きる回が初めて出る m」（連鎖の出はじめ）を数える。
比べる式：みな同じ（幅0）なら (n−1)÷n、幅±5ポイントの出はじめは (n−1)÷n−5ポイント。
確かめ：幅0・±2.5ポイント、場の作り直し（2725×100＋1〜5）。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, n_stopped, field_check, round_half_up,
                    FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN)


def fmt(x, nd):
    """図の数字：四捨五入（round half up）"""
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


NO = 2725
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場（乱数 seed 2721）"
NS = (10, 20, 30, 40)


def grid(d, lo=0.80):
    """lo から 0.1ポイント刻みで、m＋d＜1 の範囲（m は小数3桁に丸める）"""
    out = []
    k = 0
    while True:
        m = round(lo + 0.001 * k, 3)
        if m + d >= 1 - 1e-12:
            break
        out.append(m)
        k += 1
    return out


def curve(F, n, d, ms):
    """m ごとの（止まる台数の平均、全部止まる回の%、連鎖が起きる回の%）"""
    f0 = first_mask(F, n)
    rows = []
    for m in ms:
        x = n_stopped(cascade_equal(loads(F, n, m, d), f0), f0)
        rows.append((m, float(x.mean()), float((x == n - 1).mean() * 100), float((x > 0).mean() * 100)))
    return rows


def lines(rows):
    first = next((r[0] for r in rows if r[3] > 0), None)
    half = next((r[0] for r in rows if r[2] >= 50), None)
    return first, half


def lo_for(n, d):
    """探し始め：式の出はじめ (n−1)÷n−d の1ポイント下（それより下では、いちばん高い台に止まった台の分を
    全部足しても100%を超えないので、連鎖は起きない。作りどおり）"""
    return float(np.floor(((n - 1) / n - d - 0.01) * 1000 + 1e-9) / 1000)


def search(F, n, d, lo=0.80):
    """0.1ポイント刻みで上げ、線が見つかったらやめる（作り直しの確かめ用）"""
    f0 = first_mask(F, n)
    first = None
    for m in grid(d, lo):
        x = n_stopped(cascade_equal(loads(F, n, m, d), f0), f0)
        if first is None and (x > 0).any():
            first = m
        if (x == n - 1).mean() >= 0.5:
            return first, m
    return first, None


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な比べ：幅±5ポイント、台10〜40、80%から0.1ポイント刻み ----
    curves = {}
    main_ = {"d": 0.05, "by_n": []}
    for n in NS:
        rows = curve(F, n, 0.05, grid(0.05))
        curves[n] = rows
        first, half = lines(rows)
        at = {f"{m:.2f}": None for m in (0.86, 0.88, 0.90, 0.92, 0.93, 0.94)}
        for r in rows:
            key = f"{r[0]:.2f}"
            if key in at and abs(r[0] - float(key)) < 1e-9:
                at[key] = {"mean_stopped": r[1], "all_pct": r[2], "any_pct": r[3]}
        mid = max(r[3] - r[2] for r in rows)
        main_["by_n"].append({"n": n, "max_mid_pct_over_m": mid, "formula_same_line": (n - 1) / n, "formula_first_d005": (n - 1) / n - 0.05,
                              "sim_first": first, "sim_line": half,
                              "line_minus_formula_same_pt": (half - (n - 1) / n) * 100,
                              "max_m_allowed_below": 1 - 0.05, "at": at})
    for b in main_["by_n"]:
        b["gap_line_minus_first_pt"] = (b["sim_line"] - b["sim_first"]) * 100
    main_["line_rise_10_to_40_pt"] = (main_["by_n"][-1]["sim_line"] - main_["by_n"][0]["sim_line"]) * 100
    main_["first_rise_10_to_40_pt"] = (main_["by_n"][-1]["sim_first"] - main_["by_n"][0]["sim_first"]) * 100
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：幅0・±2.5ポイント ----
    rob = []
    for d in (0.0, 0.025):
        for n in NS:
            first, half = search(F, n, d, lo_for(n, d))
            rob.append({"d": d, "n": n, "formula_same_line": (n - 1) / n, "formula_first": (n - 1) / n - d,
                        "search_from": lo_for(n, d), "sim_first": first, "sim_line": half})
    out["robust_width"] = rob
    print("width", round(time.time() - t0, 1))

    # ---- 確かめ：場の作り直し（2725×100＋k） ----
    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        row = {"seed": NO * 100 + k}
        for n in NS:
            first, half = search(Fk, n, 0.05, lo_for(n, 0.05))
            row[f"n{n}_first"] = first
            row[f"n{n}_line"] = half
        ref.append(row)
    out["robust_refield"] = ref
    print("refield", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "lines_by_n.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["d", "n", "formula_same_line", "formula_first", "sim_first", "sim_line"])
        for b in main_["by_n"]:
            w.writerow([0.05, b["n"], b["formula_same_line"], b["formula_first_d005"], b["sim_first"], b["sim_line"]])
        for r in rob:
            w.writerow([r["d"], r["n"], r["formula_same_line"], r["formula_first"], r["sim_first"], r["sim_line"]])
    with open(RES / "refield.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = list(ref[0].keys())
        w.writerow(keys)
        for r in ref:
            w.writerow([r[k] for k in keys])
    with open(DATA / "all_stop_by_m.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "m", "mean_stopped", "all_stop_pct", "any_chain_pct"])
        for n in NS:
            for r in curves[n]:
                w.writerow([n, r[0], r[1], r[2], r[3]])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図 ----
    cols = {10: BLUE, 20: GREEN, 30: ORANGE, 40: INK}
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for n in NS:
        ms = [r[0] * 100 for r in curves[n]]
        ax.plot(ms, [r[2] for r in curves[n]], color=cols[n], lw=1.8, label=f"{n}台")
    ax.axhline(50, color=GRAY, lw=0.8, ls="--")
    ax.text(80.2, 52, "50%", color=GRAY, fontsize=9)
    ax.set_xlabel("ふだんの使用の割合の平均（%）")
    ax.set_ylabel("全部止まる回の割合（%）")
    ax.set_ylim(0, 102)
    ax.set_xlim(80, 95)
    ax.set_title("台数を増やすと、全部止まる割合が上がり出す使用の割合は右へずれる")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_all_stop_by_m.png", SRC + "。ばらつき±5ポイント・均等・20,000回")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    xs = np.array(NS)
    ax.plot(xs, [b["formula_same_line"] * 100 for b in main_["by_n"]], color=GRAY, marker="s", ls="--",
            label="式：みな同じなら (n−1)÷n")
    ax.plot(xs, [b["sim_line"] * 100 for b in main_["by_n"]], color=BLUE, marker="o", lw=2,
            label="数えた：全部に広がる線（±5ポイント）")
    ax.plot(xs, [b["sim_first"] * 100 for b in main_["by_n"]], color=ORANGE, marker="^", lw=1.5,
            label="数えた：連鎖の出はじめ（±5ポイント）")
    ax.plot(xs, [b["formula_first_d005"] * 100 for b in main_["by_n"]], color=GRAY, marker="v", ls=":",
            label="式：出はじめ (n−1)÷n−5ポイント")
    for b in main_["by_n"]:
        ax.annotate(fmt(b["sim_line"] * 100, 1), (b["n"], b["sim_line"] * 100), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9, color=BLUE)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n}台" for n in NS])
    ax.set_ylabel("使用の割合の平均（%）")
    ax.set_ylim(83, 99)
    ax.set_title("全部に広がる線は式の (n−1)÷n より下にとどまる")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, f"a{NO}_lines_by_n.png", SRC + "。0.1ポイント刻みで探した")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for d, mk, c in ((0.0, "s", GRAY), (0.025, "^", GREEN), (0.05, "o", BLUE)):
        if d == 0.05:
            ys = [b["sim_line"] * 100 for b in main_["by_n"]]
        else:
            ys = [r["sim_line"] * 100 for r in rob if r["d"] == d]
        lab = {0.0: "幅0（みな同じ）", 0.025: "幅±2.5ポイント", 0.05: "幅±5ポイント（主な比べ）"}[d]
        ax.plot(xs, ys, marker=mk, color=c, lw=1.8, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n}台" for n in NS])
    ax.set_ylabel("全部に広がる線（使用の割合の平均、%）")
    ax.set_ylim(84, 99)
    ax.set_title("ばらつきの幅が広いほど、どの台数でも線は下がる")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, f"a{NO}_lines_by_width.png", SRC + "。均等・20,000回")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
