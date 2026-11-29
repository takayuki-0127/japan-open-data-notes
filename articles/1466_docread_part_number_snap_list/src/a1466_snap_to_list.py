"""1466 読み取った品番を、決まった品番の一覧のいちばん近いものに寄せて直すと、誤りはどれだけ減り、一覧にない新しい品番はどれだけ別の品番に化けるのか？（架空のデータ）

作成者が置いた架空の伝票の品番の欄（数字6けた、000000〜999999）。
一覧：登録された品番5,000個。基本は「続き番号のかたまり」（50個続きのかたまりを100個、始まりの番号はでたらめ）。
       比べとして、5,000個をでたらめに選んだ一覧も作る。
新しい品番：一覧にまだない品番。続き番号の一覧では、かたまりの最後の次の番号（1〜3個先）、でたらめの一覧ではでたらめの番号。
1か月の明細は10万行。98%は一覧の品番（どれも同じ確率）、2%は新しい品番（100個のどれも同じ確率）。
読み取り：1けたごとに確率 p（基本1%）で読み違える。行ごとの読みにくさとして、平均1の対数正規の倍率（対数の標準偏差0.3）を掛ける。
  読み違えた字は、70%は形の似た字（1と7、3と8、5と6、0と9）に、30%はほかのでたらめな字になる（2と4は似た字を置かず、いつもでたらめ）。
扱い方（人に回した行は人が正しく直すと置く）：
  ① 何もしない
  ② 一覧にあるかだけ確かめ、ない行は人に回す
  ③ 一覧にない行は、1けただけ違う一覧の品番が1つだけならそれに直し、0個か2個以上なら人に回す
  ④ ③と同じだが、2個以上のときは番号のいちばん小さい品番に直す（人に回すのは0個のときだけ）
数えるもの：残る誤り（人に回らずに、本当と違う品番のまま残る行）、人に回る行、新しい品番の行のうち別の品番に化けた行。
乱数で1か月を100回。
確かめ：一覧の作り（続き番号・でたらめ）×一覧の大きさ（2,000・5,000・20,000個）×p（0.5・1・2%）×新しい品番の割合（1・2・5%）の54通り（各8回）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1466
SRC = "架空の伝票の品番の読み取り（作成者が置いた品番の一覧と読み違えの確率からの乱数、seed 1466）"
SPACE, DIG = 1_000_000, 6
POW = 10 ** np.arange(DIG - 1, -1, -1)
N_LIST, BLOCK = 5000, 50
N_NEW = 100
N_LINES = 100_000
P_BASE, NEW_SHARE = 0.01, 0.02
SIM_SHARE = 0.7
PAIR = {1: 7, 7: 1, 3: 8, 8: 3, 5: 6, 6: 5, 0: 9, 9: 0}
LEGIBLE_SD = 0.3
REPS, GRID_REPS = 100, 8
METHODS = ["①何もしない", "②一覧にない行を人に回す", "③候補が1つなら直す", "④候補が2つ以上なら番号の小さい方へ"]


def r(x, d=4):
    return round(float(x), d) + 0.0


def make_list(rng, kind, n_list):
    used = np.zeros(SPACE, bool)
    if kind == "続き番号":
        n_block = n_list // BLOCK
        starts = []
        while len(starts) < n_block:
            s = int(rng.integers(0, SPACE - BLOCK - 10))
            if used[max(0, s - 5): s + BLOCK + 5].any():
                continue
            used[s: s + BLOCK] = True
            starts.append(s)
        starts = np.array(starts)
        ends = starts + BLOCK - 1
        new = []
        pick = rng.choice(n_block, N_NEW, replace=n_block < N_NEW)
        cnt = {}
        for b in pick:
            cnt[b] = cnt.get(b, 0) + 1
        for b, c in cnt.items():
            for k in range(1, c + 1):
                new.append(ends[b] + k)
        new = np.array(sorted(set(new)))
        while len(new) < N_NEW:   # 足りないぶんは、かたまりの次の番号をもう1つ先へ
            b = int(rng.integers(0, n_block))
            k = 1
            while ends[b] + k in set(new.tolist()):
                k += 1
            if k <= 3:
                new = np.array(sorted(set(new.tolist()) | {ends[b] + k}))
        new = new[:N_NEW]
    else:
        reg = rng.choice(SPACE, n_list, replace=False)
        used[reg] = True
        cand = rng.choice(SPACE, N_NEW * 3, replace=False)
        new = cand[~used[cand]][:N_NEW]
    reg = np.flatnonzero(used)
    return reg, new, used


def to_digits(codes):
    return (codes[:, None] // POW[None, :]) % 10


def misread(rng, codes, p):
    d = to_digits(codes)
    n = len(codes)
    leg = np.exp(rng.normal(-LEGIBLE_SD ** 2 / 2, LEGIBLE_SD, n))
    pr = np.minimum(p * leg, 0.5)
    wrong = rng.random((n, DIG)) < pr[:, None]
    sim = rng.random((n, DIG)) < SIM_SHARE
    pair = np.vectorize(lambda x: PAIR.get(int(x), -1))(np.arange(10))[d]
    other = (d + rng.integers(1, 10, (n, DIG))) % 10
    newd = np.where(sim & (pair >= 0), pair, other)
    d2 = np.where(wrong, newd, d)
    return (d2 * POW).sum(axis=1)


def neighbors(codes):
    """1けただけ違う番号（n×54）"""
    d = to_digits(codes)
    out = []
    for j in range(DIG):
        for k in range(1, 10):
            nd = (d[:, j] + k) % 10
            out.append(codes + (nd - d[:, j]) * POW[j])
    return np.stack(out, axis=1)


def apply_methods(truth, read, is_new, used):
    in_list = used[read]
    res = {}
    n = len(truth)
    # ①
    res[METHODS[0]] = {"silent_wrong": (read != truth), "to_human": np.zeros(n, bool), "final": read.copy()}
    # ②
    res[METHODS[1]] = {"silent_wrong": in_list & (read != truth), "to_human": ~in_list, "final": read.copy()}
    # ③④
    idx = np.flatnonzero(~in_list)
    nb = neighbors(read[idx])
    hit = used[nb]
    ncand = hit.sum(axis=1)
    nb_masked = np.where(hit, nb, SPACE + 1)
    smallest = nb_masked.min(axis=1)
    for m, multi_fix in [(METHODS[2], False), (METHODS[3], True)]:
        final = read.copy()
        human = np.zeros(n, bool)
        fix = (ncand == 1) | (multi_fix & (ncand >= 2))
        final[idx[fix]] = smallest[fix]
        human[idx[~fix]] = True
        res[m] = {"silent_wrong": ~human & (final != truth), "to_human": human, "final": final}
    res["_ncand"] = (idx, ncand)
    return res


def run_month(rng, kind, n_list, p, new_share, reg=None, new=None, used=None):
    if reg is None:
        reg, new, used = make_list(rng, kind, n_list)
    is_new = rng.random(N_LINES) < new_share
    truth = np.where(is_new, new[rng.integers(0, len(new), N_LINES)], reg[rng.integers(0, len(reg), N_LINES)])
    read = misread(rng, truth, p)
    out = apply_methods(truth, read, is_new, used)
    rows = {}
    for m in METHODS:
        o = out[m]
        sw, hu = o["silent_wrong"], o["to_human"]
        rows[m] = {"silent_wrong_per10k": sw.sum() / N_LINES * 1e4, "to_human_per10k": hu.sum() / N_LINES * 1e4,
                   "new_morphed_share": (sw & is_new).sum() / max(is_new.sum(), 1),
                   "known_silent_wrong_per10k": (sw & ~is_new).sum() / N_LINES * 1e4,
                   "new_silent_share_of_silent": (sw & is_new).sum() / max(sw.sum(), 1)}
    misread_any = (read != truth)
    extra = {"misread_per10k": misread_any.sum() / N_LINES * 1e4,
             "misread_in_list_share": (misread_any & used[read]).sum() / max(misread_any.sum(), 1),
             "new_with_unique_candidate": None}
    idx, ncand = out["_ncand"]
    newmask = is_new[idx] & (read[idx] == truth[idx])
    extra["new_correct_read_cand0"] = (ncand[newmask] == 0).mean() if newmask.any() else 0.0
    extra["new_correct_read_cand1"] = (ncand[newmask] == 1).mean() if newmask.any() else 0.0
    extra["new_correct_read_cand2p"] = (ncand[newmask] >= 2).mean() if newmask.any() else 0.0
    return rows, extra, (truth, read, is_new, out)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "list_size": N_LIST, "block": BLOCK, "new_codes": N_NEW, "lines_per_month": N_LINES,
           "p_digit": P_BASE, "new_share": NEW_SHARE, "similar_share": SIM_SHARE, "legibility_log_sd": LEGIBLE_SD,
           "reps": REPS, "pairs": "1-7,3-8,5-6,0-9"}

    main_rows, extra_rows = [], []
    keep = None
    for kind in ["続き番号", "でたらめ"]:
        for i in range(REPS):
            rows, extra, detail = run_month(rng, kind, N_LIST, P_BASE, NEW_SHARE)
            if kind == "続き番号" and i == 0:
                keep = detail
            for m, v in rows.items():
                main_rows.append({"list": kind, "method": m, "rep": i, **v})
            extra_rows.append({"list": kind, "rep": i, **{k: v for k, v in extra.items() if v is not None}})
    md = pd.DataFrame(main_rows)
    agg = md.groupby(["list", "method"], sort=False).agg(
        silent_wrong_per10k=("silent_wrong_per10k", "mean"),
        silent_p10=("silent_wrong_per10k", lambda x: x.quantile(0.1)), silent_p90=("silent_wrong_per10k", lambda x: x.quantile(0.9)),
        to_human_per10k=("to_human_per10k", "mean"), new_morphed_share=("new_morphed_share", "mean"),
        known_silent_wrong_per10k=("known_silent_wrong_per10k", "mean"),
        new_silent_share_of_silent=("new_silent_share_of_silent", "mean")).reset_index().round(4)
    agg.to_csv(RES / "methods.csv", index=False)
    res["methods"] = agg.to_dict(orient="records")
    ed = pd.DataFrame(extra_rows).groupby("list", sort=False).mean(numeric_only=True).drop(columns="rep").round(4).reset_index()
    ed.to_csv(RES / "reading_facts.csv", index=False)
    res["reading_facts"] = ed.to_dict(orient="records")

    def g(lst, m, k):
        return float(agg[(agg["list"] == lst) & (agg.method == m)][k].iloc[0])
    summ = {}
    for lst in ["続き番号", "でたらめ"]:
        s0 = g(lst, METHODS[0], "silent_wrong_per10k")
        s1 = g(lst, METHODS[1], "silent_wrong_per10k")
        summ[lst] = {m: {"silent_vs_nothing": r(g(lst, m, "silent_wrong_per10k") / s0, 4),
                         "silent_vs_check_only": r(g(lst, m, "silent_wrong_per10k") / s1, 4),
                         "human_vs_check_only": r(g(lst, m, "to_human_per10k") / g(lst, METHODS[1], "to_human_per10k"), 4)}
                     for m in METHODS}
    res["ratios"] = summ

    # 1か月（続き番号・1回目）の明細の一部
    truth, read, is_new, out = keep
    sample = pd.DataFrame({"line": np.arange(N_LINES), "is_new": is_new.astype(int), "truth": truth, "read": read,
                           "final_m3": out[METHODS[2]]["final"], "human_m3": out[METHODS[2]]["to_human"].astype(int),
                           "final_m4": out[METHODS[3]]["final"], "human_m4": out[METHODS[3]]["to_human"].astype(int)})
    interesting = sample[(sample.truth != sample.read) | (sample.is_new == 1)]
    interesting.head(500).to_csv(DATA / "month1_lines_sample.csv", index=False)

    # 確かめ：54通り
    grid = []
    for kind in ["続き番号", "でたらめ"]:
        for n_list in [2000, 5000, 20000]:
            for p in [0.005, 0.01, 0.02]:
                for ns in [0.01, 0.02, 0.05]:
                    acc = {m: [] for m in METHODS}
                    for _ in range(GRID_REPS):
                        rows, _, _ = run_month(rng, kind, n_list, p, ns)
                        for m in METHODS:
                            acc[m].append(rows[m])
                    row = {"list": kind, "list_size": n_list, "p_digit": p, "new_share": ns}
                    for m, key in zip(METHODS, ["m1", "m2", "m3", "m4"]):
                        row[f"{key}_silent_per10k"] = r(np.mean([x["silent_wrong_per10k"] for x in acc[m]]), 2)
                        row[f"{key}_human_per10k"] = r(np.mean([x["to_human_per10k"] for x in acc[m]]), 2)
                        row[f"{key}_new_morphed"] = r(np.mean([x["new_morphed_share"] for x in acc[m]]), 4)
                    row["m3_silent_vs_m2"] = r(row["m3_silent_per10k"] / row["m2_silent_per10k"], 3)
                    row["m3_human_vs_m2"] = r(row["m3_human_per10k"] / row["m2_human_per10k"], 3)
                    grid.append(row)
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid54.csv", index=False)
    gsum = {}
    for kind in ["続き番号", "でたらめ"]:
        x = gd[gd["list"] == kind]
        gsum[kind] = {k: [float(x[k].min()), float(x[k].max())] for k in
                      ["m3_new_morphed", "m4_new_morphed", "m3_silent_vs_m2", "m3_human_vs_m2", "m2_silent_per10k", "m3_silent_per10k"]}
    res["grid54"] = gsum

    # 図1：扱い方ごとの残る誤りと人に回る行（続き番号）
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
    a = agg[agg["list"] == "続き番号"]
    lab = ["①何も\nしない", "②一覧にない\n行を人に回す", "③候補が1つ\nなら直す", "④2つ以上は\n小さい方へ"]
    for ax, key, title, col in [(axs[0], "silent_wrong_per10k", "人に回らずに残る誤り（1万行あたり）", ORANGE),
                                (axs[1], "to_human_per10k", "人に回る行（1万行あたり）", BLUE)]:
        vals = a[key].values
        ax.bar(range(4), vals, 0.6, color=col)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.015, f"{v:.3f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels(lab, fontsize=8.5)
        ax.set_ylim(0, max(max(vals) * 1.15, 1))
        ax.set_title(title, fontsize=11)
    fig.suptitle("寄せて直すと人に回る行は減るが、②より残る誤りは増えた（続き番号の一覧、100回の平均）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1466_methods.png", "出典：" + SRC + "。一覧5,000個、1けたの読み違え1%、新しい品番2%")

    # 図2：新しい品番の行の行き先
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    cats = []
    for lst in ["続き番号", "でたらめ"]:
        for m in METHODS[2:]:
            cats.append((lst, m, g(lst, m, "new_morphed_share")))
    labels = [f"{l}の一覧\n{m[:1]}" for l, m, _ in cats]
    vals = [v * 100 for _, _, v in cats]
    ax.bar(range(len(vals)), vals, 0.6, color=[ORANGE, ORANGE, BLUE, BLUE])
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("新しい品番の行のうち、別の品番に化けた割合（%）")
    ax.set_title("新しい品番が化ける割合は、一覧の作りで大きく違った（100回の平均）")
    save(fig, "a1466_new_morphed.png", "出典：" + SRC + "。③候補が1つなら直す、④2つ以上は番号の小さい方へ")

    # 図3：54通りでの③の化けの割合
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for kind, col in [("続き番号", ORANGE), ("でたらめ", BLUE)]:
        x = gd[gd["list"] == kind]
        for j, n_list in enumerate([2000, 5000, 20000]):
            y = x[x.list_size == n_list]["m3_new_morphed"].values * 100
            xs = np.full(len(y), j + (0.12 if kind == "でたらめ" else -0.12))
            ax.scatter(xs, y, color=col, s=22, alpha=0.8, label=f"{kind}の一覧" if j == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["2,000個", "5,000個", "20,000個"])
    ax.set_xlabel("一覧の品番の数")
    ax.set_ylabel("③で新しい品番が化けた割合（%）")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax.set_title("一覧の数と作りで、化ける割合はこれだけ動いた（54通り、各8回）")
    save(fig, "a1466_grid.png", "出典：" + SRC + "。点は読み違え（0.5・1・2%）×新しい品番の割合（1・2・5%）の9通り")

    res["run_sec"] = round(time.time() - t0, 1)
    (RES / "a1466_main.json").write_text(json.dumps({k: v for k, v in res.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
