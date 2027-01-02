"""4146 8拍の型を8拍の型・7拍の型と重ねるとき、始めの16拍で同時が2回以下の組は何%で、次の16拍でも2回以下のままか"""
import csv, itertools, json
from common import *

NO = 4146
SRC = "出典：作成者が置いた架空の型（記事4146。全部の組の数え上げ）"
R4 = lambda x: round_half_up(x, 4)
pct = lambda a: R4(float(np.mean(a)) * 100)
ROUND = 56                     # 8拍と7拍が、もとの並びに戻るまでの拍


def table(beats, hits):
    """長さ beats 拍の型のうち hits 拍を打つものの全部（型×拍）"""
    g = grid(beats)
    return g[g.sum(1) == hits].astype(np.int32)


def meet(a, b, start, width=16):
    """start 拍あとからの width 拍で、2組が同時に打つ回数（1組目の型×2組目の型）"""
    i = np.arange(start, start + width)
    return a[:, i % a.shape[1]] @ b[:, i % b.shape[1]].T


def compare(p, kp, q, kq, line=2):
    a, b = table(p, kp), table(q, kq)
    w = [meet(a, b, 16 * i) for i in range(4)]; lo = w[0] <= line
    return {"first": f"{p}拍の型で{kp}拍", "second": f"{q}拍の型で{kq}拍", "line": line, "pairs": int(lo.size), "mean": R4(w[0].mean()), "sd": R4(w[0].std()),
            "few_pairs": int(lo.sum()), "few_pct": pct(lo), "still_few_pairs": int((lo & (w[1] <= line)).sum()), "still_few_pct": pct(w[1][lo] <= line),
            "third_few_pairs": int((lo & (w[1] <= line) & (w[2] <= line)).sum()), "six_or_more_pct": pct(w[0] >= 6), "none_pairs": int((w[0] == 0).sum()),
            "none_pct": pct(w[0] == 0), "change_mean": R4(np.abs(w[0] - w[1]).mean())}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def other_way():
    """別の作り：1拍ずつ、両方が打つかを見る"""
    c = n = m = 0
    for a in itertools.combinations(range(8), 4):
        for b in itertools.combinations(range(7), 3):
            f = lambda s: sum(i % 8 in a and i % 7 in b for i in range(s, s + 16))
            n += 1
            if f(0) <= 2:
                c += 1; m += f(16) <= 2
    return {"pairs": n, "few_pairs": c, "still_few_pairs": m}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    E, S = table(8, 4), table(7, 3)
    out["main"] = {"with_8": compare(8, 4, 8, 4), "with_7": compare(8, 4, 7, 3)}
    F8, F7 = meet(E, E, 0), meet(E, S, 0)
    out["formula"] = {"mean_8": 16 * .5 * .5, "mean_7": R4(16 * .5 * 3 / 7), "few_8_pct": R4((1 + 16) / 70 * 100),
                      "sd_8": R4(2 * math.sqrt(4 * .5 * .5 * 4 / 7))}
    wcsv(DATA / "by_count.csv", [{"together": k, "with_8_pairs": int((F8 == k).sum()), "with_8_pct": pct(F8 == k), "with_7_pairs": int((F7 == k).sum()), "with_7_pct": pct(F7 == k)} for k in range(9)])
    # 線の引き方
    N8, N7 = meet(E, E, 16), meet(E, S, 16)
    wcsv(RES / "by_line.csv", [{"line": k, "with_8_pct": pct(F8 <= k), "with_7_pct": pct(F7 <= k), "with_8_still_pct": pct(N8[F8 <= k] <= k), "with_7_still_pct": pct(N7[F7 <= k] <= k)} for k in range(7)])
    # 相手を変える
    wcsv(RES / "by_partner.csv", [compare(*c) for c in ((8, 4, 8, 4), (8, 4, 7, 3), (8, 4, 7, 4), (8, 4, 5, 2), (8, 4, 6, 3), (8, 4, 9, 4), (8, 3, 8, 3), (8, 3, 7, 3))])
    # 次の16拍で何回になるか
    few = F7 <= 2
    wcsv(DATA / "next_16.csv", [{"first_16": a, "next_16": b, "pairs": int(((F7 == a) & (N7 == b)).sum())} for a in range(3) for b in range(8)])
    out["next"] = {"few_pairs": int(few.sum()), "mean_first": R4(F7[few].mean()), "mean_next": R4(N7[few].mean()), "next_4_or_more_pct": pct(N7[few] >= 4),
                   "all_pairs_next_few_pct": pct(N7 <= 2)}
    # 56拍の1回りを、16拍ずつの窓で見る（窓の始まりは56か所）
    W = np.stack([meet(E, S, s) for s in range(ROUND)]); lo, hi = W.min(0), W.max(0)
    out["round"] = {"together_in_56": [int(meet(E, S, 0, ROUND).min()), int(meet(E, S, 0, ROUND).max())], "low_mean": R4(lo.mean()), "high_mean": R4(hi.mean()),
                    "low_few_pct": pct(lo <= 2), "low_few_pairs": int((lo <= 2).sum()), "always_few_pairs": int((hi <= 2).sum()), "gap_mean": R4((hi - lo).mean()),
                    "few_start_high_mean": R4(hi[few].mean()), "few_start_high_low": int(hi[few].min()), "few_start_high_high": int(hi[few].max()),
                    "few_windows_mean_pct": R4(float((W <= 2).mean()) * 100), "gap_low": int((hi - lo).min()), "gap_high": int((hi - lo).max())}
    wcsv(RES / "by_window.csv", [{"together": k, "fewest_pairs": int((lo == k).sum()), "fewest_pct": pct(lo == k), "most_pairs": int((hi == k).sum()), "most_pct": pct(hi == k)} for k in range(9)])
    out["other_way"] = other_way()
    # 図2の例：始めが2回の組のうち、次の16拍が、そういう組の平均に最も近いもの
    target = N7[F7 == 2].mean(); cand = np.argwhere((F7 == 2) & (N7 == int(round(target))))
    e, s = E[cand[0][0]], S[cand[0][1]]
    out["example"] = {"target_next_mean": R4(target), "eight": "".join("●" if v else "・" for v in e), "seven": "".join("●" if v else "・" for v in s),
                      "first_16": int(F7[tuple(cand[0])]), "next_16": int(N7[tuple(cand[0])])}
    with open(RES / "a4146_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1 回数の分布
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); K = np.arange(9)
    for d, F, c, n in ((-.2, F8, BLUE, "8拍と8拍"), (.2, F7, ORANGE, "8拍と7拍")):
        y = [float((F == k).mean()) * 100 for k in K]
        ax.bar(K + d, y, .38, color=c, label=n)
        for k, v in zip(K, y):
            if v > 0:
                ax.text(k + d, v + .8, f"{round_half_up(v, 1)}", ha="center", fontsize=9)
    ax.axvline(2.5, color=INK, ls=":", lw=1.2); ax.text(2.44, 51, "2回以下", ha="right", fontsize=10)
    ax.axvline(1.5, color=GRAY, ls=":", lw=1.2); ax.text(1.44, 45, "1回以下", ha="right", fontsize=10, color=INK)
    ax.set_xticks(K); ax.set_ylim(0, 58); ax.set_xlabel("始めの16拍で同時に打つ回数"); ax.set_ylabel("組の割合（%）")
    ax.set_title("少ない組は、線を2回に引くか1回に引くかで大小が入れかわる"); ax.legend(frameon=False)
    save(fig, "a4146_count.png", SRC)

    # 図2 例
    fig, axes = plt.subplots(2, 1, figsize=(9, 4))
    for r, ax in enumerate(axes):
        i = np.arange(16 * r, 16 * r + 16); u, v = e[i % 8], s[i % 7]
        for y, z, c in ((2, u, BLUE), (1, v, ORANGE)):
            ax.scatter(i[z == 1] + 1, np.full(int(z.sum()), y), s=150, color=c); ax.scatter(i[z == 0] + 1, np.full(int((z == 0).sum()), y), s=12, color=GRAY)
        m = (u + v) == 2
        ax.scatter(i[m] + 1, np.zeros(int(m.sum())), s=150, color=BROWN); ax.scatter(i[~m] + 1, np.zeros(int((~m).sum())), s=12, color=GRAY)
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["8拍の型", "7拍の型", "同時"], fontsize=10); ax.set_ylim(-.6, 2.6); ax.set_xticks(i + 1)
        ax.set_title(f"{'始めの16拍' if r == 0 else '次の16拍'}：同時は{int(m.sum())}回", loc="left", fontsize=11)
    axes[1].set_xlabel("何拍目か")
    fig.suptitle("始めが2回の組のうち、次の回数が平均に近い例", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a4146_example.png", SRC)

    # 図3 始めが2回以下だった組の、次の16拍
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); K = np.arange(8)
    y = [float((N7[few] == k).mean()) * 100 for k in K]
    ax.bar(K, y, .6, color=ORANGE)
    for k, v in zip(K, y):
        if v > 0:
            ax.text(k, v + .8, f"{round_half_up(v, 1)}%", ha="center", fontsize=10)
    ax.axvline(2.5, color=INK, ls=":", lw=1.2); ax.text(2.42, max(y) * .9, "2回以下のまま", ha="right", fontsize=10)
    ax.set_xticks(K); ax.set_ylim(0, max(y) * 1.15); ax.set_xlabel("次の16拍で同時に打つ回数"); ax.set_ylabel("組の割合（%）")
    ax.set_title(f"始めに2回以下だった8拍と7拍の{int(few.sum())}組は、次の16拍でほとんど増える")
    save(fig, "a4146_next.png", SRC)


if __name__ == "__main__":
    main()
