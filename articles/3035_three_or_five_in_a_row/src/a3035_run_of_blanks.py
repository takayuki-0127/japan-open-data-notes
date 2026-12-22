"""3035 続けて3字・5字欠けると、1字あたりの当たる割合は1字だけの欠けの何割になり、3字とも正しい所は何%か（欠け文字の補い）

同じ位置から1〜5字を欠けさせ、1字ずついちばん見込みの高い字を選ぶ。確かめに、並び全体でいちばん見込みの高い字の並びも選ぶ。
この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, book_table, blank_runs, find_blanks, chances, hit, per_set, rate_band, diff_band, times_band, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, SPACING, DOC_LEN, DATA, RES, BLUE, INK)

NO = 3035
SRC = "出典：作成者が置いた架空のデータ（記事3035）。"
REMAKE = (303301, 303302, 303303, 303304, 303305)      # 場を作り直すときの、続き方の種


def pct(b):
    """割合か差の［値, 幅の下, 幅の上］を100倍する（%・ポイント）"""
    return [100 * float(x) for x in b]


def share(a, b):
    return pct(rate_band(a, b))


def gap(x, y):
    """（当たり, 欠けの数）2つの差。同じ組どうしを対にする（ポイント）"""
    return pct(diff_band(*x, *y))


def times(x, y):
    """（当たり, 欠けの数）2つの割合の比。同じ組どうしを対にする"""
    return [float(v) for v in times_band(*x, *y)]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3033）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def other_fields():
    """確かめの場：つながりの強さ1.5・3.5と、場の作り直し。どれも100組"""
    for sd in (1.5, 3.5):
        yield "sd", sd, NO, make_field(seed=NO, sets=100, sd=sd)
    for j in REMAKE:
        s = j * 10 + NO - 3032
        yield "remake", j, s, make_field(seed=s, sets=100, link_seed=j)


def spread(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key] for r in rows if r["kind"] == "remake"]
    return [min(v), max(v)]


def whole_row(B, T, sets, run):
    """並び全体でいちばん見込みの高い字の並び［所×run］。左から順に、そこまででいちばん高い並びを残していく"""
    j = B["i"] == 1; s, a, b = B["s"][j], B["a"][j], B["b"][j]; got = np.empty((len(s), run), np.int64)
    for k in range(sets):
        q = np.nonzero(s == k)[0]; d = T[k][a[q]]; back = []
        for _ in range(run - 1):
            e = d[:, :, None] * T[k][None]; back.append(e.argmax(1)); d = e.max(1)
        x = (d * T[k][:, b[q]].T).argmax(1); got[q, -1] = x
        for r in range(run - 2, -1, -1):
            x = back[r][np.arange(len(q)), x]; got[q, r] = x
    return got


def measure(X, t, run, whole):
    """run 字の欠けを補う。1字ずつ選んだ当たり［所×run］と、並び全体で選んだ当たり"""
    n = len(X); B = find_blanks(X, blank_runs(n, run)); st = np.arange(SPACING // 2, DOC_LEN - run, SPACING)
    o = np.zeros(X.shape, bool); o[B["s"], B["t"]] = chances(B, *t).argmax(1) == B["true"]
    one = np.stack([o[:, st + j] for j in range(run)], 2)                         # ［組×所×何字目］
    if not whole:
        return one, None
    tr = np.stack([X[:, st + j] for j in range(run)], 2)
    return one, whole_row(B, t[1], n, run).reshape(tr.shape) == tr


def tally(ok):
    """組ごとの（1字あたりの当たり, 字の数）・（全部正しい所, 所の数）・（全部外れた所, 所の数）"""
    n, p, r = ok.shape; c = np.full(n, p)
    return (ok.sum((1, 2)), c * r), (ok.all(2).sum(1), c), ((~ok.any(2)).sum(1), c)


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); X = f["doc"]; n = len(X); t = book_table(f["book"])
    out["by_run"], place, per = [], [], {}
    for r in (1, 2, 3, 4, 5):
        ok, wh = measure(X, t, r, r in (3, 5)); one, full, none = tally(ok); per[r] = one, full
        g = {"run": r, "places": int(full[1].sum()), "per_letter": share(*one), "times_of_one": times(one, per[1][0]), "all_right": share(*full), "all_wrong": share(*none),
             "power_of_per_letter": 100 * float(one[0].sum() / one[1].sum()) ** r, "by_place": [share(ok[:, :, j].sum(1), full[1]) for j in range(r)],
             "right_count_pct": [float(100 * (ok.sum(2) == k).mean()) for k in range(r + 1)]}
        if wh is not None:
            w1, wf, wn = tally(wh)
            g["whole"] = {"per_letter": share(*w1), "all_right": share(*wf), "all_wrong": share(*wn), "diff_all_right": gap(wf, full), "diff_per_letter": gap(w1, one),
                          "right_count_pct": [float(100 * (wh.sum(2) == k).mean()) for k in range(r + 1)]}
        out["by_run"].append(g)
        place += [{"run": r, "letter": j + 1, **flat("hit", v)} for j, v in enumerate(g["by_place"])]
        if r == 3:
            mid = gap((ok[:, :, 1].sum(1), full[1]), (ok[:, :, 2].sum(1), full[1])); out["middle_minus_right_end"] = mid
    # 1字ずつ選んだ並びと、並び全体で選んだ並びが、素朴に全部の並びを試した答えと合うか（3字の欠け、はじめの40か所）
    B = find_blanks(X[:1], blank_runs(1, 3)); T = t[1][0]; p1 = (t[0][:1], t[1][:1]); sel = chances(B, *p1).argmax(1).reshape(-1, 3); wr = whole_row(B, t[1][:1], 1, 3); a = B["a"][::3]; b = B["b"][::3]; bad = 0
    for q in range(40):
        w = T[a[q]][:, None, None] * T[:, :, None] * T[None] * T[:, b[q]][None, None]
        bad += (wr[q].tolist() != [int(v) for v in np.unravel_index(w.argmax(), w.shape)]) + (sel[q].tolist() != [int(w.sum((1, 2)).argmax()), int(w.sum((0, 2)).argmax()), int(w.sum((0, 1)).argmax())])
    out["naive_mismatch_of_40"] = int(bad)
    ts = book_table(f["book"], 1000); m1 = tally(measure(X, ts, 1, False)[0]); out["book_1000"] = {"run1": share(*m1[0])}
    for r in (3, 5):
        q = tally(measure(X, ts, r, False)[0]); out["book_1000"][f"run{r}"] = {"per_letter": share(*q[0]), "times_of_one": times(q[0], m1[0]), "all_right": share(*q[1])}
    write_csv(DATA / "by_set.csv", [{"set": i + 1, **{f"run{r}_letters_right": int(per[r][0][0][i]) for r in per}, **{f"run{r}_all_right": int(per[r][1][0][i]) for r in per}} for i in range(n)])
    del f, X
    out["other_fields"] = []
    for kind, v, seed, y in other_fields():
        tb = book_table(y["book"]); q = {}
        for r in (1, 3, 5):
            ok, wh = measure(y["doc"], tb, r, r == 3); q[r] = tally(ok)
            if r == 3:
                w = tally(wh)
        out["other_fields"].append({"kind": kind, "value": v, "seed": seed, **{f"per_letter_{r}": share(*q[r][0])[0] for r in q}, "times_3": times(q[3][0], q[1][0])[0], "times_5": times(q[5][0], q[1][0])[0],
                                    "all_right_3": share(*q[3][1])[0], "all_right_5": share(*q[5][1])[0], "whole_all_right_3": share(*w[1])[0], "whole_per_letter_3": share(*w[0])[0]})
        del y
    out["remake_range"] = {k: spread(out["other_fields"], k) for k in list(out["other_fields"][0])[3:]}
    (RES / "a3035_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_run.csv", [{"run": g["run"], "places": g["places"], **flat("per_letter", g["per_letter"]), **flat("times_of_one", g["times_of_one"]), **flat("all_right", g["all_right"]), **flat("all_wrong", g["all_wrong"])} for g in out["by_run"]])
    write_csv(RES / "by_place.csv", place); write_csv(RES / "other_fields.csv", out["other_fields"])

    G = out["by_run"]
    # ---- 図1：続く字数と当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); w = .38
    for d, k, ha, nm in ((-w / 2, "per_letter", None, "1字あたりの当たる割合"), (w / 2, "all_right", "//", "欠けた字が全部正しい所の割合")):
        for i, g in enumerate(G):
            v = g[k]; ax.bar(i + d, v[0], width=w, color="white" if ha else BLUE, hatch=ha, edgecolor=BLUE, label=nm if i == 0 else None); ax.plot([i + d] * 2, v[1:], color=INK, lw=1.2)
            ax.text(i + d, v[2] + 1.2, num(v[0], 1), ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{g['run']}字" for g in G]); ax.set_ylim(0, 80); ax.set_xlabel("続けて欠けた字数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("続けて欠けるほど、1字あたりの当たりも、全部正しい所も減る")
    save(fig, "a3035_by_run.png", SRC + "両隣から1字ずつ選ぶ。細い縦線は、200組から出した95%の幅")

    # ---- 図2：欠けの中の位置 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot([0], [G[0]["per_letter"][0]], color=BLUE, marker="D", ls="none", label="1字だけの欠け")
    ax.text(.12, G[0]["per_letter"][0], num(G[0]["per_letter"][0], 1), va="center", fontsize=9.5)
    for r, ls, mk, mf in ((3, "-", "o", BLUE), (5, "--", "s", "white")):
        x = np.arange(r) - (r - 1) / 2; v = [q[0] for q in G[r - 1]["by_place"]]
        ax.plot(x, v, color=BLUE, ls=ls, marker=mk, mfc=mf, label=f"{r}字続けて欠けた所")
        for i, u in zip(x, v):
            ax.text(i, u + (-5 if r == 5 and abs(i) < 2 else 2.2), num(u, 1), ha="center", fontsize=9.5)
    ax.set_xticks(range(-2, 3)); ax.set_xticklabels(["2つ左", "1つ左", "真ん中", "1つ右", "2つ右"]); ax.set_xlim(-2.4, 2.4); ax.set_ylim(0, 80); ax.set_xlabel("欠けの真ん中から見た位置"); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("残った字から遠い、真ん中の字ほど当たりにくい")
    save(fig, "a3035_by_place.png", SRC + "両隣から1字ずつ選ぶ")

    # ---- 図3：3字のうち何字が正しいか ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); g = G[2]
    for d, v, ha, nm in ((-w / 2, g["right_count_pct"], None, "1字ずつ選ぶ"), (w / 2, g["whole"]["right_count_pct"], "//", "3字の並び全体で選ぶ")):
        ax.bar(np.arange(4) + d, v, width=w, color="white" if ha else BLUE, hatch=ha, edgecolor=BLUE, label=nm)
        for i, u in enumerate(v):
            ax.text(i + d, u + .8, num(u, 1), ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["0字", "1字", "2字", "3字とも"]); ax.set_ylim(0, 60); ax.set_xlabel("3字のうち正しく補えた字数"); ax.set_ylabel("3字続けて欠けた所のうち（%）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("並び全体で選ぶと、3字とも正しい所も、3字とも外れる所も増える")
    save(fig, "a3035_right_count.png", SRC + "両隣から補う、10万か所")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
