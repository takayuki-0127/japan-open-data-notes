"""3943 玉の色が全部違うとき、色までもとに戻るのは何拍目か。玉を5個に増やすとどこまで延びるか（お手玉の投げ方）"""
import csv, json
from collections import Counter
from common import *
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3943）"
r4 = lambda v: round_half_up(v, 4)
name = lambda s: "".join(map(str, s))
pct = lambda k, n: r4(100 * k / n)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def start(s):
    """型を始める直前に、これから落ちる拍。落ちる順"""
    n = len(s)
    return sorted(i + s[i % n] for i in range(-max(s) - n, 0) if i + s[i % n] >= 0)


def run_back(s, colour=None):
    """別の数え方：玉に色を付けて1拍ずつ投げ、型の始めの拍で、落ちる玉の色の並びが初めて始めと同じになる拍を探す"""
    n = len(s); at = {t: (k if colour is None else colour[k]) for k, t in enumerate(start(s))}; first = dict(at); i = 0
    while True:
        if s[i % n]:
            at[i + s[i % n]] = at.pop(i)
        i += 1
        if i % n == 0 and {t - i: c for t, c in at.items()} == first:
            return i


def order_after(s, rounds):
    """1回りごとの、これから落ちる玉の番号の並び"""
    n = len(s); at = {t: k for k, t in enumerate(start(s))}; out = [[at[t] for t in sorted(at)]]
    for i in range(n * rounds):
        if s[i % n]:
            at[i + s[i % n]] = at.pop(i)
        if (i + 1) % n == 0:
            out.append([at[t] for t in sorted(at)])
    return out


def summary(rows):
    n = len(rows[0]); x = np.array([colour_back(s) for s in rows]); y = np.array([v if v % 2 == 0 else 2 * v for v in x])
    return {"types": len(x), "mean": r4(x.mean()), "longest": int(x.max()), "longest_types": int((x == x.max()).sum()), "longest_pct": pct(int((x == x.max()).sum()), len(x)),
            "mean_rounds": r4((x / n).mean()), "rounds": {str(k): v for k, v in sorted(Counter((x // n).tolist()).items())}, "mean_with_hands": r4(y.mean()), "longest_with_hands": int(y.max())}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    T = {(b, t, n): types(n, b, t) for b, t in ((3, 5), (3, 6), (3, 7), (4, 7), (5, 6), (5, 7), (5, 8)) for n in (4, 5, 6)}
    key = lambda b, t, n: f"balls{b}_top{t}_beats{n}"
    out["by_setting"] = {key(b, t, n): summary(v) for (b, t, n), v in T.items()}
    out["by_row"] = {key(b, t, n): summary([tuple(r) for r in good_rows(n, b, t).tolist()]) for b, t in ((3, 5), (5, 7)) for n in (4, 5, 6)}
    # 道の分かれ方ごとの回り数と型の数
    out["by_paths"] = {}
    for b, t in ((3, 5), (5, 7)):
        for n in (4, 5, 6):
            c = Counter("+".join(map(str, paths(s))) for s in T[b, t, n]); rnd = {"+".join(map(str, paths(s))): colour_back(s) // n for s in T[b, t, n]}
            out["by_paths"][key(b, t, n)] = {k: {"types": c[k], "rounds": rnd[k]} for k in sorted(c, key=lambda k: (len(k), k))}
    # 玉3個は、道の分かれ方の型の数（3941 の答え）から式で出る：拍×（3×同じ道＋2×2個と1個＋1×全部別）÷型の数
    out["from_paths_3balls"] = {}
    for n in (4, 5, 6):
        k = Counter(len(paths(s)) for s in T[3, 5, n]); out["from_paths_3balls"][n] = r4(n * (3 * k[1] + 2 * k[2] + k[3]) / sum(k.values()))
    # 1拍ずつ投げて数え直す
    chk = [s for (b, t, n), v in T.items() if t <= 7 for s in v]
    out["ball_by_ball_check"] = {"types": len(chk), "mismatch": sum(run_back(s) != colour_back(s) for s in chk)}
    # 玉3個のうち2個が同じ色：違う色の1個をどれにするかの3通り
    out["two_same_colour"] = {}
    for n in (4, 5, 6):
        v = np.array([[run_back(s, [int(j == k) for j in range(3)]) for k in range(3)] for s in T[3, 5, n]]); full = np.array([colour_back(s) for s in T[3, 5, n]])
        out["two_same_colour"][n] = {"mean": r4(v.mean()), "longest": int(v.max()), "sooner_pairs": int((v < full[:, None]).sum()), "pairs": int(v.size), "sooner_pct": pct(int((v < full[:, None]).sum()), v.size)}
    out["longest_lists_5balls"] = {n: [name(s) for s in T[5, 7, n] if colour_back(s) == 6 * n] for n in (4, 5, 6)}
    json.dump(out, open(RES / "a3943_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["types", "mean", "longest", "longest_types", "longest_pct", "mean_rounds", "mean_with_hands", "longest_with_hands"]
    write(RES / "beats_to_return.csv", ["balls", "top_height", "beats"] + cols, [(b, t, n, *[out["by_setting"][key(b, t, n)][c] for c in cols]) for b, t, n in T])
    write(RES / "rounds_by_paths.csv", ["balls", "top_height", "beats", "balls_on_each_path", "types", "rounds"], [(b, t, n, p, v["types"], v["rounds"]) for b, t in ((3, 5), (5, 7)) for n in (4, 5, 6) for p, v in out["by_paths"][key(b, t, n)].items()])
    write(DATA / "types_and_return.csv", ["balls", "top_height", "beats", "type", "balls_on_each_path", "beats_to_return"], [(b, t, n, name(s), "+".join(map(str, paths(s))), colour_back(s)) for b, t in ((3, 5), (5, 7)) for n in (4, 5, 6) for s in T[b, t, n]])

    # 図1：平均といちばん長い型
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5)); fig.subplots_adjust(wspace=.22)
    S = [((3, 5), BLUE, "", "玉3個・上限5"), ((3, 7), GRAY, "", "玉3個・上限7（そろえた比べ）"), ((5, 7), ORANGE, "", "玉5個・上限7")]
    for x, k, tt in ((ax[0], "mean", "平均"), (ax[1], "longest", "いちばん長い型")):
        for j, (bt, c, _, l) in enumerate(S):
            v = [out["by_setting"][key(*bt, n)][k] for n in (4, 5, 6)]; X = np.arange(3) + (j - 1) * .27
            x.bar(X, v, .25, color=c, label=l)
            for a, h in zip(X, v): x.text(a, h + .4, f"{round_half_up(h, 1):.1f}" if k == "mean" else str(h), ha="center", fontsize=9)
        x.set_xticks(range(3)); x.set_xticklabels(["4拍", "5拍", "6拍"]); x.set_ylim(0, 40); x.set_title(tt); x.set_ylabel("色までもとに戻る拍")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.05), fontsize=10)
    save(fig, "a3943_mean_and_longest.png", SRC)

    # 図2：1回りごとの玉の順（4拍）
    pick = [next(s for s in T[3, 5, 4] if paths(s) == [3] and 0 not in s), next(s for s in T[5, 7, 4] if paths(s) == [5] and 0 not in s), next(s for s in T[5, 7, 4] if paths(s) == [3, 2])]
    fig, ax = plt.subplots(1, 3, figsize=(10.6, 5.4), gridspec_kw={"width_ratios": [3, 5, 5]}); fig.subplots_adjust(wspace=.25)
    for x, s in zip(ax, pick):
        b = sum(s) // 4; c = BLUE if b == 3 else ORANGE
        for r, o in enumerate(order_after(s, 6)):
            home = o == list(range(b))
            if home: x.axhspan(r - .42, r + .42, color=LIGHT, alpha=.45, lw=0)
            for k, q in enumerate(o):
                x.plot(k, r, "o", ms=17, mfc=c if q == k else "white", mec=c, mew=1.5); x.text(k, r, str(q + 1), ha="center", va="center", fontsize=9.5, color="white" if q == k else INK)
        p = "+".join(map(str, paths(s))); x.set_title(f"玉{b}個 {'・'.join(map(str, s))}\n" + ("全部同じ道" if len(paths(s)) == 1 else "3個と2個の道") + f"：{colour_back(s)}拍", fontsize=11)
        x.set_xlim(-.7, b - .3); x.set_ylim(6.6, -.6); x.set_xticks(range(b)); x.set_xticklabels([f"{k + 1}番目" for k in range(b)], fontsize=8.5); x.set_yticks(range(7)); x.set_yticklabels([f"{4 * r}拍" for r in range(7)]); x.tick_params(length=0)
        for q in ("left", "bottom"): x.spines[q].set_visible(False)
        x.set_xlabel("これから落ちる順")
    ax[0].set_ylabel("投げた拍の数")
    fig.text(.5, 1.0, "丸の数字は玉の番号。塗った丸は始めと同じ所にいる玉、青い帯は全部がもとに戻った所", ha="center", fontsize=10)
    save(fig, "a3943_order_each_round.png", SRC, -.03)

    # 図3：回り数の内わけ
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); fig.subplots_adjust(wspace=.08); hs = ["", "//", ".."]
    for x, (b, t), c in zip(ax, ((3, 5), (5, 7)), (BLUE, ORANGE)):
        for j, n in enumerate((4, 5, 6)):
            v = out["by_setting"][key(b, t, n)]; y = [100 * v["rounds"].get(str(k), 0) / v["types"] for k in range(1, 7)]; X = np.arange(1, 7) + (j - 1) * .27
            x.bar(X, y, .25, color=c, hatch=hs[j], edgecolor="white", label=f"{n}拍（{v['types']}の型）")
            for a, h in zip(X, y): x.text(a, h + .8, f"{round_half_up(h, 0):.0f}" if h else "0", ha="center", fontsize=8)
        x.set_xticks(range(1, 7)); x.set_xticklabels([f"{k}回り" for k in range(1, 7)]); x.set_title(f"玉{b}個・上限{t}"); x.legend(frameon=False, fontsize=9.5)
    ax[0].set_ylim(0, 62); ax[0].set_ylabel("型の割合（%）"); fig.text(.5, -.02, "色までもとに戻るまでの回り数（型を何回くり返すか）", ha="center")
    save(fig, "a3943_rounds.png", SRC, -.08)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
