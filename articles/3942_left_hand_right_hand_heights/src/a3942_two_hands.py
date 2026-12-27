"""3942 左手と右手で、投げる高さの平均はどれだけ違い、いちばん高い投げが片手だけに来る型は何%か（お手玉の投げ方）"""
import csv, json
from collections import Counter
from common import *
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3942）"
r4 = lambda v: round_half_up(v, 4)
name = lambda s: "".join(map(str, s))
pct = lambda k, n: r4(100 * k / n)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def hands(s):
    """拍に沿って60拍投げ、左右の手（始めの拍の手と、もう一方の手）が投げた高さを並べる"""
    out = [[], []]
    for i in range(60):
        out[i % 2].append(s[i % len(s)])
    return out


def look(s):
    """差の大きさ、いちばん高い投げが片手だけか、0の拍を除いた差、投げの回数の差（1回りあたり）"""
    a, b = hands(s); mean = lambda v: sum(v) / len(v) if v else 0.0
    na, nb = [h for h in a if h], [h for h in b if h]
    return (abs(sum(a) - sum(b)) / 30, max(a) != max(b), abs(mean(na) - mean(nb)), abs(len(na) - len(nb)) * len(s) / 60)


def summary(rows):
    v = [look(s) for s in rows]; n = len(v); d = np.array([x[0] for x in v]); one = np.array([x[1] for x in v]); t = np.array([x[3] for x in v])
    return {"types": n, "gap_mean": r4(d.mean()), "gap_median": r4(q_inv(d, .5)), "gap_min": r4(d.min()), "gap_max": r4(d.max()),
            "gap_zero": int((d == 0).sum()), "gap_zero_pct": pct(int((d == 0).sum()), n), "top_one_hand": int(one.sum()), "top_one_hand_pct": pct(int(one.sum()), n),
            "gap_zero_but_top_one_hand": int(((d == 0) & one).sum()), "gap_mean_without_zero": r4(np.mean([x[2] for x in v])),
            "same_throws": int((t < 1e-9).sum()), "same_throws_pct": pct(int((t < 1e-9).sum()), n), "throws_gap_mean_per_round": r4(t.mean()),
            "throws_gap_counts": {str(int(k)): c for k, c in sorted(Counter(np.round(t).astype(int).tolist()).items())},
            "gap_counts": {str(r4(k)): c for k, c in sorted(Counter(d.tolist()).items())}}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["by_top"] = {t: {n: summary(types(n, 3, t)) for n in (2, 4, 6)} for t in (5, 6, 7, 8)}
    out["balls4_top7"] = {n: summary(types(n, 4, 7)) for n in (4, 6)}
    out["no_zero_top5"] = {n: summary(types(n, low=1)) for n in (4, 6)}
    out["by_row_top5"] = {n: summary([tuple(r) for r in good_rows(n).tolist()]) for n in (4, 6)}
    out["odd_beats_top5"] = {n: summary(types(n)) for n in (3, 5)}
    # 別の数え方：型の数字の1つおきの和から直に出す
    direct = lambda s: (abs(sum(s[0::2]) - sum(s[1::2])) / (len(s) / 2), max(s[0::2]) != max(s[1::2]))
    bad = tot = 0
    for t in (5, 6, 7):
        for n in (4, 6):
            for s in types(n, 3, t):
                a, b = look(s), direct(s); tot += 1; bad += abs(a[0] - b[0]) > 1e-9 or a[1] != b[1]
    out["direct_check"] = {"types": tot, "mismatch": bad}
    out["gap_zero_but_top_one_hand_list"] = {n: [name(s) for s in types(n) if look(s)[0] == 0 and look(s)[1]] for n in (4, 6)}
    out["top_both_hands_but_gap"] = {n: [name(s) for s in types(n) if look(s)[0] > 0 and not look(s)[1]] for n in (4, 6)}
    out["list4"] = {name(s): [r4(look(s)[0]), bool(look(s)[1])] for s in types(4)}
    json.dump(out, open(RES / "a3942_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keys = ["types", "gap_mean", "gap_median", "gap_max", "gap_zero", "gap_zero_pct", "top_one_hand", "top_one_hand_pct", "gap_mean_without_zero", "same_throws", "same_throws_pct", "throws_gap_mean_per_round"]
    write(RES / "by_setting.csv", ["setting", "beats"] + keys, [(f"玉3個・上限{t}", n, *[v[k] for k in keys]) for t, d in out["by_top"].items() for n, v in d.items()]
          + [(l, n, *[v[k] for k in keys]) for l, d in (("玉4個・上限7", out["balls4_top7"]), ("高さ0を使わない", out["no_zero_top5"]), ("並びを1票", out["by_row_top5"])) for n, v in d.items()])
    write(DATA / "types_top5.csv", ["beats", "type", "hand_a_mean", "hand_b_mean", "gap", "highest_in_one_hand", "throws_gap_per_round"],
          [(n, name(s), r4(sum(s[0::2]) / (n / 2)), r4(sum(s[1::2]) / (n / 2)), r4(look(s)[0]), int(look(s)[1]), int(round(look(s)[3]))) for n in (4, 6) for s in types(n)])

    # 図1：4拍の型の左右
    T = types(4); fig, ax = plt.subplots(figsize=(9, 5.2)); T = sorted(T, key=lambda s: (-look(s)[0], -max(s)))
    for y, s in enumerate(T):
        a, b = sum(s[0::2]) / 2, sum(s[1::2]) / 2
        ax.plot([a, b], [y, y], color=LIGHT, lw=5, zorder=1); ax.plot(a, y, "o", ms=11 if a == b else 9, color=BLUE, zorder=2 if a == b else 3); ax.plot(b, y, "o", ms=6 if a == b else 9, mfc="white", mec=BLUE, mew=2, zorder=3)
        ax.text(5.25, y, "片手だけ" if look(s)[1] else "両手", va="center", fontsize=10, color=INK if look(s)[1] else GRAY)
    ax.text(5.25, -1, "いちばん高い投げ", va="center", fontsize=9.5)
    ax.set_yticks(range(len(T))); ax.set_yticklabels(["・".join(map(str, s)) for s in T]); ax.set_ylim(len(T) - .4, -1.5); ax.set_xlim(0, 6.3); ax.set_xticks(range(0, 6)); ax.set_xlabel("片方の手が投げる高さの平均（0の拍も入れる）")
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", ms=9, ls="", label="1・3番目の拍の手"), plt.Line2D([], [], mfc="white", mec=BLUE, mew=2, marker="o", ms=9, ls="", label="2・4番目の拍の手")], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0), fontsize=10)
    ax.set_title("4拍の11の型の、左右の手の高さの平均（玉3個・上限5）", pad=32)
    save(fig, "a3942_hands_4beats.png", SRC)

    # 図2：差の分布（4拍・6拍）
    fig, ax = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True); fig.subplots_adjust(hspace=.38)
    for x, n in zip(ax, (4, 6)):
        v = out["by_top"][5][n]; c = v["gap_counts"]; X = [float(k) for k in c]
        x.bar(X, list(c.values()), width=.2, color=LIGHT); x.axvline(v["gap_mean"], color=INK, ls="--", lw=1.4, label=f"平均 {round_half_up(v['gap_mean'], 2):.2f}")
        for a, k in zip(X, c.values()): x.text(a, k + max(c.values()) * .02, k, ha="center", fontsize=10)
        x.set_title(f"{n}拍（{v['types']}の型）", fontsize=12); x.set_ylabel("型の数"); x.legend(frameon=False, loc="upper right"); x.set_ylim(0, max(c.values()) * 1.18)
    ax[0].tick_params(labelbottom=True); ax[1].set_xlabel("左右の手の、高さの平均の差（玉3個・上限5）")
    save(fig, "a3942_gap_spread.png", SRC)

    # 図3：上限を上げたとき
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3)); fig.subplots_adjust(wspace=.28)
    for x, k, yl, top, f in ((ax[0], "gap_mean", "差の平均", 2.6, "{:.2f}"), (ax[1], "top_one_hand_pct", "片手だけの型の割合（%）", 110, "{:.1f}")):
        for i, n in enumerate((4, 6)):
            v = [out["by_top"][t][n][k] for t in (5, 6, 7)]
            b = x.bar(np.arange(3) + (i - .5) * .38, v, .36, color=[BLUE, GRAY, ORANGE], hatch="" if n == 4 else "//", edgecolor="white")
            for r, a in zip(b, v): x.text(r.get_x() + r.get_width() / 2, a + top * .012, f.format(round_half_up(a, 2 if top < 5 else 1)), ha="center", fontsize=9.5)
        x.set_xticks(range(3)); x.set_xticklabels([f"上限{t}" for t in (5, 6, 7)]); x.set_ylim(0, top); x.set_ylabel(yl)
    ax[0].set_title("左右の高さの平均の差"); ax[1].set_title("いちばん高い投げが片手だけ")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec="white", label="4拍"), plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec="white", hatch="//", label="6拍")], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.05))
    save(fig, "a3942_by_top.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
