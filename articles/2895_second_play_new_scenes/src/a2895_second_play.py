"""2895 2回目に違う道を選ぶ割合が5割なら、2回遊んだ人が読んだ場面の数は1回目の何倍になるのか？（分かれ道の物語）

2回目は、選ぶ所ごとに決まった割合で1回目と違うほうを選ぶ。読んだ場面は違う場面だけを数える。
乱数の種は2895（1回目の選び方）、[2895, 2]（2回目に変えるか）、[2895, 3]（10回まで遊ぶとき）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DATA, FIG, RES, save, make_story, scenes_read, choose, readers, scene_length

R = c.round_half_up
JP = {"tree": "分かれたまま", "merge": "2回ごとに合流", "key": "大事な所だけ分かれる"}


def B(v, nd=4):
    """回ごとの値の平均と幅［平均, 下, 上］"""
    return [R(z, nd) for z in c.mean_band(v)]


def RB(a, b, nd=4):
    """平均の比と、回を束にした引き直しの幅［比, 下, 上］"""
    return [R(z, nd) for z in c.ratio_band(a, b)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(z) for z in r) + "\n")


def check():
    got = c.rounded(c.field_check())
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def dump(name, o):
    (RES / name).write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


SRC = "出典：作成者が置いた架空のデータ（記事2895）"
SHARES = (.1, .3, .5, .7, 1.0)


def expect(st, d):
    """（式）2回で読む違う場面の数÷11の期待値"""
    return 1 + sum(1 - (1 - d) ** len(s) for s in st["mem"]) / 11


def seed_check(cases):
    """種だけを変えた流し直しのまとめ。cases＝{名前: (式の値, [［平均か比, 下, 上］, …])}。幅が式の値を外すか、外れる向きがそろうかを見る"""
    o = {}
    for k, (f, b) in cases.items():
        m, lo, hi = np.array(b).T
        o[k] = {"formula": R(f, 4), "seeds": len(b), "above_formula": int((m > f).sum()), "below_formula": int((m < f).sum()),
                "band_all_above": int((lo > f).sum()), "band_all_below": int((hi < f).sum()), "mean_of_seeds": B(m)}
    return o


def main():
    t0 = time.time(); fc = check()
    C = choose(c.make_u(2895))[..., :10]; w = np.random.default_rng([2895, 2]).random((c.RUNS, c.PEOPLE, c.MAX_CHOICE))[..., :10]
    two, half, rows = {}, {}, []
    for r in JP:
        st = make_story(r); S = scenes_read(st, C); two[r] = {}
        for d in SHARES:
            new = (scenes_read(st, np.where(w < d, 1 - C, C).astype(np.uint8)) != S).sum(2); v = 1 + new.mean(1) / 11
            two[r][d] = {"ratio": B(v), "scenes": B(11 + new.mean(1)), "formula": R(expect(st, d), 4)}; rows.append([JP[r], d, *B(v), R(expect(st, d), 4), B(11 + new.mean(1))[0]])
            if d == .5:
                half[r] = v; two[r][d]["person_scenes_share_pct"] = {int(a): R(100 * b / new.size, 4) for a, b in zip(*np.unique(11 + new, return_counts=True))}
    del w
    diff = {"tree_minus_merge": B(half["tree"] - half["merge"]), "tree_minus_key": B(half["tree"] - half["key"])}

    # 1か所だけ変える（作りどおり。50回×1,000人で全員が同じ値になることも見る）
    one, orow = {}, []
    for r in JP:
        st = make_story(r); S = scenes_read(st, C[:50]); one[r] = {}
        for j in range(1, 11):
            D = C[:50].copy(); D[..., j - 1] ^= 1; n = (scenes_read(st, D) != S).sum(2); f = sum(j in s for s in st["mem"]); assert (n == f).all()
            one[r][j] = R(1 + f / 11, 4); orow.append([JP[r], j, f, one[r][j]])
    # 別の読み方：5割の人だけが全部の所で違うほうを選び、残りは同じ道をたどる
    other = {"half_people_change_all": R(1 + .5 * 10 / 11, 4)}

    # 毎回半々で選び直して10回まで
    g = np.random.default_rng([2895, 3]); plays, prow, idx = {}, [], np.arange(c.RUNS)[:, None]
    for r in ("tree", "merge", "key"):
        st = make_story(r); seen = np.zeros((c.RUNS, st["total"]), bool); plays[r] = {"limit": R(st["total"] / 11, 4)}
        for m in range(1, 11):
            seen[idx, scenes_read(st, choose(g.random((c.RUNS, c.MAX_CHOICE))))] = True
            f = sum(z * (1 - (1 - 1 / z) ** m) for z in st["sizes"]) / 11
            plays[r][m] = {"ratio": B(seen.sum(1) / 11), "formula": R(f, 4)}; prow.append([JP[r], m, *plays[r][m]["ratio"], R(f, 4)])
    # 10回まで遊ぶ確かめを、種だけを変えて20通り（289501〜289520）
    pick = (("tree", 2), ("tree", 4), ("key", 8)); bands = {z: [] for z in pick}
    for s in range(289501, 289521):
        g = np.random.default_rng([s, 3])
        for r, last in (("tree", 4), ("key", 8)):
            st = make_story(r); seen = np.zeros((c.RUNS, st["total"]), bool)
            for m in range(1, last + 1):
                seen[idx, scenes_read(st, choose(g.random((c.RUNS, c.MAX_CHOICE))))] = True
                if (r, m) in bands:
                    bands[r, m].append(c.mean_band(seen.sum(1) / 11))
    seeds = seed_check({f"{r}_{m}": (sum(z * (1 - (1 - 1 / z) ** m) for z in make_story(r)["sizes"]) / 11, b) for (r, m), b in bands.items()})
    dump("a2895_main.json", {"field_check": fc, "two_plays": two, "diff_at_half": diff, "one_choice_changed_formula": one, "other_reading_formula": other, "many_plays": plays, "seed_check": seeds})
    wcsv(RES / "second_play_by_share.csv", ["story", "share_changed", "ratio", "lo", "hi", "formula", "scenes"], rows)
    wcsv(RES / "one_choice_changed.csv", ["story", "changed_at", "new_scenes", "ratio"], orow)
    wcsv(DATA / "many_plays.csv", ["story", "plays", "ratio", "lo", "hi", "formula"], prow)
    wcsv(DATA / "runs_half.csv", ["run", "tree", "merge", "key"], [[i + 1, *(R(half[r][i], 4) for r in JP)] for i in range(c.RUNS)])

    col = {"tree": ORANGE, "merge": BLUE, "key": GREEN}; mk = {"tree": "s", "merge": "o", "key": "^"}
    # 図1
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.linspace(0, 1, 101)
    for r in ("tree", "key", "merge"):
        st = make_story(r); ax.plot(x * 100, [expect(st, d) for d in x], color=col[r], lw=1.8, label=JP[r]); ax.plot([100 * d for d in SHARES], [two[r][d]["ratio"][0] for d in SHARES], mk[r], color=col[r], ms=6)
    for r, dy in (("tree", .045), ("key", 0), ("merge", -.085)):
        z = two[r][.5]["ratio"][0]; k = r == "key"; ax.text(49 if k else 51, z + (.02 if k else dy), f"{R(z, 2):.2f}倍", ha="right" if k else "left", fontsize=9.5, color=INK)
    ax.axhline(2, color=GRAY, lw=1, ls="--"); ax.text(1, 2.01, "2倍（全部違う場面のとき）", fontsize=9, va="bottom"); ax.set_ylim(1, 2.1); ax.set_xlim(0, 102); ax.set_xticks([0, 10, 30, 50, 70, 100])
    ax.set_xlabel("2回目に、選ぶ所ごとに違うほうを選ぶ割合（%）"); ax.set_ylabel("2回で読んだ違う場面÷1回目の場面（倍）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("分かれたままでは、5割でも全部変えたときに近い")
    save(fig, "a2895_ratio_by_share.png", SRC + "　線は式、点は数えた値。縦の目盛りは1倍から")
    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.2)); j = np.arange(1, 11)
    for i, r in enumerate(("tree", "key", "merge")):
        y = [R((one[r][q] - 1) * 11, 0) for q in j]; ax.bar(j + (i - 1) * .27, y, .25, color=col[r], label=JP[r])
        if r == "tree":
            for a, b in zip(j, y):
                ax.text(a - .27, b + .15, f"{int(b)}", ha="center", fontsize=9)
    ax.set_xticks(j); ax.set_ylim(0, 11.5); ax.set_xlabel("2回目に1か所だけ変える、選ぶ所の番号"); ax.set_ylabel("2回目に初めて読む場面の数"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("1か所だけ変えるなら、どこで変えるかで決まる"); save(fig, "a2895_one_choice_changed.png", SRC + "　（作りどおりの値）")
    # 図3
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.plot(j, j, color=GRAY, ls="--", lw=1.2); ax.text(8.3, 8.75, "毎回全部が新しいとき", ha="right", fontsize=9)
    for r in ("tree", "key", "merge"):
        y = [plays[r][m]["ratio"][0] for m in j]; ax.plot(j, y, mk[r] + "-", color=col[r], lw=1.8, label=JP[r]); ax.text(10.15, y[-1], f"{R(y[-1], 2):.2f}倍", va="center", fontsize=9.5)
    ax.set_xticks(j); ax.set_xlim(.8, 11); ax.set_ylim(0, 10.5); ax.set_xlabel("遊んだ回数（毎回、半々で選び直す）"); ax.set_ylabel("読んだ違う場面÷11（倍）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("くり返し遊ぶほど、分かれ方の違いが開く"); save(fig, "a2895_many_plays.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
