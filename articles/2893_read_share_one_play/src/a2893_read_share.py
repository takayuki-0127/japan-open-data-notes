"""2893 1回遊んで読まれる量は書いた量の何%で、分かれたままと2回ごとに合流とでどれだけ違うのか？（分かれ道の物語）

1回に1人が1回遊ぶのを1,000回。量は字で数え、場面の数の式と並べる。
1,000人のだれかが読んだ場面を合わせた割合も数える。乱数の種は2893。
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


SRC = "出典：作成者が置いた架空のデータ（記事2893）"
CROWD = (1, 10, 100, 300, 1000)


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
    U = c.make_u(2893); one = U[:, :1]
    formula, chars, pct = {}, {}, {}
    for r in JP:
        st = make_story(r); W = scene_length(st, seed=2893); S = scenes_read(st, choose(one))[:, 0]
        read, wr = np.take_along_axis(W, S, 1).sum(1), W.sum(1); pct[r] = 100 * read / wr
        formula[r] = {"scenes": st["total"], "read_scenes": 11, "read_pct": R(1100 / st["total"], 4)}
        chars[r] = {"read_pct": B(pct[r]), "q10": R(c.q_inv(pct[r], .1), 4), "q90": R(c.q_inv(pct[r], .9), 4),
                    "read_chars": B(read, 1), "written_chars": B(wr, 1)}
    main_ = {"diff_points": B(pct["merge"] - pct["tree"]), "ratio": RB(pct["merge"], pct["tree"]),
             "ratio_key_over_tree": RB(pct["key"], pct["tree"]),
             "formula_ratio": R(2047 / 31, 4), "formula_diff_points": R(1100 / 31 - 1100 / 2047, 4)}
    every = {g: [make_story("merge", every=g)["total"], R(1100 / make_story("merge", every=g)["total"], 4)] for g in range(1, 11)}

    # だれかが読んだ場面を合わせた割合（場面の数で）。人数は前から何人までで数えるか
    crowd, rows = {}, []
    for q in (.5, .6, .8):
        C = choose(U, q)
        for r in JP:
            st = make_story(r); S = scenes_read(st, C); crowd[f"{r}_{q}"] = {}
            for p in CROWD:
                v = 100 * (readers(st, S[:, :p]) > 0).mean(1); f = 100 * (1 - c.unread_formula(st, p, q, last=False))
                crowd[f"{r}_{q}"][p] = {"read_pct": B(v), "min": R(v.min(), 4), "formula": R(f, 4)}
                rows.append([JP[r], q, p, *B(v), R(v.min(), 4), R(f, 4)])
    # 種だけを変えた20通り（289301〜289320）
    t_, m_ = make_story(), make_story("merge"); f6 = 100 * (1 - c.unread_formula(t_, 1000, .6, last=False)); bands = {"tree": [], "merge": [], "ratio": [], "anyone_tree_0.6_1000": []}
    for s in range(289301, 289321):
        u = c.make_u(s); q = {}
        for r, st in (("tree", t_), ("merge", m_)):
            W = scene_length(st, seed=s); q[r] = 100 * np.take_along_axis(W, scenes_read(st, choose(u[:, :1]))[:, 0], 1).sum(1) / W.sum(1); bands[r].append(c.mean_band(q[r]))
        bands["ratio"].append(c.ratio_band(q["merge"], q["tree"])); bands["anyone_tree_0.6_1000"].append(c.mean_band(100 * (readers(t_, scenes_read(t_, choose(u, .6))) > 0).mean(1)))
    seeds = seed_check({k: (f, bands[k]) for k, f in (("tree", 1100 / 2047), ("merge", 1100 / 31), ("ratio", 2047 / 31), ("anyone_tree_0.6_1000", f6))})
    dump("a2893_main.json", {"field_check": fc, "formula": formula, "formula_by_merge_every": every, "one_play_chars": chars, "main": main_, "anyone_read": crowd, "seed_check": seeds})
    wcsv(RES / "anyone_read.csv", ["story", "share_of_option0", "people", "read_pct", "lo", "hi", "min_run", "formula"], rows)
    wcsv(DATA / "runs_one_play.csv", ["run", "tree_pct", "merge_pct", "key_pct"], [[i + 1, *(R(pct[r][i], 4) for r in JP)] for i in range(c.RUNS)])

    # 図1：1人が1回で読む割合（字）
    fig, ax = plt.subplots(figsize=(8, 4.2)); ks = ("tree", "key", "merge"); y = [chars[r]["read_pct"][0] for r in ks]
    ax.bar(range(3), y, .55, color=[ORANGE, GRAY, BLUE])
    for i, r in enumerate(ks):
        a, b = chars[r]["q10"], chars[r]["q90"]; ax.plot([i, i], [a, b], color=INK, lw=1.5)
        ax.text(i, b + 1, f"{R(y[i], 2):.2f}%\n（書く場面 {formula[r]['scenes']:,}）", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([JP[r] for r in ks]); ax.set_ylim(0, 50); ax.set_ylabel("1回で読む量÷書いた量（%、字）")
    ax.set_title("1人が1回で読む割合は、書いた量の違いの分だけ離れる")
    save(fig, "a2893_one_play_share.png", SRC + "　縦の線は1,000回の10%点〜90%点")

    # 図2：人数を増やしたとき
    fig, ax = plt.subplots(figsize=(8, 4.6)); xs = np.unique(np.round(np.logspace(0, 4, 60)).astype(int))
    for r, q, col, ls, lab in (("merge", .5, BLUE, "-", "2回ごとに合流・半々"), ("merge", .8, BLUE, "--", "2回ごとに合流・8:2"), ("tree", .5, ORANGE, "-", "分かれたまま・半々"), ("tree", .8, ORANGE, "--", "分かれたまま・8:2")):
        ax.plot(xs, [100 * (1 - c.unread_formula(make_story(r), int(p), q, last=False)) for p in xs], color=col, ls=ls, lw=1.8, label=lab)
        ax.plot(CROWD, [crowd[f"{r}_{q}"][p]["read_pct"][0] for p in CROWD], "o", color=col, ms=5)
    for q, dy in ((.5, 4), (.8, -7)):
        v = crowd[f"tree_{q}"][1000]["read_pct"][0]; ax.text(1130, v + (dy if q == .8 else -8), f"{R(v, 1):.1f}%", color=INK, fontsize=10)
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(["1人", "10人", "100人", "1,000人", "10,000人"]); ax.set_ylim(0, 105); ax.set_xlim(.9, 11000)
    ax.set_xlabel("1回ずつ遊んだ人の数"); ax.set_ylabel("だれかが読んだ場面の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(.03, .1))
    ax.set_title("合わせて読まれる割合は、人数と選び方の偏りで変わる"); save(fig, "a2893_anyone_by_people.png", SRC + "　線は式、点は数えた値（1,000人まで）")

    # 図3：1回ごとの割合の散らばり（自分の平均を1とする）
    fig, ax = plt.subplots(figsize=(8, 4.2)); bins = np.linspace(.65, 1.4, 31)
    for r, col in (("merge", BLUE), ("tree", ORANGE)):
        ax.hist(pct[r] / pct[r].mean(), bins, histtype="step", lw=2, color=col, label=f"{JP[r]}（平均 {R(pct[r].mean(), 2):.2f}%）")
    ax.set_xlabel("その回の割合÷1,000回の平均"); ax.set_ylabel("回の数"); ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=9)
    ax.set_title("1回ごとの振れは、読んだ11場面の長さから出る"); save(fig, "a2893_run_spread.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
