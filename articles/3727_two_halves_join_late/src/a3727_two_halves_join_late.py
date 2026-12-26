"""3727 左右で色の量が7対3と違う粘土を別々に折り、5回ずつ・3回ずつで合わせて計8回折ったときのむら（粘土のこね混ぜ）

共通の場（場の種3717）の粘土200個。右の粘土の折る場所は種3727で引く。"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の粘土の断面（乱数の種 3717）"
BASE = dict(seed=FIELD_SEED, runs=RUNS, grains=GRAINS, low=LOW, high=HIGH, style="fold", side=SIDE, sides=False)
SETTINGS = {"切って重ねる": dict(style="cut"), "折る場所3〜7割": dict(low=.3, high=.7), "折る場所4.5〜5.5割": dict(low=.45, high=.55),
            "折る側でたらめ": dict(sides=True), "64区画": dict(side=8), "144区画": dict(side=12)}
REMAKE = [371701, 371702, 371703, 371704, 371705]
OTHER, MANY = 371706, 2000      # 別の種で、くり返しを10倍にした確かめ


class Clay:
    """決まりを1つ変えた場。C は折る場所［粘土×回目］、S は左右逆に置くか"""
    def __init__(self, **change):
        self.o = o = dict(BASE, **change)
        self.C = draw_places(o["seed"], o["runs"], o["low"], o["high"])
        self.S = draw_sides(o["seed"], o["runs"]) if o["sides"] else None
        self.R = range(o["runs"])

    def grains(self, r):
        return draw_grains(r, self.o["seed"], self.o["grains"])

    def raw(self, r):
        return np.random.default_rng([self.o["seed"], 1, r]).random((self.o["grains"], 2))

    def fold(self, x, y, r, k, c=None):
        """r 番目の粘土の k+1 回目"""
        if self.S is not None and self.S[r, k]:
            x = 1 - x
        return fold(x, y, self.C[r, k] if c is None else c, self.o["style"])

    def mura(self, x, y):
        return unevenness(counts(x, y, self.o["side"]))

    def scene_seed(self, n):
        return n if self.o["seed"] == FIELD_SEED else n * 100 + self.o["seed"] % 100


# ---- 粒を使わない数え方：色の付いた長方形（左・右・下・上）を、折る所で切り分けて動かす ----
def box_fold(b, c):
    d = 1 - c
    p, q = b[b[:, 0] < c], b[b[:, 1] > c]
    lo = np.maximum(q[:, 0], c)
    return np.concatenate([np.column_stack([p[:, 0] / c, np.minimum(p[:, 1], c) / c, c * p[:, 2], c * p[:, 3]]),
                           np.column_stack([(1 - q[:, 1]) / d, (1 - lo) / d, c + d * (1 - q[:, 3]), c + d * (1 - q[:, 2])])])


def overlap(lo, hi, cuts):
    return np.clip(np.minimum(hi[:, None], cuts[1:]) - np.maximum(lo[:, None], cuts[:-1]), 0, None)


def box_shares(b, side=SIDE):
    """区画ごとの色の割合［縦×横］"""
    e = np.arange(side + 1) / side
    return np.einsum("ni,nj->ij", overlap(b[:, 2], b[:, 3], e), overlap(b[:, 0], b[:, 1], e)) * side * side


def box_mura(b, side=SIDE):
    p = box_shares(b, side)
    return float(p.std() / p.mean())


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r.values()])


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def span(v):
    return [float(min(v)), float(max(v))]


def say(*a):
    print(*a, f"({time.process_time():.0f}秒)", flush=True)


def right_places(w):
    """右の粘土の折る場所"""
    o = w.o
    return o["low"] + (o["high"] - o["low"]) * np.random.default_rng([w.scene_seed(3727), 0]).random((o["runs"], MAX_FOLDS))


def one_clay(w, C2, r, m, total, heavy=.7):
    """左右を m 回ずつ別々に折り、横に並べて1つにし、合計 total 回まで折ったあとの粒の位置"""
    g = w.raw(r); n = int(round(len(g) * heavy))
    x1, y1, x2, y2 = g[:n, 0] * heavy, g[:n, 1], g[n:, 0] * (1 - heavy), g[n:, 1]
    for k in range(m):
        x1, y1 = w.fold(x1, y1, r, k); x2, y2 = w.fold(x2, y2, r, k, C2[r, k])
    x, y = np.concatenate([x1 / 2, .5 + x2 / 2]), np.concatenate([y1, y2])
    for k in range(m, total):
        x, y = w.fold(x, y, r, k)
    return x, y


def late(w, ms=(3, 5), total=8, heavy=.7):
    C2 = right_places(w)
    return {m: np.array([w.mura(*one_clay(w, C2, r, m, total, heavy)) for r in w.R]) for m in ms}


def late_boxes(seed, runs, scene, ms=(3, 5), total=8, heavy=.7):
    C = draw_places(seed, runs); C2 = LOW + (HIGH - LOW) * np.random.default_rng([scene, 0]).random((runs, MAX_FOLDS)); A = {m: np.zeros(runs) for m in ms}
    for r in range(runs):
        for m in ms:
            a, b = np.array([[0, heavy, 0, 1.]]), np.array([[0, 1 - heavy, 0, 1.]])
            for k in range(m):
                a, b = box_fold(a, C[r, k]), box_fold(b, C2[r, k])
            t = np.concatenate([a * [.5, .5, 1, 1], b * [.5, .5, 1, 1] + [.5, .5, 0, 0]])
            for k in range(m, total):
                t = box_fold(t, C[r, k])
            A[m][r] = box_mura(t)
    return A


def compare(A):
    return {"five": mean_band(A[5]), "three": mean_band(A[3]), "ratio": ratio_band(A[5], A[3]), "diff": mean_band(A[5] - A[3]), "five_larger": int((A[5] > A[3]).sum()), "runs": len(A[5])}


def main():
    out = start(); say("場の確かめ", out["field_check"]["all_equal"])
    w = Clay(); A = late(w, range(9))
    out["main"] = compare(A); out["by_join"] = {str(m): mean_band(v) for m, v in A.items()}
    out["join0_vs_1"] = mean_band(A[1] - A[0]); out["join0_vs_2"] = mean_band(A[2] - A[0])
    out["unjoined_formula"] = .2 / .5; say("合わせる時")
    rows = []
    def add(name, kind, A):
        c = compare(A); rows.append({"case": name, "kind": kind, "five": c["five"][0], "three": c["three"][0], "ratio": c["ratio"][0], "ratio_low": c["ratio"][1], "ratio_high": c["ratio"][2], "five_larger": c["five_larger"], "runs": c["runs"]}); return c
    add("主な置き方（7対3・計8回）", "主", A)
    for h in (.5, .6, .8, .9):
        add(f"左右の色{int(h * 10)}対{10 - int(h * 10)}", "左右の色", late(w, heavy=h)); say(h)
    for t in (7, 9, 10):
        add(f"計{t}回", "合計の回数", late(w, total=t)); say(t)
    for name, ch in SETTINGS.items():
        add(name, "場の決まり", late(Clay(**ch))); say(name)
    R = []
    for s in REMAKE:
        R.append(add(f"作り直し（種 {s}）", "作り直し", late(Clay(seed=s)))); say(s)
    out["remake_range"] = {k: span([c[k][0] for c in R]) for k in ("five", "three", "ratio")} | {"five_larger_of_1000": sum(c["five_larger"] for c in R)}
    for g in (50_000, 200_000):
        add(f"粒{g // 10_000}万個", "粒の数", late(Clay(grains=g))); say(g)
    N = late_boxes(FIELD_SEED, RUNS, 3727); add("粒なし・同じ200個", "粒なし7対3", N)
    out["grains_vs_none_max_gap"] = float(max(abs(N[m] - A[m]).max() for m in (3, 5)))
    L = late_boxes(OTHER, MANY, 372706, (0, 1, 2, 3, 5)); out["no_grains_2000"] = add("粒なし・別の種の2,000個", "粒なし7対3", L)
    out["no_grains_2000_by_join"] = {str(m): mean_band(v) for m, v in L.items()} | {f"{m}_minus_0": mean_band(L[m] - L[0]) for m in (1, 2, 3)}
    E = [add(f"粒なし・5対5・{n}", "粒なし5対5", late_boxes(s, k, z, heavy=.5)) for n, s, k, z in [("同じ200個", FIELD_SEED, RUNS, 3727)] + [(f"作り直し（種 {s}）", s, RUNS, 372700 + s % 100) for s in REMAKE] + [("別の種の2,000個", OTHER, MANY, 372706)]]
    out["even_no_grains"] = {"same_200": E[0], "remake_ratio_range": span([c["ratio"][0] for c in E[1:6]]), "other_seed_2000": E[6]}; say("粒なし")
    out["cases"] = rows
    write_csv(RES / "cases.csv", rows)
    write_csv(RES / "by_join.csv", [{"folds_apart": m, "folds_together": 8 - m, "mean": mean_band(v)[0], "low": mean_band(v)[1], "high": mean_band(v)[2]} for m, v in A.items()])
    write_csv(DATA / "clays.csv", [{"clay": r + 1} | {f"apart_{m}": A[m][r] for m in A} for r in w.R])

    # 図1
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); v = [[100 * t for t in mean_band(A[m])] for m in range(9)]
    col = {0: BLUE, 3: GREEN, 5: ORANGE}; lab = {0: "始めから合わせる", 3: "3回ずつで合わせる", 5: "5回ずつで合わせる"}
    for m in range(9):
        ax.bar(m, v[m][0], .62, color=col.get(m, GRAY), label=lab.get(m)); ax.text(m, 35.5 if m in (6, 7) else v[m][2] + .8, f"{round_half_up(v[m][0], 1)}%", ha="center", fontsize=9.5, color="white" if m in (6, 7) else INK)
    ax.errorbar(range(9), [t[0] for t in v], [[t[0] - t[1] for t in v], [t[2] - t[0] for t in v]], fmt="none", ecolor=INK, lw=1.1, capsize=3)
    ax.axhline(40, color=INK, ls=":", lw=1.2, label="合わせないままの式の値 40%")
    ax.set_xticks(range(9), [f"{m}回\n（あと{8 - m}回）" if m < 8 else "8回\n（合わせない）" for m in range(9)], fontsize=9); ax.set_ylim(0, 56); ax.set_xlabel("合わせる前に、別々に折った回数（かっこは合わせたあとの回数）"); ax.set_ylabel("計8回折ったあとのむら（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("色の量が7対3の2つは、3回ずつから先、遅く合わせるほどむらが残る")
    save(fig, "a3727_by_join.png", SRC + "。黒い線は200個から出した幅", y=-.05)

    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.4)); q = [next(r for r in rows if r["case"].startswith(s)) for s in ("左右の色5対5", "左右の色6対4", "主な置き方", "左右の色8対2", "左右の色9対1")]
    ax.axhline(1, color=INK, ls=":", lw=1.4, label="1倍（3回ずつで合わせるのと同じ）")
    ax.errorbar(range(5), [r["ratio"] for r in q], [[r["ratio"] - r["ratio_low"] for r in q], [r["ratio_high"] - r["ratio"] for r in q]], fmt="o", color=ORANGE, ecolor=INK, ms=10, capsize=4, lw=1.2, label="5回ずつ÷3回ずつ")
    for i, r in enumerate(q): ax.text(i + .1, r["ratio"], f"{round_half_up(r['ratio'], 2)}倍", va="center", fontsize=10)
    ax.set_xticks(range(5), ["5対5", "6対4", "7対3\n（主な置き方）", "8対2", "9対1"]); ax.set_xlim(-.4, 4.6); ax.set_ylim(0, 3.6); ax.set_xlabel("左と右の色の量"); ax.set_ylabel("むらが何倍残るか"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("左右の色が同じ量なら、この場では5回ずつのほうが小さい（1倍より下）")
    save(fig, "a3727_color_split.png", SRC + "。黒い線は200個から出した幅", y=-.07)

    # 図3
    no = next(r for r in w.R if all(abs(A[m][r] - A[m].mean()) < .02 for m in (3, 5))); out["shown_clay"] = {"no": no + 1, "three": float(A[3][no]), "five": float(A[5][no])}
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.1)); C2 = right_places(w)
    for a, m, c in zip(axes, (3, 5), (GREEN, ORANGE)):
        x, y = one_clay(w, C2, no, m, 8); pick = np.r_[0:14000, 70000:76000]     # 7対3のまま2万粒
        a.plot(x[pick], y[pick], ".", color=INK, ms=1.1, mew=0); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(True); sp.set_color(c); sp.set_linewidth(2.5)
        a.set_title(f"{m}回ずつで合わせ、あと{8 - m}回\nむら {round_half_up(100 * A[m][no], 2)}%", fontsize=12)
    save(fig, "a3727_sections.png", SRC + f"。計8回折った断面。黒い点が色の粒（左の粘土の初めの1万4千個と、右の初めの6千個）。\nむらが2つとも平均に近い（2ポイント以内）、番号のいちばん若い{no + 1}個目", y=.04)
    with open(RES / "a3727_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda v: v.item())
    say("終わり")


if __name__ == "__main__":
    main()
