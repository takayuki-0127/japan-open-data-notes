"""3728 色を半分だけ先に入れ、残りを3回折ったあとに足して計8回折ったときのむら（粘土のこね混ぜ）

共通の場（場の種3717）の粘土200個。この場面だけの乱数は引かない。"""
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


def add_later(w, r, a, total=8, right=False, trace=False):
    """先の色（量0.75の粘土の左から3分の1）を a 回折り、色0.25を横に付けて、合計 total 回まで折る"""
    g = w.raw(r); h = len(g) // 2; x, y = g[:h, 0] / 3, g[:h, 1]
    for k in range(a):
        x, y = w.fold(x, y, r, k)
    x = np.concatenate([.75 * x, .75 + .25 * g[h:, 0]]) if right else np.concatenate([.25 + .75 * x, .25 * g[h:, 0]])
    y = np.concatenate([y, g[h:, 1]]); u = [w.mura(x, y)] if trace else []
    for k in range(a, total):
        x, y = w.fold(x, y, r, k)
        if trace: u.append(w.mura(x, y))
    return u if trace else w.mura(x, y)


def all_first(w, folds):
    U = []
    for r in w.R:
        x, y = w.grains(r); u = [w.mura(x, y)]
        for k in range(folds):
            x, y = w.fold(x, y, r, k); u.append(w.mura(x, y))
        U.append(u)
    return np.array(U)


def later(w, a=3, total=8, right=False):
    return np.array([add_later(w, r, a, total, right) for r in w.R])


def by_boxes(seed, runs, a=3, total=8):
    C = draw_places(seed, runs); L = np.zeros(runs); O = np.zeros(runs)
    for r in range(runs):
        b, t = np.array([[0, .5, 0, 1.]]), np.array([[0, 1 / 3, 0, 1.]])
        for k in range(total):
            b = box_fold(b, C[r, k])
            if k == a: t = np.concatenate([t * [.75, .75, 1, 1] + [.25, .25, 0, 0], [[0, .25, 0, 1.]]])
            t = box_fold(t, C[r, k])
        L[r], O[r] = box_mura(t), box_mura(b)
    return L, O


def compare(l, o):
    return {"later": mean_band(l), "first": mean_band(o), "ratio": ratio_band(l, o), "diff": mean_band(l - o), "later_larger": int((l > o).sum()), "runs": len(l)}


def main():
    out = start(); say("場の確かめ", out["field_check"]["all_equal"])
    w = Clay(); U = all_first(w, 10); T = np.array([add_later(w, r, 3, 10, trace=True) for r in w.R])      # T の列は3〜10回目
    o8 = U[:, 8]; rows = []
    def add(name, kind, l, o):
        c = compare(l, o); rows.append({"case": name, "kind": kind, "later": c["later"][0], "first": c["first"][0], "ratio": c["ratio"][0], "ratio_low": c["ratio"][1], "ratio_high": c["ratio"][2], "diff": c["diff"][0], "later_larger": c["later_larger"], "runs": c["runs"]}); return c
    out["main"] = add("主な置き方（3回のあと・左に付ける・計8回）", "主", T[:, 5], o8)
    out["trace_first"] = {str(k): mean_band(U[:, k]) for k in range(11)}; out["trace_later"] = {str(k + 3): mean_band(T[:, k]) for k in range(8)}
    out["first_folded_5_only"] = mean_band(U[:, 5]); out["later_minus_5_only"] = mean_band(T[:, 5] - U[:, 5]); say("主な値")
    for a in (1, 2, 4, 5):
        add(f"{a}回のあと・左", "足す時", later(w, a), o8)
    for a in (1, 2, 3, 4, 5):
        add(f"{a}回のあと・右", "右に付ける", later(w, a, right=True), o8)
    say("足す時")
    out["same_folds_after"] = {str(a): {"later": next(r["later"] for r in rows if r["case"].startswith(f"{a}回のあと・左") or (a == 3 and r["kind"] == "主")), "first_folded_only": float(U[:, 8 - a].mean())} for a in range(1, 6)}
    for t in (7, 9, 10):
        add(f"計{t}回", "合計の回数", T[:, t - 3], U[:, t])
    def both(**ch):
        v = Clay(**ch); return later(v), all_first(v, 8)[:, 8]
    for name, ch in SETTINGS.items():
        add(name, "場の決まり", *both(**ch)); say(name)
    R = []
    for s in REMAKE:
        R.append(add(f"作り直し（種 {s}）", "作り直し", *both(seed=s))); say(s)
    out["remake_range"] = {k: span([c[k][0] for c in R]) for k in ("later", "first", "ratio", "diff")} | {"later_larger_of_1000": sum(c["later_larger"] for c in R)}
    for g in (50_000, 200_000):
        add(f"粒{g // 10_000}万個", "粒の数", *both(grains=g)); say(g)
    l, o = by_boxes(FIELD_SEED, RUNS); add("粒なし・同じ200個", "粒なし", l, o); out["grains_vs_none_max_gap"] = float(max(abs(l - T[:, 5]).max(), abs(o - o8).max()))
    out["no_grains_2000"] = add("粒なし・別の種の2,000個", "粒なし", *by_boxes(OTHER, MANY)); say("粒なし")
    out["cases"] = rows
    write_csv(RES / "cases.csv", rows)
    write_csv(RES / "by_fold.csv", [{"folds": k, "first": U[:, k].mean(), "later": T[:, k - 3].mean() if k >= 3 else ""} for k in range(11)])
    write_csv(DATA / "clays.csv", [{"clay": r + 1, "later_8": T[r, 5], "first_8": o8[r], "first_5": U[r, 5]} for r in w.R])

    # 図1
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(range(11), 100 * U.mean(0), "o-", color=BLUE, lw=2, label="始めに全部入れる"); ax.plot(range(3, 11), 100 * T.mean(0), "o-", color=ORANGE, lw=2, label="3回折ったあとに残りの半分を足す")
    a, b = 100 * T[:, 5].mean(), 100 * o8.mean()
    ax.plot([8, 8], [b, a], color=INK, lw=1); ax.text(8.15, a + 1, f"{round_half_up(a, 2)}%", fontsize=10.5); ax.text(8.15, b + 1.5, f"{round_half_up(b, 2)}%", fontsize=10.5)
    f = 100 * U[:, 5].mean(); ax.annotate(f"5回だけ折った値 {round_half_up(f, 2)}%", (5, f), (1.0, 17), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.9))
    ax.set_xticks(range(11)); ax.set_ylim(0, 112); ax.set_xlabel("折った回数"); ax.set_ylabel("むら（200個の平均、%）"); ax.legend(frameon=False, fontsize=10); ax.set_title("あとから足した色は、足したあとの回数しか折られない")
    save(fig, "a3728_by_fold.png", SRC + "。だいだい色の線は、足した時（3回目）から")

    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); g = {r["case"]: r for r in rows}; X = np.arange(6)
    L = [100 * (rows[0]["later"] if a == 3 else g[f"{a}回のあと・左"]["later"]) for a in range(1, 6)]; Q = [100 * g[f"{a}回のあと・右"]["later"] for a in range(1, 6)]
    ax.bar(0, b, .4, color=BLUE, label="始めに全部入れる"); ax.text(0, b + 1, f"{round_half_up(b, 1)}%", ha="center", fontsize=9.5)
    ax.bar(X[1:] - .2, L, .38, color=ORANGE, label="左に付けて足す（主な置き方）"); ax.bar(X[1:] + .2, Q, .38, color="white", ec=ORANGE, hatch="///", label="右に付けて足す")
    for i in range(5):
        ax.text(i + .8, L[i] + 1, f"{round_half_up(L[i], 1)}", ha="center", fontsize=9.5); ax.text(i + 1.2, Q[i] + 1, f"{round_half_up(Q[i], 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(X, ["足さない"] + [f"{a}回のあと" for a in range(1, 6)]); ax.set_ylabel("計8回折り終えたときのむら（%）"); ax.set_ylim(0, 66); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("1回のあとに足すなら差は小さく、遅く足すほど残る（この場）")
    save(fig, "a3728_when_added.png", SRC)

    # 図3
    names = ["主な置き方"] + list(SETTINGS) + ["右に付ける", "計7回", "計9回", "計10回"]
    pick = [rows[0]] + [g[n] for n in SETTINGS] + [g["3回のあと・右"]] + [g[f"計{t}回"] for t in (7, 9, 10)]
    fig, ax = plt.subplots(figsize=(8.4, 5))
    for i, r in enumerate(pick):
        yy = len(pick) - 1 - i; ax.errorbar(r["ratio"], yy, xerr=[[r["ratio"] - r["ratio_low"]], [r["ratio_high"] - r["ratio"]]], fmt="o", color=ORANGE if i == 0 else GRAY, ecolor=INK, ms=9, capsize=3, lw=1.1)
        ax.text(6.05, yy, f"{round_half_up(r['ratio'], 2)}倍（差 {round_half_up(100 * r['diff'], 1)}ポイント）", va="center", fontsize=9.5)
    ax.axvline(1, color=INK, ls=":", lw=1.3); ax.text(1.06, len(pick) - .45, "1倍（始めに全部入れるのと同じ）", fontsize=9)
    ax.set_yticks(range(len(pick)), names[::-1]); ax.set_xlim(0, 8.4); ax.set_xticks(range(0, 7)); ax.set_ylim(-.6, len(pick)); ax.set_xlabel("あとから足す÷始めに全部入れる（むらの倍率）"); ax.set_title("3回のあとに足すと、並べた11通りともむらは大きい")
    save(fig, "a3728_settings.png", SRC + "。黒い線は200個から出した幅")
    with open(RES / "a3728_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda v: v.item())
    say("終わり")


if __name__ == "__main__":
    main()
