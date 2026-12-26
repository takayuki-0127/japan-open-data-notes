"""3718 折る場所が真ん中・左から4割・3割とずれていると、むらが5%を切るまでの回数は何回ずつになるのか？（粘土のこね混ぜ）

折る場所の狙いを決め、1回ごとに前後2分の手のぶれを付けて折り重ねる。ぶれの乱数は [3718, 0]。
"""
import csv, json, time
from common import *

BASE = dict(seed=FIELD_SEED, runs=RUNS, grains=GRAINS, low=LOW, high=HIGH, style="fold", side=SIDE, sides=False)
KNEAD_WAYS = [("切って重ねる", dict(style="cut")), ("折る場所3〜7割", dict(low=0.3, high=0.7)), ("折る場所4.5〜5.5割", dict(low=0.45, high=0.55)),
              ("折る側でたらめ", dict(sides=True)), ("64区画", dict(side=8)), ("144区画", dict(side=12))]
REMAKES = [FIELD_SEED * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空の粘土の断面（乱数の種 3717）"


def follow(folds, line=None, area=LEFT_HALF, places=None, **kw):
    """粘土ごとにこね、むら［粘土×（始め・1回・…）］を返す。line を置くと、下回った所で止めて残りは空のまま。
    area は色の付いた所（粘土ごとに変えるときは関数）、places は折る場所［粘土×回目］"""
    o = dict(BASE, **kw)
    c = draw_places(o["seed"], o["runs"], o["low"], o["high"]) if places is None else places
    side_flip = draw_sides(o["seed"], o["runs"]) if o["sides"] else None
    out = np.full((o["runs"], folds + 1), np.nan)
    for r in range(o["runs"]):
        x, y = draw_grains(r, o["seed"], o["grains"], area(r) if callable(area) else area)
        out[r, 0] = unevenness(counts(x, y, o["side"]))
        for k in range(folds):
            if side_flip is not None and side_flip[r, k]:
                x = 1 - x
            x, y = fold(x, y, c[r, k], o["style"])
            out[r, k + 1] = unevenness(counts(x, y, o["side"]))
            if line is not None and out[r, k + 1] < line:
                break
    return out


def times(u, line=MIXED):
    """線を初めて下回った回数。下回らない粘土があれば止める"""
    n = first_below(u, line)
    if (n < 0).any():
        raise RuntimeError("線を下回らない粘土がある")
    return n


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6) if np.isfinite(v) else None
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[clean(t) for t in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        if len({len(r) for r in csv.reader(f)}) != 1:
            raise RuntimeError("列の数がそろわない")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


T0 = time.process_time()


def say(*a):
    print(f"[{time.process_time() - T0:.0f}s]", *a, flush=True)


AIMS = (.5, .4, .3)
NAME = {.5: "真ん中", .4: "4割", .3: "3割", .6: "6割", .7: "7割"}


def wobbled(aim, wobble=.02, seed=3718, runs=RUNS):
    """狙いの場所に、前後 wobble のどこも同じ確率の手のぶれを足した、折る場所［粘土×回目］"""
    return aim + wobble * (2 * np.random.default_rng([seed, 0]).random((runs, MAX_FOLDS)) - 1)


def three(aims=AIMS, wobble=.02, **kw):
    seed = kw.get("seed", FIELD_SEED); z = 3718 if seed == FIELD_SEED else 371800 + seed % 100
    return {a: times(follow(26, MIXED, places=wobbled(a, wobble, z), **kw)) for a in aims}


def summary(d):
    return {NAME[a]: {"mean": mean_band(n), "p10": q_inv(n, .1), "p90": q_inv(n, .9), "earliest": n.min(), "latest": n.max(),
                      "dist": {int(i): int(j) for i, j in zip(*np.unique(n, return_counts=True))}} for a, n in d.items()}


def growing(u, n):
    """前の回よりむらが増えた粘土。5%を切った回までを見る"""
    up = np.diff(u, axis=1)
    before = np.arange(1, u.shape[1])[None] <= n[:, None]
    return {"clays_any": ((up > 0) & before).any(1).mean() * 100, "clays_over_1_point": ((up > .01) & before).any(1).mean() * 100,
            "by_fold": [{"fold": k + 1, "clays_up": ((up[:, k] > 0) & before[:, k]).mean() * 100, "clays_up_over_1_point": ((up[:, k] > .01) & before[:, k]).mean() * 100,
                         "mean_change_points": up[:, k].mean() * 100} for k in range(u.shape[1] - 1)]}


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    full = {a: follow(15, places=wobbled(a)) for a in AIMS}
    n = {a: times(full[a]) for a in AIMS}
    out["main"] = summary(n)
    out["difference"] = {"4割−真ん中": mean_band(n[.4] - n[.5]), "3割−真ん中": mean_band(n[.3] - n[.5]), "3割−4割": mean_band(n[.3] - n[.4])}
    out["by_fold"] = {NAME[a]: [mean_band(full[a][:, k]) for k in range(16)] for a in AIMS}
    out["growing"] = {NAME[a]: growing(full[a], n[a]) for a in AIMS}
    say("主な値", {k: v["mean"] for k, v in clean(out["main"]).items()}, clean(out["difference"]))
    say("増える粘土", {k: (v["clays_any"], v["clays_over_1_point"]) for k, v in clean(out["growing"]).items()})

    out["right_side"] = summary(three((.6, .7)))
    # ぶれなし：折る場所がいつも同じ。粒を使わず層の足し算で出す（1通りだけ）
    out["no_wobble"] = {}
    for a in (.5, .4, .3, .6, .7):
        v = [layer_unevenness(np.full(k, a)) for k in range(16)]
        out["no_wobble"][NAME[a]] = {"folds": int(first_below(np.array(v))[0]), "unevenness": v}
    say("ぶれなし", {k: v["folds"] for k, v in out["no_wobble"].items()})
    out["wobble"] = {"0.01": summary(three(wobble=.01)), "0.02": out["main"], "0.05": summary(three(wobble=.05))}
    say("ぶれの大きさ", {k: [t["mean"][0] for t in v.values()] for k, v in out["wobble"].items()})
    out["ways"] = {t: summary(three(**o)) for t, o in KNEAD_WAYS if "low" not in o}; say("置き方", {k: [t["mean"][0] for t in v.values()] for k, v in out["ways"].items()})
    out["remakes"] = {s: summary(three(seed=s)) for s in REMAKES}
    out["remake_range"] = {NAME[a]: [f(v[NAME[a]]["mean"][0] for v in out["remakes"].values()) for f in (min, max)] for a in AIMS}; say("作り直し", out["remake_range"])
    out["grains"] = {str(g): out["main"] if g == GRAINS else summary(three(grains=g)) for g in (50_000, 100_000, 200_000)}; say("粒の数", {k: [t["mean"][0] for t in v.values()] for k, v in out["grains"].items()})
    out["field_4_to_6"] = mean_band(times(follow(18, MIXED)))

    json.dump(clean(out), open(RES / "a3718_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = []
    for kind, group in [("主な場", {"ぶれ前後0.02": out["main"]}), ("右の側", {"ぶれ前後0.02": out["right_side"]}), ("ぶれの大きさ", {f"前後{k}": v for k, v in out["wobble"].items()}),
                        ("こね方・区画", out["ways"]), ("作り直し", out["remakes"]), ("粒の数", out["grains"])]:
        for t, v in group.items(): rows += [[kind, str(t), a, *d["mean"], d["p10"], d["p90"], d["earliest"], d["latest"]] for a, d in v.items()]
    write_csv(RES / "variants.csv", ["種類", "置き方", "折る場所の狙い", "回数の平均", "平均の幅の下", "平均の幅の上", "10%点", "90%点", "いちばん早い", "いちばん遅い"], rows)
    write_csv(RES / "unevenness_by_fold.csv", ["折る場所の狙い", "折った回数", "むらの平均", "平均の幅の下", "平均の幅の上", "ぶれなしのむら", "前の回より増えた粘土（%）", "1ポイントより多く増えた粘土（%）"],
              [[a, k, *out["by_fold"][a][k], out["no_wobble"][a]["unevenness"][k], *([out["growing"][a]["by_fold"][k - 1][t] for t in ("clays_up", "clays_up_over_1_point")] if k else ["", ""])] for a in out["main"] for k in range(16)])
    write_csv(DATA / "folds_per_clay.csv", ["粘土の番号", "真ん中の回数", "4割の回数", "3割の回数"], [[r + 1, n[.5][r], n[.4][r], n[.3][r]] for r in range(RUNS)])

    # 図1：3つの折る場所の回数
    fig, ax = plt.subplots(figsize=(8.4, 4.9)); w = .62
    for i, a in enumerate(AIMS):
        m = out["main"][NAME[a]]["mean"]
        ax.bar(i, m[0], width=w, color=BLUE, label="主な場（200個の平均）" if i == 0 else None); ax.plot([i, i], m[1:], color=INK, lw=1.5, label="平均の幅" if i == 0 else None)
        q = [v[NAME[a]]["mean"][0] for v in out["remakes"].values()]
        ax.plot(i + .2 + np.zeros(5), q, "o", color=GRAY, ms=5, mec="white", mew=.6, label="作り直し5通り" if i == 0 else None)
        ax.text(i, m[0] + .3, f"{round_half_up(m[0], 3):g}回", ha="center", fontsize=12)
    ax.set_xticks(range(3), ["真ん中（5割）", "左から4割", "左から3割"]); ax.set(ylabel="むらが5%を切るまでの回数（回）", ylim=(0, 15.2), xlabel="折る場所の狙い（1回ごとに前後0.02のぶれ）")
    ax.set_title("折る場所が端に寄るほど、回数が多く要る（この場）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=3)
    save(fig, "a3718_folds_by_place.png", SRC + "、手のぶれは3718。棒は200個の平均")

    # 図2：回数とむら（場所ごとに枠を分ける）
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for i, a in enumerate(AIMS):
        for r in range(RUNS): ax[i].plot(full[a][r] * 100, color=LIGHT, lw=.5, alpha=.6, label="粘土1個ずつ" if r == 0 else None)
        ax[i].plot(full[a].mean(0) * 100, color=BLUE, lw=2.2, marker="o", ms=4, label="200個の平均"); ax[i].plot(np.array(out["no_wobble"][NAME[a]]["unevenness"]) * 100, color=GRAY, lw=1.5, ls="--", label="ぶれなし（層の足し算）")
        ax[i].axhline(5, color=INK, ls=":", lw=1.2, label="5%の線"); ax[i].set(xlabel="折った回数（回）", xticks=range(0, 16, 3), ylim=(0, 104)); ax[i].set_title(["真ん中（5割）", "左から4割", "左から3割"][i])
    ax[0].set_ylabel("100区画のむら（%）"); ax[2].legend(frameon=False, fontsize=9.5); fig.tight_layout()
    save(fig, "a3718_unevenness_by_fold.png", SRC + "、手のぶれは3718")

    # 図3：ぶれの大きさと置き方
    fig, ax = plt.subplots(figsize=(9, 4.9)); L = [("主な場（ぶれ前後0.02）", out["main"], BLUE), ("ぶれ前後0.01", out["wobble"]["0.01"], GRAY), ("ぶれ前後0.05", out["wobble"]["0.05"], GRAY)] \
        + [(t, v, BROWN if t == "切って重ねる" else GRAY) for t, v in out["ways"].items()]
    mk = {"真ん中": "o", "4割": "s", "3割": "^"}
    for i, (t, v, col) in enumerate(L):
        for a, d in v.items(): ax.plot(d["mean"][1:], [i, i], color=INK, lw=1); ax.plot(d["mean"][0], i, mk[a], color=col, ms=8)
    for a, m in mk.items(): ax.plot([], [], m, color=INK, mfc="white", ms=8, label=a if a == "真ん中" else "左から" + a)
    ax.set_yticks(range(len(L)), [t for t, *_ in L]); ax.set_ylim(len(L) - .5, -.9); ax.set(xlabel="むらが5%を切るまでの平均の回数（回）", xlim=(6.5, 13.5)); ax.grid(axis="x", color="#e6e6e2", lw=.7); ax.set_axisbelow(True)
    ax.set_title("置き方を変えても、3つの順は同じ（回数は動く）"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
    save(fig, "a3718_variants.png", SRC + "、手のぶれは3718。黒い横線は平均の幅", y=-.08)
    say("終わり")


if __name__ == "__main__":
    main()
