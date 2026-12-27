"""3938：落ちてきた玉の時刻に投げる時刻を合わせる割合を変え、投げの間の乱れと、玉と手の離れを数える"""
import csv, json
from common import *

NO, RUNS, THROWS = 3938, 40_000, 100
REMAKE = [393801, 393802, 393803, 393804, 393805]
SHARES = (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0)
R = lambda x, nd=4: round_half_up(x, nd)
SRC = "作成者が置いた架空のデータ（記事3938、乱数の種 3938）"
key = lambda f: f"{round(f * 10)}割"


def table(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def draw(seed, runs):
    g = np.random.default_rng([seed, 1])
    return g.standard_normal((runs, THROWS)), g.standard_normal((runs, THROWS))


def times(f, air, hand, **k):
    """高さ3だけの型の、投げる時刻のずれと、玉が落ちてきた時刻のずれ"""
    t = hand_times((3,), f, air, hand, **k)
    land = np.zeros_like(t); land[:, 3:] = t[:, :-3] + k.get("spread", SPREAD) * air[:, :-3]
    return t, land


def share(ok):
    p = float(ok.mean())
    return [R(100 * p), R(196 * sqrt(p * (1 - p) / len(ok)))]


def look(t, land, line=GAP, near=CATCH):
    """30回・100回の、間が乱れない・玉と手が離れない・両方"""
    o = {}
    for N in (30, 100):
        a = steady(t, N, line); b = (np.abs(t - land)[:, :N] < near).all(axis=1)
        o[str(N)] = {"steady": share(a), "near": share(b), "both": share(a & b)}
    return o


def main():
    raw = field_check(); now = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": now, "all_equal": now == FIELD_EXPECTED}}
    form = lambda f, i: sqrt(sum(f ** (2 * k) for k in range(i // 3)) * (f * f * SPREAD ** 2 + HAND ** 2) + f ** (2 * (i // 3)) * HAND ** 2)

    # ---- 主な値 ----
    air, hand = draw(NO, RUNS); by, sd, one = {}, {}, {}
    for f in SHARES:
        t, land = times(f, air, hand); by[key(f)] = look(t, land); one[f] = (t[0].copy(), land[0].copy())
        sd[key(f)] = [float(t[:, i].std()) for i in range(THROWS)]
    out["by_share"] = by
    out["settled_spread_formula"] = {key(f): R(sqrt((f * f * SPREAD ** 2 + HAND ** 2) / (1 - f * f))) for f in SHARES if f < 1}
    out["spread_throw30_100"] = {k: [R(v[29]), R(v[99])] for k, v in sd.items()}
    out["spread_throw30_100_formula"] = {key(f): [R(form(f, 29)), R(form(f, 99))] for f in SHARES}
    del air, hand, t, land

    # ---- 場の作り直し ----
    rem = []
    for seed in REMAKE:
        air, hand = draw(seed, RUNS); rem.append({key(f): look(*times(f, air, hand)) for f in (0, .3, .4, .5, .6, .8, 1.0)})
    out["remake"] = {k: {N: {m: [min(r[k][N][m][0] for r in rem), max(r[k][N][m][0] for r in rem)] for m in ("steady", "near", "both")} for N in ("30", "100")} for k in rem[0]}

    # ---- 決まりを変える（2万回） ----
    air, hand = draw(NO, 20_000); var = {}
    def add(name, s=(3,), line=GAP, **k):
        o = {}
        for f in (0, .5, .8, 1.0):
            t = hand_times(s, f, air, hand, **k); o[key(f)] = [share(steady(t, 30, line))[0], share(steady(t, 100, line))[0]]
        var[name] = o
    add("主な場（2万回）")
    for v in (.3, .4, .6): add(f"間の線{v}拍", line=v)
    for v in (.08, .1, .15): add(f"空中のずれ{v}拍", spread=v)
    for v in (.08, .12): add(f"手のずれ{v}拍", hand_sd=v)
    for n in ("441", "531", "51"): add(f"{n}の型", s=FOUR[n])
    out["variants"] = var
    out["variants_falling_order"] = {k: bool(all(v["5割"][i] >= v["8割"][i] >= v["10割"][i] for i in (0, 1))) for k, v in var.items()}

    # ---- 両方が収まる割合を、線とずれを変えて（100回、2万回） ----
    both = {}
    lines_ = [(f"間の線{line}拍・手と玉の線{near}拍", line, near) for near in (.3, .4, .5) for line in (.3, .4, .5, .6)]
    def scan(cases, **k):
        for f in SHARES:
            t, land = times(f, air, hand, **k)
            gap = np.abs(np.diff(t, axis=1)).max(axis=1); off = np.abs(t - land).max(axis=1)      # 100回の中でいちばん大きい外れ
            for nm, line, near in cases:
                both.setdefault(nm, {"all": {}})["all"][key(f)] = share((gap <= line) & (off < near))[0]
    scan(lines_)
    for nm, k in (("空中のずれ0.08拍", {"spread": .08}), ("空中のずれ0.15拍", {"spread": .15}), ("手のずれ0.08拍", {"hand_sd": .08}), ("手のずれ0.12拍", {"hand_sd": .12})):
        scan([(nm, GAP, CATCH)], **k)
    for v in both.values():
        v["best_pct"] = max(v["all"].values()); v["best"] = [a for a in v["all"] if v["all"][a] == v["best_pct"]]
    out["both_scan_100"] = both

    with open(RES / "a3938_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    table(RES / "by_share.csv", ["合わせる割合"] + [f"{a}{N}回_pct" for N in (30, 100) for a in ("間が乱れない", "手と玉が離れない", "両方")],
          [[k] + [v[N][m][0] for N in ("30", "100") for m in ("steady", "near", "both")] for k, v in by.items()])
    table(RES / "variants.csv", ["置き方"] + [f"{a}_{N}回_pct" for a in ("0割", "5割", "8割", "10割") for N in (30, 100)], [[k] + [x for a in ("0割", "5割", "8割", "10割") for x in v[a]] for k, v in var.items()])
    table(RES / "both_other_lines.csv", ["置き方", "いちばん高い割合"] + [key(f) + "_pct" for f in SHARES], [[k, "・".join(v["best"])] + list(v["all"].values()) for k, v in both.items()])
    table(DATA / "spread_by_throw.csv", ["投げ"] + [f"{k}_ずれの標準偏差_拍" for k in sd], [[i + 1] + [R(sd[k][i], 6) for k in sd] for i in range(THROWS)])
    table(DATA / "first_run.csv", ["投げ"] + [f"{key(f)}_{n}のずれ_拍" for f in (0, .5, .8, 1.0) for n in ("手", "玉")], [[i + 1] + [R(float(one[f][j][i]), 6) for f in (0, .5, .8, 1.0) for j in (0, 1)] for i in range(THROWS)])

    # ---- 図1・図2 ----
    x = [10 * f for f in SHARES]
    def lines(ax, m):
        for N, ls in (("30", "-"), ("100", "--")):
            v = [by[key(f)][N][m][0] for f in SHARES]; ax.plot(x, v, ls, marker="o", ms=5, color=BLUE, lw=2, label=f"{N}回")
        ax.set_ylim(0, 105); ax.set_xticks(range(0, 11)); ax.set_xticklabels([f"{i}割" for i in range(11)]); ax.set_xlabel("落ちてきた玉の時刻に、投げる時刻を合わせる割合"); ax.legend(frameon=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True); fig.subplots_adjust(wspace=0.08)
    lines(axes[0], "steady"); axes[0].set_title("投げの間が乱れない割合：合わせるほど下がる"); axes[0].set_ylabel("回の割合（%）")
    lines(axes[1], "near"); axes[1].set_title("玉と手が離れない割合：合わせないと下がる")
    save(fig, "a3938_two_sides.png", SRC + "。4万回。間の線は0.5拍、玉と手の線は0.4拍")
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); lines(ax, "both"); ax.set_ylabel("回の割合（%）")
    ax.set_title("合わせなくても、合わせすぎても、両方は収まりにくい")
    save(fig, "a3938_both.png", SRC + "。4万回。間の線は0.5拍、玉と手の線は0.4拍")

    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); n = np.arange(1, THROWS + 1)
    for f, c, ls in ((.5, LIGHT, "-"), (.8, BLUE, "-"), (1.0, ORANGE, "-")):
        ax.plot(n, sd[key(f)], color=c, lw=2.4, ls=ls, label=f"{key(f)}合わせる（数えた値）")
        ax.plot(n, [form(f, i) for i in range(THROWS)], ":", color=INK, lw=1.2, label="式" if f == 1.0 else None)
    ax.set_xlim(0, 101); ax.set_ylim(0, 0.8); ax.set_xlabel("何投目か"); ax.set_ylabel("投げる時刻のずれの標準偏差（拍）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("5割と8割のずれは落ち着き、10割のずれは広がり続ける")
    save(fig, "a3938_spread_by_throw.png", SRC + "。4万回")


if __name__ == "__main__":
    main()
