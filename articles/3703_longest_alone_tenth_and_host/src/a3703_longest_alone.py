"""3703 1人でいた時間が長かった1割の人の、話した相手の数は、全員の平均とどれだけ違い、世話役の案内でどう変わるか（立ち話の輪）"""
ARTICLE = 3703
import csv, json
from common import *

SETTINGS = {"声をかける割合30%": dict(act=.3), "声をかける割合80%": dict(act=.8), "人数によらず同じ確率で選ぶ": dict(choose="any"),
            "輪が分かれない": dict(split_at=None), "分かれる割合60%": dict(split_p=.6), "大きい輪ほど抜けやすい": dict(leave_by_size=True)}
REMAKE = (1, 2, 3, 4, 5)                             # 作り直し5通り：場の種 369301〜369305、場面の乱数の種は 記事の番号×100＋1〜5
SRC = "出典：作成者が置いた架空の集まり（乱数の種 3693）"


def go(k=0, extra=False, **kw):
    """会1,000回を動かす。k は作り直しの番号（0なら主な場）。extra=True なら、この場面の乱数も使う"""
    return hold_party(seed=FIELD_SEED * 100 + k if k else FIELD_SEED, extra_seed=(ARTICLE * 100 + k if k else ARTICLE) if extra else None, **kw)


def plain_party(seed, extra_seed, minutes=MINUTES, leave=LEAVE, act=ACT, cap=CAP, split_at=SPLIT_AT, split_p=SPLIT_P,
                choose="person", look=None, tables=0, table_move=0.5, host_every=None, leave_by_size=False):
    """別の作り：会を1回だけ、輪にいる人の並びをそのまま持って、1人ずつ動かす。乱数は hold_party(runs=1) と同じ順に引く"""
    U = PEOPLE; rng = np.random.default_rng([seed, 0]); ex = np.random.default_rng([extra_seed, 1])
    at = ex.integers(0, tables, (1, U))[0].tolist() if tables else [0] * U
    leave = [leave] * U if np.isscalar(leave) else list(leave)
    ring = {i: [i] for i in range(U)}; met = [[0] * U for _ in range(U)]; alone = [0] * U; circles = []
    tidy = lambda groups: {min(g): sorted(g) for g in groups if g}
    for t in range(1, minutes + 1):
        a, b, c, d, e, f = (x[0].tolist() for x in rng.random((6, 1, U)))
        free = [i for i in range(U) if ring.get(i) == [i]]
        shift = ex.random((2, 1, U))[:, 0].tolist() if tables else None
        out = [i for g in ring.values() if len(g) > 1 for i in g if a[i] < (leave[i] * len(g) / 3 if leave_by_size else leave[i])]
        for i in out:
            if tables and shift[0][i] < table_move:
                at[i] = (at[i] + 1 + int(shift[1][i] * (tables - 1))) % tables
        ring = tidy([[i for i in g if i not in out] for g in ring.values()] + [[i] for i in out])
        groups = []
        for s, g in ring.items():
            if split_at is not None and len(g) >= split_at and f[s] < split_p:
                q = sorted(g, key=lambda i: e[i]); h = len(g) // 2; groups += [q[:h], q[h:]]
            else:
                groups.append(g)
        ring = tidy(groups)
        for i in sorted([i for i in free if b[i] < act], key=lambda i: c[i]):
            if len(ring.get(i, [])) != 1:
                continue
            can = [s for s in sorted(ring) if s != i and len(ring[s]) < cap and (not tables or at[s] == at[i])]
            if look:
                z = ex.random((1, U))[0]; key = {s: -np.log(1 - z[s]) / len(ring[s]) for s in can}; can = sorted(sorted(can, key=lambda s: key[s])[:look])
            if choose in ("new", "big", "share") and can:
                new = {s: sum(met[i][j] == 0 for j in ring[s]) for s in can}
                score = {s: len(ring[s]) if choose == "big" else new[s] if choose == "new" else new[s] / len(ring[s]) for s in can}
                top = max(score.values()); can = [s for s in can if score[s] >= top - 1e-9]
            line = [s for s in can for _ in ring[s]] if choose == "person" else can
            if not line:
                if tables:
                    at[i] = (at[i] + 1 + int(d[i] * (tables - 1))) % tables
                continue
            ring[line[int(d[i] * len(line))]].append(i); del ring[i]
        if host_every and t % host_every == 0:
            z = ex.random((1, U))[0]
            for i in range(U):
                if ring.get(i) == [i]:
                    can = [s for s in sorted(ring) if 1 < len(ring[s]) < cap]
                    if can:
                        ring[can[int(z[i] * len(can))]].append(i); del ring[i]
        for g in ring.values():
            if len(g) == 1:
                alone[g[0]] += 1
            else:
                for i in g:
                    for j in g:
                        met[i][j] += i != j
        circles.append(sum(len(g) > 1 for g in ring.values()))
    return met, alone, circles


def by_hand(conds, parties=20):
    """会を1回ずつ、まとめて動かす作りと別の作りの両方で動かし、同じ輪にいた分・1人でいた分・輪の数を照らす"""
    same = {}
    for name, kw in conds.items():
        n = 0
        for s in range(1, parties + 1):
            p = hold_party(seed=ARTICLE * 1000 + s, extra_seed=ARTICLE * 1000 + s, runs=1, **kw); m, a, c = plain_party(ARTICLE * 1000 + s, ARTICLE * 1000 + s, **kw)
            n += p["together"][0].tolist() == m and p["alone"][0].tolist() == a and p["circles"][0].tolist() == c
        same[name] = f"{n}/{parties}"; assert n == parties, (name, n)
    return same


def check():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def basic(p):
    """会全体の値：話した相手・1人でいる時間（%）・話せる時間（分）・輪の人数・5分以上の相手"""
    return {"met": list(mean_band(mean_met(p))), "alone_pct": list(mean_band(alone_pct(p))), "speak": list(mean_band(p["speak"].mean(1))),
            "circle": list(ratio_band(*circle_size(p))), "met5": list(mean_band(mean_met(p, 5)))}


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def dump(out):
    with open(RES / f"a{ARTICLE}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r.values()])


def num(x, nd=1):
    return f"{round_half_up(x, nd):,.{nd}f}"


def bar_err(ax, x, t, flat=False):
    """幅の線（INK）。flat=True なら横向き"""
    e = [[t[0] - t[1]], [t[2] - t[0]]]
    ax.errorbar(t[0] if flat else x, x if flat else t[0], xerr=e if flat else None, yerr=None if flat else e, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=5)


TENTH = PEOPLE // 10                                 # 40人の1割＝4人
HOSTS = {"案内なし": {}, "10分ごと": dict(host_every=10, extra=True), "5分ごと": dict(host_every=5, extra=True), "2分ごと": dict(host_every=2, extra=True)}
NONE, FIVE = "案内なし", "5分ごと"
ITEMS = ("alone", "met", "met5", "speak", "moves")


def person(p):
    """人ごとの値［会×人］：1人でいた分・話した相手・5分以上の相手・話せる時間・輪を抜けた回数"""
    return {"alone": p["alone"].astype(float), "met": met_count(p["together"]).astype(float), "met5": met_count(p["together"], None, 5).astype(float), "speak": p["speak"], "moves": p["moves"].astype(float)}


def groups(v, n=TENTH):
    """会ごとに、1人でいた分の長い順に並べる（同じなら番号の小さい人が先）。長い n 人・全員・短い n 人の平均"""
    o = np.argsort(-v["alone"], 1, kind="stable"); take = lambda x, i: np.take_along_axis(x, i, 1).mean(1)
    return {q: {"top": take(v[q], o[:, :n]), "all": v[q].mean(1), "low": take(v[q], o[:, -n:])} for q in ITEMS}


def two(k=0, **more):
    """案内なしと5分ごとの、長い1割と全員の、話した相手などの差"""
    out = {}
    for n, tag in ((NONE, "none"), (FIVE, "five")):
        g = groups(person(go(k, **{**more, **HOSTS[n]}))); out |= {f"{tag}_top": g["met"]["top"], f"{tag}_all": g["met"]["all"], f"{tag}_gap": g["met"]["top"] - g["met"]["all"], f"{tag}_gap5": g["met5"]["top"] - g["met5"]["all"]}
    return {k_: float(x.mean()) for k_, x in (out | {"change": out["five_gap"] - out["none_gap"]}).items()}


def main():
    out = {"field_check": check()}; hosts = {}; keep = {}; vals = {}
    for n, kw in HOSTS.items():
        p = go(**kw); v = vals[n] = person(p); g = keep[n] = groups(v); d = {q: {w: list(mean_band(x)) for w, x in g[q].items()} | {"gap": list(mean_band(g[q]["top"] - g[q]["all"]))} for q in ITEMS}
        d["guided"] = float(p["guided"].mean()); d["parties_top_fewer"] = int((g["met"]["top"] < g["met"]["all"]).sum()); d["parties_equal"] = int((g["met"]["top"] == g["met"]["all"]).sum())
        few = np.argsort(v["met"], 1, kind="stable")[:, :TENTH]; long4 = np.argsort(-v["alone"], 1, kind="stable")[:, :TENTH]; d["also_fewest_met"] = float((few[:, :, None] == long4[:, None, :]).any(2).sum(1).mean()); hosts[n] = d
    out["hosts"] = hosts; a, b = keep[NONE], keep[FIVE]
    out["gap_change"] = {q: list(mean_band((b[q]["top"] - b[q]["all"]) - (a[q]["top"] - a[q]["all"]))) for q in ITEMS}
    out["cut_pct"] = {w: 100 - 100 * ratio_band(b["alone"][w], a["alone"][w])[0] for w in ("top", "all", "low")}; out["cut_min"] = {w: float((a["alone"][w] - b["alone"][w]).mean()) for w in ("top", "all", "low")}
    # 1人でいた分の長い順に10の組
    v = vals[NONE]; o = np.argsort(-v["alone"], 1, kind="stable"); w = vals[FIVE]; u = np.argsort(-w["alone"], 1, kind="stable"); tens = lambda x, i: np.take_along_axis(x, i, 1).reshape(RUNS, 10, TENTH).mean((0, 2)).tolist()
    out["tenths"] = {n: {q: tens(x[q], i) for q in ITEMS} for n, x, i in ((NONE, v, o), (FIVE, w, u))}
    # 輪を抜けた回数が同じ人どうし（1,000回の会の40,000人をまとめて分ける）
    same = []
    for m in range(3, 11):
        i = v["moves"] == m; al, me = v["alone"][i], v["met"][i]; h = q_inv(al, .5); same.append({"moves": m, "people": int(i.sum()), "longer_alone": float(al[al > h].mean()), "shorter_alone": float(al[al <= h].mean()), "longer_met": float(me[al > h].mean()), "shorter_met": float(me[al <= h].mean())})
    out["same_moves"] = same
    out["counts"] = {str(n): {t: list(mean_band(groups(vals[t], n)["met"]["top"] - keep[t]["met"]["all"])) for t in (NONE, FIVE)} for n in (1, 2, 4, 8, 20)}
    half = go(minutes=45)["alone"]; i = np.argsort(-half, 1, kind="stable")[:, :TENTH]; rest = v["alone"] - half; out["halves"] = {"first_top": float(np.take_along_axis(half, i, 1).mean()), "second_top": float(np.take_along_axis(rest, i, 1).mean()), "first_all": float(half.mean()), "second_all": float(rest.mean())}
    out["act"] = {str(x): {k_: two(act=x)[k_] for k_ in ("none_top", "none_all", "none_gap", "five_gap")} for x in (.2, .3, .35, .4, .5, .8)}
    re = {str(369300 + k): two(k) for k in REMAKE}; out["remake"] = re; out["remake_span"] = span(list(re.values())); out["cases"] = {n: two(**kw) for n, kw in SETTINGS.items()}
    out["by_hand"] = by_hand({"5分ごとの案内": dict(host_every=5)}); dump(out); main_two = {f"{t}_{w}": hosts[n]["met"][w][0] for n, t in ((NONE, "none"), (FIVE, "five")) for w in ("top", "all", "gap")}
    write_csv(RES / "hosts.csv", [dict(host=n, group=w, **{q: d[q][w][0] for q in ITEMS}) for n, d in hosts.items() for w in ("top", "all", "low")]); write_csv(RES / "same_moves.csv", same)
    keys = ("none_top", "none_all", "none_gap", "five_top", "five_all", "five_gap", "none_gap5", "five_gap5")
    write_csv(RES / "cases.csv", [dict(name=n, **{k_: x[k_] for k_ in keys}) for n, x in [("主な場", main_two | {"none_gap5": hosts[NONE]["met5"]["gap"][0], "five_gap5": hosts[FIVE]["met5"]["gap"][0]})] + list(out["cases"].items()) + [(f"作り直し（種 {n}）", x) for n, x in re.items()]])
    write_csv(DATA / "tenths.csv", [dict(host=n, tenth=j + 1, **{q: x[q][j] for q in ITEMS}) for n, x in out["tenths"].items() for j in range(10)])
    write_csv(DATA / "parties.csv", [dict(party=i + 1, none_gap=float((a["met"]["top"] - a["met"]["all"])[i]), five_gap=float((b["met"]["top"] - b["met"]["all"])[i])) for i in range(RUNS)])

    # 図1：長い1割・全員の、話した相手と5分以上の相手
    fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.7)); fig.subplots_adjust(wspace=.24); names = list(HOSTS); x = np.arange(4)
    for z, q, top, lab in ((ax[0], "alone", 27, "1人でいた時間（分）"), (ax[1], "met", 38, "話した相手（人）"), (ax[2], "met5", 25, "合わせて5分以上の相手（人）")):
        for i, n in enumerate(names):
            c = BLUE if n == NONE else ORANGE
            for w, off, st in (("top", -.2, dict(color=c)), ("all", .2, dict(facecolor="white", edgecolor=c, lw=1.5))):
                t = hosts[n][q][w]; z.bar(i + off, t[0], .36, **st); bar_err(z, i + off, t); z.text(i + off, t[2] + top * .012, num(t[0]), ha="center", va="bottom", fontsize=9)
        z.set_xticks(x); z.set_xticklabels(names, fontsize=9.5); z.set_ylim(0, top); z.set_ylabel(lab)
    fig.legend([plt.Rectangle((0, 0), 1, 1, **s) for s in (dict(color=BLUE), dict(facecolor="white", edgecolor=BLUE, lw=1.5), dict(color=ORANGE), dict(facecolor="white", edgecolor=ORANGE, lw=1.5))], ["案内なし：1人でいた時間の長い1割", "案内なし：全員の平均", "案内あり：1人でいた時間の長い1割", "案内あり：全員の平均"], loc="upper center", bbox_to_anchor=(.5, .03), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("1人でいた時間の長い1割は、話した相手が平均より少なくない。5分以上の相手は、案内がないと少ない（この場）", fontsize=12.5, y=.97); save(fig, "a3703_top_and_all.png", SRC + "。会1,000回の平均と幅。長い1割は、会ごとに40人のうち4人を選ぶ", y=-.1)

    # 図2：10の組ごと
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.6)); fig.subplots_adjust(wspace=.22); x = np.arange(1, 11)
    for z, q, lab in ((ax[0], "met", "話した相手（人）"), (ax[1], "moves", "輪を抜けた回数（回）")):
        for n, c in ((NONE, BLUE), (FIVE, ORANGE)):
            y = out["tenths"][n][q]; z.plot(x, y, "o-", color=c, label="案内なし" if n == NONE else "5分ごとに案内"); z.axhline(hosts[n][q]["all"][0], color=c, lw=1, ls=":", label=("案内なし" if n == NONE else "5分ごとに案内") + "の全員の平均")
        z.set_xticks(x); z.set_xlabel("1人でいた時間の長い順に4人ずつ分けた組（1がいちばん長い）"); z.set_ylabel(lab)
    ax[0].set_ylim(0, 33); ax[1].set_ylim(0, 10); ax[0].legend(frameon=False, fontsize=9.5, loc="lower left"); fig.suptitle("1人でいた時間の長い組ほど、輪を抜けた回数が多い（この場）", fontsize=12.5, y=.97); save(fig, "a3703_by_tenth.png", SRC + "。会1,000回の平均", y=-.03)

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(9.8, 5)); rows = [("主な場", dict(none_gap=main_two["none_gap"], five_gap=main_two["five_gap"]))] + list(out["cases"].items()); y = np.arange(len(rows))[::-1]
    for i, (n, d) in zip(y, rows):
        for k_, off, c in (("none_gap", .19, BLUE), ("five_gap", -.19, ORANGE)):
            g = d[k_]; end = max([g] + [x_[k_] for x_ in re.values()]) if n == "主な場" else g; ax.barh(i + off, g, .34, color=BROWN if g < 0 else c); ax.text(end + (.04 if g > 0 else -.04), i + off, ("+" if g > 0 else "−") + num(abs(g), 2), va="center", ha="left" if g > 0 else "right", fontsize=9)
    for j, d in enumerate(re.values()):
        for k_, off in (("none_gap", .19), ("five_gap", -.19)): ax.scatter(d[k_], y[0] + off, s=10, color=GRAY, zorder=4)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows]); ax.set_xlim(-.6, 2.6); ax.set_xlabel("話した相手の差（長い1割 − 全員の平均、人）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, BROWN)] + [plt.Line2D([], [], marker="o", ls="", ms=3.5, color=GRAY)], ["案内なし", "5分ごとに案内", "長い1割のほうが少ない例（案内なし）", "作り直し5通り"], frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.14), ncol=4); ax.set_title("声をかける割合を30%に下げると、案内のない会では長い1割のほうが少なくなる", fontsize=12.5); save(fig, "a3703_cases.png", SRC + "。会1,000回の平均", y=-.13)


if __name__ == "__main__":
    main()
