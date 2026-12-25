"""3701 目に入った3つの先のうち、まだ話していない人のいちばん多い所を選ぶと、話した相手の数は何倍になるか（立ち話の輪）"""
ARTICLE = 3701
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


MARKS = (15, 30, 45, 60)
WAYS = {"でたらめ（共通の場）": {}, "3つの中で、まだの人のいちばん多い所": dict(choose="new", look=3, extra=True), "3つの中で、人数のいちばん多い所": dict(choose="big", look=3, extra=True),
        "2つの中で、まだの人のいちばん多い所": dict(choose="new", look=2, extra=True), "5つの中で、まだの人のいちばん多い所": dict(choose="new", look=5, extra=True),
        "全部の中で、まだの人のいちばん多い所": dict(choose="new"), "全部の中で、人数のいちばん多い所": dict(choose="big"),
        "3つの中で、まだの人の割合のいちばん高い所": dict(choose="share", look=3, extra=True), "全部の中で、まだの人の割合のいちばん高い所": dict(choose="share"),
        "人数によらず同じ確率で選ぶ": dict(choose="any")}
BASE, TAG, BIG = list(WAYS)[:3]
SHARE = "全部の中で、まだの人の割合のいちばん高い所"


def three(k=0, **more):
    """でたらめ・名札・人数の多い所の3通りの、会ごとの話した相手の数と倍率"""
    m = {n: mean_met(go(k, **{**more, **WAYS[n]})) for n in (BASE, TAG, BIG)}
    return {"base": float(m[BASE].mean()), "tag": float(m[TAG].mean()), "big": float(m[BIG].mean()), "tag_times": ratio_band(m[TAG], m[BASE])[0], "big_times": ratio_band(m[BIG], m[BASE])[0], "tag_minus_big": float((m[TAG] - m[BIG]).mean())}


def main():
    out = {"field_check": check()}; ways = {}; met = {}
    for n, kw in WAYS.items():
        p = go(marks=MARKS, **kw); d = basic(p); m = met_count(p["together"]); met[n] = {**{t: v.mean(1) for t, v in p["met_mark"].items()}, MINUTES: m.mean(1)}
        d["times"] = list(ratio_band(met[n][MINUTES], met[BASE][MINUTES])); d["diff"] = list(mean_band(met[n][MINUTES] - met[BASE][MINUTES])); d["all39_pct"] = float((m == PEOPLE - 1).mean() * 100)
        d["fewer_parties"] = int((met[n][MINUTES] < met[BASE][MINUTES]).sum()); d["by_minute"] = {str(t): {"met": list(mean_band(v)), "times": list(ratio_band(v, met[BASE][t]))} for t, v in met[n].items()}
        c = p["size_count"].sum(0); d["two_ring_pct"] = float(c[2] * 100 / c[2:].sum()); ways[n] = d
    out["ways"] = ways; out["tag_minus_big"] = list(mean_band(met[TAG][MINUTES] - met[BIG][MINUTES])); out["limit"] = PEOPLE - 1
    re = {str(369300 + k): three(k) for k in REMAKE}; out["remake"] = re; out["remake_span"] = span(list(re.values()))
    out["cases"] = {n: three(**kw) for n, kw in SETTINGS.items() if "choose" not in kw}
    out["by_hand"] = by_hand({"名札・3つ": dict(choose="new", look=3), "人数・3つ": dict(choose="big", look=3), "割合・全部": dict(choose="share")})
    dump(out)
    write_csv(RES / "ways.csv", [dict(way=n, **{q: d[q][0] for q in ("met", "times", "circle", "alone_pct", "speak", "met5")}, all39_pct=d["all39_pct"], two_ring_pct=d["two_ring_pct"]) for n, d in ways.items()])
    write_csv(RES / "cases.csv", [dict(name="主な場", base=ways[BASE]["met"][0], tag=ways[TAG]["met"][0], big=ways[BIG]["met"][0], tag_times=ways[TAG]["times"][0], big_times=ways[BIG]["times"][0], tag_minus_big=out["tag_minus_big"][0])] + [dict(name=n, **d) for n, d in out["cases"].items()] + [dict(name=f"作り直し（種 {n}）", **d) for n, d in re.items()])
    write_csv(DATA / "by_minute.csv", [dict(way=n, minute=int(t), met=v["met"][0], times=v["times"][0]) for n, d in ways.items() for t, v in d["by_minute"].items()])

    # 図1：選び方ごとの3つの値
    names = [BASE, TAG, BIG, "2つの中で、まだの人のいちばん多い所", "5つの中で、まだの人のいちばん多い所", "全部の中で、まだの人のいちばん多い所", "3つの中で、まだの人の割合のいちばん高い所", SHARE]
    look = {BASE: dict(color=BLUE), BIG: dict(facecolor="white", edgecolor=ORANGE, hatch="//"), SHARE: dict(color=BROWN), names[6]: dict(color=BROWN, alpha=.55)}
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 5.2), sharey=True, gridspec_kw=dict(width_ratios=(1.5, 1, 1), wspace=.08)); y = np.arange(len(names))[::-1]
    for z, q, top, lab, nd in ((ax[0], "met", 46, "話した相手（人）", 1), (ax[1], "speak", 39, "1人が話せる時間（分）", 1), (ax[2], "alone_pct", 23, "1人でいる時間（%）", 1)):
        for i, n in zip(y, names):
            t = ways[n][q]; z.barh(i, t[0], .62, **look.get(n, dict(color=ORANGE, alpha=1 if n == TAG else .55))); bar_err(z, i, t, True); z.text(t[2] + top * .012, i, num(t[0], nd), va="center", fontsize=9.5, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        z.set_xlim(0, top); z.set_xlabel(lab)
    ax[0].axvline(PEOPLE - 1, color=INK, ls=":", lw=1.2); ax[0].text(PEOPLE - 1 + .4, len(names) - .42, "上限39人", fontsize=9, va="bottom"); ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=10); ax[0].set_ylim(-.6, len(names) - .1)
    h = [plt.Rectangle((0, 0), 1, 1, **s) for s in (dict(color=BLUE), dict(color=ORANGE), look[BIG], dict(color=BROWN))]
    fig.legend(h, ["でたらめに選ぶ", "まだ話していない人の多い所（薄い色は、目に入る数を変えた例）", "人数の多い所", "まだ話していない人の割合の高い所（薄い色は3つの中から）"], loc="upper center", bbox_to_anchor=(.45, .0), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("まだ話していない人の多い所を選ぶと相手は増え、割合の高い所を全部の中から選ぶと減る（この場）", fontsize=12.5, y=.96)
    save(fig, "a3701_ways.png", SRC + "。会1,000回の平均と幅。どの選び方も、全員がその選び方をした会", y=-.12)

    # 図2：途中の分ごと
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.7)); fig.subplots_adjust(wspace=.24); ts = list(MARKS) + [MINUTES]
    for n, st in ((BASE, dict(color=BLUE, marker="o", label="でたらめに選ぶ")), (TAG, dict(color=ORANGE, marker="o", label="3つの中で、まだの人のいちばん多い所")), (BIG, dict(color=ORANGE, marker="s", mfc="white", ls="--", label="3つの中で、人数のいちばん多い所"))):
        v = ways[n]["by_minute"]; ax.plot(ts, [v[str(t)]["met"][0] for t in ts], **st)
        if n != BASE:
            r = [v[str(t)]["times"][0] for t in ts]; bx.plot(ts, r, **st)
            for t, x in zip(ts, r): bx.text(t, x + (.035 if n == TAG else -.04), num(x, 2), ha="center", va="bottom" if n == TAG else "top", fontsize=9)
    ax.axhline(PEOPLE - 1, color=INK, ls=":", lw=1.2); ax.text(16, PEOPLE - .6, "上限39人", fontsize=9, va="bottom"); ax.set_ylim(0, 43); ax.set_ylabel("そこまでに話した相手（人）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); bx.axhline(1, color=BLUE, lw=1.2); bx.text(88, 1.01, "でたらめに選ぶ会＝1倍", ha="right", va="bottom", fontsize=9, color=BLUE)
    bx.set_ylim(.95, 2.0); bx.set_ylabel("でたらめに選ぶ会の何倍か"); bx.legend(frameon=False, fontsize=9.5, loc="upper right")
    for z in (ax, bx): z.set_xticks(ts); z.set_xlabel("始まってからの分")
    fig.suptitle("何倍かは早いうちほど大きく、15分の1.81倍が90分では1.37倍になる（この場）", fontsize=12.5, y=.97); save(fig, "a3701_by_minute.png", SRC + "。会1,000回の平均。右の縦軸は0から始めていない", y=-.03)

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(9.6, 4.6)); rows = [("主な場", None)] + list(out["cases"].items()); y = np.arange(len(rows))[::-1]
    for i, (n, d) in zip(y, rows):
        a, b = (ways[TAG]["times"][0], ways[BIG]["times"][0]) if d is None else (d["tag_times"], d["big_times"])
        ax.plot([a, b], [i, i], color=GRAY, lw=1, zorder=1); ax.scatter(a, i, s=60, color=ORANGE, zorder=3, label="まだの人のいちばん多い所" if d is None else None); ax.scatter(b, i, s=60, facecolor="white", edgecolor=ORANGE, marker="s", zorder=3, label="人数のいちばん多い所" if d is None else None)
        ax.text(a + .012, i, num(a, 2), va="center", fontsize=9.5); ax.text(b - .012, i, num(b, 2), va="center", ha="right", fontsize=9.5)
    for j, d in enumerate(re.values()): ax.scatter(d["tag_times"], y[0] + .28, s=12, color=GRAY, zorder=2, label="作り直し5通り（まだの人のいちばん多い所）" if j == 0 else None)
    ax.axvline(1, color=BLUE, lw=1.2, label="でたらめに選ぶ会＝1倍"); ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows]); ax.set_ylim(-.6, len(rows) - .4); ax.set_xlim(.97, 1.56); ax.set_xlabel("話した相手の数が、でたらめに選ぶ会の何倍か（3つの中から選ぶ）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.45, -.16), ncol=2); ax.set_title("決まりを1つ変えても、どちらの選び方も1倍を上回る", fontsize=12.5); save(fig, "a3701_cases.png", SRC + "。会1,000回の平均どうしの割り算。横軸は0から始めていない", y=-.2)


if __name__ == "__main__":
    main()
