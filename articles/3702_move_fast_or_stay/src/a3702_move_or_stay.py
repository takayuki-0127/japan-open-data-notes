"""3702 自分だけ3倍早く輪を移るのと、同じ輪から動かないのとで、会いたい1人と同じ輪に入れる割合は何ポイント違うか（立ち話の輪）"""
ARTICLE = 3702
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
SPEED = {"動かない（0%）": 0.0, "半分（4%）": .04, "ふつう（8%）": LEAVE, "2倍（16%）": .16, "3倍（24%）": .24, "6倍（48%）": .48, "12倍（96%）": .96}
STAY, SAME, FAST = "動かない（0%）", "ふつう（8%）", "3倍（24%）"
OTHERS = PEOPLE - 1


def me(x):
    """1人目（自分）だけ、輪を抜ける割合を変える。ほかの39人は共通の場のまま"""
    return np.r_[x, np.full(OTHERS, LEAVE)]


def meet(k=0, x=LEAVE, **more):
    """自分の、会ごとの「同じ輪に入れた相手の割合」（%。相手になりうる39人の平均）と、会の記録"""
    p = go(k, leave=me(x), **more); return met_count(p["together"])[:, 0] * 100 / OTHERS, p


def pair(k=0, **more):
    a, p = meet(k, SPEED[FAST], **more); b, q = meet(k, SPEED[STAY], **more)
    return {"fast": float(a.mean()), "stay": float(b.mean()), "gap": float((a - b).mean()), "fast_alone": float(p["alone"][:, 0].mean() * 100 / MINUTES), "stay_alone": float(q["alone"][:, 0].mean() * 100 / MINUTES)}


def main():
    out = {"field_check": check()}; v = {}; sp = {}
    for n, x in SPEED.items():
        v[n], p = meet(x=x, marks=MARKS)
        sp[n] = {"leave": x, "pct": list(mean_band(v[n])), "alone_pct": list(mean_band(p["alone"][:, 0] * 100 / MINUTES)), "moves": list(mean_band(p["moves"][:, 0])), "speak": list(mean_band(p["speak"][:, 0])), "met5": list(mean_band(met_count(p["together"], None, 5)[:, 0])),
                 "one_target_pct": float((p["together"][:, 0, 1] > 0).mean() * 100), "others_met": float(met_count(p["together"])[:, 1:].mean()), "by_minute": {**{str(t): float(m[:, 0].mean() * 100 / OTHERS) for t, m in p["met_mark"].items()}, str(MINUTES): float(v[n].mean())}}
    out["speeds"] = sp; d = v[FAST] - v[STAY]
    out["gap"] = {"fast_stay": list(mean_band(d)), "fast_same": list(mean_band(v[FAST] - v[SAME])), "same_stay": list(mean_band(v[SAME] - v[STAY])), "stay_more": int((d < 0).sum()), "equal": int((d == 0).sum()), "q10_q90": [float(q_inv(d, .1)), float(q_inv(d, .9))]}
    re = {str(369300 + k): pair(k) for k in REMAKE}; out["remake"] = re; out["remake_span"] = span(list(re.values())); out["cases"] = {n: pair(**kw) for n, kw in SETTINGS.items()}
    out["by_hand"] = by_hand({"3倍": dict(leave=me(.24)), "動かない": dict(leave=me(0.0))}); dump(out)
    write_csv(RES / "speeds.csv", [dict(speed=n, leave=d_["leave"], pct=d_["pct"][0], alone_pct=d_["alone_pct"][0], moves=d_["moves"][0], speak=d_["speak"][0], met5=d_["met5"][0], one_target_pct=d_["one_target_pct"]) for n, d_ in sp.items()])
    write_csv(RES / "cases.csv", [dict(name="主な場", fast=sp[FAST]["pct"][0], stay=sp[STAY]["pct"][0], gap=out["gap"]["fast_stay"][0], fast_alone=sp[FAST]["alone_pct"][0], stay_alone=sp[STAY]["alone_pct"][0])] + [dict(name=n, **x) for n, x in out["cases"].items()] + [dict(name=f"作り直し（種 {n}）", **x) for n, x in re.items()])
    write_csv(DATA / "parties.csv", [dict(party=i + 1, stay=float(v[STAY][i]), same=float(v[SAME][i]), fast=float(v[FAST][i])) for i in range(RUNS)])
    write_csv(DATA / "by_minute.csv", [dict(speed=n, minute=int(t), pct=x) for n, d_ in sp.items() for t, x in d_["by_minute"].items()])

    # 図1：3つの動き方の、会える割合と1人でいる時間
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True); fig.subplots_adjust(wspace=.06); names = list(SPEED); y = np.arange(len(names))[::-1]
    for z, q, top, lab in ((ax, "pct", 108, "会いたい1人と同じ輪に入れる割合（%）"), (bx, "alone_pct", 74, "自分が1人でいる時間（%）")):
        for i, n in zip(y, names):
            st = {STAY: dict(facecolor="white", edgecolor=ORANGE, lw=1.6), SAME: dict(color=BLUE), FAST: dict(color=ORANGE)}.get(n, dict(color=ORANGE, alpha=.4)); t = sp[n][q]; z.barh(i, t[0], .62, **st); bar_err(z, i, t, True); z.text(t[2] + top * .012, i, num(t[0]), va="center", fontsize=9.5)
        z.set_xlim(0, top); z.set_xlabel(lab)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_ylabel("自分が輪を抜ける割合（1分あたり）")
    fig.legend([plt.Rectangle((0, 0), 1, 1, **s) for s in (dict(facecolor="white", edgecolor=ORANGE, lw=1.6), dict(color=BLUE), dict(color=ORANGE), dict(color=ORANGE, alpha=.4))], ["同じ輪から動かない", "ふつうに動く", "3倍早く移る", "ほかの早さ"], loc="upper center", bbox_to_anchor=(.5, .0), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("早く移るほど会える割合は上がり、1人でいる時間も延びる（この場）", fontsize=12.5, y=.96); save(fig, "a3702_speeds.png", SRC + "。会1,000回の平均と幅。自分だけが早さを変え、ほかの39人は8%のまま", y=-.09)

    # 図2：会ごとの差
    fig, ax = plt.subplots(figsize=(9.2, 4.5)); step = 100 / OTHERS; j = np.rint(d / step).astype(int); xs = np.arange(j.min(), j.max() + 1); c = np.bincount(j - j.min(), minlength=len(xs))
    ax.bar(xs * step, c, step * .86, color=[BROWN if x < 0 else LIGHT for x in xs]); m = out["gap"]["fast_stay"][0]; ax.axvline(m, color=INK, lw=1.3); ax.text(m + .8, c.max() * 1.05, f"平均{num(m)}ポイント", fontsize=10, va="bottom"); ax.axvline(0, ymax=.8, color=INK, lw=.8, ls=":"); ax.set_ylim(0, c.max() * 1.18)
    ax.set_xlabel("会える割合の差（3倍早く移る − 動かない、ポイント）"); ax.set_ylabel("会の数（回）"); ax.set_title(f"会ごとに見ると、動かないほうが多く会えた会も1,000回のうち{out['gap']['stay_more']}回ある（この場）", fontsize=12.5)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=LIGHT), plt.Rectangle((0, 0), 1, 1, color=BROWN)], ["3倍早く移るほうが多いか、同じ", "動かないほうが多い"], frameon=False, fontsize=9.5, loc="upper left"); save(fig, "a3702_by_party.png", SRC + "。同じ番号の会どうしの差、1,000回", y=-.03)

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(9.8, 4.8)); rows = [("主な場", dict(fast=sp[FAST]["pct"][0], stay=sp[STAY]["pct"][0], gap=m))] + list(out["cases"].items()); y = np.arange(len(rows))[::-1]
    for i, (n, x) in zip(y, rows):
        ax.plot([x["stay"], x["fast"]], [i, i], color=GRAY, lw=1.2, zorder=1); ax.scatter(x["stay"], i, s=62, facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=3, label="同じ輪から動かない" if i == y[0] else None); ax.scatter(x["fast"], i, s=62, color=ORANGE, zorder=3, label="3倍早く移る" if i == y[0] else None)
        ax.text(x["stay"] - 1.6, i, num(x["stay"]), ha="right", va="center", fontsize=9.5); ax.text(x["fast"] + 1.6, i, num(x["fast"]), va="center", fontsize=9.5); ax.text((x["stay"] + x["fast"]) / 2, i + .12, f"{num(x['gap'])}ポイント", ha="center", va="bottom", fontsize=9)
    for a, x in enumerate(re.values()):
        for q in ("stay", "fast"): ax.scatter(x[q], y[0] + .3, s=12, color=GRAY, zorder=2, label="作り直し5通り" if (a, q) == (0, "stay") else None)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows]); ax.set_xlim(0, 100); ax.set_ylim(-.6, len(rows) - .35); ax.set_xlabel("会いたい1人と同じ輪に入れる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("決まりを1つ変えても、3倍早く移るほうが高い", fontsize=12.5); save(fig, "a3702_cases.png", SRC + "。会1,000回の平均", y=-.03)


if __name__ == "__main__":
    main()
