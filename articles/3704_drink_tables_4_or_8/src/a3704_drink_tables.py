"""3704 飲み物の卓を4つ・8つ置いて同じ卓のまわりでしか輪を作れなくすると、話した相手の数は何%ずつになるか（立ち話の輪）"""
ARTICLE = 3704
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


HOPS = (0., .25, .5, .75, 1.)                       # 輪を抜けた人が、別の卓へ移る割合
MAIN_HOP = .5


def tables(n, hop=MAIN_HOP):
    return dict(tables=n, table_move=hop, extra=True) if n else {}


def three(k=0, **more):
    """卓なし・4つ・8つの、話した相手の数と割合"""
    m = {n: mean_met(go(k, **{**more, **tables(n)})) for n in (0, 4, 8)}; f = {n: mean_met(go(k, **{**more, **tables(n, 1.)})) for n in (4, 8)}
    d = {f"met_{n}": float(x.mean()) for n, x in m.items()} | {f"pct_{n}": ratio_band(m[n], m[0])[0] * 100 for n in (4, 8)}
    return d | {f"pct_{n}_all_hop": ratio_band(f[n], m[0])[0] * 100 for n in (4, 8)}


def main():
    out = {"field_check": check()}; p0 = go(); m0 = mean_met(p0); a0 = p0["alone"].mean(1); base = basic(p0); counts = {"0": base}; hop = {}; keep = {}

    def look(n, h):
        p = go(**tables(n, h)); m = mean_met(p); d = basic(p); d["pct"] = [x * 100 for x in ratio_band(m, m0)]; d["more_parties"] = int((m > m0).sum()); d["alone_diff"] = [x * 100 / MINUTES for x in mean_band(p["alone"].mean(1) - a0)]; d["speak_pct"] = ratio_band(p["speak"].mean(1), p0["speak"].mean(1))[0] * 100
        if h == MAIN_HOP: keep[n] = m
        return d
    for n in (4, 8): hop[str(n)] = {f"{h:g}": look(n, h) for h in HOPS}
    for n in (2, 4, 8, 12): counts[str(n)] = hop[str(n)][f"{MAIN_HOP:g}"] if n in (4, 8) else look(n, MAIN_HOP)
    out["counts"] = counts; out["hop"] = hop; re = {str(369300 + k): three(k) for k in REMAKE}; out["remake"] = re; out["remake_span"] = span(list(re.values())); out["cases"] = {n: three(**kw) for n, kw in SETTINGS.items()}
    out["by_hand"] = by_hand({f"{n}つ・移る割合{h * 100:g}%": dict(tables=n, table_move=h) for n in (4, 8) for h in (0., .5, 1.)}); dump(out)
    write_csv(RES / "table_counts.csv", [dict(tables=int(n), pct=d["pct"][0] if "pct" in d else 100., **{q: d[q][0] for q in ("met", "alone_pct", "circle", "speak", "met5")}) for n, d in counts.items()])
    write_csv(RES / "hop.csv", [dict(tables=int(n), hop=float(h), pct=d["pct"][0], low=d["pct"][1], high=d["pct"][2], **{q: d[q][0] for q in ("met", "alone_pct", "circle", "speak", "met5")}) for n, x in hop.items() for h, d in x.items()])
    write_csv(RES / "cases.csv", [dict(name="主な場", met_0=base["met"][0], **{f"met_{n}": hop[str(n)]["0.5"]["met"][0] for n in (4, 8)}, **{f"pct_{n}": hop[str(n)]["0.5"]["pct"][0] for n in (4, 8)}, **{f"pct_{n}_all_hop": hop[str(n)]["1"]["pct"][0] for n in (4, 8)})] + [dict(name=n, **d) for n, d in out["cases"].items()] + [dict(name=f"作り直し（種 {n}）", **d) for n, d in re.items()])
    write_csv(DATA / "parties.csv", [dict(party=i + 1, none=float(m0[i]), four=float(keep[4][i]), eight=float(keep[8][i])) for i in range(RUNS)])
    ST = {4: dict(facecolor=GREEN, edgecolor=GREEN), 8: dict(facecolor="white", edgecolor=GREEN, lw=1.6)}

    # 図1：別の卓へ移る割合
    fig, ax = plt.subplots(figsize=(9.2, 5)); xs = [h * 100 for h in HOPS]; ax.axhline(100, color=BLUE, lw=1.3, label="卓を置かない会＝100%"); ax.axvline(50, color=GRAY, lw=.9, ls=":", zorder=0); ax.text(50.8, 4, "主な場", fontsize=9.5, color=INK)
    for n, mk, up in ((4, "o", 1), (8, "s", -1)):
        y = [hop[str(n)][f"{h:g}"]["pct"][0] for h in HOPS]; ax.plot(xs, y, color=GREEN, marker=mk, ls="-" if n == 4 else "--", mfc=GREEN if n == 4 else "white", ms=7, label=f"卓{n}つ")
        for x, v in zip(xs, y):
            over = up > 0 and not 95 < v < 100; ax.text(x, v + (3 if over else -3.2), num(v) + "%", ha="center", va="bottom" if over else "top", fontsize=9.5, color=BROWN if v > 100 else INK)
    ax.set_ylim(0, 116); ax.set_xlim(-7, 106); ax.set_xticks(xs); ax.set_xlabel("輪を抜けた人が、別の卓へ移る割合（%）"); ax.set_ylabel("話した相手の数（卓を置かない会の何%か）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("卓で減る分は、別の卓へ移る割合で大きく動く（この場）", fontsize=12.5); save(fig, "a3704_hop.png", SRC + "。会1,000回の平均どうしの割り算", y=-.03)

    # 図2：卓の数と4つの値
    fig, ax = plt.subplots(1, 4, figsize=(13, 4.2)); fig.subplots_adjust(wspace=.32); ns = list(counts); x = np.arange(len(ns))
    for z, q, top, lab in ((ax[0], "met", 31, "話した相手（人）"), (ax[1], "alone_pct", 19, "1人でいる時間（%）"), (ax[2], "circle", 3.9, "輪の人数の平均（人）"), (ax[3], "speak", 30, "1人が話せる時間（分）")):
        for i, n in enumerate(ns):
            t = counts[n][q]; z.bar(i, t[0], .66, **(dict(color=BLUE) if n == "0" else ST.get(int(n), dict(color=GREEN, alpha=.4)))); bar_err(z, i, t); z.text(i, t[2] + top * .012, num(t[0], 2 if q == "circle" else 1), ha="center", va="bottom", fontsize=9)
        z.set_xticks(x); z.set_xticklabels(["なし" if n == "0" else n if n == "12" else f"{n}つ" for n in ns]); z.set_ylim(0, top); z.set_ylabel(lab); z.set_xlabel("飲み物の卓")
    fig.legend([plt.Rectangle((0, 0), 1, 1, **s) for s in (dict(color=BLUE), ST[4], ST[8], dict(color=GREEN, alpha=.4))], ["卓を置かない", "4つ", "8つ", "2つ・12"], loc="upper center", bbox_to_anchor=(.5, -.02), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("話した相手は減っても、1人でいる時間はほとんど動かない（この場・別の卓へ移る割合50%）", fontsize=12.5, y=.98); save(fig, "a3704_four_values.png", SRC + "。会1,000回の平均と幅", y=-.13)

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(9.6, 5)); rows = [("主な場", {f"pct_{n}": hop[str(n)]["0.5"]["pct"][0] for n in (4, 8)})] + list(out["cases"].items()); y = np.arange(len(rows))[::-1]
    for i, (n, d) in zip(y, rows):
        for k, off in ((4, .19), (8, -.19)): v = d[f"pct_{k}"]; ax.barh(i + off, v, .34, **ST[k]); ax.text(v - 2, i + off, num(v) + "%", va="center", ha="right", fontsize=9.5, color="white" if k == 4 else INK)
    for d in re.values():
        for k, off in ((4, .19), (8, -.19)): ax.scatter(d[f"pct_{k}"], y[0] + off, s=10, color=GRAY, zorder=4)
    ax.axvline(100, color=BLUE, lw=1.3); ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows]); ax.set_xlim(0, 112); ax.set_xlabel("話した相手の数（同じ決まりで卓を置かない会の何%か）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, **ST[4]), plt.Rectangle((0, 0), 1, 1, **ST[8]), plt.Line2D([], [], color=BLUE, lw=1.3), plt.Line2D([], [], marker="o", ls="", ms=3.5, color=GRAY)], ["卓4つ", "卓8つ", "卓を置かない会＝100%", "作り直し5通り"], frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=4); ax.set_title("移る割合50%のままなら、決まりを1つ変えても、どちらも100%に届かない", fontsize=12.5); save(fig, "a3704_cases.png", SRC + "。会1,000回の平均どうしの割り算", y=-.13)


if __name__ == "__main__":
    main()
