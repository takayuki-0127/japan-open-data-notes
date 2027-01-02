"""4001 5回の朝の声の場所を、20m・40m・60m以内でつないで1羽と数えると、10羽は何羽に見えるか"""
import csv, json
from common import *

r4 = lambda v: round_half_up(v, 4)
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"


def rng_of(k=0):
    """k=0 は主な値（種＝記事の番号）、1〜5 は作り直し、6 は置き方を変えた値、7〜9 は足した確かめ（番号×10＋k）"""
    return np.random.default_rng(NO if k == 0 else NO * 10 + k)


def ms(x, k=1.0):
    """平均と、±1.96×標準誤差の下・上"""
    x = np.asarray(x, float) * k; h = 1.96 * x.std(ddof=1) / len(x) ** .5
    return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def dump(obj):
    got = rounded(field_check())
    obj = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


NO = 4001
LS = (20, 40, 60)
SRC = f"出典：作成者が置いた架空の林と鳥（記事{NO}、乱数の種 {NO}）"


def homes(rng, R, n, side, apart):
    """居場所。apart m 以上離す時は、近すぎる所を引き直す"""
    if not apart: return side * rng.random((R, n, 2))
    o = np.empty((R, n, 2))
    for i in range(R):
        while True:
            q = []; tries = 0
            while len(q) < n and tries < 3000:
                p = side * rng.random(2); tries += 1
                if all((p[0] - z[0]) ** 2 + (p[1] - z[1]) ** 2 >= apart * apart for z in q): q.append(p)
            if len(q) == n: break
        o[i] = q
    return o


def marks(rng, R, n=10, m=5, sd=20., side=400., apart=0.):
    """地図の点（回×鳥×朝×縦横）"""
    return homes(rng, R, n, side, apart)[:, :, None] + sd * rng.standard_normal((R, n, m, 2))


def judge(P, line):
    """見える羽数・割れた鳥・ほかの鳥とつながった鳥・過不足なくまとまった鳥・いちばん大きいまとまりの点の数"""
    R, n, m, _ = P.shape; lab = link(P.reshape(R, n * m, 2), line); L = lab.reshape(R, n, m)
    split = (L != L[:, :, :1]).any(2); who = np.zeros((R, n * m), int)
    for b in range(n):
        z = np.zeros((R, n * m), int); np.put_along_axis(z, L[:, b], 1, 1); who += z
    mixed = np.take_along_axis(who, lab, 1).reshape(R, n, m).max(2) > 1
    size = (lab[:, :, None] == lab[:, None, :]).sum(2).max(1)
    return groups(lab), split, mixed, ~split & ~mixed, size


def run(rng, R, lines, **kw):
    z = [[judge(P, l) for l in lines] for i in range(0, R, 1000) for P in [marks(rng, min(1000, R - i), **kw)]]
    return [tuple(np.concatenate([b[j][q] for b in z]) for q in range(5)) for j in range(len(lines))]


def table(v):
    g, s, x, w, big = v; ten = g == 10
    return {"groups": ms(g), "p10_p90": [int(q) for q in np.quantile(g, (.1, .9), method="inverted_cdf")], "split_pct": ms(s.mean(1), 100), "mixed_pct": ms(x.mean(1), 100),
            "split_and_mixed_pct": r4(100 * (s & x).mean()), "whole_pct": ms(w.mean(1), 100), "just10_pct": r4(100 * ten.mean()),
            "just10_whole_birds": ms(w[ten].sum(1)) if ten.sum() > 1 else None, "just10_all_whole_runs": int((w[ten].sum(1) == 10).sum()), "just10_runs": int(ten.sum()), "biggest_points": ms(big)}


def by_hand(P, line):
    """別の作り：1組ずつ距離を見て、つながった点の親をそろえる"""
    up = list(range(len(P)))
    def top(i):
        while up[i] != i: i = up[i]
        return i
    for i in range(len(P)):
        for j in range(i):
            if (P[i][0] - P[j][0]) ** 2 + (P[i][1] - P[j][1]) ** 2 <= line * line: up[top(i)] = top(j)
    return len({top(i) for i in range(len(P))})


def main():
    a = run(rng_of(), 10000, LS); T = {l: table(v) for l, v in zip(LS, a)}
    re = np.array([[v[0].mean() for v in run(rng_of(k), 10000, LS)] for k in range(1, 6)])
    for j, l in enumerate(LS): T[l]["redo"] = [r4(re[:, j].min()), r4(re[:, j].max())]
    r = rng_of(6); few = {l: [r4(v[0].mean()), r4(100 * v[3].mean())] for L in [(30, 35, 37, 40, 45, 50, 80)] for l, v in zip(L, run(r, 4000, L))}; var = {}
    for nm, kw in (("声の場所の散らばり10m", dict(sd=10.)), ("声の場所の散らばり30m", dict(sd=30.)), ("鳥どうしが80m以上離れる", dict(apart=80.)), ("朝3回", dict(m=3)), ("朝10回", dict(m=10)),
                   ("林200m四方", dict(side=200.)), ("林800m四方", dict(side=800.)), ("5羽", dict(n=5)), ("20羽", dict(n=20))):
        var[nm] = [r4(v[0].mean()) for v in run(r, 1000 if nm in ("20羽", "朝10回") else 3000, LS, **kw)]
    r = rng_of(7); L = tuple(range(10, 101, 5)); scan = {}
    for sd in (10, 20, 30):
        v = run(r, 3000, L, sd=float(sd)); scan[sd] = {l: [r4(q[0].mean()), r4(100 * q[1].mean()), r4(100 * q[2].mean()), r4(100 * q[3].mean())] for l, q in zip(L, v)}
    t37 = table(run(rng_of(8), 10000, (37,))[0])
    best = {sd: {"whole_best_line": max(d, key=lambda l: d[l][3]), "whole_best_pct": max(q[3] for q in d.values()), "count_nearest10_line": min(d, key=lambda l: abs(d[l][0] - 10))} for sd, d in scan.items()}
    P = marks(rng_of(9), 200); same = all(by_hand(P[i].reshape(-1, 2).tolist(), l) == g for l in LS for i, g in enumerate(judge(P, l)[0]))
    dump({"main": T, "line37": t37, "other_lines_groups_whole": few, "variants_20_40_60": var, "scan_groups_split_mixed_whole": scan, "scan_best": best, "by_hand_200_runs_equal": bool(same)})
    write_csv(RES / "by_line.csv", ["つなぐ線（m）", "見える羽数", "羽数の幅の下", "羽数の幅の上", "作り直しの小さい値", "作り直しの大きい値", "割れた鳥（%）", "ほかの鳥とつながった鳥（%）", "過不足なくまとまった鳥（%）", "ちょうど10羽と出た回（%）"],
              [[l, *v["groups"], *v.get("redo", ["", ""]), v["split_pct"][0], v["mixed_pct"][0], v["whole_pct"][0], v["just10_pct"]] for l, v in sorted({**T, 37: t37}.items())])
    write_csv(RES / "variants.csv", ["変えた決まり", "20m（羽）", "40m（羽）", "60m（羽）"], [[k, *v] for k, v in var.items()])
    write_csv(DATA / "scan.csv", ["声の場所の散らばり（m）", "つなぐ線（m）", "見える羽数", "割れた鳥（%）", "つながった鳥（%）", "過不足なくまとまった鳥（%）"], [[sd, l, *q] for sd, d in scan.items() for l, q in d.items()])
    write_csv(DATA / "first_500_runs.csv", ["回"] + [f"{l}mの羽数" for l in LS], [[i + 1] + [int(v[0][i]) for v in a] for i in range(500)])

    # 図1：地図。3つの線の羽数が平均にいちばん近い回
    G = np.stack([v[0] for v in a], 1)[:1000]; i = int((np.abs(G - G.mean(0)) / G.std(0)).max(1).argmin())
    P = marks(rng_of(), 1000)[i]; fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.9)); q = P.reshape(-1, 2)
    for ax, l in zip(axs, LS):
        g, s, x, w, _ = judge(P[None], l)
        for u in range(50):
            for v in range(u):
                if ((q[u] - q[v]) ** 2).sum() <= l * l: ax.plot(*zip(q[u], q[v]), color=INK, lw=.7, alpha=.45, zorder=1)
        for b in range(10): ax.scatter(*P[b].T, s=26, color=BROWN if x[0, b] else BLUE if w[0, b] else GRAY, zorder=2)
        ax.set_title(f"線{l}m：{int(g[0])}羽に見える"); ax.set_aspect("equal"); ax.set_xlim(-60, 460); ax.set_ylim(-60, 460); ax.set_xlabel("横（m）")
        ax.add_patch(plt.Rectangle((0, 0), 400, 400, fill=False, ec=LIGHT, lw=1.2, zorder=0))
    axs[0].set_ylabel("縦（m）")
    for c, n in ((BLUE, "5点が過不足なく1つになった鳥"), (GRAY, "2つ以上に割れただけの鳥"), (BROWN, "ほかの鳥とつながった鳥")): axs[1].scatter([], [], color=c, label=n)
    fig.tight_layout(); fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.05))
    save(fig, f"a{NO}_map.png", SRC + f"。10羽×5朝。始めの1,000回のうち、3つの線の羽数が平均にいちばん近い回（{i + 1}回目）", y=-.07)

    # 図2：線を広げた時の羽数と中身
    d = scan[20]; fig, axs = plt.subplots(1, 2, figsize=(12, 4.7)); ax = axs[0]
    ax.plot(L, [d[l][0] for l in L], color=BLUE, marker="o", lw=2.4); ax.axhline(10, color=INK, ls=":", lw=1.3); ax.text(99, 11, "本当の羽数（10羽）", ha="right")
    for l in LS: ax.annotate(f"{l}m：{t1(T[l]['groups'][0])}羽", (l, d[l][0]), xytext=(l + 3, d[l][0] + (2 if l == 60 else 4.5)), arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_ylim(0, 50); ax.set_xlabel("つなぐ線（m）"); ax.set_ylabel("見える羽数（平均）"); ax.set_title("線を広げるほど、少ない羽数に見える"); ax = axs[1]
    for j, c, n in ((1, GRAY, "2つ以上に割れた鳥"), (2, BROWN, "ほかの鳥とつながった鳥"), (3, BLUE, "過不足なく1つになった鳥")): ax.plot(L, [d[l][j] for l in L], color=c, marker="o", lw=2.4, label=n)
    ax.axvline(37, color=INK, ls=":", lw=1.3); ax.text(38, 101, "37m：羽数の平均は約10羽", fontsize=9.5); ax.set_ylim(0, 106); ax.set_xlabel("つなぐ線（m）"); ax.set_ylabel("10羽のうちの割合（%）"); ax.legend(frameon=False, loc="center right", fontsize=10)
    ax.set_title("羽数が合う線でも、中身は合わない"); fig.tight_layout(); save(fig, f"a{NO}_by_line.png", SRC.replace(f"種 {NO}", f"種 {NO}7") + "。3,000回の平均。割れて、つながった鳥は両方に入る")

    # 図3：決まりを変えた時
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.8), sharey=True); nm = ["もと（散らばり20m・400m四方）"] + list(var)
    for j, (ax, l) in enumerate(zip(axs, LS)):
        v = [T[l]["groups"][0]] + [q[j] for q in var.values()]; ax.barh(range(len(v)), v, .62, color=[BLUE] + [GRAY] * 9)
        for i, u in enumerate(v): ax.text(u + .6, i, t1(u), va="center", fontsize=10, zorder=5, bbox=dict(fc="white", ec="none", pad=.6))
        ax.axvline(10, color=INK, ls=":", lw=1.2); ax.set_xlim(0, 54); ax.set_title(f"線{l}m"); ax.set_xlabel("見える羽数（平均）")
    axs[0].set_yticks(range(len(nm))); axs[0].set_yticklabels(nm); axs[0].invert_yaxis(); fig.tight_layout()
    save(fig, f"a{NO}_variants.png", SRC.replace(f"種 {NO}", f"種 {NO}・{NO}6") + "。点線は10羽。5羽と20羽の行は、本当の羽数が5羽と20羽")


if __name__ == "__main__":
    main()
