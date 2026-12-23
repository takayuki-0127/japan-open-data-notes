"""3381 20場面をでたらめな順に撮ると、出番が3回・7回・12回の人のうち、間に入る待ちがいちばん多いのはどの人で、平均何回なのか？（撮影の順番）

答えは式で決まる。でたらめな順を20万通り作って式と照らし、1回の撮影でだれがいちばん待つか、入れかえで決めた順ではどうかを数える。
"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の出番の表（乱数の種 3381）"
REMAKES = (338101, 338102, 338103, 338104, 338105)


def r4(v, nd=4):
    """四捨五入。並びなら1つずつ"""
    return [r4(z, nd) for z in v] if isinstance(v, (list, tuple, np.ndarray)) else round_half_up(v, nd)


def g(*s): return np.random.default_rng(list(s))


def pct(cond): return r4(float(100 * np.mean(cond)))


def span(v): return [min(v), max(v)]


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["/".join(map(str, v)) if isinstance(v, list) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spread(k, n, reps, rng):
    """n 場面のうち k 場面をでたらめに選び、待つ回を reps 通り数える"""
    s = np.sort(np.argsort(rng.random((reps, n)), 1)[:, :k], 1); return s[:, -1] - s[:, 0] + 1 - k


def three(v):
    """3回・7回・12回の人のうち、いちばん待つ人の割合%（同じ回数なら分け合う）"""
    t = np.stack([v[3], v[7], v[12]]); top = t == t.max(0); return r4([float(x) for x in 100 * (top / top.sum(0)).mean(1)])


def drawn(seed):
    rng = g(3381, seed, 1); return {k: spread(k, SCENES, 200000, rng) for k in (3, 5, 6, 7, 12)}


def by_count(W, k, least=30):
    """出番の数ごとの、1人の待つ回の平均と幅（1つの表を1つの単位にする）。人が least 人より少ない出番の数は出さない"""
    rows = []
    for q in range(1, 20):
        a = k == q
        if a.sum() >= least:
            rows.append((q, int(a.sum()), r4(ratio_band((W * a).sum(0), a.sum(0)))))
    return rows


def most(rows):
    """待つ回の平均がいちばん多い出番の数"""
    return max(rows, key=lambda r: r[2][0])[0]


def main():
    out = {"field_check": checked()}
    out["formula"] = {str(k): r4(float(random_wait(k))) for k in range(1, 21)}
    lens = []
    for n in (10, 15, 20, 30, 40, 60):
        f = random_wait(np.arange(1, n + 1), n); top = float(f.max())
        lens.append({"scenes": n, **{"wait_%d" % k: r4(float(random_wait(k, n))) if k <= n else "" for k in (3, 7, 12)},
                     "most_waiting_counts": [int(z) + 1 for z in np.flatnonzero(np.isclose(f, top))], "most_wait": r4(top)})
    out["by_scenes"] = lens; write(RES / "by_scenes.csv", lens)

    v = drawn(FIELD_SEED)
    out["counted"] = {str(k): {"mean": r4(mean_band(x)), "p10_50_90": [int(q_inv(x, q)) for q in (.1, .5, .9)], "zero_pct": pct(x == 0)} for k, x in v.items()}
    out["one_shoot"] = {"most_waiting_share_pct_3_7_12": three(v), "three_over_seven_pct": pct(v[3] > v[7]), "three_equal_seven_pct": pct(v[3] == v[7])}
    out["counted_other_scenes"] = {str(n): {str(k): r4(mean_band(spread(k, n, 100000, g(3381, FIELD_SEED, 2, n, k)))) for k in (3, 7, 12) if k <= n} for n in (10, 60)}
    line = [{"appearances": k, "formula": out["formula"][str(k)], "counted": r4(mean_band(v[k] if k in v else spread(k, SCENES, 200000, g(3381, FIELD_SEED, 3, k))))} for k in range(1, 21)]
    write(DATA / "wait_by_appearances.csv", line)

    M = make_field(); P, w = base_orders(M); k = counts(M); sw = by_count(person_wait(take(M, P)), k); st = dict((q, b) for q, _, b in by_count(person_wait(M), k))
    rows = [{"appearances": q, "people": m, "formula": r4(float(random_wait(q))), "story": st[q], "swapped": b} for q, m, b in sw]
    out["by_order"] = rows; out["swapped_most_waiting_count"] = most(sw); write(RES / "by_order.csv", rows)

    redo = []; six = []
    for sd in REMAKES:
        u = drawn(sd); six.append(u[6]); X = make_field(sd); O, _ = base_orders(X, sd); b = by_count(person_wait(take(X, O)), counts(X))
        redo.append({"seed": sd, **{"mean_%d" % q: r4(float(u[q].mean())) for q in (3, 7, 12)}, **dict(zip(("share_3", "share_7", "share_12"), three(u))),
                     "swapped_most": most(b), "swapped_most_wait": max(z[2][0] for z in b)})
    out["remake"] = {"rows": redo, "span": {q: span([r[q] for r in redo]) for q in redo[0] if q != "seed"}}
    # 6回だけ、式の10回が幅のすぐ外に出たので、別の種の5通り（20万通りずつ）で偶然かを見る
    out["six_other_seeds"] = {"rows": [{"seed": sd, "mean": r4(mean_band(x))} for sd, x in zip(REMAKES, six)], "all_five": r4(mean_band(np.concatenate(six)))}
    dump(out, "a3381_main.json")

    # 図1：出番の数と待つ回（式と数えた値）
    fig, ax = plt.subplots(figsize=(8, 4.3)); x = np.arange(1, 21)
    ax.plot(x, [r["formula"] for r in line], color=GRAY, lw=2.2, label="式：（出番−1）×（20−出番）÷（出番＋1）")
    ax.plot(x, [r["counted"][0] for r in line], "o", color=ORANGE, ms=5, label="でたらめな順20万通りで数えた平均")
    for q, dx, dy in ((3, -.35, .45), (7, .9, .45), (12, 1.0, .35)):
        z = out["formula"][str(q)]; ax.plot([q], [z], "o", ms=12, mfc="none", mec=INK, mew=1.3); ax.text(q + dx, z + dy, f"{q}回：{z:g}回", ha="right" if q == 3 else "left", fontsize=10)
    ax.set_xticks(x); ax.set_ylim(0, 12.8); ax.set_xlabel("その人の出番の数（20場面のうち）"); ax.set_ylabel("待つ回の平均"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("でたらめな順では、3人のうち7回の人がいちばん待つ（20場面）", fontsize=12)
    save(fig, "a3381_by_appearances.png", "出典：作成者が置いた架空の撮影の順（乱数の種 3381）")

    # 図2：場面の数で答えが変わる
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4), gridspec_kw={"wspace": .24})
    for ax, n in zip(axes, (10, 20, 60)):
        ks = [q for q in (3, 7, 12) if q <= n]; z = [float(random_wait(q, n)) for q in ks]; top = max(z)
        ax.bar(range(len(ks)), z, color=ORANGE, width=.6)
        for i, q in enumerate(z): ax.text(i, q + top * .02, f"{r4(q):g}回", ha="center", fontsize=9, fontweight="bold" if q == top else "normal")
        if len(ks) < 3: ax.text(2, top * .04, "12回は\n置けない", ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["3回", "7回", "12回"]); ax.set_xlim(-.6, 2.6); ax.set_ylim(0, top * 1.16); ax.set_title(f"{n}場面：{ks[int(np.argmax(z))]}回の人が最多", fontsize=11.5); ax.set_xlabel("その人の出番の数")
    axes[0].set_ylabel("待つ回の平均（式）"); fig.suptitle("でたらめな順でいちばん待つ人は、場面の数で入れかわる", y=1.03, fontsize=12.5)
    save(fig, "a3381_by_scenes.png", "出典：作成者が置いた架空の撮影。値は式：（出番−1）×（場面の数−出番）÷（出番＋1）。縦の目もりは図ごとに違う", y=-.06)

    # 図3：決め方を変えると、いちばん待つ出番の数が動く
    fig, ax = plt.subplots(figsize=(8, 4.3)); x = [r["appearances"] for r in rows]; b = np.array([r["swapped"] for r in rows])
    ax.plot(x, [r["formula"] for r in rows], "o--", color=ORANGE, lw=1.6, ms=5, label="でたらめな順（式）"); ax.plot(x, b[:, 0], "s-", color=BLUE, lw=1.8, ms=5, label="入れかえで決めた順"); ax.vlines(x, b[:, 1], b[:, 2], color=INK, lw=1.2, zorder=5)
    ax.set_xticks(x); ax.set_ylim(0, 12.5); ax.set_xlabel("その人の出番の数（20場面のうち）"); ax.set_ylabel("1人の待つ回の平均"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("いちばん待つ出番の数は、でたらめな順で5〜6回、入れかえで決めた順で10〜12回あたり", fontsize=11)
    save(fig, "a3381_by_order.png", SRC + "。1,000の表の平均。縦の細い線は95%の幅。30人より少ない出番の数は除いた")


if __name__ == "__main__":
    main()
