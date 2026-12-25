"""3629 違う傘を持ち帰った人どうしをたどると、2人の入れかわりで済む組は何%で、3人以上の輪に入る人は何%いるのか？（傘の取り違え）

取った傘の持ち主へ順にたどって輪に分け、組の数と人の数の2通りで割る。
この記事だけの乱数は使わない（場の乱数の種は3621）。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3629）。乱数の種 3621"
REMAKE = [362101, 362102, 362103, 362104, 362105]      # 場を作り直す種

def rnd(no, k, shape):
    """この場面で引く0〜1の乱数"""
    return np.random.default_rng([no, k]).random(shape)


def ways(d):
    """決まりを1つだけ変えた置き方（見た目の番号の表と、帰り方の変え方）"""
    g = kinds_even(d)
    return {"主な場": (g, {}), "取り違え2%": (g, {"slip": .02}), "取り違え10%": (g, {"slip": .10}),
            "見た目5種類": (kinds_even(d, 5), {}), "見た目20種類": (kinds_even(d, 20), {}),
            "似た傘1本につき2%で間違える": (g, {"per_similar": .02}), "いちばん近い似た傘を取る": (g, {"nearest": True}),
            "自分の傘がない人の半分は受付へ言う": (g, {"tell": rnd(3621, 9, g.shape) < .5})}


def by_hand(d, group, r, slip=SLIP, stays=None):
    """別の作り：1回分を、残った傘の一覧から1本ずつ除いてたどる（照らし合わせ用）"""
    n = group.shape[1]; left = list(range(n)); took = [-1] * n
    for i in (int(v) for v in d["order"][r]):
        if stays is not None and stays[r, i]:
            continue
        like = [j for j in left if j != i and group[r, j] == group[r, i]]
        if i in left and (not like or d["slip"][r, i] >= slip):
            took[i] = i
        elif like:
            took[i] = like[int(d["pick"][r, i] * len(like))]
        if took[i] >= 0:
            left.remove(took[i])
    return took


def table(folder, name, rows):
    """割合と幅の3つ組は、値・幅の下・幅の上の3列に分けて書く"""
    flat = []
    for r in rows:
        x = {}
        for k, v in r.items():
            x.update({k: v[0], k + "_low": v[1], k + "_high": v[2]} if isinstance(v, (list, tuple)) else {k: v})
        flat.append(x)
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for r in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def span(rows):
    """作り直した場の、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    assert out["field_check"]["all_equal"]


def shape(t):
    """輪の形ごとの数（1回ごと）：2人の組、2人の組の人、3人以上の輪、3人以上の輪の人。最後は人ごとの輪の人数"""
    z = rings(t)
    big = sum((z == k).sum(1) / k for k in range(3, z.shape[1] + 1))
    return (z == 2).sum(1) / 2, (z == 2).sum(1), big, (z >= 3).sum(1), z


def shares(t):
    c2, p2, c3, p3, z = shape(t)
    return {"pair_groups_pct": ratio_band(100 * c2, c2 + c3), "pair_people_pct": ratio_band(100 * p2, p2 + p3),
            "ring3_people_pct": ratio_band(100 * p3, p2 + p3), "wrong_pct": band(100 * is_wrong(t).mean(1)), "largest": int(z.max())}


def ring_by_hand(took):
    """別の作り：1人ずつ、始めの人に戻るまでたどった人数"""
    out = []
    for i in range(len(took)):
        k, at = 1, took[i]
        while at != i:
            k, at = k + 1, took[at]
        out.append(k)
    return out


def main():
    out = {"field_check": checked()}
    d = draws(); g = kinds_even(d); t = go_home(d, g); w = is_wrong(t); c2, p2, c3, p3, z = shape(t)
    out["main"] = {**shares(t), "wrong_people": int(w.sum()), "groups": int(round((c2 + c3).sum())), "pair_groups": int(c2.sum()),
                   "groups_per_run": float((c2 + c3).mean()), "ring3_of_all_people_pct": float(100 * (z >= 3).mean())}
    some = w.sum(1) > 0
    out["runs"] = {"with_wrong": int(some.sum()), "one_pair_only_pct": float(100 * (w.sum(1) == 2).sum() / some.sum()),
                   "all_pairs_pct": float(100 * (some & (p3 == 0)).sum() / some.sum()), "has_ring3_pct": float(100 * (p3 > 0).sum() / some.sum())}
    # 輪の人数ごと。自分で間違えた人（自分の傘があったのに違う傘を取った人）が1人だけの輪の割合も数える
    start = w & ~own_gone(d, t); same = np.zeros(z.shape, np.int64); at = np.broadcast_to(np.arange(PEOPLE), z.shape)
    for k in range(int(z.max())):                    # 輪を1周するあいだに会う、自分で間違えた人の数
        same += np.where(k < z, np.take_along_axis(start, at, 1), 0); at = np.take_along_axis(t, at, 1)
    sizes, groups, people = [], (c2 + c3).sum(), w.sum()
    for k in range(2, int(z.max()) + 1):
        m = z == k; n = int(m.sum())
        sizes.append({"size": k, "groups": n // k, "people": n, "groups_pct": float(100 * n / k / groups), "people_pct": float(100 * n / people),
                      "one_mistake_groups_pct": float(100 * (m & (same == 1)).sum() / n) if n else 0.0})
    out["sizes"] = sizes; table(DATA, "ring_sizes.csv", sizes)
    m = z >= 3; one = np.where(m & (same == 1), 1 / z, 0).sum(1)
    out["one_mistake"] = {"ring3_groups_pct": ratio_band(100 * one, c3), "pair_groups_pct": ratio_band(100 * ((z == 2) & (same == 1)).sum(1) / 2, c2),
                          "groups_without_mistake": int(((z > 1) & (same == 0)).sum())}
    # 決まりを1つ変える（半分が受付へ言う置き方は、輪が閉じないので入れない）
    rows = [{"way": k, **shares(go_home(d, x, **kw))} for k, (x, kw) in ways(d).items() if "tell" not in kw]
    rows += [{"way": f"見た目{k}種類", **shares(go_home(d, kinds_even(d, k)))} for k in (1, 2, 40)]
    rows += [{"way": f"取り違え{int(100 * p)}%", **shares(go_home(d, g, slip=p))} for p in (.01, .30)]
    out["ways"] = rows; table(RES, "ways.csv", rows)
    remade = []
    for s in REMAKE:
        e = draws(s); a, b, c, f, _ = shape(go_home(e, kinds_even(e)))
        remade.append({"pair_groups_pct": float(100 * a.sum() / (a + c).sum()), "ring3_people_pct": float(100 * f.sum() / (b + f).sum()),
                       "one_pair_only_pct": float(100 * ((b == 2) & (f == 0)).sum() / ((b + f) > 0).sum())})
    out["remake"] = span(remade)
    out["by_hand"] = {"runs": 300, "same": all(by_hand(d, g, r) == t[r].tolist() and ring_by_hand(t[r].tolist()) == z[r].tolist() for r in range(300))}
    ex = [int(i) for i in np.flatnonzero(w[1])]
    out["example_run2"] = [{"person": i + 1, "took": int(t[1, i]) + 1, "look": int(g[1, i]) + 1, "ring": int(z[1, i]), "mistook": bool(start[1, i])} for i in ex]
    table(DATA, "example_run2.csv", out["example_run2"])

    # 図1：組で数えるか、人で数えるか
    M = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for y, a in ((1, M["pair_groups_pct"][0]), (0, M["pair_people_pct"][0])):
        ax.barh(y, a, .5, color=BLUE, edgecolor=BLUE, label="2人の入れかわり" if y else None)
        ax.barh(y, 100 - a, .5, left=a, color="white", edgecolor=BLUE, lw=1.5, label="3人以上の輪" if y else None)
        ax.text(a / 2, y, show(a, 4) + "%", ha="center", va="center", color="white", fontsize=12)
        ax.text(50 + a / 2, y, show(100 - a, 4) + "%", ha="center", va="center", color=INK, fontsize=12)
    ax.axvline(50, color=INK, ls=":", lw=1); ax.set_yticks([1, 0]); ax.set_yticklabels(["組の数で割る", "人の数で割る"]); ax.set_xlim(0, 100.5)
    ax.set_xlabel("割合（%）。点線は50%"); ax.set_title("同じ記録でも、組で数えると2人が多く、人で数えると3人以上が多い", fontsize=12.5)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.24), fontsize=10); save(fig, "a3629_groups_or_people.png", SRC, y=-.24)

    # 図2：例。違う傘を取った人から、その傘の持ち主へ矢印を引く
    fig, ax = plt.subplots(figsize=(8, 4.2)); left = 0.0; seen = set()
    for i in ex:
        if i in seen:
            continue
        ring, j = [i], int(t[1, i])
        while j != i:
            ring.append(j); j = int(t[1, j])
        seen.update(ring); n = len(ring); a = np.pi / 2 - 2 * np.pi * np.arange(n) / n + (np.pi / 2 if n == 2 else 0)
        X, Y = left + 1.2 * np.cos(a), 1.2 * np.sin(a)
        for k in range(n):
            q = (k + 1) % n
            ax.annotate("", (X[q], Y[q]), (X[k], Y[k]), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=22, shrinkB=22, connectionstyle="arc3,rad=" + ("-0.35" if n == 2 else "-0.15")))
            first = bool(start[1, ring[k]])
            ax.text(X[k], Y[k], f"{ring[k] + 1}番", ha="center", va="center", fontsize=11, color="white" if n == 2 else INK, zorder=4)
            ax.scatter(X[k], Y[k], s=1250, color=BLUE if n == 2 else "white", edgecolor=BLUE, lw=1.6, zorder=3)
            if first:
                ax.text(X[k], Y[k] + (.72 if n > 2 and Y[k] >= 0 else -.72), "自分で間違えた", ha="center", va="center", fontsize=9)
        ax.text(left, -2.25, f"{n}人の入れかわり" if n == 2 else f"{n}人の輪", ha="center", fontsize=11); left += 4.4
    ax.set_xlim(-2.2, left - 2.2); ax.set_ylim(-2.4, 1.8); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("2回目の集まりで違う傘を持ち帰った5人（1回だけの例）")
    save(fig, "a3629_example.png", SRC + "。矢印は、取った人から、その傘の持ち主へ。塗りは2人の入れかわり、白抜きは3人以上の輪")

    # 図3：決まりを変える
    order = ["見た目1種類", "見た目2種類", "見た目5種類", "主な場", "見た目20種類", "見た目40種類", "取り違え1%", "取り違え2%", "取り違え10%", "取り違え30%", "似た傘1本につき2%で間違える", "いちばん近い似た傘を取る"]
    name = {r["way"]: r for r in rows}; fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True)
    for ax, key, tt in zip(axes, ("pair_groups_pct", "ring3_people_pct"), ("組のうち、2人の入れかわり", "違う傘の人のうち、3人以上の輪の人")):
        for y, k in enumerate(order[::-1]):
            v = name[k][key][0]; ax.plot(v, y, "o", color=BLUE if k == "主な場" else GRAY, ms=8); ax.text(v + 3, y, show(v), va="center", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=.6))
        ax.axvline(50, color=INK, ls=":", lw=1); ax.set_xlim(0, 110); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel("割合（%）"); ax.set_title(tt, fontsize=11.5)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(["主な場（10種類・5%）" if k == "主な場" else k for k in order[::-1]])
    axes[1].plot([], [], "o", color=BLUE, label="主な場"); axes[1].plot([], [], "o", color=GRAY, label="決まりを1つ変えた場"); axes[1].plot([], [], ":", color=INK, label="50%")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.55, -.06), fontsize=9.5)
    fig.suptitle("試した範囲では、輪の形は見た目の種類の数でいちばん大きく動く"); fig.tight_layout(); save(fig, "a3629_ways.png", SRC, y=-.07)
    finish("a3629_main.json", out)


if __name__ == "__main__":
    main()
