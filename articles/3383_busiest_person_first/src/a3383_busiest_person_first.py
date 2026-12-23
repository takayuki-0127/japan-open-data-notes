"""3383 出番の多い人から順に出番を続けてまとめる決め方は、でたらめな順より待つ回を何%減らし、入れかえで決めた順の減り方の何割に届くのか？（撮影の順番）

共通の場（場の種3381）の1,000の表で数える。まとめる人の順を、少ない人から・でたらめに替えた値も並べる。
"""
import csv, json
from common import *
from matplotlib.patches import Patch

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


def bundle(M, key, people=PEOPLE):
    """key の小さい人から順に出番をまとめる（同じなら記号の若い方から）。つなぐ向きの決まりは big_first と同じ"""
    n, T = M.shape; P = np.empty((n, T), np.int64)
    for t in range(T):
        blocks = [list(range(n))]
        for p in np.argsort(key[:, t], kind="stable"):
            new, tail = [], False
            for b in blocks:
                a = [s for s in b if M[s, t] >> p & 1]; z = [s for s in b if not M[s, t] >> p & 1]
                if a and z:
                    new += [a, z] if tail else [z, a]; tail = not tail
                else:
                    new.append(b); tail = bool(a)
            blocks = new
        P[:, t] = [s for b in blocks for s in b]
    return P


def plain(M):
    """出番の多い人から順に、出る場面を前、出ない場面を後ろに分けるだけ（つなぐ向きを考えない）"""
    k = counts(M); P = np.empty(M.shape, np.int64)
    for t in range(M.shape[1]):
        ps = np.argsort(-k[:, t], kind="stable"); P[:, t] = sorted(range(len(M)), key=lambda s: [-(int(M[s, t]) >> int(p) & 1) for p in ps])
    return P


def cut(f, x): return r4(boot_band(lambda a, b: 100 * (1 - b / a), f, x))
def reach(f, x, w): return r4(boot_band(lambda a, b, c: 100 * (a - b) / (a - c), f, x, w))


def row(name, f, x, w): return {"way": name, "wait": r4(mean_band(x)), "cut_pct": cut(f, x), "reach_pct": reach(f, x, w)}


def main():
    out = {"field_check": checked()}
    M = make_field(); P, w = base_orders(M); k = counts(M); f = random_wait(k).sum(0); a = total_wait(M); B = big_first(M); assert (B == bundle(M, -k)).all()
    big, few, anyone, front = (total_wait(take(M, Q)) for Q in (B, bundle(M, k), bundle(M, -g(3383, 0).random(k.shape)), plain(M)))
    ways = [row(n, f, x, w) for n, x in (("多い人から", big), ("少ない人から", few), ("人の順はでたらめ", anyone), ("多い人から・前に寄せるだけ", front), ("入れかえで決めた順", w))]
    out["random_formula"] = r4(mean_band(f)); out["ways"] = ways; write(RES / "ways.csv", ways)
    out["pairs"] = {"few_minus_many": r4(mean_band(few - big)), "any_minus_many": r4(mean_band(anyone - big)), "few_minus_any": r4(mean_band(few - anyone)), "few_less_than_many_tables_pct": pct(few < big), "few_same_as_many_tables_pct": pct(few == big), "few_more_than_many_tables_pct": pct(few > big),
                    "many_minus_story": r4(mean_band(big - a)), "many_more_than_story_tables_pct": pct(big > a), "many_not_less_than_random_tables_pct": pct(big >= f)}
    o = np.argsort(-k, 0, kind="stable"); at = lambda z: np.take_along_axis(z, o, 0)
    pb, ps, fr = at(person_wait(take(M, B))), at(person_wait(take(M, P))), at(random_wait(k))
    rank = [{"rank": i + 1, "appearances": r4(float(at(k)[i].mean())), "random_formula": r4(mean_band(fr[i])), "many_first": r4(mean_band(pb[i])), "swapped": r4(mean_band(ps[i])), "many_minus_random": r4(mean_band(pb[i] - fr[i]))} for i in range(PEOPLE)]
    out["by_rank"] = rank; write(DATA / "by_rank.csv", rank)

    place = [{"place": "この場", "many": ways[0]["cut_pct"], "few": ways[1]["cut_pct"], "many_reach": ways[0]["reach_pct"], "few_reach": ways[1]["reach_pct"], "tables": TABLES}]
    for n, kw in (("引きつぎ0%", dict(carry=0)), ("引きつぎ60%", dict(carry=.6)), ("割合20%", dict(rate=.2)), ("割合50%", dict(rate=.5)), ("割合70%", dict(rate=.7)), ("4人", dict(people=4)), ("12人", dict(people=12))):
        X = make_field(FIELD_SEED, 500, **kw); q = kw.get("people", PEOPLE); c = counts(X, q); h = random_wait(c).sum(0); u = swap_search(X, g(3381, 9), starts=10)[1]
        m, s = total_wait(take(X, bundle(X, -c, q))), total_wait(take(X, bundle(X, c, q)))
        place.append({"place": n, "many": cut(h, m), "few": cut(h, s), "many_reach": reach(h, m, u), "few_reach": reach(h, s, u), "tables": 500})
    out["by_place"] = place; write(RES / "by_place.csv", place)

    redo = []
    for sd in REMAKES:
        X = make_field(sd); c = counts(X); h = random_wait(c).sum(0).mean(); u = base_orders(X, sd)[1].mean(); m, s = (total_wait(take(X, bundle(X, z))).mean() for z in (-c, c))
        redo.append({"seed": sd, "many_cut_pct": r4(100 * (1 - m / h)), "many_reach_pct": r4(100 * (h - m) / (h - u)), "few_cut_pct": r4(100 * (1 - s / h)), "few_reach_pct": r4(100 * (h - s) / (h - u)), "swapped_cut_pct": r4(100 * (1 - u / h))})
    out["remake"] = {"rows": redo, "span": {z: span([r[z] for r in redo]) for z in redo[0] if z != "seed"}}
    dump(out, "a3383_main.json")

    # 図1：決め方ごとの待つ回の合計
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); sel = [ways[i] for i in (3, 0, 2, 1, 4)]; b = np.array([out["random_formula"]] + [r["wait"] for r in sel])
    style = [dict(color=ORANGE), dict(fc="white", ec=PURPLE, hatch=".."), dict(color=PURPLE), dict(fc="white", ec=PURPLE, hatch="xx"), dict(fc="white", ec=PURPLE, hatch="//"), dict(color=BLUE)]
    for i, s in enumerate(style): ax.bar(i, b[i, 0], width=.62, lw=1.2, **s)
    ax.vlines(range(6), b[:, 1], b[:, 2], color=INK, lw=1.3, zorder=5)
    for i in range(6): ax.text(i, b[i, 2] + 1.2, f"{b[i, 0]:.3f}回" + ("" if i == 0 else f"\n（{sel[i - 1]['cut_pct'][0]:.1f}%減）"), ha="center", fontsize=9.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(["でたらめな順\n（式）", "多い人から\n前に寄せるだけ", "多い人から\nまとめる", "人の順は\nでたらめ", "少ない人から\nまとめる", "入れかえで\n決めた順"], fontsize=9.5); ax.set_ylim(0, 82); ax.set_ylabel("待つ回の合計（8人分）")
    ax.set_title("多い人からまとめると減るが、この場では少ない人からの方がよく減る", fontsize=12)
    save(fig, "a3383_ways.png", SRC + "。1,000の表の平均。縦の細い線は95%の幅", y=-.04)

    # 図2：出番の多い順に見た、1人ずつの待つ回
    fig, ax = plt.subplots(figsize=(8, 4.3)); x = np.arange(1, 9)
    for key, col, sty, lab in (("random_formula", ORANGE, "o--", "でたらめな順（式）"), ("many_first", PURPLE, "D-", "多い人からまとめる"), ("swapped", BLUE, "s-", "入れかえで決めた順")):
        z = np.array([r[key] for r in rank]); ax.plot(x, z[:, 0], sty, color=col, lw=1.7, ms=5.5, label=lab); ax.vlines(x, z[:, 1], z[:, 2], color=INK, lw=1.1, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels([f"{i}番目" for i in x]); ax.set_ylim(0, 13.5); ax.set_xlabel("出番の多い順"); ax.set_ylabel("1人の待つ回の平均"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center")
    ax.set_title("多い人からまとめると、1・2番目の人だけが0回になる", fontsize=12)
    save(fig, "a3383_by_rank.png", SRC + "。1,000の表の平均。縦の細い線は95%の幅")

    # 図3：置き方を変えたときの減り方
    fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(len(place)); m, s = np.array([r["many"] for r in place]), np.array([r["few"] for r in place])
    ax.bar(x - .2, m[:, 0], .38, color=PURPLE); ax.bar(x + .2, s[:, 0], .38, fc="white", ec=PURPLE, hatch="//", lw=1.1); ax.vlines(x - .2, m[:, 1], m[:, 2], color=INK, lw=1.2, zorder=5); ax.vlines(x + .2, s[:, 1], s[:, 2], color=INK, lw=1.2, zorder=5)
    for i in x: ax.text(i - .2, m[i, 2] + 1, f"{m[i, 0]:.1f}", ha="center", fontsize=8.8); ax.text(i + .2, s[i, 2] + 1, f"{s[i, 0]:.1f}", ha="center", fontsize=8.8)
    ax.set_xticks(x); ax.set_xticklabels([r["place"].replace("引きつぎ", "引きつぎ\n").replace("割合", "出番の割合\n") for r in place], fontsize=9.5); ax.set_ylim(0, 82); ax.set_ylabel("でたらめな順より減る割合（%）")
    ax.legend(handles=[Patch(color=PURPLE, label="多い人からまとめる"), Patch(fc="white", ec=PURPLE, hatch="//", label="少ない人からまとめる")], frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("試した置き方では、どれも少ない人からの方がよく減った", fontsize=12)
    save(fig, "a3383_by_place.png", SRC + "。「この場」は1,000、ほかは500の表の平均。縦の細い線は95%の幅", y=-.04)


if __name__ == "__main__":
    main()
