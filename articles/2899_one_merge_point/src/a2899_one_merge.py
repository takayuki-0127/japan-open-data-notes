"""2899 合流を1か所足したときの、書く量と誰にも読まれない場面の割合（分かれ道の物語）"""
import json, time
from common import *

NO = 2899
SRC = f"出典：作成者が置いた架空の物語（記事{NO}、乱数の種 {NO}）"


def band(t, nd=4):
    """（平均, 下, 上）を四捨五入して並べる"""
    return [round_half_up(z, nd) for z in t]


def R(x, nd=4):
    return round_half_up(x, nd)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def local_join(st, C, k, side=0):
    """1つの道だけの合流。k回目の選ぶ所で隣り合う2つの場面のうち、1（選ばれにくい道）の先の場面を読んだ人が、次からは0の先と同じ場面を読む。
    side＝0なら、手前の k−1 回がすべて0（いちばん読まれる道）の所、1ならすべて1（いちばん読まれない道）の所に置く。
    返り値：読んだ場面の通し番号と、書かずに済む場面の数"""
    S = scenes_read(st, C); D = C.copy(); m = (C[..., :k - 1] == side).all(-1); D[..., k - 1][m] = 0
    S[..., k + 1:] = scenes_read(st, D)[..., k + 1:]
    return S, sum(2 ** (j - k) for j in range(k + 1, st["n"] + 1))


def naive(w, form, k, side=0):
    """素朴な作り：選んだものの並び w（0と1の文字）から、読む場面の名前を並べる"""
    if form == "all":
        return [w[:j] if j <= k else "合流" + w[k:j] for j in range(11)]
    z = w[:k - 1] + "0" + w[k:] if w[:k - 1] == str(side) * (k - 1) else w
    return [w[:j] if j <= k else z[:j] for j in range(11)]


def main():
    t0 = time.time(); out = {"field_check": field()}
    t = make_story("tree"); u = make_u(NO); T0 = t["total"]; rows = []; U = {}; check = []
    paths = np.array([[p >> (9 - j) & 1 for j in range(10)] for p in range(1024)], np.uint8)[None]

    def add(form, k, bias, total, zero, base, side=""):
        """zero＝回ごとの、誰にも読まれない場面の数"""
        v = 100 * zero / total; d = v - base
        rows.append({"form": form, "after_choice": k, "side": side, "bias": bias, "scenes": total, "cut_%": R(100 * (1 - total / T0)),
                     **{n: x for n, x in zip(("unread_%", "unread_lo", "unread_hi"), band(mean_band(v)))},
                     **{n: x for n, x in zip(("change_points", "change_lo", "change_hi"), band(mean_band(d)))},
                     "unread_scenes": R(zero.mean()), "runs_change_up": int((d > 0).sum())})
        return v

    def test(form, k, N, st, S_all, total, side=0):
        """1回目を1人ずつ数えた結果と、1,024通りの道を全部たどって数えた場面の数との照らし合わせ"""
        C = choose(u[0], .8)[:, :10]; d = {}
        for w in ("".join(map(str, c)) for c in C.tolist()):
            for j, s in enumerate(naive(w, form, k, side)):
                d[j, s] = d.get((j, s), 0) + 1
        names = {(j, s) for c in paths[0].tolist() for j, s in enumerate(naive("".join(map(str, c)), form, k, side))}
        ok = sorted(d.values()) == sorted(N[0][N[0] > 0].tolist()) and len(names) == total and len(np.unique(S_all)) == total
        assert ok; check.append({"form": form, "after_choice": k, "side": side, "scenes": len(names), "same": ok})

    for q, name in ((.8, "8to2"), (.6, "6to4"), (.5, "half")):
        C = choose(u, q); N = readers(t, scenes_read(t, C)); z = (N == 0).sum(1); base = 100 * z / T0
        add("none", "", name, T0, z, base); U["none", name] = base
        if q == .8:
            last0 = 100 * (last_part(t, N) == 0).mean(1)
        for k in range(1, 10) if q == .8 else (5,):
            s = make_story("one", at=k); N = readers(s, scenes_read(s, C)); U["all", k, name] = add("all", k, name, s["total"], (N == 0).sum(1), base)
            if q == .8:
                test("all", k, N, s, scenes_read(s, paths), s["total"])
                if k == 5:
                    last5 = 100 * (last_part(s, N) == 0).mean(1)
        for k, side in ((1, 0), (3, 0), (5, 0), (3, 1), (5, 1)) if q == .8 else ():
            S, less = local_join(t, C, k, side); N = readers(t, S)
            U["single", k, side] = add("single", k, name, T0 - less, (N == 0).sum(1) - less, base, ("most_read", "least_read")[side])
            test("single", k, N, t, local_join(t, paths, k, side)[0], T0 - less, side)
    write_csv(RES / "by_setting.csv", rows)
    g = lambda form, k, bias="8to2", side="": next(r for r in rows if (r["form"], r["after_choice"], r["bias"], r["side"]) == (form, k, bias, side))
    out["main_all_paths_after5"] = g("all", 5); out["main_single_path_after5"] = g("single", 5, side="most_read"); out["base_8to2"] = g("none", "")
    s = make_story("one")
    out["last_scenes_only_8to2_%"] = {"none": band(mean_band(last0)), "all_after5": band(mean_band(last5)), "last_scenes": [1024, 32]}
    out["formula_unread_%"] = {f"{n}_{m}": R(100 * unread_formula(z, q=q, last=False)) for n, z in (("none", t), ("all_after5", s)) for m, q in (("8to2", .8), ("6to4", .6), ("half", .5))}
    a, b = scene_length(t, seed=NO).sum(1), scene_length(s, seed=NO).sum(1)
    out["chars"] = {"none_mean": R(a.mean(), 1), "all_after5_mean": R(b.mean(), 1), "cut_%": band(mean_band(100 * (1 - b / a)))}
    out["naive_check"] = check
    with open(RES / "a2899_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(DATA / "runs_unread.csv", [{"run": i + 1, "none_%": R(U["none", "8to2"][i]), "all_after5_%": R(U["all", 5, "8to2"][i]), "single_after5_%": R(U["single", 5, 0][i])} for i in range(RUNS)])

    # 図1：「1か所」の2つの意味（5回目のあと、8:2）
    three = [("合流なし", out["base_8to2"]), ("1つの道だけ合流\n（いちばん読まれる道の隣）", out["main_single_path_after5"]), ("全部の道が合流", out["main_all_paths_after5"])]
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for i, (_, r) in enumerate(three):
        z = r["unread_scenes"]; ax[0].bar(i, r["scenes"] - z, color=BLUE, width=.6, label=None if i else "だれかが読んだ場面")
        ax[0].bar(i, z, bottom=r["scenes"] - z, color="#d3d2cc", width=.6, label=None if i else "誰にも読まれない場面")
        ax[0].text(i, r["scenes"] + 30, f"{r['scenes']:,}場面", ha="center", fontsize=10.5)
        ax[1].bar(i, r["unread_%"], color="#d3d2cc", width=.6); ax[1].text(i, r["unread_%"] + 1.2, f"{R(r['unread_%'], 2):.2f}%", ha="center", fontsize=10.5)
    ax[0].set_ylim(0, 2650); ax[0].set_yticks([0, 500, 1000, 1500, 2000]); ax[0].set_yticklabels(["0", "500", "1,000", "1,500", "2,000"]); ax[0].set_ylabel("書く場面の数")
    ax[0].legend(frameon=False, loc="upper right", fontsize=9.5, ncol=2); ax[0].set_title("書く量"); ax[1].set_ylim(0, 75); ax[1].set_ylabel("誰にも読まれない場面の割合（%）"); ax[1].set_title("誰にも読まれない場面の割合")
    for a_ in ax:
        a_.set_xticks(range(3)); a_.set_xticklabels([x[0] for x in three], fontsize=9.5)
    fig.tight_layout(); save(fig, "a2899_two_meanings.png", SRC + "。合流は5回目のあと、8:2、1,000人×1,000回の平均")

    # 図2：全部の道の合流を置く位置
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x = list(range(1, 10)); v = [g("all", k) for k in x]
    ax.plot(x, [r["cut_%"] for r in v], "o-", color=BLUE); ax.plot(x, [r["unread_%"] for r in v], "o-", color=ORANGE)
    ax.axhline(out["base_8to2"]["unread_%"], color=GRAY, lw=1.2, ls="--"); ax.text(5, out["base_8to2"]["unread_%"] - 1.5, "合流なしのときの、読まれない場面の割合 " + f"{R(out['base_8to2']['unread_%'], 1)}%", color="#6b6a64", fontsize=9.5, ha="center", va="top")
    for k, r in zip(x, v):
        ax.text(k + {1: -.12, 9: .12}.get(k, 0), r["cut_%"] + 3, f"{R(r['cut_%'], 1)}", ha={1: "right", 9: "left"}.get(k, "center"), color=BLUE, fontsize=9.5)
        ax.text(k, r["unread_%"] - 3, f"{R(r['unread_%'], 1)}", ha="center", va="top", color=ORANGE, fontsize=9.5)
    ax.text(5, 104, "書く場面の減り（%、式どおり）", color=BLUE, ha="center", fontsize=10.5); ax.text(5, 14, "読まれない場面の割合（%）", color=ORANGE, ha="center", fontsize=10.5)
    ax.set_xlim(.3, 9.7); ax.set_ylim(-8, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xticks(x); ax.set_xlabel("何回目のあとに全部の道を合流させるか"); ax.set_ylabel("%"); ax.set_title("全部の道の合流は、真ん中に置くと書く量も読まれない割合もいちばん小さい")
    save(fig, "a2899_position.png", SRC + "。8:2、1,000人×1,000回の平均")

    # 図3：1つの道だけの合流で、割合はどちらへ動くか
    lab = [("1回目のあと", 1, "most_read"), ("3回目のあと\nいちばん読まれる道の隣", 3, "most_read"), ("5回目のあと\nいちばん読まれる道の隣", 5, "most_read"),
           ("3回目のあと\nいちばん読まれない道", 3, "least_read"), ("5回目のあと\nいちばん読まれない道", 5, "least_read")]
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); y = np.arange(5)[::-1]
    for yy, (n, k, sd) in zip(y, lab):
        r = g("single", k, side=sd); d = r["change_points"]; ax.barh(yy, d, color=ORANGE if d > 0 else BLUE, height=.6)
        ax.plot([r["change_lo"], r["change_hi"]], [yy, yy], color=INK, lw=1.4)
        s_ = f"{R(d, 2):+.2f}ポイント（{r['scenes']:,}場面）".replace("-", "−"); ax.text(max(d, 0) + .25, yy, s_, va="center", fontsize=10)
    ax.axvline(0, color=INK, lw=.9); ax.set_xlim(-14, 8); ax.set_yticks(y); ax.set_yticklabels([x_[0] for x_ in lab], fontsize=9.5)
    ax.set_xlabel("誰にも読まれない場面の割合の動き（ポイント、合流なしとの差）"); ax.set_title("1つの道だけの合流では、置く所で割合の動く向きが変わる")
    save(fig, "a2899_single_path.png", SRC + "。8:2、1,000人×1,000回の平均。黒い線は95%の幅")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
