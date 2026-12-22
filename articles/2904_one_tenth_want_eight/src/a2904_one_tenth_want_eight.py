"""2904 1つの品につき8個欲しい人が1割まざるときの、列の後ろ半分の人が買える割合（物販の個数制限）"""
import json, time
from common import *

NO = 2904
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
VAR = {"多く欲しい人が5%": dict(heavy_p=.05), "多く欲しい人が20%": dict(heavy_p=.2), "多く欲しい人の数が5個": dict(heavy_qty=5), "多く欲しい人の数が12個": dict(heavy_qty=12)}


def band(t, k=1):
    """[平均, 下, 上] を k 倍して小数4桁に四捨五入"""
    return [round_half_up(k * z, 4) for z in t]


def mb(v, k=1):
    return band(mean_band(v), k)


def swing(v, k=1):
    """1回の催しの10%点と90%点"""
    return [round_half_up(k * float(z), 4) for z in q_inv(np.asarray(v, float), [.1, .9])]


def count(b):
    """催しごとの人数"""
    return b.sum(1).astype(float)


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


def finish(out, t0):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1)); print("秒", round(time.time() - t0, 1))


def back(b):
    """催しごとの、列の後ろ半分（1,501〜3,000番目）の割合"""
    return b[:, b.shape[1] // 2:].mean(1)


def by_hand(W, L):
    """素朴な作り：1人ずつ、1品ずつ渡す。後ろ半分で何か買えた人の数"""
    left = [int(x) for x in STOCK]; p = 0
    for n, w in enumerate(W):
        g = 0
        for i in range(10):
            b = min(int(w[i]), L or 99, left[i]); left[i] -= b; g += b
        p += n >= 1500 and g > 0
    return p


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); Z = make_field(heavy_p=0.0); by = {}; keep = {}
    assert (F["want"] > 0).sum() == (Z["want"] > 0).sum() and (F["want"][~F["heavy"]] == Z["want"][~F["heavy"]]).all()
    for k, L in (("none", None), ("5", 5), ("3", 3), ("1", 1)):
        g, h = buy(Z["want"], L), buy(F["want"], L); a, b = got_any(g), got_any(h)
        by[k] = {"heavy0": mb(back(a), 100), "heavy10": mb(back(b), 100), "drop": mb(back(a) - back(b), 100), "drop_whole_line": mb(a.mean(1) - b.mean(1), 100), "sold_out_items_heavy0": mb((sold_out_at(g) > 0).sum(1)), "sold_out_items_heavy10": mb((sold_out_at(h) > 0).sum(1))}
        keep[k] = (a, b)
    a, b = keep["none"]; d = back(a) - back(b); uz, uf = (X["want"].sum((1, 2), dtype=float) for X in (Z, F))
    front = lambda x: x[:, :1500].mean(1)
    out["main"] = {"runs": RUNS, **by["none"], "drop_one_run_10_90": swing(d, 100), "runs_drop": int((d > 0).sum()), "drop_front_half": mb(front(a) - front(b), 100),
                   "want_units_heavy0": mb(uz), "want_units_heavy10": mb(uf), "want_units_ratio": band(ratio_band(uf, uz)), "back_half_people_fewer": mb(1500 * d)}
    o = ~F["heavy"]; o[:, :1500] = False
    out["without_the_heavy"] = {"heavy0": mb((a & o).sum(1) / o.sum(1), 100), "heavy10": mb((b & o).sum(1) / o.sum(1), 100), "drop": mb((a & o).sum(1) / o.sum(1) - (b & o).sum(1) / o.sum(1), 100)}
    out["by_limit"] = by
    same = all(by_hand(X["want"][r], L) == int(keep[k][j][r, 1500:].sum()) for r in range(3) for j, X in enumerate((Z, F)) for k, L in (("none", None), ("3", 3))); out["by_hand_same_runs"] = {"runs": 3, "same": same}; assert same
    rows = [{"from": 100 * k + 1, "to": 100 * k + 100, "heavy0_%": mb(a[:, 100 * k:100 * k + 100].mean(1), 100)[0], "heavy10_%": mb(b[:, 100 * k:100 * k + 100].mean(1), 100)[0]} for k in range(30)]
    write_csv(DATA / "bought_by_100.csv", rows); del F, Z
    out["by_share"] = {"10": by["none"]["drop"]}; out["by_quantity"] = {"8": by["none"]["drop"]}
    for p in (.05, .2, .3):
        out["by_share"][str(round(100 * p))] = mb(back(a) - back(got_any(buy(make_field(heavy_p=p)["want"]))), 100)
    for q in (5, 12):
        out["by_quantity"][str(q)] = mb(back(a) - back(got_any(buy(make_field(heavy_qty=q)["want"]))), 100)
    write_csv(RES / "drops.csv", [{"changed": n, "value": k, "drop_points": v[0], "lo": v[1], "hi": v[2]} for n, D in (("limit", {k: by[k]["drop"] for k in by}), ("share_%", {k: out["by_share"][k] for k in ("5", "10", "20", "30")}), ("quantity", {k: out["by_quantity"][k] for k in ("5", "8", "12")})) for k, v in D.items()])

    # 図1
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); xx = [r["from"] + 49.5 for r in rows]
    ax.axvspan(1500, 3000, color="#f3f2ee", zorder=0); ax.text(2250, 97, "後ろ半分", ha="center", va="center", fontsize=10.5, color="#6b6a64")
    ax.plot(xx, [r["heavy0_%"] for r in rows], color=BLUE, lw=2.2); ax.plot(xx, [r["heavy10_%"] for r in rows], color=ORANGE, lw=2.2)
    ax.text(2230, 82, f"8個欲しい人なし\n後ろ半分で{by['none']['heavy0'][0]:.1f}%", color=BLUE, fontsize=10.5, ha="left", va="center"); ax.text(1530, 20, f"8個欲しい人が1割\n後ろ半分で{by['none']['heavy10'][0]:.1f}%", color=ORANGE, fontsize=10.5, ha="left", va="center")
    ax.set_xlim(0, 3000); ax.set_ylim(0, 103); ax.set_xlabel("列の番号（100人ごと）"); ax.set_ylabel("何か買えた人の割合（%）"); ax.set_title("1割の人の欲しい数が8個だと、列の後ろで買える割合が大きく下がる")
    save(fig, "a2904_by_position.png", SRC + "。上限なし、500回の平均")

    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.2)); ks = ["none", "5", "3", "1"]; v = [by[k]["drop"][0] for k in ks]; ax.bar(range(4), v, color=[ORANGE] + [LIGHT] * 3, width=.58)
    for i, z in enumerate(v):
        ax.text(i, z + .8, f"{round_half_up(z, 1)}ポイント", ha="center", fontsize=10.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["上限なし", "5個まで", "3個まで", "1個まで"]); ax.set_ylim(0, 42); ax.set_ylabel("後ろ半分の買える割合の下がり（ポイント）")
    ax.set_title("上限を置くと、8個欲しい人が1割いることの下がりは縮む"); save(fig, "a2904_by_limit.png", SRC + "。500回の平均。上限は1つの品につき1人の個数")

    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), sharey=True)
    for ax, D, ks, unit, xl, main_k in ((axes[0], out["by_share"], ("5", "10", "20", "30"), "%", "多く欲しい人の割合（欲しい数は8個）", "10"), (axes[1], out["by_quantity"], ("5", "8", "12"), "個", "多く欲しい人の欲しい数（割合は10%）", "8")):
        ax.bar(range(len(ks)), [D[k][0] for k in ks], color=[ORANGE if k == main_k else LIGHT for k in ks], width=.58); ax.set_xticks(range(len(ks))); ax.set_xticklabels([k + unit for k in ks]); ax.set_xlabel(xl)
        for i, k in enumerate(ks):
            ax.text(i, D[k][0] + 1.3, f"{round_half_up(D[k][0], 1)}", ha="center", fontsize=10.5)
    axes[0].set_ylim(0, 80); axes[0].set_ylabel("後ろ半分の買える割合の下がり\n（ポイント）"); fig.suptitle("下がりの大きさは、多く欲しい人の割合と数で変わる", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a2904_by_share_and_quantity.png", SRC + "。上限なし、500回の平均"); finish(out, t0)


if __name__ == "__main__":
    main()
