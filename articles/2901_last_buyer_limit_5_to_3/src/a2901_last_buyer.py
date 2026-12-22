"""2901 全部の品が売り切れるのは列の何番目か：1つの品につき1人5個までと3個まで（物販の個数制限）"""
import json, time
from common import *

NO = 2901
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


def longer(F, seed, add, **v):
    """列の後ろに add 人足す（前の人はそのまま）"""
    G = make_field(seed, F["want"].shape[0], add, **v)
    return {k: np.concatenate([F[k], G[k]], 1) for k in F}


def last(W, L):
    """10種が全部売り切れたときの、最後の1個を買った人の番号と、品ごとの売り切れた番号"""
    s = sold_out_at(buy(W, L)); assert (s > 0).all()
    return s.max(1).astype(float), s


def by_hand(W, L):
    """素朴な作り：1人ずつ、1品ずつ渡す。最後の1個が出た人の番号"""
    left = [int(x) for x in STOCK]; at = 0
    for n, w in enumerate(W):
        for i in range(10):
            b = min(int(w[i]), L, left[i]); left[i] -= b
            if b: at = n + 1
    return at, sum(left)


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); G = longer(F, 290110, 1000); W = G["want"]
    a, sa = last(W, 5); b, sb = last(W, 3)
    out["main"] = {"runs": RUNS, "people": W.shape[1], "limit5": mb(a), "limit3": mb(b), "later_by": mb(b - a), "ratio": band(ratio_band(b, a)),
                   "limit5_one_run_10_90": swing(a), "limit3_one_run_10_90": swing(b), "later_by_one_run_10_90": swing(b - a), "runs_later": int((b > a).sum()),
                   "last_item_is_J_runs": {"limit5": int((sa.argmax(1) == 9).sum()), "limit3": int((sb.argmax(1) == 9).sum())}}
    p = float((F["want"][:, :, 9] > 0).mean()); f5, f3 = (2000 / (p * m) for m in (1.9, 1.65))
    out["formula"] = {"share_wanting_J_%": mb((F["want"][:, :, 9] > 0).mean(1), 100), "limit5": round_half_up(f5, 4), "limit3": round_half_up(f3, 4), "ratio": round_half_up(1.9 / 1.65, 4), "later_by": round_half_up(f3 - f5, 4)}
    write_csv(RES / "sold_out_by_item.csv", [{"item": ITEMS[i], "stock": int(STOCK[i]), **{f"limit{L}{z}": x for L, s in ((5, sa), (3, sb)) for z, x in zip(("", "_lo", "_hi"), mb(s[:, i]))}, "later_by": mb(sb[:, i] - sa[:, i])[0]} for i in range(10)])

    # 100人ごとの、何も買えない人の割合（4,000人の列）
    rows = []; nb = W.shape[1] // 100
    cut = {L: (1 - got_any(buy(W, L)).reshape(RUNS, nb, 100).mean(2)) for L in (5, 3)}
    for k in range(nb):
        rows.append({"from": 100 * k + 1, "to": 100 * k + 100, **{f"limit{L}{z}": x for L in (5, 3) for z, x in zip(("_nothing_%", "_lo", "_hi"), mb(cut[L][:, k], 100))}})
    write_csv(DATA / "nothing_by_100.csv", rows)
    pick_k = (0, 10, 20, 25, 27, 29, 31, 33)
    out["nothing_share_%"] = {f"{100 * k + 1}-{100 * k + 100}": {f"limit{L}": mb(cut[L][:, k], 100) for L in (5, 3)} for k in pick_k}
    first = {L: next(r["from"] for r in rows if r[f"limit{L}_nothing_%"] >= 50) for L in (5, 3)}
    out["first_100_block_with_half_nothing"] = {f"limit{L}": first[L] for L in first}

    # 3,000人のままの列
    k3 = {}
    for L in (5, 3):
        s = sold_out_at(buy(F["want"], L)); k3[f"limit{L}"] = {"runs_all_sold_out": int((s > 0).all(1).sum()), "runs_J_sold_out": int((s[:, 9] > 0).sum()), "nothing_last_100_%": mb(1 - got_any(buy(F["want"], L))[:, -100:].mean(1), 100)}
    out["line_3000"] = k3

    # 別の作りとの照らし合わせ
    same = all(by_hand(W[r], L) == (int(x[r]), 0) for r in range(3) for L, x in ((5, a), (3, b)))
    out["by_hand_same_runs"] = {"runs": 3, "same": same}; assert same

    # 上限・人のまざり方を変える
    n0 = last(W, None)[0]; H = longer(G, 290111, 3000)["want"]; lim = {"none": mb(n0), "5": mb(a), "3": mb(b)}
    for L in (2, 1):
        lim[str(L)] = mb(last(H, L)[0])
    del H; out["by_limit"] = {"people": {"none": 4000, "5": 4000, "3": 4000, "2": 7000, "1": 7000}, **lim}
    out["variants"] = {"runs": 200, "people": 5000}
    for k, v in VAR.items():
        X = longer(longer(make_field(2901, 200, **v), 290110, 1000, **v), 290111, 1000, **v)["want"]; c, d = last(X, 5)[0], last(X, 3)[0]
        out["variants"][k] = {"limit5": mb(c), "limit3": mb(d), "later_by": mb(d - c)}
    write_csv(DATA / "last_number_by_run.csv", [{"run": r + 1, "limit5": int(a[r]), "limit3": int(b[r])} for r in range(RUNS)])

    # 図1
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); bins = np.arange(2450, 3600, 25)
    for x, c, t in ((a, ORANGE, "5個まで"), (b, BLUE, "3個まで")):
        h = ax.hist(x, bins=bins, color=c, alpha=.85)[0]; m = mean_band(x)[0]; ax.axvline(m, color=INK, lw=1.1, ls="--")
        ax.text(m, 82, f"{t}\n平均 {round_half_up(m, 1):,}番目", ha="center", va="bottom", fontsize=10.5, color=INK, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_ylim(0, 97); ax.set_yticks(range(0, 81, 20)); ax.set_xlabel("10種が全部売り切れた番号（列の何番目の人か）"); ax.set_ylabel("回の数（500回のうち）")
    ax.set_title("上限を5個から3個にすると、全部売り切れる番号は約419人ぶん後ろへ"); save(fig, "a2901_last_number.png", SRC + "。4,000人の列、上限は1つの品につき1人の個数")

    # 図2
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = [r["from"] + 49.5 for r in rows]
    for L, c, xy in ((5, ORANGE, (2330, 52)), (3, BLUE, (2560, 32))):
        ax.plot(x, [r[f"limit{L}_nothing_%"] for r in rows], color=c, lw=2.2); ax.text(*xy, f"{L}個まで", color=c, fontsize=11.5, ha="center")
        m = (a if L == 5 else b).mean(); ax.axvline(m, color=c, lw=1.1, ls="--"); ax.text(m + (-25 if L == 5 else 25), 8, f"全部売り切れ\n平均 {round_half_up(m, 1):,}番目", color=c, fontsize=9.5, ha="right" if L == 5 else "left")
    ax.set_xlim(0, 4000); ax.set_ylim(0, 103); ax.set_xlabel("列の番号（100人ごと）"); ax.set_ylabel("何も買えない人の割合（%）")
    ax.set_title("全部売り切れるよりずっと前から、何も買えない人は出ている"); save(fig, "a2901_nothing_by_position.png", SRC + "。4,000人の列、500回の平均。上限は1つの品につき1人の個数")

    # 図3
    fig, ax = plt.subplots(figsize=(8, 4.2)); ks = ["none", "5", "3", "2", "1"]; v = [lim[k][0] for k in ks]
    ax.bar(range(5), v, color=[GRAY, ORANGE, BLUE, LIGHT, LIGHT], width=.6)
    for i, z in enumerate(v):
        ax.text(i, z + 70, f"{round_half_up(z, 1):,}番目", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels(["上限なし", "5個まで", "3個まで", "2個まで\n（列は7,000人）", "1個まで\n（列は7,000人）"]); ax.set_ylim(0, 6000); ax.set_ylabel("全部売り切れた番号（平均）")
    ax.set_title("上限を小さくするほど、全部売り切れる番号は後ろへ動く"); save(fig, "a2901_by_limit.png", SRC + "。書いていない所は4,000人の列、500回の平均。上限は1つの品につき1人の個数", y=-.05)
    finish(out, t0)


if __name__ == "__main__":
    main()
