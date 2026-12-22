"""2903 「1人5個まで」を品ごとに数えるか、10種の合計で数えるか（物販の個数制限）"""
import json, time
from common import *

NO = 2903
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


def buy_total_turns(want, rank, total):
    """10種の合計で1人 total 個まで。欲しい順に1個ずつ取り、ひと回りしたらまた1つ目の品から取る"""
    R, N, M = want.shape; left = np.tile(STOCK.astype(np.int32), (R, 1)); out = np.zeros_like(want)
    r = np.arange(R); order = np.argsort(rank, axis=2, kind="stable")[:, :, :5]
    for n in range(N):
        room = np.full(R, total, np.int32)
        for turn in range(total):
            for k in range(5):
                i = order[:, n, k]; b = ((out[r, n, i] < want[r, n, i]) & (room > 0) & (left[r, i] > 0)).astype(np.int32)
                out[r, n, i] += b.astype(np.uint8); left[r, i] -= b; room -= b
    return out


def by_hand(W, K, total, turns=False):
    """素朴な作り：1人ずつ、欲しい順に渡す。買えた数［人×品］"""
    left = [int(x) for x in STOCK]; out = np.zeros(W.shape, int)
    for n in range(len(W)):
        room = total; od = [int(i) for i in np.argsort(K[n]) if W[n, i]]
        if turns:
            go = True
            while go and room:
                go = False
                for i in od:
                    if room and left[i] and out[n, i] < W[n, i]:
                        out[n, i] += 1; left[i] -= 1; room -= 1; go = True
        else:
            for i in od:
                b = min(int(W[n, i]), room, left[i]); out[n, i] = b; left[i] -= b; room -= b
    return out


def look(W, g):
    return {"bought": mb(count(got_any(g))), "complete": mb(count(got_all(W, g))), "units": mb(g.sum((1, 2), dtype=float)), "sold_out_items": mb((sold_out_at(g) > 0).sum(1))}


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); W, K = F["want"], F["rank"]; T = {}; P = {}; Ls = (3, 5, 8, 10); by = {}
    for L in Ls:
        g, p = buy_total(W, K, L), buy(W, L); assert g.sum(2).max() <= L; T[L], P[L] = got_any(g), got_any(p); ct, cp = count(T[L]), count(P[L])
        by[str(L)] = {"total": look(W, g), "per_item": look(W, p), "total_minus_per_item": mb(ct - cp), "one_run_10_90": swing(ct - cp), "runs_total_more": int((ct > cp).sum()), "complete_total_minus_per_item": mb(count(got_all(W, g)) - count(got_all(W, p)))}
        if L == 5: g5, p5 = g, p
    out["main"] = {"runs": RUNS, **by["5"]}; out["by_number"] = by; t5 = count(T[5])
    out["total5_vs_per_item"] = {}
    for L in (5, 3, 2, 1):
        x = count(got_any(buy(W, L))); out["total5_vs_per_item"][str(L)] = {"per_item_bought": mb(x), "total5_minus_per_item": mb(t5 - x)}
    ask = np.minimum(W, 5).sum(2); full = W.sum(2)
    out["asking"] = {"per_item5_asks_over_5_%": mb((ask > 5).mean(1), 100), "per_item5_max_ask": int(ask.max()), "per_item5_got_over_5_%": mb((p5.sum(2) > 5).mean(1), 100), "mean_ask_per_item5": mb(ask.mean(1)), "mean_ask_total5": mb(np.minimum(full, 5).mean(1))}
    u = buy_total_turns(W, K, 5); nt = count(got_any(u))
    out["one_by_one"] = {**look(W, u), "minus_per_item": mb(nt - count(P[5])), "minus_in_order": mb(nt - t5)}
    same = all((by_hand(W[r], K[r], 5) == g5[r]).all() and (by_hand(W[r], K[r], 5, True) == u[r]).all() for r in range(3)); out["by_hand_same_runs"] = {"runs": 3, "same": bool(same)}; assert same
    rows = [{"from": 100 * k + 1, "to": 100 * k + 100, "total5_%": mb(T[5][:, 100 * k:100 * k + 100].mean(1), 100)[0], "per_item5_%": mb(P[5][:, 100 * k:100 * k + 100].mean(1), 100)[0]} for k in range(30)]
    write_csv(DATA / "bought_by_100.csv", rows)
    write_csv(RES / "by_number.csv", [{"number": k, **{f"{w}_{m}": v[w][m][0] for w in ("total", "per_item") for m in ("bought", "complete", "units", "sold_out_items")}, "bought_diff": v["total_minus_per_item"][0], "lo": v["total_minus_per_item"][1], "hi": v["total_minus_per_item"][2]} for k, v in by.items()])
    del F, W, K, g5, p5, u; out["variants"] = {"runs": 200}
    for k, v in VAR.items():
        G = make_field(2901, 200, **v); x, y = count(got_any(buy_total(G["want"], G["rank"], 5))), count(got_any(buy(G["want"], 5))); out["variants"][k] = {"total": mb(x), "per_item": mb(y), "total_minus_per_item": mb(x - y)}

    # 図1
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = np.arange(4)
    for d, w, col, t in ((-.2, "per_item", ORANGE, "品ごとにL個まで"), (.2, "total", BLUE, "10種の合計でL個まで")):
        v = [by[str(L)][w]["bought"][0] for L in Ls]; ax.bar(x + d, v, .38, color=col, label=t)
        for i, z in enumerate(v):
            ax.text(i + d, z + 35, f"{round_half_up(z, 1):,}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"「1人{L}個まで」" for L in Ls]); ax.set_ylim(0, 3500); ax.set_yticks(range(0, 3001, 500)); ax.set_ylabel("何か買えた人（1回3,000人のうち）"); ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_title("同じ数字でも、合計で数える方が買えた人は多い"); save(fig, "a2903_same_number.png", SRC + "。500回の平均")

    # 図2
    fig, ax = plt.subplots(figsize=(8.4, 3.9)); v = [out["total5_vs_per_item"][k]["per_item_bought"][0] for k in ("5", "3")] + [mean_band(t5)[0]] + [out["total5_vs_per_item"][k]["per_item_bought"][0] for k in ("2", "1")]
    ax.barh(range(5), v, color=[ORANGE, LIGHT, BLUE, LIGHT, LIGHT], height=.6); ax.invert_yaxis()
    for i, z in enumerate(v):
        ax.text(z + 25, i, f"{round_half_up(z, 1):,}人", va="center", fontsize=10.5)
    ax.set_yticks(range(5)); ax.set_yticklabels(["品ごとに5個まで", "品ごとに3個まで", "合計で5個まで", "品ごとに2個まで", "品ごとに1個まで"]); ax.set_xlim(0, 3200); ax.set_xlabel("何か買えた人（1回3,000人のうち）")
    ax.set_title("合計で5個までは、品ごとの3個までと2個までの間"); save(fig, "a2903_total5_among_per_item.png", SRC + "。500回の平均")

    # 図3
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); xx = [r["from"] + 49.5 for r in rows]
    ax.plot(xx, [r["total5_%"] for r in rows], color=BLUE, lw=2.2, label="10種の合計で5個まで"); ax.plot(xx, [r["per_item5_%"] for r in rows], color=ORANGE, lw=2.2, label="品ごとに5個まで")
    ax.set_xlim(0, 3000); ax.set_ylim(0, 103); ax.set_xlabel("列の番号（100人ごと）"); ax.set_ylabel("何か買えた人の割合（%）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("2つの数え方の差は、列の後ろで開く"); save(fig, "a2903_by_position.png", SRC + "。500回の平均"); finish(out, t0)


if __name__ == "__main__":
    main()
