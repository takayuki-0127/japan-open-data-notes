"""2626 ロックを表全体に1つから、データの塊100個ごとに分けると、よく触るデータに偏った処理では、待つ件の割合は
100分の1になるのか、何分の1にとどまるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。1秒400件・1時間・触るデータ1件、来た順に並んで待つ決まり。
表全体に1つのロックと、塊（データの番号を100で割った商、塊100個）ごとのロックで、待つ件の割合を比べる。
比べる式：塊 b に来る割合を p_b とすると、待つ件の割合は ρ×Σp_b²（ρ＝0.8）。偏りがなければ Σp_b²＝1/100。
確かめ：偏りのない処理（s＝0）、塊10個・1,000個、偏りの強さ s＝0.7・1.1、場の作り直し（seed 262601〜262603）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from common import (make_field, fifo_single, field_check, FIELD_EXPECTED, popularity, rank_to_item, q_inv,
                    HOLD_MEAN, N_ITEMS, BLOCK, T_SEC, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2626
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画153の共通の場、乱数 seed 2625）"
RHO = 400 / 1000 * HOLD_MEAN


def block_share(s=0.9, size=BLOCK, seed=2625):
    """塊（番号÷size の商）ごとの、処理が来る割合（式）"""
    p = popularity(s)
    return np.bincount(rank_to_item(seed) // size, weights=p, minlength=N_ITEMS // size)


def compare(F, size, s=0.9, seed=2625):
    t, S, it = F["t"], F["S"], F["item"][:, 0]
    a = fifo_single(t, S)["wait"]
    b = fifo_single(t, S, it // size)["wait"]
    pb = block_share(s, size, seed)
    sq = float((pb ** 2).sum())
    return {"table_waited_pct": float((a > 0).mean() * 100), "block_waited_pct": float((b > 0).mean() * 100),
            "ratio": float((a > 0).mean() / (b > 0).mean()),
            "formula_block_waited_pct": float(RHO * sq * 100), "formula_ratio": 1 / sq,
            "table_wait_mean": float(a.mean()), "block_wait_mean": float(b.mean()),
            "top_block_share_pct": float(pb.max() * 100), "n_blocks": N_ITEMS // size}, a, b


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値：表全体に1つ と 塊100個 ----
    F = make_field(400)
    m, wa, wb = compare(F, BLOCK)
    it = F["item"][:, 0]
    blk = it // BLOCK
    pb = block_share()
    n_b = np.bincount(blk, minlength=100)
    wn_b = np.bincount(blk[wb > 0], minlength=100)
    order = np.argsort(-pb, kind="stable")
    r2i = rank_to_item()
    top3_blocks = [int(x) for x in order[:3]]
    m["top_blocks"] = []
    for b in order[:5]:
        ranks_in = np.flatnonzero((r2i // BLOCK) == b)
        m["top_blocks"].append({"block": int(b), "share_pct": float(pb[b] * 100), "tx_pct": float(n_b[b] / len(it) * 100),
                                "waited_pct_in_block": float(wn_b[b] / n_b[b] * 100),
                                "share_of_waited_pct": float(wn_b[b] / wn_b.sum() * 100),
                                "best_rank_in_block": int(ranks_in.min() + 1)})
    m["waited_share_top3_blocks_pct"] = float(wn_b[order[:3]].sum() / wn_b.sum() * 100)
    m["tx_share_top3_blocks_pct"] = float(pb[order[:3]].sum() * 100)
    m["sum_pb2"] = float((pb ** 2).sum())
    m["uniform_sum_pb2"] = 1 / 100
    m["block_wait_q99"] = float(q_inv(wb, 0.99))
    m["table_wait_q99"] = float(q_inv(wa, 0.99))
    m["wait_mean_ratio"] = m["table_wait_mean"] / m["block_wait_mean"]
    m["blocks_with_waits"] = int((wn_b > 0).sum())
    out["main"] = m
    with open(DATA / "by_block.csv", "w", encoding="utf-8") as f:
        f.write("block,share_formula_pct,tx,tx_pct,waited,waited_pct_in_block,share_of_waited_pct\n")
        for b in range(100):
            f.write(f"{b},{pb[b] * 100:.6f},{n_b[b]},{n_b[b] / len(it) * 100:.6f},{wn_b[b]},"
                    f"{(wn_b[b] / n_b[b] * 100 if n_b[b] else 0):.6f},{wn_b[b] / wn_b.sum() * 100:.6f}\n")
    del F, wa, wb
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：塊の数・偏りの強さ・偏りなし・作り直し ----
    rob = [{"variant": "共通の場（塊100個、s＝0.9）", **{k: v for k, v in m.items() if not isinstance(v, (list, dict))}}]
    F = make_field(400)
    for size, nm in ((1000, "塊10個"), (10, "塊1,000個")):
        r, _, _ = compare(F, size)
        rob.append({"variant": nm, **r})
        print(nm, round(time.time() - t0, 1))
    del F
    for s, nm in ((0.0, "偏りなし（s＝0）"), (0.7, "偏りの強さ s＝0.7"), (1.1, "偏りの強さ s＝1.1")):
        F = make_field(400, s=s)
        r, _, _ = compare(F, BLOCK, s=s)
        rob.append({"variant": nm, **r})
        del F
        print(nm, round(time.time() - t0, 1))
    for k in (1, 2, 3):
        sd = NO * 100 + k
        F = make_field(400, seed=sd)
        r, _, _ = compare(F, BLOCK, seed=sd)
        rob.append({"variant": f"作り直し seed {sd}", **r})
        del F
        print(sd, round(time.time() - t0, 1))
    keys = ["variant", "n_blocks", "table_waited_pct", "block_waited_pct", "ratio", "formula_block_waited_pct",
            "formula_ratio", "table_wait_mean", "block_wait_mean", "top_block_share_pct"]
    rob = [{k: r[k] for k in keys} for r in rob]
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")

    # ---- 図1：待つ件の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    labs = ["表全体に1つ", "塊100個\n（100分の1なら）", "塊100個\n（式 ρ×Σp_b²）", "塊100個\n（この場の1時間）"]
    vals = [m["table_waited_pct"], m["table_waited_pct"] / 100, m["formula_block_waited_pct"], m["block_waited_pct"]]
    cols = [GRAY, LIGHT, GRAY, ORANGE]
    ax.bar(range(4), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.15, f"{v:.3f}%", ha="center", fontsize=9.5)
    ax.set_yscale("log"); ax.set_ylim(0.3, 300)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylabel("待つ件の割合（%、対数の目盛り）")
    ax.set_title(f"塊100個に分けても、待つ件は{m['ratio']:.1f}分の1にとどまる")
    save(fig, f"a{NO}_waited_share.png", SRC + "。1秒400件・1時間・触るデータ1件")

    # ---- 図2：塊ごとの来る割合と、待った件の内わけ ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    k = 20
    x = np.arange(k)
    ax.bar(x - 0.2, pb[order[:k]] * 100, width=0.4, color=GRAY, label="処理が来る割合（式）")
    ax.bar(x + 0.2, wn_b[order[:k]] / wn_b.sum() * 100, width=0.4, color=ORANGE, label="待った件のうちの割合（1時間）")
    ax.axhline(1.0, color=INK, lw=0.8, ls="--")
    ax.text(k - 0.5, 1.9, "偏りがないときの1塊（1%）", ha="right", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([str(int(b)) for b in order[:k]], fontsize=8.5)
    ax.set_xlabel("塊の番号（処理が来る割合の大きい順に20個）"); ax.set_ylabel("割合（%）")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("よく触るデータの入った塊に、待った件が集まる")
    save(fig, f"a{NO}_by_block.png", SRC + "。塊＝データの番号を100で割った商")

    # ---- 図3：塊の数・偏りの強さを変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    rr = rob
    labs3 = [r["variant"].replace("（", "\n（") for r in rr]
    y = np.arange(len(rr))[::-1]
    ax.barh(y, [r["ratio"] for r in rr], color=[ORANGE] + [LIGHT] * (len(rr) - 1), height=0.6, label="この場の1時間")
    ax.plot([r["formula_ratio"] for r in rr], y, "o", color=INK, ms=4, label="式 1÷Σp_b²")
    for yi, r in zip(y, rr):
        ax.text(max(r["ratio"], r["formula_ratio"]) * 1.15, yi, f"{r['ratio']:.1f}分の1（塊{r['n_blocks']:,}個）",
                va="center", fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlim(1, 3000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y); ax.set_yticklabels(labs3, fontsize=8.5)
    ax.set_xlabel("表全体に1つと比べて、待つ件の割合が何分の1になったか（対数の目盛り）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("偏りがなければ塊の数どおり、偏るほど届かない")
    save(fig, f"a{NO}_robust.png", SRC + "。作り直しは seed 262601〜262603")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
