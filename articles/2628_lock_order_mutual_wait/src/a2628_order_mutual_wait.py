"""2628 2つのロックを取る順がばらばらだと、1秒1,000件で1時間に互いに待ち合う組は何回でき、
取る順をデータの番号の順にそろえると何回になるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。1秒1,000件・1時間（make_field(1000)）、1件ずつのロック、触るデータ2件。
ばらばら＝③で引いた順に取る。そろえる＝番号の小さい順に取る。1つ取ったら仕事の時間÷(ロックの数) 進めて次を取り、
最後を取ったあと残りを済ませて全部を一度に外す。取りにいったロックの持ち主をたどって自分に戻ったら「互いに待ち合う」と数え、
取りにいった側をやり直す（どちらの順でも同じ確かめをする）。そろえた順では作りどおり0回。
確かめ：1秒400件・1時間、K＝3、やり直すまでに1ms あける、場の作り直し（seed 262801〜262805）。重い確かめは最初の10分で回す。
回数は1時間を1回流しただけの数えなので、10分ごとの回数と作り直した場の回数で振れを見る。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, sim_locks, locksets, lock_count, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2628
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画153の共通の場、乱数 seed 2625）"


def prep(rate, seconds, K=2, seed=2625):
    F = make_field(rate, seconds, seed=seed)
    out = {"t": F["t"], "S": F["S"], "Ld": locksets(F["item"], K, "drawn"), "Ls": locksets(F["item"], K, "sorted"),
           "rank": F["rank"][:, :K].astype(np.int16)}
    del F
    return out


def summ(r, t):
    return {"deadlocks": int(r["deadlocks"]), "aborts_tx": int((r["aborts"] > 0).sum()),
            "aborts_tx_pct": float((r["aborts"] > 0).mean() * 100), "waited_pct": float(r["waited"].mean() * 100),
            "wait_mean": float(r["wait"].mean()), "resp_mean": float((r["end"] - t).mean()),
            "lost_total_ms": float(r["lost"].sum()), "n_done": int(r["n_done"])}


def per_bin(r, t, width_ms):
    """互いに待ち合った回数を、やり直した処理の来た時刻で区切って数える（1回の待ち合いで1件がやり直す）"""
    nb = int(np.ceil(t[-1] / width_ms)) if len(t) else 0
    b = np.minimum((t // width_ms).astype(int), nb - 1)
    return np.bincount(b, weights=r["aborts"], minlength=nb).astype(int).tolist()


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値：1秒1,000件・1時間・2件 ----
    P = prep(1000, 3600)
    t = P["t"]
    a = sim_locks(P["S"], P["Ld"], t=t, deadlock=True)
    print("drawn", round(time.time() - t0, 1))
    m_d = summ(a, t)
    bins10 = per_bin(a, t, 600_000.0)
    bins1 = per_bin(a, t, 60_000.0)
    ab = a["aborts"] > 0
    rk = P["rank"][ab]
    two = lock_count(P["Ld"]) == 2
    m_d["two_locks_tx_pct"] = float(two.mean() * 100)
    m_d["aborted_both_top10_pct"] = float(((rk < 10).all(axis=1)).mean() * 100)
    m_d["aborted_both_top100_pct"] = float(((rk < 100).all(axis=1)).mean() * 100)
    m_d["aborted_tx_aborts_max"] = int(a["aborts"].max())
    m_d["drawn_reverse_pair_tx_pct"] = float((two & (P["Ld"][:, 0] > P["Ld"][:, 1])).mean() * 100)
    top_pairs = {}
    for x, y in rk.tolist():
        k = (min(x, y) + 1, max(x, y) + 1)
        top_pairs[k] = top_pairs.get(k, 0) + 1
    m_d["aborted_rank_pairs_top5"] = [{"ranks": list(k), "count": v}
                                      for k, v in sorted(top_pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
    del a
    b = sim_locks(P["S"], P["Ls"], t=t, deadlock=True)
    print("sorted", round(time.time() - t0, 1))
    m_s = summ(b, t)
    del b
    main_ = {"n_tx": int(len(t)), "drawn": m_d, "sorted": m_s,
             "drawn_per_10min": bins10, "drawn_per_10min_min": min(bins10), "drawn_per_10min_max": max(bins10),
             "drawn_per_10min_mean": float(np.mean(bins10)),
             "drawn_per_1min_max": max(bins1), "drawn_per_1min_zero_minutes": int(sum(1 for x in bins1 if x == 0)),
             "drawn_per_1min_mean": float(np.mean(bins1))}
    out["main"] = main_
    with open(DATA / "deadlocks_per_minute.csv", "w", encoding="utf-8") as f:
        f.write("minute_from,minute_to,deadlocks_drawn\n")
        for i, c in enumerate(bins1):
            f.write(f"{i},{i + 1},{c}\n")
    del P
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    # 1秒400件・1時間
    P = prep(400, 3600)
    for nm, L in (("ばらばら", P["Ld"]), ("番号の順", P["Ls"])):
        r = sim_locks(P["S"], L, t=P["t"], deadlock=True)
        rob.append({"variant": "1秒400件・1時間・2件", "order": nm, "seconds": 3600, **summ(r, P["t"])})
        del r
    del P
    print("rate400", round(time.time() - t0, 1))
    # 最初の10分（1秒1,000件）：2件（主な値の場の最初の10分）、K＝3、やり直すまでに1ms
    P = prep(1000, 600)
    for nm, L, dly in (("ばらばら", P["Ld"], 0.0), ("番号の順", P["Ls"], 0.0), ("ばらばら・1ms あけてやり直す", P["Ld"], 1.0)):
        r = sim_locks(P["S"], L, t=P["t"], deadlock=True, retry_delay=dly)
        rob.append({"variant": "1秒1,000件・最初の10分・2件", "order": nm, "seconds": 600, **summ(r, P["t"])})
        del r
    del P
    print("10min K2", round(time.time() - t0, 1))
    P = prep(1000, 600, K=3)
    for nm, L in (("ばらばら", P["Ld"]), ("番号の順", P["Ls"])):
        r = sim_locks(P["S"], L, t=P["t"], deadlock=True)
        rob.append({"variant": "1秒1,000件・最初の10分・3件", "order": nm, "seconds": 600, **summ(r, P["t"])})
        del r
    del P
    print("10min K3", round(time.time() - t0, 1))
    # 場の作り直し（seed 262801〜262805、1秒1,000件・最初の10分・2件・ばらばら）
    for k in range(1, 6):
        sd = NO * 100 + k
        P = prep(1000, 600, seed=sd)
        r = sim_locks(P["S"], P["Ld"], t=P["t"], deadlock=True)
        rob.append({"variant": f"作り直し seed {sd}・1秒1,000件・最初の10分・2件", "order": "ばらばら", "seconds": 600,
                    **summ(r, P["t"])})
        del r, P
        print(sd, round(time.time() - t0, 1))
    out["robust"] = rob
    reb = [r["deadlocks"] for r in rob if r["variant"].startswith("作り直し")]
    out["spread"] = {"main_per_10min": bins10, "rebuild_10min": reb,
                     "all_10min_min": min(bins10 + reb), "all_10min_max": max(bins10 + reb),
                     "all_10min_mean": float(np.mean(bins10 + reb))}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = list(rob[0].keys())
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")

    # ---- 図1：1時間の互いに待ち合った回数 ----
    r400 = [r for r in rob if r["variant"] == "1秒400件・1時間・2件"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["1秒1,000件\nばらばら", "1秒1,000件\n番号の順", "1秒400件\nばらばら", "1秒400件\n番号の順"]
    vals = [m_d["deadlocks"], m_s["deadlocks"], r400[0]["deadlocks"], r400[1]["deadlocks"]]
    ax.bar(range(4), vals, color=[ORANGE, BLUE, LIGHT, BLUE], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, f"{v}回", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.2); ax.set_ylabel("1時間に互いに待ち合った回数")
    ax.set_title("取る順を番号の順にそろえると0回（作りどおり）")
    save(fig, f"a{NO}_deadlocks.png", SRC + "。触るデータ2件、1件ずつのロック、1時間を1回流した数え")

    # ---- 図2：10分ごとの回数と、作り直した場の10分の回数（振れ） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x1 = np.arange(6)
    ax.bar(x1, bins10, color=ORANGE, width=0.6, label="主な値の1時間を10分ごとに")
    x2 = np.arange(7, 12)
    ax.bar(x2, reb, color=LIGHT, width=0.6, label="場を作り直した最初の10分")
    for xx, v in list(zip(x1, bins10)) + list(zip(x2, reb)):
        ax.text(xx, v + 0.6, str(v), ha="center", fontsize=9)
    ax.axhline(m_d["deadlocks"] / 6, color=INK, lw=0.8, ls="--")
    ax.text(14.1, m_d["deadlocks"] / 6 + 0.8, f"1時間{m_d['deadlocks']}回÷6", ha="right", va="bottom", fontsize=8.5)
    ax.set_xticks(list(x1) + list(x2))
    ax.set_xticklabels([f"{i * 10}〜\n{i * 10 + 10}分" for i in range(6)] + [f"seed\n{NO * 100 + k}" for k in range(1, 6)], fontsize=8)
    ax.set_xlim(-0.7, 14.2)
    ax.set_ylim(0, max(bins10 + reb) * 1.25); ax.set_ylabel("10分に互いに待ち合った回数（ばらばら）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("回数は少なく、10分ごとにも場ごとにも振れる")
    save(fig, f"a{NO}_spread.png", SRC + "。1秒1,000件・触るデータ2件・ばらばらの順")

    # ---- 図3：置き方を変えた確かめ（最初の10分） ----
    rr = [r for r in rob if r["seconds"] == 600 and not r["variant"].startswith("作り直し")]
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    labs3 = [f"{r['variant'].replace('1秒1,000件・最初の10分・', '')}・{r['order']}" for r in rr]
    y = np.arange(len(rr))[::-1]
    vals3 = [r["deadlocks"] for r in rr]
    ax.barh(y, vals3, color=[BLUE if r["order"] == "番号の順" else ORANGE for r in rr], height=0.6)
    for yi, v, r in zip(y, vals3, rr):
        ax.text(v + max(vals3) * 0.02, yi, f"{v}回（待つ件 {r['waited_pct']:.2f}%）", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labs3, fontsize=9)
    ax.set_xlim(0, max(vals3) * 1.5); ax.set_xlabel("最初の10分に互いに待ち合った回数")
    ax.set_title("3件でも、1ms あけても、番号の順なら0回")
    save(fig, f"a{NO}_robust.png", SRC + "。1秒1,000件、来る時刻が600秒より前の処理")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
