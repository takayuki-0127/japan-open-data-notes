"""2776 仮に置いて確かめる手順が要る盤だけを「難しい」とすると、手がかり25個の盤の何%が難しくなり、30個では何%なのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769、答えの盤1,000枚）の、消せるだけ消す途中の盤（どれも答えが1つ）。決まった手順で解いて、
段4（仮に置いて確かめる）が要った盤の割合を、手がかりの数ごとに数える。手がかり k 個の盤は、k 個以下まで消せた答えの盤だけにある。
確かめ：24・28・35個ほか、25個まで消せた盤だけ・消せなかった盤だけで30個を数える、盤を作り直す（seed 2776×100＋1〜5、500枚ずつ）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, ladder, logic_solve, n_clues, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2776
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画165の共通の場、乱数 seed 2769"
R = lambda x, nd=4: round_half_up(x, nd)
KS = tuple(range(22, 36))
N_RE = 500


def level4(boards, ks):
    """盤×手がかりの数：段4 が要れば1、要らなければ0、その個数まで消せなかった盤は −1"""
    A = -np.ones((len(boards), len(ks)), int)
    for j, b in enumerate(boards):
        sn, mk, _ = ladder(b)
        for c, k in enumerate(ks):
            if k in sn:
                assert n_clues(sn[k]) == k
                ok, l, s, v = logic_solve(sn[k]); assert ok and v == b["grid"]
                A[j, c] = l == 4
    return A


def share(x):
    x = np.asarray(x); n = len(x); p = x.mean()
    return {"n": n, "level4": int(x.sum()), "pct": R(p * 100), "se_pt": R(np.sqrt(p * (1 - p) / n) * 100)}


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    A = level4(B, KS); col = {k: A[:, c] for c, k in enumerate(KS)}
    byk = [{"k": k, **share(col[k][col[k] >= 0])} for k in KS]
    get = {r["k"]: r for r in byk}
    r25 = col[25] >= 0
    same = [{"k": k, **share(col[k][r25])} for k in KS if k >= 25]
    r24 = col[24] >= 0
    same24 = [{"k": k, **share(col[k][r24])} for k in KS if k >= 24]
    a30, a25 = col[30][r25], col[25][r25]
    out["main"] = {"k25": get[25], "k30": get[30], "ratio_25_over_30": R(get[25]["pct"] / get[30]["pct"], 2), "diff_pt": R(get[25]["pct"] - get[30]["pct"]),
                   "same843": {"k25": same[0], "k30": same[5], "ratio": R(same[0]["pct"] / same[5]["pct"], 2), "both": int(((a30 == 1) & (a25 == 1)).sum()),
                               "only25": int(((a30 == 0) & (a25 == 1)).sum()), "only30": int(((a30 == 1) & (a25 == 0)).sum()), "neither": int(((a30 == 0) & (a25 == 0)).sum())},
                   "not_reached25_at30": share(col[30][~r25])}
    if (col[28] >= 0).all():
        out["main"]["at28"] = {"reached25": share(col[28][r25]), "not_reached25": share(col[28][~r25])}
    out["by_k"] = byk; out["same_boards_25"] = same; out["same_boards_24"] = same24
    re = []; pool = {k: [col[k][col[k] >= 0]] for k in (25, 30)}
    for m in range(1, 6):
        sd = NO * 100 + m
        A2 = level4(make_field(seed=sd, n=N_RE), (25, 30))
        x25 = A2[A2[:, 0] >= 0, 0]; x30 = A2[A2[:, 1] >= 0, 1]
        pool[25].append(x25); pool[30].append(x30)
        s25, s30 = share(x25), share(x30)
        re.append({"case": f"作り直し（seed {sd}）", "boards": N_RE, "n25": s25["n"], "level4_25": s25["level4"], "pct25": s25["pct"],
                   "n30": s30["n"], "level4_30": s30["level4"], "pct30": s30["pct"], "diff_pt": R(s25["pct"] - s30["pct"])})
    s25, s30 = (share(np.concatenate(pool[k])) for k in (25, 30))
    out["remade"] = re; out["all6"] = {"k25": s25, "k30": s30}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_k.csv", byk)
    write_csv(RES / "same_boards.csv", [{"boards": "25個まで消せた盤", **r} for r in same] + [{"boards": "24個まで消せた盤", **r} for r in same24])
    write_csv(RES / "remade.csv", re)
    write_csv(DATA / "level4_per_board.csv", [{"board": j + 1, **{f"k{k}": ("" if A[j, c] < 0 else int(A[j, c])) for c, k in enumerate(KS)}} for j in range(len(B))])
    figs(byk, same, out, re)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def figs(byk, same, out, re):
    # 図1：手がかりの数ごとの段4 の割合
    fig, ax = plt.subplots(figsize=(10.4, 4.9))
    x = [r["k"] for r in byk]
    ax.bar(x, [r["pct"] for r in byk], color=[ORANGE if k in (25, 30) else LIGHT for k in x], width=0.75)
    for r in byk:
        ax.text(r["k"], r["pct"] + 0.8, f"{r['pct']:.1f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{r['k']}個\n{r['n']:,}枚" for r in byk], fontsize=8); ax.set_ylim(0, 60)
    ax.set_xlabel("手がかりの数と、その個数まで消せた盤の枚数"); ax.set_ylabel("仮に置いて確かめる手順が要る盤（%）")
    save(fig, f"a{NO}_share_by_clues.png", SRC + "。枚数の少ない22・23個は振れが大きい")
    # 図2：同じ843枚で並べる
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    al = [r for r in byk if r["k"] >= 25]
    ax.plot([r["k"] for r in al], [r["pct"] for r in al], "o-", color=GRAY, lw=2, label="その個数まで消せた盤すべて")
    ax.plot([r["k"] for r in same], [r["pct"] for r in same], "s--", color=BLUE, lw=1.6, ms=5, label=f"25個まで消せた{same[0]['n']}枚だけ")
    nr = out["main"]["not_reached25_at30"]
    ax.plot(30, nr["pct"], "D", color=ORANGE, ms=8, label=f"25個まで消せなかった{nr['n']}枚（30個の盤）")
    ax.set_ylim(0, 45); ax.set_xticks(range(25, 36)); ax.set_xlabel("手がかりの数（個）"); ax.set_ylabel("仮に置いて確かめる手順が要る盤（%）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_same_boards.png", SRC)
    # 図3：作り直し
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    rows = [("場（1,000枚）", out["main"]["k25"]["pct"], out["main"]["k30"]["pct"])] + [(r["case"].replace("作り直し（", "").replace("）", ""), r["pct25"], r["pct30"]) for r in re]
    xx = np.arange(len(rows)); w = 0.38
    ax.bar(xx - w / 2, [r[1] for r in rows], w, color=ORANGE, label="手がかり25個"); ax.bar(xx + w / 2, [r[2] for r in rows], w, color=BLUE, label="手がかり30個")
    for i, r in enumerate(rows):
        ax.text(i - w / 2, r[1] + 0.7, f"{r[1]:.1f}", ha="center", fontsize=8.5); ax.text(i + w / 2, r[2] + 0.7, f"{r[2]:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx, [r[0] for r in rows], fontsize=8.5); ax.set_ylim(0, 58); ax.set_ylabel("仮に置いて確かめる手順が要る盤（%）")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, f"a{NO}_remade.png", SRC + "。作り直しは500枚ずつ")


if __name__ == "__main__":
    main()
