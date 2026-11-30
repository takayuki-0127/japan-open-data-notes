"""1735 選ぶ値が少ない列では、衝突で「消えた」編集のうち、同じ値で上書きされて表の値が変わらないものは何割あるか（企画78の共通の場）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, conflicts, summarize,
                    field_check, qpoint, N_DAYS)

SEED = 1735
S_LIST = [2, 3, 5]
S_MAIN = 3
N_REDRAW = 200
SKEW_P = [0.6, 0.3, 0.1]          # 確かめ：3通りの選ばれ方に偏りがあるとき（この記事で決めた）
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1735）"
t0 = time.time()

chk, cf, sm = field_check(make_field())
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))
fd = make_field()
ed = fd["edits"]
N = ed["t"].size
choice = ed["col"] < 5                    # 列1〜5（col は 0 始まり）が選ぶ値の列
n_choice = int(choice.sum())


def overwriters(cf):
    """消えた編集ごとに、それを上書きした衝突の相手（後に着いた方）を全部と、最初に上書きした1つを返す。
    最初＝着いた時刻が早い方（同じ時刻なら端末の記号の小さい方が先に入り、先に上書きする）"""
    a, b, arr = cf["pair_a"], cf["pair_b"], cf["arr"]
    term = ed["term"]
    a_first = (arr[a] < arr[b]) | ((arr[a] == arr[b]) & (term[a] < term[b]))
    lost = np.where(a_first, a, b); over = np.where(a_first, b, a)
    allmap, first = {}, {}
    for x, y in zip(lost.tolist(), over.tolist()):
        allmap.setdefault(x, []).append(y)
    for x, ys in allmap.items():
        first[x] = min(ys, key=lambda y: (arr[y], term[y]))
    return allmap, first


def make_values(rng, s, p=None):
    """値：列1〜5 は s 通りから（編集の順＝1日の時刻の順に引く）、列6〜10 は毎回違う値（編集の番号から作る）"""
    v = -1 - np.arange(N)                     # 毎回違う値
    if p is None:
        v[choice] = rng.integers(0, s, n_choice)
    else:
        v[choice] = rng.choice(s, n_choice, p=p)
    return v


def count(vals, allmap, first, cf):
    lost = np.array(sorted(first))
    lc = choice[lost]
    same_first = np.array([vals[x] == vals[first[x]] for x in lost])
    same_any = np.array([any(vals[x] == vals[y] for y in allmap[x]) for x in lost])
    # 衝突のまとまりのうち、入った編集がみな同じ値のもの（表の値は、衝突の前に戻れば変わらない）
    roots, nodes = cf["roots"], cf["nodes"]
    grp = {}
    for nd, rt in zip(nodes.tolist(), roots.tolist()):
        grp.setdefault(rt, []).append(nd)
    allsame = [len(set(vals[g].tolist())) == 1 for g in grp.values()]
    choice_cluster = [bool(choice[g[0]]) for g in grp.values()]
    return {"lost": int(lost.size), "lost_choice_cols": int(lc.sum()), "lost_free_cols": int((~lc).sum()),
            "same_first": int(same_first.sum()), "same_first_choice": int(same_first[lc].sum()),
            "same_first_pct_all": float(100 * same_first.mean()),
            "same_first_pct_choice": float(100 * same_first[lc].mean()),
            "same_any": int(same_any.sum()), "same_any_pct_choice": float(100 * same_any[lc].mean()),
            "conflicts": len(grp), "conflicts_choice_cols": int(sum(choice_cluster)),
            "conflicts_all_same": int(sum(allsame)),
            "conflicts_all_same_pct_choice": float(100 * sum(allsame) / max(sum(choice_cluster), 1)),
            "lost_real_change": int(lost.size - same_first.sum())}, same_first, lost


allmap, first = overwriters(cf)
rows, keep = [], {}
for s in S_LIST:
    vals = make_values(np.random.default_rng(SEED), s)       # s ごとに種1735の生成器を作り直す
    r, same, lost = count(vals, allmap, first, cf)
    r.update({"s": s, "guide_pct_choice": 100 / s,
              "guide_pct_all": 100 / s * r["lost_choice_cols"] / r["lost"]})
    rows.append(r); keep[s] = (vals, same, lost)
tab = pd.DataFrame(rows)
# 確かめ：3通りの選ばれ方に偏り（0.6・0.3・0.1）
vals_k = make_values(np.random.default_rng(SEED), 3, SKEW_P)
rk, _, _ = count(vals_k, allmap, first, cf)
rk.update({"p": SKEW_P, "guide_pct_choice": 100 * float(np.sum(np.square(SKEW_P)))})

# 確かめ：送る間隔 300秒（3台以上の重なりが増える。値は s＝3 のまま、編集の値は同じ）
cf300 = conflicts(fd, interval=300.0)
am3, f3 = overwriters(cf300)
r300, _, _ = count(keep[S_MAIN][0], am3, f3, cf300)
by_terms300 = {}
for rr in summarize(fd, cf300)["clusters"]:
    by_terms300[rr["terms"]] = by_terms300.get(rr["terms"], 0) + 1

# 確かめ：値だけを200回引き直す（s＝3。種1735の生成器を1つ作り、続けて引く。1回目は主な結果と同じ）
rng = np.random.default_rng(SEED)
rd = []
for i in range(N_REDRAW):
    v = make_values(rng, S_MAIN)
    r, _, _ = count(v, allmap, first, cf)
    rd.append({"draw": i + 1, "same_first_pct_choice": r["same_first_pct_choice"], "same_first_pct_all": r["same_first_pct_all"],
               "same_first": r["same_first"], "conflicts_all_same_pct_choice": r["conflicts_all_same_pct_choice"]})
rd = pd.DataFrame(rd)
rs = {}
for c in ["same_first_pct_choice", "same_first_pct_all", "conflicts_all_same_pct_choice"]:
    v = rd[c].to_numpy()
    rs[c] = {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
             "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max())}
rs["draw1_equals_main"] = bool(rd.same_first.iloc[0] == tab.set_index("s").loc[S_MAIN, "same_first"])

# ---- 書き出し ----
tab.to_csv(RES / "by_s.csv", index=False)
rd.to_csv(RES / "redraw200.csv", index=False)
vals3, same3, lost3 = keep[S_MAIN]
pd.DataFrame({"day": ed["day"][lost3] + 1, "row": ed["row"][lost3], "col": ed["col"][lost3] + 1,
              "term": [f"P{k + 1:02d}" for k in ed["term"][lost3]], "ms": ed["tms"][lost3],
              "value": vals3[lost3], "over_term": [f"P{ed['term'][first[x]] + 1:02d}" for x in lost3],
              "over_ms": [int(ed["tms"][first[x]]) for x in lost3], "over_value": [int(vals3[first[x]]) for x in lost3],
              "same_value": same3}).to_csv(DATA / "lost_edits_s3.csv", index=False)
out = {"field_check": chk, "n_edits": int(N), "n_choice_col_edits": n_choice, "by_s": rows, "skew_check": rk,
       "interval300_s3": {**r300, "by_terms": {str(k): v for k, v in sorted(by_terms300.items())}},
       "redraw200_s3": rs}

# ---- 図1：s ごとの、選ぶ値の列の消えた編集のうち同じ値で上書きされた割合 ----
fig, ax = plt.subplots(figsize=(6.8, 4.2))
x = np.arange(len(S_LIST))
v = tab.same_first_pct_choice.to_numpy(); g = tab.guide_pct_choice.to_numpy()
ax.bar(x - 0.18, v, width=0.36, color=BLUE, label="数えた割合（場の250日）")
ax.bar(x + 0.18, g, width=0.36, color=LIGHT, label="1÷選べる値の数（作りどおり）")
for i in range(len(S_LIST)):
    ax.text(i - 0.18, v[i] + 1, f"{v[i]:.2f}%", ha="center", fontsize=9, color=INK)
    ax.text(i + 0.18, g[i] + 1, f"{g[i]:.2f}%", ha="center", fontsize=9, color=GRAY)
ax.set_xticks(x, [f"{s}通りから選ぶ" for s in S_LIST]); ax.set_ylim(0, 62)
ax.set_ylabel("同じ値で上書きされた割合（%）")
ax.set_xlabel(f"列1〜5（選ぶ値の列）で消えた編集{int(tab.lost_choice_cols.iloc[0])}件のうち")
ax.set_title("選べる値が少ないほど、表の値の変わらない「消えた」が多い")
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1735_share_by_s.png", SRC)

# ---- 図2：s＝3 の消えた編集の内訳（件数） ----
m = tab.set_index("s").loc[S_MAIN]
fig, ax = plt.subplots(figsize=(7.4, 2.8))
parts = [("選ぶ値の列で\n同じ値で上書き", m.same_first_choice, GREEN),
         ("選ぶ値の列で\n違う値で上書き", m.lost_choice_cols - m.same_first_choice, BLUE),
         ("毎回違う値の列\n（列6〜10）", m.lost_free_cols, GRAY)]
left = 0
for lab, n, col in parts:
    ax.barh([0], [n], left=left, height=0.6, color=col)
    ax.text(left + n / 2, 0, f"{lab}\n{int(n)}件", ha="center", va="center", fontsize=9, color="white")
    left += n
ax.set_xlim(0, left * 1.02); ax.set_ylim(-0.5, 0.5); ax.set_yticks([])
ax.set_xlabel(f"消えた編集の件数（場の250日、合わせて{int(m.lost)}件、列1〜5 は3通りから選ぶとき）")
ax.set_title("「消えた」編集のうち、同じ値で上書きされて表の値が変わらなかったもの", fontsize=11.5)
save(fig, "a1735_breakdown_s3.png", SRC, y=-0.13)

# ---- 図3：値を200回引き直したときの割合（s＝3） ----
fig, ax = plt.subplots(figsize=(6.8, 4))
ax.hist(rd.same_first_pct_choice, bins=20, color=BLUE)
ax.axvline(100 / 3, color=ORANGE, ls="--", label="1÷3＝33.33%（作りどおり）")
ax.set_xlabel("選ぶ値の列の消えた編集のうち、同じ値で上書きされた割合（%）"); ax.set_ylabel("回数")
ax.set_title("値だけを200回引き直したときの振れ（3通りから選ぶ）")
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1735_redraw.png", SRC)

json.dump(out, open(RES / "a1735_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(tab.to_string()); print(json.dumps({k: out[k] for k in ["skew_check", "interval300_s3", "redraw200_s3"]},
                                         ensure_ascii=False, indent=1, default=float))
print("run_sec", round(time.time() - t0, 1))
