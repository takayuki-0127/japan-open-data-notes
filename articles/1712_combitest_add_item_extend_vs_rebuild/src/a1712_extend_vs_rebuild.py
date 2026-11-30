"""1712 項目が1つ増えたあと、前のテストに足して作るか、作り直すかで、件数はどれだけ違うのか？
企画76の共通の場（種1701）の基本のテストを使い、場面の乱数は種1712。"""
import json, time, collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as C
from common import BLUE, ORANGE, GRAY, GREEN, LIGHT, save

T0 = time.time()
SEED = 1712
REPS = 100
SRC = "出典：架空のプログラムの設定（10項目に項目11を足す）。作成者が乱数で作成、共通の場 seed 1701、場面 seed 1712"

field = C.make_field()
check = C.field_check(field)
assert check["matches_expected"], check
base = field["base"]


def attach(old, L11, rule="most"):
    """前のテストの1件ずつ（上から順）に項目11の値を付ける。
    most：まだ含まない組（項目11とほかの項目の組）がいちばん多くなる値（同じなら小さい値）。fixed：全部値1"""
    unc = {j: np.ones((C.LEVELS[j], L11), bool) for j in range(10)}
    rows = []
    for row in old:
        if rule == "most":
            sc = [sum(bool(unc[j][row[j], v]) for j in range(10)) for v in range(L11)]
            v = int(np.argmax(sc))
        else:
            v = 0
        for j in range(10):
            unc[j][row[j], v] = False
        rows.append(np.append(row, v))
    left = int(sum(u.sum() for u in unc.values()))
    return np.array(rows, np.int64), left


def extend(rng, old, L11, rule="most"):
    st, left = attach(old, L11, rule)
    t = C.build_cover(rng, C.LEVELS + [L11], start=st)
    return t, left


def same_as_old(new, old):
    """作り直したテストのうち、項目1〜10 が前のテストのどれかと同じ形の件数"""
    olds = {tuple(r) for r in old}
    return int(sum(tuple(r[:10]) in olds for r in new))


def stats(x):
    x = np.asarray(x)
    c = collections.Counter(int(v) for v in x)
    return {"mean": round(float(x.mean()), 2), "min": int(x.min()), "max": int(x.max()),
            "dist": {str(k): c[k] for k in sorted(c)}}


rng = np.random.default_rng(SEED)
lv = C.LEVELS + [3]
st, left3 = attach(base, 3)
ext, reb, naive, ext_b, b10, reuse = [], [], [], [], [], []
for r in range(REPS):                                   # ① 前のテストに足す
    t, _ = extend(rng, base, 3)
    ext.append(len(t))
for r in range(REPS):                                   # ② 11項目で作り直す
    t = C.build_cover(rng, lv)
    reb.append(len(t)); reuse.append(same_as_old(t, base))
for r in range(REPS):                                   # 確かめ：項目11 を前のテストで全部値1にしてから足す
    t, _ = extend(rng, base, 3, "fixed")
    naive.append(len(t))
for r in range(REPS):                                   # 確かめ：前のテスト（10項目）も作り直してから①
    old = C.build_cover(rng)
    t, _ = extend(rng, old, 3)
    b10.append(len(old)); ext_b.append(len(t))
_, left_naive = attach(base, 3, "fixed")

lev_rows = []
for L11 in (2, 3, 4):                                   # 確かめ：項目11 の通り数
    if L11 == 3:
        e, b = ext, reb
    else:
        e = [len(extend(rng, base, L11)[0]) for _ in range(REPS)]
        b = [len(C.build_cover(rng, C.LEVELS + [L11])) for _ in range(REPS)]
    _, lf = attach(base, L11)
    lev_rows.append({"levels11": L11, "all_combos": int(np.prod(C.LEVELS + [L11])), "pairs": C.n_tuples(C.LEVELS + [L11]),
                     "left_after_attach": lf, "extend_mean": round(float(np.mean(e)), 2), "extend_min": int(min(e)),
                     "extend_max": int(max(e)), "rebuild_mean": round(float(np.mean(b)), 2), "rebuild_min": int(min(b)),
                     "rebuild_max": int(max(b)),
                     "rebuild_lt_extend_pct": round(100 * float(np.mean(np.array(b) < np.mean(e))), 1)})
lev_df = pd.DataFrame(lev_rows)

ext_b_diff = np.array(ext_b) - np.array(b10)
main = {
    "field_check": check,
    "counts": {"all_combos_10": int(np.prod(C.LEVELS)), "all_combos_11": int(np.prod(lv)),
               "all_combos_ratio": round(float(np.prod(lv) / np.prod(C.LEVELS)), 3),
               "pairs_10": C.n_tuples(), "pairs_11": C.n_tuples(lv), "pairs_added": C.n_tuples(lv) - C.n_tuples()},
    "attach": {"pairs_left_after_attach": left3, "pairs_left_after_attach_all_value1": left_naive,
               "item11_values_in_old_tests": {str(v + 1): int((st[:, 10] == v).sum()) for v in range(3)}},
    "extend": stats(ext),
    "rebuild": stats(reb),
    "rebuild_minus_extend_mean": round(float(np.mean(reb) - np.mean(ext)), 2),
    "rebuild_ge_extend_pct": round(100 * float(np.mean(np.array(reb) >= np.mean(ext))), 1),
    "rebuild_lt_extend_pct": round(100 * float(np.mean(np.array(reb) < np.mean(ext))), 1),
    "rebuild_reuse_old_tests": stats(reuse),
    "check_attach_all_value1": stats(naive),
    "check_rebuilt_old_then_extend": {"old_tests": stats(b10), "after": stats(ext_b), "added": stats(ext_b_diff)},
    "check_levels11": lev_rows,
}
with open(C.RES / "a1712_main.json", "w", encoding="utf-8") as fp:
    json.dump(main, fp, ensure_ascii=False, indent=1)
lev_df.to_csv(C.RES / "by_levels11.csv", index=False, encoding="utf-8")
pd.DataFrame({"rep": range(1, REPS + 1), "extend": ext, "rebuild": reb, "rebuild_same_as_old": reuse,
              "extend_all_value1": naive, "old_rebuilt_10": b10, "old_rebuilt_then_extend": ext_b}).to_csv(
    C.RES / "counts_100.csv", index=False, encoding="utf-8")
pd.DataFrame(st + 1, columns=[f"item{i + 1}" for i in range(11)]).rename_axis("test").rename(index=lambda x: x + 1).to_csv(
    C.DATA / "base_tests_with_item11.csv", encoding="utf-8")

# ---- 図1：件数の比べ（100回の平均と最小〜最大）
labels = ["① 前のテスト20件に\n足す", "② 11項目で\n作り直す", "確かめ：項目11を\n全部値1にして足す", "確かめ：前のテストも\n作り直してから足す"]
ss = [main["extend"], main["rebuild"], main["check_attach_all_value1"], main["check_rebuilt_old_then_extend"]["after"]]
m = [s["mean"] for s in ss]
fig, ax = plt.subplots(figsize=(9, 4.4))
bb = ax.bar(range(4), m, color=[ORANGE, BLUE, GRAY, LIGHT])
ax.errorbar(range(4), m, yerr=[[a - s["min"] for a, s in zip(m, ss)], [s["max"] - a for a, s in zip(m, ss)]],
            fmt="none", ecolor="#333333", capsize=5)
for r, v, s in zip(bb, m, ss):
    ax.text(r.get_x() + r.get_width() * 0.6, v + 0.3, f"{v:g}件\n({s['min']}〜{s['max']})", ha="left", va="bottom", fontsize=9)
ax.axhline(20, color=GRAY, ls=":", lw=1)
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9); ax.set_ylim(0, 32)
ax.set_ylabel("2つずつの組436組を全部含む件数")
ax.set_title("前のテストに足すと21件、作り直すと平均20.42件だった", fontsize=12)
save(fig, "a1712_counts.png", SRC + "\n棒は100回の平均、線は最小〜最大。点線は前のテストの20件", y=-0.05)

# ---- 図2：作り直した100回の件数の分布
fig, ax = plt.subplots(figsize=(8, 4.2))
xs = np.arange(min(reb + ext), max(reb + ext) + 1)
cr = collections.Counter(reb)
b = ax.bar(xs, [cr.get(x, 0) for x in xs], color=BLUE, label="② 11項目で作り直す（100回）")
for r, x in zip(b, xs):
    ax.text(r.get_x() + r.get_width() / 2, cr.get(x, 0), f"{cr.get(x, 0)}回", ha="center", va="bottom", fontsize=9,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
ax.axvline(np.mean(ext), color=ORANGE, lw=2, zorder=0, label=f"① 前のテストに足す（100回とも{main['extend']['min']}件）")
ax.set_xticks(xs); ax.set_xlabel("件数"); ax.set_ylabel("回数（100回のうち）"); ax.set_ylim(0, max(cr.values()) * 1.25)
ax.set_ylim(0, max(cr.values()) * 1.45)
ax.legend(frameon=True, edgecolor="white", framealpha=1, loc="upper left")
ax.set_title(f"作り直しても{main['rebuild_ge_extend_pct']:g}%の回は、足した件数と同じかそれより多かった", fontsize=11.5)
save(fig, "a1712_rebuild_dist.png", SRC, y=-0.05)

# ---- 図3：項目11 の通り数
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(lev_df)); wd = 0.38
b1 = ax.bar(x - wd / 2, lev_df.extend_mean, wd, color=ORANGE, label="① 前のテストに足す")
b2 = ax.bar(x + wd / 2, lev_df.rebuild_mean, wd, color=BLUE, label="② 作り直す")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{r.get_height():g}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"項目11が{v}通り" for v in lev_df.levels11]); ax.set_ylim(0, 30)
ax.set_ylabel("件数（100回の平均）"); ax.legend(frameon=False, loc="upper left")
ax.set_title("足す項目の通り数を変えても、差は1件より小さかった", fontsize=12)
save(fig, "a1712_by_levels11.png", SRC, y=-0.05)

print(json.dumps({k: main[k] for k in main if k != "field_check"}, ensure_ascii=False, indent=1))
print(lev_df.to_string())
print(f"{time.time() - T0:.1f}秒")
