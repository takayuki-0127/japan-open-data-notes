"""1704 組み合わせてはいけない組が2つあると、含めるべき組の数とテストの件数はどう変わるのか？（架空のデータ）

企画76の共通の場（種1701）：架空のプログラムの設定10項目（3通り×8、2通り×2）、置いた不具合、基本のテスト20件。
組み合わせてはいけない組は、項目1の値3と項目2の値3、項目5の値1と項目9の値2。
場面の乱数は種1704（場を作った生成器とは別）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, LEVELS, FORBID, make_field, field_check,
                    write_field_data, needed_pairs, build_cover, forbid_mask, covered_tuples, found, fault_text,
                    n_tuples, n_all)

SEED = 1704
SRC = "架空のプログラムの設定と不具合（作成者が置いた値。共通の場は乱数 seed 1701、場面は seed 1704）"
REPS = 100


def summarize(counts):
    c = np.asarray(counts)
    return {"mean": round(float(c.mean()), 2), "min": int(c.min()), "max": int(c.max())}


def pairs_text(forbid):
    return "・".join(f"項目{a[0] + 1}={a[1] + 1}×項目{b[0] + 1}={b[1] + 1}" for a, b in forbid)


def run(rng, forbid, need, f):
    """REPS 回作り直す。件数、3項目の不具合の見つかった数、組み合わせてはいけない組を含むテストの件数を返す"""
    rows = []
    for r in range(REPS):
        T = build_cover(rng, forbid=forbid, need=need)
        rows.append({"rep": r + 1, "tests": len(T),
                     "triple_found": int(sum(found(T, x) for x in f["triples"])),
                     "tests_with_forbidden": int(forbid_mask(T, FORBID).sum())})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    f = make_field()
    chk = field_check(f)
    write_field_data(f)
    base = f["base"]
    need_free = needed_pairs(forbid=())[0]
    need_fb, n_ok = needed_pairs(forbid=FORBID)
    n_pairs_fb = int(sum(u.sum() for u in need_fb.values()))

    rng = np.random.default_rng(SEED)
    # ① 組み合わせてはいけない組を入れない作り方（共通の作り方）100回 → ② 入れた作り方 100回
    free = run(rng, (), None, f)
    fb = run(rng, FORBID, need_fb, f)
    free["condition"], fb["condition"] = "決まりなし", "2組を除く"

    # ③ 基本のテスト20件から、組み合わせてはいけない組を含むテストを除くと
    bad = forbid_mask(base, FORBID)
    kept = base[~bad]
    lost_pairs = []
    for (i, j), u in need_fb.items():
        for a, b in zip(*np.nonzero(u)):
            if not ((kept[:, i] == a) & (kept[:, j] == b)).any():
                lost_pairs.append(f"項目{i + 1}={a + 1} & 項目{j + 1}={b + 1}")
    lost_faults = []
    for kind, lst in (("1つの値", f["singles"]), ("2項目", f["pairs"]), ("3項目", f["triples"])):
        for x in lst:
            if found(base, x) and not found(kept, x):
                lost_faults.append({"kind": kind, "fault": fault_text(x)})
    # 除いたあと、足りない組を同じ作り方（2組を除く）で足す：100回
    repair = []
    for r in range(REPS):
        T = build_cover(rng, forbid=FORBID, need=need_fb, init=kept)
        repair.append({"rep": r + 1, "tests": len(T), "added": len(T) - len(kept),
                       "triple_found": int(sum(found(T, x) for x in f["triples"]))})
    repair = pd.DataFrame(repair)

    # 確かめ：組み合わせてはいけない組の数を 1・4・6 組に変える（4・6組は共通の2組に、場面の乱数で引いた組を足す）
    extra = []
    while len(extra) < 4:
        its = sorted(int(x) for x in rng.choice(10, 2, replace=False))
        cand = ((its[0], int(rng.integers(0, LEVELS[its[0]]))), (its[1], int(rng.integers(0, LEVELS[its[1]]))))
        fs = tuple(FORBID) + tuple(extra) + (cand,)
        if cand in FORBID or cand in extra:
            continue
        nd, _ = needed_pairs(forbid=fs)
        if int(sum(u.sum() for u in nd.values())) != 352 - len(fs):   # ほかの組まで作れなくなる組は引き直す
            continue
        extra.append(cand)
    sets = {1: FORBID[:1], 4: tuple(FORBID) + tuple(extra[:2]), 6: tuple(FORBID) + tuple(extra)}
    rob_rows = []
    rob_counts = []
    for nf in (1, 4, 6):
        nd, nok = needed_pairs(forbid=sets[nf])
        d = run(rng, sets[nf], nd, f)
        d["condition"] = f"{nf}組を除く"
        rob_counts.append(d)
        rob_rows.append({"forbidden_pairs": nf, "pairs": pairs_text(sets[nf]), "allowed_all": nok,
                         "needed_pairs": int(sum(u.sum() for u in nd.values())), **summarize(d.tests),
                         "triple_found_mean": round(float(d.triple_found.mean()), 2)})

    cond = [{"forbidden_pairs": 0, "pairs": "なし", "allowed_all": n_all(), "needed_pairs": n_tuples(t=2),
             **summarize(free.tests), "triple_found_mean": round(float(free.triple_found.mean()), 2)},
            {"forbidden_pairs": 2, "pairs": pairs_text(FORBID), "allowed_all": n_ok, "needed_pairs": n_pairs_fb,
             **summarize(fb.tests), "triple_found_mean": round(float(fb.triple_found.mean()), 2)}] + rob_rows
    cond = pd.DataFrame(cond).sort_values("forbidden_pairs")
    cond.to_csv(RES / "conditions.csv", index=False)
    allc = pd.concat([free, fb] + rob_counts, ignore_index=True)
    allc.to_csv(RES / "rebuild_counts.csv", index=False)
    pd.DataFrame({"lost_pair": lost_pairs}).to_csv(RES / "base_drop_lost_pairs.csv", index=False)
    # data：2組を除く作り方の1回目と同じ作り方で作った例（場面の乱数を続けて使う）
    ex = build_cover(rng, forbid=FORBID, need=need_fb)
    dfx = pd.DataFrame(ex + 1, columns=[f"item{i + 1}" for i in range(10)])
    dfx.insert(0, "test", np.arange(1, len(dfx) + 1))
    dfx.to_csv(DATA / "example_tests_2forbidden.csv", index=False)

    out = {
        "field_check": chk,
        "forbidden": pairs_text(FORBID),
        "counts": {"all": n_all(), "allowed_all": n_ok, "removed_all": n_all() - n_ok,
                   "removed_all_pct": round(100 * (n_all() - n_ok) / n_all(), 2),
                   "pairs": n_tuples(t=2), "needed_pairs": n_pairs_fb,
                   "removed_pairs_pct": round(100 * (n_tuples(t=2) - n_pairs_fb) / n_tuples(t=2), 2),
                   "removed_by_pair": [int(n_all() // (LEVELS[a[0]] * LEVELS[b[0]])) for a, b in FORBID],
                   "removed_both": int(n_all() // (LEVELS[0] * LEVELS[1] * LEVELS[4] * LEVELS[8])),
                   "lower_bound": 9, "lower_bound_items12": 8},
        "rebuild": {"free": summarize(free.tests), "forbidden": summarize(fb.tests),
                    "mean_diff": round(float(fb.tests.mean() - free.tests.mean()), 2),
                    "free_tests_with_forbidden_mean": round(float(free.tests_with_forbidden.mean()), 2),
                    "free_tests_with_forbidden_min": int(free.tests_with_forbidden.min()),
                    "free_tests_with_forbidden_max": int(free.tests_with_forbidden.max()),
                    "free_reps_with_forbidden_pct": round(100 * float((free.tests_with_forbidden > 0).mean()), 2),
                    "forbidden_tests_with_forbidden_max": int(fb.tests_with_forbidden.max()),
                    "triple_found_mean_free": round(float(free.triple_found.mean()), 2),
                    "triple_found_mean_forbidden": round(float(fb.triple_found.mean()), 2)},
        "base_drop": {"base_tests": int(len(base)), "base_with_forbidden": int(bad.sum()),
                      "base_with_each_pair": [int(((base[:, a[0]] == a[1]) & (base[:, b[0]] == b[1])).sum()) for a, b in FORBID],
                      "base_with_forbidden_tests": [int(i) + 1 for i in np.nonzero(bad)[0]],
                      "kept_tests": int(len(kept)), "kept_needed_pairs_covered": n_pairs_fb - len(lost_pairs),
                      "lost_pairs": len(lost_pairs), "lost_faults": lost_faults,
                      "repair": summarize(repair.tests), "repair_added": summarize(repair.added),
                      "repair_minus_rebuild_mean": round(float(repair.tests.mean() - fb.tests.mean()), 2),
                      "repair_triple_found_mean": round(float(repair.triple_found.mean()), 2)},
        "robust": cond.to_dict(orient="records"),
        "example_tests": int(len(ex)),
    }

    # 図1：作り直し100回の件数（決まりなし・2組を除く）
    fig, ax = plt.subplots(figsize=(7.2, 4))
    lo, hi = int(allc.tests[allc.condition.isin(["決まりなし", "2組を除く"])].min()), int(allc.tests[allc.condition.isin(["決まりなし", "2組を除く"])].max())
    xs = np.arange(lo, hi + 1)
    a = free.tests.value_counts().reindex(xs, fill_value=0)
    b = fb.tests.value_counts().reindex(xs, fill_value=0)
    ax.bar(xs - 0.2, a.values, 0.4, color=GRAY, label=f"決まりなし（平均{out['rebuild']['free']['mean']}件）")
    ax.bar(xs + 0.2, b.values, 0.4, color=BLUE, label=f"2組を除く（平均{out['rebuild']['forbidden']['mean']}件）")
    ax.set_xticks(xs)
    ax.set_ylim(0, None)
    ax.set_xlabel("2つずつの組をそろえたテストの件数")
    ax.set_ylabel("回数（100回のうち）")
    ax.set_title("組み合わせてはいけない組2つを除いて作り直した件数（各100回）")
    ax.legend(frameon=False)
    save(fig, "a1704_rebuild_counts.png", SRC, y=-0.03)

    # 図2：基本のテストから除いた場合
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    bd = out["base_drop"]
    axs[0].bar(["基本のテスト", "含むテストを除く"], [bd["base_tests"], bd["kept_tests"]], color=[GRAY, ORANGE])
    for x, v in enumerate([bd["base_tests"], bd["kept_tests"]]):
        axs[0].text(x, v + 0.3, f"{v}件", ha="center")
    axs[0].set_ylim(0, bd["base_tests"] * 1.2)
    axs[0].set_ylabel("件")
    axs[0].set_title("テストの件数")
    axs[1].bar(["含めるべき組", "除いたあと含む組"], [n_pairs_fb, bd["kept_needed_pairs_covered"]], color=[GRAY, ORANGE])
    for x, v in enumerate([n_pairs_fb, bd["kept_needed_pairs_covered"]]):
        axs[1].text(x, v + 5, f"{v}組", ha="center")
    axs[1].set_ylim(0, n_pairs_fb * 1.2)
    axs[1].set_ylabel("組")
    axs[1].set_title("2つずつの組（350組のうち）")
    fig.suptitle("基本のテスト20件から、組み合わせてはいけない組を含むテストを除くと", y=1.02)
    save(fig, "a1704_base_drop.png", SRC, y=-0.03)

    # 図3：除く組の数と件数（平均、線は最小〜最大）
    fig, ax = plt.subplots(figsize=(7, 4))
    x = cond.forbidden_pairs.values
    ax.bar(np.arange(len(x)), cond["mean"], color=[GRAY if v != 2 else BLUE for v in x], width=0.6)
    ax.errorbar(np.arange(len(x)), cond["mean"], yerr=[cond["mean"] - cond["min"], cond["max"] - cond["mean"]],
                fmt="none", ecolor=INK, capsize=4, lw=1)
    for i, (m, n) in enumerate(zip(cond["mean"], cond["needed_pairs"])):
        ax.text(i, 1, f"{n}組", ha="center", color="white", fontsize=9)
        ax.text(i, m + (cond["max"].iloc[i] - m) + 0.5, f"{m}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(x)), [f"{v}組" for v in x])
    ax.set_ylim(0, cond["max"].max() * 1.2)
    ax.set_xlabel("組み合わせてはいけない組の数（棒の中は含めるべき組の数）")
    ax.set_ylabel("テストの件数（100回の平均、線は最小〜最大）")
    ax.set_title("除く組の数とテストの件数")
    save(fig, "a1704_robust_forbid_count.png", SRC, y=-0.03)

    rs = round(time.time() - t0, 1)
    (RES / "a1704_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["counts"], ensure_ascii=False))
    print("sec", rs)


if __name__ == "__main__":
    main()
