"""3876：300段までの積み足しを、別の種でも確かめる（レビューで足した確かめ）"""
from a3876_spread import *

MORE = [1, 2, 3]                                # 主な場（種3873）に積み足す、151〜300段目の乱数の番号（[3876, 番号]。1は本文の値）
NEW = [387311, 387312, 387313, 387314, 387315]  # 場ごと作り直す種（積み足しは [種, 1]）


def carried(h, more):
    """標準偏差÷平均（%）：150段でやめた値、300段まで積み足した値、300段でも立っている塔"""
    o = {}; hand = hand_factor(HIGH_TOWERS)
    for nm, sizes, m in (("same_hand", SIZES, 1.0), ("hands_differ", (3, 4), hand)):
        for s in sizes:
            lv = collapse(place_on_last(s * h * m))[0]; far = go_on(s * h * m, s * more * m, lv)
            o[f"{nm}_{s}mm"] = {"cut_at_150": spread_band(lv, HIGH_LEVELS)[0], "carried_on_to_300": spread_band(far, FAR)[0], "standing_at_300": int((far > FAR).sum())}
    return o


def main_check():
    pull = lambda seed: np.random.default_rng(seed).standard_normal((HIGH_TOWERS, FAR - HIGH_LEVELS, 2))
    h = draws()[1]; out = {"same_field_other_more": {str(i): carried(h, pull([3876, i])) for i in MORE}}
    out["new_fields"] = {str(s): carried(draws(s)[1], pull([s, 1])) for s in NEW}
    get = lambda d, k, n: [v[k][n] for v in d.values()]
    out["ranges"] = {k: {"other_more_300": span(get(out["same_field_other_more"], k, "carried_on_to_300")), "new_fields_300": span(get(out["new_fields"], k, "carried_on_to_300")),
                         "new_fields_150": span(get(out["new_fields"], k, "cut_at_150"))} for k in out["new_fields"][str(NEW[0])]}
    (RES / "a3876_other_seeds.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
