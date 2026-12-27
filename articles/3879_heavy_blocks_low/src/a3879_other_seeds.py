"""3879：主な値が作り直した5通りの幅の外に出た所を、別の種10通りで数え直す（レビューで足した確かめ）"""
from a3879_heavy_low import *

four = lambda v: {k: four(a) for k, a in v.items()} if isinstance(v, dict) else round_half_up(v, 4) if isinstance(v, float) else v
NEW = [(FIELD_SEED * 100 + i, 3879 * 100 + i) for i in range(11, 21)]      # 場の種、場面の種


def values(seed, scene):
    p = place_on_last(S * draws(seed, high=False)[0]); b = fall(p).mean() * 100; o = {"even": b}
    for w, v in weights(scene).items():
        for k, u in orders(v).items(): a = fall(p, u).mean() * 100; o[f"{w}_{k}_pct"] = a; o[f"{w}_{k}_ratio"] = a / b
    return o


def main_check():
    first = values(FIELD_SEED, 3879); rows = [values(*s) for s in NEW]; out = {}
    for k, m in first.items():
        v = np.array([r[k] for r in rows], float)
        e = 1.96 * v.std(ddof=1) / len(v) ** .5
        out[k] = {"main_seed_3873": float(m), "new_seeds": len(v), "mean": float(v.mean()), "mean_low": float(v.mean() - e), "mean_high": float(v.mean() + e), "min": float(v.min()), "max": float(v.max())}
    (RES / "a3879_other_seeds.json").write_text(json.dumps(four(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
