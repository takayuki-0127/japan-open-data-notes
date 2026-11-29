"""企画68の共通の場：架空の地域の大人の記録会（参加者200人、番号1〜200だけ）

- 1,000mの本当のタイム：平均240秒・標準偏差25秒の正規分布。190〜330秒の外に出た人は引き直す
- 5kmの本当のタイム：1,000mの本当のタイム×5.4×(1＋−2〜+2%の一様の振れ)（1人ずつ）
- その日の調子の振れ：1回走るごとに、本当のタイム×(1＋標準偏差1.5%の正規の乱数)
- 機械の時計：0.001秒まで、誤差なし（これを正しい答えにする）
- 手で押す時計：始めの遅れ 平均0.20秒（標準偏差0.05秒）、止めの遅れ 平均0.05秒（標準偏差0.06秒）
- 一斉に出る5km：合図からスタートの線を越えるまで、列の前から後ろへ0〜90秒
"""
import numpy as np

N = 200
T1000_MEAN, T1000_SD, T1000_LO, T1000_HI = 240.0, 25.0, 190.0, 330.0
K5 = 5.4
K5_SWING = 0.02
DAY_SD = 0.015
HAND_START = (0.20, 0.05)
HAND_STOP = (0.05, 0.06)
CROSS_MAX = 90.0


def true_1000(rng, shape=(N,)):
    t = rng.normal(T1000_MEAN, T1000_SD, shape)
    bad = (t < T1000_LO) | (t > T1000_HI)
    while bad.any():
        t[bad] = rng.normal(T1000_MEAN, T1000_SD, bad.sum())
        bad = (t < T1000_LO) | (t > T1000_HI)
    return t


def true_5k(rng, t1000):
    return t1000 * K5 * (1 + rng.uniform(-K5_SWING, K5_SWING, t1000.shape))


def run(rng, t, sd=DAY_SD):
    """その日の調子の振れを掛けた、機械の時計で測ったタイム（0.001秒に丸める）"""
    return np.round(t * (1 + rng.normal(0, sd, t.shape)), 3)
