"""analysis/study/a5_sim.py: the simulated cap-88 view of a cap-44 table."""

import numpy as np
import pandas as pd

from analysis.study import a5_sim as sim


def test_at88_fills_only_missing_writes_of_capped_episodes():
    d44 = pd.DataFrame(
        {
            "capped": [1, 1, 0],
            "n_gold_writes": [2, 3, 2],
            "n_correct": [1, 0, 1],
            "n_wrong_argument": [0, 1, 0],
            "n_missing": [1, 2, 1],
        }
    )
    rng = np.random.default_rng(0)
    none, full = sim.at88(d44, 0.0, 0.2, rng), sim.at88(d44, 1.0, 0.2, rng)
    assert none["n_correct"].tolist() == [1, 0, 1] and none["capped"].tolist() == [1, 1, 0]
    assert full["n_correct"].tolist() == [2, 2, 1] and full["capped"].tolist() == [0, 0, 0]
    assert full["n_late_matched"].tolist() == [1, 2, 0] and full["n_late_wrong"].sum() == 0
    assert full["headroom"].sum() == 0 and full["accuracy"].tolist() == [1, 2 / 3, 0.5]
    # f = 0.5, q = 0.5: every missing write of a capped episode is made, half of them wrong
    big = pd.concat([d44] * 2000, ignore_index=True)
    half = sim.at88(big, 0.5, 0.5, rng)
    late = half[half.index % 3 != 2]  # the capped rows
    assert late["n_missing"].sum() == 0
    assert abs(late["n_late_wrong"].sum() / late["n_late_matched"].sum() - 0.5) < 0.03
