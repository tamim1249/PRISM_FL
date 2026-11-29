"""Generate small synthetic files with the same schema as BRFSS 2015/2013 and the HIFLD hospital list.

The data are random and only exercise the code paths; they carry no scientific meaning.
Usage: python tests/make_synthetic_data.py <output_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

CONTIG = [1, 4, 5, 6, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
          34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56]


def brfss(n, rng, full=True):
    st = rng.choice(CONTIG + [66, 72], n)
    age = rng.integers(1, 15, n).astype(float)
    bmi = rng.normal(2800, 600, n)
    bmi[rng.random(n) < .08] = np.nan
    hbp = rng.choice([1, 2, 9], n, p=[.6, .39, .01])
    lin = -3 + 0.2 * age + 0.0008 * (np.nan_to_num(bmi, nan=2800) - 2800) + 0.8 * (hbp == 2) + 0.1 * (st % 5)
    pr = 1 / (1 + np.exp(-lin))
    yes = lambda p: np.where(rng.random(n) < p, 1, 2).astype(float)
    d = dict(_STATE=st, _LLCPWT=rng.gamma(1, 500, n),
             DIABETE3=np.where(rng.random(n) < pr * .5, 1, rng.choice([2, 3, 4, 7], n, p=[.01, .95, .03, .01])).astype(float),
             CVDINFR4=yes(pr * .2), CVDCRHD4=yes(pr * .2), CVDSTRK3=yes(pr * .15), CHCKIDNY=yes(pr * .1), CHCCOPD1=yes(pr * .2))
    if full:
        c = lambda *v: rng.choice(list(v), n)
        d.update(_MICHD=np.where((d["CVDINFR4"] == 1) | (d["CVDCRHD4"] == 1), 1, 2).astype(float), _RFHYPE5=hbp,
                 TOLDHI2=c(1, 2, 7), _CHOLCHK=c(1, 2, 3, 9), _BMI5=bmi, SMOKE100=c(1, 2, 7), _SMOKER3=c(1, 2, 3, 4, 9),
                 _TOTINDA=c(1, 2, 9), _FRTLT1=c(1, 2, 9), _VEGLT1=c(1, 2, 9), _RFDRHV5=c(1, 2, 9), HLTHPLN1=c(1, 2, 7),
                 MEDCOST=c(1, 2), CHECKUP1=c(1, 2, 3, 4, 7, 8), PERSDOC2=c(1, 2, 3, 9), GENHLTH=c(1, 2, 3, 4, 5, 9),
                 MENTHLTH=c(88, 1, 5, 30, 77), PHYSHLTH=c(88, 2, 10, 30, 99), DIFFWALK=c(1, 2), SEX=c(1, 2), _AGEG5YR=age,
                 EDUCA=c(1, 2, 3, 4, 5, 6, 9), INCOME2=c(1, 2, 3, 4, 5, 6, 7, 8, 77, 99), _RACE=c(*range(1, 10)), ASTHMA3=c(1, 2, 7))
    return pd.DataFrame(d)


def main(out):
    rng = np.random.default_rng(1)
    os.makedirs(os.path.join(out, "cdc"), exist_ok=True)
    os.makedirs(os.path.join(out, "hospitals"), exist_ok=True)
    brfss(30000, rng).to_csv(os.path.join(out, "cdc", "2015.csv"), index=False)
    brfss(15000, rng, full=False).to_csv(os.path.join(out, "cdc", "2013.csv"), index=False)
    n = 1500
    pd.DataFrame(dict(NAME=[f"H{i}" for i in range(n)], CITY=[f"CITY{i}" for i in range(n)], ST_FIPS=rng.choice(CONTIG, n),
                      STATUS=rng.choice(["OPEN", "CLOSED"], n, p=[.95, .05]),
                      TYPE=rng.choice(["GENERAL ACUTE CARE", "CRITICAL ACCESS", "PSYCHIATRIC"], n),
                      BEDS=np.where(rng.random(n) < .05, -999, rng.integers(5, 800, n)),
                      LATITUDE=rng.uniform(27, 48, n), LONGITUDE=rng.uniform(-122, -71, n))
                 ).to_csv(os.path.join(out, "hospitals", "us_hospital_locations.csv"), index=False)
    print("synthetic data written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/_synthetic")
