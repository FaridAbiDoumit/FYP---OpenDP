"""Regenerate the frozen golden corpus ``tv_golden.json`` (run only when the accountant changes on purpose).

    python make_tv_golden.py
"""

import json
import os
import random

from opendp.extras.tv import TVAccountant, max_tv

EPSILONS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def make_case(rng: random.Random):
    triples = []
    for _ in range(rng.randint(1, 5)):
        eps = rng.choice(EPSILONS) if rng.random() < 0.7 else round(rng.uniform(0.05, 3.0), 6)
        delta = rng.choice([0.0, 0.0, 1e-9, 1e-6, 1e-3])
        eta = delta + rng.random() * (max_tv(eps, delta) - delta)
        triples += [[eps, delta, eta]] * rng.randint(1, 4)
    eps_primes = sorted(round(rng.uniform(0.0, 4.0), 6) for _ in range(3)) + [0.0]
    acct = TVAccountant().extend(triples)
    return {"triples": triples, "eps_primes": eps_primes, "deltas": [float(acct.delta(e)) for e in eps_primes]}


def main(n=1000, seed=20261109):
    rng = random.Random(seed)
    cases = [make_case(rng) for _ in range(n)]
    path = os.path.join(os.path.dirname(__file__), "tv_golden.json")
    with open(path, "w") as f:
        json.dump({"seed": seed, "cases": cases}, f, indent=0)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
