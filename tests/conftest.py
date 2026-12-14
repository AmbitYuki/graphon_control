import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from graphon_control.plants import make_plant  # noqa: E402
from graphon_control.policies.graphon import GraphonNetwork, GraphonSpec  # noqa: E402


@pytest.fixture(scope="session")
def plant():
    return make_plant("myriapod", horizon=30)


@pytest.fixture(scope="session")
def tiny_network(plant):
    sp = plant.spec
    return GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, plant.space.q, d_h=8, layers=2, enc_hidden=8,
                                      dec_hidden=8, embed_hidden=8))


@pytest.fixture()
def rng():
    return np.random.default_rng(0)


@pytest.fixture()
def theta(tiny_network, rng):
    return tiny_network.init(rng)
