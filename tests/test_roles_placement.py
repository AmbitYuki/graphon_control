import numpy as np
import pytest

from graphon_control.core import cube, grid_placement, interval, make_placement, random_placement, torus
from graphon_control.core.morphology import MorphologyFamily, RandomFourierField


@pytest.mark.parametrize("q,m", [(1, 8), (2, 5), (3, 3)])
def test_grid_geometry(q, m):
    space = cube(q)
    n = m ** q
    x = space.grid(n)
    assert x.shape == (n, q)
    assert np.isclose(space.cell_diameter(n), np.sqrt(q) * n ** (-1.0 / q))
    centres = (np.floor(x * m) + 0.5) / m
    assert np.allclose(x, centres)


def test_non_grid_size_rejected():
    with pytest.raises(ValueError):
        cube(2).grid_side(10)


def test_nested_parent_index():
    space = cube(2)
    parent = space.parent_index(64, 16)
    assert np.all(np.bincount(parent) == 4)
    coarse, fine = space.grid(16), space.grid(64)
    assert np.all(np.abs(coarse[parent] - fine) <= 0.5 / 4 + 1e-12)


@pytest.mark.parametrize("kind", ["centered", "left", "warped", "jittered"])
def test_placements_are_equitable(kind):
    space = cube(2)
    n = 36
    pl = grid_placement(space, n, kind, rng=np.random.default_rng(1))
    cell = np.floor(pl.coords * 6).astype(int)
    assert np.array_equal(cell, pl.cell_of)
    assert pl.equitable


def test_iid_placement_is_not_equitable():
    pl = random_placement(interval(), 64, np.random.default_rng(0))
    assert not pl.equitable and pl.eta > interval().cell_diameter(64)


def test_level_sizes_and_ratio():
    assert interval().level_sizes(8, 2, 3) == [8, 16, 32, 64]
    assert cube(2).level_sizes(16, 4, 2) == [16, 64, 256]
    assert cube(3).ratio_for_factor(2) == 8


def test_periodic_distance():
    d = torus(1).pairwise_distance(np.array([[0.05]]), np.array([[0.95]]))
    assert np.isclose(d[0, 0], 0.1)


def test_random_fourier_field_bounds(rng):
    space = cube(2)
    f = RandomFourierField(space, 3, rng, n_modes=5, lipschitz=0.7, bound=0.9)
    pts = rng.random((400, 2))
    vals = f(pts)
    assert np.max(np.linalg.norm(vals, axis=1)) <= f.sup + 1e-9
    a, b = rng.random((200, 2)), rng.random((200, 2))
    ratio = np.linalg.norm(f(a) - f(b), axis=1) / np.linalg.norm(a - b, axis=1)
    assert ratio.max() <= f.lipschitz + 1e-9


def test_instances_share_continuum_field(plant, rng):
    morph = plant.spec.family.sample(rng)
    coarse = morph.instantiate(grid_placement(plant.space, 8))
    fine = morph.instantiate(grid_placement(plant.space, 16))
    assert np.allclose(morph.xi_field(coarse.coords), coarse.xi)
    assert fine.n == 16 and coarse.eta > fine.eta
