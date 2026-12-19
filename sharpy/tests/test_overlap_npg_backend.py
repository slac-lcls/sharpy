"""
Regression test for the opt-in numpy-groupies scatter-add backend in Overlapc.

Overlapc has two implementations behind SHARPY_NPG_OVERLAP: the portable
xp.bincount pair (which runs on numpy and cupy, and needs two passes plus a
temporary for complex weights) and numpy_groupies' numba kernel, which does
complex in one pass.  The dtype= argument pins the accumulator so the two are
meant to agree BITWISE, not just to within a tolerance -- that is the claim
this file checks.

The flag is read once at import time, so the test loads Operators twice from
its own file, under private module names, with the environment forced each
way.  That gives a real A/B in one process without disturbing the Operators
instance the rest of the suite shares, and without depending on whatever
SHARPY_NPG_OVERLAP happened to be set to when pytest started.

Skipped where the backend cannot run: on GPU (numpy_groupies has no cupy
backend, flox#128) and where the one-pass complex aggregate is unavailable.
No version floor is asserted: 0.9.22, the pin this PR replaces, accepts dtype=
and complex weights, is bitwise equal to the bincount path and is as fast as
0.11.3 -- the dependency that actually gates the backend is numba, without
which the import in Operators.py raises and the fallback takes over.
"""

import importlib.util
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

if config.GPU:
    pytest.skip(
        "CPU-only: numpy_groupies has no cupy backend (flox#128)",
        allow_module_level=True,
    )

# Only the IMPORT is a skip.  A missing module (no numpy_groupies, no numba) is
# an environment the backend is not available in, and Operators.py falls back to
# bincount there, so there is nothing to test.
#
# The aggregate CALL is deliberately not guarded, because that is the case
# Operators.py does not handle: its guard covers the import alone, so an install
# where numpy_groupies imports but the aggregate raises leaves _npg_nb non-None
# and makes the first Overlapc call fail.  Skipping on that would keep CI green
# over a broken backend, so it is a test failure instead (see
# test_one_pass_complex_aggregate_is_available).
try:
    from numpy_groupies import aggregate_numba as _npg_probe
except ImportError as exc:
    pytest.skip(
        f"numpy-groupies numba backend not installed: {exc!r}",
        allow_module_level=True,
    )


def test_one_pass_complex_aggregate_is_available():
    """The operation the backend needs, probed directly rather than by version.

    0.9.22 passes this too, so it is a guard against a future or alternate
    build, not against the old pin.  Any failure here is why a dispatch test
    below would fail, reported once instead of nineteen times.
    """
    got = _npg_probe.aggregate(
        np.array([0, 1, 1], dtype=np.int64),
        np.array([1 + 1j, 2 - 1j, 3 + 0j], dtype=np.complex64),
        func="sum",
        size=2,
        fill_value=0,
        dtype=np.complex128,
    )
    assert got.dtype == np.complex128, "dtype= must pin the accumulator"
    assert np.array_equal(got, np.array([1 + 1j, 5 - 1j], dtype=np.complex128))

_OPERATORS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Operators.py"
)


def _load_operators(flag):
    """Import Operators.py afresh with SHARPY_NPG_OVERLAP forced to `flag`."""
    name = "_operators_npg_" + flag
    prev = os.environ.get("SHARPY_NPG_OVERLAP")
    os.environ["SHARPY_NPG_OVERLAP"] = flag
    try:
        spec = importlib.util.spec_from_file_location(name, _OPERATORS_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        if prev is None:
            os.environ.pop("SHARPY_NPG_OVERLAP", None)
        else:
            os.environ["SHARPY_NPG_OVERLAP"] = prev
    return mod


@pytest.fixture(scope="module")
def ops():
    """(bincount-path module, numpy-groupies-path module)."""
    off, on = _load_operators("0"), _load_operators("1")
    # Instrument check: a test that cannot tell the paths apart proves nothing.
    assert off._npg_nb is None, "flag unset should leave the backend inactive"
    assert on._npg_nb is not None, "flag set should activate the backend"
    return off, on


def _problem(dtype, Nx, Ny, coverage, shape, seed):
    """Random frames and a scatter map covering `coverage` of the image."""
    rng = np.random.default_rng(seed)
    npix = int(round(Nx * Ny * coverage))
    assert 0 < npix <= Nx * Ny
    mapid = rng.integers(0, npix, size=shape).astype(np.int64)
    if np.issubdtype(dtype, np.complexfloating):
        frames = (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        ).astype(dtype)
    else:
        frames = rng.standard_normal(shape).astype(dtype)
    return frames, mapid, npix


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
@pytest.mark.parametrize(
    "Nx,Ny,coverage,shape",
    [
        (96, 40, 0.60, (30, 12, 12)),   # rectangular, uncovered pixels -> zero fill
        (40, 96, 0.60, (30, 12, 12)),   # the other rectangle: catches a swapped reshape
        (64, 64, 1.00, (40, 16, 16)),   # square, fully covered
        (32, 32, 1.00, (200, 8, 8)),    # duplicate-heavy: many frames, few pixels
    ],
)
def test_npg_matches_bincount_bitwise(ops, dtype, Nx, Ny, coverage, shape):
    off, on = ops
    frames, mapid, _ = _problem(dtype, Nx, Ny, coverage, shape, seed=20261217)

    ref = off.Overlapc(frames, Nx, Ny, mapid)
    got = on.Overlapc(frames, Nx, Ny, mapid)

    # mapid = mapidx + mapidy*Nx, so the image is [y, x] with width Nx
    assert ref.shape == (Ny, Nx)
    assert got.shape == ref.shape
    # dtype= pins the accumulator: f32/c64 inputs widen the same way both ways
    assert got.dtype == ref.dtype
    assert np.array_equal(got, ref), (
        f"not bitwise identical: max|diff| = {np.abs(got - ref).max()}"
    )


def test_uncovered_pixels_are_exactly_zero(ops):
    """Partial coverage must zero-fill, and zero the same pixels on both paths."""
    off, on = ops
    Nx, Ny, coverage = 96, 40, 0.60
    frames, mapid, npix = _problem(
        np.complex64, Nx, Ny, coverage, (30, 12, 12), seed=7
    )

    ref = off.Overlapc(frames, Nx, Ny, mapid)
    got = on.Overlapc(frames, Nx, Ny, mapid)

    # indices >= npix were never written by any frame
    assert np.array_equal(ref.ravel()[npix:] == 0, np.ones(Nx * Ny - npix, dtype=bool))
    assert np.array_equal(got.ravel()[npix:] == 0, np.ones(Nx * Ny - npix, dtype=bool))
    assert np.array_equal(got == 0, ref == 0)
    # and the test is not vacuous: something was actually written
    assert np.count_nonzero(ref) > 0


def test_comparison_can_fail(ops):
    """Negative control: array_equal here is strict enough to catch 1 ULP."""
    off, _ = ops
    frames, mapid, _ = _problem(np.complex64, 96, 40, 0.60, (30, 12, 12), seed=7)
    ref = off.Overlapc(frames, Nx=96, Ny=40, mapid=mapid)
    perturbed = ref.copy()
    perturbed.flat[np.flatnonzero(ref)[0]] += 1e-12
    assert not np.array_equal(perturbed, ref)


def test_mass_is_conserved_on_both_paths(ops):
    """A value check that does not just compare the two paths to each other."""
    off, on = ops
    Nx, Ny, nframes, fw = 96, 40, 30, 12
    rng = np.random.default_rng(3)
    mapid = rng.integers(0, int(Nx * Ny * 0.6), size=(nframes, fw, fw)).astype(np.int64)
    frames = np.ones((nframes, fw, fw), dtype=np.complex64) * (1 + 2j)

    for mod in (off, on):
        img = mod.Overlapc(frames, Nx, Ny, mapid)
        total = complex(img.sum())
        expected = complex(nframes * fw * fw) * (1 + 2j)
        assert abs(total - expected) < 1e-6 * abs(expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
