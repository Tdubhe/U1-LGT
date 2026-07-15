import pytest
import numpy as np

from spectral_lgt import (
    entanglement_entropy,
    entropy_from_partition,
    entropy_partition,
    measure_entropy,
    ordered_basis_names,
    u1_site_indices,
)


def test_entanglement_entropy_product_state_is_zero():
    basis_names = ["00", "01", "10", "11"]
    psi = np.array([1.0, 0.0, 0.0, 0.0])

    assert entanglement_entropy(psi, basis_names, [0]) == 0.0


def test_entanglement_entropy_bell_state_is_one_bit():
    basis_names = ["00", "01", "10", "11"]
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)

    np.testing.assert_allclose(
        entanglement_entropy(psi, basis_names, [0], base=2),
        1.0,
    )
    np.testing.assert_allclose(
        measure_entropy(psi, basis_names, [1], base=2),
        1.0,
    )


def test_entanglement_entropy_accepts_basis_dict_ordered_by_indices():
    basis = {
        "11": [3, 3],
        "00": [0, 0],
        "10": [2, 2],
        "01": [1, 1],
    }
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)

    assert ordered_basis_names(basis) == ["00", "01", "10", "11"]
    np.testing.assert_allclose(
        measure_entropy(psi, basis, [0], base=2),
        1.0,
    )


def test_entanglement_entropy_supports_spin_one_compact_digits():
    basis_names = ["010", "020", "111", "121"]
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)

    np.testing.assert_allclose(
        measure_entropy(psi, basis_names, [1], base=2),
        1.0,
    )


def test_u1_site_indices_returns_compact_state_positions():
    assert u1_site_indices([(1, 0)], Lx=2, Ly=2) == [6, 7, 8]
    assert u1_site_indices([(1, 0)], Lx=2, Ly=2, include_matter=False) == [7, 8]

    with pytest.raises(ValueError):
        u1_site_indices([(2, 0)], Lx=2, Ly=2)


def test_entropy_partition_can_be_reused_for_multiple_states():
    basis_names = ["00", "01", "10", "11"]
    partition = entropy_partition(basis_names, [0])

    product = np.array([1.0, 0.0, 0.0, 0.0])
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)

    np.testing.assert_allclose(
        entropy_from_partition(product, partition, base=2),
        0.0,
    )
    np.testing.assert_allclose(
        entropy_from_partition(bell, partition, base=2),
        1.0,
    )
