import numpy as np

from spectral_lgt import (
    J_x,
    J_y,
    Nf_i,
    apply_wilson_line_matter_operator,
    curl_J,
    hop_x,
    hop_y,
    lattice_paths,
    path_link_bits,
    site_bit,
    wilson_line_matter_operator,
)


def test_hop_x_returns_left_and_right_operators():
    basis_names = ["110000", "000100"]
    basis = {state: [index, 0] for index, state in enumerate(basis_names)}

    hoppings = hop_x(
        basis, basis_names, lx=2, ly=1, S=1, m=0, g=0
    )

    assert set(hoppings) == {"hop_left", "hop_right"}
    assert hoppings["hop_left"][0, 1] == 1
    assert hoppings["hop_right"][1, 0] == 1

    excluded = hop_x(
        basis, basis_names, lx=2, ly=1, index=1, S=1, m=0, g=0
    )
    assert excluded["hop_left"].nnz == 0
    assert excluded["hop_right"].nnz == 0

    selected = hop_x(
        basis,
        basis_names,
        lx=2,
        ly=1,
        index={(0, 0), 1},
        S=1,
        m=0,
        g=0,
    )
    assert selected["hop_left"][0, 1] == 1
    assert selected["hop_right"][1, 0] == 1


def test_hop_y_returns_up_and_down_operators():
    basis_names = ["101000", "000100"]
    basis = {state: [index, 0] for index, state in enumerate(basis_names)}

    hoppings = hop_y(
        basis, basis_names, lx=1, ly=2, S=1, m=0, g=0
    )

    assert set(hoppings) == {"hop_up", "hop_down"}
    assert hoppings["hop_up"][1, 0] == 1
    assert hoppings["hop_down"][0, 1] == 1

    coordinate_hoppings = hop_y(
        basis, basis_names, lx=1, ly=2, index=(0, 0), S=1, m=0, g=0
    )
    assert coordinate_hoppings["hop_up"][1, 0] == 1
    assert coordinate_hoppings["hop_down"][0, 1] == 1


def test_hop_x_fermion_option_counts_intermediate_matter():
    basis_names = ["000100110", "100100000"]
    basis = {state: [index, 0] for index, state in enumerate(basis_names)}

    boson = hop_x(
        basis,
        basis_names,
        lx=3,
        ly=1,
        index=(2, 0),
        S=1,
        m=0,
        g=0,
        pbc=True,
        fermion=False,
    )
    fermion = hop_x(
        basis,
        basis_names,
        lx=3,
        ly=1,
        index=(2, 0),
        S=1,
        m=0,
        g=0,
        pbc=True,
        fermion=True,
    )

    assert boson["hop_right"][1, 0] == 1
    assert fermion["hop_right"][1, 0] == -1
    assert boson["hop_left"][0, 1] == 1
    assert fermion["hop_left"][0, 1] == -1


def test_J_y_is_minus_i_up_minus_down():
    basis_names = ["101000", "000100"]
    basis = {state: [index, 0] for index, state in enumerate(basis_names)}

    current = J_y(basis, basis_names, 1, 2, 0, 0, S=1, m=0, g=0)

    assert current[1, 0] == -1j
    assert current[0, 1] == 1j
    assert (current - current.getH()).nnz == 0


def test_J_x_is_minus_i_left_minus_right():
    basis_names = ["110000", "000100"]
    basis = {state: [index, 0] for index, state in enumerate(basis_names)}

    current = J_x(basis, basis_names, 2, 1, 0, 0, S=1, m=0, g=0)

    assert current[0, 1] == -1j
    assert current[1, 0] == 1j
    assert (current - current.getH()).nnz == 0


def test_curl_J_matches_oriented_current_sum():
    basis_names = ["101010010101", "000110010101"]
    basis = {state: [index, 0] for index, state in enumerate(basis_names)}
    parameters = dict(S=1 / 2, ev=np.inf, m=0, g=0, pbc=True)

    actual = curl_J(basis, basis_names, 2, 2, 0, 0, **parameters)
    expected = (
        J_y(basis, basis_names, 2, 2, 1, 0, **parameters)
        - J_y(basis, basis_names, 2, 2, 0, 0, **parameters)
        - J_x(basis, basis_names, 2, 2, 0, 1, **parameters)
        + J_x(basis, basis_names, 2, 2, 0, 0, **parameters)
    )

    assert (actual - expected).nnz == 0
    assert (actual - actual.getH()).nnz == 0


def test_Nf_i_reads_matter_occupation_from_compact_state():
    state = "022122022122"

    np.testing.assert_allclose(
        Nf_i(state, Lx=2, Ly=2),
        np.array(
            [
                [0, 0],
                [1, 1],
            ],
            dtype=float,
        ),
    )


def test_Nf_i_wavefunction_uses_basis_probabilities():
    basis_names = [
        "011111",
        "111111",
    ]
    psi = np.array([np.sqrt(0.25), np.sqrt(0.75)], dtype=np.complex128)

    np.testing.assert_allclose(
        Nf_i(psi, Lx=1, Ly=2, basis_name=basis_names),
        np.array(
            [
                [0.75],
                [1.0],
            ],
            dtype=float,
        ),
    )


def test_Nf_i_accepts_basis_dictionary_ordering():
    basis = {
        "111111": [1, 0],
        "011111": [0, 0],
    }
    psi = np.array([np.sqrt(0.25), np.sqrt(0.75)], dtype=np.complex128)

    np.testing.assert_allclose(
        Nf_i(psi, Lx=1, Ly=2, basis_name=basis),
        np.array(
            [
                [0.75],
                [1.0],
            ],
            dtype=float,
        ),
    )


def test_lattice_paths_returns_all_shortest_paths():
    assert lattice_paths((0, 0), (1, 1), Lx=2, Ly=2) == (
        ((0, 0), (1, 0), (1, 1)),
        ((0, 0), (0, 1), (1, 1)),
    )


def test_path_link_bits_match_compact_ordering():
    assert path_link_bits(((0, 0), (1, 0), (1, 1)), Lx=2, Ly=2) == (
        ("right", 1),
        ("up", 8),
    )


def test_apply_wilson_line_matter_operator_for_one_right_step():
    state = "121011"

    applied = apply_wilson_line_matter_operator(
        state,
        source=(0, 0),
        target=(1, 0),
        path=((0, 0), (1, 0)),
        Lx=2,
        Ly=1,
        S=1,
    )

    assert applied == ("011111", 1 + 0j)


def test_apply_wilson_line_matter_operator_can_include_fermion_sign():
    state = "111111011"

    applied = apply_wilson_line_matter_operator(
        state,
        source=(0, 0),
        target=(2, 0),
        path=((0, 0), (1, 0), (2, 0)),
        Lx=3,
        Ly=1,
        S=1,
        fermion=True,
    )

    assert applied == ("001101111", -1 + 0j)


def test_wilson_line_matter_operator_builds_sparse_basis_operator():
    basis_names = ["121011", "011111"]
    basis = {state: [index, 0] for index, state in enumerate(basis_names)}

    operator = wilson_line_matter_operator(
        basis,
        basis_names,
        Lx=2,
        Ly=1,
        source=(0, 0),
        target=(1, 0),
        S=1,
    )

    expected = np.zeros((2, 2), dtype=np.complex128)
    expected[1, 0] = 1
    np.testing.assert_allclose(operator.toarray(), expected)


def test_site_bit_matches_package_compact_indexing():
    assert site_bit(2, 1, Ly=3) == 21
