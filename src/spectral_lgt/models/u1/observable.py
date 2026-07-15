"""Observable helpers for U(1) basis states."""

from __future__ import annotations

from collections.abc import Mapping
from typing import AbstractSet, Literal, Sequence, Union

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, lil_matrix

from .dynamics import apply_hopping_spinS_fast, hopping_checker
from .entropy import BasisInput, ordered_basis_names

Site = tuple[int, int]
Path = tuple[Site, ...]
PathDirection = Literal["right", "left", "up", "down"]
SiteIndex = Union[int, Site]
SiteIndexSelection = Union[SiteIndex, AbstractSet[SiteIndex]]


def _count_particles_between(bitstring: str, i: int, j: int) -> int:
    """Count matter occupations strictly between two compact-state indices."""
    a, b = sorted((i, j))
    return sum(
        int(bitstring[k])
        for k in range(a + 1, b)
        if k % 3 == 0
    )


def _hopping_operators(
    basis: Mapping[str, Sequence[int]],
    basis_name: Sequence[str],
    lx: int,
    ly: int,
    directions: tuple[str, str],
    index: SiteIndexSelection | None,
    *,
    S: float,
    ev: float,
    m: float,
    g: float,
    pbc: bool,
    fermion: bool,
) -> dict[str, csr_matrix]:
    """Build two directed hopping operators over a generated basis."""
    def flatten_index(site_index: SiteIndex) -> int:
        if isinstance(site_index, tuple):
            x, y = site_index
            if not 0 <= x < lx or not 0 <= y < ly:
                raise ValueError("index coordinate is outside the lattice")
            return x * ly + y
        if not 0 <= site_index < lx * ly:
            raise ValueError("index is outside the lattice")
        return site_index

    if index is None:
        selected_indices = None
    elif isinstance(index, (set, frozenset)):
        selected_indices = {flatten_index(site_index) for site_index in index}
    else:
        selected_indices = {flatten_index(index)}

    dim = len(basis_name)
    operators = {
        direction: lil_matrix((dim, dim), dtype=np.float64)
        for direction in directions
    }

    for source, state in enumerate(basis_name):
        moves = hopping_checker(
            state, basis_name[0], lx, ly, S, ev, m, g, pbc
        )
        for move_index, indices, direction in moves:
            if selected_indices is not None and move_index not in selected_indices:
                continue
            if direction not in operators:
                continue

            hopping_sign = 1
            if fermion:
                source_matter_bit = indices[0]
                if direction in ("hop_left", "hop_right"):
                    target_matter_bit = indices[4]
                elif direction in ("hop_up", "hop_down"):
                    target_matter_bit = indices[3]
                else:
                    raise ValueError(f"Unknown hopping direction: {direction}")

                hopping_sign = (-1) ** _count_particles_between(
                    state, source_matter_bit, target_matter_bit
                )

            new_state = apply_hopping_spinS_fast(state, indices, direction, S)
            if new_state not in basis:
                continue

            target = basis[new_state][0]
            operators[direction][target, source] += hopping_sign

    return {
        direction: operators[direction].tocsr()
        for direction in directions
    }


def hop_x(
    basis: Mapping[str, Sequence[int]],
    basis_name: Sequence[str],
    lx: int,
    ly: int,
    index: SiteIndexSelection | None = None,
    *,
    S: float = 1 / 2,
    ev: float = np.inf,
    m: float = 1.0,
    g: float = 1.0,
    pbc: bool = False,
    fermion: bool = False,
) -> dict[str, csr_matrix]:
    """Return horizontal hopping operators, including fermion signs if requested."""
    return _hopping_operators(
        basis,
        basis_name,
        lx,
        ly,
        ("hop_left", "hop_right"),
        index,
        S=S,
        ev=ev,
        m=m,
        g=g,
        pbc=pbc,
        fermion=fermion,
    )


def hop_y(
    basis: Mapping[str, Sequence[int]],
    basis_name: Sequence[str],
    lx: int,
    ly: int,
    index: SiteIndexSelection | None = None,
    *,
    S: float = 1 / 2,
    ev: float = np.inf,
    m: float = 1.0,
    g: float = 1.0,
    pbc: bool = False,
    fermion: bool = False,
) -> dict[str, csr_matrix]:
    """Return vertical hopping operators, including fermion signs if requested."""
    return _hopping_operators(
        basis,
        basis_name,
        lx,
        ly,
        ("hop_up", "hop_down"),
        index,
        S=S,
        ev=ev,
        m=m,
        g=g,
        pbc=pbc,
        fermion=fermion,
    )


def J_x(
    basis: Mapping[str, Sequence[int]],
    basis_name: Sequence[str],
    lx: int,
    ly: int,
    i: int,
    j: int,
    *,
    S: float = 1 / 2,
    ev: float = np.inf,
    m: float = 1.0,
    g: float = 1.0,
    pbc: bool = False,
    fermion: bool = False,
) -> csr_matrix:
    """Return horizontal current ``-i (hop_left - hop_right)`` at ``(i, j)``."""
    hoppings = hop_x(
        basis,
        basis_name,
        lx,
        ly,
        index=(i, j),
        S=S,
        ev=ev,
        m=m,
        g=g,
        pbc=pbc,
        fermion=fermion,
    )
    return (-1j * (hoppings["hop_left"] - hoppings["hop_right"])).tocsr()


def J_y(
    basis: Mapping[str, Sequence[int]],
    basis_name: Sequence[str],
    lx: int,
    ly: int,
    i: int,
    j: int,
    *,
    S: float = 1 / 2,
    ev: float = np.inf,
    m: float = 1.0,
    g: float = 1.0,
    pbc: bool = False,
    fermion: bool = False,
) -> csr_matrix:
    """Return vertical current ``-i (hop_up - hop_down)`` at ``(i, j)``."""
    hoppings = hop_y(
        basis,
        basis_name,
        lx,
        ly,
        index=(i, j),
        S=S,
        ev=ev,
        m=m,
        g=g,
        pbc=pbc,
        fermion=fermion,
    )
    return (-1j * (hoppings["hop_up"] - hoppings["hop_down"])).tocsr()


def curl_J(
    basis: Mapping[str, Sequence[int]],
    basis_name: Sequence[str],
    lx: int,
    ly: int,
    i: int,
    j: int,
    *,
    S: float = 1 / 2,
    ev: float = np.inf,
    m: float = 1.0,
    g: float = 1.0,
    pbc: bool = False,
    fermion: bool = False,
) -> csr_matrix:
    """Return ``J_y(i+1,j) - J_y(i,j) - J_x(i,j+1) + J_x(i,j)``."""
    if not 0 <= i < lx or not 0 <= j < ly:
        raise ValueError("(i, j) is outside the lattice")
    if not pbc and (i + 1 >= lx or j + 1 >= ly):
        raise ValueError("curl_J requires an interior plaquette for open boundaries")

    next_i = (i + 1) % lx
    next_j = (j + 1) % ly
    parameters = {
        "S": S,
        "ev": ev,
        "m": m,
        "g": g,
        "pbc": pbc,
        "fermion": fermion,
    }

    curl = (
        J_y(basis, basis_name, lx, ly, next_i, j, **parameters)
        - J_y(basis, basis_name, lx, ly, i, j, **parameters)
        - J_x(basis, basis_name, lx, ly, i, next_j, **parameters)
        + J_x(basis, basis_name, lx, ly, i, j, **parameters)
    )
    return curl.tocsr()


def Nf_i(
    state: str | NDArray[np.complex128],
    Lx: int,
    Ly: int,
    basis_name: BasisInput | None = None,
) -> NDArray[np.float64]:
    """Return the fermion occupation number per lattice site.

    For a compact U(1) basis string, the matter occupation of site ``(x, y)``
    is stored at compact-string index ``3 * (x * Ly + y)``. For a wavefunction,
    ``basis_name`` must be the ordered basis list or basis dictionary used for
    that vector; the returned value is ``<psi|n_i|psi>`` on each site.
    """
    if isinstance(state, str):
        if len(state) != 3 * Lx * Ly:
            raise ValueError("compact state length does not match 3 * Lx * Ly")

        occupations = np.zeros((Ly, Lx), dtype=np.float64)
        for x in range(Lx):
            for y in range(Ly):
                occupations[y, x] = int(state[3 * (x * Ly + y)])
        return occupations

    if basis_name is None:
        raise ValueError("basis_name is required when state is a wavefunction")

    psi = np.asarray(state, dtype=np.complex128)
    names = ordered_basis_names(basis_name)
    if psi.shape != (len(names),):
        raise ValueError("wavefunction length must match the basis size")

    probabilities = np.abs(psi) ** 2
    occupations = np.zeros((Ly, Lx), dtype=np.float64)
    for basis_index, basis_state in enumerate(names):
        occupations += probabilities[basis_index] * Nf_i(basis_state, Lx, Ly)

    return occupations
