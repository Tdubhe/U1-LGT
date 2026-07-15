"""Entropy helpers for U(1) basis states."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np

BasisInput = Union[Sequence[str], Mapping[str, Sequence[int]]]


@dataclass(frozen=True)
class EntropyPartition:
    """Precomputed subsystem/environment split for repeated entropy calls."""

    basis_size: int
    subsystem_keys: tuple[tuple[str, ...], ...]
    sector_state_indices: tuple[np.ndarray, ...]
    sector_rho_indices: tuple[np.ndarray, ...]


def ordered_basis_names(basis: BasisInput) -> list[str]:
    """Return basis labels ordered by their state-vector index."""
    if isinstance(basis, Mapping):
        return [
            state
            for state, _ in sorted(
                basis.items(),
                key=lambda item: item[1][0],
            )
        ]
    return list(basis)


def u1_site_indices(
    sites: Sequence[tuple[int, int]],
    Lx: int,
    Ly: int,
    *,
    include_matter: bool = True,
    include_horizontal: bool = True,
    include_vertical: bool = True,
) -> list[int]:
    """Return compact U(1) string indices for selected lattice sites.

    Each site ``(x, y)`` is stored as three compact-state entries:
    matter, horizontal/right link, and vertical/up link.
    """
    indices = []
    for x, y in sites:
        if x < 0 or x >= Lx or y < 0 or y >= Ly:
            raise ValueError("site coordinates are out of range")

        base = 3 * (x * Ly + y)
        if include_matter:
            indices.append(base)
        if include_horizontal:
            indices.append(base + 1)
        if include_vertical:
            indices.append(base + 2)

    return indices


def entropy_partition(
    basis_name: BasisInput,
    subsystem: Sequence[int],
    *,
    atol: float = 1e-12,
) -> EntropyPartition:
    """Precompute the subsystem/environment split for repeated entropy calls."""
    names = ordered_basis_names(basis_name)

    if not names:
        raise ValueError("basis_name must not be empty")

    nbits = len(names[0])
    if any(len(name) != nbits for name in names):
        raise ValueError("all basis states must have the same length")

    subsystem_tuple = tuple(subsystem)
    if len(set(subsystem_tuple)) != len(subsystem_tuple):
        raise ValueError("subsystem indices must be unique")
    if any(index < 0 or index >= nbits for index in subsystem_tuple):
        raise ValueError("subsystem indices are out of range")

    environment = tuple(index for index in range(nbits) if index not in subsystem_tuple)
    sectors: dict[tuple[str, ...], list[tuple[tuple[str, ...], int]]] = defaultdict(list)

    for state_index, basis_state in enumerate(names):
        subsystem_key = tuple(basis_state[index] for index in subsystem_tuple)
        environment_key = tuple(basis_state[index] for index in environment)
        sectors[environment_key].append((subsystem_key, state_index))

    subsystem_keys = tuple(
        sorted({key for sector in sectors.values() for key, _ in sector})
    )
    key_to_index = {key: index for index, key in enumerate(subsystem_keys)}

    sector_state_indices = []
    sector_rho_indices = []
    for sector in sectors.values():
        state_indices = []
        rho_indices = []
        for subsystem_key, state_index in sector:
            state_indices.append(state_index)
            rho_indices.append(key_to_index[subsystem_key])
        sector_state_indices.append(np.array(state_indices, dtype=int))
        sector_rho_indices.append(np.array(rho_indices, dtype=int))

    return EntropyPartition(
        basis_size=len(names),
        subsystem_keys=subsystem_keys,
        sector_state_indices=tuple(sector_state_indices),
        sector_rho_indices=tuple(sector_rho_indices),
    )


def entropy_from_partition(
    state: Sequence[complex],
    partition: EntropyPartition,
    *,
    base: float | None = np.e,
    normalize: bool = True,
    atol: float = 1e-12,
) -> float:
    """Return entropy using a precomputed :class:`EntropyPartition`."""
    psi = np.asarray(state, dtype=np.complex128).reshape(-1)
    if len(psi) != partition.basis_size:
        raise ValueError("state and partition basis sizes must match")

    norm = np.linalg.norm(psi)
    if norm <= atol:
        raise ValueError("state norm must be nonzero")
    if normalize:
        psi = psi / norm
    elif not np.isclose(norm, 1.0, atol=atol):
        raise ValueError("state must be normalized when normalize=False")

    rho = np.zeros(
        (len(partition.subsystem_keys), len(partition.subsystem_keys)),
        dtype=np.complex128,
    )

    for state_indices, indices in zip(
        partition.sector_state_indices,
        partition.sector_rho_indices,
    ):
        vector = psi[state_indices]
        keep = np.abs(vector) > atol
        if not np.any(keep):
            continue
        vector = vector[keep]
        indices = indices[keep]
        rho[np.ix_(indices, indices)] += np.outer(vector, vector.conj())

    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = eigenvalues[eigenvalues > atol]
    entropy = -np.sum(eigenvalues * np.log(eigenvalues))

    if base is not None:
        if base <= 0 or np.isclose(base, 1.0):
            raise ValueError("base must be positive and different from 1")
        entropy /= np.log(base)

    return float(np.real_if_close(entropy))


def entanglement_entropy(
    state: Sequence[complex],
    basis_name: BasisInput,
    subsystem: Sequence[int],
    *,
    base: float | None = np.e,
    normalize: bool = True,
    atol: float = 1e-12,
) -> float:
    """Return the bipartite von Neumann entropy of ``state``.

    ``state`` is a wavefunction in the generated U(1) basis order. ``basis_name``
    may be either the ordered ``basis_names`` list or the ``basis`` dictionary
    returned by ``basis_generator``. ``subsystem`` contains the compact-state
    positions kept in the reduced density matrix; all other positions are
    traced out.
    """
    partition = entropy_partition(basis_name, subsystem, atol=atol)
    return entropy_from_partition(
        state,
        partition,
        base=base,
        normalize=normalize,
        atol=atol,
    )


def measure_entropy(
    state: Sequence[complex],
    basis_name: BasisInput,
    subsystem: Sequence[int],
    *,
    base: float | None = np.e,
    normalize: bool = True,
    atol: float = 1e-12,
) -> float:
    """Alias for :func:`entanglement_entropy`."""
    return entanglement_entropy(
        state,
        basis_name,
        subsystem,
        base=base,
        normalize=normalize,
        atol=atol,
    )
