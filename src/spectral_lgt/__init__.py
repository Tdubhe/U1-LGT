"""Spectral lattice gauge theory utilities."""

from .models.u1.basis import basis_generator
from .models.u1.converters import (
    converter_b2f,
    converter_f2s,
    converter_full,
    converter_half,
    inverse_converter_full,
)
from .models.u1.dynamics import (
    apply_hopping_spinS_fast,
    apply_plaquette_spinS_fast,
    generate_all_reachable_configs,
    hopping_checker,
    plaquette_checker,
)
from .models.u1.hamiltonian import ham, mag, mag_y, trotter_ham
from .models.u1.entropy import (
    EntropyPartition,
    entanglement_entropy,
    entropy_from_partition,
    entropy_partition,
    measure_entropy,
    ordered_basis_names,
    u1_site_indices,
)
from .models.u1.observable import (
    J_x,
    J_y,
    Nf_i,
    curl_J,
    hop_x,
    hop_y,
)
from .models.u1.plotting import plot_lattice_charge, plot_lattice_fermion
from .simulation import ed, simulate_dynamics

__all__ = [
    "apply_hopping_spinS_fast",
    "apply_plaquette_spinS_fast",
    "basis_generator",
    "converter_b2f",
    "converter_f2s",
    "converter_full",
    "converter_half",
    "curl_J",
    "ed",
    "EntropyPartition",
    "entanglement_entropy",
    "entropy_from_partition",
    "entropy_partition",
    "generate_all_reachable_configs",
    "ham",
    "hop_x",
    "hop_y",
    "hopping_checker",
    "inverse_converter_full",
    "J_x",
    "J_y",
    "mag",
    "mag_y",
    "measure_entropy",
    "Nf_i",
    "ordered_basis_names",
    "plaquette_checker",
    "plot_lattice_charge",
    "plot_lattice_fermion",
    "simulate_dynamics",
    "trotter_ham",
    "u1_site_indices",
]
