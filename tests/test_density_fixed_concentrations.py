"""Density closure ``fixed_concentrations``: n_e evolves with the electron particle
flux and every ion stays at its fraction of n_e."""

import dataclasses
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from NEOPAX._fem import conservative_update
from NEOPAX._state import TransportState
from NEOPAX._transport_equations import (
    PARTICLE_FLUX_PHYSICAL_TO_STATE,
    DensityEquation,
    build_density_equation,
)


@dataclasses.dataclass(frozen=True)
class Species:
    charge_qp: jnp.ndarray
    names: tuple[str, ...]
    ion_indices: tuple[int, ...]
    number_species: int = 4


SPECIES = Species(charge_qp=jnp.array([-1.0, 1.0, 1.0, 2.0]), names=("e", "D", "T", "He"),
                  ion_indices=(1, 2, 3))
DR = jnp.array([0.3, 0.3, 0.4])
VPRIME = jnp.array([0.5, 1.5, 2.6])
VPRIME_HALF = jnp.array([0.0, 1.0, 2.0, 3.2])
# Face particle fluxes of each species (state units), all different, so that the
# independent closure would move the concentrations.
FACES = jnp.array([[0.0, 0.4, 0.9, 1.1],
                   [0.0, 0.1, 0.5, 0.2],
                   [0.0, 0.3, -0.2, 0.6],
                   [0.0, -0.1, 0.05, 0.3]])


def _state():
    ions = jnp.array([[0.47, 0.40, 0.30], [0.45, 0.41, 0.29], [0.02, 0.015, 0.01]])
    n_e = jnp.sum(SPECIES.charge_qp[1:, None] * ions, axis=0)
    density = jnp.concatenate([n_e[None, :], ions])
    return TransportState(density=density, pressure=density, Er=jnp.zeros(3))


def _equation(closure, source=None):
    return DensityEquation(
        dr_cells=DR, Vprime=VPRIME, Vprime_half=VPRIME_HALF,
        flux_model=lambda state: {"Gamma": jnp.zeros_like(state.density)},
        flux_faces_builder=lambda gamma, mode: FACES,
        active_species_mask=jnp.ones(4, dtype=bool),
        independent_density_mask=jnp.array([False, True, True, True]),
        particle_flux_reconstruction="centered",
        source_model=None if source is None else (lambda state: source),
        species=SPECIES, density_closure=closure)


def _divergence():
    return jnp.stack([conservative_update(f, DR, VPRIME, VPRIME_HALF) for f in FACES])


def test_ions_follow_the_electron_rate_and_keep_their_concentrations():
    state = _state()
    rhs = _equation("fixed_concentrations")(state)
    rate_e = _divergence()[0]
    concentration = state.density[1:] / state.density[0]
    assert jnp.allclose(rhs[0], 0.0)                                   # rebuilt by quasineutrality
    assert jnp.allclose(rhs[1:], concentration * rate_e)
    # dn_e/dt from quasineutrality is the electron rate, so d(n_i/n_e)/dt = 0.
    assert jnp.allclose(jnp.sum(SPECIES.charge_qp[1:, None] * rhs[1:], axis=0), rate_e)


def test_independent_closure_moves_each_species_with_its_own_flux():
    rhs = _equation("independent")(_state())
    assert jnp.allclose(rhs[0], 0.0)
    assert jnp.allclose(rhs[1:], _divergence()[1:])


def test_ion_sources_enter_as_the_electrons_they_bring():
    state = _state()
    source = jnp.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.0]])
    rhs = _equation("fixed_concentrations", source)(state)
    rate_e = _divergence()[0] + jnp.array([0.2 + 2 * 0.05, 0.1, 0.0])
    assert jnp.allclose(rhs[1:], state.density[1:] / state.density[0] * rate_e)
    components = _equation("fixed_concentrations", source).debug_components(state)
    assert jnp.allclose(components["density_rhs"], rhs)


def test_fixed_concentrations_needs_every_ion_evolved():
    field = SimpleNamespace(r_grid_half=jnp.array([0.0, 0.3, 0.6, 1.0]), Vprime=VPRIME,
                            Vprime_half=VPRIME_HALF)
    with pytest.raises(ValueError, match="not evolved: \\['He'\\]"):
        build_density_equation(field, None, None, None, SPECIES,
                               active_species_mask=jnp.array([True, True, True, False]),
                               density_closure="fixed_concentrations")
    with pytest.raises(ValueError, match="unknown density_closure"):
        build_density_equation(field, None, None, None, SPECIES, density_closure="frozen")
    assert PARTICLE_FLUX_PHYSICAL_TO_STATE > 0


def _temperature_equation(closure, fluxes):
    from NEOPAX._transport_equations import TemperatureEquation

    return TemperatureEquation(
        dr_cells=DR, Vprime=VPRIME, Vprime_half=VPRIME_HALF,
        flux_model=lambda state: fluxes,
        flux_faces_builder=lambda flux, mode="centered": jnp.concatenate(
            [jnp.zeros_like(flux[:, :1]), 0.5 * (flux[:, 1:] + flux[:, :-1]), flux[:, -1:]],
            axis=1),
        temperature_ghost_builder=lambda T: jnp.concatenate([T[:, :1], T, T[:, -1:]], axis=1),
        charge_qp=SPECIES.charge_qp, active_species_mask=jnp.ones(4, dtype=bool),
        heat_flux_reconstruction="centered", convection_reconstruction="centered",
        species=SPECIES, density_closure=closure)


def test_energy_is_convected_and_worked_with_the_closures_particle_flux():
    """Under fixed concentrations the convective energy flux and the E_r work of
    species s use c_s Gamma_e; the conducted heat flux is the flux model's."""
    state = dataclasses.replace(_state(), Er=jnp.array([-2.0, -5.0, -3.0]))
    state = dataclasses.replace(state, pressure=state.density * jnp.array([[9.0, 7.0, 4.0]]))
    gamma_neo = jnp.array([[0.3, 0.6, 0.8], [0.2, 0.5, 0.1], [0.4, -0.1, 0.3], [-0.2, 0.1, 0.4]])
    gamma_turb = jnp.array([[0.1, 0.2, 0.2], [0.3, 0.1, 0.0], [0.0, 0.2, 0.1], [0.1, 0.0, -0.1]])
    fluxes = {"Q": jnp.ones((4, 3)), "Gamma": gamma_neo + gamma_turb, "Gamma_neo": gamma_neo,
              "Gamma_turb": gamma_turb}
    c = state.density / state.density[0]
    closed = {"Q": fluxes["Q"], **{k: c * v[0] for k, v in fluxes.items() if k != "Q"}}
    fixed = _temperature_equation("fixed_concentrations", fluxes)(state)
    own = _temperature_equation("independent", fluxes)(state)
    close = lambda a, b: jnp.allclose(a, b, rtol=1e-12, atol=0.0)  # noqa: E731 (values ~1e-19)
    assert close(fixed, _temperature_equation("independent", closed)(state))
    assert not close(fixed[1:], own[1:])
    assert close(fixed[0], own[0])                     # the electrons already move with Gamma_e


def test_fixed_concentrations_builds_inside_a_jax_trace():
    """The equation system is built inside jit by callers that compile the whole
    transport step; the closure's check reads the configuration's flags."""
    import jax

    field = SimpleNamespace(r_grid_half=jnp.array([0.0, 0.3, 0.6, 1.0]), Vprime=VPRIME,
                            Vprime_half=VPRIME_HALF)

    @jax.jit
    def build_and_use(density):
        equation = build_density_equation(field, None, None, None, SPECIES,
                                          active_species_mask=[False, True, True, True],
                                          density_closure="fixed_concentrations")
        return equation.independent_density_mask.astype(density.dtype) * density[:, 0]

    assert jnp.allclose(build_and_use(_state().density), jnp.array([0.0, 0.47, 0.45, 0.02]))
