# ReducedBasisMethods.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliarcm.github.io/ReducedBasisMethods.jl/stable)
[![Latest](https://img.shields.io/badge/docs-latest-blue.svg)](https://juliarcm.github.io/ReducedBasisMethods.jl/latest)
[![PkgEval Status](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/R/ReducedBasisMethods.svg)](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/R/ReducedBasisMethods.html)
[![Build Status](https://github.com/JuliaRCM/ReducedBasisMethods.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaRCM/ReducedBasisMethods.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaRCM/ReducedBasisMethods.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaRCM/ReducedBasisMethods.jl)

*ReducedBasisMethods.jl* implements proper orthogonal decomposition (POD), proper symplectic
decomposition (PSD), and discrete empirical interpolation (DEIM) methods for structure-preserving
model order reduction of Hamiltonian dynamical systems in Julia. Built on
[ReducedComplexityModeling.jl](https://github.com/JuliaRCM/ReducedComplexityModeling.jl),
[GeometricEquations.jl](https://github.com/JuliaGNI/GeometricEquations.jl), and
[MultiIndexArrays.jl](https://github.com/JuliaGNI/MultiIndexArrays.jl), the package constructs
reduced bases from snapshot data, performs blockwise projection and lifting, applies nonlinear
hyper-reduction, and emits reduced Hamiltonian ODE and partitioned ODE problems for integration
with compatible solvers.

## Example: Symplectic vs. POD Reduction of a Nonlinear Wave

Reducing a 1D periodic nonlinear Klein–Gordon lattice ($2N = 128 \to 2k = 12$ modes) from
training snapshots on $t \in [0, 6]$ and extrapolating to $t = 16$ with `ImplicitMidpoint()`
illustrates why preserving symplectic structure matters. `CotangentLiftSVD` maintains a canonical
reduced Hamiltonian $\tilde{H}(z) = H(Az)$ whose energy error stays bounded around $10^{-4}$
throughout extrapolation, whereas non-symplectic `PODSVD` of the same reduced dimension exhibits
orders-of-magnitude larger energy drift:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/reduced_basis/symplectic_psd_dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/reduced_basis/symplectic_psd_light.webp">
  <img alt="Symplectic CotangentLiftSVD versus non-symplectic PODSVD model order reduction on a 1D nonlinear Klein-Gordon wave: CotangentLiftSVD tracks the full-order wave profile and keeps reduced energy drift bounded around 1e-4 during extrapolation, while PODSVD drifts by orders of magnitude." src="https://juliagni.github.io/GeometricFigures.jl/animations/reduced_basis/symplectic_psd_light.webp" width="100%">
</picture>

Reproduce this animation from the repository root (requiring `img2webp` on `PATH`, or pass
`--keyframes-only` for static PNGs):

```sh
julia --startup-file=no --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=scripts scripts/readme_animations.jl --results-dir results
```

## Features

- **Reduced basis construction (`ReducedBasis`)**: Build reduced bases from `Float32` or `Float64`
  snapshot matrices using POD (`PODSVD`, `PODEVD`) or symplectic PSD (`CotangentLiftSVD`,
  `CotangentLiftEVD`, `ComplexSVD`) algorithms, with truncation by fixed rank `k` or energy
  `tolerance`.
- **Projection, lifting, and error diagnostics**: Map between full and reduced coordinates without
  assembling dense symplectic matrices via `ReducedComplexityModeling.project` and `lift`, and
  measure absolute Frobenius-norm errors with `projection_error` and `reduction_error`.
- **Nonlinear hyper-reduction (DEIM and Symplectic DEIM)**: Compute greedy DEIM interpolation
  indices and matrices (`get_DEIM_indices`, `get_DEIM_interpolation_matrix`) with HDF5 persistence
  (`save_DEIM_interpolation_matrix`, `load_DEIM_interpolation_matrix`), and construct
  structure-preserving reduced Hamiltonians with `SymplecticDEIM` and `hamiltonian_gradient!`.
- **Reduced Hamiltonian problem emission**: Emit `GeometricEquations.ODEProblem` instances from
  any `ReducedBasis` or `SymplecticDEIM` system via `reduced_ode`, and
  `GeometricEquations.PODEProblem` instances from a symplectic (PSD) `ReducedBasis` or
  `SymplecticDEIM` system via `reduced_pode`.
- **Reduced grid tensors (`ReducedTensor`)**: Lazily project the first two indices of a rank-3
  `MultiIndexArrays.GridTensor` along its periodic stencil.
- **HDF5 persistence and Makie diagnostics**: Save and load `ReducedBasis` objects with `h5save`,
  `h5load`, and HDF5 `ReducedBasis` constructors, and plot singular-value or Gram spectra on a
  logarithmic axis with `spectrumplot` when `Makie` (for example `CairoMakie`) is loaded.

## Installation

*ReducedBasisMethods.jl* requires Julia 1.12 or later. Install it from the Julia REPL:

```julia
]add ReducedBasisMethods
```

## Quick Start

The example below imports `ReducedComplexityModeling` directly, so add it to your active
environment if it is not installed yet:

```julia
]add ReducedComplexityModeling
```

It constructs a symplectic reduced basis from a stacked canonical snapshot matrix
$S = [Q; P] \in \mathbb{R}^{2N \times m}$, projects an initial condition, evaluates the projection
error, and emits reduced Hamiltonian problems:

```julia
using ReducedBasisMethods
using ReducedComplexityModeling: Parameter, ParameterSpace, project

# Stacked canonical snapshot matrix S = [Q; P] of size 2N × m
N, m = 50, 30
S = randn(2N, m)
paramspace = ParameterSpace(Parameter(:μ, 0.0, 1.0, 2))

# Construct a symplectic reduced basis with the cotangent lift SVD
b = ReducedBasis(CotangentLiftSVD(), S, NamedTuple(), paramspace; k = 5)

# Project an initial state and compute the snapshot projection error
x0 = S[:, 1]
z0 = project(b, x0)
err = projection_error(b, S)

# Emit reduced Hamiltonian ODE and partitioned ODE problems for H(x) = ½ xᵀx
oscillator!(g, t, x, params) = (g .= x)
ode_prob = reduced_ode(b, oscillator!, (0.0, 10.0), 0.01, z0)
pode_prob = reduced_pode(b, oscillator!, (0.0, 10.0), 0.01, z0)
```

To plot the spectrum stored in `b.Λ`, install a `Makie` backend such as `CairoMakie`
(`]add CairoMakie`) and load it alongside `ReducedBasisMethods`:

```julia
using ReducedBasisMethods, CairoMakie

save("spectrum.png", spectrumplot(b.Λ; ylabel = "λᵢ"))
```

## Documentation

Full API reference and usage details are available in the hosted documentation:

- [Stable documentation](https://juliarcm.github.io/ReducedBasisMethods.jl/stable)
- [Latest documentation](https://juliarcm.github.io/ReducedBasisMethods.jl/latest)

## References

- S. Chaturantabut and D. C. Sorensen, *Nonlinear model reduction via discrete empirical
  interpolation*, SIAM Journal on Scientific Computing, 32(5):2737–2764, 2010.
  [doi:10.1137/090766498](https://doi.org/10.1137/090766498)
- L. Peng and K. Mohseni, *Symplectic model reduction of Hamiltonian systems*, SIAM Journal on
  Scientific Computing, 38(1):A1–A27, 2016.
  [doi:10.1137/140978922](https://doi.org/10.1137/140978922)

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for git-hook setup and usage.
