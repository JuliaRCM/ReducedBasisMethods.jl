# ReducedBasisMethods.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliagni.github.io/ReducedBasisMethods.jl/stable)
[![Latest](https://img.shields.io/badge/docs-latest-blue.svg)](https://juliagni.github.io/ReducedBasisMethods.jl/latest)
[![PkgEval Status](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/R/ReducedBasisMethods.svg)](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/R/ReducedBasisMethods.html)
[![Build Status](https://github.com/JuliaGNI/ReducedBasisMethods.jl/workflows/CI/badge.svg)](https://github.com/JuliaGNI/ReducedBasisMethods.jl/actions)
[![Coverage](https://codecov.io/gh/JuliaGNI/ReducedBasisMethods.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaGNI/ReducedBasisMethods.jl)

This package implements structure-preserving reduced basis methods for Hamiltonian and dynamical
systems, including proper orthogonal decomposition (`PODSVD`, `PODEVD`), symplectic proper
symplectic decomposition (`CotangentLiftSVD`, `CotangentLiftEVD`, `ComplexSVD`), empirical
interpolation (`SymplecticDEIM`), and reduced equation emission (`reduced_ode`, `reduced_pode`) for
[GeometricEquations.jl](https://github.com/JuliaGNI/GeometricEquations.jl).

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

## Installation

*ReducedBasisMethods.jl* and all of its dependencies can be installed via the Julia REPL by typing 
```julia
]add ReducedBasisMethods
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for git-hook setup and usage.
