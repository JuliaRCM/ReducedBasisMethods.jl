using ExplicitImports
using ReducedBasisMethods
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :H5DataStore,  # HDF5
)
const NON_PUBLIC_QUALIFIED = (
    :gesvd!,       # LinearAlgebra.LAPACK
)

test_explicit_imports(ReducedBasisMethods;
    no_implicit_imports = false,  # uses implicit `using HDF5`, `using LinearAlgebra`, `using ReducedComplexityModeling`
    all_explicit_imports_are_public = (; ignore = NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED))

using CairoMakie
const MAKIE_EXT = Base.get_extension(ReducedBasisMethods, :ReducedBasisMethodsMakieExt)
@test MAKIE_EXT isa Module
test_explicit_imports(MAKIE_EXT;
    no_implicit_imports = false)  # uses implicit `using Makie` and `using ReducedBasisMethods`
