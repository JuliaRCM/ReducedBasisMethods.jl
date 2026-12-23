using LinearAlgebra
using Random
using ReducedBasisMethods
using ReducedComplexityModeling: project
using Test

include("helpers/allocations.jl")
include("helpers/spectra.jl")

Random.seed!(41)

@testset "Symplectic identities" begin
    for T in (Float32, Float64)
        for (N, m) in ((200, 30), (40, 60))
            @testset "$T, N = $N, m = $m" begin
                # Rank-2 data like the paper's: `[q; p]` built from two N-vectors.
                S = cotangent_snapshot(low_rank_matrix(T, N, 2m, T[0.5, 0.25]))
                JN = symplectic_form(T, N)
                Id = Matrix{T}(I, 2N, 2N)

                for k in (5, 20)
                    Jk = symplectic_form(T, k)
                    for alg in (CotangentLiftSVD(), CotangentLiftEVD(), ComplexSVD())
                        @testset "$(nameof(typeof(alg))), k = $k" begin
                            b = ReducedBasis(alg, S, NamedTuple(), testparamspace(); k = k)
                            A = Matrix(b)

                            # Check 2 and check 4: `A⁺A = I`, `AᵀJ_N A = J_k`, and the symplectic
                            # inverse the blockwise `project` applies, all to `N·eps(T)` in the
                            # 2-norm. `J` is dense and built here, never formed in the package.
                            @test opnorm(A' * A - I) ≤ N * eps(T)
                            @test opnorm(A' * JN * A - Jk) ≤ N * eps(T)
                            @test opnorm(project(b, Id) - Jk' * A' * JN) ≤ N * eps(T)

                            if alg isa ComplexSVD
                                @test b.Ψ !== nothing
                                @test size(b.Ψ) == (N, k)
                            else
                                @test b.Ψ === nothing
                            end
                        end
                    end
                end

                # The assembled cotangent-lift basis is `diag(Φ, Φ)`.
                b = ReducedBasis(
                    CotangentLiftEVD(), S, NamedTuple(), testparamspace(); k = 5)
                A = Matrix(b)
                @test A[1:N, 1:5] == b.Φ
                @test A[(N + 1):(2N), 6:10] == b.Φ
                @test iszero(A[1:N, 6:10])
                @test iszero(A[(N + 1):(2N), 1:5])
            end
        end
    end
end

@testset "Reference projectors" begin
    for T in (Float32, Float64)
        σ10 = T.(2.0 .^ (-(1:10)))
        k = 5

        # Check 4: the complex route agrees with the reference `svd(Q + iP)` through `AAᵀ`.
        # A phase of a column rotates `(Φⱼ, Ψⱼ)`, and a basis built from `conj(U)` spans
        # `X - iV`; only the projector tells them apart.
        for (N, m) in ((200, 30), (40, 60))
            C = complex_low_rank_matrix(T, N, m, σ10)
            S = complex_snapshot(C)
            b = ReducedBasis(ComplexSVD(), S, NamedTuple(), testparamspace(); k = k)

            U = svd(C).U[:, 1:k]
            Ar = [real(U) -imag(U); imag(U) real(U)]
            @test opnorm(Matrix(b) * Matrix(b)' - Ar * Ar') ≤ √eps(T)
        end
    end
end

@testset "Round trip" begin
    for T in (Float32, Float64)
        σ10 = T.(2.0 .^ (-(1:10)))
        k = 5
        tail(σ) = sum(abs2, σ[(k + 1):end])

        for (N, m) in ((200, 30), (40, 60))
            @testset "$T, N = $N, m = $m" begin
                SP = low_rank_matrix(T, N, m, σ10)
                for alg in (PODSVD(), PODEVD())
                    b = ReducedBasis(alg, SP, NamedTuple(), testparamspace(); k = k)
                    @test abs(projection_error(b, SP)^2 - tail(σ10)) ≤ √eps(T) * tail(σ10)
                end

                M = low_rank_matrix(T, N, 2m, σ10)
                S = cotangent_snapshot(M)
                for alg in (CotangentLiftSVD(), CotangentLiftEVD())
                    b = ReducedBasis(alg, S, NamedTuple(), testparamspace(); k = k)
                    @test abs(projection_error(b, S)^2 - tail(σ10)) ≤ √eps(T) * tail(σ10)
                end

                C = complex_low_rank_matrix(T, N, m, σ10)
                SC = complex_snapshot(C)
                b = ReducedBasis(ComplexSVD(), SC, NamedTuple(), testparamspace(); k = k)
                @test abs(projection_error(b, SC)^2 - tail(svd(C).S)) ≤
                      √eps(T) * tail(svd(C).S)
            end
        end
    end
end

@testset "Projection and reduction error" begin
    for T in (Float32, Float64)
        σ10 = T.(2.0 .^ (-(1:10)))
        S = low_rank_matrix(T, 40, 60, σ10)
        k = 5
        b = ReducedBasis(PODSVD(), S, NamedTuple(), testparamspace(); k = k)

        # `projection_error` is the residual norm, and not some other measure of the basis.
        @test projection_error(b, S) == norm(S - lift(b, project(b, S)))

        # `reduction_error` lifts the reduced trajectory: it must not project `X` again.
        Z₀ = rand(T, k, 2)
        X = lift(b, Z₀)
        Z = copy(Z₀)
        Z[1, 1] += 0.37
        @test reduction_error(b, X, Z) ≈ 0.37
        @test reduction_error(b, X, Z₀) == 0

        # An `X` with a component outside the basis separates the two: the full-space residual is
        # larger than the reduced-coordinate difference, which a measurement made after `project`
        # would also give.
        W = S[:, 1:2] - lift(b, project(b, S[:, 1:2]))
        Xw = lift(b, Z₀) + W
        @test norm(W) > 0
        @test reduction_error(b, Xw, Z) ≈ hypot(reduction_error(b, X, Z), norm(W))

        # A vector and a matrix take the same route.
        x = S[:, 1]
        @test project(b, x) ≈ project(b, S)[:, 1]
        @test lift(b, project(b, x)) ≈ lift(b, project(b, S))[:, 1]
    end
end

@testset "Inference" begin
    for T in (Float32, Float64)
        σ10 = T.(2.0 .^ (-(1:10)))
        SP = low_rank_matrix(T, 40, 60, σ10)
        C = complex_low_rank_matrix(T, 40, 60, σ10)
        SC = complex_snapshot(C)
        M = low_rank_matrix(T, 40, 60, σ10)
        SL = cotangent_snapshot(M)

        for alg in (PODSVD(), PODEVD(), CotangentLiftSVD(), CotangentLiftEVD(), ComplexSVD())
            S = alg isa ComplexSVD ? SC : (alg isa Union{PODSVD, PODEVD} ? SP : SL)
            b = ReducedBasis(alg, S, NamedTuple(), testparamspace(); k = 5)
            r = alg isa Union{PODSVD, PODEVD} ? 5 : 10

            x = rand(T, size(S, 1))
            X = rand(T, size(S, 1), 3)
            z = rand(T, r)
            Z = rand(T, r, 3)

            @test (@inferred project(b, x)) isa Vector{T}
            @test (@inferred project(b, X)) isa Matrix{T}
            @test (@inferred lift(b, z)) isa Vector{T}
            @test (@inferred lift(b, Z)) isa Matrix{T}
            @test (@inferred projection_error(b, X)) isa T
            @test (@inferred reduction_error(b, X, Z)) isa T
        end
    end
end

# The mixed-input fixture. The no-power-of-2 condition is on the `Float64` input,
# which a `Float32` basis reads: none of its entries is representable in `Float32`
# (`1 + 1e-10` rounds to `1`), so a projection carried through that precision misses the
# bound below. The `Float32` input uses the rounded values of `1 + 0.1i` for `i = 1:n`.
mixed_input(::Type{Float64}, n::Int) = 1 .+ 1e-10 .* (1:n)
mixed_input(::Type{Float32}, n::Int) = Float32(1) .+ Float32(0.1) .* (1:n)

@testset "Mixed element types" begin
    # `project` returns the element type of `b.Φ' * x`, and not the element type of the basis: the
    # coordinates of a `Float32` snapshot read in `Float64` are `Float64`.
    for (BT, XT) in ((Float32, Float64), (Float64, Float32))
        @testset "$(BT) basis, $(XT) input" begin
            N, m, k = 40, 20, 5
            rtol = 2N * eps(Float64)
            σ = BT.(2.0 .^ (-(1:10)))
            SP = low_rank_matrix(BT, N, m, σ)
            SL = cotangent_snapshot(low_rank_matrix(BT, N, 2m, σ))
            SC = complex_snapshot(complex_low_rank_matrix(BT, N, m, σ))

            for alg in (PODSVD(), PODEVD(), CotangentLiftSVD(), CotangentLiftEVD(),
                ComplexSVD())
                S = alg isa ComplexSVD ? SC : (alg isa Union{PODSVD, PODEVD} ? SP : SL)
                b = ReducedBasis(alg, S, NamedTuple(), testparamspace(); k = k)
                v = mixed_input(XT, size(S, 1))
                X = v .* [XT(1) XT(2) XT(3)]

                @testset "$(nameof(typeof(alg)))" begin
                    for x in (X, v)
                        @test eltype(project(b, x)) === Float64
                        @test eltype(lift(b, project(b, x))) === Float64
                        @test (@inferred project(b, x)) ≈ Matrix(b)' * x rtol = rtol
                    end
                end
            end
        end
    end
end

@testset "Mismatched domains" begin
    # The blockwise maps read the full-space and the reduced coordinates in blocks, so a row count
    # that does not match the basis is refused before the read, and not sliced away in silence.
    for alg in (CotangentLiftSVD(), CotangentLiftEVD(), ComplexSVD())
        b = ReducedBasis(alg, ones(6, 2), NamedTuple(), testparamspace(); k = 1)  # N = 3, k = 1

        @test size(project(b, ones(6, 1))) == (2, 1)
        @test size(lift(b, ones(2, 1))) == (6, 1)
        for n in (5, 7)
            @test_throws DimensionMismatch project(b, ones(n, 1))
            @test_throws DimensionMismatch project(b, ones(n))
        end
        for n in (1, 3)
            @test_throws DimensionMismatch lift(b, ones(n, 1))
            @test_throws DimensionMismatch lift(b, ones(n))
        end
    end
end

# A concrete barrier that delegates to `min_allocated` over ten warm repeats.
allocations(f::F, b::B, x::X) where {F, B, X} = min_allocated(10, f, b, x)
function lift_output(b, Z)
    similar(b.Φ, promote_type(eltype(b.Φ), eltype(Z)), 2size(b.Φ, 1), size(Z, 2))
end

mutable struct CountingAlloc{T <: Tuple}
    calls::Int
    alloc_on::T
end

function (c::CountingAlloc)(sink)
    c.calls += 1
    if c.calls in c.alloc_on
        v = Vector{Int}(undef, 16)
        v[1] = c.calls
        sink[] = v
    else
        sink[][1] = c.calls
    end
    return nothing
end

function kw_alloc_probe(sink, seen; n, allocate::Bool)
    seen[] = n
    if allocate
        v = Vector{Int}(undef, n)
        v[1] = n
        sink[] = v
    else
        sink[][1] = n
    end
    return nothing
end

@testset "min_allocated" begin
    sink = Ref(zeros(Int, 16))
    seen = Ref(0)

    # Positive control: an always-allocating call reads > 0 for both the default and explicit `n`.
    @test min_allocated(collect, randn(16)) > 0
    @test min_allocated(3, collect, randn(16)) > 0

    # Invalid repeat count: `n < 1` throws before invoking `f`.
    rejected = CountingAlloc(0, (1,))
    @test_throws r"^ArgumentError: min_allocated requires n >= 1" min_allocated(
        0, rejected, sink)
    @test_throws r"^ArgumentError: min_allocated requires n >= 1" min_allocated(
        -1, rejected, sink)
    @test rejected.calls == 0

    # Warm-up exclusion: call 1 allocates, call 2 does not; `n = 1` discards the warm-up reading.
    warmup = CountingAlloc(0, (1,))
    bytes = min_allocated(1, warmup, sink)
    @test warmup.calls == 2
    if Base.JLOptions().code_coverage == 0
        @test bytes == 0
    end

    # Spike rejection: spikes on the first and last measured calls do not mask a clean reading.
    spiky = CountingAlloc(0, (1, 2, 4, 5, 6))
    bytes = min_allocated(spiky, sink)
    @test spiky.calls == 6
    if Base.JLOptions().code_coverage == 0
        @test bytes == 0
    end

    # Default `n = 5` reaches the fifth measured call (call 6 overall).
    late = CountingAlloc(0, (1, 2, 3, 4, 5))
    bytes = min_allocated(late, sink)
    @test late.calls == 6
    if Base.JLOptions().code_coverage == 0
        @test bytes == 0
    end

    # Explicit `n`: `n = 2` stops at call 3 (all allocating), while `n = 3` reaches call 4 (0 B).
    exact = CountingAlloc(0, (1, 2, 3))
    @test min_allocated(2, exact, sink) > 0
    @test exact.calls == 3
    exact.calls = 0
    bytes = min_allocated(3, exact, sink)
    @test exact.calls == 4
    if Base.JLOptions().code_coverage == 0
        @test bytes == 0
    end

    # Keyword forwarding (including a keyword named `n`, which does not collide with positional `n`).
    bytes = min_allocated(kw_alloc_probe, sink, seen; n = 7, allocate = false)
    @test seen[] == 7
    if Base.JLOptions().code_coverage == 0
        @test bytes == 0
    end
    @test min_allocated(kw_alloc_probe, sink, seen; n = 16, allocate = true) > 0
    @test seen[] == 16

    bytes = min_allocated(3, kw_alloc_probe, sink, seen; n = 9, allocate = false)
    @test seen[] == 9
    if Base.JLOptions().code_coverage == 0
        @test bytes == 0
    end
    @test min_allocated(3, kw_alloc_probe, sink, seen; n = 16, allocate = true) > 0
    @test seen[] == 16
end

@testset "Projection allocation" begin
    # `project` is called once per integration step and its output is `2k × p` whatever the number
    # of rows of the snapshot. A tenfold increase of those rows must not cost more than the output
    # does, or the call copies what it reads. The barrier, the warm call, one BLAS thread and the
    # minimum of ten repeats are what make the count reproducible; the 2 KiB slack is far below one
    # copied `1800 × 3` block.
    threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        for T in (Float32, Float64)
            for alg in (CotangentLiftSVD(), CotangentLiftEVD(), ComplexSVD())
                bytes = Int[]
                for N in (200, 2000)
                    b = ReducedBasis(
                        alg, randn(T, 2N, 20), NamedTuple(), testparamspace(); k = 5)
                    X = randn(T, 2N, 3)
                    push!(bytes, allocations(project, b, X))
                end
                @test abs(last(bytes) - first(bytes)) ≤ 2048
            end
        end
        for T in (Float32, Float64),
            alg in (CotangentLiftSVD(), CotangentLiftEVD(), ComplexSVD())

            for N in (200, 2000)
                b = ReducedBasis(
                    alg, randn(T, 2N, 20), NamedTuple(), testparamspace(); k = 5)
                Z = randn(T, 10, 3)
                bytes = allocations(lift, b, Z)
                output_bytes = allocations(lift_output, b, Z)
                @test bytes ≤ output_bytes + 2048
            end
        end

        # The barrier sees an allocation.
        b = ReducedBasis(PODSVD(), randn(200, 20), NamedTuple(), testparamspace(); k = 5)
        @test allocations((b, x) -> collect(x), b, randn(200, 3)) > 0
    finally
        BLAS.set_num_threads(threads)
    end
end

# The `claim:<id>` testsets below test statements of Formal's claim registry on the package's
# output. They run in `Rational{BigInt}`, which `Matrix(b)` and `project` take, so every
# comparison is exact: `==` where the claim's hypotheses hold and `!=` where one fails. The bases
# have `N = 3` and `k = 2`; the columns `a₁ = (3/5, 4/5, 0)` and `a₂ = (0, 0, 1)` are orthonormal.
const Q = Rational{BigInt}
const J₃ = symplectic_form(Q, 3)
const J₂ = symplectic_form(Q, 2)
const I₆ = Matrix{Q}(I, 6, 6)
const I₄ = Matrix{Q}(I, 4, 4)
const a₁ = Q[3 // 5, 4 // 5, 0]
const a₂ = Q[0, 0, 1]

# A basis from its fields. The snapshot constructor takes `Float32` and `Float64` only, and the
# claims are about the assembled `A` and `project`, not about the decomposition that finds `Φ`.
# `Λ = [1, 1]` is a placeholder that no claim reads.
function claim_basis(alg, Φ, Ψ = nothing)
    ReducedBasis(alg, NamedTuple(), testparamspace(), Q[1, 1], Φ, Ψ)
end

# `AᵀJ₃A == J₂`: the `6 × 4` matrix `A` is symplectic.
is_symplectic(A) = transpose(A) * J₃ * A == J₂

# Cotangent lifts: `Φ` with orthonormal columns, `ΦᵀΦ = I` (`lift_orthonormal`), and `Φ` without
# them, `ΦᵀΦ ≠ I` (`lift_general`).
const lift_orthonormal = claim_basis(CotangentLiftSVD(), [a₁ a₂])
const lift_general = claim_basis(CotangentLiftEVD(), Q[1 1; 0 1; 0 0])

# Complex-SVD bases `[Φ -Ψ; Ψ Φ]`, against the conditions `ΦᵀΦ + ΨᵀΨ = I` and `ΦᵀΨ = ΨᵀΦ`:
# `svd_conditions` meets both, `svd_asymmetric` breaks only the second, `svd_unnormalised` only
# the first. The columns of `svd_conditions` are `(c_j + i s_j) a_j` with `(c₁, s₁) = (3/5, 4/5)`
# and `(c₂, s₂) = (5/13, 12/13)`, so that `Ψ ≠ 0` and `ΦᵀΨ` is diagonal.
const svd_conditions = claim_basis(
    ComplexSVD(), [3 // 5 * a₁ 5 // 13 * a₂], [4 // 5 * a₁ 12 // 13 * a₂])
const svd_asymmetric = claim_basis(ComplexSVD(), Q[3//5 0; 0 0; 0 0], Q[0 1; 4//5 0; 0 0])
const svd_unnormalised = claim_basis(
    ComplexSVD(), 2 .* [3 // 5 * a₁ 5 // 13 * a₂], [4 // 5 * a₁ 12 // 13 * a₂])

@testset "claim:sae:cotangent-lift-symplectic" begin
    # `ΦᵀΦ = I` makes `diag(Φ, Φ)` symplectic.
    @test is_symplectic(Matrix(lift_orthonormal))
    # Without the hypothesis the claim fails.
    @test !is_symplectic(Matrix(lift_general))
end

@testset "claim:sae:cotangent-lift-left-inverse" begin
    # `ΦᵀΦ = I` makes the symplectic inverse `A⁺` that `project` applies a left inverse of `A`.
    @test project(lift_orthonormal, Matrix(lift_orthonormal)) == I₄
    # Without the hypothesis the claim fails.
    @test project(lift_general, Matrix(lift_general)) != I₄
end

@testset "claim:sae:cotangent-lift-inverse-poisson" begin
    # `ΦᵀΦ = I` makes `A⁺` Poisson: `A⁺J₃A⁺ᵀ = J₂`.
    P = project(lift_orthonormal, I₆)
    @test P * J₃ * transpose(P) == J₂
    # Without the hypothesis the claim fails.
    Pg = project(lift_general, I₆)
    @test Pg * J₃ * transpose(Pg) != J₂
end

@testset "claim:sae:cotangent-lift-inverse-transpose" begin
    # The symplectic inverse `J₂ᵀAᵀJ₃` of `A = diag(Φ, Φ)` is `Aᵀ`, and `project` applies it.
    # The claim has no hypothesis, so no case fails: `lift_general`, whose `Φ` has no orthonormal
    # columns, is a second case where it holds.
    for b in (lift_orthonormal, lift_general)
        A = Matrix(b)
        P = project(b, I₆)
        @test P == transpose(A)
        @test P == transpose(J₂) * transpose(A) * J₃
    end
end

@testset "claim:vlasov:symplectic-left-inverse" begin
    # A symplectic `A` has `A⁺A = I`: the cotangent lift with `ΦᵀΦ = I` and the complex SVD that
    # meets both conditions.
    for b in (lift_orthonormal, svd_conditions)
        @test project(b, Matrix(b)) == I₄
    end
    # A basis that is not symplectic has `A⁺A ≠ I`.
    for b in (lift_general, svd_asymmetric, svd_unnormalised)
        @test project(b, Matrix(b)) != I₄
    end
end

@testset "claim:vlasov:cotangent-lift-symplectic" begin
    # `ΦᵀΦ = I` makes the cotangent-lift matrix `[Φ 0; 0 Φ]` symplectic.
    @test is_symplectic(Matrix(lift_orthonormal))
    # Without the hypothesis the claim fails.
    @test !is_symplectic(Matrix(lift_general))
end

@testset "claim:vlasov:complex-svd-symplectic" begin
    # `ΦᵀΦ + ΨᵀΨ = I` and `ΦᵀΨ = ΨᵀΦ` make `[Φ -Ψ; Ψ Φ]` symplectic.
    @test is_symplectic(Matrix(svd_conditions))
    # Each condition fails alone, and the claim fails with it.
    @test !is_symplectic(Matrix(svd_asymmetric))
    @test !is_symplectic(Matrix(svd_unnormalised))
end
