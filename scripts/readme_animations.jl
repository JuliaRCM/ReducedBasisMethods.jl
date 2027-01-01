#!/usr/bin/env julia
# Generate dark- and light-mode README animations for ReducedBasisMethods.jl:
# symplectic CotangentLiftSVD versus non-symplectic PODSVD on a 1D nonlinear
# Hamiltonian wave equation integrated with ImplicitMidpoint.
#
# Usage:
#   julia --project=scripts scripts/readme_animations.jl --results-dir results
#   julia --project=scripts scripts/readme_animations.jl --results-dir results --keyframes-only

using CairoMakie
using GeometricIntegrators
using ReducedBasisMethods
using ReducedComplexityModeling: Parameter, ParameterSpace, project

const IMG2WEBP = something(Sys.which("img2webp"), "/opt/homebrew/bin/img2webp")

function require_img2webp(img2webp::AbstractString = IMG2WEBP)
    isfile(img2webp) || error(
        "img2webp not found on PATH or at $(img2webp); install webp or pass --keyframes-only"
    )
    return img2webp
end

struct ThemeSpec
    name::String
    bg::String
    panel::String
    border::String
    grid::String
    text::String
    subtext::String
    geo::String
    std::String
    fom::String
end

const DARK_THEME = ThemeSpec(
    "dark",
    "#0D1117",
    "#131922",
    "#2A3546",
    "#1E293B",
    "#E6EDF3",
    "#94A2B6",
    "#38BDF8",
    "#FB923C",
    "#E6EDF3"
)

const LIGHT_THEME = ThemeSpec(
    "light",
    "#FFFFFF",
    "#F8FAFC",
    "#D8E0E9",
    "#E5EBF2",
    "#0F172A",
    "#54647B",
    "#0284C7",
    "#EA580C",
    "#334155"
)

function parse_args(args)
    results_dir = nothing
    keyframes_only = false
    i = 1
    while i <= length(args)
        if args[i] == "--results-dir" && i < length(args)
            results_dir = String(args[i + 1])
            i += 2
        elseif startswith(args[i], "--results-dir=")
            results_dir = String(split(args[i], "="; limit = 2)[2])
            i += 1
        elseif args[i] == "--keyframes-only"
            keyframes_only = true
            i += 1
        else
            error("Unknown argument: $(args[i])")
        end
    end
    (results_dir === nothing || isempty(results_dir)) &&
        error("Pass --results-dir <dir> to specify the output directory.")
    return (; results_dir, keyframes_only)
end

function style_axis!(ax, th::ThemeSpec)
    ax.backgroundcolor = th.panel
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xgridwidth = 0.8
    ax.ygridwidth = 0.8
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.topspinevisible = true
    ax.rightspinevisible = true
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xlabelcolor = th.text
    ax.ylabelcolor = th.text
    ax.titlecolor = th.text
    ax.titlesize = 13.5
    ax.xlabelsize = 12
    ax.ylabelsize = 12
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    return ax
end

function build_header!(
        fig, th::ThemeSpec, title_str, subtitle_str, leg_entries, labels, counter_obs)
    header = fig[1, 1:2] = GridLayout()

    left = header[1, 1] = GridLayout()
    Label(
        left[1, 1], title_str;
        color = th.text, fontsize = 18.5, font = :bold, halign = :left, tellwidth = false
    )
    Label(
        left[2, 1], subtitle_str;
        color = th.subtext, fontsize = 11.5, halign = :left, tellwidth = false
    )
    rowgap!(left, 2)

    right = header[1, 2] = GridLayout()
    Legend(
        right[1, 1], leg_entries, labels;
        orientation = :horizontal, framevisible = false,
        labelcolor = th.text, labelsize = 11.5,
        patchsize = (20, 10), colgap = 12, halign = :right, tellwidth = false
    )
    Label(
        right[2, 1], counter_obs;
        color = th.subtext, fontsize = 11.5, halign = :right, tellwidth = false
    )
    rowgap!(right, 2)
    colsize!(header, 1, Relative(0.56))
    colsize!(header, 2, Relative(0.44))
    return header
end

function encode_webp(frames::Vector{String}, outpath::String, fps::Int)
    ms = round(Int, 1000 / fps)
    cmd_args = String["-loop", "0"]
    for (idx, f) in enumerate(frames)
        d = idx == length(frames) ? 1100 : ms
        push!(cmd_args, "-d", string(d), "-mixed", "-q", "82", "-m", "4", f)
    end
    push!(cmd_args, "-o", outpath)
    run(`$IMG2WEBP $cmd_args`)
    return outpath
end

# 1D periodic nonlinear Klein-Gordon / phi^4 wave equation:
#   H(q, p) = h * sum_i [ 0.5 p_i^2 + 0.5 c^2 ((q_{i+1}-q_i)/h)^2 + 0.5 m^2 q_i^2 + 0.25 β q_i^4 ]
function wave_hamiltonian(x, params)
    N = length(x) ÷ 2
    q = @view x[1:N]
    p = @view x[(N + 1):2N]
    h = params.h
    c2 = params.c^2
    m2 = params.m^2
    β = params.β
    E = zero(eltype(x))
    @inbounds for i in 1:N
        ip = i == N ? 1 : i + 1
        dq = (q[ip] - q[i]) / h
        E += 0.5 * p[i]^2 + 0.5 * c2 * dq^2 + 0.5 * m2 * q[i]^2 + 0.25 * β * q[i]^4
    end
    return h * E
end

function wave_fom_rhs!(dx, t, x, params)
    N = length(x) ÷ 2
    q = @view x[1:N]
    p = @view x[(N + 1):2N]
    inv_h2 = params.c^2 / params.h^2
    m2 = params.m^2
    β = params.β
    @inbounds for i in 1:N
        im = i == 1 ? N : i - 1
        ip = i == N ? 1 : i + 1
        dx[i] = p[i]
        dx[N + i] = inv_h2 * (q[ip] - 2 * q[i] + q[im]) - m2 * q[i] - β * q[i]^3
    end
    return dx
end

# Scaled gradient so ż = J ∇H_scaled matches the FOM equations directly
function wave_grad_scaled!(g, t, x, params)
    N = length(x) ÷ 2
    q = @view x[1:N]
    p = @view x[(N + 1):2N]
    inv_h2 = params.c^2 / params.h^2
    m2 = params.m^2
    β = params.β
    @inbounds for i in 1:N
        im = i == 1 ? N : i - 1
        ip = i == N ? 1 : i + 1
        g[i] = -inv_h2 * (q[ip] - 2 * q[i] + q[im]) + m2 * q[i] + β * q[i]^3
    end
    @inbounds for i in 1:N
        g[N + i] = p[i]
    end
    return g
end

function compute_wave_rom()
    N = 64
    L = 1.0
    h = L / N
    xs = collect(range(0.0, L - h; length = N))
    params = (h = h, c = 0.25, m = 0.6, β = 4.0)

    # Smooth localized pulse splitting into left/right nonlinear waves
    q₀ = [1.1 * exp(-((x - 0.5) / 0.11)^2) for x in xs]
    p₀ = [-0.45 * sin(2π * x) * exp(-((x - 0.5) / 0.16)^2) for x in xs]
    x₀ = vcat(q₀, p₀)

    Δt = 0.02
    T_train = 6.0
    T_end = 16.0

    # Full-order reference simulation
    fom_prob = ODEProblem(wave_fom_rhs!, (0.0, T_end), Δt, x₀; parameters = params)
    sol_fom = integrate(fom_prob, ImplicitMidpoint())

    ts = collect(sol_fom.t)
    t_idxs = collect(eachindex(sol_fom.t))
    n_steps = length(ts)
    n_train = findlast(t -> t <= T_train + 1e-9, ts)

    # Snapshot matrix S = [Q; P] from training window [0, T_train]
    S = zeros(2N, n_train)
    for j in 1:n_train
        S[:, j] .= sol_fom.q[t_idxs[j]]
    end

    # Symplectic CotangentLiftSVD (k = 6 -> 2k = 12) vs standard PODSVD (12 modes)
    k_symp = 6
    k_pod = 2 * k_symp
    pspace = ParameterSpace(Parameter(:c, params.c, params.c, 1))
    b_symp = ReducedBasis(CotangentLiftSVD(), S, NamedTuple(), pspace; k = k_symp)
    b_pod = ReducedBasis(PODSVD(), S, NamedTuple(), pspace; k = k_pod)

    # Integrate both reduced models over [0, T_end] with ImplicitMidpoint
    z0_symp = project(b_symp, x₀)
    prob_symp = reduced_ode(
        b_symp, wave_grad_scaled!, (0.0, T_end), Δt, z0_symp; parameters = params)
    sol_symp = integrate(prob_symp, ImplicitMidpoint())

    z0_pod = project(b_pod, x₀)
    prob_pod = reduced_ode(
        b_pod, wave_grad_scaled!, (0.0, T_end), Δt, z0_pod; parameters = params)
    sol_pod = integrate(prob_pod, ImplicitMidpoint())

    H0_symp = wave_hamiltonian(ReducedBasisMethods.lift(b_symp, z0_symp), params)
    H0_pod = wave_hamiltonian(ReducedBasisMethods.lift(b_pod, z0_pod), params)
    q_fom = Vector{Vector{Float64}}(undef, n_steps)
    q_symp = Vector{Vector{Float64}}(undef, n_steps)
    q_pod = Vector{Vector{Float64}}(undef, n_steps)
    err_symp = Vector{Float64}(undef, n_steps)
    err_pod = Vector{Float64}(undef, n_steps)

    for (j, tidx) in enumerate(t_idxs)
        xf = collect(sol_fom.q[tidx])
        xs_lifted = ReducedBasisMethods.lift(b_symp, collect(sol_symp.q[tidx]))
        xp_lifted = ReducedBasisMethods.lift(b_pod, collect(sol_pod.q[tidx]))
        q_fom[j] = xf[1:N]
        q_symp[j] = xs_lifted[1:N]
        q_pod[j] = xp_lifted[1:N]
        err_symp[j] = max(abs(wave_hamiltonian(xs_lifted, params) - H0_symp) / abs(H0_symp), 1e-16)
        err_pod[j] = max(abs(wave_hamiltonian(xp_lifted, params) - H0_pod) / abs(H0_pod), 1e-16)
    end

    return (;
        xs, ts, T_train, T_end, N, k_symp, k_pod,
        q_fom, q_symp, q_pod, err_symp, err_pod,
        Λ_symp = b_symp.Λ, Λ_pod = b_pod.Λ
    )
end

function render_wave_rom(data, th::ThemeSpec, outdir::String; keyframes_only::Bool)
    keyframes_only || require_img2webp()
    n_total = length(data.ts)
    frame_indices = unique(round.(Int, range(1, n_total; length = 180)))
    n_frames = length(frame_indices)

    k_obs = Observable(1)
    counter_obs = @lift begin
        tval = data.ts[frame_indices[$k_obs]]
        phase = tval <= data.T_train ? "training window" : "extrapolation"
        "t = $(round(tval; digits = 1)) / $(Int(data.T_end))  •  $(phase)"
    end

    fig = Figure(size = (960, 490), backgroundcolor = th.bg, figure_padding = (
        18, 22, 16, 16))
    leg_entries = [
        [LineElement(color = (th.fom, 0.7), linewidth = 2.0, linestyle = :dash)],
        [LineElement(color = th.geo, linewidth = 3.0)],
        [LineElement(color = th.std, linewidth = 2.6)]
    ]
    build_header!(
        fig, th,
        "Symplectic vs. POD Model Order Reduction",
        "Nonlinear Klein–Gordon wave (2N = $(2 * data.N) → 2k = $(data.k_pod)) • ImplicitMidpoint",
        leg_entries,
        ["Full model", "CotangentLiftSVD", "PODSVD"],
        counter_obs
    )

    body = fig[2, 1:2] = GridLayout()
    colgap!(body, 22)
    rowgap!(fig.layout, 10)

    # Left panel: Animated wave profile q(x, t)
    ax_wave = Axis(
        body[1, 1];
        title = "Wave Profile  q(x, t)",
        xlabel = "Spatial coordinate x",
        ylabel = "Field amplitude q(x, t)"
    )
    style_axis!(ax_wave, th)
    xlims!(ax_wave, 0.0, 1.0)
    ylims!(ax_wave, -1.25, 1.35)

    # Periodic closure for crisp visual loop
    x_plot = vcat(data.xs, [1.0])
    close_periodic(v) = vcat(v, [v[1]])

    lines!(
        ax_wave, x_plot, @lift(close_periodic(data.q_pod[frame_indices[$k_obs]]));
        color = th.std, linewidth = 2.3
    )
    lines!(
        ax_wave, x_plot, @lift(close_periodic(data.q_symp[frame_indices[$k_obs]]));
        color = th.geo, linewidth = 2.8
    )
    lines!(
        ax_wave, x_plot, @lift(close_periodic(data.q_fom[frame_indices[$k_obs]]));
        color = (th.fom, 0.78), linewidth = 1.8, linestyle = :dash
    )

    # Right column: Energy error (top) + Snapshot spectrum (bottom)
    right_col = body[1, 2] = GridLayout()
    rowgap!(right_col, 16)

    ax_err = Axis(
        right_col[1, 1];
        title = "Reduced Energy Drift  |H̃(z(t)) − H̃(z₀)| / |H̃(z₀)|",
        xlabel = "Time t",
        ylabel = "|ΔH̃| / |H̃₀|",
        yscale = log10
    )
    style_axis!(ax_err, th)
    xlims!(ax_err, 0.0, data.T_end)
    emax = max(maximum(data.err_pod), maximum(data.err_symp), 1e-1)
    emin = min(minimum(data.err_symp[2:end]), 1e-6)
    ylims!(ax_err, max(10.0^floor(log10(emin) - 0.3), 1e-8), 10.0^ceil(log10(emax) + 0.4))

    vlines!(ax_err, [data.T_train]; color = (th.subtext, 0.45),
        linestyle = :dash, linewidth = 1.2)
    text!(
        ax_err, data.T_train + 0.35, 10.0^ceil(log10(emax) + 0.15);
        text = "extrapolation →", color = th.subtext, fontsize = 10, align = (:left, :top)
    )

    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_pod[1:frame_indices[$k_obs]]);
        color = th.std, linewidth = 2.2
    )
    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_symp[1:frame_indices[$k_obs]]);
        color = th.geo, linewidth = 2.5
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_pod[frame_indices[$k_obs]]]);
        color = th.std, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_symp[frame_indices[$k_obs]]]);
        color = th.geo, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )

    ax_spec = Axis(
        right_col[2, 1];
        title = "Snapshot Energy Spectrum  Λᵢ / Λ₁",
        xlabel = "Mode index i",
        ylabel = "Λᵢ / Λ₁",
        yscale = log10
    )
    style_axis!(ax_spec, th)
    n_show = 24
    s_symp = max.(data.Λ_symp[1:min(n_show, length(data.Λ_symp))] ./ data.Λ_symp[1], 1e-16)
    s_pod = max.(data.Λ_pod[1:min(n_show, length(data.Λ_pod))] ./ data.Λ_pod[1], 1e-16)
    xlims!(ax_spec, 1, n_show)
    ylims!(ax_spec, 1e-10, 2.5)
    vlines!(
        ax_spec, [data.k_symp]; color = (th.geo, 0.5), linestyle = :dash, linewidth = 1.2)
    lines!(ax_spec, 1:length(s_pod), s_pod; color = (th.std, 0.85), linewidth = 1.8)
    scatter!(ax_spec, 1:length(s_pod), s_pod; color = th.std, markersize = 4.5)
    lines!(ax_spec, 1:length(s_symp), s_symp; color = th.geo, linewidth = 2.0)
    scatter!(ax_spec, 1:length(s_symp), s_symp; color = th.geo, markersize = 5.0)
    text!(
        ax_spec, data.k_symp + 0.5, 1e-9;
        text = "k = $(data.k_symp) (2k = $(data.k_pod))",
        color = th.geo, fontsize = 10, align = (:left, :bottom)
    )

    colsize!(body, 1, Relative(0.51))
    colsize!(body, 2, Relative(0.49))
    rowsize!(right_col, 1, Relative(0.60))
    rowsize!(right_col, 2, Relative(0.40))

    mkpath(outdir)
    if keyframes_only
        k_obs[] = n_frames
        out = joinpath(outdir, "symplectic_psd_$(th.name)_keyframe.png")
        save(out, fig; px_per_unit = 1.5)
        return out
    end

    out = joinpath(outdir, "symplectic_psd_$(th.name).webp")
    mktempdir() do frame_dir
        frame_paths = String[]
        for k in 1:n_frames
            k_obs[] = k
            fp = joinpath(frame_dir, "frame_$(lpad(k, 4, '0')).png")
            save(fp, fig; px_per_unit = 1.25)
            push!(frame_paths, fp)
        end
        encode_webp(frame_paths, out, 22)
    end
    return out
end

function main(args = ARGS)
    opts = parse_args(args)
    opts.keyframes_only || require_img2webp()
    data = compute_wave_rom()
    for th in (DARK_THEME, LIGHT_THEME)
        out = render_wave_rom(data, th, opts.results_dir; keyframes_only = opts.keyframes_only)
        println("Wrote ", out, " (", round(filesize(out) / 1024; digits = 1), " KiB)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
