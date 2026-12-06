# like make_plots but for ones that I added, not Annie
using Plots, Statistics

include("Naive_solver.jl")
include("random_surfaces.jl")

# determine if p is inside curve
function is_inside(p, curve)
    p_angle = atan(p[2], p[1])
    # point on curve with angle closest to p's
    nearest_idx = clamp(round(Int, p_angle / curve.dt) + 1, 1, curve.N)
    return norm(p) < norm(curve.Z[:, nearest_idx])
end

# draw just the boundary, normals, and optionally incoming wave
function draw_ocean!(p, curve; L=3, theta=nothing, n_normals=16)
    gamma_0 = curve.Z[:, 1:curve.N]
    gamma_0_prime = curve.Z[:, [curve.N:(2*curve.N - 2); 1]]

    # the ocean itself, flat + bump + flat
    plot!(p, gamma_0[1, :], gamma_0[2,:], color=:black, label="")
    plot!(p, gamma_0_prime[1, :], gamma_0_prime[2, :], linestyle=:dash, color=:black, label="")
    plot!(p, [-L, curve.Z[1, curve.N]], [0, 0], color=:black, label="")
    plot!(p, [curve.Z[1, 1], L],        [0, 0], color=:black, label="")

    # indices for n_normals along curve
    step = max(1, (curve.N - 1) ÷ n_normals)
    selected = 1:step:curve.N
    nx, ny = curve.nZ[1, selected], curve.nZ[2, selected]
    len = @. sqrt(nx^2 + ny^2)
    s = 0.4
    quiver!(p, gamma_0[1, selected], gamma_0[2, selected],
            quiver = (s .* nx ./ len, s .* ny ./ len), color=:black)

    if !isnothing(theta)
        d = [sin(theta); -cos(theta)]
        # stop before the wave patch
        a = maximum(norm.(eachcol(curve.Z))) + 0.2
        # start it L distance away
        b = a + L
        plot!(p, [-b*d[1], -a*d[1]], [-b*d[2], -a*d[2]]; arrow=true, color=:red, label="")
    end
    return p
end

# wrapper for draw_ocean!
function draw_ocean(curve; L=3, theta=nothing, n_normals=16)
    p = plot(aspect_ratio = :equal, xlabel="x", ylabel="z")
    draw_ocean!(p, curve; L=L, theta=theta, n_normals=n_normals)
end

# heatmap of the scattered field
function draw_field(curve, varphi, k, theta; L=3, H=3, n=100)
    u_inc = incident_field(k, theta)
    xs = -L:(1/n):L
    zs = 0:(2/n):H
    u_tot = zeros(ComplexF64, length(zs), length(xs))
    for (i, z) in enumerate(zs)
        for (j, x) in enumerate(xs)
            p = [x, z]
            result = is_inside(p, curve) ?
                         NaN :
                         u_recon_x(varphi, p, curve, k) + u_inc(p)
            u_tot[i,j] = result
        end
    end
    # take 99th percentile instead of max bc gets weird near boundary
    largest = quantile(filter(!isnan, abs.(real.(u_tot))), 0.99)
    p = heatmap(xs, zs, real.(u_tot), cmap=:balance, clims=(-largest, largest),
                aspect_ratio=:equal, xlabel="x", ylabel="z")
    draw_ocean!(p, curve; L=L, theta=theta)
    xlims!(p, -L, L)
    ylims!(p, 0, H)
    return p
end

function main(; N = 2^7, n = 50)
    plots_dir = joinpath(@__DIR__, "plots")
    mkpath(plots_dir)

    # Build different ocean shapes
    dt, t_grid, tau_grid = make_grid(N)
    wiggle = build_curve(r_wiggle.(t_grid))
    cases = [("semicircle", build_curve(ones(N)), 5, π/4),
             ("wiggle ε=0.3, m=2", wiggle, 5, π/4),
             ("wiggle ε=0.2, m=6", build_curve(r_wiggle.(t_grid; ε = 0.2, m = 6)), 5, π/4),
             ("wiggle ε=0.3, m=2", wiggle, 10, π/4)]

    # New! randomly generated ocean
    lr = sample_log_radius(σ = 0.5, l = 0.3, normalize = false, rng = Xoshiro(1))
    push!(cases, ("random σ=0.5 seed=1", build_curve(r_random(lr, t_grid)), 5, π/4))

    for (name, curve, k, theta) in cases
        M_mat  = kernel_matrix(curve, k)
        u_inc  = incident_field(k, theta)
        rhs    = -eval_on_curve(u_inc, curve)
        varphi = solve_ie(M_mat, curve.dt, rhs; verbose=false)

        label = "$name, k=$k"
        p = draw_field(curve, varphi, k, theta; n=n)
        title!(p, label)
        plot!(p, size=(900, 450))

        fname = replace(label, " " => "_", "," => "", "=" => "", "." => "p")
        savefig(p, joinpath(plots_dir, "ocean_$(fname).png"))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
