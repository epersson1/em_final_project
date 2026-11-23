# em_final_project

Final Project for our Electromagnetism Numerics Class

## How To Run

Packages must be installed! To run any single file, e.g. `test.jl`, use

```
julia --project=. test.jl
```

It's probably best to start with `demo.jl`, which reproduces the same output as Annie's original `Naive_solver.jl` (saved in `annies_output.txt`). Then, `make_plots.jl` reproduces all the plots.

## Description of files

- `Quadrature_rules.jl`: Define the ocean surface curve, physical functions, quadrature solvers.
- `Naive_solver.jl`: A simple boundary integral equation solver.
- `test.jl`: correctness tests, ported over from `Naive_solver.jl`
- `make_plots.jl`: debugging plots

## TODO

1. Ellen: implement generic $\Gamma_0$ shape
2.

meow meow meow
