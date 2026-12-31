# sheaf-laplacian

Version: **0.1.0** (`Cargo.toml`). Edition 2021. License: MIT.

A Rust library for a cellular sheaf on a graph: stalks, directed restriction maps, the coboundary matrix `δ`, the product `L = δᵀδ`, a second block-assembled matrix called the connection Laplacian, Euler diffusion, and a three-vector split returned by `hodge_decompose`.

The crate has no runtime dependencies. The only source file is `src/lib.rs`.

## What a sheaf is in this crate

A `Sheaf` stores:

- `stalk_dims[v]`: dimension of the stalk at node `v`
- directed edges, each with one restriction matrix `F_e`

`add_edge(source, target, restriction)` requires `restriction.rows == stalk_dims[target]` and `restriction.cols == stalk_dims[source]`, so `F_e` maps the source stalk into the target stalk. `add_identity_edge` requires equal stalk dimensions and stores the identity.

A 0-cochain is a concatenation of stalk vectors. Its length is `total_c0_dim() = Σ_v dim F(v)`. The 1-cochain length is `total_c1_dim() = Σ_e dim F(target(e))`.

When every stalk is 1-dimensional and every restriction is `[1]`, `δᵀδ` matches the ordinary combinatorial graph Laplacian of the stored directed edges.

## Coboundary and Laplacian

`Sheaf::coboundary` builds `δ` as a dense matrix of shape `(total_c1_dim, total_c0_dim)`. For each stored edge `e = (s → t)` it writes:

- `-F_e` in the source block
- the identity in the target block

So the edge block of `δs` is `s_t - F_e(s_s)`. The crate stores one map per directed edge. It does not store a reverse map `F_{t→s}`.

`Sheaf::sheaf_laplacian` returns `δᵀδ`. The source comment labels this `L₁`. Later comments in the same file also say `L₁`. The matrix acts on 0-cochains.

`Sheaf::connection_laplacian` builds a second dense matrix by adding, for each stored edge, the blocks `FᵀF` on the source, `I` on the target, `-Fᵀ` and `-F` on the off-diagonal blocks. The source comment says this is for identity sheaves on undirected graphs. The implementation does not divide by degree, so this matrix is not a normalized Laplacian. The only test of this method checks symmetry on a 3-cycle of identity edges.

## Hodge split

The public function is `hodge_decompose(sheaf, signal)`. There is no `hedge_decompose`.

```rust
pub struct HodgeDecomposition {
    pub harmonic: Vec<f64>,
    pub exact: Vec<f64>,
    pub coexact: Vec<f64>,
}
```

There are no fields named `dirichlet_energy` or `harmonic_dim`, and there is no `harmonic_dimension` function. Dirichlet energy is `SignalProcessing::dirichlet_energy`.

What `hodge_decompose` actually does:

1. Start `harmonic` as a copy of `signal`.
2. Run at most 100 steps of `harmonic -= 0.1 * (L harmonic)`, stopping early if `||L harmonic||₂ < 1e-10`.
3. Set `exact = L * signal`.
4. Set `coexact = signal - harmonic - exact`.

Reconstruction `harmonic + exact + coexact = signal` holds because `coexact` is defined as the remainder. The three vectors are not computed as an orthogonal Hodge projector:

- `harmonic` is a fixed-step descent toward the kernel of `L`, not a certified projection onto `ker(L)`.
- `exact` is `L x`, which lies in `im(L) = im(δᵀ)` only after that identification, and it is not the orthogonal projection of `x` onto `im(δᵀ)`.
- `coexact` is whatever remains on the 0-cochain. The struct comment says coexact lies in `im(δ)`, but `im(δ)` lives in C¹, not C⁰.

`hodge_decompose` does not check `signal.len() == total_c0_dim()`. A length mismatch panics in `matvec`.

The unit test named `test_hodge_decomposition_orthogonality` checks reconstruction within `0.5` on the length-3 signal `[1, 2, 0]` over a triangle identity sheaf. It does not check orthogonality, membership in `ker(L)`, or membership in `im(δᵀ)`.

## Diffusion and consensus

`SignalProcessing::diffuse(signal, dt, steps)` applies `steps` Euler updates `x := x - dt * L x`. It does not choose `dt` from the spectrum of `L`.

`SignalProcessing::consensus(signal, tolerance, max_steps)` uses the same Euler step with a fixed `dt = 0.01`. It stops when the Euclidean change is below `tolerance` or when `max_steps` is reached. It returns the last iterate. It does not compute a matrix exponential and does not project onto `ker(L)`.

`SignalProcessing::dirichlet_energy(signal)` returns `xᵀ L x`.

On a triangle identity sheaf, one test checks that 10 diffusion steps with `dt = 0.1` reduce Dirichlet energy for `[1, 2, 3]`. Another test checks that consensus on `[1, 5, 9]` ends with each coordinate within `0.1` of the mean of the returned vector.

## Matrix type

`Matrix` is a dense row-major `f64` matrix with public `rows`, `cols`, and `data`.

Implemented methods: `zeros`, `identity`, `get`, `set`, `transpose`, `matmul`, `matvec`, `sub`, `frobenius_norm`, `trace`, `is_symmetric`. `Display` prints each entry as `{:8.4}`.

`get` and `set` do not bounds-check. `matmul` asserts `self.cols == other.rows`. `matvec` asserts `self.cols == v.len()`. `sub` does not check matching shapes before indexing.

## Architecture

```
sheaf-laplacian
│
├── Matrix
│   ├── zeros, identity
│   ├── get, set, transpose, matmul, matvec, sub
│   ├── frobenius_norm, trace, is_symmetric
│   └── Display
│
├── Sheaf / SheafEdge
│   ├── new(stalk_dims)
│   ├── add_edge, add_identity_edge
│   ├── total_c0_dim, total_c1_dim
│   ├── coboundary          δ
│   ├── sheaf_laplacian     δᵀδ
│   └── connection_laplacian  unnormalized block assembly
│
├── hodge_decompose / HodgeDecomposition
│   ├── harmonic   gradient descent on L
│   ├── exact      set to Lx
│   └── coexact    remainder
│
└── SignalProcessing
    ├── diffuse
    ├── consensus
    └── dirichlet_energy
```

## Quick start

Stalk dimensions `[2, 3, 2]` give a 0-cochain of length 7. The Hodge result has only `harmonic`, `exact`, and `coexact`.

```rust
use sheaf_laplacian::{
    Matrix, Sheaf,
    hodge_decompose,
    SignalProcessing,
};

let mut sheaf = Sheaf::new(vec![2, 3, 2]);

// source ℝ² → target ℝ³
let mut r01 = Matrix::zeros(3, 2);
r01.set(0, 0, 1.0); r01.set(1, 1, 1.0); r01.set(2, 0, 0.5);
sheaf.add_edge(0, 1, r01);

// source ℝ³ → target ℝ²
let mut r12 = Matrix::zeros(2, 3);
r12.set(0, 0, 1.0); r12.set(1, 1, 1.0);
sheaf.add_edge(1, 2, r12);

let l = sheaf.sheaf_laplacian();
println!("Sheaf Laplacian: {}×{}", l.rows, l.cols);

let signal = vec![1.0, 0.5, 0.0, 1.0, 0.3, 0.8, 0.2];
let decomp = hodge_decompose(&sheaf, &signal);
println!("harmonic: {:?}", decomp.harmonic);
println!("exact: {:?}", decomp.exact);
println!("coexact: {:?}", decomp.coexact);

let sp = SignalProcessing::new(&sheaf);
println!("Dirichlet energy: {:.4}", sp.dirichlet_energy(&signal));

let diffused = sp.diffuse(&signal, 0.1, 50);
println!("After 50 diffusion steps: {:?}", diffused);

let consensus = sp.consensus(&signal, 0.001, 1000);
println!("Consensus state: {:?}", consensus);
```

## API

### Matrix

| Method | Returns | Description |
|---|---|---|
| `zeros(rows, cols)` | `Matrix` | Zero matrix |
| `identity(n)` | `Matrix` | Identity |
| `get(i, j)` | `f64` | Unchecked read |
| `set(i, j, v)` | `()` | Unchecked write |
| `transpose()` | `Matrix` | Transpose |
| `matmul(&other)` | `Matrix` | Product; panics on shape mismatch |
| `matvec(&v)` | `Vec<f64>` | Matrix-vector product; panics on length mismatch |
| `sub(&other)` | `Matrix` | Entrywise difference; no shape check |
| `frobenius_norm()` | `f64` | Frobenius norm |
| `trace()` | `f64` | Sum of diagonal entries |
| `is_symmetric(tol)` | `bool` | Square and `|a_ij - a_ji| ≤ tol` |

### Sheaf

| Method | Returns | Description |
|---|---|---|
| `new(stalk_dims)` | `Self` | Empty edge list |
| `add_edge(src, tgt, restriction)` | `()` | Directed edge; panics if `F` is not `dim(tgt) × dim(src)` |
| `add_identity_edge(src, tgt)` | `()` | Identity restriction; panics if stalk dimensions differ |
| `total_c0_dim()` | `usize` | Sum of stalk dimensions |
| `total_c1_dim()` | `usize` | Sum of target stalk dimensions over edges |
| `coboundary()` | `Matrix` | `δ` with `-F` on the source and `I` on the target |
| `sheaf_laplacian()` | `Matrix` | `δᵀδ` |
| `connection_laplacian()` | `Matrix` | Unnormalized block assembly described above |

### Hodge

| Item | Returns | Description |
|---|---|---|
| `hodge_decompose(&sheaf, signal)` | `HodgeDecomposition` | Descent harmonic, `exact = Lx`, remainder coexact |
| `.harmonic` | `Vec<f64>` | Vector after at most 100 descent steps |
| `.exact` | `Vec<f64>` | `L * signal` |
| `.coexact` | `Vec<f64>` | `signal - harmonic - exact` |

### SignalProcessing

| Method | Returns | Description |
|---|---|---|
| `new(&sheaf)` | `Self` | Borrow the sheaf |
| `diffuse(signal, dt, steps)` | `Vec<f64>` | Euler steps of `x -= dt L x` |
| `consensus(signal, tol, max_steps)` | `Vec<f64>` | Euler steps with `dt = 0.01` until change `< tol` or step cap |
| `dirichlet_energy(signal)` | `f64` | `xᵀ L x` |

## Notes on the usual mathematical statements

These statements describe the operators a sheaf Laplacian is meant to represent. They are not extra algorithms in this crate.

- For the matrix `L = δᵀδ` built here, `xᵀ L x = ||δx||²` when the products are formed exactly.
- `ker(L) = ker(δ)` for that same matrix.
- A global section in the two-map undirected convention satisfies `F_{v→w}(s_v) = F_{w→v}(s_w)`. This crate stores one directed map per edge, so the implemented coboundary uses `s_t = F_e(s_s)` as the matching condition.
- Orthogonal Hodge splitting of a 0-cochain is `ker(L) ⊕ im(δᵀ)`. The function `hodge_decompose` does not compute that projector.
- Continuous diffusion is `ds/dt = -L s`. The crate implements Euler steps, not `e^{-tL}`.

The triangle identity-sheaf tests check: `L` is symmetric within `1e-10`; `||L 1||₂² < 1e-10` for the constant signal; `trace(L) = 6`. The positive-semidefinite test uses `||Lx||²` on that one constant signal. It does not sample `xᵀ L x` on a general vector. Nonnegativity of Dirichlet energy is tested on one length-3 signal.

## Limits

- `hodge_decompose` is approximate descent plus `exact = Lx`. Do not treat the three outputs as an orthogonal Hodge decomposition.
- `connection_laplacian` is not a degree-normalized Laplacian.
- Restriction maps are one-way. Reverse edges must be added separately if both directions are required.
- `add_edge` indexes `stalk_dims[source]` and `stalk_dims[target]` with no node-index check.
- Diffusion and consensus can diverge if `dt` is large relative to the spectrum of `L`. Consensus ignores the caller’s `dt` and always uses `0.01`.
- `hodge_decompose`, `diffuse`, `consensus`, and `dirichlet_energy` do not validate signal length.

## Installation

This crate is not published on crates.io. Install it from the repository:

```toml
[dependencies]
sheaf-laplacian = { git = "https://github.com/SuperInstance/sheaf-laplacian" }
```

`Cargo.toml` lists an empty `[dependencies]` table.

## Tests

`src/lib.rs` contains **15** `#[test]` functions, **15 of 15** in that one file. There is no `tests/` directory.

| Test | What it asserts |
|---|---|
| `test_matrix_identity` | Diagonal 1, one off-diagonal 0 |
| `test_matrix_transpose` | Shape 3×2 and two entries |
| `test_matrix_multiply` | One product entry |
| `test_matrix_symmetry` | Symmetric, then not after one edit |
| `test_sheaf_creation` | 3 stalks, 3 edges, C⁰ dim 3, C¹ dim 3 |
| `test_coboundary_dimensions` | `δ` is 3×3 |
| `test_sheaf_laplacian_is_symmetric` | Symmetric within `1e-10` |
| `test_sheaf_laplacian_positive_semidefinite` | Constant signal: `Σ (Lx)_i² < 1e-10` |
| `test_sheaf_laplacian_trace` | Trace 6 |
| `test_connection_laplacian_symmetric` | Symmetric within `1e-10` |
| `test_diffusion_reduces_energy` | Energy after 10 steps `<` initial energy |
| `test_consensus_converges` | Each value within `0.1` of the returned mean |
| `test_dirichlet_energy_nonnegative` | Energy `≥ -1e-10` on one signal |
| `test_higher_dim_stalks` | Two 2-d stalks, two identity edges: `L` is 4×4 and symmetric |
| `test_hodge_decomposition_orthogonality` | Reconstruction within `0.5`; no orthogonality check |

## Related crates

- **[tropical-graph](https://github.com/SuperInstance/tropical-graph)** — max-plus algebra on graphs
- **[graph-homology](https://github.com/SuperInstance/graph-homology)** — clique complexes and Betti numbers
- **[cohomology-ring](https://github.com/SuperInstance/cohomology-ring)** — cup products and cohomology operations
- **[persistent-agent](https://github.com/SuperInstance/persistent-agent)** — topological fingerprints for agents
- **[categorical-coordination](https://github.com/SuperInstance/categorical-coordination)** — category theory for coordination

## Proving ground

Measured on the ProArt proving ground, 2026-12-29:

- cargo test on ProArt (CARGO_BUILD_JOBS=2): 15 passed, 0 failed.
- cargo clippy --all-targets: rc=0, 2 warning lines.
- no example/bench in repo; test counts above are the measured record.

Re-run on 2026-12-30 while reviewing this README: cargo test gave 15 passed, 0 failed, and 0 doc-tests; cargo clippy --all-targets gave rc=0 with 2 warning lines. Same numbers. The identity-sheaf Laplacian on a 3-cycle was also recomputed directly: `L = [[2,-1,-1],[-1,2,-1],[-1,-1,2]]`, trace 6, matching the ordinary graph Laplacian of that cycle.

## License

MIT, matching `Cargo.toml`.
