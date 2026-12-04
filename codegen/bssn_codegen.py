"""Generate the C++ BSSN kernels with SymPy (Section 6 of the explainer).

The generated functions work on ONE grid point and contain no MPI, no
OpenMP and no finite differences. The C++ side (src/bssn.cpp) computes the
derivatives with the stencils in src/fd.h and passes them in:

    u[v]            value of variable v
    d1[3*v + a]     d/dx^a of variable v                       (all 24 variables)
    d2[6*s + ab]    d^2/dx^a dx^b of the s-th variable in D2_VARS, ab in
                    order xx, xy, xz, yy, yz, zz
    adv[v]          beta^a d_a of variable v, with upwinded stencils

Conformal factor: chi = exp(-4 phi) = (det gamma)^(-1/3), so that the
black hole tiers (where phi goes to infinity) work without a rewrite.

Run:  python codegen/bssn_codegen.py      (writes src/physics/bssn/generated/bssn_kernels.h)
"""
import os
import time

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "physics", "bssn", "generated", "bssn_kernels.h")

# ---------------------------------------------------------------------------
# Variables, in storage order (24 per grid point).
SYM_PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
VARS = (["chi"]
        + [f"gt{a+1}{b+1}" for a, b in SYM_PAIRS]
        + ["trK"]
        + [f"At{a+1}{b+1}" for a, b in SYM_PAIRS]
        + ["Gt1", "Gt2", "Gt3", "alpha", "beta1", "beta2", "beta3", "B1", "B2", "B3"])
assert len(VARS) == 24
VI = {v: q for q, v in enumerate(VARS)}

# Variables whose second derivatives are needed.
D2_VARS = ["chi"] + [f"gt{a+1}{b+1}" for a, b in SYM_PAIRS] + ["alpha", "beta1", "beta2", "beta3"]
D2I = {v: s for s, v in enumerate(D2_VARS)}

PAIR = {}
for q, (a, b) in enumerate(SYM_PAIRS):
    PAIR[(a, b)] = q
    PAIR[(b, a)] = q

R = range(3)
third = sp.Rational(1, 3)

# Input symbols. Names are what the generated C++ uses for local constants.
u = {v: sp.Symbol(v, real=True) for v in VARS}
d1 = {(v, a): sp.Symbol(f"d_{v}_{a}", real=True) for v in VARS for a in R}
d2 = {(v, q): sp.Symbol(f"dd_{v}_{q}", real=True) for v in D2_VARS for q in range(6)}
adv = {v: sp.Symbol(f"adv_{v}", real=True) for v in VARS}

# Runtime gauge parameters.
p_harm, p_shift, p_shadv, p_eta = sp.symbols("P_harmonic P_shift P_shift_advect P_eta", real=True)


def sym3(prefix):
    return [[u[f"{prefix}{min(a,b)+1}{max(a,b)+1}"] for b in R] for a in R]


def D(v, a):
    return d1[(v, a)]


def DD(v, a, b):
    return d2[(v, PAIR[(a, b)])]


chi, trK, alpha = u["chi"], u["trK"], u["alpha"]
gt = sym3("gt")
At = sym3("At")
Gt = [u[f"Gt{i+1}"] for i in R]
beta = [u[f"beta{i+1}"] for i in R]
B = [u[f"B{i+1}"] for i in R]

gt_name = [[f"gt{min(a,b)+1}{max(a,b)+1}" for b in R] for a in R]
At_name = [[f"At{min(a,b)+1}{max(a,b)+1}" for b in R] for a in R]

# Derivatives as tensors. dgt[c][a][b] = d_c gt_ab, ddgt[c][d][a][b] = d_c d_d gt_ab
dgt = [[[D(gt_name[a][b], c) for b in R] for a in R] for c in R]
ddgt = [[[[DD(gt_name[a][b], c, d) for b in R] for a in R] for d in R] for c in R]
dAt = [[[D(At_name[a][b], c) for b in R] for a in R] for c in R]
dchi = [D("chi", a) for a in R]
ddchi = [[DD("chi", a, b) for b in R] for a in R]
dK = [D("trK", a) for a in R]
dalpha = [D("alpha", a) for a in R]
ddalpha = [[DD("alpha", a, b) for b in R] for a in R]
dbeta = [[D(f"beta{i+1}", a) for i in R] for a in R]               # dbeta[a][i] = d_a beta^i
ddbeta = [[[DD(f"beta{i+1}", a, b) for i in R] for b in R] for a in R]  # ddbeta[a][b][i]
dGt = [[D(f"Gt{i+1}", a) for i in R] for a in R]                     # dGt[a][i] = d_a Gt^i

# ---------------------------------------------------------------------------
# Intermediate quantities. Each becomes a named local in C++ (through
# "prelude" assignments), which keeps the expressions and CSE manageable.
prelude = []


def define(name, expr):
    s = sp.Symbol(name, real=True)
    prelude.append((s, expr))
    return s


# Inverse conformal metric (computed with the actual determinant).
gm = sp.Matrix(3, 3, lambda a, b: gt[a][b])
detg = define("detgt", gm.det())
adj = gm.adjugate()
gtu = [[None] * 3 for _ in R]
for a, b in SYM_PAIRS:
    gtu[a][b] = gtu[b][a] = define(f"gtu{a+1}{b+1}", adj[a, b] / detg)

# Christoffel symbols of the conformal metric.
# Gl[k][i][j] = Gamma~_{kij} = 1/2 (d_i gt_kj + d_j gt_ki - d_k gt_ij)
Gl = [[[None] * 3 for _ in R] for _ in R]
for k in R:
    for i, j in SYM_PAIRS:
        Gl[k][i][j] = Gl[k][j][i] = define(f"Gl{k+1}{i+1}{j+1}",
                                           sp.Rational(1, 2) * (dgt[i][k][j] + dgt[j][k][i] - dgt[k][i][j]))
Gu = [[[None] * 3 for _ in R] for _ in R]
for k in R:
    for i, j in SYM_PAIRS:
        Gu[k][i][j] = Gu[k][j][i] = define(f"Gu{k+1}{i+1}{j+1}", sum(gtu[k][l] * Gl[l][i][j] for l in R))
# Gamma~^k computed from the metric (the "d" in Gt_d).
Gtd = [define(f"Gtd{k+1}", sum(gtu[i][j] * Gu[k][i][j] for i in R for j in R)) for k in R]

# Raised and mixed A~.
Atu = [[None] * 3 for _ in R]
for i, j in SYM_PAIRS:
    Atu[i][j] = Atu[j][i] = define(f"Atu{i+1}{j+1}",
                                   sum(gtu[i][k] * gtu[j][l] * At[k][l] for k in R for l in R))
Atm = [[define(f"Atm{k+1}{j+1}", sum(gtu[k][l] * At[l][j] for l in R)) for j in R] for k in R]  # A~^k_j
AtAt = define("AtAt", sum(At[i][j] * Atu[i][j] for i in R for j in R))

# Ricci tensor: R_ij = R~_ij + R^chi_ij
Rt = [[None] * 3 for _ in R]
for i, j in SYM_PAIRS:
    e = -sp.Rational(1, 2) * sum(gtu[l][m] * ddgt[l][m][i][j] for l in R for m in R)
    e += sp.Rational(1, 2) * sum(gt[k][i] * dGt[j][k] + gt[k][j] * dGt[i][k] for k in R)
    e += sum(Gtd[k] * sp.Rational(1, 2) * (Gl[i][j][k] + Gl[j][i][k]) for k in R)
    e += sum(gtu[l][m] * (Gu[k][l][i] * Gl[j][k][m] + Gu[k][l][j] * Gl[i][k][m] + Gu[k][i][m] * Gl[k][l][j])
             for l in R for m in R for k in R)
    Rt[i][j] = Rt[j][i] = define(f"Rt{i+1}{j+1}", e)

DDchi = [[None] * 3 for _ in R]  # conformal covariant second derivative of chi
for i, j in SYM_PAIRS:
    DDchi[i][j] = DDchi[j][i] = define(f"DDchi{i+1}{j+1}", ddchi[i][j] - sum(Gu[k][i][j] * dchi[k] for k in R))
lapchi = define("lapchi", sum(gtu[l][m] * DDchi[l][m] for l in R for m in R))
dchi2 = define("dchi2", sum(gtu[l][m] * dchi[l] * dchi[m] for l in R for m in R))
Rij = [[None] * 3 for _ in R]
for i, j in SYM_PAIRS:
    Rchi = (DDchi[i][j] / (2 * chi) + gt[i][j] * lapchi / (2 * chi)
            - dchi[i] * dchi[j] / (4 * chi**2) - 3 * gt[i][j] * dchi2 / (4 * chi**2))
    Rij[i][j] = Rij[j][i] = define(f"Ric{i+1}{j+1}", Rt[i][j] + Rchi)

# Physical covariant second derivative of the lapse.
# Gamma^k_ij = Gu^k_ij - 1/(2 chi) (delta^k_i d_j chi + delta^k_j d_i chi - gt_ij gtu^kl d_l chi)
gtu_dchi = [define(f"gtudchi{k+1}", sum(gtu[k][l] * dchi[l] for l in R)) for k in R]
DDalpha = [[None] * 3 for _ in R]
for i, j in SYM_PAIRS:
    e = ddalpha[i][j]
    for k in R:
        Gphys = Gu[k][i][j] - (sp.KroneckerDelta(k, i) * dchi[j] + sp.KroneckerDelta(k, j) * dchi[i]
                                - gt[i][j] * gtu_dchi[k]) / (2 * chi)
        e -= Gphys * dalpha[k]
    DDalpha[i][j] = DDalpha[j][i] = define(f"DDalpha{i+1}{j+1}", e)
lapalpha = define("lapalpha", chi * sum(gtu[i][j] * DDalpha[i][j] for i in R for j in R))
divbeta = define("divbeta", sum(dbeta[i][i] for i in R))

# ---------------------------------------------------------------------------
# Right hand sides.
rhs = {}
rhs["chi"] = sp.Rational(2, 3) * chi * (alpha * trK - divbeta) + adv["chi"]
for i, j in SYM_PAIRS:
    rhs[gt_name[i][j]] = (-2 * alpha * At[i][j] + adv[gt_name[i][j]]
                          + sum(gt[i][k] * dbeta[j][k] + gt[k][j] * dbeta[i][k] for k in R)
                          - sp.Rational(2, 3) * gt[i][j] * divbeta)
rhs["trK"] = -lapalpha + alpha * (AtAt + third * trK**2) + adv["trK"]

X = [[None] * 3 for _ in R]
for i, j in SYM_PAIRS:
    X[i][j] = X[j][i] = define(f"X{i+1}{j+1}", -DDalpha[i][j] + alpha * Rij[i][j])
trX = define("trX", sum(gtu[i][j] * X[i][j] for i in R for j in R))
for i, j in SYM_PAIRS:
    rhs[At_name[i][j]] = (chi * (X[i][j] - third * gt[i][j] * trX)
                          + alpha * (trK * At[i][j] - 2 * sum(At[i][k] * Atm[k][j] for k in R))
                          + adv[At_name[i][j]]
                          + sum(At[i][k] * dbeta[j][k] + At[k][j] * dbeta[i][k] for k in R)
                          - sp.Rational(2, 3) * At[i][j] * divbeta)

rhsGt = []
for i in R:
    e = sum(gtu[j][k] * ddbeta[j][k][i] for j in R for k in R)
    e += third * sum(gtu[i][j] * ddbeta[j][k][k] for j in R for k in R)
    e += adv[f"Gt{i+1}"] - sum(Gt[j] * dbeta[j][i] for j in R) + sp.Rational(2, 3) * Gt[i] * divbeta
    e += -2 * sum(Atu[i][j] * dalpha[j] for j in R)
    e += 2 * alpha * (sum(Gu[i][j][k] * Atu[j][k] for j in R for k in R)
                      - sp.Rational(3, 2) * sum(Atu[i][j] * dchi[j] for j in R) / chi
                      - sp.Rational(2, 3) * sum(gtu[i][j] * dK[j] for j in R))
    rhsGt.append(define(f"rhsGt{i+1}", e))
    rhs[f"Gt{i+1}"] = rhsGt[i]

# Gauge. Lapse: harmonic (-alpha^2 K) or 1+log (-2 alpha K).
rhs["alpha"] = (p_harm * (-alpha**2 * trK) + (1 - p_harm) * (-2 * alpha * trK)) + adv["alpha"]
# Gamma-driver shift: d_0 beta = 3/4 B, d_0 B = d_0 Gt - eta B, with d_0 = d_t - beta.d
# (P_shift switches the driver on, P_shift_advect the advection terms).
for i in R:
    rhs[f"beta{i+1}"] = p_shift * sp.Rational(3, 4) * B[i] + p_shadv * adv[f"beta{i+1}"]
    rhs[f"B{i+1}"] = (p_shift * (rhsGt[i] - p_shadv * adv[f"Gt{i+1}"] - p_eta * B[i])
                      + p_shadv * adv[f"B{i+1}"])

# ---------------------------------------------------------------------------
# Constraints (only need the prelude quantities, so they share it).
Ricci_scalar = chi * sum(gtu[i][j] * Rij[i][j] for i in R for j in R)
H = Ricci_scalar + sp.Rational(2, 3) * trK**2 - AtAt
# d_j A~^ij with d gtu^ab = -gtu^ac gtu^bd d gt_cd
dgtu = [[[-sum(gtu[a][c] * gtu[b][e] * dgt[j][c][e] for c in R for e in R) for b in R] for a in R] for j in R]
Mom = []
for i in R:
    divAtu = sum(dgtu[j][i][k] * gtu[j][l] * At[k][l] + gtu[i][k] * dgtu[j][j][l] * At[k][l]
                 + gtu[i][k] * gtu[j][l] * dAt[j][k][l] for j in R for k in R for l in R)
    Mi = (divAtu + sum(Gu[i][j][k] * Atu[j][k] for j in R for k in R)
          - sp.Rational(3, 2) * sum(Atu[i][j] * dchi[j] for j in R) / chi
          - sp.Rational(2, 3) * sum(gtu[i][j] * dK[j] for j in R))
    Mom.append(Mi)
GamCon = [Gt[i] - Gtd[i] for i in R]


# ---------------------------------------------------------------------------
# C++ output
def needed_prelude(exprs):
    """Prelude entries that the given expressions depend on, in order."""
    need = set()
    for e in exprs:
        need |= e.free_symbols
    names = {s for s, _ in prelude}
    changed = True
    while changed:
        changed = False
        for s, e in reversed(prelude):
            if s in need:
                new = (e.free_symbols & names) - need
                if new:
                    need |= new
                    changed = True
    return [(s, e) for s, e in prelude if s in need]


def emit_body(outputs, out_names, indent="  "):
    """outputs: list of expressions; out_names: C++ lvalues."""
    pre = needed_prelude(outputs)
    pre_syms = [s for s, _ in pre]
    pre_exprs = [e for _, e in pre]
    allx = pre_exprs + list(outputs)
    reps, reduced = sp.cse(allx, symbols=sp.numbered_symbols("t"), optimizations="basic")
    # CSE temporaries may use prelude names and the other way round, so put
    # all definitions in dependency order before printing them.
    defs = list(reps) + list(zip(pre_syms, reduced[:len(pre)]))
    defined = {s for s, _ in defs}
    done, order = set(), []
    deps = {s: (e.free_symbols & defined) for s, e in defs}
    expr_of = dict(defs)
    for s0, _ in defs:
        stack = [(s0, False)]
        while stack:
            s, expanded = stack.pop()
            if s in done:
                continue
            if expanded:
                done.add(s)
                order.append(s)
                continue
            stack.append((s, True))
            for t in sorted(deps[s], key=str, reverse=True):  # sorted: same output every run
                if t not in done:
                    stack.append((t, False))
    lines = []
    for s in order:
        lines.append(f"{indent}const double {s} = {sp.ccode(expr_of[s])};")
    for name, e in zip(out_names, reduced[len(pre):]):
        lines.append(f"{indent}{name} = {sp.ccode(e)};")
    return lines


def inputs_block(use_d2=True, use_adv=True, indent="  "):
    lines = []
    for q, v in enumerate(VARS):
        lines.append(f"{indent}const double {v} = u[{q}];")
    for q, v in enumerate(VARS):
        for a in R:
            lines.append(f"{indent}const double d_{v}_{a} = d1[{3*q + a}];")
    if use_d2:
        for s, v in enumerate(D2_VARS):
            for q in range(6):
                lines.append(f"{indent}const double dd_{v}_{q} = d2[{6*s + q}];")
    if use_adv:
        for q, v in enumerate(VARS):
            lines.append(f"{indent}const double adv_{v} = adv[{q}];")
    return lines


def main():
    t0 = time.time()
    out = []
    out.append("// GENERATED by codegen/bssn_codegen.py. Do not edit by hand.")
    out.append("#pragma once")
    out.append("#include <cmath>")
    out.append("")
    out.append("// Every input is unpacked, but each kernel only uses some of them.")
    out.append("#pragma GCC diagnostic push")
    out.append('#pragma GCC diagnostic ignored "-Wunused-variable"')
    out.append("")
    out.append("namespace bssn {")
    out.append("")
    out.append(f"constexpr int NV = {len(VARS)};")
    out.append("enum Var { " + ", ".join(f"i_{v} = {q}" for q, v in enumerate(VARS)) + " };")
    out.append("inline const char* var_name(int v) {")
    out.append("  static const char* names[NV] = {" + ", ".join(f'"{v}"' for v in VARS) + "};")
    out.append("  return names[v];")
    out.append("}")
    out.append(f"constexpr int N_D2 = {len(D2_VARS)};")
    out.append("constexpr int D2_VARS[N_D2] = {" + ", ".join(f"i_{v}" for v in D2_VARS) + "};")
    out.append("")
    out.append("struct GaugeParams { double harmonic, shift, shift_advect, eta; };")
    out.append("")

    # RHS
    out.append("// Right hand side of all 24 equations at one point.")
    out.append("inline void rhs_point(const double* __restrict u, const double* __restrict d1,")
    out.append("                      const double* __restrict d2, const double* __restrict adv,")
    out.append("                      const GaugeParams& P, double* __restrict r) {")
    out += inputs_block()
    out.append("  const double P_harmonic = P.harmonic, P_shift = P.shift, P_shift_advect = P.shift_advect, P_eta = P.eta;")
    exprs = [rhs[v] for v in VARS]
    out += emit_body(exprs, [f"r[{q}]" for q in range(len(VARS))])
    out.append("}")
    out.append("")

    # Constraints
    out.append("// Constraints at one point: c[0] = H, c[1..3] = M^i, c[4..6] = Gt^i - Gt_d^i.")
    out.append("constexpr int NC = 7;")
    out.append("inline void constraints_point(const double* __restrict u, const double* __restrict d1,")
    out.append("                              const double* __restrict d2, double* __restrict c) {")
    out += inputs_block(use_adv=False)
    out += emit_body([H] + Mom + GamCon, [f"c[{q}]" for q in range(7)])
    out.append("}")
    out.append("")

    # Gt from metric (initial data)
    out.append("// Gt^i computed from the conformal metric and its first derivatives.")
    out.append("inline void gamma_from_metric(const double* __restrict u, const double* __restrict d1,")
    out.append("                              double* __restrict g) {")
    out += inputs_block(use_d2=False, use_adv=False)
    out += emit_body(Gtd, [f"g[{q}]" for q in R])
    out.append("}")
    out.append("")
    out.append("}  // namespace bssn")
    out.append("")
    out.append("#pragma GCC diagnostic pop")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {os.path.relpath(OUT)} ({len(out)} lines) in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
