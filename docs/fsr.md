# Finite-shell response for the Sugiyama bispectrum

[中文版](fsr-zh.md) · [Configuration](../README.md#choosing-the-sn3-estimator)

Set `shotnoise_mode="fsr"` for the contribution $\left.S_{\ell_1\ell_2L}\right|_{i=j\ne k}$ (SN3). The implementation supports $000$, $202$ and $220$ in both geometries. Section 5 describes possible extensions.

## 1. Multipole selection

First validate $\lambda=(\ell_1,\ell_2,L)$ with CosmoNPC’s `validate_sugi_poles`. Require $\ell_1\ge\ell_2$, $\ell_1-\ell_2\le L\le\ell_1+\ell_2$, even $L$ and even $\ell_1+\ell_2+L$. Reject invalid inputs. For other valid multipoles with active SN3 (`aaa` or `aab`), rank zero warns and all ranks fall back to `ana`. The output records the actual choice in `shotnoise_mode_used`. For `aba`, `abb` and `abc`, SN3 vanishes and this field is `None`.

| Multipole | Inner integral | Geometry in the full matrix |
|---|---|---|
| $000$ | Difference of squared limits | Symmetric, upper triangle suffices |
| $202$ | Integrate $P_2$ after a change of variable | Ordered, compute both directions |
| $220$ | Second moment with a logarithmic term | Symmetric, upper triangle suffices |

Multipole ordering does not fix the order of the bins. In $202$ the quadrupole acts on the first leg, so in general $\mathcal R_{202}^{ab}\ne\mathcal R_{202}^{ba}$. Symmetry of a geometric response alone does not imply symmetry of a cross-bispectrum.

## 2. Radial weights and normalization

Use a cubic box with a full complex mesh and $2k_{\max}<k_{\rm Nyq}$. The response averages over continuous external shells. If a bin contains few Fourier modes, compare with `fft` to assess the discrete angular sampling.

Let $\mathbf k_1+\mathbf k_2+\mathbf k_3=0$, with lengths $p,q,s$. For shells $a=[a_-,a_+)$ and $b=[b_-,b_+)$, define $J_a=\int_a p^2\,dp=(a_+^3-a_-^3)/3$ and similarly for $J_b$. We write $K_\lambda$ for the angular kernel $q_\lambda$ in the paper.

At fixed $p,q$, the cosine $w$ of the angle between the two legs is uniform, with $dw/2=s\,ds/(2pq)$. Average over both shell volumes and factor out the radial measure $s^2ds$ of the third leg. The weight per mode is

$$
\mathcal R_\lambda^{ab}(s)=\frac{1}{2sJ_aJ_b}
\int_a p\,dp\int_b q\,dq\,
\mathbf 1_{\{|p-q|\le s\le p+q\}}K_\lambda(p,q,s),\qquad s>0.
$$

For each distinct mesh radius $s_j$, let $N_j$ be the mode count and $T_L(s_j)$ the **sum** of the projected source $\operatorname{Re}\mathcal Q_L$ over those modes. Keep the existing self-pair subtraction, mesh compensation and catalog normalization $I$.

$$
D_{ab}=\sum_j N_j\mathcal R_{000}^{ab}(s_j),\qquad
W_{ab,j}=\frac{\mathcal R_\lambda^{ab}(s_j)}{D_{ab}},\qquad
\left.\widehat S_\lambda^{ab}\right|_{i=j\ne k}
=\frac{H_\lambda N_\lambda}{I}\sum_j W_{ab,j}T_L(s_j).
$$

Here $H_\lambda$ is the Wigner $3j$ symbol with a zero bottom row and $N_\lambda=(2\ell_1+1)(2\ell_2+1)(2L+1)$. With Racah-normalized harmonics, $H_\lambda N_\lambda$ is $1,5\sqrt5,5\sqrt5$ for $000,202,220$, respectively.

- When memory caching is enabled, each process stores its own rows of $\mathcal R_\lambda$ and the corresponding $D_{ab}$ separately. Each dot product is divided by $D_{ab}$ afterwards to preserve the uncached arithmetic. Full mode evaluates all ordered pairs. Always use $000$ in the denominator and check that $D_{ab}>0$.
- Accumulate $T_L$ once per distinct source in each mock, then apply the matrix. The mode sum already includes the multiplicity and the response includes the inverse radius. Do not multiply by $N_j$ or divide by $s_j$ again.

### Optional geometry cache

Caching is disabled by default. Set `fsr_cache=True` for memory and disk,
`"memory"` or `"disk"` for a single layer. See the [configuration example](../README.md#reusing-fsr-weights-across-mocks).
The geometry signature includes the algorithm and format version, mesh shape,
box lengths, exact bin edges, multipole, quadrature order, global radii and
mode counts. Bump `_VERSION` in [s3_fsr_cache.py](../src/cosmonpc/s3_fsr_cache.py)
when changing the response or its normalization.

Memory keys also include the output mode, rank, communicator size and disk
destination. Each process retains at most eight tables and 128 MiB of arrays,
evicting least recently used tables first. Oversized tables are streamed.
Every call reduces fresh counts and source sums in the same MPI order.
Call `cosmonpc.s3_fsr.clear_fsr_cache()` on each rank to release memory.

Disk rows use the global ordered pair index $iN_{\rm bin}+j$ (zero-based),
independent of MPI layout. The default root is `./.cosmonpc_cache/fsr`.
Each geometry directory holds one binary file per requested pair. Each file
contains a SHA-256 checksum covering the key and payload, followed by the
response and denominator in little-endian float64. Readers reject incomplete
or damaged files. Writers use POSIX byte-range locks where available and
publish by atomic rename. If a lock times out or I/O fails, the rank computes
locally. Use a filesystem with shared locking and atomic rename for concurrent
jobs. Stop all users of the directory before deleting it.

## 3. Common integration domain

**Handle the origin first.** Put $q=p+st$. As $s\to0^+$, $dq=s\,dt$ cancels $1/s$ and the angular average over the overlap selects $L=0$. Let $J_{a\cap b}=\int_{a\cap b}p^2dp$, taking zero for an empty overlap.

$$
\mathcal R_\lambda^{ab}(0)=
\frac{\delta_{L0}\delta_{\ell_1\ell_2}}{\sqrt{2\ell_1+1}}\frac{J_{a\cap b}}{J_aJ_b}.
$$

For $s>0$, return zero if $s\le\max(0,a_--b_+,b_--a_+)$ or $s\ge a_++b_+$. Otherwise use the following bounds, with $l,h$ the lower and upper limits of the inner integral.

$$
\begin{aligned}
p_{\min}&=\max(a_-,s-b_+,b_--s), &p_{\max}&=\min(a_+,s+b_+),\\
l&=\max(b_-,|p-s|), &h&=\min(b_+,p+s),\\
D&=(h-l)(h+l), &I_\lambda(p,s)&=\int_l^h qK_\lambda(p,q,s)\,dq .
\end{aligned}
$$

1. Split $[p_{\min},p_{\max}]$ at the interior points among $s$, $s+b_\pm,s-b_\pm,b_\pm-s$. Sort and remove duplicates. Both limits are affine on each piece.
2. Skip zero-width pieces and empty intervals with $h\le l$ before generating nodes. The default rule uses 32 Gauss–Legendre nodes per outer piece. Integrate $pI_\lambda$, add the pieces and divide by $2sJ_aJ_b$.
3. Scale all lengths by $1/A$ with $A=a_++b_+$. Recompute $J_a,J_b$ in those units and multiply the final response by $A^{-3}$. Factor the difference of cubes for thin shells.

## 4. The three initial multipoles

### $000$

$$
K_{000}=1,\qquad I_{000}=D/2 .
$$

On each piece $pD/2$ is at most cubic, so two Gauss–Legendre nodes suffice in exact arithmetic. The current implementation uses 32. Before switching, check $\mathcal R_{000}(0)=3$ and $\mathcal R_{000}(1)=15/16$ for $a=b=[0,1)$.

### $202$

Set $u=(p^2+s^2-q^2)/(2ps)=-\cos\theta_{13}$, so $q\,dq=-ps\,du$. Writing $x=u(l)$ and $y=u(h)$, use $x-y=D/(2ps)$ to obtain

$$
K_{202}=\frac{P_2(u)}{\sqrt5},\qquad
I_{202}=\frac{ps}{\sqrt5}\int_y^x P_2(u)\,du
=\frac{D}{4\sqrt5}(x^2+xy+y^2-1).
$$

Set $x=1$ when $l=|p-s|$ and $y=-1$ when $h=p+s$. If both hold, the integral vanishes. At other endpoints, factor the closer pair of sides in the numerator as $(p-q)(p+q)+s^2$ or $(s-q)(s+q)+p^2$. Clip only roundoff excursions.

### $220$

Let $c=(s-p)(s+p)$ and $w=(c-q^2)/(2pq)$. Expanding $P_2(w)$ gives three terms in $qw^2$ proportional to $1/q,q,q^3$, hence

$$
K_{220}=\frac{P_2(w)}{\sqrt5},\qquad
I_{220}=\frac{1}{\sqrt5}\left[
\frac{3}{8p^2}\left(c^2\log\frac hl-cD+\frac{D(h^2+l^2)}4\right)-\frac D4\right].
$$

- Set the logarithmic term to zero before division when $c=0$. A valid $l=0$ implies $p=s$. For $l>0$ use $\operatorname{log1p}((h-l)/l)$.
- For $p<0.01s$ the large terms cancel. The implementation falls back to 12-point Gauss–Legendre integration of $qP_2(w)/\sqrt5$. The next section gives a change of variable for higher orders.

## 5. Extensions outside the initial list

### $\ell 0\ell$ using the substitution for $202$

For even $\ell>0$, $K_{\ell 0\ell}=P_\ell(u)/\sqrt{2\ell+1}$. Use the Legendre primitive below or integrate exactly on $[y,x]$ with $\lceil(\ell+1)/2\rceil$ Gauss–Legendre nodes.

$$
F_\ell(t)=\frac{P_{\ell+1}(t)-P_{\ell-1}(t)}{2\ell+1},\qquad
I_{\ell 0\ell}=\frac{ps}{\sqrt{2\ell+1}}[F_\ell(x)-F_\ell(y)].
$$

For $404$ the inner rule needs only three nodes. End-to-end validation also requires the $L=4$ source. Exactness of the inner polynomial rule does not extend to the outer integral.

### $\ell\ell 0$ using moments and a stable fallback

Use $K_{\ell\ell0}=(-1)^\ell P_\ell(w)/\sqrt{2\ell+1}$. Expand $P_\ell$ in powers of $w$ and apply

$$
M_n=\int_l^h q w^n\,dq=
\frac{1}{(2p)^n}\sum_{j=0}^n(-1)^j\binom nj c^{n-j}\Phi_{2-n+2j},
\qquad
\Phi_r=\begin{cases}(h^r-l^r)/r,&r\ne0,\\ \log(h/l),&r=0.\end{cases}
$$

$$
I_{110}=-\frac{M_1}{\sqrt3},\quad
I_{330}=-\frac{5M_3-3M_1}{2\sqrt7},\quad
I_{440}=\frac{35M_4-30M_2+3M_0}{24}.
$$

When $c=0$, use $M_n=(-1)^n\Phi_{n+2}/(2p)^n$ directly. For $p\ll s$, the factor $p^{-n}$ amplifies cancellation. Calibrate the switch for $440$ independently of $220$. For the small-radius branch with $0<p<s$, set $\rho=p/s$ and $q=s+pt$.

$$
t_-=\max(-1,(b_--s)/p),\quad t_+=\min(1,(b_+-s)/p),\qquad
w=-\frac{t+\rho(1+t^2)/2}{1+\rho t},\quad q\,dq=ps(1+\rho t)\,dt .
$$

Integrate directly in $t$ to avoid cancellation between moments. In a double-precision test with $p/s$ between $10^{-6}$ and $10^{-3}$, the direct expansion for $440$ produced errors as large as $10^7 M_0$. In a separate test of 4,000 intervals in $t$ with $\rho$ log-uniform between $10^{-12}$ and $0.1$, the 12- and 96-point rules agreed to within $1.1\times10^{-15}$ in $I_{\ell\ell0}/M_0$ for $\ell=1,\ldots,4$. This checks only the transformed inner integral. Computing the bounds from shell edges and convergence of the outer rule still require tests.

### $112$ by combining the kernel and the measure

Let $v=(q^2+s^2-p^2)/(2qs)$ and $d=(p-q)/s$. Multiplying $K_{112}=(3uv-w)/\sqrt{30}$ by $pq$ cancels the denominators in the two external lengths.

$$
G=pqK_{112}=\frac{(p+q)^2(1-3d^2)+s^2(1+d^2)}{4\sqrt{30}} .
$$

At fixed $s>0$, $G$ is quartic. The bounds in $q$ are affine on each piece, so the integrated polynomial in $p$ has degree at most five. A $3\times3$ rule per piece suffices. Integrate $G\,dp\,dq$ without a second factor of $pq$. The response vanishes at the origin and $H_{112}N_{112}=3\sqrt{30}$.

For 404 combinations of shell pairs and radii, this rule differed from direct $32\times32$ quadrature by less than $8.3\times10^{-16}$ in absolute response. Both tests used the same partition. Check the boundaries independently and validate the source and end-to-end normalization.

## 6. Checks for numerical changes

- **Geometry.** Cover $s=0$, a first bin starting at zero, touching and disjoint shells, narrow bins and support boundaries. Check $\int s^2\mathcal R_{000}^{ab}(s)\,ds=1$ and $|\mathcal R_\lambda|\le\mathcal R_{000}/\sqrt5$ for $202,220$. Use the monopole as the error scale near zeros.
- **Contraction.** Use a constant monopole source to test the denominator. Match the diagonal of the full matrix to a diagonal-only calculation. FSR averages directions continuously, so exact radial integration does not guarantee pointwise agreement with FFT on a Cartesian lattice.
- **Parallel execution.** Group modes by integer squared radius in a cubic box. Cast weighted sums to float64 before reduction, including on empty ranks. Rebuild local indices after MPI layout changes and compare cached and uncached results.
- **Performance.** Time weight construction, source aggregation and matrix multiplication separately. About 86% of the outer node slots were inactive in the prototype diagonal test. Compact empty pieces before reducing the order. This fraction alone does not predict the speedup.

See [response_over_radius and calculate_s3_fsr](../src/cosmonpc/s3_fsr.py), [SN3 unit tests](../tests/test_s3.py) and the [MPI validation guide](../tests/validation/README.md).
