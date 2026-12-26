# Methodology: histogram agreement versus confidence-based stopping

This document gives the mathematics behind
[`notebooks/10_histogram_vs_confidence_stopping.ipynb`](../notebooks/10_histogram_vs_confidence_stopping.ipynb),
which runs the experiment and prints the results quoted here.

**Research question.** Does convergence between successive measurement histograms provide sufficient statistical
evidence that a quantum observable has been estimated within a prescribed tolerance?

**Answer, for the setting below.** No. In a normal approximation the event "successive histograms agree" is independent
of the estimation error, and exact binomial calculations confirm this to within 0.2 percentage points. The
empirical Bernstein (EB) rule does certify the tolerance, but at these settings it costs more shots than a fixed
Hoeffding budget whenever the fidelity is below about 0.87.

## 1. Setting and assumptions

| Symbol | Meaning | Value |
|---|---|---|
| $F$, $p=(1+F)/2$ | true fidelity, probability that the ancilla reads 0 | $F\in\{0.20,0.50,0.80,0.95,0.99\}$ |
| $\varepsilon$, $\delta$ | fidelity tolerance, failure probability | 0.02, 0.01 |
| $B$ | shots per batch | 256 |
| $S_k$, $n_k=kB$ | zeros seen in the first $k$ batches, shots so far | |
| $\hat p_k=S_k/n_k$, $\hat F_k=2\hat p_k-1$ | cumulative estimates | |

A rule **fails** when $|\hat F-F|>\varepsilon$ at the moment it stops. Estimates are not clipped to $[0,1]$.

All results assume:

1. **Independence.** Shots are mutually independent.
2. **Stationarity.** Every shot has the same $p$. Drift, or calibration changes between batches, breaks this.
3. **Boundedness.** The per-shot score lies in a known interval. Here $Z\in\{-1,+1\}$, so its range is $R=2$.

The guarantees in sections 3 and 4 fail if these do.

## 2. From fidelity to a coin

The SWAP test [1] gives $P(\text{ancilla}=0)=\frac12+\frac12|\langle\psi|\phi\rangle|^2=\frac{1+F}{2}$ for pure states.
With $Z=+1$ for outcome 0 and $-1$ for outcome 1,

$$E[Z]=2p-1=F,\qquad \operatorname{Var}Z=1-F^2,\qquad |\hat F-F|=2|\hat p-p|.$$

So fidelity tolerance $\varepsilon$ is tolerance $\varepsilon/2$ on $p$. Working with $Z$ ($R=2$, tolerance $\varepsilon$) or with
the raw bit ($R=1$, tolerance $\varepsilon/2$) gives identical bounds. Mixing the two scales changes shot counts by a factor of four.

Batch counts are sufficient for every rule considered here, so the experiment samples $\mathrm{Binomial}(B,p)$ counts
directly. The notebook checks $p=(1+F)/2$ against the repository's SWAP circuit using exact statevector probabilities.

## 3. Fixed-shot Hoeffding

For independent scores with range $R$, Hoeffding's inequality [2] gives
$P(|\hat F_n-F|\ge\varepsilon)\le 2\exp(-2n\varepsilon^2/R^2)$. Setting the right side to $\delta$,

$$n_H=\left\lceil\frac{R^2}{2\varepsilon^2}\ln\frac{2}{\delta}\right\rceil=26{,}492,$$

which rounds up to 104 batches, or **26,624 shots**.

## 4. Anytime-valid empirical Bernstein

### 4.1 One look

Let $V_n$ be the unbiased sample variance. For i.i.d. scores with range $R$ and any fixed $n\ge2$, Maurer and Pontil [3] bound each side
separately with $\ln(2/\delta)$. Applying the bound to both sides at $\delta/2$ each gives, with probability at least $1-\delta$,

$$|\hat F_n-F|\le r_n(\delta)=\sqrt{\frac{2V_n\ln(4/\delta)}{n}}+\frac{7R\ln(4/\delta)}{3(n-1)}.$$

This is `eb_radius_maurer` in the repository.

**Checking the constants.** Take $R=1$ and $L=\ln(1/\delta')$. Two ingredients are needed:

- Bernstein's inequality, one side: $\mu-\hat\mu\le\sqrt{2\sigma^2L/n}+L/(3n)$ with probability at least $1-\delta'$.
- The standard-deviation bound in [3, Theorem 10]: $\sigma\le\sqrt{V_n}+\sqrt{2L/(n-1)}$ with probability at least $1-\delta'$.

Substituting the second into the first,

$$\mu-\hat\mu\le\sqrt{\frac{2V_nL}{n}}+\frac{2L}{\sqrt{n(n-1)}}+\frac{L}{3n}\le\sqrt{\frac{2V_nL}{n}}+\frac{7L}{3(n-1)},$$

because $2+\frac13=\frac73$. One side uses two events, so $\delta'=\delta/2$. Two sides as written use four, so $\delta'=\delta/4$, which gives
$\ln(4/\delta)$.

*Remark.* Both sides can share the standard-deviation event. That needs only three events and would allow $\ln(3/\delta)$.
The form used here is valid and slightly conservative.

### 4.2 Many looks

At look $k$ use $\delta_k=\dfrac{6\delta}{\pi^2k^2}$. The looks happen at predetermined sizes $n_k=kB$, so section 4.1 applies to each one. By the
union bound and $\sum_{k\ge1}k^{-2}=\pi^2/6$,

$$P\big(\exists k\ge1:\ |\hat F_k-F|>r_{n_k}(\delta_k)\big)\le\sum_{k\ge1}\delta_k=\delta.$$

On the complementary event every interval is correct simultaneously. Let $\tau$ be the first $k$ with $r_{n_k}(\delta_k)\le\varepsilon$. Then
$|\hat F_\tau-F|\le\varepsilon$ with probability at least $1-\delta$, whatever the distribution of $\tau$. The looks need not be independent.

**It always stops.** $V_n$ is bounded and $\ln(1/\delta_k)$ grows only logarithmically, so $r_{n_k}(\delta_k)\to0$. This experiment uses no cap.

Splitting a budget over repeated looks for EB stopping follows the approach of Mnih, Szepesvári and Audibert [4]. Gresch, Tepe and Kliesch [5]
apply EB stopping to quantum energy estimation. Tighter time-uniform constructions exist [6]. **None of this is a contribution of this project.**

### 4.3 Why EB can cost more than Hoeffding

To leading order,

$$n_{EB}\approx\frac{2(1-F^2)\ln(4/\delta_\tau)}{\varepsilon^2}\qquad\text{against}\qquad n_H\approx\frac{2\ln(2/\delta)}{\varepsilon^2}.$$

EB gains the factor $1-F^2$ and loses the ratio of logarithms. At $F=0.20$ it stops around look 377, where $\ln(4/\delta_\tau)\approx18.4$ against
$\ln(2/\delta)\approx5.3$: the logarithm costs a factor of about 3.5 and the variance returns only 4%. With $V_n$ set to $1-F^2$, the two rules break even
at $F\approx0.866$ for these settings.

Even at $F=1$, where the variance is zero, the $7R\ln(4/\delta_k)/3(n-1)$ term forces 2,816 shots.

## 5. Histogram stopping

For two outcomes, $\mathrm{TVD}(\hat P,\hat Q)=|\hat p-\hat q|$. With threshold $\varepsilon/2$ and batch fractions $\bar x_k$:

- **Batch rule:** stop at the first $k\ge2$ with $|\bar x_k-\bar x_{k-1}|\le\varepsilon/2$.
- **Cumulative rule:** stop at the first $k\ge2$ with $|\hat p_k-\hat p_{k-1}|\le\varepsilon/2$.

Both report $\hat F_k$, the estimate from all shots so far.

### 5.1 No confidence level can be guaranteed

**Proposition 1.** For fixed $B$, $0<\varepsilon<1$ and $0\le F<1$, each rule has a failure probability bounded below by a positive constant that does not depend
on any requested $\delta$.

*Proof.* With probability $(1-p)^{2B}>0$ the first two batches contain no zeros. The histograms are then identical, both rules stop at $k=2$,
and $\hat F=-1$, an error of $1+F>\varepsilon$. $\square$

This constant is tiny. It shows only that no $\delta$-guarantee can hold for every $\delta$. Section 5.3 explains why the actual failure rates are large.

### 5.2 The cumulative rule stops for arithmetic reasons

Since $\hat p_k-\hat p_{k-1}=(\bar x_k-\hat p_{k-1})/k$, we have $|\hat p_k-\hat p_{k-1}|\le1/k$ for **any** data. The rule must stop by
$k=\lceil2/\varepsilon\rceil=100$, or 25,600 shots, even if the data drift or are adversarial.

### 5.3 Agreement is nearly uninformative about error

**Proposition 2 (normal model).** Suppose $\bar x_1,\bar x_2,\dots$ are i.i.d. $N(p,\sigma^2)$. Let $\tau$ be any stopping time for which $\{\tau=k\}$ depends only on
differences among $\bar x_1,\dots,\bar x_k$. Then $\{\tau=k\}$ is independent of $\hat p_k$, and

$$P(|\hat p_\tau-p|>t)=\sum_kP(\tau=k)\,P(|\hat p_k-p|>t).$$

*Proof.* Every difference is a linear combination $\sum_ic_i\bar x_i$ with $\sum_ic_i=0$. Its covariance with $\hat p_k=\frac1k\sum_i\bar x_i$ is
$\frac{\sigma^2}{k}\sum_ic_i=0$. Jointly normal and uncorrelated variables are independent, so the whole vector of differences is independent of
$\hat p_k$. Sum over $k$. $\square$

This is a special case of a classical fact, Basu's theorem [7]: here the mean is complete and sufficient, and the differences are ancillary. Both rules above
qualify, and so does any look-back window or run of consecutive agreements **computed from differences of batch or cumulative histograms**.

In words: such a rule draws a random run length, then delivers the accuracy of a fixed run of that length. It can be accurate if it runs long enough,
but the agreement itself certifies nothing.

**How good is the approximation?** Real counts are binomial, so Proposition 2 holds only approximately. The notebook compares both sides exactly:

| $F$ | Batch: actual | Batch: predicted | Cumulative: actual | Cumulative: predicted |
|---|---:|---:|---:|---:|
| 0.20 | 45.06% | 45.06% | 58.93% | 58.92% |
| 0.50 | 40.78% | 40.62% | 53.01% | 53.13% |
| 0.80 | 31.01% | 30.89% | 41.78% | 41.72% |
| 0.95 | 10.59% | 10.66% | 14.33% | 14.52% |
| 0.99 | 0.33% | 0.43% | 0.45% | 0.47% |

The approximation should be worst for small $B(1-p)$, where counts are skewed. In relative terms $F=0.99$ is indeed the worst row for the batch rule.

## 6. How the numbers are computed

**Monte Carlo.** 10,000 replications per fidelity from NumPy's default generator seeded with `[20271227, 100F]`. All rules read the same batch counts in each replication.
Threshold comparisons for the histogram rules and for failure use integer arithmetic, so ties are exact. Failure-rate intervals are Clopper–Pearson [8].

**Exact recursion.** Batch counts are independent, so the running state is a finite Markov chain: $(S_k,\text{last batch count})$ for the batch rule and $S_k$ for the
others. Propagating its distribution gives stopping times and failure probabilities without sampling error. Truncated and still-running probability mass is
below $10^{-11}$, and values under $10^{-12}$ are reported only as "below".

## 7. Results

| $F$ | Rule | Median shots | Exact failure probability | Failures in 10,000 | Mean saving vs Hoeffding |
|---|---|---:|---:|---:|---:|
| 0.20 | Batch histogram | 1,280 | 45.06% | 4,520 | +94% |
| | Cumulative histogram | 768 | 58.93% | 5,791 | +97% |
| | Empirical Bernstein | 96,512 | 2.3e-10 | 0 | −263% |
| | Fixed Hoeffding | 26,624 | 0.09% | 11 | 0 |
| 0.50 | Batch histogram | 1,280 | 40.78% | 4,055 | +94% |
| | Cumulative histogram | 768 | 53.01% | 5,231 | +97% |
| | Empirical Bernstein | 75,264 | 2.6e-10 | 0 | −182% |
| | Fixed Hoeffding | 26,624 | 0.02% | 1 | 0 |
| 0.80 | Batch histogram | 1,024 | 31.01% | 3,136 | +96% |
| | Cumulative histogram | 512 | 41.78% | 4,236 | +98% |
| | Empirical Bernstein | 36,864 | 3.1e-10 | 0 | −39% |
| | Fixed Hoeffding | 26,624 | 5.9e-08 | 0 | 0 |
| 0.95 | Batch histogram | 512 | 10.59% | 1,083 | +97% |
| | Cumulative histogram | 512 | 14.33% | 1,452 | +98% |
| | Empirical Bernstein | 12,800 | 1.3e-11 | 0 | +52% |
| | Fixed Hoeffding | 26,624 | below 1e-12 | 0 | 0 |
| 0.99 | Batch histogram | 512 | 0.33% | 27 | +98% |
| | Cumulative histogram | 512 | 0.45% | 36 | +98% |
| | Empirical Bernstein | 5,632 | below 1e-12 | 0 | +78% |
| | Fixed Hoeffding | 26,624 | below 1e-12 | 0 | 0 |

**Zero EB failures in 50,000 runs is not zero probability.** On its own, the simulation supports a 95% upper limit of about $7.4\times10^{-5}$ (pooled, two-sided
Clopper–Pearson). The exact recursion shows the probability is smaller but positive. These exact values hold for these five fidelities only. The general guarantee remains $\delta$.

**EB is far more conservative than requested.** The chance that any interval misses before stopping is at most about $3\times10^{-7}$, against a budget of $10^{-2}$. This slack is
a cost: it is part of why EB loses to Hoeffding at low fidelity.

### Comparison with the preliminary figures

All five batch-histogram medians and all five EB medians match the preliminary table exactly. The EB medians identify the bound that produced them: at every fidelity, the
prediction from $\ln(4/\delta_k)$ with coefficient $7/3$ equals the preliminary median, while $\ln(2/\delta_k)$ with $7/3$, or $\ln(3/\delta_k)$ with coefficient 3, gives different values.

| $F$ | Preliminary batch failure rate | Exact | Gap in standard errors (assuming 10,000 runs) |
|---|---:|---:|---:|
| 0.20 | 44.01% | 45.06% | −2.1 |
| 0.50 | 40.42% | 40.78% | −0.7 |
| 0.80 | 30.17% | 31.01% | −1.8 |
| 0.95 | 10.57% | 10.59% | −0.1 |
| 0.99 | 0.38% | 0.33% | +0.9 |

Jointly this is consistent with sampling noise ($\chi^2\approx9.1$ on 5 degrees of freedom, $p\approx0.1$). The exact column is the better one to quote.

## 8. Sampling error is not hardware bias

Keep three quantities apart: ideal fidelity $F$, the effective expectation $F_{\rm eff}$ of the noisy device, and the estimate $\hat F$. Then

$$|\hat F-F|\le\underbrace{|\hat F-F_{\rm eff}|}_{\text{controlled by the stopping rule}}+\underbrace{|F_{\rm eff}-F|}_{\text{not controlled by any number of shots}}.$$

For example, a symmetric ancilla readout flip with probability $q$ gives $F_{\rm eff}=(1-2q)F$. With $q=0.02$ and $F=0.95$ the bias is $-0.038$. In the notebook's
illustration all 10,000 EB runs end within tolerance of $F_{\rm eff}$ and none within tolerance of $F$. That is a formula-based toy model. Aer noise simulations belong to a later phase.

## 9. Scope, novelty and related work

**Established theory:** everything in sections 2 to 4, the exact recursion technique, and Basu's theorem.

**This project's contribution, stated cautiously:** applying Proposition 2 to histogram-based shot stopping, checking it exactly for the SWAP test, and the resulting cost
and failure comparison. A limited web search did not turn up this argument in the shot-stopping literature. That is not a novelty claim, and a proper literature review is still needed.

**Histogram stopping is a published idea.** Bisicchia, Bocci, Pimentel and Brogi propose rules based on TVD between cumulative distributions, with a look-back window, several
consecutive agreements and a shot budget [9, 10]. The StableShots repository describes its method as a diminishing-returns heuristic that does not certify closeness to the
backend's distribution. Two consequences:

- The rules tested here are **simpler** than StableShots. These failure rates must not be attributed to it, or to any SDK.
- Their goal, closeness of a whole output distribution, differs from certifying one observable.

**Not tested:** other $\varepsilon$, $\delta$, $B$ and thresholds, consecutive-agreement rules, multi-outcome histograms, correlated or drifting shots, tighter confidence sequences, and hardware.

## 10. Notes on existing repository code

Found while auditing. **Nothing here was changed.**

1. **Capped stoppers.** `EmpiricalBernsteinStopper` and `AnytimeEBSStopper` spend all of $\delta$ on EB looks, then fall back to a Hoeffding cap that also uses $\delta$. The simple union-bound
   argument then gives a failure probability of at most $2\delta$, not $\delta$. Giving each part $\delta/2$ restores $\delta$. This is a gap in the proof, not an observed
   coverage failure. The uncapped rule studied here is unaffected.
2. **Different anytime schedule.** `AnytimeEBSStopper` indexes $6\delta/(\pi^2n^2)$ by *shot* and checks every shot. This experiment indexes it by *checkpoint*, so shot counts from the two are not comparable.
3. **Outdated notebooks.** Notebooks 05, 07, 08 and 09 pass an `alpha` argument that `EmpiricalBernsteinStopper` no longer accepts, so the affected cells should raise `TypeError`.
4. **Overstated claim.** Notebook 06 states that the EB radius is always at most the Hoeffding radius. That is false near maximal variance, as section 4.3 shows.
5. **Citation title.** `empirical_bernstein.py` cites arXiv:2502.01730 under a different title from the one in its arXiv listing, given in [5].

## References

Bibliographic details were checked against web search results, not the papers' own pages, because arXiv and Crossref were unreachable from the environment used. **Check theorem numbers and
quotations against the originals before submission**, in particular Theorem 10 of [3]. References [9] and [10] are recent preprints, known here only from search summaries and the project's README as summarised there.

1. H. Buhrman, R. Cleve, J. Watrous, R. de Wolf. Quantum fingerprinting. *Physical Review Letters* 87, 167902 (2001). doi:10.1103/PhysRevLett.87.167902
2. W. Hoeffding. Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association* 58(301), 13–30 (1963).
3. A. Maurer, M. Pontil. Empirical Bernstein bounds and sample variance penalization. *COLT* (2009). arXiv:0907.3740
4. V. Mnih, C. Szepesvári, J.-Y. Audibert. Empirical Bernstein stopping. *ICML*, 672–679 (2008). doi:10.1145/1390156.1390241
5. A. Gresch, U. Tepe, M. Kliesch. Reducing the sampling complexity of energy estimation in quantum many-body systems using empirical variance information. *Journal of Chemical Theory and Computation* (2025). doi:10.1021/acs.jctc.5c00370, arXiv:2502.01730
6. S. R. Howard, A. Ramdas, J. McAuliffe, J. Sekhon. Time-uniform, nonparametric, nonasymptotic confidence sequences. *Annals of Statistics* 49(2), 1055–1080 (2021). doi:10.1214/20-AOS1991
7. D. Basu. On statistics independent of a complete sufficient statistic. *Sankhyā* 15, 377–380 (1955).
8. C. J. Clopper, E. S. Pearson. The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika* 26(4), 404–413 (1934).
9. G. Bisicchia, A. Bocci, E. Pimentel, A. Brogi. StableShots: online shot stopping for quantum circuit execution. arXiv:2606.22170 (2026).
10. G. Bisicchia, A. Bocci, E. Pimentel, A. Brogi. How many shots are enough for a quantum circuit? arXiv:2606.16965 (2026).
