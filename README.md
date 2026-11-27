# Option Pricing Three Ways

I priced European options three ways, with the Black–Scholes formula, Monte Carlo simulation and a finite-difference PDE solver, and checked that all three converge to the same price at the rates the theory predicts. Then I ran the model in reverse on 16,351 real S&P 500 option contracts to get the implied volatility surface, which shows where Black–Scholes goes wrong. I wrote everything in Python with NumPy and SciPy; the only other library is `yfinance`, which I use to download the market data.

![S&P 500 implied volatility surface](figures/vol_surface.png)

## What I found

The three methods agree. Over 12 test options the PDE matches the formula to within 6 × 10⁻⁵, and every Monte Carlo estimate lies within 1.3 standard errors of it.

Each method also converges at its textbook rate. Monte Carlo error falls like N^−0.50, and Crank–Nicolson like N^−2.00, against N^−0.93 for implicit Euler, which is first order. The check I trust most is the explicit scheme, because it behaves exactly as von Neumann analysis says it should: it is stable at σ²Δt/Δx² = 0.95, and at 1.05 the error grows by a factor of about 1.1 per step until it reaches 10¹³. Antithetic variates and a control variate together cut the Monte Carlo error by 42% for the same number of paths; plain Monte Carlo would need about three times as many paths to match that.

On real market data, volatility is far from constant. From the close on 30 October 2026 I extracted 2,660 implied volatilities across 38 expiries, and a 7-day put struck 25% below the forward implies about 73% volatility, against about 17% at the money, so the market prices a crash as much more likely than the lognormal model does. That skew is steepest for short maturities and flattens like T^−0.45, close to the T^−1/2 power law often reported for equity indices. Put–call parity also gives a market-implied dividend yield of 1.0%, close to the index's actual yield.

## How it works

All three methods solve the same problem. If the stock follows geometric Brownian motion and I hedge the option with Δ = ∂V/∂S shares, the randomness cancels and the option price has to satisfy the Black–Scholes PDE:

$$\frac{\partial V}{\partial t} + \tfrac12\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + (r-q) S \frac{\partial V}{\partial S} - rV = 0,$$

which I solve backwards from the payoff at expiry. The stock's drift drops out, so the price doesn't depend on anyone's view of expected returns.

I get the closed-form solution by writing the price as a discounted expectation under the risk-neutral measure and completing the square in the normal integral. Monte Carlo estimates the same expectation by averaging up to a million simulated payoffs, with a standard error that shrinks like 1/√N. The finite-difference solver switches to log-price, which turns the PDE into a diffusion equation with constant coefficients, and steps it through time with a θ-scheme (explicit Euler, implicit Euler or Crank–Nicolson). I smooth the payoff over each grid cell and start Crank–Nicolson with two implicit steps, because otherwise the kink in the payoff at the strike makes the convergence erratic.

![The three methods agree across strikes and maturities](figures/three_methods.png)

For implied volatility I invert the formula with Newton's method, falling back to bisection whenever a Newton step would leave the bracket around the root, so it always converges. I use SPX options because they are European and cash-settled, which matches the model. Weekend quotes are zero, so I take last-traded prices from the final hour of the session, the 13-week T-bill rate for r (4.05%) and put–call parity for the dividend yield. I fit each expiry's smile with Gatheral's SVI curve, and the median error is 0.68 volatility points.

The full derivations, the convergence and stability analysis, the agreement table and the data-cleaning details are in [METHOD.md](METHOD.md). The 60 tests check each part on its own: the formula against Hull's textbook example, each Greek against a numerical derivative, Monte Carlo confidence intervals over 400 trials, and an implied-vol round trip from 5% to 150% volatility.

## Limitations

Constant volatility is the model's main flaw, and the surface above shows how far off it is. I think Dupire local volatility, calibrated from this surface, or the Heston model would be the natural extension.

Last-trade prices make the short end of the surface noisy: the index fell 1.8% that day, and not every trade lines up with the 4 pm close. Live bid/ask midpoints during market hours would sharpen it. I also fit each expiry separately, so 5.0% of adjacent-expiry comparisons beyond one month break the no-calendar-arbitrage condition; a joint fit such as Gatheral and Jacquier's SSVI would remove those.

The solver only handles European options. Adding an early-exercise check, which turns each step into a linear complementarity problem, would let it price SPY options and single stocks.

## Running the code

Requires Python 3.9+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                              # run all tests (~2 s)
python scripts/convergence.py       # agreement table + convergence figures (~15 s)
python scripts/vol_surface.py       # implied vols, SVI fits, surface (~10 s)
python scripts/fetch_data.py        # optional: download a fresh SPX snapshot
```

```
src/optpricing/
  black_scholes.py       closed-form prices and Greeks
  monte_carlo.py         Monte Carlo with antithetic and control variates
  finite_difference.py   θ-scheme PDE solver (explicit / implicit / Crank–Nicolson)
  implied_vol.py         safeguarded Newton solver
  market.py              data cleaning, forwards from put–call parity
  svi.py                 SVI smile fitting
scripts/                 reproduce every figure and table
tests/                   60 test cases
data/                    SPX option-chain snapshot, 30 Oct 2026
results/                 generated tables and implied vols
figures/                 generated figures
```

### References

* F. Black and M. Scholes (1973). *The Pricing of Options and Corporate Liabilities.* Journal of Political Economy.
* J. Hull. *Options, Futures, and Other Derivatives.*
* P. Glasserman (2003). *Monte Carlo Methods in Financial Engineering.* Springer.
* P. Wilmott, S. Howison and J. Dewynne (1995). *The Mathematics of Financial Derivatives.* Cambridge University Press.
* J. Gatheral (2006). *The Volatility Surface: A Practitioner's Guide.* Wiley.
* R. Rannacher (1984). *Finite element solution of diffusion problems with irregular data.* Numerische Mathematik.
