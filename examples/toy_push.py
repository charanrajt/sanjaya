"""Toy version of the Sanjaya steering push: 5 prompt tokens, hidden size 8.

Mirrors jobs/src_steer/steer.py exactly, with tiny made-up numbers:
  probe:      z_hat = sum_i coef_i * (h_i - mu_i) / sd_i + intercept   (read at the LAST token)
  direction:  v = coef / sd,  v_hat = v / |v|
  push size:  delta = shift / |v|          (moves z_hat by exactly `shift` SDs)
  push:       h_t <- h_t + delta * v_hat   for EVERY prompt token t (prefill only)
Run:  python3 examples/toy_push.py
"""

import numpy as np

np.set_printoptions(precision=3, suppress=True, floatmode="fixed")

# ---- 1. The probe, as learned by ridge regression (made-up values) -------------------------------
mu = np.array([1.0, 0.0, 2.0, -1.0, 0.0, 3.0, 1.0, 0.0])    # average of each number over training problems
sd = np.array([2.0, 1.0, 0.5, 1.0, 4.0, 1.0, 2.0, 1.0])     # spread of each number
coef = np.array([0.4, -0.2, 0.3, 0.0, 0.1, -0.5, 0.0, 0.2])  # ridge weights on the standardised numbers
intercept = 0.0


def predicted_load(h):
    """Predicted standardised log thinking length (0 = average problem, +1 = 1 SD longer)."""
    return float(coef @ ((h - mu) / sd) + intercept)


# ---- 2. Hidden states leaving the probe layer for a 5-token prompt (made-up values) --------------
tokens = ["<user>", "Find", "the", "roots", "<assistant>"]
H = np.array([
    [0.5, 0.2, 1.8, -0.9, 0.3, 3.1, 0.8, 0.1],
    [1.2, -0.4, 2.1, -1.2, 1.0, 2.9, 1.3, -0.2],
    [0.9, 0.1, 2.0, -0.8, -0.5, 3.0, 0.9, 0.0],
    [2.5, -0.6, 2.4, -1.1, 2.0, 2.6, 1.1, 0.7],
    [3.0, -1.0, 2.5, -1.0, 2.0, 2.5, 1.0, 1.0],   # last token: has "seen" the whole problem
])

print("Step 1  probe reading at the last token")
print("  h_last =", H[-1])
print(f"  predicted load = {predicted_load(H[-1]):+.3f} SD   (positive = model expected to think long)\n")

# ---- 3. Direction: fold sd into the weights, then make it length 1 -------------------------------
v = coef / sd
v_norm = np.linalg.norm(v)
v_hat = v / v_norm
print("Step 2  direction in raw hidden-state units")
print("  v = coef / sd =", v)
print(f"  |v| = {v_norm:.4f}")
print("  v_hat = v/|v| =", v_hat, f"  (length {np.linalg.norm(v_hat):.3f})\n")

# ---- 4. Push size for each shift, and the push vector --------------------------------------------
for shift in (-2, -4):
    delta = shift / v_norm
    push = delta * v_hat
    print(f"Step 3  shift = {shift} SD  ->  delta = shift/|v| = {shift}/{v_norm:.4f} = {delta:.3f}")
    print("  push vector = delta * v_hat =", push)
    print(f"  push size = {np.linalg.norm(push):.3f}  vs typical hidden-state size "
          f"{np.linalg.norm(H, axis=1).mean():.3f}  ({100 * np.linalg.norm(push) / np.linalg.norm(H, axis=1).mean():.0f}%)")

    # ---- 5. Apply to every prompt token (what the hook does during prefill) ----------------------
    H_pushed = H + push
    print("  pushed hidden states (every token gets the same push):")
    for t, (a, b) in enumerate(zip(H, H_pushed)):
        print(f"    {tokens[t]:<12} {a}  ->  {b}")
    print(f"  predicted load at last token: {predicted_load(H[-1]):+.3f}  ->  {predicted_load(H_pushed[-1]):+.3f}"
          f"   (change {predicted_load(H_pushed[-1]) - predicted_load(H[-1]):+.3f} = shift)\n")

# ---- 6. Control: random direction, same push size ------------------------------------------------
rng = np.random.default_rng(0)
r = rng.standard_normal(8)
r_hat = r / np.linalg.norm(r)
delta = -4 / v_norm
H_rand = H + delta * r_hat
print("Step 4  control: random unit direction, same delta (planned in the real run; did not finish)")
print("  r_hat =", r_hat)
print(f"  predicted load at last token: {predicted_load(H[-1]):+.3f}  ->  {predicted_load(H_rand[-1]):+.3f}"
      "   (in 8-D a random arrow still overlaps v_hat;\n"
      "   in Skywork's 3,584-D it would overlap ~1/sqrt(3584) = 1.7%, moving the probe only ~0.07 SD)\n")

print("Step 5  then the model generates normally from the pushed states; we count thinking tokens.")
print("        Lever: length drops a lot.  Readout (what we saw on Skywork): length about the same.")
