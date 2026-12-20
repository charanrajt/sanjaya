"""Toy Sanjaya, end to end: a 10-layer transformer with hidden size 8, then the whole pipeline.

    python3 examples/toy_sanjaya.py          (CPU, about a minute)

Every step mirrors the real code; the comments marked "real:" name the corresponding file.

The toy model is a real (tiny) decoder-only transformer: each of its 10 layers is one transformer
block = causal self-attention + MLP, each with LayerNorm and a residual connection, exactly the
structure of Skywork/Qwen/Olmo layers (they're just 3,584 wide instead of 8, with 28 blocks).

Random weights carry no notion of difficulty, so one thing is wired in by hand: "hard" words
(ids 12-19) write along a direction u, block 1 averages that over the context, and the
end-of-answer (EOS) probability goes down when it's present. So hard prompts -> longer answers.
Everything else is random.
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression, RidgeCV

torch.manual_seed(0)
rng = np.random.default_rng(0)
torch.set_grad_enabled(False)

# =====================================================================================
# 0. A tiny LLM: 10 transformer blocks, hidden size 8
# =====================================================================================
VOCAB, D, N_LAYERS, MAX_POS = 20, 8, 10, 256
USER, ASSIST, EOS = 1, 2, 3            # special tokens; 4..19 are "words", 12..19 are "hard" words
HARD = range(12, 20)


class Block(nn.Module):
    """One transformer layer: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4))
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):                                   # x: [batch, tokens, D]
        T = x.shape[1]
        h = self.ln1(x)
        att = (self.q(h) @ self.k(h).transpose(1, 2)) / D ** 0.5
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)   # token t sees only tokens <= t
        att = att.masked_fill(causal, -1e9).softmax(-1)
        x = x + self.o(att @ self.v(h))                     # residual
        return x + self.mlp(self.ln2(x))                    # residual


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.pos = nn.Embedding(VOCAB, D), nn.Embedding(MAX_POS, D)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYERS))
        self.lnf, self.unembed = nn.LayerNorm(D), nn.Linear(D, VOCAB)
        self.hook = None                                    # used only by the steering test (step 9)

    def forward(self, ids):
        """ids [1, T] -> logits [1, T, VOCAB], hidden_states list of N_LAYERS+1 tensors [1, T, D].

        hidden_states[0] = embeddings, hidden_states[k] = output of block k (same as HF transformers).
        The WHOLE sequence goes through at once; causal masking keeps it left-to-right.
        """
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))[None]
        hs = [x]
        for k, block in enumerate(self.blocks, start=1):
            x = block(x)
            if self.hook is not None:
                x = self.hook(k, x)
            hs.append(x)
        return self.unembed(self.lnf(x)), hs


model = TinyLM().eval()
u = torch.zeros(D); u[0] = 1.0                              # the hand-wired "difficulty" direction
with torch.no_grad():
    for blk in model.blocks[1:]:                            # blocks 2-10: random, but quieter
        blk.o.weight.mul_(0.3); blk.mlp[2].weight.mul_(0.3)
    for t in HARD:                                          # hard words write +3 along u
        model.emb.weight[t] = 0.5 * model.emb.weight[t] + 3.0 * u
    b1 = model.blocks[0]                                    # block 1: average the u-part over context
    b1.q.weight.zero_(); b1.q.bias.zero_(); b1.k.weight.zero_(); b1.k.bias.zero_()   # uniform attention
    b1.v.weight.copy_(torch.outer(u, u)); b1.v.bias.zero_()
    b1.o.weight.copy_(4.0 * torch.eye(D)); b1.o.bias.zero_()
    b1.mlp[2].weight.mul_(0.1)
    model.unembed.weight[EOS] = -2.0 * u                    # more "hard" -> less likely to stop
    model.unembed.bias[EOS] = 1.0

print("Step 0  the model")
print(f"  {N_LAYERS} transformer blocks (attention + MLP), hidden size {D}, vocab {VOCAB}, "
      f"{sum(p.numel() for p in model.parameters())} weights in total\n")

# =====================================================================================
# 1. Problems (real: 36 official + 120 pool maths problems per model)
# =====================================================================================
def make_problem():
    words = rng.integers(4, VOCAB, size=rng.integers(3, 9)).tolist()
    return [USER] + words + [ASSIST]            # chat template: <user> problem <assistant>  (real: format_prompt)

train_problems = [make_problem() for _ in range(150)]
print("Step 1  150 training problems, e.g.", train_problems[0], "\n")

# =====================================================================================
# 2. Generate samples and count thinking length (real: jobs/src_vllm/gen.py with vLLM)
# =====================================================================================
TEMP, TOP_P, MAX_NEW, K = 0.6, 0.95, 96, 4     # real: 0.6, 0.95, 32768 tokens, 2-4 samples


def sample_next(logits):
    """Temperature + nucleus (top-p) sampling of one token."""
    p = (logits / TEMP).softmax(-1)
    sp, idx = p.sort(descending=True)
    keep = sp.cumsum(0) - sp < TOP_P                        # smallest set with mass >= TOP_P
    sp = sp * keep
    return idx[torch.multinomial(sp / sp.sum(), 1)].item()


def generate_length(prompt, hook=None):
    """Generate ONE token at a time until EOS or MAX_NEW; return the number of generated tokens.
    (real: vLLM keeps a KV cache; here we just re-run the whole sequence each step - same result.)"""
    model.hook = hook
    ids = list(prompt)
    for n in range(1, MAX_NEW + 1):
        logits, _ = model(torch.tensor([ids]))
        tok = sample_next(logits[0, -1])
        if tok == EOS:
            break
        ids.append(tok)
    model.hook = None
    return n


torch.manual_seed(1)
mean_len = np.array([np.mean([generate_length(p) for _ in range(K)]) for p in train_problems])
print(f"Step 2  {K} samples per problem: mean length {mean_len.mean():.1f} tokens "
      f"(range {mean_len.min():.1f}-{mean_len.max():.1f})\n")

# =====================================================================================
# 3. Reasoning load z (real: export_ridge.fit_block)
# =====================================================================================
e = np.log(mean_len)
z = (e - e.mean()) / e.std()
print("Step 3  load z = standardise(log mean length); first five:", np.round(z[:5], 2), "\n")

# =====================================================================================
# 4. Hidden state: ONE forward pass of the prompt, last token, layer round(0.75 L)
#    (real: features.read_state / _forward;  hidden_states[i][:, -1, :])
# =====================================================================================
PROBE_LAYER = round(0.75 * N_LAYERS)          # 7.5 -> 8 (Python rounds .5 to even); Skywork: 28 -> 21


def read_state(prompt):
    _, hs = model(torch.tensor([prompt]))     # all prompt tokens at once, no generation
    return hs[PROBE_LAYER][0, -1].numpy()     # last token = the <assistant> marker


H = np.stack([read_state(p) for p in train_problems])        # [150, 8]
print(f"Step 4  hidden states at layer {PROBE_LAYER} of {N_LAYERS}, last token: matrix {H.shape}")
print("        first row:", np.round(H[0], 2), "\n")

# =====================================================================================
# 5. Ridge: hidden state -> z, out-of-fold scores with problem-grouped folds (real: fit_block)
# =====================================================================================
alphas = np.array([1, 10, 100, 1000]) * D
folds = rng.permutation(len(z)) % 8
oof = np.zeros(len(z))
for f in range(8):
    tr, te = folds != f, folds == f
    mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-6
    oof[te] = RidgeCV(alphas=alphas).fit((H[tr] - mu) / sd, z[tr]).predict((H[te] - mu) / sd)
mu, sd = H.mean(0), H.std(0) + 1e-6
ridge = RidgeCV(alphas=alphas).fit((H - mu) / sd, z)
coef, intercept = ridge.coef_, ridge.intercept_
print(f"Step 5  ridge (alpha {ridge.alpha_:.0f}); out-of-fold Spearman(predicted z, true z) = "
      f"{spearmanr(oof, z)[0]:.2f}   (real Skywork: 0.71)")
print("        coef:", np.round(coef, 3), "\n")

# =====================================================================================
# 6. Labels and calibration (real: organisers' labels; export_ridge.calibrate)
#    Toy stand-in for the organisers' perturbation labels: harder problems break more often.
# =====================================================================================
labelled = rng.choice(len(z), size=45, replace=False)        # real: only ~43 small-model rows are labelled
p_fragile = 1 / (1 + np.exp(-2.0 * (z[labelled] - 0.6)))
y = (rng.random(len(labelled)) > p_fragile).astype(int)       # 1 = robust
cal = LogisticRegression(C=1.0).fit(oof[labelled, None], y)   # fitted on OUT-OF-FOLD scores
a, b = cal.coef_[0, 0], cal.intercept_[0]
prior = y.mean()
print(f"Step 6  {len(y)} labelled rows, {prior:.0%} robust; P(robust) = sigmoid({a:.2f}*z_hat + {b:.2f})")
print(f"        flag non-robust when z_hat > -b/a = {-b / a:.2f}\n")

# =====================================================================================
# 7. Label-shift correction for a 50/50 test set (real: export_ridge --target-prior 0.5)
# =====================================================================================
logit = lambda p: np.log(p / (1 - p))
b_bal = b - logit(prior) + logit(0.5)
print(f"Step 7  b' = b - logit({prior:.2f}) + logit(0.5) = {b_bal:.2f};  cut-off moves to {-b_bal / a:.2f}\n")

artifact = dict(layer=PROBE_LAYER, mu=mu, sd=sd, coef=coef, intercept=intercept, cal_a=a, cal_b=b_bal)

# =====================================================================================
# 8. Test time (real: solution.are_robust -> read_state -> probe_artifact.predict_ridge_hidden)
# =====================================================================================
def are_robust(prompt, art=artifact):
    h = read_state(prompt)                                    # one forward pass, nothing generated
    z_hat = ((h - art["mu"]) / art["sd"]) @ art["coef"] + art["intercept"]
    p = 1 / (1 + np.exp(-(art["cal_a"] * z_hat + art["cal_b"])))
    return p >= 0.5, z_hat, p


print("Step 8  test time on two new problems")
for prompt in ([USER, 4, 5, 6, 7, ASSIST], [USER, 13, 15, 17, 19, 12, ASSIST]):
    robust, z_hat, p = are_robust(prompt)
    print(f"        {prompt}: z_hat {z_hat:+.2f}, P(robust) {p:.2f} -> {'robust' if robust else 'NOT robust'}")
print()

# =====================================================================================
# 9. Steering test (real: jobs/src_steer/steer.py)
# =====================================================================================
v = coef / sd                                    # probe direction in raw units
v_hat = v / np.linalg.norm(v)
delta = -4 / np.linalg.norm(v)                   # shift predicted load by -4 SD
push = torch.tensor(delta * v_hat, dtype=torch.float32)
r = rng.standard_normal(D); r_hat = torch.tensor(r / np.linalg.norm(r), dtype=torch.float32)
print(f"Step 9  steering: |v| = {np.linalg.norm(v):.3f}, delta = {delta:.2f}, push = {np.round(push.numpy(), 2)}")


def make_hook(vec, n_prompt, all_tokens=False):
    def hook(k, x):
        if k != PROBE_LAYER:
            return x
        x = x.clone()
        if all_tokens:
            x[:, :, :] += vec                         # every position, also generated tokens
        else:
            x[:, :n_prompt, :] += vec                 # prompt tokens only (real: prefill only)
        return x
    return hook


test = [p for p in train_problems if sum(t in HARD for t in p) >= 2][:24]   # 24 problems, like the real test
conds = {"no push": None,
         "probe dir, prompt tokens (real design)": lambda p: make_hook(push, len(p)),
         "random dir, prompt tokens (control)": lambda p: make_hook(abs(delta) * r_hat, len(p)),
         "probe dir, ALL tokens (contrast)": lambda p: make_hook(push, len(p), all_tokens=True)}
lengths = {}
for name, mk in conds.items():
    torch.manual_seed(2)
    lengths[name] = np.array([np.mean([generate_length(p, None if mk is None else mk(p)) for _ in range(2)])
                              for p in test])
base = lengths["no push"]
print(f"        {'condition':<42} mean length  change  shorter  p (paired Wilcoxon)")
for name, L_ in lengths.items():
    if name == "no push":
        print(f"        {name:<42} {L_.mean():8.1f}")
        continue
    pval = wilcoxon(L_, base).pvalue
    print(f"        {name:<42} {L_.mean():8.1f}   {100 * (L_.mean() / base.mean() - 1):+5.0f}%   "
          f"{(L_ < base).sum():2d}/{len(base)}   {pval:.3f}")
print("""
  Reading: the probe READS difficulty at layer 8 very well (Step 5), yet pushing it on the prompt
  tokens - the design used on Skywork - barely changes length. Here we know why: the toy decides
  when to stop from block 1's average over the original words, which every new token recomputes,
  so editing the prompt's layer-8 notes only reaches blocks 9-10. Pushing the same direction at
  EVERY position (generated tokens too) does change length. A null result from one placement of the
  push therefore says "not a lever THERE", not "no lever anywhere" - the same caveat as for Skywork.""")
