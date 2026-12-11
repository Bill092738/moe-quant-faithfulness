"""Shared utilities for the experiments (extends an earlier pilot).

Changes from the pilot:
  * router adapters: the routing controller and the quantizer no longer hard-code
    OLMoE; each MoE architecture implements the same small interface (see
    RouterAdapter), so E0/E1/E5 run unchanged on another model
  * the IOI generator has 15 templates (10 in-distribution, 5 held out) and about
    100 names (20% held out)
  * DAS fits are best-of-K restarts selected on a validation split, with a seed
    scheme in which every fit role (original, BF16 noise floor, re-fits) gets its
    own initializations
"""

import math
import os
import random
import subprocess
import time
from dataclasses import dataclass

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = os.environ.get("QMOE_DEVICE", "cuda")  # "cpu" only for smoke tests (worker GPU is busy)
MODELS = {
    "olmoe": "allenai/OLMoE-1B-7B-0924",
    "granite": "ibm-granite/granite-3.1-1b-a400m-base",
    "phitiny": "microsoft/Phi-tiny-MoE-instruct",  # F7: second router type (sparsemixer top-2 of 16)
}


# --------------------------------------------------------------------------- router adapters


class RouterAdapter:
    """What the experiments need to know about one MoE architecture.

    scores(router, h)       -> (logits, probs): raw router logits and the full
                               distribution over experts (used for logging)
    select(router, logits, probs) -> indices[N, k] of the chosen experts
    gate(router, logits, probs, indices) -> gate weights at `indices`, by the
                               model's own rule
    pack(logits, gates, indices) -> the tuple the original router.forward returns
    param_kind(name)        -> "router" | "attn" | "expert" | None, for the quantizer
    """

    def routers(self, model):
        raise NotImplementedError


class OlmoeAdapter(RouterAdapter):
    """Linear router, softmax over all experts, top-k, no renormalization (k=8 of 64)."""

    def routers(self, model):
        return [layer.mlp.gate for layer in model.model.layers]

    def scores(self, router, h):
        h = h.reshape(-1, router.hidden_dim)
        logits = F.linear(h, router.weight)
        return logits, torch.softmax(logits, dtype=torch.float, dim=-1)

    def select(self, router, logits, probs):
        return torch.topk(probs, router.top_k, dim=-1).indices

    def gate(self, router, logits, probs, indices):
        g = probs.gather(-1, indices)
        if router.norm_topk_prob:
            g = g / g.sum(-1, keepdim=True)
        return g.to(logits.dtype)

    def pack(self, logits, gates, indices):
        return logits, gates, indices

    def param_kind(self, name):
        if name.endswith("mlp.gate.weight"):
            return "router"
        if ".self_attn." in name and name.endswith("proj.weight"):
            return "attn"
        if ".mlp.experts." in name:
            return "expert"
        return None


class GraniteMoeAdapter(RouterAdapter):
    """Linear router, top-k on the logits, softmax over the selected k only (k=8 of 32)."""

    def routers(self, model):
        return [layer.block_sparse_moe.router for layer in model.model.layers]

    def scores(self, router, h):
        logits = F.linear(h, router.weight).float()
        return logits, torch.softmax(logits, dim=-1)

    def select(self, router, logits, probs):
        return logits.topk(router.top_k, dim=-1).indices

    def gate(self, router, logits, probs, indices):
        return torch.softmax(logits.gather(-1, indices), dim=-1).to(router.weight.dtype)

    def pack(self, logits, gates, indices):
        return indices, gates, logits

    def param_kind(self, name):
        if name.endswith("block_sparse_moe.router.weight"):
            return "router"
        if ".self_attn." in name and name.endswith("proj.weight"):
            return "attn"
        if ".block_sparse_moe.experts." in name:
            return "expert"
        return None


class PhimoeAdapter(RouterAdapter):
    """PhiMoE / Phi-tiny-MoE: linear router, top-2 of 16 by the logits; each gate weight is a softmax over the
    logits within a relative jitter band of the chosen expert's logit (sparsemixer, eval mode), not over the
    selected pair. Reproduces transformers' sparsemixer(training=False) op for op, in the router's dtype."""

    def routers(self, model):
        return [layer.mlp.router for layer in model.model.layers]

    def scores(self, router, h):
        logits = F.linear(h.reshape(-1, router.in_features), router.weight)
        return logits, torch.softmax(logits.float(), dim=-1)

    def select(self, router, logits, probs):
        i1 = logits.max(dim=-1, keepdim=True)[1]
        i2 = torch.scatter(logits, -1, i1, float("-inf")).max(dim=-1, keepdim=True)[1]
        return torch.cat((i1, i2), dim=-1)

    def gate(self, router, logits, probs, indices):
        eps, s = router.router_jitter_noise, logits
        i1, i2 = indices[:, :1], indices[:, 1:2]
        t1 = s.gather(-1, i1)
        m1 = ((t1 - s) / s.abs().clamp(min=t1)) > (2 * eps)
        g1 = torch.softmax(s.masked_fill(m1, float("-inf")), dim=-1).gather(-1, i1)
        ms = torch.scatter(s, -1, i1, float("-inf"))
        t2 = ms.gather(-1, i2)
        m2 = ((t2 - s) / s.abs().clamp(min=t2)) > (2 * eps)
        g2 = torch.softmax(ms.masked_fill(m2, float("-inf")), dim=-1).gather(-1, i2)
        return torch.cat((g1, g2), dim=-1)

    def pack(self, logits, gates, indices):
        return logits, gates, indices

    def param_kind(self, name):
        if name.endswith("mlp.router.weight"):
            return "router"
        if ".self_attn." in name and name.endswith("proj.weight"):
            return "attn"
        if ".mlp.experts." in name:
            return "expert"
        return None


ADAPTERS = {"olmoe": OlmoeAdapter, "granite": GraniteMoeAdapter, "phitiny": PhimoeAdapter}


def run_meta(args):
    """Provenance stored in every result file: arguments, code version, machine, start time."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], cwd=here, capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "", False
    return dict(
        args=vars(args),
        commit=commit or os.environ.get("QMOE_COMMIT", "unknown"),
        dirty=dirty,
        host=os.environ.get("QMOE_HOST", "local"),  # a nickname, so results never record the real hostname
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


# --------------------------------------------------------------------------- model


def load_model(name="olmoe"):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[name],
        dtype=torch.bfloat16,
        device_map={"": DEVICE},
        experts_implementation="eager",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model, ADAPTERS[name]()


# --------------------------------------------------------------------------- routing


class RouteController:
    """Replaces every router's forward so routes can be recorded or pinned.

    mode = "free"   : the model's own routing
    mode = "record" : the model's own routing, and append (indices, full probs)
    mode = "pin"    : indices from self.pins[layer]; gate weights by the model's own
                      rule at the pinned indices (pin decisions, not weights), or the
                      given gate weights if a pin is an (indices, gates) tuple.
                      Layers missing from self.pins route freely; with record=True
                      every layer is also recorded (partial pinning, E1)
    """

    def __init__(self, model, adapter):
        self.mode = "free"
        self.recording = False
        self.records = {}
        self.pins = {}
        self.adapter = adapter
        for i, router in enumerate(adapter.routers(model)):
            router.forward = self._make_forward(router, i)

    def _make_forward(self, router, idx):
        ad = self.adapter

        def forward(hidden_states):
            logits, probs = ad.scores(router, hidden_states)
            if self.mode == "pin" and idx in self.pins:
                pin = self.pins[idx]
                if isinstance(pin, tuple):
                    indices = pin[0].to(probs.device)
                    gates = pin[1].to(device=probs.device, dtype=router.weight.dtype)
                else:
                    indices = pin.to(probs.device)
                    gates = ad.gate(router, logits, probs, indices)
            else:
                indices = ad.select(router, logits, probs)
                gates = ad.gate(router, logits, probs, indices)
            if self.recording:
                self.records.setdefault(idx, []).append((indices.detach(), probs.detach()))
            return ad.pack(logits, gates, indices)

        return forward

    def start_record(self):
        self.mode, self.recording, self.records = "record", True, {}

    def take_records(self):
        """Returns {layer: (indices[N,k], probs[N,E])} for the single forward just run."""
        out = {l: v[0] for l, v in self.records.items()}
        self.free()
        return out

    def pin(self, routes, record=False):
        """routes: {layer: indices[N,k]} or {layer: (indices[N,k], gates[N,k])}"""
        self.mode, self.pins, self.recording, self.records = "pin", routes, record, {}

    def free(self):
        self.mode, self.pins, self.recording, self.records = "free", {}, False, {}


# --------------------------------------------------------------------------- quantization


def _fake_quant_rows(w, bits, group):
    """Asymmetric round-to-nearest along the last dim in groups of `group`. If the last dim is not a multiple
    of `group` (Phi-tiny expert down_proj: 448), the largest common divisor is used (448, 128 -> 64);
    OLMoE and Granite dims are all multiples of 128, so they never take this path."""
    shape = w.shape
    if shape[-1] % group:
        group = math.gcd(shape[-1], group)
    assert shape[-1] % group == 0, f"last dim {shape[-1]} not divisible by group {group}"
    x = w.float().reshape(-1, group)
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    qmax = 2**bits - 1
    scale = (hi - lo).clamp(min=1e-8) / qmax
    zero = torch.round(-lo / scale)
    q = torch.clamp(torch.round(x / scale) + zero, 0, qmax)
    return ((q - zero) * scale).reshape(shape).to(w.dtype)


class Quantizer:
    """Simulated weight quantization, in place, reversible.

    Quantized by default: attention q/k/v/o and all expert weights.
    The router is kept in BF16 unless quant_router=True.
    Embeddings, norms and lm_head stay in BF16 (standard practice).
    """

    def __init__(self, model, adapter):
        self.model = model
        self.kind = {}
        self.backup = {}
        for name, p in model.named_parameters():
            k = adapter.param_kind(name)
            if k is not None:
                self.kind[name] = k
                self.backup[name] = p.detach().to("cpu", copy=True)
        self.state = "bf16"

    @torch.no_grad()
    def restore(self):
        params = dict(self.model.named_parameters())
        for name, w in self.backup.items():
            params[name].copy_(w.to(params[name].device, non_blocking=True))
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        self.state = "bf16"

    @torch.no_grad()
    def apply(self, bits, group=128, quant_router=False, quant_rest=True):
        self.restore()
        for name, p in self.model.named_parameters():
            k = self.kind.get(name)
            if k is None or (k == "router" and not quant_router) or (k != "router" and not quant_rest):
                continue
            if p.dim() == 3:  # stacked experts: quantize one expert at a time
                for e in range(p.shape[0]):
                    p[e].copy_(_fake_quant_rows(p[e], bits, group))
            else:
                p.copy_(_fake_quant_rows(p, bits, group))
        self.state = f"w{bits}g{group}" + ("+router" if quant_router else "") + ("" if quant_rest else "-routeronly")

    @torch.no_grad()
    def matches_backup(self):
        """True iff every quantizable weight is bit-identical to the BF16 backup."""
        params = dict(self.model.named_parameters())
        return all(torch.equal(params[n].cpu(), w) for n, w in self.backup.items())


# --------------------------------------------------------------------------- IOI task

NAMES = [" " + w for w in """Mary John Tom James Anna Paul Sarah David Laura Mark Lisa Peter Kate Michael Emma Robert
Alice Daniel Jane Chris Helen Steve Linda Kevin Susan Brian Karen George Nancy Frank Adam Alex Amy Andrew Ben Bill Bob
Carl Charles Claire Dan Diana Edward Emily Eric Eva Grace Greg Hannah Harry Henry Jack Jacob Jason Jeff Jennifer
Jessica Jim Joe Julia Justin Kelly Ken Kim Larry Leo Lucy Luke Maria Martin Matt Max Michelle Mike Nick Oliver Pat
Rachel Ray Richard Rick Rose Ryan Sam Scott Sean Simon Sophie Tim Tony Victor Will Amanda Anne Beth Carol Fred Jill
Joan Judy Kyle Lee Paula Ruth Sally Ted Tina""".split()]
PLACES = [" " + w for w in """store park school office beach market library station restaurant hospital church garden
museum airport bank theater cafe farm house lake hotel gym zoo mall club""".split()]
OBJECTS = [" " + w for w in """drink book ring bone gift letter ball key pen cake card hat bag box cup map note coin
phone toy flower shirt basket""".split()]
# S must directly follow the first comma (s2_position relies on it)
TEMPLATES = [
    # in-distribution (0-9); 0-3 are the pilot templates
    "When{A} and{B} went to the{P},{S} gave a{O} to",
    "After{A} and{B} arrived at the{P},{S} handed a{O} to",
    "While{A} and{B} were at the{P},{S} passed a{O} to",
    "Once{A} and{B} got to the{P},{S} threw a{O} to",
    "When{A} and{B} visited the{P},{S} showed a{O} to",
    "After{A} and{B} left the{P},{S} sent a{O} to",
    "Because{A} and{B} met at the{P},{S} brought a{O} to",
    "As{A} and{B} sat in the{P},{S} offered a{O} to",
    "Since{A} and{B} were near the{P},{S} lent a{O} to",
    "Before{A} and{B} reached the{P},{S} mailed a{O} to",
    # held out (10-14)
    "Later that day{A} and{B} returned to the{P},{S} tossed a{O} to",
    "When{A} and{B} came back from the{P},{S} gave the{O} to",
    "On Sunday{A} and{B} drove to the{P},{S} handed the{O} to",
    "Whenever{A} and{B} stayed at the{P},{S} kicked a{O} to",
    "After{A} and{B} cleaned the{P},{S} returned a{O} to",
]
IN_TEMPLATES, HELDOUT_TEMPLATES = list(range(10)), list(range(10, 15))
HELDOUT_NAME_FRAC = 0.2


@dataclass
class Pair:
    base: str
    source: str
    base_label: int  # base IO token id
    source_label: int  # source IO token id
    cf_label: int  # base name at the source's IO position (= base S)
    template: int
    source_s_label: int = -1  # source S token id
    base_s_label: int = -1  # base S token id (fixed, unlike cf_label in controls)


def two_way_logits(logits, pairs, label="cf"):
    """Logits restricted to the two base names, ordered (target, other).

    IOI is scored by comparing the two candidate names (the model often puts
    mass on function words like " the", which is not about the causal variable).
    """
    tgt = [getattr(p, label + "_label") for p in pairs]
    other = [p.base_s_label if t == p.base_label else p.base_label for p, t in zip(pairs, tgt)]
    idx = torch.tensor([tgt, other], device=logits.device).T
    return logits.gather(-1, idx)


def _ctx_ids(tok, w):
    """Token ids of w as it appears inside a text (after another character). For byte-level BPE
    (OLMoE, Granite) this equals tok(w); SentencePiece (Phi) adds a word-start marker to a string on
    its own, so " Mary" alone is two tokens but one token inside a sentence."""
    pre = tok("X", add_special_tokens=False).input_ids
    ids = tok("X" + w, add_special_tokens=False).input_ids
    return ids[len(pre):] if ids[: len(pre)] == pre else ids


def _word_ids(tok, w):
    # the context path only for tokenizers where it differs (SentencePiece); BPE keeps the original code path
    if tok(",", add_special_tokens=False).input_ids != _ctx_ids(tok, ","):
        return _ctx_ids(tok, w)
    return tok(w, add_special_tokens=False).input_ids


def _single_tokens(tok, words):
    return [w for w in words if len(_word_ids(tok, w)) == 1]


def name_split(tok):
    """Fixed split of the single-token names into in-distribution and held-out names."""
    names = _single_tokens(tok, NAMES)
    random.Random(2026).shuffle(names)
    n_held = round(len(names) * HELDOUT_NAME_FRAC)
    return names[n_held:], names[:n_held]


def make_ioi_pairs(tok, n, seed=0, split="in"):
    """Base and source share a template; names are disjoint and the IO position differs.

    High-level model H: output = the name at position P among the first two names,
    where P = position of the name that is not repeated. Interchanging P from the
    source into the base should make the base output its own repeated name (S).
    split = "in" uses templates 0-9 and the in-distribution names, "heldout" uses
    templates 10-14 and the held-out names. P is balanced.
    """
    rng = random.Random(seed)
    in_names, held_names = name_split(tok)
    names, templates = (in_names, IN_TEMPLATES) if split == "in" else (held_names, HELDOUT_TEMPLATES)
    places = _single_tokens(tok, PLACES)
    objects = _single_tokens(tok, OBJECTS)
    tid = lambda w: _word_ids(tok, w)[0]
    pairs = []
    for i in range(n):
        t = rng.choice(templates)
        a, b, c, d = rng.sample(names, 4)
        pb = i % 2  # base IO position (0 = first name), balanced
        ps = 1 - pb

        def fill(x, y, io_pos):
            s = y if io_pos == 0 else x
            io = x if io_pos == 0 else y
            text = TEMPLATES[t].format(A=x, B=y, P=rng.choice(places), S=s, O=rng.choice(objects))
            return text, io, s

        base, b_io, b_s = fill(a, b, pb)
        source, s_io, s_s = fill(c, d, ps)
        pairs.append(Pair(base, source, tid(b_io), tid(s_io), tid(b_s), t, tid(s_s), tid(b_s)))
    rng.shuffle(pairs)
    return pairs


def batches(pairs, bs):
    """Yield batches that share a template (hence equal length, no padding)."""
    by_t = {}
    for p in pairs:
        by_t.setdefault(p.template, []).append(p)
    for group in by_t.values():
        for i in range(0, len(group), bs):
            yield group[i : i + bs]


def encode(tok, texts):
    return tok(texts, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)


def s2_position(tok, text):
    """Index of the second mention of the subject (the token after the first comma)."""
    ids = tok(text, add_special_tokens=False).input_ids
    comma = _word_ids(tok, ",")[0]
    return ids.index(comma) + 1


def pos_fn_for(tok, posname):
    if posname == "last":
        return lambda text: -1
    if posname == "s2end":  # every position from S2 to the final token
        return lambda text: list(range(s2_position(tok, text), len(tok(text, add_special_tokens=False).input_ids)))
    return lambda text: s2_position(tok, text)


# --------------------------------------------------------------------------- interventions


class LayerHook:
    """Capture or overwrite the residual stream output of decoder layer `layer` at `pos`."""

    def __init__(self, model, layer):
        self.layer = model.model.layers[layer]
        self.handle = None

    def capture(self, pos):
        store = {}

        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            store["h"] = h[:, pos].detach().clone()

        self.handle = self.layer.register_forward_hook(hook)
        return store

    def intervene(self, pos, fn):
        def hook(mod, inp, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            h = h.clone()
            h[:, pos] = fn(h[:, pos])
            return (h,) + tuple(out[1:]) if is_tuple else h

        self.handle = self.layer.register_forward_hook(hook)

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


class Subspace(torch.nn.Module):
    """Rank-r orthonormal subspace R (r x d). Interchange: h_b + (h_s - h_b) R^T R."""

    def __init__(self, d, r):
        super().__init__()
        lin = torch.nn.Linear(d, r, bias=False)
        self.lin = torch.nn.utils.parametrizations.orthogonal(lin)

    def forward(self, hb, hs):
        R = self.lin.weight  # (r, d), orthonormal rows
        diff = (hs.float() - hb.float()) @ R.T @ R
        return (hb.float() + diff).to(hb.dtype)


def subspace_overlap(a, b):
    """Mean squared cosine of the principal angles between two subspaces (1 = identical)."""
    U, V = a.lin.weight.detach(), b.lin.weight.detach()
    return (torch.linalg.matrix_norm(U @ V.T) ** 2 / U.shape[0]).item()


def get_source_acts(model, hook, ids, pos):
    store = hook.capture(pos)
    with torch.no_grad():
        model(ids)
    hook.remove()
    return store["h"]


def intervened_logits(model, hook, ids, pos, hs, sub):
    hook.intervene(pos, lambda hb: sub(hb, hs))
    try:
        out = model(ids).logits[:, -1].float()
    finally:
        hook.remove()
    return out


def train_das(model, tok, pairs, layer, pos_fn, rank=8, epochs=4, bs=32, lr=1e-2, label="cf", seed=0):
    torch.manual_seed(seed)
    sub = Subspace(model.config.hidden_size, rank).to(DEVICE)
    opt = torch.optim.Adam(sub.parameters(), lr=lr)
    hook = LayerHook(model, layer)
    rng = random.Random(seed)
    pairs = list(pairs)
    for _ in range(epochs):
        rng.shuffle(pairs)
        for batch in batches(pairs, bs):
            pos = pos_fn(batch[0].base)
            hs = get_source_acts(model, hook, encode(tok, [p.source for p in batch]), pos)
            logits = intervened_logits(model, hook, encode(tok, [p.base for p in batch]), pos, hs, sub)
            two = two_way_logits(logits, batch, label)
            loss = F.cross_entropy(two, torch.zeros(len(batch), dtype=torch.long, device=DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return sub


@torch.no_grad()
def eval_iia(model, tok, ctl, batch_list, layer, pos_fn, sub, label="cf", record=False, pins=None, keep_probs=False):
    """Returns per-example correctness, and (if record) routes of the source and intervened runs.

    sub=None runs the base prompt without intervention.
    pins: (src_routes, int_routes) lists aligned with batch_list, each {layer: idx[B*T, k]}.
    keep_probs: the intervened-run records hold (idx, probs) instead of idx (for the flip mass, E7).
    """
    hook = LayerHook(model, layer)
    correct, src_rec, int_rec = [], [], []
    for bi, batch in enumerate(batch_list):
        pos = pos_fn(batch[0].base)
        ids_s, ids_b = encode(tok, [p.source for p in batch]), encode(tok, [p.base for p in batch])
        for run, store in (("src", src_rec), ("int", int_rec)):
            if pins is not None:
                ctl.pin({l: v.to(DEVICE) for l, v in pins[0 if run == "src" else 1][bi].items()})
            elif record:
                ctl.start_record()
            if run == "src":
                hs = get_source_acts(model, hook, ids_s, pos)
            else:
                logits = intervened_logits(model, hook, ids_b, pos, hs, sub) if sub is not None else model(ids_b).logits[:, -1]
            if pins is not None:
                ctl.free()
            elif record:
                rec = ctl.take_records()
                if keep_probs and run == "int":
                    store.append({l: (idx.cpu(), pr.half().cpu()) for l, (idx, pr) in rec.items()})
                else:
                    store.append({l: idx.cpu() for l, (idx, _) in rec.items()})
        two = two_way_logits(logits.float(), batch, label)
        correct += (two[:, 0] > two[:, 1]).tolist()
    return correct, src_rec, int_rec


# DAS fit roles: each role draws its own K initializations, so a re-fit never shares
# its initialization with the fit it is compared against (the pilot re-fit reused the
# original seed, which inflated the re-fit overlap)
FIT_ROLES = ["orig", "bf16_second", "refit_W4", "refit_W3", "shuffled", "refit_W8", "refit_W6", "refit_W5"]


def fit_seeds(seed, role, k):
    return [seed * 1000 + FIT_ROLES.index(role) * 10 + j for j in range(k)]


def fit_best_of_k(model, tok, ctl, train, val_batches, layer, pos_fn, seeds, label="cf", **kw):
    """Fit one subspace per seed; keep the one with the highest validation IIA."""
    best, val = None, []
    for s in seeds:
        sub = train_das(model, tok, train, layer, pos_fn, label=label, seed=s, **kw)
        c, _, _ = eval_iia(model, tok, ctl, val_batches, layer, pos_fn, sub, label=label)
        val.append(sum(c) / len(c))
        if val[-1] == max(val):
            best = sub
    return best, val
