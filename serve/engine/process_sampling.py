"""Sampling-key serialization and cache-scope hashing for ProcessEngine GEN lines."""
from __future__ import annotations

import hashlib
import math

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY, engine_key as grammar_key, gprompt_key
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, engine_key as bias_key
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, engine_key as logprobs_key
from serve.engine.process_lines import check_cache_scope
from serve.prompt import CLIP_KEY, REPLY_KEY

CACHE_SCOPE_FIELD = "strata_cache_scope"
CACHE_RETENTION_FIELD = "prompt_cache_retention"
CACHE_SCOPE_KEY = "_basalt_cache_scope"
CACHE_NO_STORE_KEY = "_basalt_cache_no_store"
_CACHE_SCOPE_DOMAIN = b"aikek-basalt-cache-v1\0"

PENALTY_LAST_N_DEFAULT = 64  # the penalty window of a request that sets a penalty but no penalty_last_n


def hash_cache_scope(scope: str) -> str:
    """Domain-separated digest sent to the engine as scope=<hex>; never equal to raw scope or unprefixed sha256."""
    return hashlib.sha256(_CACHE_SCOPE_DOMAIN + scope.encode("utf-8")).hexdigest()[:32]


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def projection_key(sampling: dict) -> str:
    """`cvec=0|1` key for the speed-projection control vector (ignored by engines without one)."""
    on = sampling.get("experimental_speed_projection")
    return f" cvec={int(on)}" if isinstance(on, bool) else ""


def sampling_keys(sampling: dict) -> str:
    """The GEN line's sampling keys, each value as sent (the handler refused what is out of range,
    config.checked_sampling); a field left out is not sent.  A temperature of 0 is greedy, as an absent one;
    penalties that change nothing (repetition 1, frequency and presence 0) are not sent."""
    keys = " clip=1" if sampling.get(CLIP_KEY) else ""
    t = sampling.get("temperature")
    if _number(t) and float(t) > 0.0:
        keys += f" temperature={float(t)!r}"
    tp = sampling.get("top_p")
    if _number(tp):
        keys += f" top_p={float(tp)!r}"
    tk = sampling.get("top_k")
    if _number(tk) and tk == int(tk):
        keys += f" top_k={int(tk)}"
    mp = sampling.get("min_p")
    if _number(mp):
        keys += f" min_p={float(mp)!r}"
    rp = sampling.get("repetition_penalty")
    rp_on = _number(rp) and float(rp) != 1.0
    pf = sampling.get("frequency_penalty")
    pf_on = _number(pf) and float(pf) != 0.0
    pp = sampling.get("presence_penalty")
    pp_on = _number(pp) and float(pp) != 0.0
    if rp_on:
        keys += f" penalty_repeat={float(rp)!r}"
    if pf_on:
        keys += f" penalty_freq={float(pf)!r}"
    if pp_on:
        keys += f" penalty_present={float(pp)!r}"
    if rp_on or pf_on or pp_on:
        # the window the penalties count over: the request's, else llama.cpp's default
        pln = sampling.get("penalty_last_n")
        keys += f" penalty_last_n={int(pln) if _number(pln) else PENALTY_LAST_N_DEFAULT}"
    tt = sampling.get("thinking_temperature")
    tc = sampling.get("think_close")
    if _number(tt) and _number(tc) and float(tt) >= 0.0 and int(tc) >= 0:
        keys += f" think_temp={float(tt)!r} think_close={int(tc)}"
        seq = sampling.get("think_close_seq")
        if seq:
            keys += f" think_close_seq={seq}"
    seed = sampling.get("seed")
    if _number(seed) and seed == int(seed):
        keys += f" seed={int(seed)}"
    # the horde/koboldcpp filters and the dynamic temperature + smoothing (the engine refuses a list
    # filter or a dynamic temperature on the wide path; config.checked_sampling validates the ranges)
    z = sampling.get("tfs")
    if _number(z) and 0.0 < float(z) < 1.0:
        keys += f" tfs={float(z)!r}"
    ty = sampling.get("typical")
    if _number(ty) and 0.0 < float(ty) < 1.0:
        keys += f" typ={float(ty)!r}"
    ta = sampling.get("top_a")
    if _number(ta) and float(ta) > 0.0:
        keys += f" top_a={float(ta)!r}"
    xp = sampling.get("xtc_probability")
    if _number(xp) and float(xp) > 0.0:
        keys += f" xtc_p={float(xp)!r}"
        xt = sampling.get("xtc_threshold")
        if _number(xt) and float(xt) > 0.0:
            keys += f" xtc_t={float(xt)!r}"
    lo, hi = sampling.get("dynatemp_min"), sampling.get("dynatemp_max")
    if _number(lo) and _number(hi) and float(lo) != float(hi):
        keys += f" dyna_lo={float(lo)!r} dyna_hi={float(hi)!r}"
        ex = sampling.get("dynatemp_exponent")
        if _number(ex) and float(ex) > 0.0:
            keys += f" dyna_exp={float(ex)!r}"
    sf = sampling.get("smoothing_factor")
    if _number(sf) and float(sf) > 0.0:
        keys += f" sm_f={float(sf)!r}"
        sc = sampling.get("smoothing_curve")
        if _number(sc):
            keys += f" sm_c={float(sc)!r}"
    # relaxed_drafting: this request's --relaxed-drafting threshold, 0 or false for exact sampling
    rd = sampling.get("relaxed_drafting")
    if rd is False:
        keys += " relax=0"
    elif _number(rd):
        keys += f" relax={float(rd)!r}"
    gram = grammar_key(sampling.get(GRAMMAR_KEY))
    gp = gprompt_key(sampling.get(GPROMPT_KEY)) if gram else ""
    reply = sampling.get(REPLY_KEY)
    rk = f" reply={int(reply)}" if _number(reply) and int(reply) > 0 else ""   # the ids past it are the reply so far
    sf_mode = sampling.get("script_filter")
    sfk = f" script_filter={sf_mode}" if sf_mode in ("off", "auto", "ban-cjk", "ban-latin") else ""
    scope = sampling.get(CACHE_SCOPE_KEY)
    sck = f" scope={check_cache_scope(scope)}" if scope is not None and scope != "" else ""
    nsk = " no_store=1" if sampling.get(CACHE_NO_STORE_KEY) else ""
    return keys + projection_key(sampling) + bias_key(sampling.get(BIAS_KEY)) \
        + gram + gp + rk + sfk + sck + nsk + logprobs_key(sampling.get(LOGPROBS_KEY))
