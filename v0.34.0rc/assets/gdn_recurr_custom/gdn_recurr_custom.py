"""Qwen4 custom GDN recurrent decode op (env Q4_GDN_RECURR_CUSTOM=1).

Wraps the fla_npu `recurrent_gated_delta_rule` symbol used by
`vllm_ascend/attention/gdn.py`:

    recurrent_gated_delta_rule = make_custom_recurrent(recurrent_gated_delta_rule)

Only the fused decode contract (bf16 raw q/k/v/beta/g, bf16 state, fp32
A_log/dt_bias, use_qk_l2norm/use_gate/use_beta_sigmoid all True, no gk,
allow_neg_eigval False) is dispatched to the custom AscendC kernel; anything
else (and any tensor shape/stride/batch the host launcher rejects) falls back
to the original fla_npu op unchanged.

Env:
  Q4_GDN_RECURR_SO      override .so path (default /workspace/deploy/gdn_recurr_custom/gdn_recurr_ops.so)
  Q4_GDN_RECURR_CHUNKS  force row-chunk count (1/2/4/8) for experiments

Log lines (first occurrence of each (T, B) shape only):
  [q4-gdn-recurr] active   shape T=.. B=.. Nv=.. scale=..
  [q4-gdn-recurr] fallback shape T=.. B=.. Nv=.. reason=..
"""
import importlib.util
import os

_DEFAULT_DIR = "/workspace/deploy/gdn_recurr_custom"
_DEFAULT_SO = _DEFAULT_DIR + "/gdn_recurr_ops.so"
_OPS = None
_BUMP = None
_SEEN = {}
_STATS = {"active": 0, "fallback": 0}


def _load_ops():
    global _OPS
    if _OPS is None:
        path = os.environ.get("Q4_GDN_RECURR_SO") or _DEFAULT_SO
        spec = importlib.util.spec_from_file_location("gdn_recurr_ops", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _OPS = mod.gdn_recurr_forward
    return _OPS


def _bump_state_version(state):
    global _BUMP
    if _BUMP is None:
        try:
            from fla_npu.ops.ascendc import _stable as _fla_stable
            _BUMP = _fla_stable._increment_version()
        except Exception:
            _BUMP = False
    if _BUMP:
        _BUMP((state,))


def get_stats():
    return dict(_STATS)


def make_custom_recurrent(orig, chunks=None):
    forward = _load_ops()
    if chunks is None:
        try:
            chunks = int(os.environ.get("Q4_GDN_RECURR_CHUNKS", "-1"))
        except ValueError:
            chunks = -1
    seen = _SEEN
    stats = _STATS

    def custom_recurrent_gated_delta_rule(
        query, key, value, state, *, beta, scale=1.0, actual_seq_lengths,
        ssm_state_indices, num_accepted_tokens=None, g=None, gk=None,
        use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, A_log=None,
        dt_bias=None, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    ):
        T = int(query.shape[0])
        Nv = int(value.shape[1])
        B = int(actual_seq_lengths.shape[0]) - 1
        key_shape = (T, B, Nv)
        if (
            g is not None
            and gk is None
            and A_log is not None
            and dt_bias is not None
            and use_qk_l2norm_in_kernel
            and use_gate_in_kernel
            and use_beta_sigmoid_in_kernel
            and not allow_neg_eigval
        ):
            out = forward(
                query, key, value, state, beta, g,
                actual_seq_lengths, ssm_state_indices, num_accepted_tokens,
                A_log, dt_bias, float(scale), chunks,
            )
            if out is not None:
                stats["active"] += 1
                if key_shape not in seen:
                    seen[key_shape] = "active"
                    print("[q4-gdn-recurr] active T=%d B=%d Nv=%d" % key_shape, flush=True)
                _bump_state_version(state)
                return out
            reason = "host-contract-or-batch-limit"
        else:
            reason = "fusion-flags"
        stats["fallback"] += 1
        tag = key_shape
        if seen.get(tag) != "fallback:" + reason:
            seen[tag] = "fallback:" + reason
            print("[q4-gdn-recurr] fallback T=%d B=%d Nv=%d reason=%s"
                  % (key_shape + (reason,)), flush=True)
        return orig(
            query, key, value, state, beta=beta, scale=scale,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens, g=g, gk=gk,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log, dt_bias=dt_bias,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
        )

    custom_recurrent_gated_delta_rule.__name__ = "q4_custom_recurrent_gated_delta_rule"
    return custom_recurrent_gated_delta_rule
