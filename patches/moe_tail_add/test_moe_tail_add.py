# SPDX-License-Identifier: Apache-2.0
"""Functional tests for MOE_TAIL_ADD (#22969), mirroring upstream's
``tests/ut/ops/test_moe_tail_combine.py`` but adapted to our runtime gate.

Runs against a *sandbox* copy of fused_moe.py, with the heavy vllm_ascend
import graph stubbed out, so it can run anywhere (CPU) without an NPU.

Usage:
    MTA_WS=/tmp/mta_sandbox MTA_FLAGS=/tmp/mta_sandbox/mta_flags.json \
        python3 test_moe_tail_add.py
"""
import importlib.util
import json
import os
import sys
import types
import unittest

WS = os.environ.get("MTA_WS", "/vllm-workspace")
FLAGS = os.environ.get("MTA_FLAGS", "/workspace/deploy/mta_flags.json")
FM = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "fused_moe.py")

import torch  # noqa: E402


def _install_stubs():
    """Stub the vllm / vllm_ascend import graph that fused_moe.py pulls in."""
    class _Any:
        """Permissive stub. Must not fill in dunders that inspect/importlib
        consult (e.g. __file__, __spec__), or module loading breaks."""

        def __getattr__(self, k):
            if k.startswith("__") and k.endswith("__"):
                raise AttributeError(k)
            return _Any()

        def __call__(self, *a, **k):
            return _Any()

    modules = [
        "vllm",
        "vllm.distributed",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.layer",
        "vllm.model_executor.layers.fused_moe.runner",
        "vllm.model_executor.layers.fused_moe.runner.moe_runner",
        "vllm.utils",
        "vllm.utils.torch_utils",
        "vllm_ascend",
        "vllm_ascend.ascend_forward_context",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.parallel_state",
        "vllm_ascend.ops",
        "vllm_ascend.ops.fused_moe",
        "vllm_ascend.ops.fused_moe.dataclass",
        "vllm_ascend.ops.fused_moe.dataclass.shared_experts",
        "vllm_ascend.ops.fused_moe.moe_comm_method",
        "vllm_ascend.ops.fused_moe.moe_mlp",
        "vllm_ascend.ops.fused_moe.routed_experts",
        "vllm_ascend.ops.fused_moe.shared_experts",
    ]
    for m in modules:
        if m not in sys.modules:
            mod = types.ModuleType(m)
            def _mod_getattr(name, _m=m):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return _Any()
            mod.__getattr__ = _mod_getattr
            sys.modules[m] = mod

    # Concrete names fused_moe.py imports directly.
    fed = sys.modules["vllm.model_executor.layers.fused_moe"]
    fed.FusedMoEConfig = type("FusedMoEConfig", (), {})
    fed.FusedMoERouter = type("FusedMoERouter", (), {})
    sys.modules["vllm.model_executor.layers.fused_moe.layer"].MoERunner = type("MoERunner", (), {})
    sys.modules["vllm.model_executor.layers.fused_moe.runner.moe_runner"]._moe_forward_shared = lambda *a, **k: None
    sys.modules["vllm.model_executor.layers.fused_moe.runner.moe_runner"]._unpack = lambda *a, **k: None
    sys.modules["vllm.utils.torch_utils"].direct_register_custom_op = lambda *a, **k: (lambda f: f)
    afc = sys.modules["vllm_ascend.ascend_forward_context"]
    afc._EXTRA_CTX = _Any()
    afc.MoECommType = type("MoECommType", (), {"FUSED_MC2": "fmc2", "ALLTOALL": "a2a"})
    sys.modules["vllm_ascend.distributed.parallel_state"].get_mc2_group = lambda *a, **k: None
    sys.modules["vllm_ascend.ops.fused_moe.moe_comm_method"].get_moe_comm_method = lambda *a, **k: None
    sys.modules["vllm_ascend.ops.fused_moe.moe_comm_method"].setup_moe_comm_method = lambda *a, **k: None
    sys.modules["vllm_ascend.ops.fused_moe.moe_mlp"].maybe_record_event = lambda *a, **k: None
    for name in ("AscendRoutedExperts", "AscendSharedExperts"):
        for mod in ("routed_experts", "shared_experts"):
            sys.modules[f"vllm_ascend.ops.fused_moe.{mod}"].__dict__[name] = type(name, (), {})
    se = sys.modules["vllm_ascend.ops.fused_moe.shared_experts"]
    se.PreparedSharedExpertExecution = type("PreparedSharedExpertExecution", (), {})
    de = sys.modules["vllm_ascend.ops.fused_moe.dataclass.shared_experts"]
    de.PreparedSharedExpertInput = type("PreparedSharedExpertInput", (), {})
    de.RoutedMoEMilestones = type("RoutedMoEMilestones", (), {})

    # Our own gate import.
    ac = types.ModuleType("vllm_ascend.ascend_config")
    ac.get_ascend_config = _get_config
    sys.modules["vllm_ascend.ascend_config"] = ac


CFG = {"super_kernel": False, "static_kernel": False}


class _CompCfg:
    @property
    def enable_super_kernel(self):
        return CFG["super_kernel"]

    @property
    def enable_static_kernel(self):
        return CFG["static_kernel"]


def _get_config():
    return types.SimpleNamespace(ascend_compilation_config=_CompCfg())


def _load_module():
    _install_stubs()
    spec = importlib.util.spec_from_file_location("mta_fused_moe", FM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_gate(on):
    os.makedirs(os.path.dirname(FLAGS), exist_ok=True)
    with open(FLAGS, "w", encoding="utf-8") as f:
        json.dump({"moe_tail_plain_add": bool(on)}, f)


def _runner(mod, plain):
    r = mod.AscendMoERunner.__new__(mod.AscendMoERunner)
    r._plain_tail_add = plain
    return r


class TestMoeTailAdd(unittest.TestCase):
    def setUp(self):
        self.mod = _load_module()

    def _reset_gate_cache(self):
        self.mod._MTA_STATE["on"] = None

    def test_branches_bit_identical(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            torch.manual_seed(0)
            a = torch.randn(5, 8, dtype=dtype)
            b = torch.randn(5, 8, dtype=dtype)
            plain = _runner(self.mod, True)._combine_shared_and_routed_output(a, b)
            foreach = _runner(self.mod, False)._combine_shared_and_routed_output(a, b)
            self.assertEqual(plain.dtype, dtype)
            torch.testing.assert_close(plain, foreach, rtol=0, atol=0)

    def test_empty_input_preserved(self):
        a = torch.empty(0, 8, dtype=torch.bfloat16)
        b = torch.empty(0, 8, dtype=torch.bfloat16)
        for plain in (True, False):
            out = _runner(self.mod, plain)._combine_shared_and_routed_output(a, b)
            self.assertEqual(tuple(out.shape), (0, 8))
            self.assertEqual(out.dtype, torch.bfloat16)

    def test_foreach_branch_dispatches_once(self):
        a = torch.randn(3, 8, dtype=torch.bfloat16)
        b = torch.randn(3, 8, dtype=torch.bfloat16)
        orig = torch._foreach_add
        calls = []
        torch._foreach_add = lambda x, y, *ar, **kw: (calls.append((len(x), len(y))), orig(x, y, *ar, **kw))[1]
        try:
            _runner(self.mod, False)._combine_shared_and_routed_output(a, b)
        finally:
            torch._foreach_add = orig
        self.assertEqual(calls, [(1, 1)])

    def test_plain_branch_never_dispatches_foreach(self):
        a = torch.randn(3, 8, dtype=torch.bfloat16)
        b = torch.randn(3, 8, dtype=torch.bfloat16)
        orig = torch._foreach_add

        def boom(*ar, **kw):
            raise AssertionError("_foreach_add must not be dispatched on the plain branch")

        torch._foreach_add = boom
        try:
            out = _runner(self.mod, True)._combine_shared_and_routed_output(a, b)
        finally:
            torch._foreach_add = orig
        torch.testing.assert_close(out, a + b, rtol=0, atol=0)

    def test_mode_matrix(self):
        # (flag, super_kernel, static_kernel) -> expected _plain_tail_add_enabled
        cases = [
            (True, False, False, True),
            (True, False, True, True),   # static kernel must NOT force foreach
            (True, True, False, False),  # super kernel forces foreach
            (True, True, True, False),
            (False, False, False, False),  # our gate OFF -> baseline always
            (False, False, True, False),
        ]
        for flag, sk, stk, expected in cases:
            with self.subTest(flag=flag, sk=sk, stk=stk):
                _write_gate(flag)
                self._reset_gate_cache()
                CFG["super_kernel"] = sk
                CFG["static_kernel"] = stk
                self.assertIs(self.mod._plain_tail_add_enabled(), expected)

    def test_uninitialized_config_keeps_foreach(self):
        _write_gate(True)
        self._reset_gate_cache()

        def boom():
            raise RuntimeError("Ascend config is not initialized")

        mod_ac = sys.modules["vllm_ascend.ascend_config"]
        orig = mod_ac.get_ascend_config
        mod_ac.get_ascend_config = boom
        # the module bound the name at import time
        orig_bound = self.mod._mta_get_ascend_config
        self.mod._mta_get_ascend_config = boom
        try:
            self.assertIs(self.mod._plain_tail_add_enabled(), False)
        finally:
            mod_ac.get_ascend_config = orig
            self.mod._mta_get_ascend_config = orig_bound

    def test_missing_flag_file_keeps_foreach(self):
        if os.path.isfile(FLAGS):
            os.remove(FLAGS)
        self._reset_gate_cache()
        self.assertIs(self.mod._mta_enabled(), False)
        self.assertIs(self.mod._plain_tail_add_enabled(), False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
