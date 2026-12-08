"""Optional CPU qualification for the model-state identity candidate."""
import unittest

import numpy as np
import torch

from fluxcommon_ml_experiments.torch_state import (
    compute_canonical_module_state_hash,
    compute_state_hash,
)


class TorchStateTest(unittest.TestCase):
    def test_existing_tensor_digest(self):
        state = {
            "model": {"weight": torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32).T},
            "optimizer": {"state": {0: {"step": 1, "none": None}}},
        }
        self.assertEqual(compute_state_hash(state),
                         "0bc04d71e1193b1378246720fe047809f5051ae61a236f25c0fe5782798a107a")

    def test_existing_numpy_digests(self):
        cases = [
            (np.arange(12, dtype="<f4").reshape(3, 4).T, "ec41f02d035ef75a67be54c1ace792a6dd13bc6bd19cdac78c3a4b4e2c1a859c"),
            (np.array([1, 2], dtype=">i4"), "125cc4cc54a3570e76d83db7749ff7de4bcf1c2043ef088455da472a735c0891"),
            (np.array(["2025-01-01", "2025-01-02"], dtype="<M8[D]"), "82f072eb8aeafdcb1dd6f5849a93877ac54d6f112d8e2f6ce95b67cd01ab13b9"),
            (np.array([1, 3], dtype="<m8[ns]"), "cd45b424b20231649f9314726184d7e8881c6e2e05056c837a2142145411ba4d"),
            (np.empty((0, 3), dtype="<f8"), "121e71b3101f9d8ef64b3fff2eba50c3779ea0f2c8e026e8e7a42784a519761f"),
            (np.zeros(3, dtype="V0"), "3677581f0b45210621fb7493014a2443421b0560fd877f66d9388cf75f48ab67"),
            (np.array([(1, 2.)], dtype=[("a", "<i4"), ("b", "<f8")]), "c4a51e083b68300a80dfe56fdeac517409fb89a3da1c4b0e2fa29508428182e7"),
        ]
        for array, expected in cases:
            with self.subTest(dtype=array.dtype):
                self.assertEqual(compute_state_hash({"a": array}), expected)

    def test_module_wrapper_and_duplicate_names(self):
        value = torch.arange(4, dtype=torch.bfloat16)
        self.assertEqual(compute_canonical_module_state_hash({"_orig_mod.layer.weight": value}),
                         compute_canonical_module_state_hash({"layer._orig_mod.weight": value}))
        with self.assertRaises(ValueError):
            compute_canonical_module_state_hash({"_orig_mod.weight": value, "weight": value})

    def test_real_optimizer_state_changes_after_step(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        def step():
            optimizer.zero_grad()
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
        step()
        first = compute_state_hash(optimizer.state_dict())
        self.assertEqual(first, compute_state_hash(optimizer.state_dict()))
        step()
        self.assertNotEqual(first, compute_state_hash(optimizer.state_dict()))

    def test_mapping_key_and_layout_identity(self):
        value = torch.arange(6).reshape(2, 3).T
        self.assertEqual(compute_state_hash({"z": value, 0: None}),
                         compute_state_hash({0: None, "z": value.contiguous()}))
        self.assertNotEqual(compute_state_hash({"z": value, 0: None}),
                            compute_state_hash({"z": value, "0": None}))


if __name__ == "__main__":
    unittest.main()
