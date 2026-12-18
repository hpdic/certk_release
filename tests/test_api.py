# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""CPU unit tests for certk and serving interfaces (runnable without a GPU)."""
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import certk  # noqa: E402
import serving  # noqa: E402


class TestCertKCPUAPI(unittest.TestCase):
    def test_package_metadata(self):
        self.assertEqual(certk.__version__, "0.1.0")
        self.assertEqual(certk.__author__, "Dongfang Zhao")
        self.assertEqual(certk.__email__, "dzhao@cs.washington.edu")
        self.assertAlmostEqual(certk.PCA_ENERGY_THRESHOLD, 0.96)

    def test_validate_envelope_inputs(self):
        u2 = torch.zeros(16, 128)
        u3 = torch.zeros(16, 4, 128)
        k = torch.zeros(256, 128)
        w = torch.zeros(16, 4)
        certk.validate_envelope_inputs(u2, k, topk=64)
        certk.validate_envelope_inputs(u3, k, topk=64, W=w)

        with self.assertRaises(ValueError):
            certk.validate_envelope_inputs(u2, k, topk=0)
        with self.assertRaises(ValueError):
            certk.validate_envelope_inputs(torch.zeros(16, 2, 2, 128), k, topk=64)
        with self.assertRaises(ValueError):
            certk.validate_envelope_inputs(torch.zeros(16, 64), k, topk=64)
        with self.assertRaises(ValueError):
            certk.validate_envelope_inputs(u3, k, topk=64, W=torch.zeros(16, 2))

    def test_serving_adapters_init(self):
        vllm_idx = serving.CertKMatrixFreeIndexer(topk=2048, pca_energy64=0.98)
        sgl_idx = serving.CertKSGLangIndexer(topk=1024, pca_energy64=0.92)
        self.assertEqual(vllm_idx.topk, 2048)
        self.assertAlmostEqual(vllm_idx.pca_energy64, 0.98)
        self.assertEqual(sgl_idx.topk, 1024)
        self.assertIsInstance(sgl_idx, serving.CertKMatrixFreeIndexer)

    def test_cuda_sources_present(self):
        cu_dir = os.path.join(ROOT, "src", "cuda")
        self.assertTrue(os.path.isfile(os.path.join(cu_dir, "certk.cu")))
        self.assertTrue(os.path.isfile(os.path.join(cu_dir, "mqa_topk_fused.cu")))


if __name__ == "__main__":
    unittest.main()
